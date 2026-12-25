// The window means of octave_means.hpp against plain sums over the noise, for many octaves, spacings, strides and windows.
#include "octave_means.hpp"
#include <cmath>
#include <cstdio>

using places::OctaveMeans;

int main() {
    constexpr float kWeight = .7f;
    double worst = 0;
    int settings = 0;
    for (int octave = -10; octave <= -4; octave++)
        for (int spacing : {32, 64, 128, 256, 512})
            for (int stride : {1, 2, 4, 8})
                for (int sigma : {40, 90, 360, 512}) {
                    const double step = std::ldexp(spacing, octave);    // lattice units between points
                    const int radius = 5 * sigma / (2 * spacing), points = 2 * radius + 1, period = int(256 / step) / stride;
                    if (!period || period * stride > 2048 || period * stride * points > 60000    // the last two: would take long
                        || OctaveMeans::corners_of(points, step) > OctaveMeans::kMostCorners) continue;
                    worldgen::Lattice noise;
                    noise.build(worldgen::Random(uint64_t(++settings)));
                    const double frequency = std::ldexp(1., octave);
                    std::vector<float> window(points);
                    for (int i = 0; i < points; i++) {
                        const float d = float((i - radius) * spacing) / float(sigma);
                        window[i] = std::exp(-.5f * d * d) / float(points);
                    }
                    const OctaveMeans means(noise, frequency, kWeight, spacing, stride, window);
                    if (means.period != period) return printf("period %d instead of %d\n", means.period, period), 1;
                    for (int j : {0, 1 % period, period / 3, period - 1}) {
                        std::vector<float> line(period);
                        means.add(j, line.data());
                        for (int i : {0, 1 % period, period / 5, period / 2, period - 1}) {
                            double sum = 0;
                            for (int a = 0; a < points; a++) {
                                const double x = (j * stride + a - radius) * step;
                                for (int b = 0; b < points; b++)
                                    sum += double(window[a]) * window[b] *
                                           noise.sample(x, noise.ground, (i * stride + b - radius) * step);
                            }
                            worst = std::max(worst, std::abs(kWeight * sum - line[i]));
                        }
                    }
                }
    const bool ok = settings > 400 && worst < 3e-6;
    printf("%d settings, largest difference %.2g: %s\n", settings, worst, ok ? "ok" : "WRONG");
    return !ok;
}
