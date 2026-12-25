#pragma once
// Window means of climate noise at Y = 0, without the noise itself. Window and octave are products of a part along x and one along
// z, so a mean is a sum over the lattice corners near the window. And along z every lattice column is the same sequence of 256
// hashes, shifted: its sums are needed only once.
#include "noise.hpp"
#include <algorithm>
#include <array>
#include <vector>

namespace places {

// The window means of one octave of one side at the centres, `stride` points apart. They repeat after `period` centres.
class OctaveMeans {
public:
    // spacing: quarts between the points, stride: both powers of two. window: the weights of an odd number of points.
    OctaveMeans(const worldgen::Lattice &octave, double frequency, float weight, int spacing, int stride,
                const std::vector<float> &window)
        : period(int(256 / (spacing * frequency)) / stride), x_(octave.origin.x, spacing * frequency, stride, window) {
        const Axis z(octave.origin.z, spacing * frequency, stride, window);
        for (int dy = 0; dy < 2; dy++) {
            const float share = weight * float(dy ? octave.ground.fade : 1 - octave.ground.fade);
            const float y = float(octave.ground.rest - dy);
            float along_x[512], along_y[512], along_z[512];    // of the gradient at each place of the sequence
            for (int i = 0; i < 512; i++) {
                const worldgen::Gradient g = worldgen::gradient(octave.permutation[i & 255]);
                along_x[i] = share * g.x, along_y[i] = share * g.y * y, along_z[i] = share * g.z;
            }
            for (int i = 0; i < 256; i++)
                column_[dy][i] = worldgen::column_start(octave.permutation, i, octave.ground.layer + dy);
            Sums &sums = sums_[dy];
            sums.even.resize(size_t(z.cells) * 2 * period), sums.slope.resize(sums.even.size());
            for (int rest = 0; rest < z.cells; rest++)
                for (int c = 0; c < 2 * period; c++) {
                    const int p = c % z.phases, first = (z.first[p] + c / z.phases * z.cells + rest) & 255;
                    float even = 0, slope = 0;
                    for (int t = 0; t < z.corners; t++) {
                        const int i = (first + t) & 255;
                        even += z.even[p][t] * along_y[i] + z.slope[p][t] * along_z[i], slope += z.even[p][t] * along_x[i];
                    }
                    sums.even[size_t(rest) * 2 * period + c] = even, sums.slope[size_t(rest) * 2 * period + c] = slope;
                }
        }
    }
    const int period;
    static constexpr int kMostCorners = 64;
    // Lattice corners that a window of `points` touches along one axis. step: lattice units between points.
    static constexpr int corners_of(int points, double step) { return int((points - 1) * step) + 3; }

    // Adds the first `period` centres of row j. Rows run along z.
    void add(int j, float *line) const {
        j &= period - 1;
        const int p = j % x_.phases, first = x_.first[p] + j / x_.phases * x_.cells;
        for (int t = 0; t < x_.corners; t++)
            for (int dy = 0; dy < 2; dy++) {
                const int shift = column_[dy][(first + t) & 255];
                const size_t from = size_t(shift % x_.cells) * 2 * period + shift / x_.cells * x_.phases;
                const float *even = &sums_[dy].even[from], *slope = &sums_[dy].slope[from];
                const float with_even = x_.even[p][t], with_slope = x_.slope[p][t];
                for (int i = 0; i < period; i++) line[i] += with_even * even[i] + with_slope * slope[i];
            }
    }

private:
    // One axis: what the lattice corners near a window count. Centre c has phase c % phases, and its first corner lies
    // c / phases * cells after the phase's.
    struct Axis {
        int phases, cells, corners;
        std::vector<int> first;
        std::vector<std::array<float, kMostCorners>> even, slope;    // [phase]: the corner's part of the window, and times the distance

        Axis(double offset, double step, int stride, const std::vector<float> &window)
            : phases(std::max(1, int(1 / (step * stride)))), cells(std::max(1, int(step * stride))),
              corners(corners_of(int(window.size()), step)), first(phases), even(phases), slope(phases) {
            for (int p = 0; p < phases; p++) {
                const double start = offset + (p * stride - int(window.size() / 2)) * step, low = std::floor(start);
                first[p] = int(low) & 255;
                for (size_t k = 0; k < window.size(); k++) {
                    const double at = start - low + double(k) * step;
                    const int cell = int(at);
                    const float f = float(at - cell), up = worldgen::fade(f);
                    even[p][cell] += window[k] * (1 - up), slope[p][cell] += window[k] * (1 - up) * f;
                    even[p][cell + 1] += window[k] * up, slope[p][cell + 1] += window[k] * up * (f - 1);
                }
            }
        }
    };
    struct Sums { std::vector<float> even, slope; };      // [shift % cells][centre], two periods: without and per distance along x
    const Axis x_;
    uint8_t column_[2][256];
    Sums sums_[2];
};

}  // namespace places
