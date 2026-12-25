#include "world_score.hpp"
#include "octave_means.hpp"
#include "octave_rows.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <iterator>
#include <limits>

namespace gate {

namespace {

using biome::WorldTerm;

static_assert(std::all_of(std::begin(biome::kWorldScore), std::end(biome::kWorldScore), [](const WorldTerm &t) {
    const int present = worldgen::kNoiseTable[t.noise].levels;
    return t.weight > 0 && t.octaves > 0 && t.octaves <= present && std::has_single_bit(unsigned(t.spacing));
}));

constexpr int radius_of(const WorldTerm &t) { return int(2.5f * t.window / float(t.spacing)); }    // of the window, in points

// OctaveMeans has room for the windows, also in the smallest octave that a term reads.
static_assert(std::all_of(std::begin(biome::kWorldScore), std::end(biome::kWorldScore), [](const WorldTerm &t) {
    const int finest = worldgen::kNoiseTable[t.noise].level[t.octaves - 1].octave;
    const double step = t.spacing / double(1 << -finest);
    return t.of_square || places::OctaveMeans::corners_of(2 * radius_of(t) + 1, step) <= places::OctaveMeans::kMostCorners;
}));

constexpr int kBins = 1200;                               // of one side's window means
constexpr float kBinWidth = .0025f;

// exp of a term's exponent for the sum of bin i of side A and bin j of side B, at [i + j].
struct TermTable {
    float most = -std::numeric_limits<float>::infinity(); // largest exponent
    std::vector<double> part = std::vector<double>(2 * kBins);

    explicit TermTable(const WorldTerm &t) {
        const auto exponent = [&](int bins) {
            const float v = std::clamp(float(bins + 1 - kBins) * kBinWidth, t.of_square ? std::max(0.f, t.cap_low) : t.cap_low, t.cap_high);
            return t.linear * v + t.square * v * v;
        };
        for (int i = 0; i < 2 * kBins; i++) most = std::max(most, exponent(i)), part[i] = std::exp(double(exponent(i)));
    }
};

// Rows of a square of n means go into a histogram: the part of them in each bin.
template <class Row> std::vector<float> histogram(int n, Row &&row) {
    std::vector<float> line(n), out(kBins);
    std::vector<int> bin(n);
    std::vector<uint32_t> count(kBins, 0);
    for (int j = 0; j < n; j++) {
        row(j, line.data());
        for (int i = 0; i < n; i++) bin[i] = std::clamp(int(line[i] / kBinWidth + kBins / 2), 0, kBins - 1);
        for (int b : bin) count[b]++;
    }
    for (int i = 0; i < kBins; i++) out[i] = float(count[i]) / (float(n) * float(n));
    return out;
}

template <class Octave, class... Args>
std::vector<Octave> octaves_of(const worldgen::WorldNoise &noise, int side, const Args &...args) {
    std::vector<Octave> out;
    out.reserve(noise.levels);
    for (int k = 0; k < noise.levels; k++) {
        const worldgen::LevelSpec &level = noise.spec().level[k];
        out.emplace_back(noise.level[k].side[side], level.frequency, float(noise.spec().factor * level.weight), args...);
    }
    return out;
}

// Histogram of a side's window means.
std::vector<float> histogram(const worldgen::WorldNoise &noise, int side, const WorldTerm &t) {
    const int radius = radius_of(t);
    const int stride = int(std::bit_floor(std::max(1u, unsigned(t.window / float(t.spacing) / 1.4f))));    // 1.4 per sigma are enough
    std::vector<float> weight(2 * radius + 1);
    float sum = 0;
    for (int i = -radius; i <= radius; i++) {
        const float d = float(i * t.spacing) / t.window;
        sum += weight[i + radius] = std::exp(-.5f * d * d);
    }
    for (float &w : weight) w /= sum;
    if (!t.of_square) {
        const auto octaves = octaves_of<places::OctaveMeans>(noise, side, t.spacing, stride, weight);
        const places::SumRows sum_of_octaves(octaves);
        return histogram(octaves.front().period, [&](int j, float *line) { sum_of_octaves.row(j, line); });
    }

    const auto octaves = octaves_of<places::OctaveRows>(noise, side, t.spacing);
    const places::SumRows sum_of_octaves(octaves);
    const int n = octaves.front().period, centres = n / stride;
    std::vector<float> line(n), wrapped(n + 2 * radius), across(size_t(n) * centres, 0);    // across[row][centre]: means along x
    for (int j = 0; j < n; j++) {
        sum_of_octaves.row(j, line.data());
        for (int i = 0; i < n + 2 * radius; i++) wrapped[i] = line[(i - radius) & (n - 1)] * line[(i - radius) & (n - 1)];
        float *row = &across[size_t(j) * centres];
        for (int k = 0; k <= 2 * radius; k++)
            for (int c = 0; c < centres; c++) row[c] += weight[k] * wrapped[c * stride + k];
    }
    return histogram(centres, [&](int d, float *mean) {
        std::fill(mean, mean + centres, 0.f);
        for (int k = -radius; k <= radius; k++) {
            const float *row = &across[size_t((d * stride + k) & (n - 1)) * centres], w = weight[k + radius];
            for (int c = 0; c < centres; c++) mean[c] += w * row[c];
        }
    });
}

// ln of the mean of exp(exponent) over all pairs of the two sides.
float log_mean(const std::vector<float> &a, const std::vector<float> &b, const TermTable &table) {
    int first = 0, last = kBins;                           // of b's bins with a part
    while (b[first] == 0) first++;
    while (b[last - 1] == 0) last--;
    std::vector<double> with_a(kBins, 0);                  // [bin of b]: mean over side A
    for (int i = 0; i < kBins; i++) {
        if (a[i] == 0) continue;
        for (int j = first; j < last; j++) with_a[j] += double(a[i]) * table.part[i + j];
    }
    double sum = 0;
    for (int j = first; j < last; j++) sum += double(b[j]) * with_a[j];
    return float(std::log(sum));
}

}  // namespace

float world_score(Fork world, float least) {
    static const std::vector<TermTable> tables(std::begin(biome::kWorldScore), std::end(biome::kWorldScore));
    float score = 0, rest = 0;                            // rest: the most that the terms from here on can add
    for (size_t i = 0; i < tables.size(); i++) rest += biome::kWorldScore[i].weight * tables[i].most;
    for (size_t i = 0; i < tables.size(); i++) {
        const WorldTerm &t = biome::kWorldScore[i];
        worldgen::WorldNoise noise;
        noise.build(world.a, world.b, t.noise, t.octaves);
        score += t.weight * log_mean(histogram(noise, 0, t), histogram(noise, 1, t), tables[i]);
        rest -= t.weight * tables[i].most;
        if (score + rest < least) return -std::numeric_limits<float>::infinity();
    }
    return score;
}

}  // namespace gate
