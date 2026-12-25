#pragma once
// Tables of the climate noises of one world. A noise is the sum of two sides, and each side repeats: side A every 256 lattice
// units of its lowest octave, side B a little sooner. So one table per side describes the whole world.
//   points  the noise at points kPoint quarts apart; of the noise of kSoft only its largest octaves, in the means too
//   means   its mean over a Gaussian window around every window centre
#include "rule.hpp"
#include "system.hpp"
#include "world.hpp"
#include <algorithm>
#include <bit>
#include <new>
#include <vector>

namespace places {

constexpr int kPoint = biome::kPoint;                     // quarts between points
constexpr int kCentreStep = biome::kCentreStep ? biome::kCentreStep : int(128 * biome::kWide);    // quarts between window centres
constexpr int kCentre = kCentreStep / kPoint;             // points between window centres
// The noise of kSoft, or -1.
constexpr int kSoftNoise = [] {
    for (int n = 0; n < kNoises; n++)
        if (biome::kSoft.used() && kOrder[n] == biome::kSoft.noise) return n;
    return -1;
}();
constexpr bool is_soft(int noise) { return kSoftNoise >= 0 && noise == kSoftNoise; }
// The first look takes every kFirstLook-th point. Without fine octaves half as many are enough.
constexpr int kFirstLook = std::clamp(int(std::bit_floor(unsigned((biome::kSoft.used() ? 128 : 64) * biome::kWide / kPoint))), 1, 4);
// Points from the centre of a window to its edge: 2.5 sigma, or a little more so that every look has a point in the centre.
constexpr int kRadius = (int(448 * biome::kWide) / kPoint + kFirstLook - 1) / kFirstLook * kFirstLook;
static_assert((kPoint == 64 || kPoint == 32) && std::has_single_bit(unsigned(kCentreStep)) && kCentreStep >= 64);
static_assert(std::has_single_bit(unsigned(kFirstLook)) && kCentre % kFirstLook == 0);

constexpr float kValueScale = 16000;                      // integer steps per noise unit
constexpr int period_of(int noise) { return 256 << -worldgen::kNoiseTable[kOrder[noise]].level[0].octave; }    // quarts
constexpr int kPeriod = period_of(0);                     // of temperature, the longest; the others divide it
constexpr int kSide = kPeriod / kPoint;
// A noise without fine octaves gets points 64 quarts apart in any case, at least four per lattice cell: every second point has a
// value.
constexpr bool is_smooth(int noise) {
    const worldgen::NoiseSpec &spec = worldgen::kNoiseTable[kOrder[noise]];
    return (1 << -spec.level[spec.levels - 1].octave) >= 4 * 64;
}
constexpr int point_shift(int noise) { return kPoint < 64 && is_smooth(noise); }
constexpr int points_per_side(int noise) { return period_of(noise) / kPoint >> point_shift(noise); }

// The first pass looks at the window mean of each noise. With a kSoft there is one value more, how much its noise varies inside the
// window: the sum of both sides' variances.
constexpr int kMeans = kNoises + (kSoftNoise >= 0);
constexpr int noise_of(int mean) { return mean < kNoises ? mean : kSoftNoise; }
constexpr int means_per_side(int mean) { return period_of(noise_of(mean)) / kCentreStep; }

// Memory in pages of 2 MB if the system has them. The scan reads a few values from each of many rows, and with small pages
// finding a row takes longer than reading it.
template <class T> struct LargePages {
    using value_type = T;
    static constexpr size_t kPage = 1 << 21;
    T *allocate(size_t count) {
        const size_t bytes = (count * sizeof(T) + kPage - 1) / kPage * kPage;
        void *memory = operator new(bytes, std::align_val_t(kPage));
        prefer_large_pages(memory, bytes);
        return static_cast<T *>(memory);
    }
    void deallocate(T *memory, size_t) { operator delete(memory, std::align_val_t(kPage)); }
    bool operator==(const LargePages &) const = default;
};
using Table = std::vector<int16_t, LargePages<int16_t>>;

struct SideTable {
    int points_side = 0, means_side = 0;                  // entries along one axis
    Table points, means;                                  // [z][x]
};

// The window's weights at every `Spacing`-th point. They are integers and add up to 2^15 along one axis, so all devices get
// the same shares.
template <int Spacing> using WindowWeights = std::array<int16_t, 2 * (kRadius / Spacing) + 1>;
template <int Spacing> WindowWeights<Spacing> make_window_weights() {
    constexpr int kMiddle = kRadius / Spacing;
    constexpr double kSigma = 180. / kPoint * biome::kWide / Spacing;
    double exact[2 * kMiddle + 1], sum = 0;
    for (int i = 0; i <= 2 * kMiddle; i++) sum += exact[i] = std::exp(-.5 * (i - kMiddle) * (i - kMiddle) / (kSigma * kSigma));
    WindowWeights<Spacing> weights;
    int left = 1 << 15;                                   // what rounding leaves goes to the middle
    for (int i = 0; i <= 2 * kMiddle; i++) left -= weights[i] = int16_t(std::lround(exact[i] / sum * (1 << 15)));
    weights[kMiddle] = int16_t(weights[kMiddle] + left);
    return weights;
}
template <int Spacing> inline const WindowWeights<Spacing> kWindowWeights = make_window_weights<Spacing>();

// The octaves that the points of a side are made of, the largest one first, with their weights. noise_index: in kOrder; side: 0 or 1.
struct SideOctave { const worldgen::Lattice *lattice; double frequency; float weight; };
std::vector<SideOctave> octaves_of(const worldgen::WorldNoise &noise, int noise_index, int side);

void build_side(const worldgen::WorldNoise &noise, int noise_index, int side, SideTable &out);
// A point's part of the variance, in steps of kValueScale.
constexpr int square_of(int value) { return std::min(value * value / int(kValueScale), 32767); }
// The variance of a side of the noise of kSoft around every window centre, as the means of `out`.
void build_variance(const SideTable &from, SideTable &out);

// Position of a quart in side B's period, as a fraction of 2^32.
inline uint32_t side_b_phase(int64_t quart) {
    constexpr int64_t kSteps = (int64_t(1) << 32) / kPeriod;
    const int64_t scaled = quart * 337 * kSteps;
    return uint32_t(scaled / 331 - (scaled % 331 < 0));
}

}  // namespace places
