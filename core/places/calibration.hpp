#pragma once
// The first pass of the place scan: from the window means at a place (kMeans of them) to one bit, whether the biome's expected share
// is among the best. Set once per program run from a few worlds that pass the limits.
#include "tables.hpp"
#include <chrono>
#include <functional>
#include <span>

namespace places {

constexpr int kLevelBits = 4, kLevels = 1 << kLevelBits;  // of a window mean
constexpr int kLevelSteps = 1024;                         // integer steps per level
// Place of a mean's level in the number of a combination: temperature highest among the noises, the variance above them.
constexpr int level_shift(int mean) { return kLevelBits * (mean < kNoises ? kNoises - 1 - mean : mean); }

struct Calibration {
    struct Range { float low, high; } range[kMeans];      // of the window means; the levels divide it evenly
    // Sums of both sides' entries that any combination in `good` uses.
    int16_t least[kMeans], most[kMeans];
    int order[kMeans];                                    // the means, from the one that lets the fewest places through on
    std::vector<uint32_t> good;                           // one bit per combination of levels, see level_shift()
    // A quick test for the processor: the levels' scores (0 or less) of every combination in `good` add up to at least min_score.
    int8_t score[kMeans][kLevels];
    int min_score = 0;

    bool passes(uint32_t levels) const { return good[levels >> 5] >> (levels & 31) & 1; }
    // Side table entries for the means: the sum of both sides' is the level times kLevelSteps.
    int16_t entry(int which, int16_t mean) const {
        const Range &r = range[which];
        const float steps = (float(mean) / kValueScale - r.low / 2) * float(kLevels * kLevelSteps) / (r.high - r.low);
        return int16_t(std::lrintf(std::clamp(steps, -16383.f, 16383.f)));    // so that a sum of two fits
    }
};
// Swamp's worlds, the hardest to find, take a slow thread 50 seconds.
constexpr std::chrono::minutes calibration_limit(int threads) { return std::chrono::minutes(std::max(2, 10 / threads)); }

// One for each part of random places that is to pass; none if stopped() becomes true. Takes one to three seconds on a fast
// computer and up to 500 MB for that time, longer where few worlds pass. If they are not found within the time limit, it ends the
// program with a message.
std::vector<Calibration> calibrations(std::span<const float> parts, int threads, const std::function<bool()> &stopped,
                                      std::chrono::minutes limit);
inline std::vector<Calibration> calibrations(std::span<const float> parts, int threads, const std::function<bool()> &stopped) {
    return calibrations(parts, threads, stopped, calibration_limit(threads));
}
// The search's own, for biome::kFirstPass. prepare_calibration() builds it, or returns false if stopped() becomes true. Without
// that the first call of calibration() does, on all threads.
bool prepare_calibration(int threads, const std::function<bool()> &stopped);
const Calibration &calibration();

}  // namespace places
