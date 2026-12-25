#pragma once
// Seed gate: lets the worlds pass in which the climate noises are as flat, or as lively, as the biome needs (biome::kLimits), for
// which random numbers are enough. If the biome has a world score, those worlds need at least that. It is the seed's amplitude.
#include "biome.hpp"
#include "seed_walk.hpp"
#include <algorithm>
#include <array>
#include <functional>
#include <iterator>
#include <limits>

namespace gate {

constexpr float kLowestCut = biome::kMinWorldScore;
constexpr float kCutStep = .004f;                          // how much the pool's cut sinks at a time
constexpr bool kRanked = std::size(biome::kWorldScore) > 0;    // else all seeds have the same amplitude

// pair_score.hpp covers terms that take one octave, with points and window one lattice unit apart and wide.
constexpr bool is_pair_term(const biome::WorldTerm &t) {
    constexpr float kNone = std::numeric_limits<float>::infinity();
    const int unit = 1 << -worldgen::kNoiseTable[t.noise].level[0].octave;
    return t.octaves == 1 && t.spacing == unit && t.window == float(unit) && !t.of_square && t.cap_low == -kNone && t.cap_high == kNone;
}
constexpr bool kPairs = kRanked && std::all_of(std::begin(biome::kWorldScore), std::end(biome::kWorldScore), is_pair_term);
static_assert(kPairs == (biome::kLookGain > 0));          // the Makefile looks for its name
constexpr float kCardTolerance = 5e-4f;                    // of the amplitude: rounding can move a value to the next bin

// A limit on an octave that the noise does not have would test random numbers that nothing uses.
static_assert(std::all_of(std::begin(biome::kLimits), std::end(biome::kLimits), [](const biome::OffsetLimit &l) {
    const worldgen::NoiseSpec &spec = worldgen::kNoiseTable[l.noise];
    const bool there = std::any_of(spec.level, spec.level + spec.levels,
                                   [&](const worldgen::LevelSpec &level) { return level.octave == l.octave; });
    return there && l.limit < .5f && l.limit > (l.of_sum ? 0 : -.5f);
}));

// Part of all seeds that the first side of a noise lets through, or both.
constexpr double passing(const biome::OffsetLimit &l, bool both) {
    const double limit = double(l.limit), side = limit < 0 ? 1 + 2 * limit : 2 * limit;
    return !both ? side : l.of_sum ? 2 * limit * limit : side * side;
}
// The limits, the one that drops most seeds at once first.
constexpr auto kLimits = [] {
    std::array<biome::OffsetLimit, std::size(biome::kLimits)> out{};
    std::copy(std::begin(biome::kLimits), std::end(biome::kLimits), out.begin());
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return passing(a, false) < passing(b, false); });
    return out;
}();
constexpr double kWithinLimits = [] {                     // part of all seeds
    double part = 1;
    for (const biome::OffsetLimit &l : kLimits) part *= passing(l, true);
    return part;
}();
// A processor's thread tests 100 million seeds per second, so the limits only take it time if hardly any seed passes them.
constexpr bool kOnCards = kPairs || kWithinLimits < 1e-5;
// The card's seeds are only those within the limits: the search threads work out their score.
constexpr bool kScoreAfterCard = kOnCards && kRanked && !kPairs;
constexpr float kNoScore = std::numeric_limits<float>::infinity();    // their amplitude until then

// Draws the next side of a noise and gives the distance of its octave's y offset from the middle of a lattice cell, 0 to .5.
inline double next_distance(Random &sides, int octave) {
    const uint64_t a = sides.next(), b = sides.next();
    const worldgen::Words name = worldgen::kOctaveName[octave + 10];
    return phase_distance(a ^ name.a, b ^ name.b) * 0x1p-32;
}

bool within_limits(Fork world);
// Gives a seed of the card its score, or returns false if it is below min_amplitude. For kScoreAfterCard.
bool score(Seed &seed, float min_amplitude);

// Appends the seeds at walk positions [start, start + count) with at least this amplitude. count: a multiple of kRun.
// Once stopped() becomes true it leaves out the rest. slack lowers the cuts of all stages, to compare with a card that rounds
// differently.
void gate_on_cpu(uint64_t start, uint64_t count, float min_amplitude, std::vector<Seed> &out,
                 const std::function<bool()> &stopped = [] { return false; }, float slack = 0);

// The first worlds of the walk from `start` on that pass, in its order, found on several threads: `wanted` or a few more, fewer
// if none are left before `end` or stopped() becomes true.
std::vector<uint64_t> first_worlds(uint64_t start, uint64_t end, size_t wanted, int threads,
                                   const std::function<bool()> &stopped = [] { return false; });

}  // namespace gate
