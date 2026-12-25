#pragma once
// Seed gate: picks the few seeds in which the biome can be large. Costs from cheap to dear:
//   1. phase      y offsets of the noises' lowest octaves near the middle of a cell on both sides (random numbers only)
//   2. score      what the y offsets of further octaves say about large places (random numbers only)
//   3. amplitude  how high the blurred lowest octaves of both sides get. Side A comes first and must reach
//                 kMinSideA; then A + B, which is the seed's amplitude, must reach the pool's cut.
// The amplitude is one of two kinds:
//   kSharpness 0  a soft maximum of a wide blur, from the y gradients alone (box_amplitude.hpp). Before it come quick looks at
//                 the sides' spreads (kMinSpreadA, kMinSpreads), and between the two sides one at side A's amplitude and
//                 side B's spread together (kMinSideAAndSpreadB).
//   otherwise     ln(sum of exp(kSharpness * value)) / kSharpness over the points of a side, on half units of the first
//                 noise. Many good spots count as well as one very good spot does, because side B meets each of them
//                 somewhere in the world. For the oceans at either end of the temperature this predicts large places
//                 better. It is worked out in stages, and each stage drops seeds: a look at the whole units of one colour,
//                 as on a chess board, without the blurs' outer columns; all points on whole units; all points.
//                 With kMinSpreads the quick looks at the sides' spreads come first here too.
// The GPU gates compute exactly this; gate_on_cpu() is the plain version and their reference in tests/.
#include "biome.hpp"
#include "seed_walk.hpp"
#include <functional>
#include "smooth_table.hpp"

namespace gate {

using biome::kNoise, biome::kGateBlur, biome::kSharpness;

constexpr bool kSoft = kSharpness > 0;
constexpr float kScale = biome::kGateScale;               // of a soft maximum's tables
constexpr float kLowestCut = biome::kLowestAmplitude;     // of the seeds' amplitudes
constexpr bool kRanked = true, kOnCards = true;           // seeds differ in amplitude; graphics cards can gate them
// What main.cpp and tests/compare_gate.cpp ask of either gate: here the cards finish it, and there are no limits.
constexpr bool kPairs = true, kScoreAfterCard = false;
constexpr double kWithinLimits = 1;
inline bool score(Seed &, float) { return true; }
// Of the amplitude, between a card and the processor. A soft maximum adds up to 72 table entries, each rounded to 1 / kScale;
// with kSharpness 0 only the order of the last additions differs.
constexpr float kCardTolerance = kSoft ? 1e-3f : 1e-6f;
// How much the pool's cut sinks at a time: about a quarter of the step in which the number of seeds changes by a factor e.
constexpr float kCutStep = kSoft ? .004f : .0015f;
constexpr int kPoints = 512 * 512, kWholePoints = kPoints / 4, kLookPoints = kPoints / 8;    // read by the stages of a soft maximum

constexpr uint32_t phase_limit(float max_phase) { return max_phase < 1 ? uint32_t(double(max_phase) * 4294967296.) : ~0u; }
constexpr uint32_t kPhaseLimit[2] = {phase_limit(kNoise[0].max_phase), phase_limit(kNoise[1].max_phase)};
static_assert(kNoise[0].max_phase < .5 && (kNoise[1].max_phase < .5 || kNoise[1].max_phase == 1));

// The names of the two noises and of their lowest octaves.
constexpr worldgen::Words kName[2] = {worldgen::kNoiseTable[kNoise[0].noise].name,
                                      worldgen::kNoiseTable[kNoise[1].noise].name};
constexpr worldgen::Words kLowestName[2] = {worldgen::kNoiseTable[kNoise[0].noise].level[0].name,
                                            worldgen::kNoiseTable[kNoise[1].noise].level[0].name};
// What the lowest octaves are multiplied with: the octave's part of its noise, times the noise's weight.
constexpr float kWeight[2] = {kNoise[0].weight * float(worldgen::lowest_weight(kNoise[0].noise)),
                              kNoise[1].weight * float(worldgen::lowest_weight(kNoise[1].noise))};
constexpr float size_of(float weight) { return weight < 0 ? -weight : weight; }
// A sum of table entries is at most twice its bias, and the bias at most 1.104 times the weight (smooth::Slice::build).
static_assert(!kSoft || 2 * 1.104f * (size_of(kWeight[0]) + size_of(kWeight[1])) * kScale < 65536);

template <int Noise> HOST_DEVICE inline Random noise_sides(Fork world) {
    constexpr worldgen::Words name = kName[Noise];
    return sides_of(world, name);
}
template <int Noise> HOST_DEVICE inline uint32_t next_side_distance(Random &sides) {
    constexpr worldgen::Words octave = kLowestName[Noise];
    const uint64_t a = sides.next(), b = sides.next();
    return phase_distance(a ^ octave.a, b ^ octave.b);
}
template <int Noise> HOST_DEVICE inline bool phase_fits(Fork world) {
    constexpr uint32_t limit = kPhaseLimit[Noise];
    if (limit == ~0u) return true;
    Random sides = noise_sides<Noise>(world);
    const uint32_t d = next_side_distance<Noise>(sides);
    return d <= limit && d + next_side_distance<Noise>(sides) <= limit;
}

// Sum of the terms in biome::kScore. The cards add each term first, so their sums can differ in the last bits: a seed right at
// kMinScore may fall either way.
float phase_score(Fork world);

// Random numbers of a noise's lowest octave on one side.
template <int Noise> HOST_DEVICE inline Random side_random(Fork world, int side) {
    constexpr worldgen::Words octave = kLowestName[Noise];
    Random sides = noise_sides<Noise>(world);
    if (side) sides.next(), sides.next();
    const uint64_t a = sides.next(), b = sides.next();
    return Random(a ^ octave.a, b ^ octave.b);
}

// Score of a side of a soft maximum from the sum of exp(kSharpness * value) over `points` of its points.
HOST_DEVICE inline float score_of(float total, int points) { return logf(total * float(kPoints / points)) / (kSoft ? kSharpness : 1); }

// The amplitude of one seed, or 0 if the gate drops it at this cut.
float amplitude_of(uint64_t seed, float min_amplitude);

// Appends the seeds at walk positions [start, start + count) with at least this amplitude. count: a multiple of kRun.
// Once stopped() becomes true it leaves out the rest. slack lowers the cuts of all stages, to compare with a card that rounds
// differently.
void gate_on_cpu(uint64_t start, uint64_t count, float min_amplitude, std::vector<Seed> &out,
                 const std::function<bool()> &stopped = [] { return false; }, float slack = 0);

}  // namespace gate
