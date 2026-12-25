#pragma once
// The world score of a biome with kPairs (gate.hpp): what the processor (pair_score.cpp) and the cards (card_gate.hpp) share.
// Each term reads one octave, which repeats every 256 lattice units, at whole units. A side's window means go into a histogram,
// and the score of the term follows from the two histograms. Stages, from cheap to dear: every term from an eighth of the points
// ("look"), then every term from all points. A world is dropped as soon as a stage says that it cannot reach the cut.
//
// The window mean is linear in the gradients of the lattice corners, and along z every lattice column is the same sequence of 256
// hashes, shifted. So no blur passes are needed:
//   mean(x, z) = sum over dy < 2, d < kColumns of table[dy][d][(column[dy][x + d] + z) mod 256]
// with small tables of 16-bit integers, each with a bias that keeps it positive.
#include "gate.hpp"

namespace gate {

constexpr int kColumns = 7;                               // lattice columns under a window (error below .001)
constexpr float kFalloff = 1.f / 8;                       // of the window, for steps of half a unit: sigma is one unit
constexpr float kScale = 12000.f;                         // integer steps per noise unit in the tables
constexpr int kBins = 128;                                // of a histogram, for values from -1 to 1
constexpr int kPoints = 256 * 256, kLookPoints = kPoints / 8;    // of a side; a look takes z % 4 = x % 4 of every second x

// The exponent of a pair whose bins add up to `sum`.
constexpr float exponent(const biome::WorldTerm &t, int sum) {
    const float v = float(sum + 1) * (2.f / kBins) - 2.f;
    return t.linear * v + t.square * v * v;
}
constexpr float highest_exponent(const biome::WorldTerm &t) {    // the sums stay small without it
    float most = exponent(t, 0);
    for (int sum = 1; sum < 2 * kBins - 1; sum++) most = std::max(most, exponent(t, sum));
    return most;
}
// Score of a term: weight * (ln(sum of exp(exponent - highest) over all pairs) + this).
inline float log_offset(const biome::WorldTerm &t, int points) { return highest_exponent(t) - 2 * std::log(float(points)); }

struct PairStage {
    int term;                                             // number 0 starts a new score, the others add to it
    bool look;
    float gain;                                           // the score may lie this much below the cut
    constexpr int points() const { return look ? kLookPoints : kPoints; }
};
constexpr int kTerms = int(std::size(biome::kWorldScore));
constexpr auto kPairStages = [] {
    std::array<PairStage, kPairs ? 2 * kTerms : 0> out{};
    for (int i = 0; i < int(out.size()); i++) {
        const bool look = i < kTerms;
        const int term = look ? i : i - kTerms;
        out[i] = {term, look, (term + 1 < kTerms ? biome::kSecondTerm : 0) + (look ? biome::kLookGain : 0)};
    }
    return out;
}();
static_assert(!kPairs || kTerms <= 2);

// The names that an octave's random numbers come from: of its noise and of itself.
struct OctaveName { worldgen::Words noise, octave; };
constexpr OctaveName name_of(worldgen::NoiseId noise, int octave) {
    return {worldgen::kNoiseTable[noise].name, worldgen::kOctaveName[octave + 10]};
}
constexpr OctaveName name_of(const biome::WorldTerm &t) {
    return name_of(t.noise, worldgen::kNoiseTable[t.noise].level[0].octave);
}
constexpr float octave_weight(const biome::WorldTerm &t) { return float(worldgen::lowest_weight(t.noise)); }

// A finished sum must fit into 16 bits: an octave stays within 1.104, the bias as well.
static_assert(!kPairs || std::all_of(std::begin(biome::kWorldScore), std::end(biome::kWorldScore),
                          [](const biome::WorldTerm &t) { return t.weight > 0 && 2 * 1.104f * octave_weight(t) * kScale < 65536; }));

}  // namespace gate
