#pragma once
// Buffer sizes of the graphics card gates for one batch: expected survivors plus a margin.
#include "gate.hpp"

namespace gpu {

constexpr uint64_t kMinBatch = 1ULL << 28;                // every card must have memory for this much
// Seeds that reach the lowest amplitude. Flower forest passes 3.2 of 100,000, so 137,000 of a full batch of 2^32.
constexpr unsigned kMaxPassed = 1 << 19;
constexpr double phase_pass(double max_phase) { return max_phase < 1 ? 2 * max_phase * max_phase : 1; }
constexpr double kPhasePass = phase_pass(gate::kNoise[0].max_phase) * phase_pass(gate::kNoise[1].max_phase);    // share of all seeds
constexpr unsigned phase_capacity(uint64_t batch) { return unsigned(double(batch) * kPhasePass * 1.05) + 65536; }
constexpr unsigned score_capacity(uint64_t batch) {
    const unsigned expected = unsigned(double(batch) * kPhasePass * biome::kScorePass * 2) + 4096;
    return expected < phase_capacity(batch) ? expected : phase_capacity(batch);
}

// Bytes per seed after the score: the seeds with a number each, in two lists that the stages of the amplitude fill in turn.
constexpr uint64_t kScoredBytes = 8 + 2 * (8 + 4);

}  // namespace gpu
