#pragma once
// The seed gate of a biome with kOnCards (gate.hpp) on a graphics card: first its limits, which take random numbers only, then with
// kPairs the stages of pair_score.hpp. What the CUDA and the OpenCL version share; both run the kernels of gate.cl.
#include "gpu/backend.hpp"
#include "pair_score.hpp"

namespace gpu {

static_assert(gate::kOnCards);

// Constants of gate.cl
constexpr uint64_t K_SEED_XOR = worldgen::kSeedXor, K_GOLDEN = worldgen::kGolden;
constexpr int K_LIMITS = int(gate::kLimits.size()), K_RUN = gate::kRun, K_COLUMNS = gate::kColumns, K_BINS = gate::kBins;
constexpr float K_FALLOFF = gate::kFalloff, K_SCALE = gate::kScale;

// gate::kLimits as gate.cl declares them.
struct CardLimits {
    struct Limit {
        gate::OctaveName name;
        uint32_t low, high;                               // of a side's distance, or of both together, as phase_distance() gives it
        uint32_t of_sum, unused;
    } of[K_LIMITS];
};
constexpr CardLimits kCardLimits = [] {
    CardLimits out{};
    for (int i = 0; i < K_LIMITS; i++) {
        const biome::OffsetLimit &l = gate::kLimits[i];
        const uint32_t bound = uint32_t(double(l.limit < 0 ? -l.limit : l.limit) * 0x1p32);
        out.of[i] = {gate::name_of(l.noise, l.octave), l.limit < 0 ? bound : 0, l.limit < 0 ? 1u << 31 : bound, l.of_sum, 0};
    }
    return out;
}();

class CardGate : public Gate {
public:
    uint64_t max_batch() const override { return max_batch_; }
    void run(uint64_t start, uint64_t count, float min_amplitude, std::vector<gate::Seed> &out) override;

protected:
    static constexpr unsigned kLaunch = 1 << 16;          // seeds per launch of the stages
    static constexpr size_t kLatticeBytes = 288;          // struct Lattice in gate.cl
    const uint64_t max_batch_;
    const unsigned capacity_;                             // seeds in each of the two lists, which hold seeds and scores

    // free: bytes of card memory that nothing else uses. largest: of one buffer.
    CardGate(uint64_t free, uint64_t largest);

    virtual void begin() {}                               // of a batch, in the thread that runs it
    virtual void clear_count() = 0;
    virtual unsigned count() = 0;                         // seeds found since then; more than capacity_ if some did not fit
    virtual void limit(uint64_t first_run, unsigned runs) = 0;    // the seeds within the limits go to list 0
    // A stage for `n` seeds of a list from `first` on; those that reach min_score go to the other list.
    virtual void stage(const gate::PairStage &stage, float min_score, int list, unsigned first, unsigned n) = 0;
    virtual void read(int list, std::vector<uint64_t> &seeds, std::vector<float> &scores) = 0;    // as many as fit into both
};

}  // namespace gpu
