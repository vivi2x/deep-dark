#include "card_gate.hpp"

namespace gpu {

namespace {

constexpr uint64_t kMinBatch = 1ULL << 28;                // every card must have memory for this much
constexpr uint64_t kMostPerBatch = gate::kPairs ? 1ULL << 29 : Gate::kMaxBatch;

constexpr unsigned list_size(uint64_t batch) {            // expected seeds within the limits, plus a margin
    return unsigned(double(batch) * gate::kWithinLimits * 1.05) + 65536;
}
uint64_t largest_batch(uint64_t free, uint64_t largest) {
    uint64_t batch = kMostPerBatch;
    while (batch > kMinBatch && (24ULL * list_size(batch) > free || 8ULL * list_size(batch) > largest)) batch /= 2;
    return batch;
}

}  // namespace

CardGate::CardGate(uint64_t free, uint64_t largest) : max_batch_(largest_batch(free, largest)), capacity_(list_size(max_batch_)) {}

void CardGate::run(uint64_t start, uint64_t count_, float min_amplitude, std::vector<gate::Seed> &out) {
    begin();
    clear_count();
    limit(start / gate::kRun, unsigned(count_ / gate::kRun));
    int step = 0, list = 0;
    unsigned n = checked_count(step, count(), capacity_);
    for (const gate::PairStage &s : gate::kPairStages) {
        if (!n) return;
        clear_count();
        for (unsigned first = 0; first < n; first += kLaunch) stage(s, min_amplitude - s.gain, list, first, std::min(kLaunch, n - first));
        n = checked_count(++step, count(), capacity_);
        list = 1 - list;
    }
    if (!n) return;
    std::vector<uint64_t> seeds(n);
    std::vector<float> scores(n);
    read(list, seeds, scores);
    if (!gate::kPairs) std::fill(scores.begin(), scores.end(), gate::kRanked ? gate::kNoScore : 0);
    for (unsigned i = 0; i < n; i++) out.push_back({seeds[i], scores[i]});
}

}  // namespace gpu
