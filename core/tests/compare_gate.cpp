// The gates on graphics cards against the processor version: same part of the walk, same seeds, same amplitudes.
//   compare_gate [POSITIONS] [START=9e18]
// Default: 2^28 positions for a gate without limits, else as many as hold about 60 seeds within them if the octaves were
// independent, 2^24 to 2^35. They are not: far more seeds than that pass several limits on one noise.
// A card sizes its buffers for its largest batch, 2^32 positions: only that many at once show that none overflows.
#include "gpu/backend.hpp"
#include "system.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <thread>

using Amplitudes = std::map<uint64_t, float>;
// Only the stages of a world score round. Where the search threads work it out, every seed within the limits is compared.
constexpr float kCut = gate::kScoreAfterCard ? -std::numeric_limits<float>::infinity() : gate::kLowestCut;
constexpr float kTolerance = gate::kPairs ? gate::kCardTolerance : 0;
constexpr uint64_t kPositions = gate::kWithinLimits == 1
                                    ? 1ULL << 28
                                    : uint64_t(std::clamp(60 / gate::kWithinLimits, double(1ULL << 24), double(1ULL << 35)));

static Amplitudes on_cpu(uint64_t start, uint64_t count, float slack) {
    const int threads = usable_threads();
    std::vector<std::vector<gate::Seed>> parts(threads);
    std::vector<std::thread> pool;
    const uint64_t share = count / threads / gate::kRun * gate::kRun;
    for (int i = 0; i < threads; i++)
        pool.emplace_back([&, i] {
            gate::gate_on_cpu(start + i * share, i + 1 < threads ? share : count - i * share, kCut, parts[i], [] { return false; }, slack);
        });
    Amplitudes all;
    for (int i = 0; i < threads; i++) {
        pool[i].join();
        for (const gate::Seed &s : parts[i]) all[s.seed] = s.amplitude;
    }
    return all;
}

int main(int argc, char **argv) {
    const uint64_t count = (argc > 1 ? strtoull(argv[1], nullptr, 10) : kPositions) >> 15 << 15;
    const uint64_t start = (argc > 2 ? strtoull(argv[2], nullptr, 10) : 9000000000000000000) >> 15 << 15;
    // Rounding can put a seed on either side of any stage's cut: a card must pass the seeds of `strict`, and only those of `loose`.
    Amplitudes strict, loose;                             // of the processor, once a card is there
    int gates = 0, failures = 0;
    for (auto open : {gpu::open_cuda_gate, gpu::open_opencl_gate}) {
        const auto gate = open(-1);
        if (!gate) continue;
        if (!gates++) {
            strict = on_cpu(start, count, -kTolerance);
            loose = kTolerance > 0 ? on_cpu(start, count, kTolerance) : strict;
            printf("processor: %zu to %zu seeds\n", strict.size(), loose.size());
        }
        std::vector<gate::Seed> out;
        for (uint64_t at = 0; at < count; at += gate->max_batch())
            gate->run(start + at, std::min(gate->max_batch(), count - at), kCut, out);
        if (gate::kScoreAfterCard) std::erase_if(out, [](gate::Seed &s) { return !gate::score(s, kCut); });    // as the search does
        Amplitudes actual;
        for (const gate::Seed &s : out) actual[s.seed] = s.amplitude;
        int wrong = int(out.size() - actual.size());
        float largest = 0;
        for (const auto &[seed, amplitude] : strict) wrong += !actual.count(seed);
        for (const auto &[seed, amplitude] : actual) {
            const auto it = loose.find(seed);
            if (it == loose.end()) wrong++;
            else largest = std::max(largest, std::abs(it->second - amplitude));
        }
        const bool ok = !wrong && largest <= kTolerance && !actual.empty();
        printf("%s: %zu seeds, %d wrong, amplitudes differ by at most %.6f: %s\n", gate->name().c_str(), actual.size(), wrong,
               largest, ok ? "ok" : "FAILED");
        failures += !ok;
    }
    if (!gates && !gpu::broken_cards) printf("no graphics card to compare with\n");
    return failures || gpu::broken_cards;
}
