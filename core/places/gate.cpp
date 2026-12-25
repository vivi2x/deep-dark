#include "gate.hpp"
#include "world_score.hpp"
#include <atomic>
#include <map>
#include <mutex>
#include <thread>

namespace gate {

bool within_limits(Fork world) {
    for (const biome::OffsetLimit &l : kLimits) {
        Random sides = sides_of(world, worldgen::kNoiseTable[l.noise].name);
        double distance = 0;
        for (int side = 0; side < 2; side++) {
            distance = next_distance(sides, l.octave) + (l.of_sum ? distance : 0);
            if (l.limit >= 0 ? distance > double(l.limit) : distance < -double(l.limit)) return false;
        }
    }
    return true;
}

bool score(Seed &seed, float min_amplitude) {
    seed.amplitude = world_score(fork_world(Random(seed.seed)), min_amplitude);
    return seed.amplitude >= min_amplitude;
}

void gate_on_cpu(uint64_t start, uint64_t count, float min_amplitude, std::vector<Seed> &out,
                 const std::function<bool()> &stopped, float slack) {
    min_amplitude -= slack;                               // the cuts of the earlier stages follow from this one
    walk(start, count, [&](uint64_t seed, Fork world) {
        if (!within_limits(world) || (kRanked && stopped())) return;    // a world score can take 20 ms
        if (const float score = world_score(world, min_amplitude); score >= min_amplitude) out.push_back({seed, score});
    });
}

std::vector<uint64_t> first_worlds(uint64_t start, uint64_t end, size_t wanted, int threads, const std::function<bool()> &stopped) {
    constexpr uint64_t kPiece = kRanked ? kRun : kRun * 64;    // small if a seed takes long: a piece begun is finished
    std::map<uint64_t, std::vector<Seed>> pieces;         // by position: every piece before the last one is complete
    std::mutex mutex;
    std::atomic<uint64_t> next{start};
    std::atomic<size_t> passed{0};
    {
        std::vector<std::jthread> pool;
        for (int t = 0; t < threads; t++) pool.emplace_back([&] {
            for (uint64_t at; passed < wanted && !stopped() && (at = next.fetch_add(kPiece)) < end;) {
                std::vector<Seed> seeds;
                gate_on_cpu(at, kPiece, kLowestCut, seeds, stopped);
                if (seeds.empty()) continue;
                std::lock_guard lock(mutex);
                passed += seeds.size();
                pieces[at] = std::move(seeds);
            }
        });
    }
    std::vector<uint64_t> out;
    for (const auto &[at, seeds] : pieces)
        for (const Seed &s : seeds)
            out.push_back(s.seed);
    return out;
}

}  // namespace gate
