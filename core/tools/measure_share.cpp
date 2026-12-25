// Measures biome::kShare, the table in a zone biome's share.hpp, and writes that header to standard output.
//   measure_share [WORLDS] [POINTS] [THREADS]
// In each of WORLDS worlds it takes POINTS random points, sorts them by the low octaves of the three noises of biome::kAxis, as
// the search does, and counts how many have the biome (World::roughly_counts). The same numbers give the same table, however
// many threads work on it.
#include "system.hpp"
#include "zones.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

namespace {

using biome::kAxis;
using worldgen::Random, worldgen::World, worldgen::kBorder;

constexpr uint64_t kSeeds = 0x5eed5a4e;                   // of the worlds; their points come from the seed and this
constexpr uint64_t kFewest = 32;                          // points; a bin with less is too uncertain and gets 0
constexpr int kBins = kAxis[0].bins * kAxis[1].bins * kAxis[2].bins;

// The first axis beyond the end that the biome avoids: low values with a positive weight of its noise, high ones with a negative
// one. No bin of the table is about these points, so they are not measured.
bool avoided(float value) {
    constexpr biome::ShareAxis axis = kAxis[0];
    if (axis.absolute) return false;
    return biome::kNoise[0].weight < 0 ? value >= axis.low + axis.bins * axis.width : value < axis.low;
}

struct Count { uint64_t points = 0, in_biome = 0; };

void measure(uint64_t seed, int points, std::vector<Count> &counts) {
    World world(seed);
    const zones::AxisNoise<0> noise0(world.low_octaves(kAxis[0].noise, kAxis[0].octaves));
    const zones::AxisNoise<1> noise1(world.low_octaves(kAxis[1].noise, kAxis[1].octaves));
    const zones::AxisNoise<2> noise2(world.low_octaves(kAxis[2].noise, kAxis[2].octaves));
    Random random(seed ^ kSeeds);
    const auto anywhere = [&] { return int(random.bounded(2 * kBorder + 1)) - kBorder; };
    for (int i = 0; i < points; i++) {
        const int x = anywhere(), z = anywhere();
        const float first = noise0(x, z);
        if (avoided(first)) continue;
        const int bin = (zones::bin<0>(first) * kAxis[1].bins + zones::bin<1>(noise1(x, z))) * kAxis[2].bins +
                        zones::bin<2>(noise2(x, z));
        counts[bin].points++;
        counts[bin].in_biome += world.roughly_counts(x, z);
    }
}

}  // namespace

int main(int argc, char **argv) {
    const int worlds = argc > 1 ? std::atoi(argv[1]) : 20000, points = argc > 2 ? std::atoi(argv[2]) : 20000;
    const int threads = argc > 3 ? std::atoi(argv[3]) : usable_threads();
    if (argc > 4 || worlds < 1 || points < 1 || threads < 1) {
        std::fprintf(stderr, "usage: measure_share [WORLDS] [POINTS] [THREADS]\n");
        return 2;
    }
    std::vector<Count> total(kBins);
    std::mutex mutex;
    std::atomic<int> next{0};
    const auto work = [&] {
        std::vector<Count> counts(kBins);
        for (int w; (w = next++) < worlds;) measure(worldgen::mix(kSeeds + uint64_t(w) * worldgen::kGolden), points, counts);
        const std::lock_guard lock(mutex);
        for (int i = 0; i < kBins; i++) total[i].points += counts[i].points, total[i].in_biome += counts[i].in_biome;
    };
    std::vector<std::thread> helpers;
    for (int t = 1; t < threads; t++) helpers.emplace_back(work);
    work();
    for (std::thread &helper : helpers) helper.join();

    std::printf("// Share of points at Y = %d that are %s, measured by core/tools/measure_share.cpp with %d worlds of %d points.\n"
                "// [axis 0][axis 1][axis 2], noises, octaves and bins as in kAxis. Bins with fewer than %d points are 0.\n"
                "#pragma once\n#include \"biome.hpp\"\nnamespace biome {\n"
                "inline constexpr float kShare[kAxis[0].bins][kAxis[1].bins][kAxis[2].bins] = {\n",
                biome::kHeight, biome::kName, worlds, points, int(kFewest));
    const Count *count = total.data();
    for (int i = 0; i < kAxis[0].bins; i++) {
        std::printf("{\n");
        for (int j = 0; j < kAxis[1].bins; j++) {
            std::printf("{");
            for (int k = 0; k < kAxis[2].bins; k++, count++) {
                if (k) std::printf(",");
                if (count->points < kFewest || !count->in_biome) std::printf("0");
                else std::printf("%.3ff", double(count->in_biome) / double(count->points));
            }
            std::printf("},\n");
        }
        std::printf("},\n");
    }
    std::printf("};\n}  // namespace biome\n");
}
