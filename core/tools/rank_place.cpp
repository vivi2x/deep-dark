// What the place search sees of a known patch: the share of the biome in the best window that leads to it, and how many
// places of its world the search tries before that one. For kWide and kMinShare of a biome.hpp.
//   rank_place SEED X Z [LOWEST_SHARE = .7 times kMinShare]    X, Z in blocks, well inside the patch
#include "gate.hpp"
#include "tests/known_patch.hpp"
#include "system.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>

using places::Place;

int main(int argc, char **argv) {
    const double lowest = argc > 4 ? atof(argv[4]) : .7 * double(biome::kMinShare);
    if (argc < 4 || argc > 5 || lowest <= 0 || lowest > double(biome::kMinShare)) {
        fprintf(stderr, "rank_place SEED X Z [LOWEST_SHARE = .7 times kMinShare]      X, Z in blocks; LOWEST_SHARE: at most %.4f\n",
                double(biome::kMinShare));
        return 2;
    }
    const uint64_t seed = uint64_t(strtoll(argv[1], nullptr, 10));
    const Point at{int(strtol(argv[2], nullptr, 10) >> 2), int(strtol(argv[3], nullptr, 10) >> 2)};
    worldgen::World world(seed);
    const places::FastCells cells(world);
    const KnownPatch patch(cells, at);
    const FloodArea &area = patch.area;
    if (!area.count) {
        fprintf(stderr, "no %s at %d, %d\n", biome::kName, at.x * 4, at.z * 4);
        return 1;
    }
    printf("about %.2f million blocks^2, %d x %d blocks; the window has a sigma of %d blocks\n", area.blocks(KnownPatch::kStep) / 1e6,
           (area.high.x - area.low.x) * 4, (area.high.z - area.low.z) * 4, int(720 * biome::kWide));

    std::vector<float> parts;                             // of all window centres; the first is the search's own
    for (float part = biome::kFirstPass; parts.size() < 3 && part < .1f; part *= 10) parts.push_back(part);
    const std::vector<places::Calibration> first_passes = places::calibrations(parts, usable_threads(), [] { return false; });
    for (size_t i = 0; i < parts.size(); i++) {
        const auto card = places::open_best_scan(first_passes[i]);
        places::PlaceScan scan(card.get(), first_passes[i]);
        const std::vector<Place> &places = scan.run(world, lowest, [] { return false; });
        const auto share = [](const Place &p) { return std::ldexp(p.share, -places::kShareBits); };
        const auto searched = std::count_if(places.begin(), places.end(),
                                            [&](const Place &p) { return share(p) >= double(biome::kMinShare); });
        const auto place = std::find_if(places.begin(), places.end(), [&](const Place &p) { return patch.reached_from(p); });
        printf("first pass %g: %td places with a share of %.4f (kMinShare) and more; ", double(parts[i]), searched,
               double(biome::kMinShare));
        if (place == places.end()) {
            printf("none with %.4f and more leads to the patch\n", lowest);
            continue;
        }
        const auto rank = place - places.begin() + 1;
        printf("number %td leads to the patch, share %.4f\n", rank, share(*place));
        puts(i ? "The search misses it: kFirstPass is too small."
             : rank > searched ? "The search misses it: kMinShare is too high."
             : "The search gets there.");
        return 0;
    }
    printf("The search misses it.\n");
}
