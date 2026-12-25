// The places found without a graphics card must lead to the known patches. And wherever the starts of a place lie, which differs with
// a card's places, the search must get from its coarse fills to the whole patch.
//   test_band tests/known_finds.csv    lines of seed,x,z,..., x and z in blocks, well inside the patch
#include "known_patch.hpp"
#include <cstdio>

namespace {

// Returns from how many of 64 places around the patch, their starts shifted against each other, the search does not report it. 0 if
// it does so from none: then the coarse fill reads the patch too small for this target, wherever it starts.
int lost(worldgen::World &world, const KnownPatch &patch) {
    constexpr int kSide = 8, kShift = 16;                 // quarts
    const double size = patch.area.blocks(KnownPatch::kStep);
    bool found = false;
    SearchCounters counters;
    // The target is just too large for an exact fill, which takes the most time.
    Searcher searcher(nullptr, counters, [&] { return 1.02 * size / biome::kSizes.exact; },
                      [&](const Patch &p) { found |= p.step4 > .99 * size; });
    const Point middle{(patch.area.low.x + patch.area.high.x) / 2, (patch.area.low.z + patch.area.high.z) / 2};
    int lost = 0;
    for (int i = 0; i < kSide * kSide; i++) {
        found = false;
        searcher.start_world();
        searcher.search_places(world, {{0, {(middle.x & ~15) + i % kSide * kShift, (middle.z & ~15) + i / kSide * kShift}}});
        lost += !found;
    }
    return lost < kSide * kSide ? lost : 0;
}

}  // namespace

int main(int, char **argv) {
    FILE *file = fopen(argv[1], "r");
    if (!file) return perror(argv[1]), 2;
    places::BandFinder finder;
    int patches = 0, missed = 0;
    for (char line[256]; fgets(line, sizeof line, file);) {
        long long seed;
        int x, z;
        if (sscanf(line, "%lld,%d,%d", &seed, &x, &z) != 3) continue;    // the header
        worldgen::World world{uint64_t(seed)};
        const places::FastCells cells(world);
        const KnownPatch patch(cells, {x >> 2, z >> 2});
        const std::vector<places::Place> &places = finder.run(world, [] { return false; });
        const auto place = std::find_if(places.begin(), places.end(), [&](const auto &p) { return patch.reached_from(p); });
        const bool found = patch.area.count && place != places.end();
        printf("%lld: %zu places, ", seed, places.size());
        if (found)
            printf("number %td leads to the patch, share %.4f\n", place - places.begin() + 1,
                   std::ldexp(place->share, -places::kShareBits));
        else
            puts("none leads to the patch");
        const int shifts_lost = patch.area.count ? lost(world, patch) : 0;
        if (shifts_lost) printf("%lld: lost from %d of 64 places around it\n", seed, shifts_lost);
        patches++, missed += !found || shifts_lost;
    }
    fclose(file);
    return missed || !patches;
}
