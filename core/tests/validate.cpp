// The world generation against Minecraft itself: climate, biome tree and the biome's fast rule, at the points of a
// reference file that core/tools/reference/ got from the game.
// The reference is 26.3, we follow 26.2, which the public list of largest biomes is measured with. Two known differences:
// 26.3 rounds in single precision, we calculate in double, so climate values can differ by 1 of 10000ths; and its biome tree
// has 19 instead of 6 children per node, which only decides between biomes that are exactly equally near. Both can move an
// area's size by single cells at its edge.
//   validate FILE     rows of seed,x,z, the six climate values and the biome; x, z in quarts at the biome's height
#include "world.hpp"
#include <cinttypes>
#include <cstdio>
#include <memory>

namespace {
constexpr double kMostOff = .03;                          // share of points with a noise 1 off; more means an error
constexpr double kMostTies = .005;                        // share of points with a tie settled otherwise; likewise
constexpr int kDepth = 4;   // the depth is flat over wide areas, so it is 1 off at many points at once: no share limit

// Whether a box of the biome is as near to the climate as the nearest of all.
bool among_nearest(const worldgen::Climate &q, int biome) {
    int64_t nearest = INT64_MAX, of_biome = INT64_MAX;
    for (const worldgen::TreeNode &node : worldgen::biome_tree) {
        if (node.children) continue;
        const int64_t distance = worldgen::distance_to(node, q);
        nearest = std::min(nearest, distance);
        if (node.biome == biome) of_biome = std::min(of_biome, distance);
    }
    return of_biome == nearest;
}
}

int main(int argc, char **argv) {
    using worldgen::Climate, worldgen::World;
    if (argc != 2) {
        std::fprintf(stderr, "usage: validate FILE\n");
        return 2;
    }
    std::FILE *file = std::fopen(argv[1], "r");
    if (!file) {
        std::perror(argv[1]);
        return 2;
    }
    long points = 0, in_biome = 0, rough = 0;
    long off = 0, deep = 0, ties = 0;                     // a noise differs by 1; only the depth does; settled otherwise
    long climate = 0, tree = 0, chain = 0, edge = 0;      // errors, but edge: the biome differs where the climate is off
    std::unique_ptr<World> world;                         // of the rows' seed; neighbouring rows share it
    int64_t seed = 0;
    char line[256];
    if (!std::fgets(line, sizeof line, file)) line[0] = 0;    // the header
    while (std::fgets(line, sizeof line, file)) {
        int64_t row_seed;
        int x, z, biome_there;
        Climate expected, actual;
        if (std::sscanf(line, "%" SCNd64 ",%d,%d,%" SCNd64 ",%" SCNd64 ",%" SCNd64 ",%" SCNd64 ",%" SCNd64 ",%" SCNd64 ",%d",
                        &row_seed, &x, &z, &expected[0], &expected[1], &expected[2], &expected[3], &expected[4], &expected[5],
                        &biome_there) != 10) {
            std::fprintf(stderr, "%s: cannot read %s", argv[1], line);
            return 2;
        }
        if (!world || row_seed != seed) {
            seed = row_seed;
            world = std::make_unique<World>(uint64_t(seed));
        }
        world->climate(x, z, actual);
        const bool wanted = biome_there == biome::kId;
        int64_t noise = 0, depth = 0;                     // the largest differences
        for (int i = 0; i < 6; i++) {
            int64_t &largest = i == kDepth ? depth : noise;
            largest = std::max(largest, std::abs(actual[i] - expected[i]));
        }
        const int ours = worldgen::tree_biome(expected);          // our tree with the game's values
        const bool settled = ours != biome_there && among_nearest(expected, biome_there);
        const int answer = settled ? ours : biome_there;          // what our chain has to say
        const bool same_biome = worldgen::tree_biome(actual) == answer && world->counts(x, z) == (answer == biome::kId);
        const int64_t largest = std::max(noise, depth);
        points++;
        in_biome += wanted;
        off += noise == 1;
        deep += !noise && depth == 1;
        ties += settled;
        climate += largest > 1;
        tree += ours != biome_there && !settled;
        (largest ? edge : chain) += !same_biome;
        rough += world->roughly_counts(x, z) != wanted;    // may differ
    }
    std::fclose(file);
    std::printf("%ld points (%ld %s): errors in climate %ld, tree %ld, climate to biome %ld\n"
                "a noise 1 off at %ld points, the depth alone at %ld (%ld of all these with another biome)\n"
                "ties settled otherwise %ld; without the position shift %ld differ\n",
                points, in_biome, biome::kName, climate, tree, chain, off, deep, edge, ties, rough);
    return !points || climate || tree || chain || off + climate > kMostOff * points || ties > kMostTies * points;
}
