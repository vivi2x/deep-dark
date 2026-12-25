// Place style below the ground: a biome's Shape against the biome tree, and the table of the place scan against the Shape.
// The Shape is asked on both sides of every end of a range in the tree and at even steps, up to the largest value of each noise,
// with the depth that the ground has there. Where it is clear the tree must agree, and outside the ranges of kNeeds the tree must
// never give the biome. The table is only an estimate: at random points it must give about as much of the biome as there is.
// The scan reads only the noises that the table calls deciding: these must be the ones that change its cells.
//   rule_table [WORLDS=200]
#include "world.hpp"
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

using namespace places;

constexpr int kAxis[kNoises] = {0, 1, 5, 3, 2};           // of the table's noises in Climate

// Ends of the tree's ranges, and `steps` even steps up to the largest value on either side of 0. Whole numbers of 1/10000.
std::vector<int64_t> values_of(int noise, float reach, int steps) {
    const int64_t last = std::lround(std::ceil(reach * 10000));
    std::set<int64_t> all;
    for (int k = -steps; k <= steps; k++) all.insert(last * k / steps);
    for (const worldgen::TreeNode &node : worldgen::biome_tree)
        for (int64_t end : {node.low[kAxis[noise]], node.high[kAxis[noise]]})
            if (!node.children && std::abs(end) <= last) all.insert({end - 1, end, end + 1});
    return {all.begin(), all.end()};
}

int main(int argc, char **argv) {
    const int worlds = argc > 1 ? atoi(argv[1]) : 200;
    worldgen::World any(1);                               // the largest values are the same in every world
    const Noises noise(any);
    const float reach[kNoises] = {noise.temperature.rest(0), noise.humidity.rest(0), noise.weirdness.rest(0), noise.erosion.rest(0),
                                  noise.continentalness.rest(0)};
    constexpr int kSteps[kNoises] = {1, 12, 24, 16, 24};
    std::vector<int64_t> values[kNoises];
    for (int n = 0; n < kNoises; n++) values[n] = values_of(n, reach[n], kSteps[n]);
    values[0] = {values[0].front(), -3000, 0, 3000, values[0].back()};    // it must make no difference

    long total = 0, inside = 0, ties = 0, errors = 0;
    for (int64_t c : values[4])
        for (int64_t e : values[3])
            for (int64_t w : values[2]) {
                const float depth = worldgen::terrain_depth(c / 1e4f, e / 1e4f, w / 1e4f, biome::kHeight);
                for (int64_t h : values[1]) {
                    float climate[worldgen::kNoiseCount] = {};
                    climate[worldgen::Humidity] = h / 1e4f, climate[worldgen::Weirdness] = w / 1e4f;
                    climate[worldgen::Erosion] = e / 1e4f, climate[worldgen::Continentalness] = c / 1e4f;
                    const float margin = biome::Rule::margin_for(climate);
                    bool possible = true;
                    for (const worldgen::Need &need : biome::Shape::kNeeds)
                        possible &= climate[need.noise] >= need.low && climate[need.noise] <= need.high;
                    if (std::fabs(margin) <= worldgen::kSafeMargin && possible) { ties++; continue; }
                    const int64_t t = values[0][size_t(total) % values[0].size()];    // in turn
                    const worldgen::Climate q = {t, h, c, e, int64_t(10000.f * depth), w};
                    const bool expected = worldgen::tree_biome(q) == biome::kId;
                    total++, inside += expected;
                    if (expected == (possible && margin > 0)) continue;
                    if (errors++ < 5)
                        printf("T %ld H %ld W %ld E %ld C %ld depth %.4f: tree %d, margin %.4f\n", long(t), long(h), long(w), long(e),
                               long(c), double(depth), worldgen::tree_biome(q), double(margin));
                }
            }
    printf("%s, %ld climates, %ld inside, %ld left to the tree: %ld wrong\n", biome::kName, total, inside, ties, errors);

    const RuleTable &table = rule_table();
    uint32_t deciding = 0;
    for (int i = 0; i < kCells; i++)
        for (int n = 0; n < kNoises; n++)
            deciding |= uint32_t(table.cell[i] != table.cell[i - i / kStride[n] % (kBounds[n] + 1) * kStride[n]]) << n;
    const bool same = deciding == table.decides;
    if (!same) printf("the noises that change the table are %#x, it says %#x\n", deciding, table.decides);

    worldgen::Random random(20261223);
    long points = 0, counted = 0, in_table = 0, both = 0;
    for (int i = 0; i < worlds; i++) {
        worldgen::World world(random.next());
        const Noises noises(world);
        const biome::Rule rule(world);
        for (int j = 0; j < 20000; j++, points++) {
            const int x = int(random.bounded(2 * worldgen::kBorder)) - worldgen::kBorder;
            const int z = int(random.bounded(2 * worldgen::kBorder)) - worldgen::kBorder;
            const float value[kNoises] = {0, noises.humidity(x, z), noises.weirdness(x, z), noises.erosion(x, z),
                                          noises.continentalness(x, z)};
            int cell = 0;
            for (int n = 0; n < kNoises; n++) cell += level_of(n, value[n]) * kStride[n];
            const bool is = rule.margin(x, z) >= 0, has = table.cell[cell] == worldgen::Cell::Counted;
            counted += is, in_table += has, both += is && has;
        }
    }
    const double most = double(std::max(counted, in_table)), ratio = double(in_table) / double(std::max(1l, counted));
    const bool close = counted && std::fabs(ratio - 1) < .03 && double(both) > .9 * most;
    printf("%ld random points, %ld inside: the table has %.4f times as many, %.2f%% of all are in both: %s\n", points, counted, ratio,
           100 * double(both) / std::max(1., most), close ? "ok" : "too few");
    return errors || !inside || !same || !close;
}
