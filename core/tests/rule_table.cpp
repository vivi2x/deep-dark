// The rule table of the place search against the biome tree, for climates that can occur where the biome is measured: on both
// sides of every bound, at every end of a range in the tree and from there to the largest value of each noise. At each of these
// weirdness values the depth goes over the range that it can have there: near 0 a cave biome would win at a weirdness that the
// ground never has at that depth.
// Noises that the table leaves out must make no difference anywhere, on their bounds neither. On the bounds of the others the
// search asks the tree itself.
// A kBand has to say the same as the table: nothing but T and C matters, and the biome is exactly what lies between its bounds.
#include "world.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>

using namespace places;

constexpr int kAxis[kNoises] = {0, 1, 5, 3, 2};           // of the table's noises in Climate
constexpr int kDepthAxis = 4, kWeirdness = 2;           // axis in Climate, noise of the table

struct Value { int64_t value; int cell; bool beyond; };   // cell: what its level adds to the table's index

// All ends of the tree's ranges on an axis that lie within from..to.
std::set<int64_t> range_ends(int axis, int64_t from, int64_t to) {
    std::set<int64_t> ends;
    for (const worldgen::TreeNode &node : worldgen::biome_tree)
        for (int64_t end : {node.low[axis], node.high[axis]})
            if (!node.children && end >= from && end <= to) ends.insert(end);
    return ends;
}

std::vector<Value> values_of(int noise, float reach, bool left_out) {
    std::set<int64_t> bounds, all;
    for (int k = 0; k < kBounds[noise]; k++) bounds.insert(std::lround(kBound[noise][k] * 10000));
    const int64_t last = std::lround(std::ceil(reach * 10000)), low = *bounds.begin(), high = *bounds.rbegin();
    const int steps = noise == kWeirdness ? 10 : 2;
    for (int k = 1; k <= steps; k++) all.insert({low + (-last - low) * k / steps, high + (last - high) * k / steps});
    for (int64_t bound : bounds) all.insert({bound - 1, bound, bound + 1});
    for (int64_t end : range_ends(kAxis[noise], -last, last)) all.insert(end);
    if (noise == kWeirdness) all.insert({-6667, 6667});   // the ground is highest there
    std::vector<Value> values;
    for (int64_t value : all) {
        if (!left_out && bounds.count(value)) continue;
        const int level = left_out ? 0 : int(std::distance(bounds.begin(), bounds.upper_bound(value)));
        values.push_back({value, level * kStride[noise], value < low - 1 || value > high + 1});
    }
    return values;
}

// Whether the finder in band_finder.hpp can serve this biome.
bool band_fits(const RuleTable &table) {
    constexpr biome::Band band = biome::kBand;
    constexpr int kT = 0, kC = 4;
    // The level that begins at a bound of the table, or -1 for any other value.
    const auto level_from = [](int noise, float value) {
        const int level = level_of(noise, value);
        return level && kBound[noise][level - 1] == value ? level : -1;
    };
    const int low_t = level_from(kT, band.low_t), high_t = level_from(kT, band.high_t);
    const int low_c = level_from(kC, band.low_c), high_c = level_from(kC, band.high_c);
    if (low_t < 0 || high_t < 0 || low_c < 0 || high_c < 0) return puts("kBand: a bound that the game's table does not have"), false;
    if (table.decides != (1u << kT | 1u << kC)) return puts("kBand: other noises than T and C decide, or not both of them"), false;
    for (int t = 0; t <= kBounds[kT]; t++)
        for (int c = 0; c <= kBounds[kC]; c++) {
            const bool inside = t >= low_t && t < high_t && c >= low_c && c < high_c;
            const bool counted = table.cell[t * kStride[kT] + c * kStride[kC]] == worldgen::Cell::Counted;
            if (inside != counted) return printf("kBand: wrong at level %d of T, %d of C\n", t, c), false;
        }
    return true;
}

int main() {
    const RuleTable &table = rule_table();
    worldgen::World world(1);                             // the largest values are the same in every world
    const Noises noise(world);
    const float reach[kNoises] = {noise.temperature.rest(0), noise.humidity.rest(0), noise.weirdness.rest(0),
                                  noise.erosion.rest(0), noise.continentalness.rest(0)};
    std::vector<Value> values[kNoises];
    for (int n = 0; n < kNoises; n++) values[n] = values_of(n, reach[n], !table.needs(n));

    // Depths at each weirdness: the range over a grid of the other two noises, with a margin.
    std::vector<std::set<int64_t>> depths;
    int64_t highest = INT64_MIN, lowest = INT64_MAX;
    for (const Value &w : values[kWeirdness]) {
        constexpr int kSteps = 100;
        float shallow = -INFINITY, deep = INFINITY;
        for (int c = -kSteps; c <= kSteps; c++)
            for (int e = -kSteps; e <= kSteps; e++) {
                const float depth = worldgen::terrain_depth(reach[4] * c / kSteps, reach[3] * e / kSteps, w.value / 1e4f, biome::kHeight);
                shallow = std::max(shallow, depth), deep = std::min(deep, depth);
            }
        const int64_t top = std::lround(shallow * 10000) + 100, bottom = std::lround(deep * 10000) - 100;
        depths.push_back(range_ends(kDepthAxis, bottom, top));
        depths.back().insert({bottom, (bottom + top) / 2, top});
        highest = std::max(highest, top), lowest = std::min(lowest, bottom);
    }

    long total = 0, errors = 0, errors_beyond = 0;
    for (const Value &t : values[0])
        for (const Value &h : values[1])
            for (const Value &w : values[2])
                for (const Value &e : values[3])
                    for (const Value &c : values[4])
                        for (int64_t depth : depths[&w - values[kWeirdness].data()]) {
                            const worldgen::Climate q = {t.value, h.value, c.value, e.value, depth, w.value};
                            const worldgen::Cell expected = worldgen::cell_of(q, biome::kId, biome::kCrossesRivers, biome::kAlsoCrossed);
                            total++;
                            if (table.cell[t.cell + h.cell + w.cell + e.cell + c.cell] == expected) continue;
                            errors_beyond += t.beyond || h.beyond || w.beyond || e.beyond || c.beyond;
                            if (errors++ < 5)
                                printf("T %ld H %ld W %ld E %ld C %ld depth %ld: tree %d\n", long(q[0]), long(q[1]), long(q[5]),
                                       long(q[3]), long(q[2]), long(depth), worldgen::tree_biome(q));
                        }
    printf("%s, %ld climates, depth %.2f to %.2f, left out:", biome::kName, total, lowest / 1e4, highest / 1e4);
    for (int n = 0; n < kNoises; n++)
        if (!table.needs(n)) printf(" %c", "THWEC"[n]);
    printf("%s; errors %ld, of these beyond the last bounds %ld\n", table.decides == (1u << kNoises) - 1 ? " none" : "", errors,
           errors_beyond);
    const bool band = !biome::kBand.used() || band_fits(table);
    return errors || !band;
}
