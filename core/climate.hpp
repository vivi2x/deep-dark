#pragma once
// From climate values to a biome: the game's terrain spline and biome parameter tree.
#include "fast_noise.hpp"
#include "spline.hpp"
#include "worldgen_data.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <span>

namespace worldgen {

constexpr int kBorder = 7499996;                          // last quart used inside the world border
using Climate = int64_t[6];                               // T, H, C, E, depth, W, each times 10000

// A biome's rule is only trusted where its margin is larger than this. Closer to a tie the tree decides.
constexpr float kSafeMargin = 0.002f;
// Widens the bounds of a rule. Without it a rounding difference or the left-out position shift can break a link that is only
// one or two points wide, and with it a large patch. Exact answers stay exact: the tree decides so close to a bound.
constexpr float kLinkSlack = 2e-4f;
static_assert(kLinkSlack < kSafeMargin / 2);

// ---- the game's biome parameter tree
// Squared distance from the climate to a node's box.
inline int64_t distance_to(const TreeNode &node, const Climate &q) {
    int64_t sum = 0;
    for (int i = 0; i < 6; i++) {
        const int64_t d = std::max({node.low[i] - q[i], q[i] - node.high[i], int64_t(0)});
        sum += d * d;
    }
    return sum;
}
// Depth first, as the game searches: into a child only if it is strictly nearer than the best leaf so far.
inline void search_tree(const TreeNode &node, const Climate &q, int64_t &best, int &biome) {
    for (int i = node.first; i < node.first + node.children; i++) {
        const TreeNode &child = biome_tree[i];
        const int64_t d = distance_to(child, q);
        if (d >= best) continue;
        if (child.children) search_tree(child, q, best, biome);
        else best = d, biome = child.biome;
    }
}
// The biome of the box nearest to the climate. Where several are equally near, the order of 26.2's tree decides.
inline int tree_biome(const Climate &q) {
    int64_t best = std::numeric_limits<int64_t>::max();
    int biome = 0;
    search_tree(biome_tree[0], q, best, biome);
    return biome;
}

// ---- what a quart is to the measurement of a biome
enum class Cell : uint8_t { Other, Crossed, Counted };     // the tables hold these numbers
// The game's river, frozen river and the weirdness, times 10000, up to which its rivers run.
constexpr int kRiver = 7, kFrozenRiver = 11, kRiverWeirdness = 500;

// Counted: the biome is there. Crossed, for a biome that crosses rivers: a river, or one of also_crossed, in the weirdness of
// rivers, where the biome would be just outside of it on the same side. A patch runs through such cells without counting them.
// The list of the largest biomes is measured by this rule (MC-Measure); it is not one of the game's.
inline Cell cell_of(const Climate &q, int biome, bool crosses_rivers, std::span<const int> also_crossed) {
    const int there = tree_biome(q);
    if (there == biome) return Cell::Counted;
    const int64_t weirdness = q[5];
    if (!crosses_rivers || std::abs(weirdness) > kRiverWeirdness) return Cell::Other;
    if (there != kRiver && there != kFrozenRiver && std::find(also_crossed.begin(), also_crossed.end(), there) == also_crossed.end())
        return Cell::Other;
    Climate beside;
    std::copy(q, q + 6, beside);
    beside[5] = weirdness < 0 ? -kRiverWeirdness - 1 : kRiverWeirdness + 1;    // 0 belongs to the positive side
    return tree_biome(beside) == biome ? Cell::Crossed : Cell::Other;
}

}  // namespace worldgen
