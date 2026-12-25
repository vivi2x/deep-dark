#include "world.hpp"
#include <limits>

namespace places {

namespace {

// Middle of a level, times 10000; the outer levels just beyond the last bound.
int64_t middle(int noise, int level) {
    constexpr float kBeyond = .02f;
    const float *bound = &kBound[noise][0];
    const float low = level ? bound[level - 1] : bound[0] - kBeyond;
    const float high = level < kBounds[noise] ? bound[level] : bound[level - 1] + kBeyond;
    return std::lround((low + high) * 5000);
}

}  // namespace

#ifdef WITH_DEPTH
RuleTable::RuleTable() {
    static_assert(biome::kHeight < 256 && !biome::kCrossesRivers, "a Shape is for biomes below the ground, and says nothing of rivers");
    static_assert(kCells % simd::kLanes == 0);
    for (int i = 0; i < kCells; i += simd::kLanes) {
        simd::Floats climate[worldgen::kNoiseCount] = {};
        for (int n = 0; n < kNoises; n++)
            for (int lane = 0; lane < simd::kLanes && kBounds[n]; lane++)
                climate[kOrder[n]][lane] = float(middle(n, (i + lane) / kStride[n] % (kBounds[n] + 1))) / 10000;
        const int counted = simd::mask_of(biome::Rule::margin_for(climate) >= 0);
        for (int lane = 0; lane < simd::kLanes; lane++) cell[i + lane] = worldgen::Cell(counted >> lane & 1 ? 2 : 0);
    }
    for (const worldgen::Need &need : biome::Shape::kNeeds)
        for (int n = 0; n < kNoises; n++) decides |= uint32_t(kOrder[n] == need.noise) << n;
}
#else
RuleTable::RuleTable() {
    constexpr int64_t kSurface = -10000;                  // depth of a point far above the ground
    // Lower down, cave biomes can win: which noises matter would then depend on the depth. bin/rule_table checks it for this height.
    static_assert(biome::kHeight >= 256, "a biome measured below the ground needs a shape.hpp");
    for (auto &row : possible) row.fill(0);
    for (int i = 0; i < kCells; i++) {
        int level[kNoises], rest = i;
        for (int n = 0; n < kNoises; n++) level[n] = rest / kStride[n], rest %= kStride[n];
        const worldgen::Climate q = {middle(0, level[0]), middle(1, level[1]), middle(4, level[4]), middle(3, level[3]),
                                     kSurface, middle(2, level[2])};
        cell[i] = worldgen::cell_of(q, biome::kId, biome::kCrossesRivers, biome::kAlsoCrossed);
        for (int n = 0; n < kNoises; n++) decides |= uint32_t(cell[i] != cell[i - level[n] * kStride[n]]) << n;
        if (cell[i] == worldgen::Cell::Other) continue;
        for (int n = 0, prefix = 0; n < kNoises; n++) possible[n][prefix += level[n] * kStride[n]] = 1;
    }
    constexpr int kLast = kNoises - 1, kLevels = kBounds[kLast] + 1;
    constexpr float kNone = std::numeric_limits<float>::infinity();
    for (int i = 0; i < kCells; i++) {
        const int first = i / kLevels * kLevels, end = first + kLevels;
        int low = i, high = i;
        while (low > first && cell[low - 1] == cell[i]) low--;
        while (high + 1 < end && cell[high + 1] == cell[i]) high++;
        same_from[i] = low > first ? kBound[kLast][low - first - 1] : -kNone;
        same_to[i] = high + 1 < end ? kBound[kLast][high - first] : kNone;
    }
}

#endif

const RuleTable &rule_table() {
    static const RuleTable table;
    return table;
}

}  // namespace places
