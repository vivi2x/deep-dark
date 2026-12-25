#pragma once
// Which points have a biome with a Shape, 64 at a time for TileFlood.
#include "flood.hpp"

namespace worldgen {

class ShapeCells {
public:
    explicit ShapeCells(World &world) : world_(world), rule_(world), shift_(world.noise(Offset)) {}

    // The first n of eight points, without the game's position shift.
    CellMasks rough(const int *x, const int *z, int n, int /*step*/ = 1) const {
        CellMasks masks{};
        for (int i = 0; i < n; i++) masks.counted |= int(rule_.margin(x[i], z[i]) >= 0) << i;
        return masks;
    }
    // The 8 x 8 points (x + i * step, z + j * step), without the game's position shift.
    TileMasks rough_tile(int x, int z, int step) const {
        simd::Floats margin[8];
        rule_.margins([&](const auto &noise, int k, unsigned rows, simd::Floats(&sum)[8]) {
            noise.add_tile(k, x, z, step, rows, sum);
        }, margin);
        TileMasks masks{};
        for (int j = 0; j < 8; j++) masks.counted |= uint64_t(simd::mask_of(margin[j] >= 0)) << 8 * j;
        return masks;
    }
    // Exactly the game's answer for the 8 x 8 quarts from (x, z). Near a tie the biome tree decides.
    TileMasks exact_tile(int x, int z) const {
        const TilePoints points = shift_.points(x, z);
        simd::Floats margin[8];
        rule_.margins([&](const auto &noise, int k, unsigned rows, simd::Floats(&sum)[8]) {
            noise.add_points(k, x, z, points, rows, sum);
        }, margin);
        TileMasks masks{};
        uint64_t unsure = 0;
        for (int j = 0; j < 8; j++) {
            masks.counted |= uint64_t(simd::mask_of(margin[j] > kSafeMargin)) << 8 * j;
            unsure |= uint64_t(simd::mask_of(simd::magnitude(margin[j]) <= kSafeMargin)) << 8 * j;
        }
        for (; unsure; unsure &= unsure - 1) {
            const int i = __builtin_ctzll(unsure);
            masks.counted |= uint64_t(world_.counts(x + i % 8, z + i / 8)) << i;
        }
        return masks;
    }

private:
    World &world_;
    const biome::Rule rule_;
    const FastShift shift_;
};

}  // namespace worldgen
