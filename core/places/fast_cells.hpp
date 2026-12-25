#pragma once
// What cells are to the measurement, eight at a time for Flood::run_eight, 64 at a time for TileFlood.
#include "flood.hpp"
#include <algorithm>
#include <bit>
#ifdef WITH_DEPTH
#include "shape_cells.hpp"
#endif

namespace places {

#ifdef WITH_DEPTH
using FastCells = worldgen::ShapeCells;
#else

class FastCells {
public:
    explicit FastCells(worldgen::World &world) : world_(world), noise_(world), shift_(world.noise(worldgen::Offset)) {}

    // Without the game's position shift. step: of the fill the points belong to, see kCoarseParts.
    CellMasks rough(const int *x, const int *z, int n, int step = 1) const {
        simd::Doubles px, pz;
        for (int i = 0; i < simd::kLanes; i++) px[i] = x[i], pz[i] = z[i];
        return find(px, pz, (1 << n) - 1, parts_at(step));
    }
    // The same at the 8 x 8 points (x + i * step, z + j * step).
    TileMasks rough_tile(int x, int z, int step) const {
        uint64_t unsure = 0;
        return tile<false>([&](const auto &noise, int k, unsigned rows, simd::Floats(&sum)[8]) {
            noise.add_tile(k, x, z, step, rows, sum);
        }, unsure, parts_at(step));
    }
    // Exactly the game's answer for the 8 x 8 quarts from (x, z): near a bound the biome tree decides.
    TileMasks exact_tile(int x, int z) const {
        const worldgen::TilePoints points = shift_.points(x, z);
        uint64_t unsure = 0;
        TileMasks masks = tile<true>([&](const auto &noise, int k, unsigned rows, simd::Floats(&sum)[8]) {
            noise.add_points(k, x, z, points, rows, sum);
        }, unsure, kLastParts);
        masks.counted &= ~unsure, masks.crossed &= ~unsure;
        for (; unsure; unsure &= unsure - 1) {
            const int i = __builtin_ctzll(unsure);
            const worldgen::Cell cell = world_.cell(x + i % 8, z + i / 8);
            masks.counted |= uint64_t(cell == worldgen::Cell::Counted) << i;
            masks.crossed |= uint64_t(cell == worldgen::Cell::Crossed) << i;
        }
        return masks;
    }

private:
    static constexpr int kLast = kNoises - 1, kFirstLook = 3;    // the last noise, and its first part after which a look can pay
    static constexpr int kLastParts = decltype(Noises::continentalness)::kParts;
    // With a kBand a coarse fill takes the last noise without the octaves whose lattice cells are no wider than its step: they
    // are half of the time and change the sizes little.
    static constexpr int kCoarseParts = !biome::kBand.used() ? kLastParts : 2 * (9 - std::countr_zero(unsigned(biome::kFillStep)));
    static_assert(!biome::kBand.used() || biome::kFillStep > 4, "the 4-quart fill needs all octaves");
    static constexpr int parts_at(int step) { return step == biome::kFillStep ? kCoarseParts : kLastParts; }
    worldgen::World &world_;
    const Noises noise_;
    const worldgen::FastShift shift_;
    const RuleTable &table_ = rule_table();

    // left: the points that are asked for.
    CellMasks find(const simd::Doubles &x, const simd::Doubles &z, int left, int last_parts) const {
        simd::Ints cell{};
        const auto narrow = [&]<int Noise>(const FullNoise<Noise> &noise) {
            if (!table_.needs(Noise)) return true;
            simd::Floats value{};
            for (int k = 0; k < noise.kParts; k++) value += noise.part(k, x, z);
            cell += level_of(Noise, value) * kStride[Noise];
            left &= simd::mask_of(simd::gather(table_.possible[Noise].data(), cell) != 0);
            return left != 0;
        };
        if (!narrow.template operator()<0>(noise_.temperature) || !narrow.template operator()<1>(noise_.humidity) ||
            !narrow.template operator()<2>(noise_.weirdness) || !narrow.template operator()<3>(noise_.erosion)) return {0, 0};

        // The last noise only as far as the answer can still change.
        const auto &noise = noise_.continentalness;
        simd::Floats value{};
        simd::Ints last = cell;
        for (int k = 0; k < last_parts; k++) {
            value += noise.part(k, x, z);
            if (k < kFirstLook) continue;
            last = cell + level_of(kLast, value);
            if (!(left & can_change(value, last, noise.rest(k + 1) - noise.rest(last_parts)))) break;
        }
        return masks_of(last, left);
    }
    // For 64 points: add(noise, k, rows, sum) adds part k of a noise at each of them, for these rows at least. unsure (only if Exact):
    // those too close to a bound that matters. last_parts: how many parts of the last noise count.
    template <bool Exact, class Add>
    TileMasks tile(const Add &add, uint64_t &unsure, int last_parts) const {
        int left[8];
        std::fill(left, left + 8, 255);
        simd::Ints cell[8] = {};
        const auto rows = [](const int (&masks)[8]) {
            unsigned some = 0;
            for (int j = 0; j < 8; j++) some |= unsigned(masks[j] != 0) << j;
            return some;
        };
        const auto narrow = [&]<int Noise>(const FullNoise<Noise> &noise) {
            if (!table_.needs(Noise)) return true;
            simd::Floats value[8] = {};
            const unsigned open = rows(left);
            for (int k = 0; k < noise.kParts; k++) add(noise, k, open, value);
            for (int j = 0; j < 8; j++) {
                if (Exact) unsure |= uint64_t(left[j] & near_bound(Noise, value[j])) << 8 * j;
                cell[j] += level_of(Noise, value[j]) * kStride[Noise];
                left[j] &= simd::mask_of(simd::gather(table_.possible[Noise].data(), cell[j]) != 0);
            }
            return rows(left) != 0;
        };
        if (!narrow.template operator()<0>(noise_.temperature) || !narrow.template operator()<1>(noise_.humidity) ||
            !narrow.template operator()<2>(noise_.weirdness) || !narrow.template operator()<3>(noise_.erosion)) return {0, 0};

        const auto &noise = noise_.continentalness;
        simd::Floats value[8] = {};
        simd::Ints last[8];
        std::copy(cell, cell + 8, last);
        unsigned open = rows(left);
        const float left_out = noise.rest(last_parts);
        for (int k = 0; k < last_parts && open; k++) {
            add(noise, k, open, value);
            if (k < kFirstLook || k % 2 == 0) continue;   // one look per octave: they take time too
            for (int j = 0; j < 8; j++) {
                if (!(open >> j & 1)) continue;
                last[j] = cell[j] + level_of(kLast, value[j]);
                const int changes = left[j] & can_change(value[j], last[j], noise.rest(k + 1) - left_out + (Exact ? kNearBound : 0));
                if (!changes) open &= ~(1u << j);
                else if (Exact && k == last_parts - 1) unsure |= uint64_t(changes) << 8 * j;
            }
        }
        TileMasks out{0, 0};
        for (int j = 0; j < 8; j++) {
            const CellMasks row = masks_of(last[j], left[j]);
            out.counted |= uint64_t(row.counted) << 8 * j, out.crossed |= uint64_t(row.crossed) << 8 * j;
        }
        return out;
    }
    // Whether the last noise can still change the answer when its missing parts are at most `rest`.
    int can_change(const simd::Floats &value, const simd::Ints &cell, float rest) const {
        return simd::mask_of(value - rest < simd::gather(table_.same_from.data(), cell)) |
               simd::mask_of(value + rest >= simd::gather(table_.same_to.data(), cell));
    }
    CellMasks masks_of(const simd::Ints &cell, int left) const {
        const simd::Ints found = simd::gather(reinterpret_cast<const uint8_t *>(table_.cell.data()), cell);
        return {left & simd::mask_of(found == int(worldgen::Cell::Counted)), left & simd::mask_of(found == int(worldgen::Cell::Crossed))};
    }
    static simd::Ints level_of(int noise, const simd::Floats &value) {
        simd::Ints level{};
        for (int k = 0; k < kBounds[noise]; k++) level -= value >= kBound[noise][k];
        return level;
    }
    static int near_bound(int noise, const simd::Floats &value) {
        simd::Ints near{};
        for (int k = 0; k < kBounds[noise]; k++) near |= (value > kBound[noise][k] - kNearBound) & (value < kBound[noise][k] + kNearBound);
        return simd::mask_of(near);
    }
};
#endif

}  // namespace places

using MeasureCells = places::FastCells;                   // of this style, for the measurer
