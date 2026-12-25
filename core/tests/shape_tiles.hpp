#pragma once
// A biome's Shape at 8 x 8 points against the same rule at one point, all over the world, at its border and at the edge of the
// biome, and fills on tiles against the plain ones. Without the position shift, points where rounding decides may differ. Exact
// tiles have to agree with World::counts everywhere, and their margins must be as accurate as kSafeMargin demands.
#include "shape_cells.hpp"
#include "tile_flood.hpp"
#include <cstdio>
#include <set>

namespace {

constexpr float kRounding = 1e-4f;                        // of a margin
constexpr int kTiles = 1500, kInside = worldgen::kBorder - 5000;

int anywhere(worldgen::Random &random, int reach) { return int(random.bounded(2 * reach)) - reach; }

// A point on the lattice of `step`, for half of the calls beside a point where the answer changes.
Point pick(worldgen::World &world, worldgen::Random &random, int step, bool at_edge) {
    Point p{anywhere(random, kInside), anywhere(random, kInside)};
    if (at_edge) {
        const bool here = world.roughly_counts(p.x, p.z);
        for (int i = 0; i < 256 && world.roughly_counts(p.x, p.z) == here; i++) p.x += 16;
    }
    return {p.x & ~(8 * step - 1), p.z & ~(8 * step - 1)};
}

struct Result { long points = 0, inside = 0, wrong = 0, rounded = 0, near = 0; double error = 0; };

void compare_tiles(worldgen::World &world, worldgen::Random &random, Result &r) {
    const worldgen::ShapeCells cells(world);
    const biome::Rule rule(world);
    const worldgen::FastShift shift(world.noise(worldgen::Offset));
    for (int t = 0; t < kTiles; t++) {
        const int step = 1 << t % 5;
        const Point at = pick(world, random, step, t / 5 % 2);
        const uint64_t masks = step == 1 ? cells.exact_tile(at.x, at.z).counted : cells.rough_tile(at.x, at.z, step).counted;
        simd::Floats margin[8];
        if (step == 1) {
            const worldgen::TilePoints points = shift.points(at.x, at.z);
            rule.margins([&](const auto &noise, int k, unsigned rows, simd::Floats(&sum)[8]) {
                noise.add_points(k, at.x, at.z, points, rows, sum);
            }, margin);
        }
        for (int i = 0; i < 64; i++) {
            const int x = at.x + i % 8 * step, z = at.z + i / 8 * step;
            const bool counted = masks >> i & 1;
            r.points++, r.inside += counted;
            if (step > 1) {
                if (counted == world.roughly_counts(x, z)) continue;
                std::fabs(rule.margin(x, z)) < kRounding ? r.rounded++ : r.wrong++;
                continue;
            }
            r.wrong += counted != world.counts(x, z);
            const worldgen::World::Shifted p = world.shifted(x, z);
            const float exact = rule.margin(p.x, p.z);
            r.near += std::fabs(exact) <= worldgen::kSafeMargin;
            // Where parts of a noise are left out only the sign is known.
            if (std::fabs(exact) >= 2 * worldgen::kSafeMargin) continue;
            r.error = std::max(r.error, std::fabs(double(exact) - margin[i / 8][i % 8]));
        }
    }
}

// The answers for single points: the first n of eight, none for the others.
void compare_rough(worldgen::World &world, worldgen::Random &random, Result &r) {
    const worldgen::ShapeCells cells(world);
    for (int t = 0; t < kTiles; t++) {
        const Point at = pick(world, random, 16, t % 2);
        int x[8], z[8], expected = 0;
        for (int i = 0; i < 8; i++) x[i] = at.x + 16 * i, z[i] = at.z + 16 * (t % 8);
        const int n = 1 + int(random.bounded(8));
        for (int i = 0; i < n; i++) expected |= int(world.roughly_counts(x[i], z[i])) << i;
        r.points += n, r.wrong += cells.rough(x, z, n).counted != expected;
    }
}

struct Fills { long count = 0, wrong = 0, rounded = 0; double largest = 0; };

void compare_fills(worldgen::World &world, worldgen::Random &random, int starts, Fills &f) {
    constexpr int kReach = 4800;
    const worldgen::ShapeCells cells(world);
    const biome::Rule rule(world);
    Flood plain;
    for (const int step : {16, 8, 4, 1}) {
        const Flood::Neighbours neighbours = step == 16 ? Flood::Eight : Flood::Four;
        const auto counts = [&](int x, int z) { return step == 1 ? world.counts(x, z) : world.roughly_counts(x, z); };
        TileFlood tiles(step);
        for (int s = 0, tries = 0; s < (step == 1 ? 2 : starts) && tries < 20000; tries++) {
            int x = anywhere(random, worldgen::kBorder) / step * step;
            const int z = anywhere(random, worldgen::kBorder) / step * step;
            if (tries % 4 == 0) x = (x < 0 ? -1 : 1) * (worldgen::kBorder / step * step - int(random.bounded(4)) * step);
            if (!tiles.can_start(cells, x, z) || !counts(x, z)) continue;
            s++;
            const FloodArea a = plain.run(counts, x, z, step, kReach, neighbours), b = tiles.run(cells, x, z, kReach, neighbours);
            if (a.cut_off || b.cut_off) continue;         // their windows differ by up to a tile
            std::set<std::pair<int, int>> differ;         // in one of the two only
            plain.each_counted([&](int px, int pz) { differ.emplace(px, pz); });
            tiles.each_counted([&](int px, int pz) { if (!differ.erase({px, pz})) differ.emplace(px, pz); });
            // One rounded point can link a whole lobe to a patch.
            const bool by_rounding = step > 1 && std::any_of(differ.begin(), differ.end(), [&](const std::pair<int, int> &p) {
                return std::fabs(rule.margin(p.first, p.second)) < kRounding;
            });
            f.count++, f.rounded += by_rounding, f.wrong += !differ.empty() && !by_rounding;
            f.largest = std::max(f.largest, a.blocks(step));
        }
    }
}

// Prints what it found; false if anything is wrong.
bool compare_shape(int worlds, int starts) {
    worldgen::Random random(20261223);
    Result r;
    Fills f;
    for (int w = 0; w < worlds; w++) {
        worldgen::World world(random.next());
        compare_tiles(world, random, r);
        compare_rough(world, random, r);
        compare_fills(world, random, starts, f);
    }
    const bool accurate = r.error < double(worldgen::kSafeMargin) / 2;
    printf("%ld points, %ld %s: %ld wrong, %ld rounded; %ld exact ones near a tie, margins off by at most %.6f%s\n", r.points,
           r.inside, biome::kName, r.wrong, r.rounded, r.near, r.error, accurate ? "" : ", too much");
    printf("%ld fills, the largest %.1f M: %ld wrong, %ld with a rounded point\n", f.count, f.largest / 1e6, f.wrong, f.rounded);
    return !r.wrong && r.inside && r.near && accurate && !f.wrong && f.count;
}

}  // namespace
