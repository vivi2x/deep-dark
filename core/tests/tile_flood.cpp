// The fills on tiles against the plain ones: the same cells from the same starts, all over the world and at its border. Where
// coarse ones differ, a cell so close to a bound that rounding decides must be among the cells: it can link a whole lobe to a
// patch. The fills of step 1 are compared with World::cell and have to be the same everywhere. So have single exact tiles, half of
// them where a noise crosses a bound, and the noises behind them must be as accurate as kNearBound demands. After a fill of step 1
// the questions about single points (counted, can_start, inner_point) must have the right answers.
//   test_tiles [WORLDS=8] [STARTS=40]
#include "fast_cells.hpp"
#include "tile_flood.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <set>

namespace {

// Returns how many cells of `tiles` exact tiles differ from World::cell.
long compare_exact(worldgen::World &world, const places::FastCells &cells, worldgen::Random &random, int tiles, long &beside) {
    const biome::Rule rule(world);
    const auto side = [&](int x, int z) {
        const worldgen::World::Shifted p = world.shifted(x, z);
        return rule.margin(p.x, p.z);
    };
    constexpr int kInside = worldgen::kBorder - 5000;
    long wrong = 0;
    for (int t = 0; t < tiles; t++) {
        int x = int(random.bounded(2 * kInside)) - kInside, z = int(random.bounded(2 * kInside)) - kInside;
        if (t & 1) {                                      // to the edge of the biome or a cell that the tree decides
            int length = 0;
            const float start = side(x, z);
            while (length < 4096 && side(x + length, z) == start) length += 16;
            for (int back = 0; back < 16 && side(x + length - 1, z) != start; back++) length--;
            x += length;
        }
        x &= ~7, z &= ~7;
        const TileMasks masks = cells.exact_tile(x, z);
        for (int i = 0; i < 64; i++) {
            const worldgen::Cell cell = world.cell(x + i % 8, z + i / 8);
            wrong += (masks.counted >> i & 1) != (cell == worldgen::Cell::Counted) ||
                     (masks.crossed >> i & 1) != (cell == worldgen::Cell::Crossed);
            beside += side(x + i % 8, z + i / 8) == 0;
        }
    }
    return wrong;
}

// Returns how many answers about single points are wrong after a fill of step 1 from `from`; `area` has the points it counted.
long wrong_answers(worldgen::World &world, const places::FastCells &cells, worldgen::Random &random, TileFlood &tiles,
                   const std::set<std::pair<int, int>> &area, const FloodArea &box, Point from) {
    constexpr int kPoints = 500, kAround = 32, kMargin = 4;
    const auto within = [&](int x, int z) { return area.count({x, z}) > 0; };
    const auto somewhere = [&](int low, int high) { return low - kAround + int(random.bounded(high - low + 2 * kAround)); };
    long wrong = 0;
    for (int i = 0; i < kPoints; i++) {
        const int x = somewhere(box.low.x, box.high.x), z = somewhere(box.low.z, box.high.z);
        if (std::max(std::abs(x), std::abs(z)) > worldgen::kBorder) continue;
        const bool free = world.cell(x, z) == worldgen::Cell::Counted && !tiles.filled(x, z);
        wrong += tiles.counted(x, z) != within(x, z);
        wrong += tiles.can_start(cells, x, z) != free;
    }
    const auto well_inside = [&](int x, int z) {
        for (int b = -kMargin; b <= kMargin; b++)
            for (int a = -kMargin; a <= kMargin; a++)
                if (!within(x + a, z + b)) return false;
        return true;
    };
    const Point inner = tiles.inner_point(from, kMargin);
    if (!well_inside(inner.x, inner.z))                   // right only if no point is
        wrong += inner.x != from.x || inner.z != from.z ||
                 std::any_of(area.begin(), area.end(), [&](const auto &p) { return well_inside(p.first, p.second); });
    return wrong;
}

// The largest error of the noises at the shifted places, in floats against the game's doubles.
double largest_error(worldgen::World &world, worldgen::Random &random, int tiles) {
    const places::Noises noise(world);
    const worldgen::FastShift shift(world.noise(worldgen::Offset));
    double largest = 0;
    for (int t = 0; t < tiles; t++) {
        const int x = (int(random.bounded(2 * worldgen::kBorder)) - worldgen::kBorder) & ~7;
        const int z = (int(random.bounded(2 * worldgen::kBorder)) - worldgen::kBorder) & ~7;
        const worldgen::TilePoints points = shift.points(x, z);
        const auto compare = [&](const auto &fast, worldgen::NoiseId id) {
            simd::Floats value[8] = {};
            for (int k = 0; k < fast.kParts; k++) fast.add_points(k, x, z, points, 255, value);
            for (int i = 0; i < 64; i++) {
                const worldgen::World::Shifted p = world.shifted(x + i % 8, z + i / 8);
                largest = std::max(largest, std::fabs(world.noise(id).sample(p.x, p.z) - double(value[i / 8][i % 8])));
            }
        };
        compare(noise.temperature, places::kOrder[0]), compare(noise.humidity, places::kOrder[1]);
        compare(noise.weirdness, places::kOrder[2]), compare(noise.erosion, places::kOrder[3]);
        compare(noise.continentalness, places::kOrder[4]);
    }
    return largest;
}

}  // namespace

int main(int argc, char **argv) {
    const int worlds = argc > 1 ? atoi(argv[1]) : 8, starts = argc > 2 ? atoi(argv[2]) : 40;
    constexpr int kReach = 4800;                          // quarts; larger areas are left out
    long fills = 0, large = 0, wrong = 0, rounded = 0, clipped = 0, answers = 0;    // answers: wrong ones
    long exact_wrong = 0, beside = 0;                     // beside: compared cells that the biome tree decides
    double plain_time = 0, tile_time = 0, largest = 0, error = 0;
    constexpr int kExactTiles = 2000, kErrorTiles = 200;
    const auto seconds = [](auto &&run) {
        const auto start = std::chrono::steady_clock::now();
        run();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    worldgen::Random random(20261223);
    Flood plain;
    for (int w = 0; w < worlds; w++) {
        worldgen::World world(random.next());
        const places::FastCells cells(world);
        const biome::Rule rule(world);
        const auto exact = [&](const int *x, const int *z, int n) {
            CellMasks masks{};
            for (int i = 0; i < n; i++) {
                const worldgen::Cell cell = world.cell(x[i], z[i]);
                masks.counted |= (cell == worldgen::Cell::Counted) << i, masks.crossed |= (cell == worldgen::Cell::Crossed) << i;
            }
            return masks;
        };
        exact_wrong += compare_exact(world, cells, random, kExactTiles, beside);
        error = std::max(error, largest_error(world, random, kErrorTiles));
        for (const int step : {biome::kFillStep, std::min(4, biome::kFillStep), 1}) {
            const Flood::Neighbours neighbours = step == 1 ? Flood::Four : Flood::Eight;
            const auto rough = [&](const int *x, const int *z, int n) { return cells.rough(x, z, n, step); };
            TileFlood tiles(step);
            for (int s = 0, tries = 0; s < (step == 1 ? starts / 4 : starts) && tries < 100000; tries++) {
                int x = int(random.bounded(2 * worldgen::kBorder)) - worldgen::kBorder;
                const int z = (int(random.bounded(2 * worldgen::kBorder)) - worldgen::kBorder) / step * step;
                if (s % 4 == 0) x = (x < 0 ? -1 : 1) * (worldgen::kBorder - int(random.bounded(64)));
                x = x / step * step;
                if (step == 1 ? !tiles.can_start(cells, x, z) : !world.roughly_counts(x, z) || tiles.filled(x, z)) continue;
                s++;
                FloodArea a, b;
                plain_time += seconds([&] {
                    a = step == 1 ? plain.run_eight(exact, x, z, step, kReach, neighbours)
                                  : plain.run_eight(rough, x, z, step, kReach, neighbours);
                });
                tile_time += seconds([&] { b = tiles.run(cells, x, z, kReach, neighbours); });
                if (a.cut_off || b.cut_off) { clipped++; continue; }    // their windows differ by up to a tile
                std::set<std::pair<int, int>> differ;     // in one of the two only
                long unfilled = 0;
                plain.each_counted([&](int px, int pz) { differ.emplace(px, pz); });
                if (step == 1) answers += wrong_answers(world, cells, random, tiles, differ, a, {x, z});
                tiles.each_counted([&](int px, int pz) {
                    if (!differ.erase({px, pz})) differ.emplace(px, pz);
                    unfilled += !tiles.filled(px, pz);
                });
                const auto bounds = [](const FloodArea &f) { return std::array{f.low.x, f.high.x, f.low.z, f.high.z}; };
                const auto beside_bound = [&](const std::pair<int, int> &p) { return rule.margin(p.first, p.second) == 0; };
                const bool same = !unfilled && (differ.empty() ? a.count == b.count && bounds(a) == bounds(b) : step > 1 &&
                                                std::any_of(differ.begin(), differ.end(), beside_bound));
                fills++, wrong += !same, rounded += same && !differ.empty();
                large += a.blocks(step) >= 1e6, largest = std::max(largest, a.blocks(step));
                if (!same) printf("world %d, step %d, start %d %d: %.0f plain, %.0f on tiles\n", w, step, x, z, a.blocks(step),
                                  b.blocks(step));
            }
        }
    }
    printf("%ld fills of %s, %ld from 1 M on, the largest %.1f M: %ld wrong, %ld with a rounded cell (%ld left the window); "
           "%.2f s plain, %.2f s on tiles; %ld wrong answers about points\n",
           fills, biome::kName, large, largest / 1e6, wrong, rounded, clipped, plain_time, tile_time, answers);
    // The game cuts a climate value to 1/10000, so that much of kNearBound is spoken for.
    const bool accurate = error < double(places::kNearBound) - 1e-4;
    printf("%d exact tiles, %ld cells beside a bound: %ld cells wrong; noises off by at most %.6f%s\n", worlds * kExactTiles, beside,
           exact_wrong, error, accurate ? "" : ", too much");
    return wrong || !fills || answers || exact_wrong || !beside || !accurate;
}
