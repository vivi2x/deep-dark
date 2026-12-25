#include "searcher.hpp"

using biome::kSizes;

void Searcher::search(uint64_t seed) {
    worldgen::World world(seed);
    start_world();
    const auto stopped = [&] { return std::isinf(target_()); };
    const auto find = [&]() -> const std::vector<places::Place> & {
        if constexpr (biome::kBand.used())
            if (!scan_) return band_.run(world, stopped);
        return scan_world(*scan_, world, stopped);
    };
    search_places(world, find());
    if (!stopped()) counters_.seeds++;
}

void Searcher::search_places(worldgen::World &world, const std::vector<places::Place> &places) {
    const places::FastCells cells(world);
    for (const places::Place &place : places) {
        if (std::isinf(target_())) return;
        counters_.areas++;
        if (coarse_.tiles() > kMostTiles) coarse_.clear();    // a patch may be filled again
        search_place(cells, place);
    }
}

void Searcher::search_place(const places::FastCells &cells, const places::Place &place) {
    constexpr int kStep = biome::kFillStep;
    for (int j = 0; j < kStarts; j++) {
        int x[simd::kLanes * 2], z[simd::kLanes * 2];     // a row of starts; two calls, so that one call never mixes rows
        for (int i = 0; i < simd::kLanes * 2; i++) {
            const Point p = start(place, i % kStarts, j);
            x[i] = p.x, z[i] = p.z;
        }
        // With all octaves, also where the coarse fill leaves some out: the 4-quart fill from the same start must not be empty.
        const int counted = cells.rough(x, z, simd::kLanes).counted
            | cells.rough(x + simd::kLanes, z + simd::kLanes, kStarts - simd::kLanes).counted << simd::kLanes;
        for (int i = 0; i < kStarts; i++) {
            const Point from{x[i], z[i]};
            if (!(counted >> i & 1) || coarse_.filled(from.x, from.z)) continue;
            const double target = target_();
            if (std::isinf(target)) return;
            counters_.flood_fills++;
            const FloodArea coarse = coarse_.run(cells, from.x, from.z, kReach, Flood::Eight);
            Patch patch{std::ldexp(place.share, -places::kShareBits), coarse.blocks(kStep), 0, 0, from};
            if (patch.coarse < kSizes.coarse * target) continue;
            FloodArea finer = finer_.run(cells, from.x, from.z, kReach, Flood::Eight);
            patch.step4 = finer.blocks(kFineStep);
            // The coarse fill can join a speck to a patch beside it: if the finer one got only the speck, other points of the coarse
            // one lead to the patch.
            const double enough = std::min(kSizes.step4 * target, .5 * patch.coarse);
            if (patch.step4 < enough) {
                constexpr int kMaxTries = 16;
                cells_.clear();
                coarse_.each_counted([&](int cx, int cz) { cells_.push_back({cx, cz}); });
                for (int k = 0; k < kMaxTries && patch.step4 < enough; k++) {
                    const Point other = cells_[worldgen::mix(uint64_t(k)) % cells_.size()];
                    if (!finer_.can_start(cells, other.x, other.z)) continue;
                    finer = finer_.run(cells, other.x, other.z, kReach, Flood::Eight);
                    patch.step4 = finer.blocks(kFineStep);
                }
            }
            if (patch.step4 < kSizes.step4 * target) continue;
            if (patch.step4 >= kSizes.exact * target) measure(cells, finer, patch);
            // Two coarse fills can lie in one patch. Equal exact sizes in one world mean that.
            if (patch.fine > 0) {
                if (std::find(measured_.begin(), measured_.end(), patch.fine) != measured_.end()) continue;
                measured_.push_back(patch.fine);
            }
            report_(patch);
        }
    }
}

// Exact fills. Without diagonals the patch can fall into pieces, so they start from several of its cells until one holds most
// of it.
void Searcher::measure(const places::FastCells &cells, const FloodArea &area, Patch &patch) {
    constexpr int kMaxFills = 30, kMaxTries = 600, kMaxReach = 8000;
    exact_.clear();
    cells_.clear();
    finer_.each_counted([&](int x, int z) { cells_.push_back({x, z}); });
    int fills = 0;
    for (int i = 0; i < kMaxTries && fills < kMaxFills && patch.fine < .5 * patch.step4; i++) {
        const Point start = cells_[worldgen::mix(uint64_t(i)) % cells_.size()];
        if (!exact_.can_start(cells, start.x, start.z)) continue;    // outside after the position shift, a crossed cell, or filled
        const Point low = area.low, high = area.high;
        int reach = std::max({start.x - low.x, high.x - start.x, start.z - low.z, high.z - start.z}) + 96;
        // A thin link can lead out of the 4-quart fill's box: widen the window until the patch fits.
        FloodArea fine = exact_.run(cells, start.x, start.z, reach, Flood::Four);
        while (fine.cut_off && reach < kMaxReach) {
            exact_.clear();
            fine = exact_.run(cells, start.x, start.z, reach = std::min(2 * reach, kMaxReach), Flood::Four);
        }
        fills++;
        if (fine.blocks(1) <= patch.fine) continue;
        patch.fine = fine.blocks(1);
        patch.at = exact_.inner_point(start, 4);
    }
}
