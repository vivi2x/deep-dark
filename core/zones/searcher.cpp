#include "searcher.hpp"

using biome::kAxis, worldgen::World, zones::Zone;

void Searcher::search(uint64_t seed) {
    cuts_ = SizeCuts(target_());
    World world(seed);
    const worldgen::WorldNoise noise0 = world.low_octaves(kAxis[0].noise, kAxis[0].octaves);
    const worldgen::WorldNoise noise1 = world.low_octaves(kAxis[1].noise, kAxis[1].octaves);
    std::vector<Zone> &zones = finder_.run(world, noise0, noise1, scan_.run(noise0, noise1), cuts_.zone);
    if (!std::isinf(target_())) counters_.seeds++;
    if (zones.empty()) return;
    const zones::FastCells cells(world);
    covered_.clear(), look_.clear(), fills_.step16.clear();
    for (Zone &zone : zones) {
        counters_.areas++;
        search_zone(world, cells, zone);
    }
}

// Flood fills from the points of a zone, likeliest first: by the area expected around them if the biome has a window, else by
// their own share. One zone can hold several patches.
void Searcher::search_zone(World &world, const zones::FastCells &cells, Zone &zone) {
    // The fills' reach from their start, in quarts, only has to exceed what any patch spans: twice the widest of the known
    // deep dark and dripstone finds (13605, a dripstone patch). A tile fill takes memory only where it goes.
    constexpr int kWidestFind = 13605, kRadius = 2 * kWidestFind, kMaxStarts = 4;
    if (biome::kSizes.window.reach) zones::rank_by_window(zone, biome::kSizes.window.reach);
    std::stable_sort(zone.points.begin(), zone.points.end(), [](const auto &a, const auto &b) { return a.rank > b.rank; });
    int starts = 0;
    for (const auto &point : zone.points) {
        const Point p = point.at;
        if (biome::kSizes.window.reach && point.rank < cuts_.window) return;
        if (covered_.contains(p) || !fills_.step16.can_start(cells, p.x, p.z)) continue;
        cuts_ = SizeCuts(target_());
        if (zone.blocks < cuts_.zone) return;
        // Where an earlier look went on to the 16-quart fill, that one may have left this point out: it gets its own.
        if (cuts_.look > 0 && look_.can_start(cells, p.x, p.z) && look_.run(cells, p.x, p.z, kRadius, Flood::Eight).blocks(64) < cuts_.look) {
            cover(look_);
            continue;
        }
        counters_.flood_fills++;
        const FloodArea area = fills_.step16.run(cells, p.x, p.z, kRadius, Flood::Eight);
        cover(fills_.step16);
        Patch patch{zone.site, zone.blocks, area.blocks(16), 0, 0, p};
        if (patch.step16 >= cuts_.log) {
            if (patch.step16 >= cuts_.coarse) refine(world, cells, area, patch);
            report_(patch);
        }
        if (++starts == kMaxStarts) break;
        if (biome::kSizes.rest > 0) {
            double rest = 0;                              // expected area that no fill has reached
            for (const auto &q : zone.points)
                if (!covered_.contains(q.at)) rest += q.share;
            if (rest * biome::kZoneStep * biome::kZoneStep * 16 < cuts_.rest) break;
        }
    }
}

// The finer fills of a 16-quart one.
void Searcher::refine(World &world, const zones::FastCells &cells, const FloodArea &area, Patch &patch) {
    fills_.step8.clear(), fills_.step4.clear();
    const auto snap = [&](Point p, int step) { return step == 1 ? nearest_exact(world, p, 3) : p; };
    Point start = patch.at;
    const TileFlood *last = find_piece(cells, fills_, area, cuts_, snap, start, patch);
    if (!last) return;
    // The measurement starts here, so the exact rule has to agree.
    patch.at = nearest_exact(world, last->inner_point(start, 4), 1);
    if (!world.counts(patch.at.x, patch.at.z)) patch.fine = 0;
}

// The position shift can move an edge over a point: this point, or one of 48 around it, where the exact rule holds. The
// point itself if there is none.
Point Searcher::nearest_exact(World &world, Point p, int spacing) {
    for (int i = 0; i < 49; i++) {
        const Point near{p.x + ((i + 3) % 7 - 3) * spacing, p.z + ((i / 7 + 3) % 7 - 3) * spacing};
        if (world.counts(near.x, near.z)) return near;
    }
    return p;
}
