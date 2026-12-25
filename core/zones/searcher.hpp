#pragma once
// Searches one world for large areas of the biome, from the world scan down to a fine flood fill. The measurer has the last word on sizes.
#include "fast_cells.hpp"
#include "gpu/cards.hpp"
#include "point_set.hpp"
#include "search_counters.hpp"
#include "tile_flood.hpp"
#include "zones.hpp"
#include <cstdio>
#include <functional>
#include <memory>
#include <string>

constexpr char kAreas[] = "zones";                        // SearchCounters::areas

// Size cuts in blocks^2 for a size to look for, from biome::kSizes.
struct SizeCuts {
    double zone, rest, window, look, coarse, step8, step4, candidate, log;
    explicit SizeCuts(double target)
        : zone(biome::kSizes.zone * target), rest(biome::kSizes.rest * target),
          window(biome::kSizes.window.least * target), look(biome::kSizes.look * target), coarse(biome::kSizes.coarse * target),
          step8(biome::kSizes.step8 * target), step4(biome::kSizes.step4 * target),
          candidate(biome::kSizes.candidate * target), log(biome::kSizes.log * target) {}
};

struct Patch {
    static constexpr char kHeader[] = "seed,x,z,site_score,zone,step16,step8,fine";
    scan::Site site{};                                    // best point of the world scan
    double zone = 0;                                      // blocks^2
    double step16 = 0, step8 = 0, fine = 0;               // flood fills, 0 if not done or no use
    Point at{};                                           // well inside once fine reaches the candidate size
    std::string line(int64_t seed) const {
        char text[160];
        snprintf(text, sizeof text, "%lld,%d,%d,%.3f,%.0f,%.0f,%.0f,%.0f", static_cast<long long>(seed), at.x * 4 + 2,
                 at.z * 4 + 2, site.score, zone, step16, step8, fine);
        return text;
    }
};

// How far the area's box reaches from a point.
inline int reach_from(const FloodArea &area, Point p) {
    return std::max({p.x - area.low.x, area.high.x - p.x, p.z - area.low.z, area.high.z - p.z});
}

// Without the points between, a coarser fill can join pieces that a finer one finds apart. This fills from `start` and then from the
// coarser fill's other points until one piece reaches `least` or holds most of the area, and gives the largest. `start` becomes a
// point of it, and it counts as cut off if any fill was: what one closed, a later one no longer reaches. `radius` tells how
// far a fill from a point may go.
template <class Cells, class Radius>
FloodArea largest_piece(const Cells &cells, const TileFlood &coarser, TileFlood &finer, int step, double least,
                        Flood::Neighbours neighbours, Radius &&radius, Point &start) {
    constexpr int kMaxFills = 30, kMaxTries = 600;
    std::vector<Point> points;
    coarser.each_counted([&](int x, int z) { points.push_back({x, z}); });
    const double enough = std::min(least, .5 * coarser.blocks());
    FloodArea largest;
    bool cut_off = false;
    Point from = start;
    for (int i = 0, fills = 0; i < kMaxTries && fills < kMaxFills; i++) {
        if (finer.can_start(cells, from.x, from.z)) {
            const FloodArea area = finer.run(cells, from.x, from.z, radius(from), neighbours);
            fills++;
            cut_off |= area.cut_off;
            if (area.count > largest.count) largest = area, start = from;
            if (largest.blocks(step) >= enough) break;
        }
        if (points.empty()) break;
        from = points[worldgen::mix(uint64_t(i)) % points.size()];
    }
    largest.cut_off = cut_off;
    return largest;
}

// Large patches can hang together by links that coarse steps only see at a corner. So the coarse fills go over corners, and because
// that can join several patches, the last fill does not. It takes 2-quart steps, and every quart where those fall short although
// the 4-quart fill is large enough: few links are that thin, and an exact fill takes much longer.
//   This tries 8-quart and 4-quart fills from `start` and then from the 16-quart fill's other cells. Each piece that is large
// enough gets the last fill, from the point that `snap` makes of one of its points for a step, until one reaches the candidate
// size: then `start` is a point of it and the result that fill, else none once the cells left are too few. patch.step8 and
// patch.fine are the largest seen, patch.at lies in the piece of patch.fine, without one in that of patch.step8.
struct FillSet {
    TileFlood step16{16}, step8{8}, step4{4}, step2{2}, exact{1};
};
template <class Cells, class Snap>
const TileFlood *find_piece(const Cells &cells, FillSet &fills, const FloodArea &area, const SizeCuts &cuts, Snap &&snap, Point &start,
                            Patch &patch) {
    constexpr int kMaxMargin = 8000;                      // a thin link can lead far out of the coarse fill's box
    auto &[step16, step8, step4, step2, exact] = fills;
    const auto last = [&](Point from, const TileFlood &coarser, TileFlood &fine, int step) {
        const Point first = snap(from, step);
        Point inside;
        FloodArea piece;
        // Few pieces need a wide window, and an exact fill of one is slow: widen it until no fill is cut off.
        for (int margin = 96;; margin = std::min(4 * margin, kMaxMargin)) {
            fine.clear();
            inside = first;
            piece = largest_piece(cells, coarser, fine, step, cuts.candidate, Flood::Four,
                                  [&](Point p) { return reach_from(area, p) + margin; }, inside);
            if (!piece.cut_off || margin == kMaxMargin) break;
        }
        const double blocks = piece.blocks(step);
        if (blocks > patch.fine) patch.fine = blocks, patch.at = inside;
        if (blocks < cuts.candidate) return false;
        start = inside;
        return true;
    };
    std::vector<Point> left;
    step16.each_counted([&](int x, int z) { left.push_back({x, z}); });
    Point at = start;
    while (true) {
        const double blocks = step8.run(cells, at.x, at.z, reach_from(area, at) + kMaxMargin, Flood::Eight).blocks(8);
        if (blocks > patch.step8) {
            patch.step8 = blocks;
            if (!patch.fine) patch.at = at;
        }
        if (blocks >= cuts.step8) {
            Point inside = at;
            const auto radius = [&](Point p) { return reach_from(area, p) + kMaxMargin; };
            // If the last fill of one 4-quart piece falls short, the 8-quart fill may hold another.
            while (largest_piece(cells, step8, step4, 4, cuts.step4, Flood::Eight, radius, inside).blocks(4) >= cuts.step4) {
                const TileFlood &coarser = step4.counted(inside.x, inside.z) ? step4 : step8;    // the piece's own cells, if the last
                if (last(inside, coarser, step2, 2)) return &step2;
                if (coarser.blocks() >= cuts.candidate && last(inside, coarser, exact, 1)) return &exact;
            }
        }
        // Tiles of different steps round differently: the start may count in the coarse fill only, and has to go too.
        std::erase_if(left, [&](Point p) { return (p.x == at.x && p.z == at.z) || step8.counted(p.x, p.z); });
        if (left.empty() || double(left.size()) * 16 * 16 * 16 < cuts.coarse) return nullptr;
        at = left[left.size() / 2];
    }
}

// One per thread.
class Searcher {
public:
    // Only the gate of this style runs on graphics cards.
    static constexpr bool kUsesCard = false;
    static double memory(int threads, bool) { return threads * 100e6; }    // bytes that they need at most, about
    static bool prepare(int, const std::function<bool()> &) { return true; }
    struct Cards { static bool empty() { return true; } };
    static std::string open(Cards &, const gpu::Card &) { return {}; }

    // target() is the size to look for in blocks^2. It is asked before every flood fill, so finds of other threads count at
    // once; infinity ends the search of a world. report() gets every patch of at least SizeCuts::log.
    Searcher(Cards *, SearchCounters &counters, std::function<double()> target, std::function<void(const Patch &)> report)
        : counters_(counters), target_(std::move(target)), report_(std::move(report)) {}

    void search(uint64_t seed);

private:
    SizeCuts cuts_{0};
    SearchCounters &counters_;
    const std::function<double()> target_;
    const std::function<void(const Patch &)> report_;
    scan::WorldScan scan_;
    zones::ZoneFinder finder_;
    static constexpr int kSquare = 256;                   // for PointSet: one flood fill per square is enough, even if a small
                                                          // one left part of it open
    PointSet covered_{kSquare};
    TileFlood look_{64};
    FillSet fills_;

    void cover(const TileFlood &fill) { fill.each_counted([&](int x, int z) { covered_.insert({x, z}); }); }
    void search_zone(worldgen::World &world, const zones::FastCells &cells, zones::Zone &zone);
    void refine(worldgen::World &world, const zones::FastCells &cells, const FloodArea &area, Patch &patch);
    static Point nearest_exact(worldgen::World &world, Point p, int spacing);
};
