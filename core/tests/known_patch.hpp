#pragma once
// A known patch, and whether the search gets from a place into it.
#include "point_set.hpp"
#include "searcher.hpp"

struct KnownPatch {
    static constexpr int kStep = std::min(4, biome::kFillStep);
    FloodArea area;                                       // empty if the biome is not at the given point

    // at: in quarts, well inside the patch
    KnownPatch(const places::FastCells &cells, Point at) : cells_(cells) {
        const auto rough = [&](const int *x, const int *z, int n) { return cells.rough(x, z, n); };
        Flood flood;
        area = flood.run_eight(rough, at.x, at.z, kStep, Searcher::kReach, Flood::Eight);
        flood.each_counted([&](int x, int z) { points_.insert({x, z}); });
    }
    // Whether one of the starts of Searcher::search_place lies in it.
    bool reached_from(const places::Place &place) const {
        for (int i = 0; i < Searcher::kStarts * Searcher::kStarts; i++) {
            const Point start = Searcher::start(place, i % Searcher::kStarts, i / Searcher::kStarts);
            const int x[simd::kLanes] = {start.x}, z[simd::kLanes] = {start.z};
            if (points_.contains(start) && cells_.rough(x, z, 1, biome::kFillStep).counted) return true;
        }
        return false;
    }

private:
    const places::FastCells &cells_;
    PointSet points_{places::kPoint};
};
