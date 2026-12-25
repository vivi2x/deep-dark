#pragma once
// The plain flood fill, one point at a time: what the fills on tiles (tile_flood.hpp) are checked against, and bin/flood. It goes
// over the lattice points start + multiples of step that can be reached from the start through points of the area.
#include "world.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

struct Point { int x, z; };

// What a fill found.
struct FloodArea {
    uint64_t count = 0;                                   // of the points that were counted
    Point low{}, high{};                                  // lowest and highest corner round them; both the start if none
    bool cut_off = false;                                 // the window ended the fill before the area did

    double blocks(int step) const { return double(count) * step * step * 16; }    // step: quarts between the points
};

// Bit i: point i belongs to the area and counts, or only links its neighbours.
struct CellMasks { int counted, crossed; };
struct TileMasks { uint64_t counted, crossed; };          // of 8 x 8 points, bit 8 j + i

class Flood {
public:
    enum Neighbours { Four, Eight };

    // counts(x, z): whether the point belongs to the area. radius: most quarts from the start on each axis.
    template <class Counts> FloodArea run(const Counts &counts, int x0, int z0, int step, int radius, Neighbours neighbours) {
        const auto cells = [&](const int *x, const int *z, int n) {
            CellMasks masks{0, 0};
            for (int i = 0; i < n; i++) masks.counted |= int(bool(counts(x[i], z[i]))) << i;
            return masks;
        };
        return run_eight(cells, x0, z0, step, radius, neighbours);
    }

    // The same, asking for up to eight points at once: cells(x, z, n) is about the first n of the eight it gets.
    template <class Cells>
    FloodArea run_eight(const Cells &cells, int x0, int z0, int step, int radius, Neighbours neighbours) {
        start_ = {x0, z0}, step_ = step;
        chunks_.clear(), todo_.clear();
        FloodArea area{0, {x0, z0}, {x0, z0}, false};
        const int reach = radius / step * step;
        const auto reach_for = [&](int x, int z) {
            if (std::max(std::abs(x), std::abs(z)) > worldgen::kBorder) return;    // nothing beyond the world border
            if (std::abs(x - x0) > reach || std::abs(z - z0) > reach) {
                area.cut_off = true;
                return;
            }
            uint8_t &mark = mark_of((x - x0) / step, (z - z0) / step);
            if (mark) return;
            mark = kSeen;
            todo_.push_back({x, z});
        };
        reach_for(x0, z0);
        while (!todo_.empty()) {
            const int n = int(std::min(todo_.size(), size_t(8)));
            int x[8], z[8];
            for (int i = 0; i < 8; i++) {                 // those beyond n repeat one: cells() may work on all eight
                const Point p = todo_[todo_.size() - 1 - size_t(std::min(i, n - 1))];
                x[i] = p.x, z[i] = p.z;
            }
            todo_.resize(todo_.size() - size_t(n));
            const CellMasks masks = cells(x, z, n);
            for (int i = 0; i < n; i++) {
                if (!((masks.counted | masks.crossed) >> i & 1)) continue;
                if (masks.counted >> i & 1) {
                    mark_of((x[i] - x0) / step, (z[i] - z0) / step) = kCounted;
                    area.low.x = area.count ? std::min(area.low.x, x[i]) : x[i];
                    area.high.x = area.count ? std::max(area.high.x, x[i]) : x[i];
                    area.low.z = area.count ? std::min(area.low.z, z[i]) : z[i];
                    area.high.z = area.count ? std::max(area.high.z, z[i]) : z[i];
                    area.count++;
                }
                for (int b = -1; b <= 1; b++)                     // the eight round it, or those that share a side
                    for (int a = -1; a <= 1; a++)
                        if ((a || b) && (neighbours == Eight || !a || !b)) reach_for(x[i] + a * step, z[i] + b * step);
            }
        }
        return area;
    }

    // All of these are about the last fill.
    template <class F> void each_counted(F &&f) const {
        for (const auto &[key, chunk] : chunks_) {
            const int first_i = int32_t(key >> 32) * kSide, first_j = int32_t(key) * kSide;
            for (int k = 0; k < kSide * kSide; k++)
                if (chunk[k] == kCounted) f(start_.x + (first_i + k % kSide) * step_, start_.z + (first_j + k / kSide) * step_);
        }
    }
    bool counted(int x, int z) const {
        const int dx = x - start_.x, dz = z - start_.z;
        if (dx % step_ || dz % step_) return false;
        const int i = dx / step_, j = dz / step_;
        const auto chunk = chunks_.find(key_of(i, j));
        return chunk != chunks_.end() && chunk->second[index_of(i, j)] == kCounted;
    }
    // The counted point nearest to the start with `margin` lattice points each way all counted, else the start: a measurement can
    // safely begin there.
    Point inner_point(int margin) const {
        Point best = start_;
        int64_t nearest = std::numeric_limits<int64_t>::max();
        each_counted([&](int x, int z) {
            const int64_t dx = x - start_.x, dz = z - start_.z, distance = dx * dx + dz * dz;
            if (distance >= nearest) return;
            for (int b = -margin; b <= margin; b++)
                for (int a = -margin; a <= margin; a++)
                    if (!counted(x + a * step_, z + b * step_)) return;
            nearest = distance, best = {x, z};
        });
        return best;
    }

private:
    // A byte for each lattice point, in squares that are made when the fill gets there. Lattice point (i, j) is start + (i, j) step.
    static constexpr int kSide = 64;
    static constexpr uint8_t kSeen = 1, kCounted = 2;     // 0: not asked for
    std::unordered_map<uint64_t, std::array<uint8_t, kSide * kSide>> chunks_;
    std::vector<Point> todo_;                             // still to ask for
    Point start_{0, 0};
    int step_ = 1;

    static int chunk_of(int i) { return i >= 0 ? i / kSide : ~(~i / kSide); }
    static uint64_t key_of(int i, int j) { return uint64_t(uint32_t(chunk_of(i))) << 32 | uint32_t(chunk_of(j)); }
    static int index_of(int i, int j) { return (j & (kSide - 1)) * kSide + (i & (kSide - 1)); }
    uint8_t &mark_of(int i, int j) { return chunks_[key_of(i, j)][index_of(i, j)]; }
};
