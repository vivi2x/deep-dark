#pragma once
// Flood fills on the lattice of all multiples of a step, in tiles of 8 x 8 points. They find what Flood finds, several times as
// fast: a noise costs less per point on a tile, and the fill works on 64-bit masks. The tiles of a world are kept, so a later fill
// does not ask for them again, and a patch that is filled once is not filled a second time.
//
// `cells` gives the TileMasks of a tile, each style has its own FastCells: rough_tile(x, z, step) for the points
// (x + i * step, z + j * step), and for step 1 exact_tile(x, z), if it has one. With step 1 and 4 neighbours a fill counts exactly
// the cells of the measurement. A tile's number says how many tiles were asked for before it since clear(), so `cells` can keep more about
// its points.
#include "flood.hpp"

class TileFlood {
public:
    explicit TileFlood(int step) : step_(step) {}
    void clear() { tiles_.clear(), touched_.clear(), generation_++; }
    size_t tiles() const { return tiles_.size(); }        // kept since clear(), about 100 bytes each
    // Calls f(x, z) for every counted point of the last fill.
    template <class F> void each_counted(F &&f) const {
        for (int k : touched_)
            for (uint64_t left = tiles_[k].last; left; left &= left - 1) {
                const int i = __builtin_ctzll(left);
                f((tiles_[k].x * 8 + i % 8) * step_, (tiles_[k].z * 8 + i / 8) * step_);
            }
    }
    // Size of the last fill.
    double blocks() const {
        double cells = 0;
        for (int k : touched_) cells += __builtin_popcountll(tiles_[k].last);
        return cells * step_ * step_ * 16;
    }
    // Calls f(tile number, x, z, counted points) for every tile of the last fill, with the tile's first point.
    template <class F> void each_tile(F &&f) const {
        for (int k : touched_) f(k, tiles_[k].x * 8 * step_, tiles_[k].z * 8 * step_, tiles_[k].last);
    }
    // Where a lattice point is kept: the number of its tile, and its bit there.
    struct Place { int tile, bit; };
    template <class Cells> Place place(const Cells &cells, int x, int z) {
        const int side = 8 * step_, tx = floor_div(x, side), tz = floor_div(z, side);
        return {tile(cells, tx, tz), bit(x, z, tx, tz)};
    }
    // Whether an earlier fill since clear() went over this lattice point.
    bool filled(int x, int z) const {
        const int side = 8 * step_, tx = floor_div(x, side), tz = floor_div(z, side);
        const Slot &s = slots_[find(tx, tz)];
        return s.generation == generation_ && tiles_[s.tile].filled >> bit(x, z, tx, tz) & 1;
    }
    // Whether the last fill counted this lattice point.
    bool counted(int x, int z) const {
        const int side = 8 * step_, tx = floor_div(x, side), tz = floor_div(z, side);
        const Slot &s = slots_[find(tx, tz)];
        return s.generation == generation_ && tiles_[s.tile].last >> bit(x, z, tx, tz) & 1;
    }
    // Whether a fill from this lattice point would count it: it belongs to the area, and no earlier fill went over it.
    template <class Cells> bool can_start(const Cells &cells, int x, int z) {
        const int side = 8 * step_, tx = floor_div(x, side), tz = floor_div(z, side);
        const Tile &t = tiles_[tile(cells, tx, tz)];
        return (t.open & t.counted) >> bit(x, z, tx, tz) & 1;
    }
    // The point counted by the last fill that is nearest to `from` and whose surroundings are all counted, `margin` lattice points
    // each way. A measurement can safely begin there. `from` if there is none.
    Point inner_point(Point from, int margin) const {
        int64_t nearest = std::numeric_limits<int64_t>::max();
        Point best = from;
        each_counted([&](int x, int z) {
            const int64_t dx = x - from.x, dz = z - from.z, distance = dx * dx + dz * dz;
            if (distance >= nearest) return;
            for (int b = -margin; b <= margin; b++)
                for (int a = -margin; a <= margin; a++)
                    if (!counted(x + a * step_, z + b * step_)) return;
            nearest = distance, best = {x, z};
        });
        return best;
    }
    // A patch that reaches farther than `radius` is cut off there; a later fill that starts beyond gets only the rest of it.
    template <class Cells> FloodArea run(const Cells &cells, int x0, int z0, int radius, Flood::Neighbours neighbours) {
        const int side = 8 * step_, reach = radius / side;
        const int home_x = floor_div(x0, side), home_z = floor_div(z0, side);
        FloodArea area;
        area.low = area.high = {x0, z0};
        for (int k : touched_) tiles_[k].last = 0;
        touched_.clear();
        auto put = [&](int tx, int tz, uint64_t bits) {
            if (!bits) return;
            if (std::abs(tx - home_x) > reach || std::abs(tz - home_z) > reach) {
                area.cut_off = true;
                return;
            }
            const int k = tile(cells, tx, tz);
            bits &= tiles_[k].open;
            if (!bits) return;
            if (!tiles_[k].pending) queue_.push_back(k);
            tiles_[k].pending |= bits;
        };
        put(home_x, home_z, 1ull << bit(x0, z0, home_x, home_z));
        while (!queue_.empty()) {
            const int k = queue_.back();
            queue_.pop_back();
            Tile &t = tiles_[k];
            uint64_t now = t.pending;
            t.pending = 0;
            for (uint64_t before = 0; now != before;) before = now, now |= spread(now, neighbours) & t.open;
            t.open &= ~now, t.filled |= now;
            const int tx = t.x, tz = t.z;
            if (const uint64_t counted = now & t.counted) {
                if (!t.last) touched_.push_back(k);
                t.last |= counted;
                if (!area.count)                          // the start may be a crossed point: it does not belong in the box then
                    area.low = area.high = {tx * side + __builtin_ctzll(counted) % 8 * step_,
                                            tz * side + __builtin_ctzll(counted) / 8 * step_};
                area.count += uint64_t(__builtin_popcountll(counted));
                uint64_t across = counted;
                across |= across >> 32, across |= across >> 16, across |= across >> 8, across &= 255;
                area.low.x = std::min(area.low.x, tx * side + __builtin_ctzll(across) * step_);
                area.high.x = std::max(area.high.x, tx * side + (63 - __builtin_clzll(across)) * step_);
                area.low.z = std::min(area.low.z, tz * side + __builtin_ctzll(counted) / 8 * step_);
                area.high.z = std::max(area.high.z, tz * side + (63 - __builtin_clzll(counted)) / 8 * step_);
            }
            // Over the edges: what one step reaches there.
            const uint64_t wide_z = neighbours == Flood::Eight ? now | (now << 1 & kNotLeft) | (now >> 1 & kNotRight) : now;
            const uint64_t left = now & ~kNotLeft, right = now & ~kNotRight;
            const auto tall = [&](uint64_t v) { return neighbours == Flood::Eight ? v | v << 8 | v >> 8 : v; };
            put(tx - 1, tz, tall(left) << 7), put(tx + 1, tz, tall(right) >> 7);
            put(tx, tz - 1, wide_z << 56), put(tx, tz + 1, wide_z >> 56);
            if (neighbours == Flood::Eight) {
                put(tx - 1, tz - 1, now << 63), put(tx + 1, tz - 1, (now >> 7 & 1) << 56);
                put(tx - 1, tz + 1, (now >> 56 & 1) << 7), put(tx + 1, tz + 1, now >> 63);
            }
        }
        return area;
    }

private:
    // All points but the first, the last column.
    static constexpr uint64_t kNotLeft = 0xfefefefefefefefeull, kNotRight = 0x7f7f7f7f7f7f7f7full;
    struct Tile { int x, z; uint64_t counted, open, filled, pending, last; };    // open: counted or crossed, not filled yet
    struct Slot { int x = 0, z = 0; uint32_t generation = 0; int tile = 0; };
    const int step_;
    std::vector<Tile> tiles_;
    std::vector<int> queue_, touched_;                    // touched_: tiles the last fill counted something in
    std::vector<Slot> slots_ = std::vector<Slot>(1 << 12);
    uint32_t generation_ = 1;

    static int floor_div(int a, int b) { return a >= 0 ? a / b : -((b - 1 - a) / b); }
    int bit(int x, int z, int tx, int tz) const { return (z - tz * 8 * step_) / step_ * 8 + (x - tx * 8 * step_) / step_; }
    static uint64_t spread(uint64_t v, Flood::Neighbours neighbours) {
        const uint64_t flat = v | (v << 1 & kNotLeft) | (v >> 1 & kNotRight), base = neighbours == Flood::Eight ? flat : v;
        return flat | base << 8 | base >> 8;
    }
    template <class Cells> TileMasks masks(const Cells &cells, int x, int z) const {
        if constexpr (requires { cells.exact_tile(x, z); })
            if (step_ == 1) return cells.exact_tile(x, z);
        return cells.rough_tile(x, z, step_);
    }
    // Without the points beyond the world border.
    TileMasks inside(TileMasks m, int tx, int tz) const {
        const int side = 8 * step_;
        if (std::max(std::abs(tx), std::abs(tz)) < worldgen::kBorder / side - 1) return m;
        for (int i = 0; i < 64; i++)
            if (std::abs(tx * side + i % 8 * step_) > worldgen::kBorder || std::abs(tz * side + i / 8 * step_) > worldgen::kBorder)
                m.counted &= ~(1ull << i), m.crossed &= ~(1ull << i);
        return m;
    }
    size_t find(int x, int z) const {
        const size_t mask = slots_.size() - 1;
        size_t i = (((uint64_t(uint32_t(x)) << 32 | uint32_t(z)) * worldgen::kGolden) >> 32) & mask;
        while (slots_[i].generation == generation_ && (slots_[i].x != x || slots_[i].z != z)) i = (i + 1) & mask;
        return i;
    }
    template <class Cells> int tile(const Cells &cells, int x, int z) {
        size_t i = find(x, z);
        if (slots_[i].generation == generation_) return slots_[i].tile;
        if (tiles_.size() * 2 >= slots_.size()) {
            slots_.assign(slots_.size() * 2, {});
            for (size_t k = 0; k < tiles_.size(); k++) {
                const Tile &t = tiles_[k];
                slots_[find(t.x, t.z)] = {t.x, t.z, generation_, int(k)};
            }
            i = find(x, z);
        }
        const int side = 8 * step_;
        const TileMasks m = inside(masks(cells, x * side, z * side), x, z);
        slots_[i] = {x, z, generation_, int(tiles_.size())};
        tiles_.push_back({x, z, m.counted, m.counted | m.crossed, 0, 0, 0});
        return slots_[i].tile;
    }
};
