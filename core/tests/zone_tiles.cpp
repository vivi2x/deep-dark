// Zone style: the fills on tiles (shape_tiles.hpp), and the search for the next piece in made-up areas: find_piece() from a point
// that counts only in the coarse fill, with a large piece whose last fill falls short beside one that gets there, and with areas
// whose thin link leaves the first window or runs diagonally; largest_piece() from a pocket beside a large area.
//   test_tiles [WORLDS=8] [STARTS=24]
#include "searcher.hpp"
#include "shape_tiles.hpp"
#include <chrono>
#include <cstdlib>
#include <future>
#include <thread>

namespace {

// Ends the program with an error if it is still there after 10 seconds.
class Alarm {
public:
    ~Alarm() { over_.set_value(), clock_.join(); }
private:
    std::promise<void> over_;
    std::thread clock_{[over = over_.get_future()] {
        if (over.wait_for(std::chrono::seconds(10)) == std::future_status::ready) return;
        fprintf(stderr, "a search does not end\n");
        std::_Exit(1);
    }};
};

// A square area in which one point, `odd`, counts with step 16 only, as rounding can have it.
struct OddSquare {
    static constexpr int kSide = 32 * 16;                 // quarts
    Point odd;
    TileMasks rough_tile(int x, int z, int step) const {
        TileMasks out{0, 0};
        for (int i = 0; i < 64; i++) {
            const int px = x + i % 8 * step, pz = z + i / 8 * step;
            const bool inside = px >= 0 && px < kSide && pz >= 0 && pz < kSide;
            out.counted |= uint64_t(inside && (step == 16 || px != odd.x || pz != odd.z)) << i;
        }
        return out;
    }
    TileMasks exact_tile(int x, int z) const { return rough_tile(x, z, 1); }
};

// find_piece() in a made-up area, from the point (0, 0) or `start`, for a size of `target` blocks^2, with the fills of a search.
struct Search {
    FillSet fills;
    FloodArea area;
    Patch patch;
    Point start{0, 0};
    SizeCuts cuts;
    Search(double target) : cuts(target) {}
    // A search that never ends is stopped by the alarm.
    template <class Cells> bool run(const Cells &cells) {
        const Alarm alarm;
        const TileFlood *fine = find_piece(cells, fills, area, cuts, [](Point p, int) { return p; }, start, patch);
        return fine && fine->counted(start.x, start.z) && patch.fine >= cuts.candidate;
    }
    template <class Cells> void fill16(const Cells &cells) { area = fills.step16.run(cells, 0, 0, 4096, Flood::Eight); }
};

// Whether the search gets from such a point to the area around it, also if it is the next one to be tried.
bool leaves_odd_point() {
    OddSquare cells{};
    const double square = double(OddSquare::kSide) * OddSquare::kSide * 16;
    Search search(square - 8 * 8 * 16);                   // the last fill misses the odd point too
    search.fill16(cells);
    std::vector<Point> all;
    search.fills.step16.each_counted([&](int x, int z) { all.push_back({x, z}); });
    search.start = cells.odd = all[all.size() / 2];
    return search.run(cells) && search.patch.step8 == square - 8 * 8 * 16;
}

// Two pieces that only the 16-quart fill joins. The first one is wider, but holds points that only the last fill asks about and
// does not count: it passes the coarser fills, and the search has to go on to the second one.
struct Halves {
    static constexpr int kFirst = 260, kSecond = 268, kWidth = 240, kSide = 512;    // quarts
    TileMasks rough_tile(int x, int z, int step) const {
        TileMasks out{0, 0};
        for (int i = 0; i < 64; i++) {
            const int px = x + i % 8 * step, pz = z + i / 8 * step;
            const bool first = px >= 0 && px < kFirst && !(px % 2 && pz % 2) && !(px % 4 == 2 && pz % 4 == 2);
            const bool second = px >= kSecond && px < kSecond + kWidth;
            out.counted |= uint64_t((first || second) && pz >= 0 && pz < kSide) << i;
        }
        return out;
    }
    TileMasks exact_tile(int x, int z) const { return rough_tile(x, z, 1); }
};
bool passes_short_piece() {
    const Halves cells;
    Search search(double(Halves::kWidth) * Halves::kSide * 16);
    search.fill16(cells);
    return search.run(cells) && search.start.x >= Halves::kSecond && search.patch.fine == double(Halves::kWidth) * Halves::kSide * 16;
}

// A square that a gap cuts in two for steps below 4, and a link 2 quarts wide between the parts, far below the square.
struct Link {
    static constexpr int kSide = 512, kGap = 201, kLeft = 100, kRight = 300, kRow = 658;    // quarts
    TileMasks rough_tile(int x, int z, int step) const {
        TileMasks out{0, 0};
        for (int i = 0; i < 64; i++) {
            const int px = x + i % 8 * step, pz = z + i / 8 * step;
            const bool square = px >= 0 && px < kSide && pz >= 0 && pz < kSide && !(px >= kGap && px < kGap + 3);
            const bool down = ((px >= kLeft && px < kLeft + 2) || (px >= kRight && px < kRight + 2)) && pz >= kSide && pz < kRow + 2;
            const bool across = px >= kLeft && px < kRight + 2 && pz >= kRow && pz < kRow + 2;
            out.counted |= uint64_t(square || down || across) << i;
        }
        return out;
    }
    TileMasks exact_tile(int x, int z) const { return rough_tile(x, z, 1); }
};
bool follows_link() {
    const Link cells;
    constexpr double kWhole = 4193728;                    // on 2-quart steps
    Search search(kWhole);
    search.fill16(cells);
    return search.run(cells) && search.patch.fine == kWhole;
}

// Two squares and a diagonal link, of which the coarse steps only see corners.
struct Diagonal {
    static constexpr int kSide = 256;                     // quarts
    TileMasks rough_tile(int x, int z, int step) const {
        TileMasks out{0, 0};
        for (int i = 0; i < 64; i++) {
            const int px = x + i % 8 * step, pz = z + i / 8 * step;
            const auto square = [&](int from) { return px >= from && px < from + kSide && pz >= from && pz < from + kSide; };
            const bool link = pz >= kSide - 1 && pz < 2 * kSide && (px == pz || px == pz + 1);
            out.counted |= uint64_t(square(0) || square(2 * kSide) || link) << i;
        }
        return out;
    }
    TileMasks exact_tile(int x, int z) const { return rough_tile(x, z, 1); }
};
bool follows_diagonal() {
    const Diagonal cells;
    constexpr double kWhole = (2. * Diagonal::kSide * Diagonal::kSide + 2 * Diagonal::kSide + 1) * 16;
    Search search(kWhole);
    search.fill16(cells);
    return search.run(cells) && search.patch.fine == kWhole;
}

// A square area that a gap cuts in two for steps below 8. The first point lies in the narrow part.
struct Pocket {
    static constexpr int kSide = 32 * 16, kGap = 68;      // quarts
    TileMasks rough_tile(int x, int z, int step) const {
        TileMasks out{0, 0};
        for (int i = 0; i < 64; i++) {
            const int px = x + i % 8 * step, pz = z + i / 8 * step;
            const bool gap = px >= kGap && px < kGap + 4;
            out.counted |= uint64_t(px >= 0 && px < kSide && pz >= 0 && pz < kSide && !gap) << i;
        }
        return out;
    }
    TileMasks exact_tile(int x, int z) const { return rough_tile(x, z, 1); }
};
bool leaves_pocket() {
    const Pocket cells;
    TileFlood step8(8);
    step8.run(cells, 0, 0, 4 * Pocket::kSide, Flood::Eight);
    for (int step : {4, 2, 1}) {
        TileFlood finer(step);
        Point start{0, 0};
        const auto radius = [](Point) { return 4 * Pocket::kSide; };
        const double large = double(Pocket::kSide - Pocket::kGap - 4) * Pocket::kSide * 16;
        const FloodArea area = largest_piece(cells, step8, finer, step, .99 * large, Flood::Four, radius, start);
        if (area.blocks(step) != large || start.x <= Pocket::kGap || !finer.counted(start.x, start.z)) return false;
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    const bool same = compare_shape(argc > 1 ? atoi(argv[1]) : 8, argc > 2 ? atoi(argv[2]) : 24), leaves = leaves_odd_point();
    printf("from a point that only the coarse fill counts: %s\n", leaves ? "found the area" : "lost the area");
    const bool pocket = leaves_pocket();
    printf("from a pocket beside a large area: %s\n", pocket ? "found the area" : "lost the area");
    const bool passes = passes_short_piece(), follows = follows_link();
    printf("past a piece whose last fill falls short: %s\n", passes ? "found the area" : "lost the area");
    printf("over a link outside the first window: %s\n", follows ? "found the area" : "lost the area");
    const bool diagonal = follows_diagonal();
    printf("over a diagonal link: %s\n", diagonal ? "found the area" : "lost the area");
    return !same || !leaves || !pocket || !passes || !follows || !diagonal;
}
