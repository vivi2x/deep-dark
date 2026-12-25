#include "place_scan.hpp"
#include "card_scan.hpp"
#include <bit>
#include <cstring>
#include <unordered_map>

namespace places {

namespace {

using simd::Bytes, simd::Shorts, simd::kBytes, simd::load;

// A noise whose largest octave is wider than a tile changes little inside one.
constexpr bool is_smooth_in_tile(int noise) { return 1 << -worldgen::kNoiseTable[kOrder[noise]].level[0].octave >= kTile; }

uint32_t entry_of_b(int64_t centre) { return rounded(side_b_phase(centre * kCentreStep), kCentreShift); }

// The scores of the levels of 32 sums a + b.
Bytes scores_of(const int8_t (&score)[kLevels], const int16_t *a, const int16_t *b) {
    constexpr int kShift = std::countr_zero(unsigned(kLevelSteps)), kHalf = kBytes / 2;
    constexpr Bytes kLowest = {}, kHighest = kLowest + int8_t(kLevels - 1);
    const Bytes level = simd::narrow((load<Shorts>(a) + load<Shorts>(b)) >> kShift,
                                     (load<Shorts>(a + kHalf) + load<Shorts>(b + kHalf)) >> kShift);
    return simd::pick(score, level < kLowest ? kLowest : level > kHighest ? kHighest : level);
}
void add_to(int8_t *sums, Bytes scores) {
    const Bytes sum = simd::add_limited(load<Bytes>(sums), scores);
    memcpy(sums, &sum, sizeof sum);
}

// 16 points of a row, point k at column (first + k * Spacing) >> shift.
template <int Spacing> Shorts load_points(const int16_t *row, uint32_t first, int shift) {
    static constexpr Shorts kEven = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30};
    const auto every_second = [](const int16_t *from) {
        return __builtin_shuffle(load<Shorts>(from), load<Shorts>(from + 16), kEven);
    };
    row += first >> shift;
    switch (2 * Spacing >> shift) {
    case 1: return __builtin_shuffle(load<Shorts>(row), ((kEven >> 1) + int16_t(first & 1)) >> 1);    // each one twice
    case 2: return load<Shorts>(row);
    case 4: return every_second(row);
    default: return __builtin_shuffle(every_second(row), every_second(row + 32), kEven);
    }
}

}  // namespace

CellParts::CellParts() {
    for (int n = 0; n < kNoises; n++)
        for (int i = 0, level = 0; i < kValues && !is_soft(n); i++) {
            part[n][i] = CellPart(level_of(n, float(i * 16 - 32768 + 8) / kValueScale) * kStride[n]);
            while (int(part[n][i]) > level * kStride[n]) from[n][level++] = int16_t(i * 16 - 32768);
        }
}
const CellParts kCellParts;

// The rows of point_values() for this noise.
static std::vector<uint8_t> soft_values(int soft) {
    const auto &cell = rule_table().cell;
    const int stride = kStride[soft], last = kBounds[soft];
    std::vector<uint8_t> out(kCells);
    std::vector<uint32_t> rows;                           // bit l: level l counts
    for (int i = 0; i < kCells; i++) {
        if (i / stride % (last + 1)) continue;            // only level 0 is looked up
        uint32_t levels = 0;
        for (int l = 0; l <= last; l++) levels |= uint32_t(cell[i + l * stride] == worldgen::Cell::Counted) << l;
        const auto row = std::find(rows.begin(), rows.end(), levels);
        out[i] = uint8_t(row - rows.begin());
        if (row == rows.end()) rows.push_back(levels);
    }
    for (const uint32_t levels : rows)
        for (int i = 0; i < kValues; i++) {
            const double value = (i * 16 - 32768 + 8) / double(kValueScale);
            const auto beyond = [&](int bound) {          // chance that all octaves together lie above it
                if (bound < 0 || bound == last) return bound < 0 ? 1. : 0.;
                return .5 * std::erfc((kBound[soft][bound] - value) / biome::kSoft.spread / std::sqrt(2.));
            };
            double chance = 0;
            for (int l = 0; l <= last; l++) chance += levels >> l & 1 ? beyond(l - 1) - beyond(l) : 0;
            out.push_back(uint8_t(std::lround(255 * chance)));
        }
    return out;
}

std::vector<uint8_t> point_values() {
    std::vector<uint8_t> out;
    if (kSoftNoise >= 0) out = soft_values(kSoftNoise);
    else for (const worldgen::Cell cell : rule_table().cell) out.push_back(cell == worldgen::Cell::Counted);
    out.resize(out.size() + sizeof(int) - 1);             // simd::gather reads so far
    return out;
}

void build_tables(worldgen::World &world, const Calibration &first_pass, const std::function<bool()> &stopped,
                  SideTable (&side)[kMeans][2]) {
    for (int n = 0; n < kNoises; n++)
        for (int s = 0; s < 2 && rule_table().needs(n); s++) {
            if (stopped()) return;
            build_side(world.noise(kOrder[n]), n, s, side[n][s]);
            if (is_soft(n)) {
                build_variance(side[n][s], side[kMeans - 1][s]);
                for (int16_t &mean : side[kMeans - 1][s].means) mean = first_pass.entry(kMeans - 1, mean);
            }
            for (int16_t &mean : side[n][s].means) mean = first_pass.entry(n, mean);
        }
}

const std::vector<Place> &PlaceScan::run(worldgen::World &world, double min_share, const std::function<bool()> &stopped) {
    found_.clear(), places_.clear();
    counts = {};
    const int32_t cut = int32_t(std::ceil(std::min(min_share, 1.) * (1 << kShareBits)));
    if (card_) card_->run(WorldOctaves(world), cut, stopped, found_, counts);
    else if (prepare(world, stopped)) for (int shift = -kEndShift; shift < kEndShift && !stopped(); shift++) scan_shift(shift * kPeriodTiles, cut, stopped);
    thin_out(stopped);
    return places_;
}

bool PlaceScan::prepare(worldgen::World &world, const std::function<bool()> &stopped) {
    build_tables(world, *first_pass_, stopped, side_);
    if (stopped()) return false;
    for (int n = 0; n < kMeans; n++) {
        if (rule_.needs(noise_of(n))) prepare_bounds(n);
        for (int l = 0; l < kLevels; l++) {
            const int8_t *score = first_pass_->score[n];
            score_up_to_[n][l] = *std::max_element(score, score + l + 1);
            score_from_[n][l] = *std::max_element(score + l, score + kLevels);
        }
    }
    return true;
}

void PlaceScan::prepare_bounds(int mean) {
    // Side A repeats after a whole number of tiles.
    const SideTable &a = side_[mean][0], &b = side_[mean][1];
    const int m = a.means_side, rows = m / kTileCentres;
    Bounds &tiles = tiles_[mean][0];
    tiles.low.assign(size_t(rows) * kPeriodTiles, INT16_MAX), tiles.high.assign(size_t(rows) * kPeriodTiles, INT16_MIN);
    for (int j = 0; j < m; j++)
        for (int t = 0; t < kPeriodTiles; t++) {
            const int16_t *means = &a.means[size_t(j) * m + (t * kTileCentres & (m - 1))];
            const auto [low, high] = std::minmax({means[0], means[1], means[2], means[3]});
            const size_t tile = size_t(j / kTileCentres) * kPeriodTiles + t;
            tiles.low[tile] = std::min(tiles.low[tile], low), tiles.high[tile] = std::max(tiles.high[tile], high);
        }
    // Side B's centres are a little more than one entry apart: those of a tile lie within 5 entries.
    static_assert(kTileCentres == 4);
    const auto over_five = [m](const Table &from, std::vector<int16_t> &out, const auto &pick) {
        std::vector<int16_t> along_x(size_t(m) * m);
        for (int j = 0; j < m; j++)
            for (int i = 0; i < m; i++) {
                int16_t value = from[size_t(j) * m + i];
                for (int k = 1; k < 5; k++) value = pick(value, from[size_t(j) * m + ((i + k) & (m - 1))]);
                along_x[size_t(j) * m + i] = value;
            }
        out = along_x;
        for (int j = 0; j < m; j++)
            for (int k = 1; k < 5; k++) {
                const int16_t *row = &along_x[size_t((j + k) & (m - 1)) * m];
                for (int i = 0; i < m; i++) out[size_t(j) * m + i] = pick(out[size_t(j) * m + i], row[i]);
            }
    };
    over_five(b.means, reach_of_b_[mean].low, [](int16_t x, int16_t y) { return std::min(x, y); });
    over_five(b.means, reach_of_b_[mean].high, [](int16_t x, int16_t y) { return std::max(x, y); });
}

void PlaceScan::place_side_b(int mean) {
    const Bounds &from = reach_of_b_[mean];
    const Table &means = side_[mean][1].means;
    const int m = side_[mean][1].means_side;
    Bounds &tiles = tiles_[mean][1];
    tiles.low.resize(size_t(m) * kPeriodTiles), tiles.high.resize(size_t(m) * kPeriodTiles);
    entries_b_[mean].resize(size_t(m) * kPeriodCentres);
    uint32_t column[kPeriodCentres];
    for (int i = 0; i < kPeriodCentres; i++) column[i] = column_b_[i] & uint32_t(m - 1);
    for (int j = 0; j < m; j++) {
        const size_t row = size_t(j) * m, out = size_t(j) * kPeriodTiles;
        for (int t = 0; t < kPeriodTiles; t++) {
            tiles.low[out + t] = from.low[row + column[t * kTileCentres]];
            tiles.high[out + t] = from.high[row + column[t * kTileCentres]];
        }
        for (int i = 0; i < kPeriodCentres; i++) entries_b_[mean][out * kTileCentres + i] = means[row + column[i]];
    }
}

// The highest sum of level scores that a centre of each tile can have: of the noises that are smooth in a tile, and of all.
void PlaceScan::test_tiles(int tile_z, int8_t (&smooth)[kPeriodTiles], int8_t (&all)[kPeriodTiles]) const {
    static_assert(kPeriodTiles % kBytes == 0);
    memset(smooth, 0, sizeof smooth), memset(all, 0, sizeof all);
    const uint32_t row_b = entry_of_b(int64_t(tile_z) * kTileCentres);
    for (int n = 0; n < kMeans; n++) {
        if (!rule_.needs(noise_of(n))) continue;
        const uint32_t m = uint32_t(side_[n][0].means_side);
        const size_t a = size_t(uint32_t(tile_z) & (m / kTileCentres - 1)) * kPeriodTiles;
        const size_t b = size_t(row_b & (m - 1)) * kPeriodTiles;
        const Bounds &of_a = tiles_[n][0], &of_b = tiles_[n][1];
        for (int t = 0; t < kPeriodTiles; t += kBytes) {
            // No level from the lowest one on has a higher score than `above`, and none up to the highest one than `below`.
            const Bytes above = scores_of(score_from_[n], &of_a.low[a + t], &of_b.low[b + t]);
            const Bytes below = scores_of(score_up_to_[n], &of_a.high[a + t], &of_b.high[b + t]);
            const Bytes score = above < below ? above : below;
            add_to(all + t, score);
            if (is_smooth_in_tile(noise_of(n))) add_to(smooth + t, score);
        }
    }
}

// Marks the tiles in which a centre of this row has a good combination of levels.
void PlaceScan::test_centres(int row, const int8_t (&smooth)[kPeriodTiles], const int8_t (&all)[kPeriodTiles],
                             bool (&passed)[kPeriodTiles]) const {
    constexpr int kGroup = kBytes / kTileCentres;         // tiles
    static_assert(kPeriodCentres % kBytes == 0);
    const Bytes kLeast = Bytes{} + int8_t(first_pass_->min_score);
    const uint32_t row_b = entry_of_b(row);
    const int16_t *a[kMeans], *b[kMeans];
    uint32_t mask[kMeans];
    for (int n = 0; n < kMeans; n++) {
        if (!rule_.needs(noise_of(n))) continue;
        const uint32_t m = uint32_t(side_[n][0].means_side);
        mask[n] = m - 1;
        a[n] = &side_[n][0].means[size_t(uint32_t(row) & mask[n]) * m];
        b[n] = &entries_b_[n][size_t(row_b & mask[n]) * kPeriodCentres];
    }
    for (int group = 0; group < kPeriodTiles; group += kGroup) {
        bool any = false;
        int8_t bound[kBytes];                             // of the smooth noises
        for (int t = 0; t < kGroup; t++) {
            any |= all[group + t] >= first_pass_->min_score;
            memset(bound + t * kTileCentres, smooth[group + t], kTileCentres);
        }
        if (!any) continue;
        const int first = group * kTileCentres;
        Bytes sum = {};
        const auto add = [&](bool smooth_ones) {
            for (int n = 0; n < kMeans; n++)
                if (rule_.needs(noise_of(n)) && is_smooth_in_tile(noise_of(n)) == smooth_ones) {
                    const Bytes scores = scores_of(first_pass_->score[n], a[n] + (uint32_t(first) & mask[n]), b[n] + first);
                    sum = simd::add_limited(sum, scores);
                }
        };
        add(false);
        if (!simd::mask_of(simd::add_limited(sum, load<Bytes>(bound)) >= kLeast)) continue;
        add(true);
        for (uint32_t left = simd::mask_of(sum >= kLeast); left; left &= left - 1) {
            const int i = first + std::countr_zero(left);
            if (passed[i / kTileCentres]) continue;
            uint32_t levels = 0;
            for (int n = 0; n < kMeans; n++) {
                if (!rule_.needs(noise_of(n))) continue;
                levels |= uint32_t(std::clamp((a[n][uint32_t(i) & mask[n]] + b[n][i]) / kLevelSteps, 0, kLevels - 1)) << level_shift(n);
            }
            passed[i / kTileCentres] = first_pass_->passes(levels);
        }
    }
}

void PlaceScan::place_shift(int first_tile) {
    for (int i = 0; i < kPeriodCentres; i++) column_b_[i] = entry_of_b(int64_t(first_tile) * kTileCentres + i);
    for (int n = 0; n < kMeans; n++)
        if (rule_.needs(noise_of(n))) place_side_b(n);
}

void PlaceScan::test_row(int tile_z, bool (&passed)[kPeriodTiles]) const {
    int8_t smooth[kPeriodTiles], all[kPeriodTiles];
    test_tiles(tile_z, smooth, all);
    std::fill(passed, passed + kPeriodTiles, false);
    for (int r = 0; r < kTileCentres; r++) test_centres(tile_z * kTileCentres + r, smooth, all, passed);
}

std::pair<int, int> PlaceScan::tiles_of_shift(int first_tile) {
    return {std::max(0, -kEndTile - first_tile), std::min(kPeriodTiles, kEndTile - first_tile)};
}

// All tiles of the world in one period of side A along x.
void PlaceScan::scan_shift(int first_tile, int32_t min_share, const std::function<bool()> &stopped) {
    place_shift(first_tile);
    const auto [first, end] = tiles_of_shift(first_tile);
    for (int tile_z = -kEndTile; tile_z < kEndTile; tile_z++) {
        if (tile_z % 64 == 0 && stopped()) return;
        bool passed[kPeriodTiles];
        test_row(tile_z, passed);
        const auto next = [&](int t) {
            while (t < end && !passed[t]) t++;
            if (t < end) fetch_tile<kFirstLook>((first_tile + t) * kTile, tile_z * kTile);
            return t;
        };
        for (int t = next(first); t < end;) {
            const int after = next(t + 1);
            take_tile((first_tile + t) * kTile, tile_z * kTile, min_share);
            t = after;
        }
    }
}

void PlaceScan::take_tile(int x, int z, int32_t min_share) { share_tile<kFirstLook>(x, z, min_share); }

// Looks from every kFirstLook-th point, then from twice as many along each axis, and so on; the last one takes all points.
template <int Spacing> void PlaceScan::share_tile(int x, int z, int32_t min_share) {
    counts.looks[std::countr_zero(unsigned(Spacing))]++;
    const Place best = best_centre<Spacing>(x, z);
    if (best.share < min_share - kLookError<Spacing>) return;
    if constexpr (Spacing > 1) share_tile<Spacing / 2>(x, z, min_share);
    else found_.push_back(best);
}

// The points that all windows of a tile cover, from every Spacing-th one. Row j of them is row row_a(j) >> shift of side A and
// row_b(j) >> shift of side B, for a noise with that point_shift(). Along x the points come in vectors of 16.
template <int Spacing> struct PlaceScan::Points {
    static constexpr int kStep = kCentre / Spacing, kWindow = 2 * kRadius / Spacing + 1;
    static constexpr int kCount = (kTileCentres - 1) * kStep + kWindow;
    static constexpr int kVector = kBytes / 2, kVectors = (kCount + kVector - 1) / kVector;
    static constexpr int kMostSkipped = Spacing == 4 ? 2 : 1;                 // columns of side B in one vector
    static constexpr int kColumns = kVectors * kVector * Spacing + kMostSkipped + kVector;    // that load_points() may touch
    static constexpr int kShifts = kPoint < 64 ? 2 : 1;   // values of point_shift()

    const uint32_t first_x, first_z;
    int column_b[kShifts][kVectors];                      // of each vector's first point, counted from the first one
    Shorts skipped[kShifts][kVectors][kMostSkipped];      // [i]: where side B has skipped more than i columns since then

    Points(int x, int z)
        : first_x(uint32_t(x / kPoint - kRadius)), first_z(uint32_t(z / kPoint - kRadius)),
          phase_x_(side_b_phase(int64_t(int(first_x)) * kPoint)), phase_z_(side_b_phase(int64_t(int(first_z)) * kPoint)) {}
    uint32_t row_a(int j) const { return first_z + uint32_t(j * Spacing); }
    uint32_t row_b(int j, int shift) const { return of_b(phase_z_, j, shift); }
    uint32_t first_b(int shift) const { return of_b(phase_x_, 0, shift); }
    void find_columns() {
        for (int shift = 0; shift < kShifts; shift++) {
            const auto column = [&](int i) { return int((of_b(phase_x_, i, shift) - first_b(shift)) & uint32_t(kSide - 1)); };
            for (int v = 0; v < kVectors; v++) {
                const int first = column_b[shift][v] = column(v * kVector);
                for (int k = 0; k < kVector; k++) {
                    const int more = column(v * kVector + k) - first - k * Spacing;
                    for (int i = 0; i < kMostSkipped; i++) skipped[shift][v][i][k] = -(more > i);
                }
            }
        }
    }

private:
    const uint32_t phase_x_, phase_z_;
    static uint32_t of_b(uint32_t phase, int i, int shift) {
        return (phase + uint32_t(i) * kPhaseStep<Spacing> + (1u << (kPointShift + shift - 1))) >> kPointShift;
    }
};

// The cell numbers of 16 points. With few bounds all 16 values are compared with each; with many a look into CellParts is shorter.
template <class Part> struct CellNumbers {
    static constexpr int kVectors = sizeof(Part) / sizeof(int16_t);
    std::conditional_t<kVectors == 1, Shorts, simd::Ints> number[kVectors] = {};

    void add(int noise, Shorts value) {
        if constexpr (kVectors == 1) {
            for (int k = 0; k < kBounds[noise]; k++) number[0] += (value >= kCellParts.from[noise][k]) & int16_t(kStride[noise]);
        } else {
            const Part *part = kCellParts.part[noise];
            const Shorts index = (value >> 4) + int16_t(kValues / 2);
            for (int h = 0; h < kVectors; h++) number[h] += simd::gather(part, half_of(index, h));
        }
    }
    simd::Ints half(int h) const {                        // of the first eight points or the others
        if constexpr (kVectors == 1) return half_of(number[0], h);
        else return number[h];
    }

private:
    static simd::Ints half_of(const Shorts &values, int h) {
        return simd::widen(reinterpret_cast<const int16_t *>(&values) + h * simd::kLanes);
    }
};

// Asks for the memory that a tile's share needs, so that it is there when its turn comes.
template <int Spacing> void PlaceScan::fetch_tile(int x, int z) const {
    using P = Points<Spacing>;
    constexpr int kLine = 64 / sizeof(int16_t);
    const P at(x, z);
    for (int n = 0; n < kNoises; n++) {
        if (!rule_.needs(n)) continue;
        const uint32_t side = uint32_t(side_[n][0].points_side), mask = side - 1;
        const int shift = point_shift(n), width = P::kCount * Spacing >> shift;
        const uint32_t first_a = at.first_x >> shift & mask, first_b = at.first_b(shift) >> shift & mask;
        for (int j = 0; j < P::kCount; j++) {
            const int16_t *a = &side_[n][0].points[size_t(at.row_a(j) >> shift & mask) * side + first_a];
            const int16_t *b = &side_[n][1].points[size_t(at.row_b(j, shift) >> shift & mask) * side + first_b];
            for (int i = 0; i < width + kLine - 1; i += kLine)
                __builtin_prefetch(a + std::min(i, width)), __builtin_prefetch(b + std::min(i, width));
        }
    }
}

// The tile's centre with the largest share of the biome, from every Spacing-th point. The first one if several are equal.
template <int Spacing> Place PlaceScan::best_centre(int x, int z) const {
    using P = Points<Spacing>;
    using simd::kLanes;
    const auto &weights = kWindowWeights<Spacing>;
    const uint8_t *const point_value = point_value_.data();
    P at(x, z);
    at.find_columns();

    int32_t across[kTileCentres][P::kCount];              // sums along x
    for (int j = 0; j < P::kCount; j++) {
        CellNumbers<CellPart> cell[P::kVectors];
        Shorts soft[P::kVectors];                         // the value of the noise of kSoft, in steps of 16
        for (int n = 0; n < kNoises; n++) {
            if (!rule_.needs(n)) continue;
            const int shift = point_shift(n), side = side_[n][0].points_side;
            const uint32_t mask = uint32_t(side - 1);
            const uint32_t odd_a = at.first_x & uint32_t(shift), odd_b = at.first_b(shift) & uint32_t(shift);
            int16_t copy_a[P::kColumns], copy_b[P::kColumns];
            // The columns from `first` on; a copy if they go over the end of the row.
            const auto columns = [&](const Table &points, uint32_t row, uint32_t first, int16_t *copy) {
                const int16_t *from = &points[size_t(row >> shift & mask) * size_t(side)];
                first = first >> shift & mask;
                if (first + P::kColumns <= uint32_t(side)) return from + first;
                for (uint32_t i = 0; i < P::kColumns; i++) copy[i] = from[(first + i) & mask];
                return static_cast<const int16_t *>(copy);
            };
            const int16_t *a = columns(side_[n][0].points, at.row_a(j), at.first_x, copy_a);
            const int16_t *b = columns(side_[n][1].points, at.row_b(j, shift), at.first_b(shift), copy_b);
            for (int v = 0; v < P::kVectors; v++) {
                const Shorts of_a = load_points<Spacing>(a, odd_a + uint32_t(v * P::kVector * Spacing), shift);
                const uint32_t column_b = odd_b + uint32_t(at.column_b[shift][v]);
                Shorts of_b = load_points<Spacing>(b, column_b, shift);
                for (int i = 0; i < P::kMostSkipped; i++)
                    of_b = at.skipped[shift][v][i] ? load_points<Spacing>(b, column_b + uint32_t(i) + 1, shift) : of_b;
                const Shorts value = simd::add_limited(of_a, of_b);
                if (is_soft(n)) soft[v] = (value >> 4) + int16_t(kValues / 2);
                else cell[v].add(n, value);
            }
        }
        int32_t counted[P::kVectors * P::kVector];        // all bits set or none; with a kSoft 0 to 255
        for (int i = 0; i < P::kVectors * P::kVector; i += kLanes) {
            const simd::Ints index = cell[i / P::kVector].half(i / kLanes % 2);
            simd::Ints found = simd::gather(point_value, index);
            if constexpr (kSoftNoise < 0) found = found != 0;
            else found = simd::gather(point_value + kCells, found * kValues + simd::widen(reinterpret_cast<const int16_t *>(soft) + i));
            memcpy(counted + i, &found, sizeof found);
        }
        for (int c = 0; c < kTileCentres; c++) {
            int32_t sum = 0;
            for (int k = 0; k < P::kWindow; k++) {
                const int32_t count = counted[c * P::kStep + k];
                sum += kSoftNoise < 0 ? weights[k] & count : weights[k] * count;
            }
            across[c][j] = sum >> kPointBits;
        }
    }
    Place best{-1, {}};
    for (int d = 0; d < kTileCentres; d++)
        for (int c = 0; c < kTileCentres; c++) {
            int32_t share = 0;
            for (int k = 0; k < P::kWindow; k++) share += int32_t(weights[k]) * across[c][d * P::kStep + k];
            if (share > best.share) best = {share, {x + c * kCentreStep, z + d * kCentreStep}};
        }
    return best;
}

Place PlaceScan::look(int x, int z, int spacing) const {
    if (spacing == 1) return best_centre<1>(x, z);
    return spacing == 2 ? best_centre<std::min(2, kFirstLook)>(x, z) : best_centre<kFirstLook>(x, z);
}

void PlaceScan::thin_out(const std::function<bool()> &stopped) {
    constexpr int kSpacing = int(400 * biome::kWide);
    constexpr int kOffset = (worldgen::kBorder / kSpacing + 2) * kSpacing;    // makes positions positive
    std::sort(found_.begin(), found_.end(), [](const Place &a, const Place &b) {
        return a.share != b.share ? a.share > b.share : a.at.x != b.at.x ? a.at.x < b.at.x : a.at.z < b.at.z;
    });
    std::unordered_map<uint64_t, Point> kept;             // by squares of kSpacing: two in one would be too close
    for (size_t i = 0; i < found_.size(); i++) {
        if (i % 1024 == 0 && stopped()) return;
        const Point at = found_[i].at;
        const uint64_t square = uint64_t((at.z + kOffset) / kSpacing) << 32 | uint32_t((at.x + kOffset) / kSpacing);
        bool taken = false;
        for (uint64_t row = square - (1ULL << 32); row <= square + (1ULL << 32); row += 1ULL << 32)
            for (uint64_t near = row - 1; near <= row + 1; near++)
                if (const auto o = kept.find(near); o != kept.end())
                    taken |= std::abs(o->second.x - at.x) < kSpacing && std::abs(o->second.z - at.z) < kSpacing;
        if (taken) continue;
        kept.emplace(square, at);
        places_.push_back(found_[i]);
    }
}

}  // namespace places
