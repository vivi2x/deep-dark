#include "band_finder.hpp"

namespace places {

using biome::kBand, worldgen::FastNoise;

namespace {

constexpr int kCell = 512, kSideCells = 512;                  // quarts per cell; cells per period of a side
constexpr int kGridStep = 64;                             // quarts between the points of C's grid; T's is twice as wide
constexpr int kPhases = 2;                                // side B's tables are this much finer
constexpr int kTables = 7;                                // the squares; mean and two slopes of C and of T
constexpr float kSigma = 350;                             // the window, in quarts: about the radius of a large patch
constexpr int kEndCell = (worldgen::kBorder - 1500) / kCell;    // cells from the world's centre to its border
constexpr float kSteps = 50;                              // integer steps per unit of the score
constexpr size_t kScored = 300000, kLooked = 45000, kPlaces = 1000;    // kept after each stage
constexpr int kBlock = 16;                                // cells scored at once

// Runs of cells along x whose table entries are neighbours on both sides.
struct Run { int first, a, b, phase, length; };
struct Runs {
    std::vector<int> b_index;                             // of side B, for every cell coordinate + kEndCell
    std::vector<Run> runs;
    Runs() {
        for (int x = -kEndCell; x <= kEndCell; x++)
            b_index.push_back(int(std::floor(x * kPhases * worldgen::kSideB + .5)) & (kSideCells * kPhases - 1));
        const int cells = int(b_index.size());
        for (int i = 0; i < cells;) {
            const int a = (i - kEndCell) & (kSideCells - 1), b = b_index[i];
            int n = 1;
            while (i + n < cells && a + n < kSideCells && b_index[i + n] == b + kPhases * n) n++;
            runs.push_back({i - kEndCell, a, b / kPhases, b % kPhases, n});
            i += n;
        }
    }
};
const Runs kRuns;

simd::Floats load(const float *from) {
    simd::Floats v;
    __builtin_memcpy(&v, from, sizeof v);
    return v;
}
void store(float *to, const simd::Floats &v) { __builtin_memcpy(to, &v, sizeof v); }

// Weights of a Gaussian window of `Count` points, `step` quarts apart; they add up to 1.
template <int Count> struct Window {
    float weight[Count], slope[Count];                    // slope: times the distance from the middle in sigmas
    explicit Window(int step) {
        float sum = 0;
        for (int i = 0; i < Count; i++) {
            slope[i] = (float(i) - .5f * (Count - 1)) * float(step) / kSigma;
            sum += weight[i] = std::exp(-.5f * slope[i] * slope[i]);
        }
        for (int i = 0; i < Count; i++) weight[i] /= sum, slope[i] *= weight[i];
    }
    // Eight sums at once: at(i) points to the first of eight values for point i of the window.
    template <class F> simd::Floats sums(F &&at) const {
        simd::Floats all{};
        for (int i = 0; i < Count; i++) all += weight[i] * load(at(i));
        return all;
    }
    // The window's sums along z for every column.
    template <int Rows, int Columns> void columns(const float (&point)[Rows][Columns], int first_z, float *out) const {
        static_assert(Columns % simd::kLanes == 0);
        for (int i = 0; i < Columns; i += simd::kLanes) store(out + i, sums([&](int j) { return &point[first_z + j][i]; }));
    }
    float sum(const float *column) const {
        float all = 0;
        for (int i = 0; i < Count; i++) all += weight[i] * column[i];
        return all;
    }
};

// Window means of one side of a noise minus `middle`, around centres on a square lattice.
struct Moments {
    int centres;                                          // per axis and period
    std::vector<float> mean, slope_x, slope_z, square;
    size_t at(int i, int j) const { return size_t(j & (centres - 1)) * centres + (i & (centres - 1)); }
};
// kStride: grid steps between centres.
template <int kPoints, int kStride, class Grid> Moments moments(const Grid &grid, float middle) {
    // Along z first, then along x, eight sums at a time. The rows go on behind both ends by kEnd, at least half a window.
    constexpr int kGrid = Grid::kPoints, kHalf = kPoints / 2, kEnd = 16, n = kGrid / kStride, kPart = n + 2 * kEnd / kStride;
    static_assert(kHalf <= kEnd);
    const Window<kPoints> window{grid.step};
    const std::vector<float> zero(size_t(n) * n);
    Moments out{n, zero, zero, zero, zero};
    std::vector<float> rows[3];                           // mean, slope, square
    for (auto &row : rows) row.resize(kGrid + 2 * kEnd);
    for (int j = 0; j < n; j++) {
        float *mean = &rows[0][kEnd], *slope = &rows[1][kEnd], *square = &rows[2][kEnd];
        const float *line[kPoints];
        for (int d = 0; d < kPoints; d++) line[d] = grid.at(0, j * kStride + d - kHalf);
        for (int i = 0; i < kGrid; i += simd::kLanes) {
            simd::Floats all{}, all_slope{}, all_square{};
            for (int d = 0; d < kPoints; d++) {
                const simd::Floats value = load(line[d] + i) - middle;
                all += window.weight[d] * value, all_slope += window.slope[d] * value;
                all_square += window.weight[d] * value * value;
            }
            store(mean + i, all), store(slope + i, all_slope), store(square + i, all_square);
        }
        float part[3][kStride][kPart];                    // of the rows: every kStride-th value in one piece
        for (int k = 0; k < 3; k++) {
            float *row = &rows[k][kEnd];
            std::copy(row, row + kEnd, row + kGrid);
            std::copy(row + kGrid - kEnd, row + kGrid, row - kEnd);
            for (int i = 0; i < kPart; i++)
                for (int p = 0; p < kStride; p++) part[k][p][i] = rows[k][i * kStride + p];
        }
        const size_t to = out.at(0, j);
        for (int i = 0; i < n; i += simd::kLanes) {
            simd::Floats all{}, slope_x{}, slope_z{}, all_square{};
            for (int d = 0; d < kPoints; d++) {
                const int from = d - kHalf + kEnd, p = from % kStride, at = from / kStride + i;
                const simd::Floats m = load(&part[0][p][at]);
                all += window.weight[d] * m, slope_x += window.slope[d] * m;
                slope_z += window.weight[d] * load(&part[1][p][at]), all_square += window.weight[d] * load(&part[2][p][at]);
            }
            store(&out.mean[to + i], all), store(&out.slope_x[to + i], slope_x);
            store(&out.slope_z[to + i], slope_z), store(&out.square[to + i], all_square);
        }
    }
    return out;
}

// Probability of the biome at a value of T or C: a smooth step at both bounds, as wide as what the octaves left out and the
// ground between the points can change.
struct SoftRange {
    float middle, half, width;                            // width: of half a step
    constexpr SoftRange(float low, float high, float spread) : middle((low + high) / 2), half((high - low) / 2), width(2.236f * spread) {}
    float operator()(float value) const {
        const float u = std::clamp((half - std::fabs(value - middle)) / width * .5f + .5f, 0.f, 1.f);
        return u * u * (3 - 2 * u);
    }
};
constexpr SoftRange kRangeT(kBand.low_t, kBand.high_t, .025f), kRangeC(kBand.low_c, kBand.high_c, .045f);

constexpr auto better = [](const auto &a, const auto &b) {
    return a.score != b.score ? a.score > b.score : a.x != b.x ? a.x < b.x : a.z < b.z;
};

// Start of a row in Side::table. All tables have their part of it one after the other: in arrays of their own they would push
// each other out of the cache.
size_t table_row(int row, int phase_x, int phase_z, int phases) {
    return size_t((phase_z * kSideCells + row) * phases + phase_x) * kTables * kSideCells;
}

}  // namespace

// Octaves repeat every 256 lattice units, the smaller ones several times per period of the largest: 2^Shift times as often from
// one to the next.
template <int Shift, int Octaves> void BandFinder::fill(Grid &grid, const FastNoise<Octaves> &noise, int side) {
    constexpr int kGrid = Grid::kPoints;
    grid.step = int(256 / noise.frequency(0) / kGrid);
    grid.value.resize(size_t(kGrid) * Grid::kRow);
    std::vector<float> small[Octaves];                    // the periods of the octaves after the first
    const auto later = [&]<int K>(std::integral_constant<int, K>) {
        constexpr int kPoints = kGrid >> Shift * K;
        small[K].resize(size_t(kPoints) * kPoints);
        noise.template period<kPoints / 256>(2 * K + side, [&](int j, const float *row) {
            std::copy(row, row + kPoints, &small[K][size_t(j) * kPoints]);
        });
    };
    [&]<int... K>(std::integer_sequence<int, K...>) { (later(std::integral_constant<int, K + 1>{}), ...); }
    (std::make_integer_sequence<int, Octaves - 1>{});
    noise.template period<kGrid / 256>(side, [&](int j, float *row) {    // row by row, so that each stays in the cache
        for (int k = 1; k < Octaves; k++) {
            const int points = kGrid >> Shift * k;
            const float *from = &small[k][size_t(j & (points - 1)) * points];
            for (int u = 0; u < kGrid; u += points)
#pragma GCC ivdep
                for (int i = 0; i < points; i++) row[u + i] += from[i];
        }
        float *to = &grid.value[size_t(j) * Grid::kRow];
        std::copy(row, row + kGrid, to), std::copy(row, row + (Grid::kRow - kGrid), to + kGrid);
    });
}

template <int Index> void BandFinder::build(Side &side, const FastNoise<2> &temperature, const FastNoise<kOctaves> &continentalness) {
    constexpr int phases = Index ? kPhases : 1, n = kSideCells * phases, kStep = kCell / phases;
    fill<1>(side.c, continentalness, Index);
    fill<2>(side.t, temperature, Index);                  // it leaves out the octave between its two
    const Moments c = moments<29, kStep / kGridStep>(side.c, kBand.zero_c / 2);
    const Moments t = moments<15, kStep / kGridStep / 2>(side.t, (kBand.low_t + kBand.high_t) / 4);
    side.table.resize(size_t(n) * n * kTables + kBlock);
    constexpr float kScaleA = 32767;                      // side A of a product fills the 16 bits, side B carries the weights
    std::vector<float> wide(n);                           // a row of one table over the whole period
    const auto add = [&](const Moments &m, const std::vector<float> &from, int j, float scale) {
        const float *row = &from[m.at(0, j)];
        for (int u = 0; u < n; u += m.centres)
#pragma GCC ivdep
            for (int i = 0; i < m.centres; i++) wide[u + i] += row[i] * scale;
    };
    for (int j = 0; j < n; j++)
        for (int k = 0; k < kTables; k++) {
            std::fill(wide.begin(), wide.end(), 0.f);
            if (k == 0) {
                add(c, c.square, j, kBand.weight_c * kSteps), add(t, t.square, j, kBand.weight_t * kSteps);
            } else {
                const Moments &m = k < 4 ? c : t;
                const float weight = k < 4 ? kBand.weight_c : kBand.weight_t;
                const std::vector<float> *parts[] = {&m.mean, &m.slope_x, &m.slope_z};
                add(m, *parts[(k - 1) % 3], j, Index ? 2 * weight * kSteps * 32768 / kScaleA : kScaleA);
            }
            for (int phase = 0; phase < phases; phase++) {
                int16_t *to = &side.table[table_row(j / phases, phase, j % phases, phases) + k * kSideCells];
                const float *from = &wide[phase];
#pragma GCC ivdep
                for (int i = 0; i < kSideCells; i++) {
                    const float v = std::min(std::max(from[i * phases], -32767.f), 32767.f);
                    to[i] = int16_t(int(v + (v < 0 ? -.5f : .5f)));
                }
            }
        }
}

// Calls f(x, z, scores, length, best) for every run of cells in some rows, in cell coordinates: every 16th, or the others of every
// second. The scores are worked out in whole blocks, so there are some more behind the last one, and the best can be one of them.
// The sum stays above -30,100 in the strongest 100 worlds tried; a cell that wraps around would only waste a place among the best.
template <class F> void BandFinder::each_run(bool others, const std::function<bool()> &stopped, F &&f) const {
    int16_t score[kSideCells + kBlock];
    for (int z = -kEndCell; z <= kEndCell && !stopped(); z += 2) {
        if ((z + kEndCell) % 16 ? !others : others) continue;
        const int16_t *row_a = &a_.table[table_row(z & (kSideCells - 1), 0, 0, 1)];
        const int zb = kRuns.b_index[z + kEndCell];
        for (const Run &r : kRuns.runs) {
            const int16_t *a = row_a + r.a, *b = &b_.table[table_row(zb / kPhases, r.phase, zb % kPhases, kPhases)] + r.b;
            // (a * b) >> 15 with rounding, written out so that compilers use their 16-bit multiplication for it.
            const auto product = [&](int k, int i) {
                return int16_t(((a[k * kSideCells + i] * b[k * kSideCells + i] >> 14) + 1) >> 1);
            };
            int16_t best[kBlock];
            std::fill(best, best + kBlock, std::numeric_limits<int16_t>::min());
            for (int from = 0; from < r.length; from += kBlock)
#pragma GCC ivdep
                for (int i = 0; i < kBlock; i++) {
                    const int at = from + i;
                    score[at] = int16_t(a[at] + b[at] + product(1, at) + product(2, at) + product(3, at) + product(4, at) +
                                        product(5, at) + product(6, at));
                    best[i] = std::max(best[i], score[at]);
                }
            int16_t all = best[0];
            for (int i = 1; i < kBlock; i++) all = std::max(all, best[i]);
            f(r.first, z, score, r.length, all);
        }
    }
}

// The kScored best cells or so of every second row: the cut comes from every 16th.
void BandFinder::scan(const std::function<bool()> &stopped) {
    std::vector<uint32_t> histogram(1 << 16);
    int cut = std::numeric_limits<int16_t>::min();        // rises while the cells above it are enough
    size_t above = 0;
    cells_.clear();
    const auto keep = [&](int x, int z, const int16_t *score, int n, int best) {
        if (best < cut) return false;
        for (int i = 0; i < n; i++)
            if (score[i] >= cut) cells_.push_back({float(score[i]), (x + i) * kCell, z * kCell});
        return true;
    };
    each_run(false, stopped, [&](int x, int z, const int16_t *score, int n, int best) {
        const size_t before = cells_.size();
        if (!keep(x, z, score, n, best)) return;
        for (size_t i = before; i < cells_.size(); i++) histogram[int(cells_[i].score) + (1 << 15)]++;
        above += cells_.size() - before;
        while (above - histogram[cut + (1 << 15)] >= kScored * 2 / 16) above -= histogram[cut++ + (1 << 15)];
    });
    std::erase_if(cells_, [&](const Cell &cell) { return cell.score < float(cut); });
    each_run(true, stopped, keep);
}

// Drops all but the best cells. The others stay in their order, row by row through the grids, which spares cache misses.
void BandFinder::keep_best(size_t count) {
    if (cells_.size() <= count) return;
    std::vector<Cell> order = cells_;
    std::nth_element(order.begin(), order.begin() + count, order.end(), better);
    std::erase_if(cells_, [&](const Cell &cell) { return !better(cell, order[count]); });
}

// The first of Rows x Columns points around (x, z), Step quarts apart, on both sides, in steps of continentalness' grid. Side B is
// moved by up to half a step.
template <int Step, int Rows, int Columns> struct Lattice {
    static constexpr int kStep = Step / kGridStep;
    int ax, az, bx, bz;
    Lattice(int x, int z)
        : ax(first(x, Columns)), az(first(z, Rows)), bx(first(x * worldgen::kSideB, Columns)), bz(first(z * worldgen::kSideB, Rows)) {}
    static int first(double centre, int count) { return int(std::lround(centre / kGridStep)) - (count - 1) * kStep / 2; }
};

// Loads what probabilities() will read. Nearly all of its time is waiting for memory otherwise.
template <int Step, int Rows, int Columns> void BandFinder::fetch(int x, int z) const {
    const Lattice<Step, Rows, Columns> l(x, z);
    constexpr int kStep = l.kStep, kLine = 64 / sizeof(float), kLast = (Columns - 1) * kStep;
    for (int j = 0; j < Rows; j++) {
        const float *ca = a_.c.at(l.ax, l.az + j * kStep), *cb = b_.c.at(l.bx, l.bz + j * kStep);
        for (int i = 0; i < kLast; i += kLine) __builtin_prefetch(ca + i), __builtin_prefetch(cb + i);
        __builtin_prefetch(ca + kLast), __builtin_prefetch(cb + kLast);
        const float *ta = a_.t.at(l.ax >> 1, (l.az + j * kStep) >> 1), *tb = b_.t.at(l.bx >> 1, (l.bz + j * kStep) >> 1);
        __builtin_prefetch(ta), __builtin_prefetch(ta + kLast / 2), __builtin_prefetch(tb), __builtin_prefetch(tb + kLast / 2);
    }
}

// Probability of the biome at the points of a Lattice. Each row holds Parts pieces: the columns i with i % Parts = 0, then those
// with 1 and so on.
template <int Step, int Parts, int Rows, int Columns> void BandFinder::probabilities(int x, int z, float (&out)[Rows][Columns]) const {
    const Lattice<Step, Rows, Columns> l(x, z);
    constexpr int kStep = l.kStep, kSpread = kStep * Parts, kCount = Columns / Parts;
    static_assert(kSpread % 2 == 0);                      // then a piece takes whole steps in temperature's grid too
    for (int j = 0; j < Rows; j++)
        for (int part = 0; part < Parts; part++) {
            const int ax = l.ax + part * kStep, bx = l.bx + part * kStep, az = l.az + j * kStep, bz = l.bz + j * kStep;
            const float *ta = a_.t.at(ax >> 1, az >> 1), *tb = b_.t.at(bx >> 1, bz >> 1), *ca = a_.c.at(ax, az), *cb = b_.c.at(bx, bz);
            float t[kCount], c[kCount], *to = &out[j][part * kCount];    // apart from the sums, so that these are vectorised whole
            for (int i = 0; i < kCount; i++) t[i] = ta[i * (kSpread / 2)] + tb[i * (kSpread / 2)];
            for (int i = 0; i < kCount; i++) c[i] = ca[i * kSpread] + cb[i * kSpread];
#pragma GCC ivdep
            for (int i = 0; i < kCount; i++) to[i] = kRangeT(t[i]) * kRangeC(c[i]);
        }
}

const std::vector<Place> &BandFinder::run(worldgen::World &world, const std::function<bool()> &stopped) {
    const FastNoise<2> t(world.noise(worldgen::Temperature));
    const FastNoise<kOctaves> c(world.noise(worldgen::Continentalness));
    places_.clear();
    build<0>(a_, t, c);
    if (stopped()) return places_;
    build<1>(b_, t, c);
    scan(stopped);

    const auto stopped_at = [&](const Cell &cell) { return (&cell - cells_.data()) % 64 == 0 && stopped(); };
    constexpr int kFew = 8, kFewStep = 256;
    static const Window<kFew> few(kFewStep);
    for (Cell &cell : cells_) {
        if (stopped_at(cell)) return places_;
        float point[kFew][kFew], column[kFew];
        if (const Cell *next = &cell + 4; next < cells_.data() + cells_.size()) fetch<kFewStep, kFew, kFew>(next->x, next->z);
        probabilities<kFewStep, 1>(cell.x, cell.z, point);
        few.columns(point, 0, column);
        cell.score = few.sum(column);
    }
    keep_best(kLooked);

    constexpr int kMany = 23, kManyStep = 64;
    constexpr int kMove = 2, kMovesX = 5, kMovesZ = 9;    // the window's positions in the cell and, along z, in the row left out
    constexpr int kColumns = kMany + (kMovesX - 1) * kMove + 1;    // one more than needed, for whole vectors
    constexpr int kRows = kMany + (kMovesZ - 1) * kMove;
    static const Window<kMany> many(kManyStep);
    for (Cell &cell : cells_) {
        if (stopped_at(cell)) return places_;
        float point[kRows][kColumns], column[kColumns + simd::kLanes] = {};
        if (const Cell *next = &cell + 1; next < cells_.data() + cells_.size()) fetch<kManyStep, kRows, kColumns>(next->x, next->z);
        probabilities<kManyStep, kMove>(cell.x, cell.z, point);
        Cell best{-1, 0, 0};
        for (int j = 0; j < kMovesZ; j++) {
            many.columns(point, j * kMove, column);
            const simd::Floats score = many.sums([&](int i) { return column + i % kMove * (kColumns / kMove) + i / kMove; });
            for (int i = 0; i < kMovesX; i++)
                if (score[i] > best.score)
                    best = {score[i], cell.x + (i - kMovesX / 2) * kMove * kManyStep, cell.z + (j - kMovesZ / 2) * kMove * kManyStep};
        }
        cell = best;
    }
    std::sort(cells_.begin(), cells_.end(), better);

    // The tables put side B up to half a grid step off, which blurs the order. So the places that remain get exact values.
    constexpr int kSpacing = 700;                         // quarts between two places
    std::vector<Cell> apart;
    for (const Cell &cell : cells_) {
        if (apart.size() == kPlaces) break;
        if (std::none_of(apart.begin(), apart.end(), [&](const Cell &o) {
                return std::abs(o.x - cell.x) < kSpacing && std::abs(o.z - cell.z) < kSpacing;
            })) apart.push_back(cell);
    }
    const auto add_row = [](const auto &noise, int x, int z, float (&sum)[kMany]) {
        float part[kMany];
        for (int k = 0; k < noise.kParts; k++) {
            noise.row(k, x, z, kManyStep, kMany, part);
            for (int i = 0; i < kMany; i++) sum[i] += part[i];
        }
    };
    for (const Cell &cell : apart) {
        if (stopped()) return places_;
        const int first_x = cell.x - kMany / 2 * kManyStep;
        float share = 0;
        for (int j = 0; j < kMany; j++) {
            const int z = cell.z + (j - kMany / 2) * kManyStep;
            float value_t[kMany] = {}, value_c[kMany] = {}, point[kMany];
            add_row(t, first_x, z, value_t);
            if (std::none_of(value_t, value_t + kMany, [](float v) { return kRangeT(v) > 0; })) continue;
            add_row(c, first_x, z, value_c);
            for (int i = 0; i < kMany; i++) point[i] = kRangeT(value_t[i]) * kRangeC(value_c[i]);
            share += many.weight[j] * many.sum(point);
        }
        if (share >= kBand.min_share) places_.push_back({int32_t(std::ldexp(share, kShareBits)), {cell.x, cell.z}});
    }
    std::sort(places_.begin(), places_.end(), [](const Place &a, const Place &b) {
        return a.share != b.share ? a.share > b.share : a.at.x != b.at.x ? a.at.x < b.at.x : a.at.z < b.at.z;
    });
    return places_;
}

}  // namespace places
