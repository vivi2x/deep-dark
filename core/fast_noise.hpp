#pragma once
// A climate noise at Y = 0 in floats (error about 1e-5), several times as fast as WorldNoise::sample: the hashes and
// gradients of the slice are folded into tables. FastShift gives the places where the game samples it.
#include "noise.hpp"
#include "simd.hpp"
#include <algorithm>

namespace worldgen {

inline simd::Floats fade8(const simd::Floats &t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }
inline simd::Floats lerp8(const simd::Floats &t, const simd::Floats &a, const simd::Floats &b) { return a + t * (b - a); }

// A plane through an octave, around a tile of 8 x 8 points: between two rows of its corners it is a blend of lines. Of each corner the
// value there and the slopes along x and z, both layers in one.
struct Corners {
    static constexpr int kSide = simd::kLanes;            // of corners
    static constexpr float kMostMove = .75f;              // cells per point: at most .75 * 7 cells and their far corners
    // Zeros, since add() calculates with whole rows: what lies in memory can be numbers that are very slow to calculate with.
    float value[kSide][kSide] = {}, along_x[kSide][kSide] = {}, along_z[kSide][kSide] = {};

    // How many corners eight points need that begin `first` behind a corner.
    static int needed(float first, float move) { return int(first + 7 * move) + 2; }
    // Adds the octave at the points (first_x + i * move, first_z + j * move), in cells from the first corner, to sum[j][i].
    void add(float first_x, float first_z, float move, simd::Floats (&sum)[8]) const {
        using simd::Floats, simd::Ints;
        constexpr Floats kLane = {0, 1, 2, 3, 4, 5, 6, 7};
        const Floats at_x = first_x + kLane * move;
        const Ints left = __builtin_convertvector(at_x, Ints);
        const Floats fx = at_x - __builtin_convertvector(left, Floats), tx = fade8(fx);
        // The noise on each row of corners, and its slope across the row there: the rows of points between two of them share these.
        Floats on_row[kSide], across[kSide];
        for (int r = 0; r < needed(first_z, move); r++) {
            const Floats corner = simd::load<Floats>(value[r]), slope = simd::load<Floats>(along_x[r]),
                         tilt = simd::load<Floats>(along_z[r]);
            on_row[r] = lerp8(tx, simd::pick(corner, left) + simd::pick(slope, left) * fx,
                              simd::pick(corner, left + 1) + simd::pick(slope, left + 1) * (fx - 1));
            across[r] = lerp8(tx, simd::pick(tilt, left), simd::pick(tilt, left + 1));
        }
        for (int j = 0; j < 8; j++) {
            const float at_z = first_z + float(j) * move;
            const int r = int(at_z);
            const float fz = at_z - float(r);
            sum[j] += lerp8(simd::all(fade(fz)), on_row[r] + across[r] * fz, on_row[r + 1] + across[r + 1] * (fz - 1));
        }
    }
};

// 8 x 8 points near a tile's corner (x, z), any distance apart: point (i, j) is (x + dx[j][i], z + dz[j][i]).
struct TilePoints {
    simd::Floats dx[8], dz[8];
    float low_x, high_x, low_z, high_z;                   // of all of them
};

template <int Octaves>
class FastNoise {
public:
    static constexpr int kParts = 2 * Octaves;            // octaves of both sides in turn, the largest first

    explicit FastNoise(const WorldNoise &noise) {
        for (int k = 0; k < kParts; k++) {
            const int side = k & 1;
            const Lattice &p = noise.level[k >> 1].side[side];
            const LevelSpec &level = noise.spec().level[k >> 1];
            Octave &o = octave_[k];
            for (int i = 0; i < 512; i++) o.permutation[i] = p.permutation[i & 255];
            for (int dy = 0; dy < 2; dy++) {
                for (int i = 0; i < 256; i++) o.column[dy][i] = column_start(p.permutation, i, p.ground.layer + dy);
                o.column[dy][256] = o.column[dy][0];
                for (int h = 0; h < 16; h++) o.gradient_y[dy][h] = float(gradient(h).y * (p.ground.rest - dy));
            }
            o.origin_x = p.origin.x, o.origin_z = p.origin.z;
            o.frequency = level.frequency * (side ? kSideB : 1.);
            o.weight = float(noise.spec().factor * level.weight);
            o.fade_y = float(p.ground.fade);
        }
        rest_[kParts] = 0;
        for (int k = kParts - 1; k >= 0; k--) rest_[k] = rest_[k + 1] + 1.04f * octave_[k].weight;   // |Perlin| < 1.04
    }

    float operator()(double x, double z) const {
        float sum = 0;
        for (int k = 0; k < kParts; k++) sum += part(k, x, z);
        return sum;
    }
    // No sum of the parts from k on is larger than this.
    float rest(int k) const { return rest_[k]; }

    float part(int k, double x, double z) const {
        const Octave &o = octave_[k];
        const double px = x * o.frequency + o.origin_x, pz = z * o.frequency + o.origin_z;
        const double bx = std::floor(px), bz = std::floor(pz);
        const int ix = int(bx), iz = int(bz) & 255;
        const float fx = float(px - bx), fz = float(pz - bz), tx = fade(fx), tz = fade(fz);
        float layer[2];
        for (int dy = 0; dy < 2; dy++) {
            const uint8_t *left = o.permutation + o.column[dy][ix & 255], *right = o.permutation + o.column[dy][(ix + 1) & 255];
            auto corner = [&](const uint8_t *column, int dz, float dx) {
                const int h = column[(iz + dz) & 255] & 15;
                return kGradientX[h] * dx + o.gradient_y[dy][h] + kGradientZ[h] * (fz - dz);
            };
            const float near = interpolate(tx, corner(left, 0, fx), corner(right, 0, fx - 1));
            const float far = interpolate(tx, corner(left, 1, fx), corner(right, 1, fx - 1));
            layer[dy] = interpolate(tz, near, far);
        }
        return o.weight * interpolate(o.fade_y, layer[0], layer[1]);
    }
    // The same for eight points.
    simd::Floats part(int k, const simd::Doubles &x, const simd::Doubles &z) const {
        using simd::Floats, simd::Ints;
        const Octave &o = octave_[k];
        Ints ix, iz;
        Floats fx, fz;
        split(x * o.frequency + o.origin_x, ix, fx);
        split(z * o.frequency + o.origin_z, iz, fz);
        const Floats tx = fade8(fx), tz = fade8(fz);
        const Ints left = ix & 255, row = iz & 255;
        Floats layer[2];
        for (int dy = 0; dy < 2; dy++) {
            // Neighbours lie side by side in the tables, so one look gives two of them.
            const Ints columns = simd::gather_run(o.column[dy], left);
            const Ints hash0 = simd::gather_run(o.permutation, (columns & 255) + row);
            const Ints hash1 = simd::gather_run(o.permutation, (columns >> 8 & 255) + row);
            auto corner = [&](const Ints &h, const Floats &dx, const Floats &dz) {
                return simd::pick(kGradientX, h) * dx + simd::pick(o.gradient_y[dy], h) + simd::pick(kGradientZ, h) * dz;
            };
            const Floats near = lerp8(tx, corner(hash0 & 15, fx, fz), corner(hash1 & 15, fx - 1, fz));
            const Floats far = lerp8(tx, corner(hash0 >> 8 & 15, fx, fz - 1), corner(hash1 >> 8 & 15, fx - 1, fz - 1));
            layer[dy] = lerp8(tz, near, far);
        }
        return o.weight * lerp8(simd::all(o.fade_y), layer[0], layer[1]);
    }

    double frequency(int k) const { return octave_[k].frequency; }
    // part(k, x + i * step, z) for i in [0, count), several times as fast: the corners of a cell are worked out once. The row must
    // not be longer than the octave's period of 256 cells.
    void row(int k, double x, double z, double step, int count, float *out) const {
        const Octave &o = octave_[k];
        const double pz = z * o.frequency + o.origin_z, start = x * o.frequency + o.origin_x;
        const double bz = std::floor(pz), first = std::floor(start);
        const int iz = int(bz) & 255, columns = int((count - 1) * step * o.frequency + (start - first)) + 2;
        const float fz = float(pz - bz), tz = fade(fz);
        constexpr int kMostColumns = 258;                 // of corners: 256 cells that begin inside one
        float value[kMostColumns], slope[kMostColumns];   // of each column, at the column and per cell
        std::fill(value, value + columns, 0.f), std::fill(slope, slope + columns, 0.f);
        for (int corner = 0; corner < 4; corner++) {
            const int dy = corner & 1, dz = corner >> 1;
            const float weight = o.weight * (dy ? o.fade_y : 1 - o.fade_y) * (dz ? tz : 1 - tz);
            for (int i = 0; i < columns; i++) {
                const int h = o.permutation[o.column[dy][(int(first) + i) & 255] + ((iz + dz) & 255)] & 15;
                value[i] += weight * (o.gradient_y[dy][h] + kGradientZ[h] * (fz - float(dz)));
                slope[i] += weight * kGradientX[h];
            }
        }
#pragma GCC ivdep
        for (int i = 0; i < count; i++) {
            const double px = i * step * o.frequency + (start - first);
            const int c = int(px);
            const float fx = float(px - c), left = value[c] + slope[c] * fx, right = value[c + 1] + slope[c + 1] * (fx - 1);
            out[i] = left + fade(fx) * (right - left);
        }
    }

    // Part k over its whole period of 256 x 256 cells, PerCell points per cell and axis, from the place of (0, 0) on: calls
    // f(j, row) for every row, not in order. Takes a fraction of the time of row(), since the points lie the same way in every cell.
    template <int PerCell, class F> void period(int k, F &&f) const {
        constexpr int kCells = 256, kPoints = kCells * PerCell;
        const Octave &o = octave_[k];
        const auto start = [](double origin) { return int(std::floor(origin * PerCell)) & (kPoints - 1); };
        const auto offset = [](double origin) { return float(origin - std::floor(origin * PerCell) / PerCell); };
        const int start_x = start(o.origin_x), start_z = start(o.origin_z);
        const float offset_x = offset(o.origin_x), offset_z = offset(o.origin_z);
        float left[PerCell], left_slope[PerCell], right[PerCell], right_slope[PerCell];    // what a point takes of the corners beside it
        for (int i = 0; i < PerCell; i++) {
            const float fx = offset_x + float(i) / PerCell, tx = fade(fx);
            left[i] = 1 - tx, left_slope[i] = (1 - tx) * fx, right[i] = tx, right_slope[i] = tx * (fx - 1);
        }
        struct Line { float value[kCells + 1], along_x[kCells + 1], along_z[kCells + 1]; } lines[2];
        const auto fill = [&](Line &line, int z) {
            for (int i = 0; i <= kCells; i++) corner(o, i, z, line.value[i], line.along_x[i], line.along_z[i]);
        };
        fill(lines[0], 0);
        for (int z = 0; z < kCells; z++) {
            const Line &near = lines[z & 1], &far = lines[~z & 1];
            fill(lines[~z & 1], z + 1);
            for (int j = 0; j < PerCell; j++) {
                const float fz = offset_z + float(j) / PerCell, tz = fade(fz);
                float value[kCells + 1], slope[kCells + 1], point[kPoints], row[kPoints];
                for (int i = 0; i <= kCells; i++) {
                    value[i] = interpolate(tz, near.value[i] + near.along_z[i] * fz, far.value[i] + far.along_z[i] * (fz - 1));
                    slope[i] = interpolate(tz, near.along_x[i], far.along_x[i]);
                }
                for (int c = 0; c < kCells; c++)
                    for (int i = 0; i < PerCell; i++)
                        point[c * PerCell + i] = value[c] * left[i] + slope[c] * left_slope[i] + value[c + 1] * right[i] +
                                                 slope[c + 1] * right_slope[i];
                std::rotate_copy(point, point + start_x, point + kPoints, row);
                f((z * PerCell + j - start_z) & (kPoints - 1), row);
            }
        }
    }

    // Adds part k at the 8 x 8 points (x + i * step, z + j * step) to sum[j][i], for the rows j in `rows` at least. Where a tile spans
    // few cells of the octave this takes a fraction of the time per point.
    void add_tile(int k, int x, int z, int step, unsigned rows, simd::Floats (&sum)[8]) const {
        using simd::Floats, simd::Ints;
        const Octave &o = octave_[k];
        const float move = float(step * o.frequency);     // cells per point
        if (move > Corners::kMostMove) return add_wide_tile(o, x, z, step, rows, sum);
        const double px = x * o.frequency + o.origin_x, pz = z * o.frequency + o.origin_z;
        const double bx = std::floor(px), bz = std::floor(pz);
        const float first_x = float(px - bx), first_z = float(pz - bz);
        Corners corners;
        const int across = Corners::needed(first_x, move), down = Corners::needed(first_z, move);
        for (int j = 0; j < down; j++)
            for (int i = 0; i < across; i++)
                corner(o, int(bx) + i, int(bz) + j, corners.value[j][i], corners.along_x[j][i], corners.along_z[j][i]);
        corners.add(first_x, first_z, move, sum);
    }

    // The same at the points of a tile with its corner at (x, z).
    void add_points(int k, int x, int z, const TilePoints &at, unsigned rows, simd::Floats (&sum)[8]) const {
        using simd::Floats, simd::Ints;
        const Octave &o = octave_[k];
        const float move = float(o.frequency);
        const double px = x * o.frequency + o.origin_x, pz = z * o.frequency + o.origin_z;
        const double bx = std::floor(px + at.low_x * o.frequency), bz = std::floor(pz + at.low_z * o.frequency);
        const float first_x = float(px - bx), first_z = float(pz - bz);
        constexpr int kSide = 4;                          // corners that fit into a table for simd::pick
        const int across = int(first_x + at.high_x * move) + 2, down = int(first_z + at.high_z * move) + 2;
        if (across > kSide || down > kSide) {
            for (; rows; rows &= rows - 1) {
                const int j = __builtin_ctz(rows);
                sum[j] += part(k, double(x) + __builtin_convertvector(at.dx[j], simd::Doubles),
                               double(z) + __builtin_convertvector(at.dz[j], simd::Doubles));
            }
            return;
        }
        float value[kSide * kSide], along_x[kSide * kSide], along_z[kSide * kSide];
        for (int j = 0; j < down; j++)
            for (int i = 0; i < across; i++) {
                const int c = j * kSide + i;
                corner(o, int(bx) + i, int(bz) + j, value[c], along_x[c], along_z[c]);
            }
        // of(table, i, j): the entries for the corners i to the right and j below each point's own
        const auto blend = [&](const Floats &fx, const Floats &fz, auto &&of) {
            const auto line = [&](int i, int j) {
                return of(value, i, j) + of(along_x, i, j) * (fx - float(i)) + of(along_z, i, j) * (fz - float(j));
            };
            const Floats tx = fade8(fx);
            return lerp8(fade8(fz), lerp8(tx, line(0, 0), line(1, 0)), lerp8(tx, line(0, 1), line(1, 1)));
        };
        const bool one_cell = across == 2 && down == 2;
        for (; rows; rows &= rows - 1) {
            const int j = __builtin_ctz(rows);
            const Floats at_x = first_x + at.dx[j] * move, at_z = first_z + at.dz[j] * move;
            if (one_cell) {
                sum[j] += blend(at_x, at_z, [&](const float *table, int i, int below) { return simd::all(table[below * kSide + i]); });
                continue;
            }
            const Ints cx = __builtin_convertvector(at_x, Ints), cz = __builtin_convertvector(at_z, Ints), cell = cz * kSide + cx;
            sum[j] += blend(at_x - __builtin_convertvector(cx, Floats), at_z - __builtin_convertvector(cz, Floats),
                            [&](const float *table, int i, int below) { return simd::pick(table, cell + (below * kSide + i)); });
        }
    }

private:
    static constexpr float kGradientX[16] = {1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0};
    static constexpr float kGradientZ[16] = {0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1};

    struct Octave {
        uint8_t permutation[512], column[2][257];
        float gradient_y[2][16];
        double origin_x, origin_z, frequency;
        float weight, fade_y;
    } octave_[kParts];
    float rest_[kParts + 1];

    // The same where the points lie about a cell or more apart: as part() has it to the last bit, but what the points of a column or
    // a row have in common is worked out once.
    static void add_wide_tile(const Octave &o, int x, int z, int step, unsigned rows, simd::Floats (&sum)[8]) {
        using simd::Floats, simd::Ints, simd::Doubles;
        constexpr Doubles kLane = {0, 1, 2, 3, 4, 5, 6, 7};
        Ints ix, iz, column[2][2];                        // column: by layer; left and right of the point
        Floats fx, fz;
        split((double(x) + kLane * double(step)) * o.frequency + o.origin_x, ix, fx);
        split((double(z) + kLane * double(step)) * o.frequency + o.origin_z, iz, fz);
        for (int dy = 0; dy < 2; dy++) {
            const Ints both = simd::gather_run(o.column[dy], ix & 255);
            column[dy][0] = both & 255, column[dy][1] = both >> 8 & 255;
        }
        const Floats tx = fade8(fx), tz = fade8(fz);
        for (; rows; rows &= rows - 1) {
            const int j = __builtin_ctz(rows);
            Floats layer[2];
            for (int dy = 0; dy < 2; dy++) {
                // By hash, for the lattice rows before and behind the points: the corner's value without its part along x. A gradient
                // has only two parts that are not 0, so their order makes no difference.
                float value[2][16];
                for (int h = 0; h < 16; h++) {
                    value[0][h] = o.gradient_y[dy][h] + kGradientZ[h] * fz[j];
                    value[1][h] = o.gradient_y[dy][h] + kGradientZ[h] * (fz[j] - 1);
                }
                Floats near[2], far[2];                   // left and right
                for (int side = 0; side < 2; side++) {
                    const Ints hash = simd::gather_run(o.permutation, column[dy][side] + (iz[j] & 255));
                    const Ints h0 = hash & 15, h1 = hash >> 8 & 15;
                    const Floats dx = fx - float(side);
                    near[side] = simd::pick(value[0], h0) + simd::pick(kGradientX, h0) * dx;
                    far[side] = simd::pick(value[1], h1) + simd::pick(kGradientX, h1) * dx;
                }
                layer[dy] = lerp8(simd::all(tz[j]), lerp8(tx, near[0], near[1]), lerp8(tx, far[0], far[1]));
            }
            sum[j] += o.weight * lerp8(simd::all(o.fade_y), layer[0], layer[1]);
        }
    }
    // One corner of Corners.
    static void corner(const Octave &o, int column, int row, float &value, float &along_x, float &along_z) {
        const float low = o.weight * (1 - o.fade_y), high = o.weight * o.fade_y;
        const int a = o.permutation[o.column[0][column & 255] + (row & 255)] & 15;
        const int b = o.permutation[o.column[1][column & 255] + (row & 255)] & 15;
        value = low * o.gradient_y[0][a] + high * o.gradient_y[1][b];
        along_x = low * kGradientX[a] + high * kGradientX[b];
        along_z = low * kGradientZ[a] + high * kGradientZ[b];
    }
    // Lattice cell and position in it.
    static void split(const simd::Doubles &v, simd::Ints &cell, simd::Floats &fraction) {
        cell = __builtin_convertvector(v, simd::Ints);    // rounds towards zero
        fraction = __builtin_convertvector(v - __builtin_convertvector(cell, simd::Doubles), simd::Floats);
        const simd::Ints below = fraction < 0;            // -1 where v is negative and not whole
        cell += below;
        fraction -= __builtin_convertvector(below, simd::Floats);
    }
};

// The game samples the noises of quart (x, z) not there but up to a few quarts away, see World::shifted. This gives those places
// for a tile of 8 x 8 quarts, about 4e-5 quarts off.
class FastShift {
public:
    explicit FastShift(const WorldNoise &noise) : along_x_(noise) {
        for (int k = 0; k < kParts; k++) {
            const int side = k & 1;
            const Lattice &p = noise.level[k >> 1].side[side];
            const LevelSpec &level = noise.spec().level[k >> 1];
            Octave &o = octave_[k];
            const int slice = int(std::floor(p.origin.z));
            const float fz = float(p.origin.z - slice), high = fade(fz), weight = float(noise.spec().factor * level.weight);
            for (int i = 0; i < 256; i++) {
                o.permutation[i] = p.permutation[i];
                float *corner = o.corner[i];
                corner[0] = corner[1] = corner[2] = 0;
                for (int layer = 0; layer < 2; layer++) {
                    const Gradient g = gradient(p.permutation[(i + slice + layer) & 255]);
                    const float share = weight * (layer ? high : 1 - high);
                    corner[0] += share * float(g.z) * (fz - float(layer));
                    corner[1] += share * float(g.y), corner[2] += share * float(g.x);
                }
            }
            o.origin_x = p.origin.x, o.origin_y = p.origin.y;
            o.frequency = level.frequency * (side ? kSideB : 1.);
        }
    }
    // Quart (x + i, z + j) is point (i, j).
    TilePoints points(int x, int z) const {
        using simd::Floats;
        constexpr Floats kLane = {0, 1, 2, 3, 4, 5, 6, 7};
        TilePoints out;
        Floats dx[8] = {}, dz[8] = {};
        for (int k = 0; k < kParts; k++) along_x_.add_tile(k, x, z, 1, 255, dx), add_along_z(octave_[k], x, z, dz);
        Floats low_x = simd::all(1e9f), high_x = -low_x, low_z = low_x, high_z = high_x;
        for (int j = 0; j < 8; j++) {
            out.dx[j] = kLane + 4.f * dx[j], out.dz[j] = float(j) + 4.f * dz[j];
            low_x = out.dx[j] < low_x ? out.dx[j] : low_x, high_x = out.dx[j] > high_x ? out.dx[j] : high_x;
            low_z = out.dz[j] < low_z ? out.dz[j] : low_z, high_z = out.dz[j] > high_z ? out.dz[j] : high_z;
        }
        out.low_x = low_x[0], out.high_x = high_x[0], out.low_z = low_z[0], out.high_z = high_z[0];
        for (int i = 1; i < 8; i++) {
            out.low_x = std::fmin(out.low_x, low_x[i]), out.high_x = std::fmax(out.high_x, high_x[i]);
            out.low_z = std::fmin(out.low_z, low_z[i]), out.high_z = std::fmax(out.high_z, high_z[i]);
        }
        return out;
    }

private:
    static constexpr int kOctaves = 3, kParts = 2 * kOctaves;
    // The shift along z is the noise at (z, x, 0): x takes the place of y, and the slice is a plane of constant third coordinate.
    struct Octave {
        uint8_t permutation[256];
        float corner[256][3];                             // by the hash of the first two coordinates: value, slope along x and z
        double origin_x, origin_y, frequency;
    } octave_[kParts];
    const FastNoise<kOctaves> along_x_;                   // the noise at (x, 0, z)

    static void add_along_z(const Octave &o, int x, int z, simd::Floats (&sum)[8]) {
        const double px = x * o.frequency + o.origin_y, pz = z * o.frequency + o.origin_x;
        const double bx = std::floor(px), bz = std::floor(pz);
        const float first_x = float(px - bx), first_z = float(pz - bz), move = float(o.frequency);
        static_assert(kSideB / 2 < Corners::kMostMove);
        Corners corners;
        const int across = Corners::needed(first_x, move), down = Corners::needed(first_z, move);
        for (int j = 0; j < down; j++) {
            const int row = o.permutation[(int(bz) + j) & 255];
            for (int i = 0; i < across; i++) {
                const float *corner = o.corner[o.permutation[(row + int(bx) + i) & 255]];
                corners.value[j][i] = corner[0], corners.along_x[j][i] = corner[1], corners.along_z[j][i] = corner[2];
            }
        }
        corners.add(first_x, first_z, move, sum);
    }
};

}  // namespace worldgen
