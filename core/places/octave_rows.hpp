#pragma once
// Fast rows of climate noise on a grid of points at Y = 0.
#include "noise.hpp"
#include <vector>

namespace places {

// One octave of one side on the grid of points. It repeats after `period` points.
class OctaveRows {
public:
    // spacing: quarts between the points, a power of two
    OctaveRows(const worldgen::Lattice &octave, double frequency, float weight, int spacing)
        : period(int(256 / (spacing * frequency))), octave_(octave), weight_(weight), step_(spacing * frequency),
          fraction_(period), fade_(period) {
        for (int i = 0; i < 256; i++)
            for (int dy = 0; dy < 2; dy++)
                column_[dy][i] = worldgen::column_start(octave.permutation, i, octave.ground.layer + dy);
        for (int i = 0; i < period; i++) {
            const double x = octave.origin.x + i * step_, cell = std::floor(x);
            if (runs_.empty() || runs_.back().cell != (int(cell) & 255)) runs_.push_back({int(cell) & 255, i, i});
            runs_.back().end = i + 1;
            fraction_[i] = float(x - cell);
            fade_[i] = worldgen::fade(fraction_[i]);
        }
    }
    const int period;

    // Adds the first `period` points of row j.
    void add(int j, float *line) const {
        const double z = octave_.origin.z + (j & (period - 1)) * step_, cell_z = std::floor(z);
        const float fz = float(z - cell_z), tz = worldgen::fade(fz);
        const float ty = float(octave_.ground.fade), fy = float(octave_.ground.rest);
        // Along the row the octave is a blend of two straight lines per lattice cell: value and slope at each lattice column.
        float value[257] = {}, slope[257] = {};
        for (int dy = 0; dy < 2; dy++)
            for (int dz = 0; dz < 2; dz++) {
                const float share = weight_ * (dy ? ty : 1 - ty) * (dz ? tz : 1 - tz);
                float at_column[16], per_cell[16];        // by gradient
                for (int h = 0; h < 16; h++) {
                    const worldgen::Gradient g = worldgen::gradient(h);
                    at_column[h] = share * (g.y * (fy - dy) + g.z * (fz - dz)), per_cell[h] = share * g.x;
                }
                for (int c = 0; c < 256; c++) {
                    const int h = octave_.permutation[(column_[dy][c] + int(cell_z) + dz) & 255] & 15;
                    value[c] += at_column[h], slope[c] += per_cell[h];
                }
            }
        value[256] = value[0], slope[256] = slope[0];
        for (const Run &r : runs_) {
            const float value0 = value[r.cell], slope0 = slope[r.cell], value1 = value[r.cell + 1], slope1 = slope[r.cell + 1];
            for (int i = r.begin; i < r.end; i++) {
                const float left = value0 + slope0 * fraction_[i], right = value1 + slope1 * (fraction_[i] - 1);
                line[i] += left + fade_[i] * (right - left);
            }
        }
    }

private:
    struct Run { int cell, begin, end; };                 // points in the same lattice cell
    const worldgen::Lattice &octave_;
    const float weight_;
    const double step_;                                   // lattice units between points
    uint8_t column_[2][256];
    std::vector<Run> runs_;
    std::vector<float> fraction_, fade_;
};

// Rows of a sum of octaves (OctaveRows or OctaveMeans), the largest one first. All others are added up once, in a tile that repeats.
template <class Octave> class SumRows {
public:
    explicit SumRows(const std::vector<Octave> &octaves) : largest_(octaves.front()) {
        for (size_t k = octaves.size() - 1; k > 0; k--) {
            std::vector<float> finer = std::move(tile_);
            const int finer_side = side_;
            side_ = octaves[k].period;
            tile_.assign(size_t(side_) * side_, 0.f);
            for (int j = 0; j < side_; j++) {
                float *line = &tile_[size_t(j) * side_];
                add_tile(finer, finer_side, j, line, side_);
                octaves[k].add(j, line);
            }
        }
    }
    void row(int j, float *line) const {
        std::fill(line, line + largest_.period, 0.f);
        add_tile(tile_, side_, j, line, largest_.period);
        largest_.add(j, line);
    }

private:
    const Octave &largest_;
    std::vector<float> tile_;
    int side_ = 0;

    static void add_tile(const std::vector<float> &tile, int side, int j, float *line, int points) {
        if (!side) return;
        const float *from = &tile[size_t(j & (side - 1)) * side];
        for (int start = 0; start < points; start += side)
            for (int i = 0; i < side; i++) line[start + i] += from[i];
    }
};

}  // namespace places
