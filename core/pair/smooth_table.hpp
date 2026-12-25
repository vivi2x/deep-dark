#pragma once
// The lowest octave of a climate noise, blurred, over its whole period.
//
// An octave repeats every 256 lattice units. Features as large as a record biome show in it after a Gaussian blur. Both noises
// are sampled on one grid, every half unit of the first one. That is a whole unit of the second one if its lattice is twice
// as fine. The blurred value is linear in the corner gradients, and along z every lattice column is the same
// 256-periodic hash sequence, shifted. So the field needs no blur passes:
//   value(x, z) = sum over dy < 2, d < Columns of table[dy][d][(column[dy][x + d] + z) mod 256]
// with small tables per parity of the grid, stored as biased 16-bit integers. The GPU code does the same sums.
#include "biome.hpp"
#include <algorithm>
#include <array>
#include <vector>

namespace smooth {

using biome::Blur, worldgen::Lattice;

HOST_DEVICE inline int first_column(float f, int columns) { return (f < .5f ? 0 : 1) - columns / 2; }

// Weight of corner column d for a sample at fraction f of a lattice cell: the blur applied to the fade curve (w0) and to
// the fade curve times the distance (w1).
struct Moments { float w0, w1; };
HOST_DEVICE inline Moments moments(float f, int d, float falloff) {
    float total = 0, w0 = 0, w1 = 0;
    for (int a = -7; a <= 7; a++) {
        const float t = f + 0.5f * a - d, distance = fabsf(t);
        const float k = expf(-falloff * a * a), p = distance >= 1.f ? 0.f : k * (1.f - worldgen::fade(distance));
        total += k;
        w0 += p;
        w1 += p * t;
    }
    return {w0 / total, w1 / total};
}

// One octave on the CPU, one parity of the grid at a time. Step: lattice units between grid points of the same parity, 1 or 2.
// With 2, one set of tables serves all parities. Entries are value * weight * scale plus a bias.
template <Blur B, int Step>
class Slice {
public:
    static constexpr int Columns = B.columns;

    Slice(const Lattice &p, float weight, float scale) : p_(p), weight_(weight), scale_(scale) {
        for (int i = 0; i < 256; i++)
            for (int dy = 0; dy < 2; dy++) column_[dy][i] = worldgen::column_start(p.permutation, i, p.ground.layer + dy);
    }

    // Tables for the grid points (2 x + parity_x, 2 z + parity_z). Returns the bias of a sum, in units of `weight`.
    float build(int parity_x, int parity_z) {
        parity_x_ = parity_x, parity_z_ = parity_z;
        if constexpr (Step == 2) {                        // on whole units: shifting the index is enough
            if (built_) return bias(0);
            built_ = true, parity_x = parity_z = 0;
        }
        const double bx = p_.origin.x + 0.5 * parity_x, bz = p_.origin.z + 0.5 * parity_z;
        const int ix = int(std::floor(bx)), iz = int(std::floor(bz));
        const float fx = float(bx - ix), fz = float(bz - iz), fy = float(p_.ground.rest), vy = float(p_.ground.fade);
        const int first_x = first_column(fx, Columns), first_z = first_column(fz, Columns);
        Moments mx[Columns], mz[Columns];
        float reach_z = 0;
        for (int d = 0; d < Columns; d++) {
            mx[d] = moments(fx, first_x + d, B.falloff);
            mz[d] = moments(fz, first_z + d, B.falloff);
            reach_z += std::fabs(mz[d].w1);
        }
        float along_z[3][256] = {};                       // hash sequence folded with the z weights, per gradient axis
        for (int d = 0; d < Columns; d++)
            for (int k = 0; k < 256; k++) {
                const auto g = worldgen::gradient(p_.permutation[(k + iz + first_z + d) & 255]);
                along_z[0][k] += mz[d].w0 * float(g.x);
                along_z[1][k] += mz[d].w0 * float(g.y);
                along_z[2][k] += mz[d].w1 * float(g.z);
            }
        x0_ = ix + first_x;
        float sum = 0;
        std::fill(std::begin(bias_), std::end(bias_), 0.f);
        for (int t = 0; t < 2 * Columns; t++) {
            const int dy = t / Columns;
            const Moments m = mx[t % Columns];
            const float w = weight_ * (dy ? vy : 1.f - vy);
            const float cx = w * m.w1, cy = w * (fy - float(dy)) * m.w0, cz = w * m.w0;
            const float bias = std::fabs(cx) + std::fabs(cy) + std::fabs(cz) * reach_z + 1e-6f;   // makes every entry >= 0
            sum += bias;
            for (int k = 0; k < 256; k++) {
                const float v = cx * along_z[0][k] + cy * along_z[1][k] + cz * along_z[2][k] + bias;
                for (int copy = k / kStride; copy < kEntries; copy += 256 / kStride) table_[t][k % kStride][copy] = uint16_t(v * scale_ + .5f);
            }
            bias_[t % Columns] += bias;
        }
        return sum;
    }
    // The bias if `skip` columns at either end are left out.
    float bias(int skip) const {
        float sum = 0;
        for (int d = skip; d < Columns - skip; d++) sum += bias_[d];
        return sum;
    }

    // line[j] += (value + bias) * scale at the grid points (2 x + parity_x, 2 (2 j + odd) + parity_z). Skip leaves out that
    // many columns at either end, where the weights are small.
    template <int Skip>
    void add_half_column(int x, int odd, uint16_t *line) const {
        constexpr int kUsed = Columns - 2 * Skip;
        const uint16_t *in[2 * kUsed];
        const int column = Step == 2 ? 2 * x + parity_x_ : x, shift = Step == 2 ? 2 * odd + parity_z_ : odd;
        for (int t = 0; t < 2 * kUsed; t++) {
            const int dy = t / kUsed, d = Skip + t % kUsed, k = (column_[dy][(column + x0_ + d) & 255] + shift) & 255;
            in[t] = table_[dy * Columns + d][k % kStride] + k / kStride;
        }
        for (int j = 0; j < 128; j++) {
            unsigned sum = line[j];
#pragma GCC unroll 18
            for (int t = 0; t < 2 * kUsed; t++) sum += in[t][j];
            line[j] = uint16_t(sum);
        }
    }

private:
    static constexpr int kStride = 2 * Step;              // lattice units from one entry of a line to the next
    static constexpr int kEntries = 256 / kStride + 128;  // the first 128 of a line repeat: no wrap
    const Lattice &p_;
    const float weight_, scale_;
    uint8_t column_[2][256];
    uint16_t table_[2 * Columns][kStride][kEntries];
    int x0_ = 0, parity_x_ = 0, parity_z_ = 0;
    bool built_ = false;
    float bias_[Columns];
};

constexpr int octave_of(int noise) { return worldgen::kNoiseTable[biome::kNoise[noise].noise].level[0].octave; }
static_assert(octave_of(1) == octave_of(0) || octave_of(1) == octave_of(0) + 1);
template <int Noise> constexpr int kStep = 1 + octave_of(Noise) - octave_of(0);
template <int Noise, Blur B> using NoiseSlice = Slice<B, kStep<Noise>>;

}  // namespace smooth
