#pragma once
// The amplitude of one side of a seed for kSharpness 0: how much of the side is high over an area as wide as a large place.
//
// The field is an estimate from the y components of the gradients alone, each 1, 0 or -1: a wide blur damps what x and z add.
// At every second lattice unit it is
//   sum over both noises and both layers of coefficient * y gradient, blurred by 1 3 6 10 15 18 19 18 15 10 6 3 1 along x and z
// and a side's amplitude is ln(mean of exp(kSharp * field)) / kSharp. Many good spots count as well as one very good spot does,
// because side B meets each of them somewhere in the world.
//
// The blur along z is folded into a table of 256 entries per noise and layer; the one along x is three running sums of five
// columns. All of it is in small integers, equal on every device. The exponential costs next to nothing: the integers are
// chosen so that kOctave of them double it, and then one shift makes an integer the bits of a float whose exponent is the whole
// part and whose mantissa is the rest. Between powers of two that is a straight line, at most 6% above the exponential. Only the
// order in which these floats are added differs between devices.
//
// A side's spread is how much its lattice columns vary: the root mean square over their points. All columns of a noise are the
// same row of 256 blurred gradients, shifted, so it costs next to nothing. A side can only get high where they vary much (the
// two correlate .86), so both sides' spreads are looked at first. Side B's spread then says which seeds are not worth its
// amplitude: those in which side A's amplitude and this spread stay low together.
//
// A soft maximum can have the look at both sides' spreads as well. They are those of its own blurs then, one for each noise.
#include "gate.hpp"
#include <algorithm>
#include <bit>

namespace gate::box {

constexpr float kSharp = 110;                             // of the soft maximum, per noise unit
constexpr int kReach = 6, kSums = 3, kWidth = 5;          // the blur: kSums sums of kWidth, to kReach columns on either side
constexpr int kBlurSum = 125;                             // of the blur's weights
constexpr int kOctave = 512;                              // steps of the blurred field in which its exponential doubles
constexpr float kLog2E = 1.44269504f;
constexpr float kSteps = kSharp * kLog2E * kOctave / (kBlurSum * kBlurSum);   // table entries per noise unit and blur weight
constexpr int kSoftSum = 32;                              // about the sum of a soft maximum's blur in integers
constexpr double kSpreadUnit = 1. / (double(kSteps) * (kSoft ? kSoftSum * kSoftSum : kBlurSum) * 16384);    // of a spread's
                                                          // integer, in noise units
constexpr float kSpreadStep = float(kSpreadUnit);         // for sums with amplitudes, which all devices work out in floats
// 16 bits hold a field from -48 to 80 doublings, -.30 to .50 noise units. Values of .2 are already very rare.
constexpr int kMiddle = 48 * kOctave;                     // the 16 bits of a field of 0

HOST_DEVICE constexpr int blur(int d) {                   // d = 0 .. 2 kReach
    constexpr int weight[2 * kReach + 1] = {1, 3, 6, 10, 15, 18, 19, 18, 15, 10, 6, 3, 1};
    return weight[d];
}
// 1 / e^x for x from 0 to 12.
HOST_DEVICE constexpr double falling(double x) {
    double term = 1, sum = 1;
    for (int i = 1; i < 50; i++) sum += term *= x / i;
    return 1 / sum;
}
// Sum over a noise's blur of the products of its weights at a distance d, both directions together. A soft maximum's blurs differ
// in width, which also changes what they leave along x: that is a factor for each noise, the sum of the weights' squares.
constexpr int kDistances = kSoft ? std::max(kGateBlur[0].blur.columns, kGateBlur[1].blur.columns) : 2 * kReach + 1;
struct Products { int sum[2][kDistances]; };
HOST_DEVICE constexpr Products products_of_blurs() {
    Products out = {};
    for (int noise = 0; noise < 2; noise++) {
        int weight[kDistances] = {}, columns = kDistances;
        if (kSoft) {                                      // smooth::moments at a lattice point, without the distance
            const biome::Blur b = kGateBlur[noise].blur;
            double total = 0;
            const auto part = [&](int a) { return a < -7 || a > 7 ? 0 : falling(double(b.falloff) * a * a); };
            columns = b.columns;
            for (int a = -7; a <= 7; a++) total += part(a);
            for (int i = 0; i < columns; i++) {
                const int a = 2 * (i - columns / 2);
                weight[i] = int(kSoftSum * (part(a) + (part(a - 1) + part(a + 1)) / 2) / total + .5);
            }
        } else {
            for (int i = 0; i < columns; i++) weight[i] = blur(i);
        }
        int squares = 0;
        for (int i = 0; i < columns; i++) squares += weight[i] * weight[i];
        for (int d = 0; d < columns; d++)
            for (int i = 0; i + d < columns; i++)
                out.sum[noise][d] += (d ? 2 : 1) * (kSoft ? squares : 1) * weight[i] * weight[i + d];
    }
    return out;
}
HOST_DEVICE constexpr int products(int noise, int d) {
    constexpr Products all = products_of_blurs();
    return all.sum[kSoft ? noise : 0][d];
}

// The bits of a float that grows as the exponential of a 16-bit field, and a side's amplitude from the sum of its 128 x 128.
HOST_DEVICE constexpr uint32_t power_bits(uint32_t field) { return field << 14; }
HOST_DEVICE inline float amplitude_from(float sum) { return logf(sum * 0x1p65f) / kSharp; }    // 65 = 127 - 48 - 14
static_assert(kOctave == 1 << (23 - 14));

// The weights of the noises times kSteps, in units of 2^-16.
HOST_DEVICE constexpr int fixed_weight(float weight) { return int(weight * kSteps * 65536.f + (weight < 0 ? -.5f : .5f)); }
HOST_DEVICE inline int weight_of(int noise) {
    constexpr int weight[2] = {fixed_weight(kWeight[0]), fixed_weight(kWeight[1])};
    return weight[noise];
}

// Offsets as integers: the fraction of y in units of 2^-28, and the lattice column nearest to x = 0.
HOST_DEVICE inline uint32_t y_fraction(double fy) { return uint32_t(fy * 0x1p28); }
HOST_DEVICE inline int nearest(double offset) { return int(offset) + (offset - int(offset) >= .5); }

// What the y gradients of the upper and of the lower layer are multiplied with, in units of 2^-20: (1 - v) t and v (t - 1),
// with t the y fraction and v its fade curve.
struct Coefficients { int upper, lower; };
HOST_DEVICE inline Coefficients coefficients(uint32_t fraction, int weight) {
    const int64_t one = 1 << 28, t = fraction, cube = (t * t >> 28) * t >> 28;
    const int64_t v = cube * ((t * (6 * t - 15 * one) >> 28) + 10 * one) >> 28;
    return {int(((one - v) * t >> 28) * weight >> 24), int((v * (t - one) >> 28) * weight >> 24)};
}
// Entry of a table: the y gradients blurred along z, times the coefficient.
HOST_DEVICE inline int entry(int gradients, int coefficient) { return (gradients * coefficient + (1 << 19)) >> 20; }

HOST_DEVICE inline int count_bits(uint32_t bits) {
#ifdef __CUDA_ARCH__
    return __popc(bits);
#else
    return __builtin_popcount(bits);
#endif
}
// The 256 y gradients of a noise along z, bit z % 32 of [z / 32]: the gradient is not 0, is -1. The cards collect these bits
// while they shuffle the permutation.
struct Gradients { uint32_t some[8], down[8]; };
inline Gradients gradients_of(const worldgen::Lattice &p) {
    Gradients g = {};
    for (int k = 0; k < 256; k++) {
        const int y = worldgen::gradient(p.permutation[k]).y;
        g.some[k / 32] |= uint32_t(y != 0) << k % 32, g.down[k / 32] |= uint32_t(y < 0) << k % 32;
    }
    return g;
}
// Sum of the squares of a noise's gradients, blurred along z.
// It is the sum over all distances of the gradients' products at that distance, times the blur's own. Gradients are 1, 0 or -1,
// so 32 products at a time are two bit masks: where neither is 0, and where the signs differ.
HOST_DEVICE inline int squares_of(const Gradients &g, int noise) {
    const uint32_t *some = g.some, *down = g.down;
    int sum = 0;
    for (int d = 0; d < kDistances; d++) {
        int same = 0;                                     // products of 1 less those of -1
        for (int i = 0; i < 8; i++) {
            const int next = (i + 1) & 7;
            const uint32_t far_some = d ? some[i] >> d | some[next] << (32 - d) : some[i];
            const uint32_t far_down = d ? down[i] >> d | down[next] << (32 - d) : down[i];
            const uint32_t both = some[i] & far_some;
            same += count_bits(both) - 2 * count_bits(both & (down[i] ^ far_down));
        }
        sum += products(noise, d) * same;
    }
    return sum;
}
// A noise's part of the spread's square.
HOST_DEVICE inline int64_t spread_of(Coefficients c, int squares) {
    return ((int64_t(c.upper) * c.upper + int64_t(c.lower) * c.lower) >> 20) * squares;
}
// The whole part of a root. The square root of a float can be off by one here, and by different amounts on different cards.
HOST_DEVICE inline int whole_root(int64_t square) {
    int64_t root = int64_t(sqrtf(float(square)));
    while (root * root > square) root--;
    while ((root + 1) * (root + 1) <= square) root++;
    return int(root);
}
constexpr int spread_steps(float spread) { return int(spread / kSpreadUnit); }
constexpr bool kLooks = biome::kMinSpreads > 0;            // of a soft maximum: whether it looks at the spreads
constexpr int kLeastSpreadA = spread_steps(biome::kMinSpreadA), kLeastSpreads = spread_steps(biome::kMinSpreads);

static_assert(kSoft || smooth::kStep<1> == 1, "kSharpness 0 needs both noises on the same lattice");

// The processor versions. A side's spread in units of kSpreadUnit, and its amplitude.
inline int spread(const worldgen::Lattice (&p)[2]) {
    int64_t sum = 0;
    for (int n = 0; n < 2; n++)
        sum += spread_of(coefficients(y_fraction(p[n].ground.rest), weight_of(n)), squares_of(gradients_of(p[n]), n));
    return whole_root(sum);
}
inline float amplitude(const worldgen::Lattice (&p)[2]) {
    uint16_t folded[2][2][2][256];                        // [noise][layer][z % 2][z / 2], twice in a row
    int first_x[2], first_z[2];
    for (int n = 0; n < 2; n++) {
        first_x[n] = nearest(p[n].origin.x) - kReach, first_z[n] = nearest(p[n].origin.z);
        int gradients[256] = {};
        for (int k = 0; k < 256; k++)
            for (int d = 0; d <= 2 * kReach; d++)
                gradients[k] += blur(d) * worldgen::gradient(p[n].permutation[(k + d - kReach) & 255]).y;
        const Coefficients c = coefficients(y_fraction(p[n].ground.rest), weight_of(n));
        for (int layer = 0; layer < 2; layer++)
            for (int z = 0; z < 256; z++)
                folded[n][layer][z & 1][z >> 1] = folded[n][layer][z & 1][(z >> 1) + 128]
                    = uint16_t(entry(gradients[z], layer ? c.lower : c.upper));
    }
    // Negative entries wrap around in 16 bits, and so do the sums; only the finished field has to fit.
    uint16_t sums[kSums][128] = {}, inputs[kSums][kWidth][128] = {};    // the running sums and their last inputs
    float total[8] = {};
    for (int t = 0; t < 255 + 2 * kReach; t++) {
        const uint16_t *in[4];
        for (int n = 0; n < 2; n++) {
            const int column = p[n].permutation[(first_x[n] + t) & 255] + p[n].ground.layer;
            for (int layer = 0; layer < 2; layer++) {
                const int z = (p[n].permutation[(column + layer) & 255] + first_z[n]) & 255;
                in[2 * n + layer] = folded[n][layer][z & 1] + (z >> 1);
            }
        }
        uint16_t value[128];
        for (int z = 0; z < 128; z++) value[z] = uint16_t(in[0][z] + in[1][z] + in[2][z] + in[3][z]);
        for (int s = 0; s < kSums; s++) {
            uint16_t *const oldest = inputs[s][t % kWidth], *const sum = sums[s];
            for (int z = 0; z < 128; z++) {
                sum[z] = uint16_t(sum[z] + value[z] - oldest[z]);
                oldest[z] = value[z];
                value[z] = sum[z];
            }
        }
        if (t >= 2 * kReach && t % 2 == 0)
            for (int z = 0; z < 128; z += 8)
                for (int k = 0; k < 8; k++) total[k] += std::bit_cast<float>(power_bits(uint16_t(value[z + k] + kMiddle)));
    }
    float sum = 0;
    for (float part : total) sum += part;
    return amplitude_from(sum);
}

}  // namespace gate::box
