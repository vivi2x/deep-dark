#pragma once
// The game's climate noises: its random numbers, Perlin's improved noise and the noises that are sums of two sides of
// octaves. For the processor and CUDA; the build's -ffp-contract=off keeps every result equal to the game's to the last bit.
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

namespace worldgen {

// ---- random numbers
constexpr uint64_t kSeedXor = 0x6a09e667f3bcc909;         // what a seed is xored with before it is mixed
constexpr uint64_t kGolden = 0x9e3779b97f4a7c15;          // what the second state word is mixed from in addition
constexpr double kSideB = 337. / 331.;                    // side B of a noise is sampled at coordinates times this

HOST_DEVICE constexpr uint64_t rotate_left(uint64_t x, int k) { return x << k | x >> (64 - k); }

// Stafford's mix 13, the finaliser of SplitMix64.
HOST_DEVICE constexpr uint64_t mix(uint64_t x) {
    x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9;
    x = (x ^ x >> 27) * 0x94d049bb133111eb;
    return x ^ x >> 31;
}

// xoroshiro128++
struct Random {
    uint64_t a, b;

    HOST_DEVICE explicit Random(uint64_t seed) : a(mix(seed ^ kSeedXor)), b(mix((seed ^ kSeedXor) + kGolden)) {}
    HOST_DEVICE Random(uint64_t a, uint64_t b) : a(a), b(b) {}

    HOST_DEVICE uint64_t next() {
        const uint64_t result = rotate_left(a + b, 17) + a, both = a ^ b;
        a = rotate_left(a, 49) ^ both ^ both << 21;
        b = rotate_left(both, 28);
        return result;
    }
    // In [0, 1).
    HOST_DEVICE double uniform() { return double(next() >> 11) * 0x1p-53; }
    // In [0, n), by Lemire's method on the low half of a draw.
    HOST_DEVICE uint32_t bounded(uint32_t n) {
        uint64_t product = uint64_t(uint32_t(next())) * n;
        if (uint32_t(product) < n) {
            const uint32_t reject_below = (0u - n) % n;
            while (uint32_t(product) < reject_below) product = uint64_t(uint32_t(next())) * n;
        }
        return uint32_t(product >> 32);
    }
};

// ---- Perlin noise
template <class T> HOST_DEVICE constexpr T fade(T t) { return t * t * t * (t * (t * 6 - 15) + 10); }
template <class T> HOST_DEVICE constexpr T interpolate(T t, T a, T b) { return a + t * (b - a); }

// The 16 directions from the middle of a cube to its edges, four of them twice. Two bits per hash hold a component plus 1: a card
// takes far longer to read a table.
constexpr uint32_t packed(const int (&component)[16]) {
    uint32_t bits = 0;
    for (int i = 0; i < 16; i++) bits |= uint32_t(component[i] + 1) << 2 * i;
    return bits;
}
constexpr uint32_t kGradientX = packed({1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0});
constexpr uint32_t kGradientY = packed({1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1});
constexpr uint32_t kGradientZ = packed({0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1});

struct Gradient { int x, y, z; };
HOST_DEVICE constexpr Gradient gradient(int hash) {
    const int at = 2 * (hash & 15);
    return {int(kGradientX >> at & 3) - 1, int(kGradientY >> at & 3) - 1, int(kGradientZ >> at & 3) - 1};
}

// The same for the processor, for which reading a table is faster. Four numbers each, so that an index is a shift.
struct Direction { double x, y, z, unused; };
constexpr struct Directions {
    Direction of[16];
    constexpr Directions() : of{} {
        for (int hash = 0; hash < 16; hash++) {
            const Gradient g = gradient(hash);
            of[hash] = {double(g.x), double(g.y), double(g.z), 0};
        }
    }
} kDirections;

// A lattice corner takes three look-ups in the permutation, for x, y and z in turn. The first two do not depend on z: what they
// give for a column x and a layer (the corner's height in cells) is where that column starts to read the permutation along z.
HOST_DEVICE inline uint8_t column_start(const uint8_t *permutation, int x, int layer) {
    return permutation[(permutation[x & 255] + layer) & 255];
}

// ---- the names of the game's generators
// Two state words: the MD5 of a name as two big-endian numbers, or two draws.
struct Words { uint64_t a, b; };

// Of "octave_-10" to "octave_0".
constexpr Words kOctaveName[11] = {
    {0x36d326eed40efeb2, 0x5be9ce18223c636a}, {0x082fe255f8be6631, 0x4e96119e22dedc81},
    {0x0ef68ec68504005e, 0x48b6bf93a2789640}, {0xf11268128982754f, 0x257a1d670430b0aa},
    {0xe51c98ce7d1de664, 0x5f9478a733040c45}, {0x6d7b49e7e429850a, 0x2e3063c622a24777},
    {0xbd90d5377ba1b762, 0xc07317d419a7548d}, {0x53d39c6752dac858, 0xbcd1c5a80ab65b3e},
    {0xb4a24d7a84e7677b, 0x023ff9668e89b5c4}, {0xdffa22b534c5f608, 0xb9b67517d3665ca9},
    {0xd50708086cef4d7c, 0x6e1651ecc7f43309},
};

// ---- the climate noises
// A noise is the sum of two sides, and a side the sum of octaves. A level is the octave of one frequency on both sides; only
// those with an amplitude exist.
enum NoiseId : int { Temperature, Humidity, Continentalness, Erosion, Weirdness, Offset };
constexpr int kNoiseCount = 6, kMostLevels = 9;

// What the sides of a level share.
struct LevelSpec {
    int octave;                                           // -10 to 0: its lattice cells have 2^-octave quarts
    Words name;
    double frequency, weight;
};
struct NoiseSpec {
    Words name;
    double factor;                                        // of the sum of both sides
    int levels;
    LevelSpec level[kMostLevels];                         // the lowest first
};

// From the game's table: the noise's name, its first octave and an amplitude for each octave from there on.
template <int N> consteval NoiseSpec noise_spec(Words name, int first, const double (&amplitude)[N]) {
    NoiseSpec out{name, 0, 0, {}};
    double share = double(1 << (N - 1)) / ((1 << N) - 1);    // of an octave; halves from one to the next
    int lowest = -1, highest = 0;
    for (int i = 0; i < N; i++, share /= 2) {
        if (amplitude[i] == 0) continue;
        if (lowest < 0) lowest = i;
        highest = i;
        const int octave = first + i;
        out.level[out.levels++] = {octave, kOctaveName[octave + 10], 1. / (1 << -octave), share * amplitude[i]};
    }
    const int span = highest - lowest + 1;
    out.factor = 5. * span / (3. * (span + 1));
    return out;
}
// [NoiseId]
constexpr NoiseSpec kNoiseTable[kNoiseCount] = {
    noise_spec({0x5c7e6b29735f0d7f, 0xf7d86f1bbc734988}, -10, {1.5, 0, 1, 0, 0, 0}),          // minecraft:temperature
    noise_spec({0x81bb4d22e8dc168e, 0xf1c8b4bea16303cd}, -8, {1, 1, 0, 0, 0, 0}),             // minecraft:vegetation
    noise_spec({0x83886c9d0ae3a662, 0xafa638a61b42e8ad}, -9, {1, 1, 2, 2, 2, 1, 1, 1, 1}),    // minecraft:continentalness
    noise_spec({0xd02491e6058f6fd8, 0x4792512c94c17a80}, -9, {1, 1, 0, 1, 1}),                // minecraft:erosion
    noise_spec({0xefc8ef4d36102b34, 0x1beeeb324a0f24ea}, -7, {1, 2, 1, 0, 0, 0}),             // minecraft:ridge
    noise_spec({0x080518cf6af25384, 0x3f3dfb40a54febd5}, -3, {1, 1, 1, 0}),                   // minecraft:offset
};

// What the lowest octave of a side is multiplied with in its noise.
constexpr double lowest_weight(NoiseId noise) { return kNoiseTable[noise].factor * kNoiseTable[noise].level[0].weight; }

// ---- octaves
// Where an octave's lattice lies: added to the point that is asked for.
struct Origin { double x, y, z; };
// The first three draws of an octave's generator.
HOST_DEVICE inline Origin draw_origin(Random &random) {
    Origin origin;
    origin.x = random.uniform() * 256, origin.y = random.uniform() * 256, origin.z = random.uniform() * 256;
    return origin;
}

// A height in a lattice.
struct Slice {
    int layer;                                            // the cell
    double rest, fade;                                    // the position in the cell, and its fade()
};
HOST_DEVICE inline Slice slice_at(double height) {        // in cells from the lattice's own 0
    const double cell = std::floor(height), rest = height - cell;
    return {int(cell), rest, fade(rest)};
}

// An octave of one side, sampled in cells.
struct Lattice {
    uint8_t permutation[256];
    Origin origin;
    Slice ground;                                         // slice(0): the climate is asked there

    HOST_DEVICE void place(const Origin &at) { origin = at, ground = slice(0); }
    HOST_DEVICE Slice slice(double y) const { return slice_at(y + origin.y); }

    // From the octave's generator: the origin, then the shuffle.
    HOST_DEVICE void build(Random random) {
        place(draw_origin(random));
        for (int i = 0; i < 256; i++) permutation[i] = uint8_t(i);
        for (int i = 0; i < 256; i++) {
            const int other = i + int(random.bounded(256 - i));
            const uint8_t value = permutation[i];
            permutation[i] = permutation[other];
            permutation[other] = value;
        }
    }

    // The noise at (x, z) in the plane `height`, which slice() gives.
    double sample(double x, const Slice &height, double z) const {
        const double at_x = x + origin.x, at_z = z + origin.z, cell_x = std::floor(at_x), cell_z = std::floor(at_z);
        const double rest_x = at_x - cell_x, rest_z = at_z - cell_z, blend_x = fade(rest_x);
        const int ix = int(cell_x), iz = int(cell_z);
        uint8_t column[2][2];                             // [dy][dx]
        for (int dy = 0; dy < 2; dy++)
            for (int dx = 0; dx < 2; dx++) column[dy][dx] = column_start(permutation, ix + dx, height.layer + dy);
        // Blended along x, then y, then z: the order decides the last bit.
        double face[2];                                   // [dz]
        for (int dz = 0; dz < 2; dz++) {
            double edge[2];                               // [dy]
            for (int dy = 0; dy < 2; dy++) {
                double corner[2];                         // [dx]
                for (int dx = 0; dx < 2; dx++) {
                    const Direction &g = kDirections.of[permutation[(column[dy][dx] + iz + dz) & 255] & 15];
                    corner[dx] = g.x * (rest_x - dx) + g.y * (height.rest - dy) + g.z * (rest_z - dz);
                }
                edge[dy] = interpolate(blend_x, corner[0], corner[1]);
            }
            face[dz] = interpolate(height.fade, edge[0], edge[1]);
        }
        return interpolate(fade(rest_z), face[0], face[1]);
    }
};

// A climate noise of one world.
struct WorldNoise {
    struct Level { Lattice side[2]; };                    // A and B

    NoiseId id;
    int levels = 0;                                       // those that are built, the lowest ones
    Level level[kMostLevels];

    const NoiseSpec &spec() const { return kNoiseTable[id]; }

    // a, b: the world's first two draws. most: how many levels are built at most.
    WorldNoise &build(uint64_t a, uint64_t b, NoiseId noise, int most = kMostLevels) {
        id = noise;
        levels = most < spec().levels ? most : spec().levels;
        Random random(a ^ spec().name.a, b ^ spec().name.b);
        for (int side = 0; side < 2; side++) {
            const uint64_t side_a = random.next(), side_b = random.next();
            for (int i = 0; i < levels; i++) {
                const Words name = spec().level[i].name;
                level[i].side[side].build(Random(side_a ^ name.a, side_b ^ name.b));
            }
        }
        return *this;
    }

    // At quart (x, z) of height 0.
    double sample(double x, double z) const {
        return sum(x, z, [](const Lattice &lattice, double) -> const Slice & { return lattice.ground; });
    }
    // At any height.
    double sample(double x, double y, double z) const {
        return sum(x, z, [y](const Lattice &lattice, double scale) { return lattice.slice(y * scale); });
    }

private:
    // height(lattice, scale): the lattice's plane; scale is what the coordinates are multiplied with there.
    template <class Height> double sum(double x, double z, const Height &height) const {
        double side_sum[2] = {0, 0};
        for (int i = 0; i < levels; i++) {
            const LevelSpec &shared = spec().level[i];
            for (int side = 0; side < 2; side++) {
                const Lattice &lattice = level[i].side[side];
                const double stretch = side ? kSideB : 1.;    // applied before the frequency
                side_sum[side] += shared.weight * lattice.sample(x * stretch * shared.frequency,
                                                                 height(lattice, stretch * shared.frequency),
                                                                 z * stretch * shared.frequency);
            }
        }
        return (side_sum[0] + side_sum[1]) * spec().factor;
    }
};

}  // namespace worldgen
