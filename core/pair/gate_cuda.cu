// The seed gate of gate.hpp in CUDA: same stages and same sums.
#include "gpu/backend.hpp"
#include "gpu/cuda.cuh"
#include "gate_buffers.hpp"
#include "box_amplitude.hpp"
#include <utility>

namespace gpu {
namespace {

using namespace cuda;
using gate::Fork, gate::Seed, worldgen::Lattice, worldgen::Random;

constexpr int kBlock = 256;
constexpr unsigned kLaunch = 1 << 16;                     // seeds per launch of the stages of the amplitude

template <int Noise> constexpr int kColumns = gate::kGateBlur[Noise].blur.columns;
constexpr int kMostColumns = kColumns<0> > kColumns<1> ? kColumns<0> : kColumns<1>;

// ---- phase and score
// One thread per run of the seed walk. The first loop only tests side A of noise 0 and collects bits, so that the threads of
// a warp stay together. The hits get the full test afterwards, shared evenly between the block's threads: with their own ones
// alone, the threads of a warp would all wait for the one with the most.
__global__ void phase(uint64_t first_run, unsigned runs, uint64_t *out, unsigned *count, unsigned capacity) {
    using worldgen::kGolden, worldgen::mix;
    static_assert(gate::kRun == 128);
    __shared__ uint64_t shared[kBlock][2];                // bit i of word 64 i' of thread j: seed i of its run
    __shared__ unsigned number[kBlock];                   // of each thread's hits
    const unsigned t = threadIdx.x, id = blockIdx.x * blockDim.x + t;
    constexpr uint32_t limit = gate::kPhaseLimit[0];
    uint64_t x = first_run + id, state = mix(x), hits[2] = {};
    for (int w = 0; w < 2 && id < runs; w++) {
        unsigned half[2];
        for (int h = 0; h < 2; h++) {
            unsigned bits = 0;
            for (int i = 0; i < 32; i++) {
                const uint64_t next_state = mix(x += kGolden);
                Random sides = gate::noise_sides<0>(gate::fork_world(Random(state, next_state)));
                state = next_state;
                if (gate::next_side_distance<0>(sides) <= limit) bits |= 1u << i;
            }
            half[h] = bits;
        }
        hits[w] = uint64_t(half[1]) << 32 | half[0];
    }
    shared[t][0] = hits[0], shared[t][1] = hits[1];
    number[t] = __popcll(hits[0]) + __popcll(hits[1]);
    __syncthreads();
    unsigned total = 0;
    for (unsigned n : number) total += n;
    const unsigned begin = total * t / kBlock;
    unsigned left = total * (t + 1) / kBlock - begin;
    if (!left) return;
    unsigned skip = begin, at = 0;                        // hits before this thread's share; thread whose hits come next
    while (skip >= number[at]) skip -= number[at++];
    unsigned w = 2 * at;
    uint64_t bits = shared[at][0];
    while (skip >= unsigned(__popcll(bits))) {
        skip -= __popcll(bits);
        w++;
        bits = shared[w / 2][w % 2];
    }
    for (; skip; skip--) bits &= bits - 1;
    for (; left; left--) {
        while (!bits) {
            w++;
            bits = shared[w / 2][w % 2];
        }
        const int i = __ffsll(static_cast<long long>(bits)) - 1;
        bits &= bits - 1;
        const uint64_t y = first_run + blockIdx.x * blockDim.x + w / 2 + uint64_t(w % 2 * 64 + i) * kGolden;
        const Fork world = gate::fork_world(Random(mix(y), mix(y + kGolden)));
        if (!gate::phase_fits<0>(world) || !gate::phase_fits<1>(world)) continue;
        const unsigned slot = atomicAdd(count, 1u);
        if (slot < capacity) out[slot] = y ^ worldgen::kSeedXor;
    }
}

// Same score as gate::phase_score, with the table look-ups done by the compiler.
template <int I> __device__ float score_term(Fork world) {
    constexpr biome::ScoreTerm term = biome::kScore[I];
    constexpr worldgen::Words name = worldgen::kNoiseTable[term.noise].name;
    constexpr int number = worldgen::kNoiseTable[term.noise].level[0].octave + term.octave + 10;
    constexpr worldgen::Words octave = worldgen::kOctaveName[number];
    constexpr float linear = term.linear, square = term.square;
    Random sides = gate::sides_of(world, name);
    float score = 0;
    for (int side = 0; side < 2; side++) {
        const uint64_t a = sides.next(), b = sides.next();
        const float distance = float(gate::phase_distance(a ^ octave.a, b ^ octave.b)) * 0x1p-31f;
        score += distance * (linear + distance * square);
    }
    return score;
}
constexpr int kScoreTerms = int(std::size(biome::kScore));
template <int... I> __device__ float phase_score([[maybe_unused]] Fork world, std::integer_sequence<int, I...>) {
    return (0.f + ... + score_term<I>(world));
}

__global__ void score(const uint64_t *in, unsigned n, uint64_t *out, unsigned *count, unsigned capacity) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Fork world = gate::fork_world(Random(in[i]));
    if (phase_score(world, std::make_integer_sequence<int, kScoreTerms>()) < biome::kMinScore) return;
    const unsigned slot = atomicAdd(count, 1u);
    if (slot < capacity) out[slot] = in[i];
}

// ---- the two octaves of a side
struct Side { Lattice noise[2]; };

// Shuffling in shared memory is many times faster than in the output array. The tables of all threads are interleaved, and a
// thread keeps four neighbouring entries in one word.
constexpr int kInitBlock = 128;
__device__ void shuffle(Random random, unsigned (&words)[64][kInitBlock]) {
    const unsigned t = threadIdx.x;
    uint8_t *bytes = reinterpret_cast<uint8_t *>(&words[0][t]);
    const auto entry = [&](int k) -> uint8_t & { return bytes[(k & ~3) * kInitBlock + (k & 3)]; };
    for (int k = 0; k < 64; k++) words[k][t] = 0x03020100u + unsigned(k) * 0x04040404u;
    for (int k = 0; k < 256; k++) {
        const int other = k + int(random.bounded(256 - k));
        const uint8_t value = entry(k);
        entry(k) = entry(other);
        entry(other) = value;
    }
}
__device__ void store(const worldgen::Origin &origin, const unsigned (&words)[64][kInitBlock], Lattice &p) {
    p.place(origin);
    for (int k = 0; k < 64; k++) reinterpret_cast<unsigned *>(p.permutation)[k] = words[k][threadIdx.x];
}
// Two threads per seed, one for each noise.
__global__ void init_side(const uint64_t *seeds, unsigned n, int side, Side *out) {
    __shared__ unsigned words[64][kInitBlock];
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * n) return;
    const Fork world = gate::fork_world(Random(seeds[i / 2]));
    Random random = i & 1 ? gate::side_random<1>(world, side) : gate::side_random<0>(world, side);
    const worldgen::Origin origin = worldgen::draw_origin(random);
    shuffle(random, words);
    store(origin, words, out[i / 2].noise[i & 1]);
}
// Shuffles an octave's permutation for its gradients alone. Two bits per entry are enough: bit 0 if the gradient is not 0, bit 1 if
// it is -1. An entry is final as soon as its turn is over, so it is not written back.
__device__ void shuffle(Random random, unsigned (&words)[16][kInitBlock], gate::box::Gradients &g) {
    const unsigned t = threadIdx.x;
    for (int i = 0; i < 16; i++) words[i][t] = 0xdddd00f5;    // of the hashes 0 to 15
    unsigned some = 0, down = 0;
    for (int i = 0; i < 16; i++) {
        unsigned current = words[i][t];
        for (int bit = 0; bit < 16; bit++) {
            const int k = 16 * i + bit, j = k + int(random.bounded(256 - k)), at = 2 * (j & 15);
            const unsigned word = words[j >> 4][t], drawn = word >> at & 3, after = word ^ (drawn ^ (current >> 2 * bit & 3)) << at;
            words[j >> 4][t] = after;
            current = j >> 4 == i ? after : current;
            some = some >> 1 | drawn << 31;
            down = down >> 1 | (drawn & 2) << 30;
        }
        if (i & 1) g.some[i >> 1] = some, g.down[i >> 1] = down;
    }
}
// The looks at the spreads. Seeds whose spread, together with `before` if there is one, reaches `least` go to
// out_seeds. out_value: side A's spread in units of kSpreadUnit, side B's in noise units.
__global__ void spread(const uint64_t *seeds, const float *before, unsigned n, int side, int least, uint64_t *out_seeds,
                       float *out_value, unsigned *count, unsigned capacity) {
    namespace box = gate::box;
    __shared__ unsigned words[16][kInitBlock];
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * n) return;
    const int noise = i & 1;
    const Fork world = gate::fork_world(Random(seeds[i / 2]));
    Random random = noise ? gate::side_random<1>(world, side) : gate::side_random<0>(world, side);
    const worldgen::Origin origin = worldgen::draw_origin(random);
    box::Gradients gradients;
    shuffle(random, words, gradients);
    const double rest = worldgen::slice_at(origin.y).rest;
    const int64_t part = box::spread_of(box::coefficients(box::y_fraction(rest), box::weight_of(noise)),
                                        box::squares_of(gradients, noise));
    const int64_t square = part + __shfl_xor_sync(0xffffffff, static_cast<long long>(part), 1);
    if (noise) return;
    const int own = box::whole_root(square), sum = own + (side ? int(before[i / 2]) : 0);
    if (sum < least) return;
    const unsigned slot = atomicAdd(count, 1u);
    if (slot < capacity) out_seeds[slot] = seeds[i / 2], out_value[slot] = side ? float(own) * box::kSpreadStep : float(sum);
}

// ---- kSharpness 0: the amplitude of box_amplitude.hpp
// One block of 128 threads per seed. Its 4 warps take a quarter of x each, and each lane 4 of the 128 z.
constexpr int kBoxBlock = 128;
struct BoxWork {                                          // in shared memory
    unsigned permutation[2][64];                          // [noise]
    uint16_t columns[2][256];                             // [noise]: where the upper and the lower layer's entries start
    uint16_t folded[4][256];                              // [2 noise + layer]: box::entry at every z
    uint2 table[4][256];                                  // folded, 4 entries 2 z apart, as [first z % 8][first z / 8]
    float part[4];                                        // totals of the warps
};
// Two signed numbers in one word. Sums of such words are right in both halves as soon as neither half is negative.
__device__ __forceinline__ unsigned pair(uint16_t low, uint16_t high) { return unsigned(int(int16_t(low))) + (unsigned(high) << 16); }
// The exponentials of the two fields in a word, added.
__device__ __forceinline__ float powers(unsigned fields) {
    return __uint_as_float(gate::box::power_bits(fields & 0xffff)) + __uint_as_float(gate::box::power_bits(fields >> 16));
}
__device__ __forceinline__ uint2 plus(uint2 a, uint2 b) { return make_uint2(a.x + b.x, a.y + b.y); }

// Same value as gate::box::amplitude.
__device__ float box_amplitude(const Side &side, BoxWork &w) {
    namespace box = gate::box;
    const int id = threadIdx.x;
    w.permutation[id / 64][id % 64] = reinterpret_cast<const unsigned *>(side.noise[id / 64].permutation)[id % 64];
    __syncthreads();
    int first_x[2];
    for (int n = 0; n < 2; n++) {
        const Lattice &p = side.noise[n];
        first_x[n] = box::nearest(p.origin.x) - box::kReach;
        const int first_z = box::nearest(p.origin.z), layer = p.ground.layer;
        const box::Coefficients c = box::coefficients(box::y_fraction(p.ground.rest), box::weight_of(n));
        const uint8_t *perm = reinterpret_cast<const uint8_t *>(w.permutation[n]);
        for (int k = id; k < 256; k += kBoxBlock) {
            // Both layers in one: where each starts to read for these z.
            const int lower = (worldgen::column_start(perm, k, layer) + first_z) & 255;
            const int upper = (worldgen::column_start(perm, k, layer + 1) + first_z) & 255;
            w.columns[n][k] = uint16_t(lower | upper << 8);
            int sum = 0;
            #pragma unroll
            for (int d = 0; d <= 2 * box::kReach; d++) sum += box::blur(d) * worldgen::gradient(perm[(k + d - box::kReach) & 255]).y;
            w.folded[2 * n][k] = uint16_t(box::entry(sum, c.upper));
            w.folded[2 * n + 1][k] = uint16_t(box::entry(sum, c.lower));
        }
    }
    __syncthreads();
    for (int j = 0; j < 4; j++)
        for (int k = id; k < 256; k += kBoxBlock) {
            const uint16_t *f = w.folded[j];
            w.table[j][(k & 7) * 32 + (k >> 3)] = make_uint2(pair(f[k], f[(k + 2) & 255]), pair(f[(k + 4) & 255], f[(k + 6) & 255]));
        }
    __syncthreads();
    const int lane = id & 31, quarter = (id >> 5) * 64;
    const auto entry = [&](int j, int z) { return w.table[j][(z & 7) * 32 + (((z >> 3) + lane) & 31)]; };
    constexpr int kColumns = 63 + 2 * box::kReach;        // of a quarter's 32 results, with the blur's reach
    // The last sum starts at kMiddle, which stays in it.
    constexpr unsigned middle = box::kMiddle * 0x10001u;
    uint2 sum[box::kSums] = {}, input[box::kSums][box::kWidth] = {};    // the running sums and their last inputs, newest first
    sum[box::kSums - 1] = make_uint2(middle, middle);
    float total = 0;
    #pragma unroll 10
    for (int m = 0; m < kColumns; m++) {
        const unsigned a = w.columns[0][(quarter + m + first_x[0]) & 255], b = w.columns[1][(quarter + m + first_x[1]) & 255];
        uint2 value = plus(plus(entry(0, a & 255), entry(1, a >> 8)), plus(entry(2, b & 255), entry(3, b >> 8)));
        #pragma unroll
        for (int s = 0; s < box::kSums; s++) {
            const uint2 oldest = input[s][box::kWidth - 1];
            #pragma unroll
            for (int k = box::kWidth - 1; k > 0; k--) input[s][k] = input[s][k - 1];
            input[s][0] = value;
            value = sum[s] = make_uint2(sum[s].x + value.x - oldest.x, sum[s].y + value.y - oldest.y);
        }
        if (m >= 2 * box::kReach && m % 2 == 0) total += powers(value.x) + powers(value.y);
    }
    for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffff, total, offset);
    if (lane == 0) w.part[id >> 5] = total;
    __syncthreads();
    total = w.part[0] + w.part[1] + w.part[2] + w.part[3];
    __syncthreads();                                      // before the next seed overwrites these
    return box::amplitude_from(total);
}

// ---- tables and sums
// No sum needs more than 16 bits, so one word holds two points. The lanes of a warp read the points z = 2 (2 lane + q) + odd,
// q = 0 and 1. From one z to the next, a noise moves by kStep lattice units, so entry k of its tables holds the values at k and
// k + 2 kStep. It is stored where consecutive lanes read consecutive words, at [k % kStride][k / kStride].
using smooth::kStep;
template <int Noise> constexpr int kStride = 4 * kStep<Noise>;
constexpr int kTables = 2 * (kColumns<0> + kColumns<1>);
template <int Noise> constexpr int kFirstTable = Noise ? 2 * kColumns<0> : 0;

struct Work {                                             // in shared memory
    unsigned table[kTables * 256];
    uint8_t permutation[2][256], column[2][2][256];       // [noise], [noise][dy]
    float along_z[3][256];
    smooth::Moments mx[kMostColumns], mz[kMostColumns];
    float part[kBlock / 32];                              // totals of the warps
};
struct Tables { int x0[2]; float bias[2]; };              // per noise: lattice column of x = 0, d = 0; bias of a finished sum

__device__ void load(const Side &side, Work &w) {
    const int id = threadIdx.x;
    for (int noise = 0; noise < 2; noise++) w.permutation[noise][id] = side.noise[noise].permutation[id];
    __syncthreads();
    for (int noise = 0; noise < 2; noise++)
        for (int dy = 0; dy < 2; dy++)
            w.column[noise][dy][id] = worldgen::column_start(w.permutation[noise], id, side.noise[noise].ground.layer + dy);
    __syncthreads();
}

// Tables of one noise for the points (x + parity_x / 2, z + parity_z / 2), without Skip columns at either end; see
// smooth::Slice::build.
template <int Noise, int Skip> __device__ void build(const Lattice &p, int parity_x, int parity_z, Work &w, Tables &t) {
    constexpr float falloff = gate::kGateBlur[Noise].blur.falloff, noise_weight = gate::kWeight[Noise];
    constexpr int columns = kColumns<Noise>, stride = kStride<Noise>;
    const int id = threadIdx.x;
    const double bx = p.origin.x + 0.5 * parity_x, bz = p.origin.z + 0.5 * parity_z;
    const int ix = int(floor(bx)), iz = int(floor(bz));
    const float fx = float(bx - ix), fz = float(bz - iz), fy = float(p.ground.rest), vy = float(p.ground.fade);
    const int first_x = smooth::first_column(fx, columns), first_z = smooth::first_column(fz, columns);
    if (id < columns) {
        w.mx[id] = smooth::moments(fx, first_x + id, falloff);
        w.mz[id] = smooth::moments(fz, first_z + id, falloff);
    }
    __syncthreads();
    float a0 = 0, a1 = 0, a2 = 0, reach_z = 0;
    for (int d = 0; d < columns; d++) {
        const worldgen::Gradient g = worldgen::gradient(w.permutation[Noise][(id + iz + first_z + d) & 255]);
        a0 += w.mz[d].w0 * g.x;
        a1 += w.mz[d].w0 * g.y;
        a2 += w.mz[d].w1 * g.z;
        reach_z += fabsf(w.mz[d].w1);
    }
    w.along_z[0][id] = a0;
    w.along_z[1][id] = a1;
    w.along_z[2][id] = a2;
    __syncthreads();
    t.x0[Noise] = ix + first_x;
    t.bias[Noise] = 0;
    for (int dy = 0; dy < 2; dy++)
        for (int d = Skip; d < columns - Skip; d++) {
            const smooth::Moments m = w.mx[d];
            const float weight = noise_weight * (dy ? vy : 1.f - vy);
            const float cx = weight * m.w1, cy = weight * (fy - dy) * m.w0, cz = weight * m.w0;
            const float bias = fabsf(cx) + fabsf(cy) + fabsf(cz) * reach_z + 1e-6f;
            t.bias[Noise] += bias;
            unsigned v[2];
            for (int q = 0; q < 2; q++) {
                const int k = (id + stride / 2 * q) & 255;
                v[q] = unsigned((cx * w.along_z[0][k] + cy * w.along_z[1][k] + cz * w.along_z[2][k] + bias) * gate::kScale + .5f);
            }
            w.table[(kFirstTable<Noise> + dy * columns + d) * 256 + id % stride * (256 / stride) + id / stride] = v[0] | v[1] << 16;
        }
    __syncthreads();                                      // the next noise reuses the moments and along_z
}

// A warp scans kNear neighbouring x at a time, which share their column look-ups: k[dy][j] belongs to lattice column x0 + j.
// Noises with kStep 2 have the same tables for all parities; there the parity shifts the look-ups.
constexpr int kNear = 8;
template <int Noise> struct Starts {
    static constexpr int kApart = kStep<Noise>, kLoaded = kColumns<Noise> + (kNear - 1) * kApart;
    int k[2][kLoaded];
    template <int Skip> __device__ __forceinline__ void load(const Work &w, const Tables &t, int x, int parity) {
        const int column = t.x0[Noise] + (kStep<Noise> == 2 ? 2 * x + (parity & 1) : x);
        #pragma unroll
        for (int dy = 0; dy < 2; dy++)
            #pragma unroll
            for (int j = Skip; j < kLoaded - Skip; j++) k[dy][j] = w.column[Noise][dy][(column + j) & 255];
    }
};

// Adds the noise at the i-th x: the points of `odd` to `low`, those 128 further on in z to `high`.
template <int Noise, int Skip>
__device__ __forceinline__ void add_column(const Work &w, const Starts<Noise> &starts, int i, int odd, int parity,
                                           unsigned &low, unsigned &high) {
    constexpr unsigned stride = kStride<Noise>, entries = 256 / stride;
    const unsigned lane = threadIdx.x & 31;
    const int shift = kStep<Noise> == 2 ? 2 * odd + (parity >> 1) : odd;
    unsigned sum = 0, sum_high = 0;
    #pragma unroll
    for (int dy = 0; dy < 2; dy++)
        #pragma unroll
        for (int d = Skip; d < kColumns<Noise> - Skip; d++) {
            const unsigned k = starts.k[dy][d + i * Starts<Noise>::kApart] + shift;
            const unsigned *table = w.table + (kFirstTable<Noise> + dy * kColumns<Noise> + d) * 256 + k % stride * entries;
            const unsigned entry = (k / stride + lane) % entries;
            sum += table[entry];
            if constexpr (kStep<Noise> == 1) sum_high += table[entry ^ 32];
        }
    low += sum;
    high += kStep<Noise> == 1 ? sum_high : sum;           // with kStep 2, 128 points are a whole period
}

// Sum of exp(kSharpness * value) of the two points in a word. bias: of a sum, as a power of 2.
constexpr float kLog2E = 1.44269504f;
__device__ __forceinline__ float total_of(unsigned sums, float bias) {
    constexpr float factor = gate::kSharpness * kLog2E / gate::kScale;
    return exp2f(float(sums & 0xffff) * factor - bias) + exp2f(float(sums >> 16) * factor - bias);
}

// Sum of exp(kSharpness * value) over the points of one parity, or over those that a look takes (see gate.hpp). Each warp
// takes 32 neighbouring x.
template <bool Look> __device__ float scan(Work &w, const Tables &t, int parity) {
    constexpr int skip0 = Look ? gate::kGateBlur[0].look_skip : 0, skip1 = Look ? gate::kGateBlur[1].look_skip : 0;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float bias2 = gate::kSharpness * kLog2E * (t.bias[0] + t.bias[1]);
    float total = 0;
    for (int x = warp * 32; x < warp * 32 + 32; x += kNear) {
        Starts<0> starts0;
        Starts<1> starts1;
        starts0.template load<skip0>(w, t, x, parity);
        starts1.template load<skip1>(w, t, x, parity);
        #pragma unroll
        for (int i = 0; i < kNear; i++)
            for (int half = 0; half < (Look ? 1 : 2); half++) {
                const int odd = Look ? i & 1 : half;
                unsigned low = 0, high = 0;
                add_column<0, skip0>(w, starts0, i, odd, parity, low, high);
                add_column<1, skip1>(w, starts1, i, odd, parity, low, high);
                total += total_of(low, bias2) + total_of(high, bias2);
            }
    }
    for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffff, total, offset);
    if (lane == 0) w.part[warp] = total;
    __syncthreads();
    total = 0;
    for (float part : w.part) total += part;
    __syncthreads();
    return total;
}

__device__ float look(const Side &side, Work &w) {
    Tables t;
    load(side, w);
    build<0, gate::kGateBlur[0].look_skip>(side.noise[0], 0, 0, w, t);
    build<1, gate::kGateBlur[1].look_skip>(side.noise[1], 0, 0, w, t);
    return gate::score_of(scan<true>(w, t, 0), gate::kLookPoints);
}
// Reads a side for add_parity(), with the tables that serve all parities.
__device__ void open_side(const Side &side, Work &w, Tables &t) {
    load(side, w);
    if constexpr (kStep<1> == 2) build<1, 0>(side.noise[1], 0, 0, w, t);
}
// Joins the points of one parity to `total`.
__device__ float add_parity(const Side &side, int parity, float total, Work &w, Tables &t) {
    build<0, 0>(side.noise[0], parity & 1, parity >> 1, w, t);
    if constexpr (kStep<1> == 1) build<1, 0>(side.noise[1], parity & 1, parity >> 1, w, t);
    return total + scan<false>(w, t, parity);
}

// Each block works through many seeds: launching one block per seed costs more. All threads of a block get the same result,
// so they also go on to the next seed together.
constexpr unsigned kBlocks = 1024;
#define EACH_SEED for (unsigned s = blockIdx.x; s < n; s += gridDim.x)
__global__ void look_a(const uint64_t *seeds, unsigned n, const Side *side_a, uint64_t *out_seed, float *out_look,
                       unsigned *count, unsigned capacity) {
    __shared__ Work w;
    EACH_SEED {
        const float a = look(side_a[s], w);
        if (threadIdx.x || a < biome::kMinSideA) continue;
        const unsigned slot = atomicAdd(count, 1u);
        if (slot < capacity) out_seed[slot] = seeds[s], out_look[slot] = a;
    }
}

__global__ void look_b(const uint64_t *seeds, unsigned n, const float *look_a, const Side *side_b, float min_look,
                       uint64_t *out_seed, unsigned *count, unsigned capacity) {
    __shared__ Work w;
    EACH_SEED {
        const float b = look(side_b[s], w);
        if (threadIdx.x || look_a[s] + b < min_look) continue;
        const unsigned slot = atomicAdd(count, 1u);
        if (slot < capacity) out_seed[slot] = seeds[s];
    }
}

__global__ void amplitude(const uint64_t *seeds, unsigned n, const Side *side_a, const Side *side_b, float min_amplitude,
                          uint64_t *out_seed, float *out_amplitude, unsigned *count, unsigned capacity) {
    __shared__ Work w;
    EACH_SEED {
        Tables t;
        open_side(side_a[s], w, t);
        float a = add_parity(side_a[s], 0, 0, w, t);
        open_side(side_b[s], w, t);
        float b = add_parity(side_b[s], 0, 0, w, t);
        if (gate::score_of(a, gate::kWholePoints) + gate::score_of(b, gate::kWholePoints) < min_amplitude - biome::kFinerGain) continue;
        for (int parity = 1; parity < 4; parity++) b = add_parity(side_b[s], parity, b, w, t);
        open_side(side_a[s], w, t);
        for (int parity = 1; parity < 4; parity++) a = add_parity(side_a[s], parity, a, w, t);
        const float amplitude = gate::score_of(a, gate::kPoints) + gate::score_of(b, gate::kPoints);
        if (threadIdx.x || amplitude < min_amplitude) continue;
        const unsigned slot = atomicAdd(count, 1u);
        if (slot < capacity) out_seed[slot] = seeds[s], out_amplitude[slot] = amplitude;
    }
}

// The amplitude of a side joins `value`; the seeds whose sum reaches `least` go on. Side A: `value` is side B's spread, the
// amplitude must also reach kMinSideA, and it alone goes on. Side B: `value` is side A's amplitude, and the sum goes on.
__global__ void box_side(const uint64_t *seeds, const float *value, unsigned n, const Side *sides, int side, float least,
                         uint64_t *out_seed, float *out_value, unsigned *count, unsigned capacity) {
    __shared__ BoxWork w;
    EACH_SEED {
        const float amplitude = box_amplitude(sides[s], w), sum = value[s] + amplitude;
        if (threadIdx.x || sum < least || (!side && amplitude < biome::kMinSideA)) continue;
        const unsigned slot = atomicAdd(count, 1u);
        if (slot < capacity) out_seed[slot] = seeds[s], out_value[slot] = side ? sum : amplitude;
    }
}

// The largest batch whose buffers take at most half of the free memory.
uint64_t largest_batch() {
    size_t free, total;
    check(cudaMemGetInfo(&free, &total), "memory size");
    uint64_t batch = Gate::kMaxBatch;
    while (batch > kMinBatch
           && 8ull * phase_capacity(batch) + kScoredBytes * score_capacity(batch) + 2 * kLaunch * sizeof(Side) > free / 2)
        batch /= 2;
    return batch;
}

class CudaGate final : public Gate {
public:
    CudaGate(int device, const cudaDeviceProp &card)
        : device_(device), name_(card.name), max_batch_(largest_batch()), phase_capacity_(phase_capacity(max_batch_)),
          score_capacity_(score_capacity(max_batch_)) {}

    std::string name() const override { return name_ + " (CUDA)"; }
    uint64_t max_batch() const override { return max_batch_; }

    void run(uint64_t start, uint64_t count, float min_amplitude, std::vector<Seed> &out) override {
        check(cudaSetDevice(device_), "device");
        stream_.clear(card_count_, kStages * sizeof(unsigned));
        const unsigned runs = unsigned(count / gate::kRun);
        phase<<<blocks(runs), kBlock, 0, stream_>>>(start / gate::kRun, runs, phase_seeds_, card_count_, phase_capacity_);
        check_launch("phase");
        const unsigned after_phase = read_count(0, phase_capacity_);
        if (!after_phase) return;
        score<<<blocks(after_phase), kBlock, 0, stream_>>>(phase_seeds_, after_phase, scored_seeds_, card_count_ + 1, score_capacity_);
        check_launch("score");
        const unsigned after_score = read_count(1, score_capacity_);
        constexpr bool looks = !gate::kSoft || gate::box::kLooks;
        const unsigned after_looks = looks ? spreads(after_score) : after_score;
        if constexpr (gate::kSoft) soft_stages(looks ? seeds_b_ : scored_seeds_, after_looks, min_amplitude);
        else box_stages(after_looks, min_amplitude);
        const unsigned passed = read_count(4, kMaxPassed);
        if (!passed) return;
        stream_.download(host_seeds_, out_seeds_, passed * sizeof(uint64_t));
        stream_.download(host_amplitudes_, out_amplitudes_, passed * sizeof(float));
        stream_.wait();
        for (unsigned i = 0; i < passed; i++) out.push_back({host_seeds_[i], host_amplitudes_[i]});
    }

private:
    static constexpr int kStages = 5;

    const int device_;
    const std::string name_;
    const uint64_t max_batch_;
    const unsigned phase_capacity_, score_capacity_;
    Stream stream_;
    CardArray<uint64_t> phase_seeds_{phase_capacity_}, scored_seeds_{score_capacity_};
    CardArray<uint64_t> seeds_a_{score_capacity_}, seeds_b_{score_capacity_};    // two lists of seeds
    CardArray<float> values_a_{score_capacity_}, values_b_{score_capacity_}, out_amplitudes_{kMaxPassed};
    CardArray<uint64_t> out_seeds_{kMaxPassed};
    CardArray<Side> side_a_{kLaunch}, side_b_{kLaunch};
    CardArray<unsigned> card_count_{kStages};
    HostArray<unsigned> host_count_{1};
    HostArray<uint64_t> host_seeds_{kMaxPassed};
    HostArray<float> host_amplitudes_{kMaxPassed};

    static unsigned blocks(unsigned threads, unsigned block = kBlock) { return (threads + block - 1) / block; }
    // The looks at the spreads of the seeds after the score: those that go on are in seeds_b_, side B's spreads in values_b_.
    unsigned spreads(unsigned after_score) {
        const auto look = [&](const uint64_t *seeds, const float *before, unsigned n, int side, uint64_t *out, float *out_values) {
            constexpr int least[2] = {gate::box::kLeastSpreadA, gate::box::kLeastSpreads};
            if (n) spread<<<blocks(2 * n, kInitBlock), kInitBlock, 0, stream_>>>(seeds, before, n, side, least[side], out, out_values,
                                                                                 card_count_ + 2 + side, score_capacity_);
            check_launch("spread");
            return read_count(2 + side, score_capacity_);
        };
        const unsigned after_a = look(scored_seeds_, nullptr, after_score, 0, seeds_a_, values_a_);
        const unsigned after_looks = look(seeds_a_, values_a_, after_a, 1, seeds_b_, values_b_);
        stream_.clear(card_count_ + 2, 2 * sizeof(unsigned));
        return after_looks;
    }
    // The amplitude of `count` seeds: the passed ones go to out_seeds_, their number to the last counter. Look B's results may
    // overwrite `seeds`, which is no longer needed then.
    void soft_stages(const uint64_t *seeds, unsigned count, float min_amplitude) {
        for (unsigned first = 0; first < count; first += kLaunch) {
            const unsigned n = min(kLaunch, count - first);
            fill_side(seeds + first, n, 0, side_a_);
            look_a<<<min(n, kBlocks), kBlock, 0, stream_>>>(seeds + first, n, side_a_, seeds_a_, values_a_, card_count_ + 2,
                                                            score_capacity_);
            check_launch("look_a");
        }
        const unsigned after_a = read_count(2, score_capacity_);
        for (unsigned first = 0; first < after_a; first += kLaunch) {
            const unsigned n = min(kLaunch, after_a - first);
            fill_side(seeds_a_ + first, n, 1, side_b_);
            look_b<<<min(n, kBlocks), kBlock, 0, stream_>>>(seeds_a_ + first, n, values_a_ + first, side_b_,
                                                            min_amplitude - biome::kLookGain, seeds_b_,
                                                            card_count_ + 3, score_capacity_);
            check_launch("look_b");
        }
        const unsigned after_b = read_count(3, score_capacity_);
        for (unsigned first = 0; first < after_b; first += kLaunch) {
            const unsigned n = min(kLaunch, after_b - first);
            fill_side(seeds_b_ + first, n, 0, side_a_);
            fill_side(seeds_b_ + first, n, 1, side_b_);
            amplitude<<<min(n, kBlocks), kBlock, 0, stream_>>>(seeds_b_ + first, n, side_a_, side_b_, min_amplitude, out_seeds_,
                                                               out_amplitudes_, card_count_ + 4, kMaxPassed);
            check_launch("amplitude");
        }
    }
    void box_stages(unsigned count, float min_amplitude) {
        add_side(seeds_b_, values_b_, count, 0, biome::kMinSideAAndSpreadB, seeds_a_, values_a_, 2, score_capacity_);
        add_side(seeds_a_, values_a_, read_count(2, score_capacity_), 1, min_amplitude, out_seeds_, out_amplitudes_, 4, kMaxPassed);
    }
    void add_side(const uint64_t *seeds, const float *values, unsigned count, int side, float least, uint64_t *out_seeds,
                  float *out_values, int stage, unsigned capacity) {
        for (unsigned first = 0; first < count; first += kLaunch) {
            const unsigned n = min(kLaunch, count - first);
            fill_side(seeds + first, n, side, side_a_);
            box_side<<<min(n, kBlocks), kBoxBlock, 0, stream_>>>(seeds + first, values + first, n, side_a_, side, least, out_seeds,
                                                                 out_values, card_count_ + stage, capacity);
            check_launch("box_side");
        }
    }
    void fill_side(const uint64_t *seeds, unsigned n, int side, Side *out) {
        init_side<<<blocks(2 * n, kInitBlock), kInitBlock, 0, stream_>>>(seeds, n, side, out);
        check_launch("init_side");
    }
    unsigned read_count(int stage, unsigned capacity) {
        stream_.download(host_count_, card_count_ + stage, sizeof(unsigned));
        stream_.wait();
        return checked_count(stage, *host_count_, capacity);
    }
};

}  // namespace

std::unique_ptr<Gate> open_cuda_gate(int wanted) {
    cudaDeviceProp card;
    const int device = open_device(wanted, card);
    if (device < 0) return nullptr;
    try {
        return std::make_unique<CudaGate>(device, card);
    } catch (const std::runtime_error &e) {
        fprintf(stderr, "gate on %s: %s\n", card.name, e.what());
        broken_cards++;
        return nullptr;
    }
}

}  // namespace gpu
