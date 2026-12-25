// Kernels of card_gate.hpp for OpenCL and CUDA: the sums of pair_score.cpp. The constants K_... are those of card_gate.hpp;
// gate_cuda.cu translates the OpenCL words. Integers replace all doubles, so that cards without double precision can run it.
#ifndef __CUDACC__
#define LOCAL_ARRAY __local
#define FUNCTION
#define GROUP_SIZE(n) __attribute__((reqd_work_group_size(n, 1, 1)))
#define UNROLL __attribute__((opencl_unroll_hint(32)))    // needs trip counts that do not depend on a function's arguments
#endif
#define GROUP 256
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)

// ---- random numbers, see noise.hpp and seed_walk.hpp
typedef struct { ulong a, b; } State;                     // of xoroshiro128++

FUNCTION State state_of(ulong a, ulong b) {
    State state;
    state.a = a;
    state.b = b;
    return state;
}
// SplitMix64's finaliser in Stafford's variant 13.
FUNCTION ulong mix_bits(ulong value) {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9UL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebUL;
    value ^= value >> 31;
    return value;
}
// rotate() turns left.
FUNCTION ulong next(State *state) {
    const ulong low = state->a, high = state->b, mixed = high ^ low;
    state->a = rotate(low, (ulong)49) ^ mixed ^ (mixed << 21);
    state->b = rotate(mixed, (ulong)28);
    return rotate(low + high, (ulong)17) + low;
}
// In [0, n) by Lemire's method: the upper half of a 32-bit draw times n. The lowest products are drawn again, so that every
// number is equally likely.
FUNCTION uint bounded(State *state, uint n) {
    ulong product = (ulong)(uint)next(state) * n;
    if ((uint)product < n) {
        const uint least = (0u - n) % n;
        while ((uint)product < least) product = (ulong)(uint)next(state) * n;
    }
    return (uint)(product >> 32);
}
// A world's first two draws. The arguments are the two words that its seed gives, mixed.
FUNCTION State fork_of(ulong state, ulong next_state) {
    State random = state_of(state, next_state);
    const ulong first = next(&random), second = next(&random);
    return state_of(first, second);
}

// One component of worldgen::gradient(hash), hash 0 to 15: bit `hash` of plus says that it is 1, of minus that it is -1.
FUNCTION int gradient_part(uint plus, uint minus, int hash) { return (int)(plus >> hash & 1) - (int)(minus >> hash & 1); }

// ---- the limits
typedef struct { ulong noise_a, noise_b, octave_a, octave_b; uint low, high, of_sum, unused; } Limit;
typedef struct { Limit of[K_LIMITS]; } Limits;

// Distance of the next side's y offset from the middle of its lattice cell.
FUNCTION uint next_distance(State *sides, const Limit l) {
    const ulong a = next(sides), b = next(sides);
    State r = state_of(a ^ l.octave_a, b ^ l.octave_b);
    next(&r);
    return (uint)abs((int)((uint)(next(&r) >> 24) ^ 0x80000000u));
}
FUNCTION State limited_sides(State world, const Limit l) { return state_of(world.a ^ l.noise_a, world.b ^ l.noise_b); }
FUNCTION int within(uint distance, const Limit l) { return distance >= l.low && distance <= l.high; }

// One work-item per run of the seed walk. The first loop only tests side A of the first limit and collects bits, so that the items of
// a group stay together; the few hits get the full test afterwards.
__kernel void limit(const ulong first_run, const Limits limits, __global ulong *out, __global uint *count, const uint capacity) {
    const Limit rarest = limits.of[0];
    const ulong x0 = first_run + get_global_id(0);
    ulong x = x0, state = mix_bits(x);
    uint hits[K_RUN / 32];
    for (int w = 0; w < K_RUN / 32; w++) {
        uint bits = 0;
        for (int i = 0; i < 32; i++) {
            const ulong next_state = mix_bits(x += K_GOLDEN);
            State sides = limited_sides(fork_of(state, next_state), rarest);
            state = next_state;
            bits |= (uint)within(next_distance(&sides, rarest), rarest) << i;
        }
        hits[w] = bits;
    }
    for (int w = 0;;) {
        while (!hits[w] && w < K_RUN / 32 - 1) w++;
        if (!hits[w]) break;
        const int i = 31 - (int)clz(hits[w]);
        hits[w] ^= 1u << i;
        const ulong y = x0 + (ulong)(w * 32 + i) * K_GOLDEN;
        const State world = fork_of(mix_bits(y), mix_bits(y + K_GOLDEN));
        int k = 0;
        for (; k < K_LIMITS; k++) {
            const Limit l = limits.of[k];
            State sides = limited_sides(world, l);
            uint d = next_distance(&sides, l);
            if (!within(d, l)) break;
            d = next_distance(&sides, l) + (l.of_sum ? d : 0);
            if (!within(d, l)) break;
        }
        if (k < K_LIMITS) continue;
        const uint slot = atomic_inc(count);
        if (slot < capacity) out[slot] = y ^ K_SEED_XOR;
    }
}

// ---- one octave of a side
// Offsets along x and z are in units of 2^-45.
typedef struct { uint permutation[64]; ulong x, z; float rest, fade; int layer, unused; } Lattice;
#define ONE (1UL << 45)
FUNCTION int whole(ulong offset) { return (int)(offset >> 45); }
FUNCTION float fraction(ulong offset) { return (float)(offset & (ONE - 1)) * 0x1p-45f; }
FUNCTION float fade_of(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }

// The octave of seeds[first + id] into out[id], for id < n. The tables of a group are interleaved in local memory.
#define INIT_GROUP 64
__kernel GROUP_SIZE(INIT_GROUP) void init_octave(__global const ulong *seeds, const uint first, const uint n, const int side,
                                                 const ulong noise_a, const ulong noise_b, const ulong octave_a,
                                                 const ulong octave_b, __global Lattice *out) {
    LOCAL_ARRAY uchar table[256][INIT_GROUP];
    const uint id = (uint)get_global_id(0), lane = (uint)get_local_id(0);
    if (id >= n) return;
    const ulong x = seeds[first + id] ^ K_SEED_XOR;
    const State world = fork_of(mix_bits(x), mix_bits(x + K_GOLDEN));
    State sides = state_of(world.a ^ noise_a, world.b ^ noise_b);
    if (side) next(&sides), next(&sides);
    const ulong a = next(&sides), b = next(&sides);
    State r = state_of(a ^ octave_a, b ^ octave_b);
    const ulong ox = next(&r) >> 11, oy = next(&r) >> 11, oz = next(&r) >> 11;
    for (int k = 0; k < 256; k++) table[k][lane] = (uchar)k;
    for (int k = 0; k < 256; k++) {
        const int j = k + (int)bounded(&r, 256 - k);
        const uchar t = table[k][lane];
        table[k][lane] = table[j][lane];
        table[j][lane] = t;
    }
    for (int k = 0; k < 64; k++)
        out[id].permutation[k] = table[4 * k][lane] | (uint)table[4 * k + 1][lane] << 8 | (uint)table[4 * k + 2][lane] << 16
            | (uint)table[4 * k + 3][lane] << 24;
    out[id].x = ox;
    out[id].z = oz;
    out[id].layer = whole(oy);
    out[id].rest = fraction(oy);
    out[id].fade = fade_of(fraction(oy));
}

// ---- tables and histograms
// What a group needs in local memory: 144 bytes less than the 32 KB that every card has. A lane reads the four points
// z = 2 (4 lane + q) + odd at once, which are the values at k, k + 2, k + 4 and k + 6 of a table. These make up entry k, and it is
// stored at place(k), so that the 32 lanes read consecutive entries.
typedef struct { float w0, w1; } Moments;
typedef struct {
    uint2 table[2 * K_COLUMNS][256];
    uchar permutation[256], column[2][256];
    union {
        float along_z[3][256];                            // while the tables are built
        struct { float part[2][256]; uint histogram[256]; } sum;    // afterwards
    } u;
    Moments mx[K_COLUMNS], mz[K_COLUMNS];
} Work;
FUNCTION int place(int k) { return (k & 7) << 5 | (k & 255) >> 3; }
FUNCTION int unplace(int i) { return (i & 31) << 3 | i >> 5; }

FUNCTION Moments moments(float f, int d) {
    float total = 0;
    Moments m;
    m.w0 = m.w1 = 0;
    for (int a = -7; a <= 7; a++) {
        const float t = f + 0.5f * a - d, distance = fabs(t), k = exp(-K_FALLOFF * a * a);
        const float p = distance >= 1.f ? 0.f : k * (1.f - fade_of(distance));
        total += k;
        m.w0 += p;
        m.w1 += p * t;
    }
    m.w0 /= total, m.w1 /= total;
    return m;
}

// worldgen::column_start of noise.hpp.
FUNCTION uchar column_start(__local const uchar *permutation, int x, int layer) {
    return permutation[(permutation[x & 255] + layer) & 255];
}

// Counts the window means of an octave at whole lattice units, or for a look at the points z % 4 = x % 4 of every second x.
FUNCTION void count_values(__global const Lattice *o, const float octave_weight, const int look, __local Work *w) {
    const int id = (int)get_local_id(0), lane = id & 31;
    w->permutation[id] = (uchar)(o->permutation[id >> 2] >> 8 * (id & 3));
    SYNC;
    for (int dy = 0; dy < 2; dy++) w->column[dy][id] = column_start(w->permutation, id, o->layer + dy);
    const float fx = fraction(o->x), fz = fraction(o->z), fy = o->rest, vy = o->fade;
    const int first_x = (fx < .5f ? 0 : 1) - K_COLUMNS / 2, first_z = (fz < .5f ? 0 : 1) - K_COLUMNS / 2;
    if (id < K_COLUMNS) {
        w->mx[id] = moments(fx, first_x + id);
        w->mz[id] = moments(fz, first_z + id);
    }
    SYNC;
    float a0 = 0, a1 = 0, a2 = 0, reach_z = 0;
    for (int d = 0; d < K_COLUMNS; d++) {
        const int h = w->permutation[(id + whole(o->z) + first_z + d) & 255] & 15;
        const Moments m = w->mz[d];
        a0 += m.w0 * gradient_part(0x1055, 0x40aa, h);    // x, y and z of the hash's gradient
        a1 += m.w0 * gradient_part(0x5503, 0xaa0c, h);
        a2 += m.w1 * gradient_part(0x2330, 0x8cc0, h);
        reach_z += fabs(m.w1);
    }
    w->u.along_z[0][id] = a0;
    w->u.along_z[1][id] = a1;
    w->u.along_z[2][id] = a2;
    SYNC;
    float along[4][3];
    UNROLL for (int q = 0; q < 4; q++)
        UNROLL for (int axis = 0; axis < 3; axis++) along[q][axis] = w->u.along_z[axis][(unplace(id) + 2 * q) & 255];
    float bias = 0;
    UNROLL for (int i = 0; i < 2 * K_COLUMNS; i++) {
        const int dy = i / K_COLUMNS;
        const Moments m = w->mx[i % K_COLUMNS];
        const float weight = octave_weight * (dy ? vy : 1.f - vy);
        const float cx = weight * m.w1, cy = weight * (fy - dy) * m.w0, cz = weight * m.w0;
        const float b = fabs(cx) + fabs(cy) + fabs(cz) * reach_z + 1e-6f;
        bias += b;
        uint v[4];
        UNROLL for (int q = 0; q < 4; q++) v[q] = (uint)((cx * along[q][0] + cy * along[q][1] + cz * along[q][2] + b) * K_SCALE + .5f);
        w->table[i][id].x = v[0] | v[1] << 16;
        w->table[i][id].y = v[2] | v[3] << 16;
    }
    SYNC;
    w->u.sum.histogram[id] = 0;
    SYNC;
    // Eight neighbouring x share their column look-ups.
    const int x0 = whole(o->x) + first_x;
    for (int x = id & ~31; x < (id & ~31) + 32; x += 8) {
        int column[2][K_COLUMNS + 7];
        UNROLL for (int dy = 0; dy < 2; dy++)
            UNROLL for (int j = 0; j < K_COLUMNS + 7; j++) column[dy][j] = w->column[dy][(x + x0 + j) & 255];
        UNROLL for (int i = 0; i < 8; i++) {
            if (look && (i & 1)) continue;
            for (int odd = 0; odd < (look ? 1 : 2); odd++) {
                uint low = 0, high = 0;
                UNROLL for (int dy = 0; dy < 2; dy++)
                    UNROLL for (int d = 0; d < K_COLUMNS; d++) {
                        const int at = place(column[dy][i + d] + odd);
                        const uint2 entry = w->table[dy * K_COLUMNS + d][(at & 224) | ((at + lane) & 31)];
                        low += entry.x;
                        high += entry.y;
                    }
                UNROLL for (int q = 0; q < 4; q++) {
                    if (look && (q & 1) != (i >> 1 & 1)) continue;
                    const float value = (float)((q < 2 ? low : high) >> 16 * (q & 1) & 0xffff) / K_SCALE - bias;
                    atomic_inc(&w->u.sum.histogram[clamp((int)((value + 1.f) * (K_BINS / 2)), 0, K_BINS - 1)]);
                }
            }
        }
    }
    SYNC;
}

// Sum over the group.
FUNCTION float reduce(float mine, __local Work *w) {
    const int id = (int)get_local_id(0);
    w->u.sum.part[0][id] = mine;
    SYNC;
    if (id < 16) {
        float sum = 0;
        for (int i = 0; i < 16; i++) sum += w->u.sum.part[0][id * 16 + i];
        w->u.sum.part[1][id] = sum;
    }
    SYNC;
    float sum = 0;
    for (int i = 0; i < 16; i++) sum += w->u.sum.part[1][i];
    SYNC;
    return sum;
}

// A stage for seeds[first ... first + n - 1], whose octaves are side_a[0 ... n - 1] and side_b. Each group works through many
// seeds: launching one group per seed costs more than the sums themselves.
__kernel GROUP_SIZE(GROUP) void score_pairs(__global const ulong *seeds, __global const float *before, const uint first, const uint n,
                                            __global const Lattice *side_a, __global const Lattice *side_b, const int add,
                                            const int look, const float octave_weight, const float weight,
                                            const float linear, const float square,
                                            const float highest, const float offset, const float min_score, __global ulong *out_seed,
                                            __global float *out_score, __global uint *count, const uint capacity) {
    LOCAL_ARRAY Work w;
    const int id = (int)get_local_id(0), bin = id / 2;    // two items share a bin of side A
    for (uint i = (uint)get_group_id(0); i < n; i += (uint)get_num_groups(0)) {
        count_values(side_a + i, octave_weight, look, &w);
        const float of_a = (float)w.u.sum.histogram[bin];
        SYNC;
        count_values(side_b + i, octave_weight, look, &w);
        float sum = 0;
        for (int b = id % 2; b < K_BINS; b += 2) {
            const float v = (float)(bin + b + 1) * (2.f / K_BINS) - 2.f;
            sum += (float)w.u.sum.histogram[b] * exp(linear * v + square * v * v - highest);
        }
        sum = reduce(sum * of_a, &w);
        if (id) continue;
        const float score = (add ? before[first + i] : 0.f) + weight * (log(sum + 1e-30f) + offset);
        if (score < min_score) continue;
        const uint slot = atomic_inc(count);
        if (slot < capacity) out_seed[slot] = seeds[first + i], out_score[slot] = score;
    }
}
