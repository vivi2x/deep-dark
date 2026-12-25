// The seed gate of gate.hpp and smooth_table.hpp in OpenCL C, same stages and same sums. Integers replace all doubles, so
// cards without double precision can run it. The constants K_* come from gate.hpp through gate_opencl.cpp;
// those that end in _0 and _1 belong to the two noises of biome::kNoise, in this order everywhere below.

// ---- the random numbers of noise.hpp and seed_walk.hpp, in whole numbers, so every device draws the same
typedef struct { ulong a, b; } Random;                    // the state of xoroshiro128++

Random random_from(ulong a, ulong b) {
    const Random random = {a, b};
    return random;
}
// SplitMix64's finaliser in Stafford's variant 13.
ulong mix_bits(ulong value) {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9UL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebUL;
    value ^= value >> 31;
    return value;
}
// rotate() turns left.
ulong next(Random *random) {
    const ulong low = random->a, high = random->b, mixed = high ^ low;
    random->a = rotate(low, (ulong)49) ^ mixed ^ (mixed << 21);
    random->b = rotate(mixed, (ulong)28);
    return rotate(low + high, (ulong)17) + low;
}
// In [0, n) by Lemire's method: the upper half of a 32-bit draw times n. The lowest products are drawn again, so that every
// number is equally likely.
uint bounded(Random *random, uint n) {
    ulong product = (ulong)(uint)next(random) * n;
    if ((uint)product < n) {
        const uint least = (0u - n) % n;
        while ((uint)product < least) product = (ulong)(uint)next(random) * n;
    }
    return (uint)(product >> 32);
}
// A world's first two draws. The arguments are the two words that its seed gives, mixed.
Random fork_world(ulong state, ulong next_state) {
    Random random = random_from(state, next_state);
    const ulong first = next(&random), second = next(&random);
    return random_from(first, second);
}
Random sides_of(Random world, const int noise) {
    return noise ? random_from(world.a ^ K_NAME_A_1, world.b ^ K_NAME_B_1)
        : random_from(world.a ^ K_NAME_A_0, world.b ^ K_NAME_B_0);
}
// Random numbers of a noise's lowest octave on the next side.
Random next_side(Random *sides, const int noise) {
    const ulong a = next(sides), b = next(sides);
    return noise ? random_from(a ^ K_OCTAVE_A_1, b ^ K_OCTAVE_B_1) : random_from(a ^ K_OCTAVE_A_0, b ^ K_OCTAVE_B_0);
}

// ---- phase and score
uint phase_distance(Random r) {
    next(&r);
    return abs((int)((uint)(next(&r) >> 24) ^ 0x80000000u));
}
bool phase_fits(Random world, const int noise) {
    const uint limit = noise ? K_PHASE_LIMIT_1 : K_PHASE_LIMIT_0;
    if (limit == ~0u) return true;
    Random sides = sides_of(world, noise);
    const uint d = phase_distance(next_side(&sides, noise));
    return d <= limit && d + phase_distance(next_side(&sides, noise)) <= limit;
}
// Same score as gate::phase_score; K_SCORE lists its terms.
float score_term(Random world, ulong name_a, ulong name_b, ulong octave_a, ulong octave_b, float linear, float square) {
    Random sides = random_from(world.a ^ name_a, world.b ^ name_b);
    float score = 0;
    for (int side = 0; side < 2; side++) {
        const ulong a = next(&sides), b = next(&sides);
        const float distance = phase_distance(random_from(a ^ octave_a, b ^ octave_b)) * 0x1p-31f;
        score += distance * (linear + distance * square);
    }
    return score;
}
float phase_score(Random world) {
#define TERM(name_a, name_b, octave_a, octave_b, linear, square) \
    + score_term(world, name_a, name_b, octave_a, octave_b, linear, square)
    return 0 K_SCORE(TERM);
}

// One work-item per run of the seed walk. The first loop only tests side A of noise 0 and collects bits, so that the items of
// a group stay together. The hits get the full test afterwards, shared evenly between the items: with their own ones alone,
// all would wait for the item with the most.
#define WORDS (K_RUN / 32)
kernel __attribute__((reqd_work_group_size(256, 1, 1))) void phase(ulong first_run, global ulong *out, global uint *count,
                                                                  uint capacity) {
    local uint hits[256 * WORDS];                         // bit i of word 32 i' of item j: seed i of its run
    local ushort number[256];                             // of each item's hits
    const int id = get_local_id(0);
    ulong x = first_run + get_global_id(0), state = mix_bits(x);
    uint mine = 0;
    for (int w = 0; w < WORDS; w++) {
        uint bits = 0;
        for (int i = 0; i < 32; i++) {
            const ulong next_state = mix_bits(x += K_GOLDEN);
            Random sides = sides_of(fork_world(state, next_state), 0);
            state = next_state;
            bits |= (uint)(phase_distance(next_side(&sides, 0)) <= K_PHASE_LIMIT_0) << i;
        }
        hits[id * WORDS + w] = bits;
        mine += popcount(bits);
    }
    number[id] = mine;
    barrier(CLK_LOCAL_MEM_FENCE);
    uint total = 0;
    for (int j = 0; j < 256; j++) total += number[j];
    const uint begin = total * id >> 8;
    uint left = (total * (id + 1) >> 8) - begin;
    if (!left) return;
    uint skip = begin;                                    // hits of the group before this item's share
    int at = 0;                                           // item whose hits come next
    while (skip >= number[at]) skip -= number[at++];
    int w = at * WORDS;
    uint bits = hits[w];
    while (skip >= popcount(bits)) skip -= popcount(bits), bits = hits[++w];
    for (; skip; skip--) bits &= bits - 1;
    for (; left; left--) {
        while (!bits) bits = hits[++w];
        const int i = 31 - (int)clz(bits & -bits);
        bits &= bits - 1;
        const ulong y = first_run + get_group_id(0) * 256 + w / WORDS + (ulong)(w % WORDS * 32 + i) * K_GOLDEN;
        const Random world = fork_world(mix_bits(y), mix_bits(y + K_GOLDEN));
        if (!phase_fits(world, 0) || !phase_fits(world, 1)) continue;
        const uint slot = atomic_inc(count);
        if (slot < capacity) out[slot] = y ^ K_SEED_XOR;
    }
}

kernel void score(global const ulong *in, uint n, float min_score, global ulong *out, global uint *count, uint capacity) {
    const uint i = get_global_id(0);
    if (i >= n) return;
    const ulong x = in[i] ^ K_SEED_XOR;
    if (phase_score(fork_world(mix_bits(x), mix_bits(x + K_GOLDEN))) < min_score) return;
    const uint slot = atomic_inc(count);
    if (slot < capacity) out[slot] = in[i];
}

// ---- the two octaves of a side
// Offsets along x and z are in units of 2^-45, phase_y is the fraction along y in units of 2^-28.
typedef struct { uchar permutation[256]; ulong x, z; float rest, fade; int layer; uint phase_y; } Lattice;
typedef struct { Lattice noise[2]; } Side;
#define ONE (1UL << 45)
int whole(ulong offset) { return (int)(offset >> 45); }
float fraction(ulong offset) { return (float)(offset & (ONE - 1)) * 0x1p-45f; }
float fade(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }

Random octave_random(Random world, const int noise, int side) {
    Random sides = sides_of(world, noise);
    if (side) next(&sides), next(&sides);
    return next_side(&sides, noise);
}
// Shuffles an octave's permutation in p and returns its offsets.
ulong3 shuffle_octave(Random world, const int noise, int side, local uchar *p) {
    Random r = octave_random(world, noise, side);
    const ulong ox = next(&r) >> 11, oy = next(&r) >> 11, oz = next(&r) >> 11;
    for (int k = 0; k < 256; k++) p[k] = k;
    for (int k = 0; k < 256; k++) {
        const int j = k + (int)bounded(&r, 256 - k);
        const uchar t = p[k];
        p[k] = p[j];
        p[j] = t;
    }
    return (ulong3)(ox, oy, oz);
}
uint phase_y(ulong oy) { return (uint)((oy & (ONE - 1)) >> 17); }
void store_octave(ulong3 offset, local const uchar *p, global Lattice *out) {
    for (int k = 0; k < 64; k++) vstore4(vload4(k, p), k, out->permutation);
    out->x = offset.x;
    out->z = offset.z;
    out->layer = whole(offset.y);
    out->phase_y = phase_y(offset.y);
    out->rest = fraction(offset.y);
    out->fade = fade(fraction(offset.y));
}
// One side of seeds[first + id] into out[id], for first + id < n. The shuffle runs in local memory.
kernel void init_side(global const ulong *seeds, uint first, uint n, int side, global Side *out, local uchar *scratch) {
    const uint id = get_global_id(0);
    if (first + id >= n) return;
    local uchar *p = scratch + get_local_id(0) * 256;
    const ulong x = seeds[first + id] ^ K_SEED_XOR;
    const Random world = fork_world(mix_bits(x), mix_bits(x + K_GOLDEN));
    for (int noise = 0; noise < 2; noise++) store_octave(shuffle_octave(world, noise, side, p), p, &out[id].noise[noise]);
}

// worldgen::column_start of noise.hpp.
uchar column_start(local const uchar *permutation, int x, int layer) {
    return permutation[(permutation[x & 255] + layer) & 255];
}

#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
// The loops marked so must be unrolled for speed, which needs trip counts that do not depend on a function's arguments.
#define UNROLL __attribute__((opencl_unroll_hint(32)))
// Each group works through many seeds: launching one group per seed costs more than the sums themselves. The sides belong
// to seeds[first ... first + n - 1].
#define EACH_SEED for (uint i = get_group_id(0); i < n; i += get_num_groups(0))

// ---- the looks at the spreads
// gate::box::coefficients and spread_of.
int2 coefficients(uint fraction, int weight) {
    const long one = 1L << 28, t = fraction, cube = (t * t >> 28) * t >> 28;
    const long v = cube * ((t * (6 * t - 15 * one) >> 28) + 10 * one) >> 28;
    return (int2)((int)(((one - v) * t >> 28) * weight >> 24), (int)((v * (t - one) >> 28) * weight >> 24));
}
long spread_of(int2 c, int squares) { return (((long)c.x * c.x + (long)c.y * c.y) >> 20) * squares; }

// Bit z % 32 of [z / 32] for the 256 y gradients along a lattice column: it is not 0, it is -1.
typedef struct { uint some[8], down[8]; } Gradients;
// Shuffles an octave's permutation for its gradients alone, and returns its y offset. Two bits per entry are enough: bit 0 if the
// gradient is not 0, bit 1 if it is -1. An entry is final as soon as its turn is over, so it is not written back.
ulong shuffle_gradients(Random world, const int noise, int side, local uint *words, Gradients *g) {
    Random r = octave_random(world, noise, side);
    next(&r);
    const ulong oy = next(&r) >> 11;
    next(&r);
    for (int i = 0; i < 16; i++) words[i] = 0xdddd00f5;   // of the hashes 0 to 15
    uint some = 0, down = 0;
    for (int i = 0; i < 16; i++) {
        uint current = words[i];
        for (int bit = 0; bit < 16; bit++) {
            const int k = 16 * i + bit, j = k + (int)bounded(&r, 256 - k), at = 2 * (j & 15);
            const uint word = words[j >> 4], drawn = word >> at & 3, after = word ^ (drawn ^ (current >> 2 * bit & 3)) << at;
            words[j >> 4] = after;
            current = j >> 4 == i ? after : current;
            some = some >> 1 | drawn << 31;
            down = down >> 1 | (drawn & 2) << 30;
        }
        if (i & 1) g->some[i >> 1] = some, g->down[i >> 1] = down;
    }
    return oy;
}
// gate::box::squares_of
int squares_of(const Gradients *g, const int noise) {
    const int products[2][K_DISTANCES] = {{K_PRODUCTS_0}, {K_PRODUCTS_1}};
    int sum = 0;
    UNROLL for (int d = 0; d < K_DISTANCES; d++) {
        int same = 0;                                     // products of 1 less those of -1
        UNROLL for (int i = 0; i < 8; i++) {
            const int after = (i + 1) & 7;
            const uint far_some = d ? g->some[i] >> d | g->some[after] << (32 - d) : g->some[i];
            const uint far_down = d ? g->down[i] >> d | g->down[after] << (32 - d) : g->down[i];
            const uint both = g->some[i] & far_some;
            same += (int)popcount(both) - 2 * (int)popcount(both & (g->down[i] ^ far_down));
        }
        sum += products[noise][d] * same;
    }
    return sum;
}
int whole_root(long square) {
    long root = (long)sqrt((float)square);
    while (root * root > square) root--;
    while ((root + 1) * (root + 1) <= square) root++;
    return (int)root;
}
// Seeds whose spread, together with `before` for side B, reaches `least` go to out_seeds.
// out_value: side A's spread in units of kSpreadUnit, side B's in noise units.
kernel void spread(global const ulong *seeds, global const float *before, uint n, int side, int least, global ulong *out_seeds,
                   global float *out_value, global uint *count, uint capacity, local uint *scratch) {
    const uint id = get_global_id(0);
    if (id >= n) return;
    local uint *words = scratch + get_local_id(0) * 16;
    const ulong x = seeds[id] ^ K_SEED_XOR;
    const Random world = fork_world(mix_bits(x), mix_bits(x + K_GOLDEN));
    long square = 0;
    for (int noise = 0; noise < 2; noise++) {
        Gradients gradients;
        const ulong oy = shuffle_gradients(world, noise, side, words, &gradients);
        square += spread_of(coefficients(phase_y(oy), noise ? K_WEIGHT_Q_1 : K_WEIGHT_Q_0), squares_of(&gradients, noise));
    }
    const int own = whole_root(square), sum = own + (side ? (int)before[id] : 0);
    if (sum < least) return;
    const uint slot = atomic_inc(count);
    if (slot < capacity) out_seeds[slot] = seeds[id], out_value[slot] = side ? (float)own * K_SPREAD_STEP : (float)sum;
}

#if K_SOFT
// ---- tables and sums of a soft maximum
#define TABLES (2 * K_COLUMNS_0 + 2 * K_COLUMNS_1)

// Everything a group of 256 needs in local memory. A lane of a scan reads the four points z = 2 (4 lane + q) + odd at once.
// From one z to the next, a noise moves by step_of(noise) lattice units, 1 or 2, so entry k of its tables holds the values at
// k, k + 2, k + 4 and k + 6 lattice units, or at twice these distances. It is stored at place(k), so that the 32 lanes read
// consecutive entries. Tables that do not fit (K_LOCAL_TABLES depends on the card) are in global memory, in a part of `spill`
// for each group.
typedef struct {
    uint2 table[K_LOCAL_TABLES * 256];
    uchar permutation[2][256], column[2][2][256];
    float along_z[3][256];
    float2 mx[K_MOST_COLUMNS], mz[K_MOST_COLUMNS];
} Work;
int step_of(const int noise) { return noise ? K_STEP_1 : 1; }
int place(const int noise, int k) { return step_of(noise) == 2 ? (k & 15) << 4 | (k & 255) >> 4 : (k & 7) << 5 | (k & 255) >> 3; }
int unplace(const int noise, int i) { return step_of(noise) == 2 ? (i & 15) << 4 | i >> 4 : (i & 31) << 3 | i >> 5; }
int next_lanes(const int noise, int place, int lane) {
    return step_of(noise) == 2 ? (place & 240) | ((place + lane) & 15) : (place & 224) | ((place + lane) & 31);
}

int columns_of(int noise) { return noise ? K_COLUMNS_1 : K_COLUMNS_0; }
// Columns that the first look leaves out at either end of a noise's blur.
int look_skip(int noise) { return noise ? K_LOOK_SKIP_1 : K_LOOK_SKIP_0; }
// The tables that the first look reads come first.
int slot_of(int noise, int dy, int d) {
    const int skip = look_skip(noise), inner = columns_of(noise) - 2 * skip;
    if (d >= skip && d < skip + inner) return noise * 2 * (K_COLUMNS_0 - 2 * K_LOOK_SKIP_0) + dy * inner + d - skip;
    return K_LOOK_TABLES + noise * 4 * K_LOOK_SKIP_0 + dy * 2 * skip + (d < skip ? d : d - inner);
}
uint2 entry(local const Work *w, global const uint2 *spill, int slot, int i) {
    return slot < K_LOCAL_TABLES ? w->table[slot * 256 + i] : spill[(slot - K_LOCAL_TABLES) * 256 + i];
}

float2 moments(float f, int d, float falloff) {
    float total = 0;
    float2 w = 0;
    for (int a = -7; a <= 7; a++) {
        const float t = f + 0.5f * a - d, distance = fabs(t), k = exp(-falloff * a * a);
        const float p = distance >= 1.f ? 0.f : k * (1.f - fade(distance));
        total += k;
        w += (float2)(p, p * t);
    }
    return w / total;
}

void load(global const Side *side, local Work *w) {
    const int id = get_local_id(0);
    for (int noise = 0; noise < 2; noise++) w->permutation[noise][id] = side->noise[noise].permutation[id];
    SYNC;
    for (int noise = 0; noise < 2; noise++)
        for (int dy = 0; dy < 2; dy++)
            w->column[noise][dy][id] = column_start(w->permutation[noise], id, side->noise[noise].layer + dy);
    SYNC;
}

// Tables of one noise for the points (x + parity_x / 2, z + parity_z / 2), without `skip` columns at either end. Returns the
// bias, and the column of x = 0, d = 0 in x0. The caller synchronises before the tables are read.
float build(global const Lattice *o, const int noise, int parity_x, int parity_z, const int skip, local Work *w,
            global uint2 *spill, int *x0) {
    const int id = get_local_id(0), columns = columns_of(noise);
    const ulong bx = o->x + parity_x * (ONE / 2), bz = o->z + parity_z * (ONE / 2);
    const float fx = fraction(bx), fz = fraction(bz), fy = o->rest, vy = o->fade;
    const int first_x = (fx < .5f ? 0 : 1) - columns / 2, first_z = (fz < .5f ? 0 : 1) - columns / 2;
    if (id < columns) {
        const float falloff = noise ? K_FALLOFF_1 : K_FALLOFF_0;
        w->mx[id] = moments(fx, first_x + id, falloff);
        w->mz[id] = moments(fz, first_z + id, falloff);
    }
    SYNC;
    float a0 = 0, a1 = 0, a2 = 0, reach_z = 0;
    for (int d = 0; d < columns; d++) {
        const int h = w->permutation[noise][(id + whole(bz) + first_z + d) & 255] & 15;
        const int first = (h & 1) ? -1 : 1, second = (h & 2) ? -1 : 1, twelve = h == 12 || h == 14;
        const float2 m = w->mz[d];
        a0 += m.x * (h < 8 ? first : twelve ? second : 0);
        a1 += m.x * (h < 4 ? second : h < 8 ? 0 : first);
        a2 += m.y * (h < 4 || twelve ? 0 : second);
        reach_z += fabs(m.y);
    }
    w->along_z[0][id] = a0;
    w->along_z[1][id] = a1;
    w->along_z[2][id] = a2;
    SYNC;
    float3 along[4];
    for (int q = 0; q < 4; q++) {
        const int k = (unplace(noise, id) + 2 * step_of(noise) * q) & 255;
        along[q] = (float3)(w->along_z[0][k], w->along_z[1][k], w->along_z[2][k]);
    }
    float bias = 0;
    UNROLL for (int dy = 0; dy < 2; dy++)
        UNROLL for (int d = 0; d < K_MOST_COLUMNS; d++) {
            if (d < skip || d >= columns - skip) continue;
            const float2 m = w->mx[d];
            const float weight = (noise ? K_WEIGHT_1 : K_WEIGHT_0) * (dy ? vy : 1.f - vy);
            const float cx = weight * m.y, cy = weight * (fy - dy) * m.x, cz = weight * m.x;
            const float b = fabs(cx) + fabs(cy) + fabs(cz) * reach_z + 1e-6f;
            bias += b;
            uint v[4];
            for (int q = 0; q < 4; q++) v[q] = (uint)((cx * along[q].x + cy * along[q].y + cz * along[q].z + b) * K_SCALE + .5f);
            const uint2 packed = (uint2)(v[0] | v[1] << 16, v[2] | v[3] << 16);
            const int slot = slot_of(noise, dy, d);
            if (slot < K_LOCAL_TABLES) w->table[slot * 256 + id] = packed;
            else spill[(slot - K_LOCAL_TABLES) * 256 + id] = packed;
        }
    SYNC;                                                 // the next noise reuses the moments and along_z
    *x0 = whole(bx) + first_x;
    return bias;
}

// The sum of exp(K_SHARPNESS * value) = 2^(K_EXPONENT * value) over points. `exponent_bias` is the bias of their table sums
// times K_EXPONENT, taken outside of the loops.
float total_of(uint2 sums, float exponent_bias) {
    const float4 e = native_exp2(convert_float4((uint4)(sums & 0xffff, sums >> 16)) * (K_EXPONENT / K_SCALE) - exponent_bias);
    return e.x + e.y + e.z + e.w;
}
float score_of(float total, int points) { return log(total * (K_POINTS / points)) / K_SHARPNESS; }

// What a scan needs to know about the tables of a side: the lattice columns of x = 0, d = 0, and per noise the bias of a sum.
typedef struct { int x0[2]; float bias[2]; } Tables;

// Sum over the points z = 2 j + odd of one parity, or over those that a look takes (see gate.hpp): 8 blocks of 32 lanes, each
// block takes 32 neighbouring x, 8 columns at a time, which share their column look-ups. A noise with step 2 has the same
// tables for all parities; there the parity shifts the look-ups.
#define REACH (7 * K_STEP_1)
float scan(local const Work *w, global const uint2 *spill, const Tables *t, int parity, int odd, const bool is_look) {
    const int id = get_local_id(0), lane = id & 31;
    const float exponent_bias = K_EXPONENT * (t->bias[0] + t->bias[1]);
    float total = 0;
    for (int x = id & ~31; x < (id & ~31) + 32; x += 8) {
        int start[2][2][K_MOST_COLUMNS + REACH];
        UNROLL for (int noise = 0; noise < 2; noise++) {
            const int column = t->x0[noise] + (step_of(noise) == 2 ? 2 * x + (parity & 1) : x);
            UNROLL for (int dy = 0; dy < 2; dy++)
                UNROLL for (int j = 0; j < K_MOST_COLUMNS + REACH; j++)
                    start[noise][dy][j] = w->column[noise][dy][(column + j) & 255];
        }
        UNROLL for (int i = 0; i < 8; i++) {
            const int row = is_look ? i & 1 : odd;
            uint2 sum = 0;
            UNROLL for (int noise = 0; noise < 2; noise++) {
                const int skip = is_look ? look_skip(noise) : 0;
                const int shift = step_of(noise) == 2 ? 2 * row + (parity >> 1) : row;
                UNROLL for (int dy = 0; dy < 2; dy++)
                    UNROLL for (int d = 0; d < K_MOST_COLUMNS; d++) {
                        if (d < skip || d >= columns_of(noise) - skip) continue;
                        const int k = place(noise, start[noise][dy][d + i * step_of(noise)] + shift);
                        sum += entry(w, spill, slot_of(noise, dy, d), next_lanes(noise, k, lane));
                    }
            }
            total += total_of(sum, exponent_bias);
        }
    }
    return total;
}
// Total of the group, in two rounds. It uses the memory of along_z, which is free between scan() and the next build().
float reduce(local Work *w, float part) {
    const int id = get_local_id(0);
    local float *first = w->along_z[0], *second = w->along_z[1];
    first[id] = part;
    SYNC;
    if (id < 16) {
        float total = 0;
        for (int i = 0; i < 16; i++) total += first[id * 16 + i];
        second[id] = total;
    }
    SYNC;
    float total = 0;
    for (int i = 0; i < 16; i++) total += second[i];
    SYNC;
    return total;
}
#define SYNC_TABLES barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)

float look(global const Side *side, local Work *w, global uint2 *spill) {
    Tables t;
    load(side, w);
    t.bias[0] = build(&side->noise[0], 0, 0, 0, K_LOOK_SKIP_0, w, spill, &t.x0[0]);
    t.bias[1] = build(&side->noise[1], 1, 0, 0, K_LOOK_SKIP_1, w, spill, &t.x0[1]);
    SYNC_TABLES;
    return score_of(reduce(w, scan(w, spill, &t, 0, 0, true)), K_LOOK_POINTS);
}
// Reads a side for add_parity(), with the tables that serve all parities.
void open_side(global const Side *side, local Work *w, global uint2 *spill, Tables *t) {
    load(side, w);
    if (K_STEP_1 == 2) t->bias[1] = build(&side->noise[1], 1, 0, 0, 0, w, spill, &t->x0[1]);
}
// Joins the points of one parity to `total`.
float add_parity(global const Side *side, int parity, float total, local Work *w, global uint2 *spill, Tables *t) {
    t->bias[0] = build(&side->noise[0], 0, parity & 1, parity >> 1, 0, w, spill, &t->x0[0]);
    if (K_STEP_1 == 1) t->bias[1] = build(&side->noise[1], 1, parity & 1, parity >> 1, 0, w, spill, &t->x0[1]);
    SYNC_TABLES;
    float part = 0;
    for (int odd = 0; odd < 2; odd++) part += scan(w, spill, t, parity, odd, false);    // two calls would be two copies
    return total + reduce(w, part);
}

#define GROUP kernel __attribute__((reqd_work_group_size(256, 1, 1)))
#define SPILL (spill + get_group_id(0) * ((TABLES - K_LOCAL_TABLES) * 256))

GROUP void look_a(global const ulong *seeds, uint first, uint n, global const Side *side_a, float min_look, global uint2 *spill,
                  global ulong *out_seed, global float *out_look, global uint *count, uint capacity) {
    local Work w;
    EACH_SEED {
        const float a = look(side_a + i, &w, SPILL);
        if (get_local_id(0) || a < min_look) continue;
        const uint slot = atomic_inc(count);
        if (slot < capacity) out_seed[slot] = seeds[first + i], out_look[slot] = a;
    }
}

GROUP void look_b(global const ulong *seeds, global const float *look_a, uint first, uint n, global const Side *side_b, float min_look,
                  global uint2 *spill, global ulong *out_seed, global uint *count, uint capacity) {
    local Work w;
    EACH_SEED {
        const float b = look(side_b + i, &w, SPILL);
        if (get_local_id(0) || look_a[first + i] + b < min_look) continue;
        const uint slot = atomic_inc(count);
        if (slot < capacity) out_seed[slot] = seeds[first + i];
    }
}

GROUP void amplitude(global const ulong *seeds, uint first, uint n, global const Side *side_a, global const Side *side_b, float min_whole,
                     float min_amplitude, global uint2 *spill, global ulong *out_seed, global float *out_amplitude,
                     global uint *count, uint capacity) {
    local Work w;
    EACH_SEED {
        Tables t;
        open_side(side_a + i, &w, SPILL, &t);
        float a = add_parity(side_a + i, 0, 0, &w, SPILL, &t);
        open_side(side_b + i, &w, SPILL, &t);
        float b = add_parity(side_b + i, 0, 0, &w, SPILL, &t);
        if (score_of(a, K_WHOLE_POINTS) + score_of(b, K_WHOLE_POINTS) < min_whole) continue;
        for (int parity = 1; parity < 4; parity++) b = add_parity(side_b + i, parity, b, &w, SPILL, &t);
        open_side(side_a + i, &w, SPILL, &t);
        for (int parity = 1; parity < 4; parity++) a = add_parity(side_a + i, parity, a, &w, SPILL, &t);
        const float amplitude = score_of(a, K_POINTS) + score_of(b, K_POINTS);
        if (get_local_id(0) || amplitude < min_amplitude) continue;
        const uint slot = atomic_inc(count);
        if (slot < capacity) out_seed[slot] = seeds[first + i], out_amplitude[slot] = amplitude;
    }
}

#else
// ---- kSharpness 0: the amplitude of box_amplitude.hpp
// A group of 128 per seed. Each 32 items take a quarter of x, and each of them 4 of the 128 z.
typedef struct {
    uint permutation[2][64];                              // [noise]
    ushort columns[2][256];                               // [noise]: where the upper and the lower layer's entries start
    short folded[4][256];                                 // [2 noise + layer]: entry_of at every z
    uint2 table[4][256];                                  // folded, 4 entries 2 z apart, as [first z % 8][first z / 8]
    float part[4][32];                                    // totals of the items
} Box;

constant int blur[2 * K_REACH + 1] = {1, 3, 6, 10, 15, 18, 19, 18, 15, 10, 6, 3, 1};
// The y part of worldgen::gradient(hash): the bits of 0x5503 are the hashes where it is 1, those of 0xaa0c where it is -1.
int y_gradient(int hash) {
    const int entry = hash & 15;
    return (0x5503 >> entry & 1) - (0xaa0c >> entry & 1);
}
int nearest(ulong offset) { return whole(offset + ONE / 2); }
// gate::box::entry.
short entry_of(int gradients, int coefficient) { return (short)((gradients * coefficient + (1 << 19)) >> 20); }
// Two signed numbers in one word. Sums of such words are right in both halves as soon as neither half is negative.
uint pair(short low, short high) { return (uint)(int)low + ((uint)(int)high << 16); }

uint2 box_entry(local const Box *w, int table, int z, int lane) { return w->table[table][(z & 7) * 32 + (((z >> 3) + lane) & 31)]; }

// Same value as gate::box::amplitude.
float box_amplitude(global const Side *side, local Box *w) {
    const int id = get_local_id(0);
    w->permutation[id / 64][id % 64] = ((global const uint *)side->noise[id / 64].permutation)[id % 64];
    SYNC;
    int first_x[2];
    for (int n = 0; n < 2; n++) {
        global const Lattice *o = &side->noise[n];
        first_x[n] = nearest(o->x) - K_REACH;
        const int first_z = nearest(o->z), layer = o->layer;
        const int2 c = coefficients(o->phase_y, n ? K_WEIGHT_Q_1 : K_WEIGHT_Q_0);
        local const uchar *perm = (local const uchar *)w->permutation[n];
        for (int k = id; k < 256; k += 128) {
            // Both layers in one: where each starts to read for these z.
            const int lower = (column_start(perm, k, layer) + first_z) & 255;
            const int upper = (column_start(perm, k, layer + 1) + first_z) & 255;
            w->columns[n][k] = (ushort)(lower | upper << 8);
            int sum = 0;
            UNROLL for (int d = 0; d <= 2 * K_REACH; d++) sum += blur[d] * y_gradient(perm[(k + d - K_REACH) & 255]);
            w->folded[2 * n][k] = entry_of(sum, c.x);
            w->folded[2 * n + 1][k] = entry_of(sum, c.y);
        }
    }
    SYNC;
    for (int j = 0; j < 4; j++)
        for (int k = id; k < 256; k += 128) {
            local const short *f = w->folded[j];
            w->table[j][(k & 7) * 32 + (k >> 3)] = (uint2)(pair(f[k], f[(k + 2) & 255]), pair(f[(k + 4) & 255], f[(k + 6) & 255]));
        }
    SYNC;
    const int lane = id & 31, quarter = (id >> 5) * 64;
    uint2 sum[K_SUMS], input[K_SUMS][K_WIDTH];            // the running sums and their last inputs, newest first
    UNROLL for (int s = 0; s < K_SUMS; s++) {
        sum[s] = s == K_SUMS - 1 ? K_MIDDLE * 0x10001u : 0;    // K_MIDDLE stays in the last sum
        UNROLL for (int k = 0; k < K_WIDTH; k++) input[s][k] = 0;
    }
    float total = 0;
    __attribute__((opencl_unroll_hint(10)))
    for (int m = 0; m < 63 + 2 * K_REACH; m++) {
        const uint a = w->columns[0][(quarter + m + first_x[0]) & 255], b = w->columns[1][(quarter + m + first_x[1]) & 255];
        uint2 value = box_entry(w, 0, a & 255, lane) + box_entry(w, 1, a >> 8, lane)
                      + box_entry(w, 2, b & 255, lane) + box_entry(w, 3, b >> 8, lane);
        UNROLL for (int s = 0; s < K_SUMS; s++) {
            sum[s] += value - input[s][K_WIDTH - 1];
            UNROLL for (int k = K_WIDTH - 1; k > 0; k--) input[s][k] = input[s][k - 1];
            input[s][0] = value;
            value = sum[s];
        }
        if (m >= 2 * K_REACH && m % 2 == 0) {             // gate::box::power_bits of the four fields
            const float2 powers = as_float2((value & 0xffff) << 14) + as_float2(value >> 16 << 14);
            total += powers.x + powers.y;
        }
    }
    w->part[id >> 5][lane] = total;
    SYNC;
    if (id < 4) {
        float part = 0;
        for (int i = 0; i < 32; i++) part += w->part[id][i];
        w->part[id][0] = part;
    }
    SYNC;
    total = w->part[0][0] + w->part[1][0] + w->part[2][0] + w->part[3][0];
    SYNC;                                                 // before the next seed overwrites these
    return log(total * 0x1p65f) / K_SHARP;                // gate::box::amplitude_from
}

#define GROUP kernel __attribute__((reqd_work_group_size(128, 1, 1)))

// The amplitude of a side joins `value`; the seeds whose sum reaches `least` go on. Side A: `value` is side B's spread, the
// amplitude must also reach kMinSideA, and it alone goes on. Side B: `value` is side A's amplitude, and the sum goes on.
GROUP void box_side(global const ulong *seeds, global const float *value, uint first, uint n, global const Side *sides,
                    int side, float least, global ulong *out_seed, global float *out_value, global uint *count, uint capacity) {
    local Box w;
    EACH_SEED {
        const float amplitude = box_amplitude(sides + i, &w), sum = value[first + i] + amplitude;
        if (get_local_id(0) || sum < least || (!side && amplitude < K_MIN_SIDE_A)) continue;
        const uint slot = atomic_inc(count);
        if (slot < capacity) out_seed[slot] = seeds[first + i], out_value[slot] = side ? sum : amplitude;
    }
}
#endif
