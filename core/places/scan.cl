// Kernels of the place scan for OpenCL and CUDA: the integers of place_scan.cpp. The constants K_... are those of card_scan.hpp;
// CELL_PART is CellPart of place_scan.hpp. scan_cuda.cu translates the OpenCL words.
#ifndef __CUDACC__
#pragma OPENCL FP_CONTRACT OFF
#define LOCAL_ARRAY __local
#define FUNCTION
#define GROUP_SIZE __attribute__((reqd_work_group_size(256, 1, 1)))
typedef struct { uint tile; int share; uint centre; } Found;
typedef struct { int start_a, start_b, side, digit, least, most, weight[K_HALF_SPACES]; } MeanRow;
typedef struct { int side, base[K_HALF_SPACES], step[K_HALF_SPACES]; } Packing;
typedef struct { float fraction; int cell; } AxisPoint;
typedef struct { int period, axis, layer; float rest, fade, weight; uchar permutation[256]; } CardOctave;
typedef struct { int points, side, means, means_side, centre, radius, entries, raw, squares; } MeansJob;
#endif
#define GROUP 256
// `decides` is that of CardScan: a noise without its bit is left out.
#define EACH_NOISE NOISE(0) NOISE(1) NOISE(2) NOISE(3) NOISE(4)

// The world's tables. The floating-point operations are those of octave_rows.hpp in the same order, and no two of them may be
// contracted into one: so the tables are the processor's.
FUNCTION float faded(const float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }

// worldgen::column_start of noise.hpp.
FUNCTION uchar column_start(__global const uchar *permutation, int x, int layer) {
    return permutation[(permutation[x & 255] + layer) & 255];
}

// Adds an octave to the sum of the finer ones, see CardScan::add_octave(). One work-group per row of points.
__kernel GROUP_SIZE void add_octave(__global const CardOctave *octaves, __global const AxisPoint *axis, const int octave,
                                    const int finer_side, __global const float *finer, __global float *sums,
                                    __global short *points, const int start) {
    LOCAL_ARRAY float value[257], slope[257];             // of the straight line that starts at each lattice column
    __global const CardOctave *o = octaves + octave;
    const int id = (int)get_local_id(0), row = (int)get_group_id(0), period = o->period;
    const AxisPoint z = axis[o->axis + period + row];
    const float fade_z = faded(z.fraction);
    float at_column = 0, per_cell = 0;
    for (int dy = 0; dy < 2; dy++)
        for (int dz = 0; dz < 2; dz++) {
            const float share = o->weight * (dy ? o->fade : 1.f - o->fade) * (dz ? fade_z : 1.f - fade_z);
            const int column = column_start(o->permutation, id, o->layer + dy);
            const int h = o->permutation[(column + z.cell + dz) & 255] & 15;
            // worldgen::gradient()
            const int first = h & 1 ? -1 : 1, second = h & 2 ? -1 : 1, swapped = h == 12 || h == 14;
            const int gx = h < 8 ? first : swapped ? second : 0;
            const int gy = h < 4 ? second : h < 8 ? 0 : first, gz = h < 4 || swapped ? 0 : second;
            at_column += share * ((float)gy * (o->rest - (float)dy) + (float)gz * (z.fraction - (float)dz));
            per_cell += share * (float)gx;
        }
    value[id] = at_column, slope[id] = per_cell;
    if (id == 0) value[256] = at_column, slope[256] = per_cell;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = id; i < period; i += GROUP) {
        const AxisPoint x = axis[o->axis + i];
        const float left = value[x.cell] + slope[x.cell] * x.fraction;
        const float right = value[x.cell + 1] + slope[x.cell + 1] * (x.fraction - 1.f);
        const float fine = finer_side ? finer[(row & (finer_side - 1)) * finer_side + (i & (finer_side - 1))] : 0.f;
        const float sum = fine + (left + faded(x.fraction) * (right - left));
        if (start < 0) sums[row * period + i] = sum;
        else points[start + row * period + i] = (short)rint(clamp(sum * (float)K_VALUE_SCALE, -32767.f, 32767.f));
    }
}

FUNCTION int square_of(const int value) {
    const int square = value * value / K_VALUE_SCALE;
    return square < 32767 ? square : 32767;
}

// Means of a side's points, or of their squares, over the windows, first along x, one work-group per row of points.
__kernel GROUP_SIZE void mean_rows(__global const short *points, __global const short *weights, const MeansJob job,
                                   __global short *rows) {
    const int row = (int)get_group_id(0);
    __global const short *from = points + job.points + row * job.side;
    for (int c = (int)get_local_id(0); c < job.means_side; c += GROUP) {
        int sum = 1 << 14;
        for (int k = 0; k <= 2 * job.radius; k++) {
            const int value = from[(c * job.centre + k - job.radius) & (job.side - 1)];
            sum += (job.squares ? square_of(value) : value) * weights[k];
        }
        rows[row * job.means_side + c] = (short)(sum >> 15);
    }
}

// Then along z. What is written are the entries of the first pass.
__kernel GROUP_SIZE void mean_columns(__global const short *rows, __global const short *weights, __global const short *entries,
                                      const MeansJob job, __global short *means) {
    const int i = (int)(get_group_id(0) * GROUP + get_local_id(0)), column = i % job.means_side, centre = i / job.means_side * job.centre;
    int sum = 1 << 14;
    for (int k = 0; k <= 2 * job.radius; k++)
        sum += rows[((centre + k - job.radius) & (job.side - 1)) * job.means_side + column] * weights[k];
    int mean = sum >> 15;
    if (job.squares) mean -= square_of(means[job.raw + i]);
    else if (job.raw >= 0) means[job.raw + i] = (short)mean;
    means[job.means + i] = entries[job.entries + mean + 32768];
}

// The words of the centres, side A before side B, see Packing.
__kernel GROUP_SIZE void pack_centres(__global const short *means, __global const MeanRow *rows, const int means_used,
                                      const Packing pack, __global uint *packed) {
    const int i = (int)(get_group_id(0) * GROUP + get_local_id(0)), x = i % pack.side, z = i / pack.side % pack.side;
    const int second = i >= pack.side * pack.side;
    int sum[K_HALF_SPACES];
    for (int h = 0; h < K_HALF_SPACES; h++) sum[h] = -pack.base[h];
    for (int m = 0; m < means_used; m++) {
        __global const MeanRow *mean = rows + m;
        const int mask = mean->side - 1;
        const int entry = means[(second ? mean->start_b : mean->start_a) + (z & mask) * mean->side + (x & mask)];
        for (int h = 0; h < K_HALF_SPACES; h++) sum[h] += entry * mean->weight[h];
    }
    uint word = 0;
    for (int h = 0; h < K_HALF_SPACES; h++) word |= (uint)clamp(sum[h] / pack.step[h], 0, K_TOP) << 8 * h;
    packed[i] = word;
}

// The words of the tiles, side B before side A. Side B's centres are a little more than one entry apart: those of a tile lie within
// 5 entries.
__kernel GROUP_SIZE void pack_tiles(const Packing pack, __global uint *packed) {
    const int i = (int)(get_group_id(0) * GROUP + get_local_id(0)), side = pack.side, all = side * side, second = i < all;
    const int x = second ? i % side : (i - all) % (side / 4) * 4, z = second ? i / side : (i - all) / (side / 4) * 4;
    const int width = second ? 5 : 4;
    uint highest[K_HALF_SPACES] = {0}, word = 0;
    for (int k = 0; k < width * width; k++) {
        const uint centre = packed[(second ? all : 0) + (z + k / width & side - 1) * side + (x + k % width & side - 1)];
        for (int h = 0; h < K_HALF_SPACES; h++) highest[h] = max(highest[h], centre >> 8 * h & 255);
    }
    for (int h = 0; h < K_HALF_SPACES; h++) word |= highest[h] << 8 * h;
    packed[2 * all + i] = word;
}

// Whether all half-spaces may hold the place with these words added up: then every field reaches its highest bit.
FUNCTION int may_hold(const uint sum) { return (sum + (129 - K_TOP) * 0x01010101u & 0x80808080u) == 0x80808080u; }

FUNCTION int tile_may_hold(__global const uint *packed, __global const ushort *centre_b, const Packing pack, const uint tile) {
    const uint side = pack.side, mask = side - 1, x = tile % K_TILES * 4, z = tile / K_TILES * 4, first = (uint)K_FIRST_CENTRE;
    __global const uint *tiles_b = packed + 2 * side * side, *tiles_a = tiles_b + side * side;
    return may_hold(tiles_a[(z + first & mask) / 4 * (side / 4) + (x + first & mask) / 4]
                    + tiles_b[(centre_b[z] & mask) * side + (centre_b[x] & mask)]);
}

FUNCTION uint centres_that_may_hold(__global const uint *packed, __global const ushort *centre_b, const Packing pack, const uint tile) {
    const uint side = pack.side, mask = side - 1, x = tile % K_TILES * 4, z = tile / K_TILES * 4;
    const uint first = x + (uint)K_FIRST_CENTRE & mask;
    uint xb[4], pass = 0;
    for (int i = 0; i < 4; i++) xb[i] = centre_b[x + i] & mask;
    for (int j = 0; j < 4; j++) {
        __global const uint *a = packed + (z + j + (uint)K_FIRST_CENTRE & mask) * side + first;
        __global const uint *b = packed + side * side + (centre_b[z + j] & mask) * side;
        for (int i = 0; i < 4; i++) pass |= (uint)may_hold(a[i] + b[xb[i]]) << (4 * j + i);
    }
    return pass;
}

// Which centres of `left` have this window mean in range. Adds the mean's digit to `levels`.
FUNCTION uint centres_in_range(__global const short *means, __global const ushort *centre_b, const MeanRow mean, const uint tile,
                               const uint left, uint *levels) {
    const uint side = mean.side, mask = side - 1, x = tile % K_TILES * 4, z = tile / K_TILES * 4;
    const uint first = mean.start_a + ((x + (uint)K_FIRST_CENTRE) & mask), width = mean.most - mean.least;
    uint xb[4], in_range = 0;
    for (int i = 0; i < 4; i++) xb[i] = centre_b[x + i] & mask;
    for (int j = 0; j < 4; j++) {
        const short4 a = vload4(0, means + first + ((z + j + (uint)K_FIRST_CENTRE) & mask) * side);
        __global const short *b = means + mean.start_b + (centre_b[z + j] & mask) * side;
        const int sum[4] = {a.x + b[xb[0]], a.y + b[xb[1]], a.z + b[xb[2]], a.w + b[xb[3]]};
        for (int i = 0; i < 4; i++) {
            in_range |= (uint)((uint)(sum[i] - mean.least) <= width) << (4 * j + i);
            levels[4 * j + i] |= (uint)clamp(sum[i] >> K_LEVEL_SHIFT, 0, (1 << K_LEVEL_BITS) - 1) << mean.digit;
        }
    }
    return left & in_range;
}

// Lists the tiles where a centre has a good combination of window means. A work-group takes K_GROUP_TILES tiles through the test
// of whole tiles, which rules out most of them, then the tiles left through that of their centres, and tests the means of what is
// left then. The tiles left are shared out each time, so that no thread waits for a neighbour with a longer way.
__kernel GROUP_SIZE void first_pass(__global const uint *packed, const Packing pack, __global const short *means,
                                    __global const ushort *centre_b, __global const MeanRow *rows, const int means_used,
                                    __global const uint *good, const uint first_tile, const uint tiles, __global Found *out,
                                    __global uint *count) {
    LOCAL_ARRAY ushort left_tiles[K_GROUP_TILES];
    LOCAL_ARRAY uint left_centres[K_GROUP_TILES];         // the centres in the low 16 bits, the tile's number above
    LOCAL_ARRAY uint length[2];
    const uint id = (uint)get_local_id(0), start = (uint)get_group_id(0) * K_GROUP_TILES;
    if (id < 2) length[id] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint t = id; t < K_GROUP_TILES && start + t < tiles; t += GROUP)
        if (tile_may_hold(packed, centre_b, pack, first_tile + start + t)) left_tiles[atomic_inc(&length[0])] = (ushort)t;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = id; i < length[0]; i += GROUP) {
        const uint t = left_tiles[i], left = centres_that_may_hold(packed, centre_b, pack, first_tile + start + t);
        if (left) left_centres[atomic_inc(&length[1])] = t << 16 | left;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = id; i < length[1]; i += GROUP) {
        const uint tile = first_tile + start + (left_centres[i] >> 16);
        uint levels[16], left = left_centres[i] & 0xffff, any = 0;
        for (int c = 0; c < 16; c++) levels[c] = 0;
        for (int k = 0; k < means_used && left; k++) left = centres_in_range(means, centre_b, rows[k], tile, left, levels);
        for (int c = 0; c < 16; c++) any |= left >> c & good[levels[c] >> 5] >> (levels[c] & 31);
        if (!(any & 1)) continue;
        const uint slot = atomic_inc(count);
        if (slot < K_LIST) out[slot].tile = tile;
    }
}

// The tile's centre with the largest share, one work-group per tile. `points` along one axis, `window` of them per window.
FUNCTION void share_of_tile(const int spacing, const uint phase_step, const int points, const int window,
                            __local uchar *inside, __local int *across, __global const short *values, __global const uint *phase_b,
                            __global const CELL_PART *part, __global const uchar *point_value, __global const short *weights,
                            const uint decides, __global const Found *in, const int min_share, __global Found *out,
                            __global uint *count) {
    const int step = K_CENTRE / spacing, id = (int)get_local_id(0);
    const uint tile = in[get_group_id(0)].tile, tile_x = tile % K_TILES, tile_z = tile / K_TILES;
    const uint first_x = tile_x * K_TILE_POINTS + (uint)K_FIRST_POINT, first_z = tile_z * K_TILE_POINTS + (uint)K_FIRST_POINT;
    for (int k = id; k < points * points; k += GROUP) {
        const uint i = k % points, j = k / points, xa = first_x + i * spacing, za = first_z + j * spacing;
        const uint xb = phase_b[tile_x] + i * phase_step, zb = phase_b[tile_z] + j * phase_step;
        uint cell = 0, soft = 0;                          // soft: the value of the noise of kSoft, in steps of 16
#define NOISE(n) if (decides >> n & 1) { \
        const uint mask = K_POINTS_SIDE_##n - 1, shift = K_POINT_SHIFT + K_SMOOTH_##n, middle = 1u << (shift - 1); \
        const int value = values[K_POINTS_A_##n + (za >> K_SMOOTH_##n & mask) * K_POINTS_SIDE_##n + (xa >> K_SMOOTH_##n & mask)] \
            + values[K_POINTS_B_##n + ((zb + middle) >> shift & mask) * K_POINTS_SIDE_##n + ((xb + middle) >> shift & mask)]; \
        const int entry = clamp((value + 32768) >> 4, 0, K_VALUES - 1); \
        if (n == K_SOFT_NOISE) soft = entry; else cell += part[n * K_VALUES + entry]; }
        EACH_NOISE
#undef NOISE
        inside[k] = K_SOFT_NOISE < 0 ? point_value[cell] : point_value[K_CELLS + point_value[cell] * K_VALUES + soft];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = id; k < points * 4; k += GROUP) {        // sums along x
        int sum = 0;
        for (int i = 0; i < window; i++) sum += weights[i] * inside[k / 4 * points + k % 4 * step + i];
        across[k] = sum >> K_POINT_BITS;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (id < 16) {
        int sum = 0;
        for (int j = 0; j < window; j++) sum += weights[j] * across[(id / 4 * step + j) * 4 + id % 4];
        across[points * 4 + id] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (id) return;
    int best = 0;
    for (int c = 1; c < 16; c++) if (across[points * 4 + c] > across[points * 4 + best]) best = c;
    const int share = across[points * 4 + best];
    if (share < min_share) return;
    const uint slot = atomic_inc(count);
    out[slot].tile = tile, out[slot].share = share, out[slot].centre = best;
}

#define WINDOW(spacing) (2 * K_RADIUS / spacing + 1)
#define POINTS(spacing) (3 * (K_CENTRE / spacing) + WINDOW(spacing))
#define SHARE(spacing) \
__kernel GROUP_SIZE void share_##spacing(__global const short *values, __global const uint *phase_b, \
                                         __global const CELL_PART *part, __global const uchar *point_value, \
                                         __global const short *weights, const uint decides, __global const Found *in, \
                                         const int min_share, __global Found *out, __global uint *count) { \
    LOCAL_ARRAY uchar inside[POINTS(spacing) * POINTS(spacing)]; \
    LOCAL_ARRAY int across[POINTS(spacing) * 4 + 16]; \
    share_of_tile(spacing, K_PHASE_STEP_##spacing, POINTS(spacing), WINDOW(spacing), inside, across, values, phase_b, \
                  part, point_value, weights, decides, in, min_share, out, count); \
}
SHARE(1)
SHARE(2)
SHARE(4)
