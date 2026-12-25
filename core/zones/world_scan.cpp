#include "world_scan.hpp"
#include "gate.hpp"
#include "meetings.hpp"

namespace scan {

using simd::Shorts;

namespace {

constexpr int kUnit = 2 * kCell, kPeriod = kUnit * kUnits;                // quarts
// A position is unit i of side A in one of the periods; k numbers those that reach into the world from 0.
constexpr int kMostShift = -shifts_of(kPeriod - 1, kPeriod).first;    // the farthest period, either way
constexpr int kShifts = 2 * kMostShift + 1;

constexpr int world_coordinate(int i, int k) { return i * kUnit + (k - kMostShift) * kPeriod; }

constexpr biome::SiteRule kSite = biome::kSite;
constexpr biome::ScanRange kRange = biome::kScanRange;
constexpr bool kOpenBelow = kRange.low <= -biome::kOpen;
static_assert(kRange.weight >= 0 && (kOpenBelow || kRange.low == kRange.high));    // between two ends a third sum would be needed
// What the lowest octaves are multiplied with, and what a sum gets on top.
constexpr float kWeight[2] = {gate::kWeight[0], kRange.weight == 0 ? gate::kWeight[1]
    : -kRange.weight * float(worldgen::lowest_weight(biome::kNoise[1].noise))};
constexpr float kOffset[2] = {kRange.weight * kRange.high, kOpenBelow ? 0 : -kRange.weight * kRange.low};

// As many steps as fit into 16 bits. A blurred octave is at most 1.104 times its weight (see gate.hpp).
constexpr float kMostSum = 2 * 1.104f * (gate::size_of(kWeight[0]) + gate::size_of(kWeight[1])) +
    std::max(gate::size_of(kOffset[0]), gate::size_of(kOffset[1])) + gate::size_of(kSite.low);
constexpr float kSteps = float(int(32000 / kMostSum));
constexpr int steps(float score) { return int(score * kSteps); }

constexpr int kAround = 2 * kSite.reach + 1, kRise = steps(kSite.high - kSite.low);
static_assert(kAround <= kLanes && kRise * kAround < 65536 && kRise > 0);

// Where the two sides meet, the same in every world. For unit i of side A in period k side B is there at its nearest half unit
// half[i][k]; unit[i][k] is that half unit rounded up to a whole one. first[i] to last[i] are the k inside the world.
struct Meetings {
    int first[kUnits], last[kUnits];
    uint16_t half[kUnits][kShifts];
    uint8_t unit[kUnits][kShifts];
    int16_t met[kUnits][kUnits];                          // -1 (all bits) if unit a of side A meets unit b of side B anywhere

    Meetings() : half{}, unit{}, met{} {
        static_assert(kUnits == 256, "unit numbers are bytes");
        for (int i = 0; i < kUnits; i++) {
            const Shifts shifts = shifts_of(i * kUnit, kPeriod);
            first[i] = kMostShift + shifts.first, last[i] = kMostShift + shifts.last;
            for (int k = first[i]; k <= last[i]; k++) {
                half[i][k] = uint16_t(side_b_half(world_coordinate(i, k), kCell) & (2 * kUnits - 1));
                unit[i][k] = uint8_t((half[i][k] + 1) >> 1);      // the last half unit of the period is unit 0
                met[i][unit[i][k]] = -1;
            }
        }
    }
};
const Meetings kMeetings;

// The blurred lowest octave of a noise on one side, on whole units of the first noise. The value is linear in the corner gradients,
// and along z every lattice column is the same periodic hash sequence, shifted: it is the sum of one table entry per column
// and layer.
template <int Noise>
class Columns {
public:
    static constexpr biome::Blur kBlur = biome::kNoise[Noise].scan_blur;
    static constexpr int kStep = smooth::kStep<Noise>;    // lattice units of this noise in one of the first
    static constexpr int kCount = 2 * kBlur.columns;

    explicit Columns(const worldgen::Lattice &p) {
        for (int i = 0; i < 256; i++)
            for (int dy = 0; dy < 2; dy++) hash_[dy][i] = worldgen::column_start(p.permutation, i, p.ground.layer + dy);
        const int ix = int(std::floor(p.origin.x)), iz = int(std::floor(p.origin.z));
        const float fx = float(p.origin.x - ix), fz = float(p.origin.z - iz);
        const float fy = float(p.ground.rest), vy = float(p.ground.fade);
        const int first_x = smooth::first_column(fx, kBlur.columns), first_z = smooth::first_column(fz, kBlur.columns);
        first_ = ix + first_x;
        float along_z[3][256] = {}, reach_z = 0;          // hash sequence folded with the z weights, per gradient axis
        for (int d = 0; d < kBlur.columns; d++) {
            const smooth::Moments m = smooth::moments(fz, first_z + d, kBlur.falloff);
            reach_z += std::fabs(m.w1);
            for (int k = 0; k < 256; k++) {
                const auto g = worldgen::gradient(p.permutation[(k + iz + first_z + d) & 255]);
                along_z[0][k] += m.w0 * float(g.x), along_z[1][k] += m.w0 * float(g.y), along_z[2][k] += m.w1 * float(g.z);
            }
        }
        for (int t = 0; t < kCount; t++) {
            const int dy = t / kBlur.columns;
            const smooth::Moments m = smooth::moments(fx, first_x + t % kBlur.columns, kBlur.falloff);
            const float w = kWeight[Noise] * (dy ? vy : 1 - vy) * kSteps;
            const float cx = w * m.w1, cy = w * (fy - float(dy)) * m.w0, cz = w * m.w0;
            const float bias = std::fabs(cx) + std::fabs(cy) + std::fabs(cz) * reach_z + 1e-3f;    // makes every entry >= 0
            bias_ += bias;
            uint16_t entry[256];
            for (int k = 0; k < 256; k++)
                entry[k] = uint16_t(int(cx * along_z[0][k] + cy * along_z[1][k] + cz * along_z[2][k] + bias + .5f));
            for (int odd = 0; odd < kStep; odd++)
                for (int k = 0; k < 256; k++) entry_[t][odd][k] = entry_[t][odd][k + 256] = entry[(kStep * k + odd) & 255];
        }
    }
    float bias() const { return bias_; }
    // Row x: entry z of the row is the sum of in[t][z], minus the bias.
    void row(int x, const uint16_t *(&in)[kCount]) const {
        for (int t = 0; t < kCount; t++) {
            const int k = hash_[t / kBlur.columns][(first_ + kStep * x + t % kBlur.columns) & 255];
            in[t] = entry_[t][k % kStep] + k / kStep;
        }
    }
    static Shorts sum(const uint16_t *const (&in)[kCount], int z) {
        Shorts sum{};
#pragma GCC unroll 18
        for (int t = 0; t < kCount; t++) sum += simd::load<Shorts>(in[t] + z);    // wraps around, the result fits
        return sum;
    }

private:
    uint8_t hash_[2][256];
    uint16_t entry_[kCount][kStep][512];                  // twice the period: no wrap
    int first_;
    float bias_ = 0;
};

int16_t largest(const Shorts &v) {
    int16_t most = v[0];
    for (int i = 1; i < kLanes; i++) most = std::max(most, v[i]);
    return most;
}
// Of 5 values, the outer two count half.
Shorts mean_of(const Shorts &a, const Shorts &b, const Shorts &c, const Shorts &d, const Shorts &e) {
    return ((((((a + e) >> 1) + c) >> 1) + ((b + d) >> 1)) >> 1);
}
bool any(const Shorts &lanes) { return simd::mask_of(simd::Bytes(lanes)) != 0; }

// How much of the surroundings of a pair scores well: the sum of a ramp from kSite.low to kSite.high over kSite.reach units each way,
// in steps. Side A's place in whole units, side B's in half units: between two units it is the mean of both.
int weight_around(const SideTable &a, const SideTable &b, int xa, int za, int xb, int zb) {
    const auto row = [](const SideTable &t, int s, int x, int z) {
        return simd::load<Shorts>(&t.score[s][x & (kUnits - 1)][(z - kSite.reach) & (kUnits - 1)]);
    };
    using Sums = uint16_t __attribute__((vector_size(32)));
    Sums sum{};
    for (int d = -kSite.reach; d <= kSite.reach; d++) {
        Shorts score = Shorts{} + int16_t(32767);
        for (int s = 0; s < kSums; s++) {
            const int x0 = (xb >> 1) + d, x1 = ((xb + 1) >> 1) + d, z0 = zb >> 1, z1 = (zb + 1) >> 1;
            const Shorts between = (((row(b, s, x0, z0) + row(b, s, x0, z1)) >> 1) + ((row(b, s, x1, z0) + row(b, s, x1, z1)) >> 1)) >> 1;
            const Shorts here = row(a, s, xa + d, za) + between;
            score = here < score ? here : score;
        }
        const Shorts none{}, all = none + int16_t(kRise);
        score -= int16_t(steps(kSite.low));
        score = score > none ? score : none;
        sum += Sums(score < all ? score : all);
    }
    int total = 0;
    for (int i = 0; i < kAround; i++) total += sum[i];
    return total;
}

}  // namespace

const float SideTable::kPerUnit = kSteps;

void SideTable::build(const WorldNoise &noise0, const WorldNoise &noise1, int side) {
    const Columns<0> columns0(noise0.level[0].side[side]);
    const Columns<1> columns1(noise1.level[0].side[side]);
    int16_t offset[2];
    for (int s = 0; s < kSums; s++) {
        const float bias = s == 0 ? columns0.bias() + columns1.bias() : columns0.bias() - (kOpenBelow ? 0 : columns1.bias());
        offset[s] = int16_t(int(std::floor((side ? 0 : kOffset[s] * kSteps) - bias + .5f)));    // side A brings the sums' offsets
    }
    for (int x = 0; x < kUnits; x++) {
        const uint16_t *in0[columns0.kCount], *in1[columns1.kCount];
        columns0.row(x, in0), columns1.row(x, in1);
        for (int z = 0; z < kUnits; z += kLanes) {
            const Shorts v0 = columns0.sum(in0, z), v1 = columns1.sum(in1, z);
            const Shorts sums[2] = {v0 + v1 + offset[0], (kOpenBelow ? v0 : v0 - v1) + offset[kSums - 1]};
            for (int s = 0; s < kSums; s++) __builtin_memcpy(&score[s][x][z], &sums[s], sizeof sums[s]);
        }
        for (int s = 0; s < kSums; s++) std::copy_n(score[s][x], kLanes, score[s][x] + kUnits);
    }
    for (int s = 0; s < kSums; s++) {
        most[s] = std::numeric_limits<int16_t>::min();
        for (int x = 0; x < kUnits; x += side ? 1 : kPairStep) {
            if (kSmooth) smooth_row(s, x);
            Shorts top = Shorts{} - int16_t(32767);
            for (int z = 0; z < kUnits; z += kLanes) {
                const Shorts here = simd::load<Shorts>(&pairs()[s][x][z]);
                top = here > top ? here : top;
            }
            row_max[s][x] = largest(top);
            most[s] = std::max(most[s], row_max[s][x]);
        }
    }
}

void SideTable::smooth_row(int s, int x) {
    int16_t row[2 + kUnits + kLanes];                     // the means over x, from two units before the first
    const auto from = [&](int d, int z) { return simd::load<Shorts>(&score[s][(x + d) & (kUnits - 1)][z]); };
    for (int z = 0; z <= kUnits; z += kLanes) {           // the table's repeated entries too
        const Shorts v = mean_of(from(-2, z), from(-1, z), from(0, z), from(1, z), from(2, z));
        __builtin_memcpy(row + 2 + z, &v, sizeof v);
    }
    std::copy_n(row + kUnits, 2, row);
    for (int z = 0; z < kUnits; z += kLanes) {
        const auto at = [&](int d) { return simd::load<Shorts>(row + 2 + z + d); };
        const Shorts v = mean_of(at(-2), at(-1), at(0), at(1), at(2));
        __builtin_memcpy(&mean[s][x][z], &v, sizeof v);
    }
    std::copy_n(mean[s][x], kLanes, mean[s][x] + kUnits);
}

const std::vector<Site> &WorldScan::run(const WorldNoise &noise0, const WorldNoise &noise1) {
    a_.build(noise0, noise1, 0), b_.build(noise0, noise1, 1);
    found_.clear();
    pair_up();
    thin_out();
    return sites_;
}

// For every unit of side A the units of side B that bring what is missing to kSite.place.
void WorldScan::pair_up() {
    constexpr int kPlace = steps(kSite.place), kStep = SideTable::kPairStep;
    constexpr uint32_t kTried = kStep == 2 ? 0x11111111u : 0x55555555u;    // two bits of a mask per unit
    static_assert(kStep <= 2);
    const Meetings &m = kMeetings;
    const auto &pairs_a = a_.pairs(), &pairs_b = b_.pairs();
    for (int x = 0; x < kUnits; x += kStep) {
        int most[kSums], least[kSums];                    // side B's highest score in the rows that x meets; what side A must bring
        bool possible = true;
        for (int s = 0; s < kSums; s++) {
            most[s] = std::numeric_limits<int16_t>::min();
            if (a_.row_max[s][x] + b_.most[s] >= kPlace)
                for (int sx = m.first[x]; sx <= m.last[x]; sx++) most[s] = std::max(most[s], int(b_.row_max[s][m.unit[x][sx]]));
            least[s] = kPlace - most[s];
            possible &= a_.row_max[s][x] >= least[s];
        }
        if (!possible) continue;
        for (int z0 = 0; z0 < kUnits; z0 += kLanes) {
            Shorts good = Shorts{} == 0;
            for (int s = 0; s < kSums; s++) good &= simd::load<Shorts>(&pairs_a[s][x][z0]) >= int16_t(least[s]);
            for (uint32_t left = simd::mask_of(simd::Bytes(good)) & kTried; left; left &= left - 1) {
                const int z = z0 + __builtin_ctz(left) / 2;
                int need[kSums];
                for (int s = 0; s < kSums; s++) need[s] = kPlace - pairs_a[s][x][z];
                const auto reaches = [&](const auto &score_of) {
                    for (int s = 0; s < kSums; s++)
                        if (score_of(s) < need[s]) return false;
                    return true;
                };
                for (int sx = m.first[x]; sx <= m.last[x]; sx++) {
                    const int row = m.unit[x][sx];
                    if (!reaches([&](int s) { return b_.row_max[s][row]; })) continue;
                    Shorts hit{};                         // most rows end here
                    for (int k = 0; k < kUnits; k += kLanes) {
                        Shorts here = simd::load<Shorts>(&m.met[z][k]);
                        for (int s = 0; s < kSums; s++) here &= simd::load<Shorts>(&pairs_b[s][row][k]) >= int16_t(need[s]);
                        hit |= here;
                    }
                    if (!any(hit)) continue;
                    for (int sz = m.first[z]; sz <= m.last[z]; sz++)
                        if (reaches([&](int s) { return pairs_b[s][row][m.unit[z][sz]]; })) look_around(x, z, sx, sz);
                }
            }
        }
    }
}

void WorldScan::look_around(int x, int z, int shift_x, int shift_z) {
    constexpr int kLeast = int(kSite.weight * kRise);
    const int weight = weight_around(a_, b_, x, z, kMeetings.half[x][shift_x], kMeetings.half[z][shift_z]);
    if (weight >= kLeast) found_.push_back({float(weight) / kRise, world_coordinate(x, shift_x), world_coordinate(z, shift_z)});
}

// Three lattice units apart: closer ones would lie in the same zone.
void WorldScan::thin_out() { pick_sites(found_, 3 * kUnit, found_.size(), sites_); }

}  // namespace scan
