// world_score() for the biomes whose worlds graphics cards gate as well: the same sums, see pair_score.hpp.
#include "pair_score.hpp"
#include "world_score.hpp"
#include <optional>

namespace gate {

namespace {

using biome::kWorldScore, biome::WorldTerm;

// Weight of corner column d for a point at fraction f of a lattice cell: the window applied to the fade curve (w0) and to the
// fade curve times the distance (w1).
struct Moments { float w0, w1; };
Moments moments(float f, int d) {
    float total = 0, w0 = 0, w1 = 0;
    for (int a = -7; a <= 7; a++) {
        const float t = f + .5f * float(a) - float(d), distance = std::fabs(t);
        const float k = std::exp(-kFalloff * float(a * a)), p = distance >= 1 ? 0 : k * (1 - worldgen::fade(distance));
        total += k;
        w0 += p;
        w1 += p * t;
    }
    return {w0 / total, w1 / total};
}
int first_column(float f) { return (f < .5f ? 0 : 1) - kColumns / 2; }

// The window means of one side of a term's octave.
class Side {
public:
    Side(Fork world, const WorldTerm &t, int side) {
        const OctaveName name = name_of(t);
        Random sides = sides_of(world, name.noise);
        if (side) sides.next(), sides.next();
        const uint64_t a = sides.next(), b = sides.next();
        worldgen::Lattice p;
        p.build(Random(a ^ name.octave.a, b ^ name.octave.b));
        for (int i = 0; i < 256; i++)
            for (int dy = 0; dy < 2; dy++) column_[dy][i] = worldgen::column_start(p.permutation, i, p.ground.layer + dy);

        const int ix = int(p.origin.x), iz = int(p.origin.z);
        const float fx = float(p.origin.x - ix), fz = float(p.origin.z - iz);
        const float fy = float(p.ground.rest), vy = float(p.ground.fade);
        const int first_x = first_column(fx), first_z = first_column(fz);
        float along_z[3][256] = {}, reach_z = 0;          // the hash sequence folded with the weights along z, per gradient axis
        for (int d = 0; d < kColumns; d++) {
            const Moments m = moments(fz, first_z + d);
            reach_z += std::fabs(m.w1);
            for (int k = 0; k < 256; k++) {
                const auto g = worldgen::gradient(p.permutation[(k + iz + first_z + d) & 255]);
                along_z[0][k] += m.w0 * float(g.x);
                along_z[1][k] += m.w0 * float(g.y);
                along_z[2][k] += m.w1 * float(g.z);
            }
        }
        x0_ = ix + first_x;
        for (int i = 0; i < 2 * kColumns; i++) {
            const int dy = i / kColumns;
            const Moments m = moments(fx, first_x + i % kColumns);
            const float w = octave_weight(t) * (dy ? vy : 1 - vy);
            const float cx = w * m.w1, cy = w * (fy - float(dy)) * m.w0, cz = w * m.w0;
            const float bias = std::fabs(cx) + std::fabs(cy) + std::fabs(cz) * reach_z + 1e-6f;    // makes every entry >= 0
            bias_ += bias;
            uint16_t entry[256];
            for (int k = 0; k < 256; k++)
                entry[k] = uint16_t((cx * along_z[0][k] + cy * along_z[1][k] + cz * along_z[2][k] + bias) * kScale + .5f);
            for (int k = 0; k < 512; k++) table_[i][k % 4][k / 4] = entry[k % 256];
        }
    }

    using Histogram = std::array<float, kBins>;
    Histogram histogram(bool look) const {
        std::array<uint32_t, kBins> count{};
        for (int x = 0; x < 256; x += look ? 2 : 1)
            for (int r = look ? x % 4 : 0; r < (look ? x % 4 + 1 : 4); r++) {
                const uint16_t *in[2 * kColumns];         // the points z = 4 j + r
                for (int i = 0; i < 2 * kColumns; i++) {
                    const int k = column_[i / kColumns][(x + x0_ + i % kColumns) & 255] + r;
                    in[i] = table_[i][k % 4] + k % 256 / 4;
                }
                uint16_t line[64];
                for (int j = 0; j < 64; j++) {
                    unsigned sum = 0;
#pragma GCC unroll 14
                    for (int i = 0; i < 2 * kColumns; i++) sum += in[i][j];
                    line[j] = uint16_t(sum);
                }
                int bin[64];
                for (int j = 0; j < 64; j++) bin[j] = std::clamp(int((float(line[j]) / kScale - bias_ + 1) * (kBins / 2)), 0, kBins - 1);
                for (const int b : bin) count[b]++;
            }
        Histogram out;
        for (int i = 0; i < kBins; i++) out[i] = float(count[i]);
        return out;
    }

private:
    uint8_t column_[2][256];                              // [dy]
    uint16_t table_[2 * kColumns][4][128];                // [column][k % 4][k / 4], with a second period: no wrap
    int x0_;
    float bias_ = 0;
};

// Sum of exp(exponent - highest) over all pairs.
float sum_of_pairs(const Side::Histogram &a, const Side::Histogram &b, const std::array<float, 2 * kBins> &of_sum) {
    float with_a[kBins] = {}, sum = 0;
    for (int i = 0; i < kBins; i++) {
        if (a[i] == 0) continue;
        for (int j = 0; j < kBins; j++) with_a[j] += a[i] * of_sum[i + j];
    }
    for (int j = 0; j < kBins; j++) sum += b[j] * with_a[j];
    return sum;
}

}  // namespace

float world_score(Fork world, float least) {
    static const auto of_sum = [] {
        std::array<std::array<float, 2 * kBins>, kTerms> out;
        for (int t = 0; t < kTerms; t++)
            for (int i = 0; i < 2 * kBins; i++) out[t][i] = std::exp(exponent(kWorldScore[t], i) - highest_exponent(kWorldScore[t]));
        return out;
    }();
    std::optional<Side> sides[kTerms][2];
    float score = 0;
    for (const PairStage &stage : kPairStages) {
        const WorldTerm &t = kWorldScore[stage.term];
        auto &[a, b] = sides[stage.term];
        if (!a) a.emplace(world, t, 0), b.emplace(world, t, 1);
        const float sum = sum_of_pairs(a->histogram(stage.look), b->histogram(stage.look), of_sum[stage.term]);
        score = (stage.term ? score : 0) + t.weight * (std::log(sum + 1e-30f) + log_offset(t, stage.points()));
        if (score < least - stage.gain) return -std::numeric_limits<float>::infinity();
    }
    return score;
}

}  // namespace gate
