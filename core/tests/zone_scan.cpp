// Zone style: the world scan's tables against plain floating-point sums of the blurred lowest octaves (smooth::moments): every
// unit of both sides and random pairs of them, whose score has to be the one that biome::kNoise and kScanRange describe. Then
// every site of the scan has to score biome::kSite.place, as a mean of 5 x 5 units if kSite.smooth. SEED is a world with a known place,
// so there are sites; random worlds come on top. Where the sides meet is checked at the sites: both sides are summed up at the
// very place the game samples there, with no period and no rounding, and that score has to be close to the one at the units
// that the scan takes. The sites also have to lie in the world, best first and apart.
//   test_scan SEED [WORLDS=8]
#include "gate.hpp"
#include "world_scan.hpp"
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace {

constexpr int kUnits = scan::kUnits, kPairs = 100000;
constexpr biome::ScanRange kRange = biome::kScanRange;
const float kSteps = scan::SideTable::kPerUnit;
// Every table entry is rounded to a step, and so is the offset.
constexpr int kEntries = 2 * (biome::kNoise[0].scan_blur.columns + biome::kNoise[1].scan_blur.columns);
const double kTolerance = (0.5 * kEntries + 1) / kSteps;

// The blurred lowest octave of noise n on one side at every unit of the first noise, as [x * kUnits + z].
std::vector<double> blurred(const worldgen::Lattice &p, int n) {
    const biome::Blur blur = biome::kNoise[n].scan_blur;
    const int step = n == 0 ? 1 : smooth::kStep<1>;
    const int ix = int(std::floor(p.origin.x)), iz = int(std::floor(p.origin.z));
    const float fx = float(p.origin.x - ix), fz = float(p.origin.z - iz);
    const int first_x = smooth::first_column(fx, blur.columns), first_z = smooth::first_column(fz, blur.columns);
    std::vector<smooth::Moments> mx, mz;
    for (int d = 0; d < blur.columns; d++) {
        mx.push_back(smooth::moments(fx, first_x + d, blur.falloff));
        mz.push_back(smooth::moments(fz, first_z + d, blur.falloff));
    }
    const auto hash = [&](int i) { return p.permutation[i & 255]; };
    std::vector<double> out(kUnits * kUnits);
    for (int x = 0; x < kUnits; x++)
        for (int z = 0; z < kUnits; z++) {
            double sum = 0;
            for (int dy = 0; dy < 2; dy++)
                for (int c = 0; c < blur.columns; c++)
                    for (int d = 0; d < blur.columns; d++) {
                        const int column = hash(hash(ix + step * x + first_x + c) + p.ground.layer + dy);
                        const auto g = worldgen::gradient(hash(column + iz + step * z + first_z + d));
                        sum += (dy ? p.ground.fade : 1 - p.ground.fade) * (double(mx[c].w1) * mz[d].w0 * g.x
                            + (p.ground.rest - dy) * mx[c].w0 * mz[d].w0 * g.y + double(mx[c].w0) * mz[d].w1 * g.z);
                    }
            out[x * kUnits + z] = sum * worldgen::lowest_weight(biome::kNoise[n].noise);
        }
    return out;
}

// The same at one point anywhere, x and z in lattice units of the first noise.
double blurred_at(const worldgen::Lattice &p, int n, double x, double z) {
    const biome::Blur blur = biome::kNoise[n].scan_blur;
    const int step = n == 0 ? 1 : smooth::kStep<1>;
    const double at_x = p.origin.x + step * x, at_z = p.origin.z + step * z;
    const int ix = int(std::floor(at_x)), iz = int(std::floor(at_z));
    const float fx = float(at_x - ix), fz = float(at_z - iz);
    const int first_x = smooth::first_column(fx, blur.columns), first_z = smooth::first_column(fz, blur.columns);
    const auto hash = [&](int i) { return p.permutation[i & 255]; };
    double sum = 0;
    for (int c = 0; c < blur.columns; c++) {
        const smooth::Moments mx = smooth::moments(fx, first_x + c, blur.falloff);
        for (int d = 0; d < blur.columns; d++) {
            const smooth::Moments mz = smooth::moments(fz, first_z + d, blur.falloff);
            for (int dy = 0; dy < 2; dy++) {
                const int column = hash(hash(ix + first_x + c) + p.ground.layer + dy);
                const auto g = worldgen::gradient(hash(column + iz + first_z + d));
                sum += (dy ? p.ground.fade : 1 - p.ground.fade) *
                       (double(mx.w1) * mz.w0 * g.x + (p.ground.rest - dy) * mx.w0 * mz.w0 * g.y +
                        double(mx.w0) * mz.w1 * g.z);
            }
        }
    }
    return sum * worldgen::lowest_weight(biome::kNoise[n].noise);
}

// How much a unit counts in the mean over 5.
constexpr double share_of(int i) { return i == 0 || i == 4 ? .125 : .25; }

// The sums of the two noises that the score of a pair of sides comes from.
struct Values { double first, second; };

// What the tables hold: the sum s of one side, or of a pair. Side A brings the offsets.
double sum_of(const Values &v, int s, bool offset) {
    if (kRange.weight == 0) return biome::kNoise[0].weight * v.first + biome::kNoise[1].weight * v.second;
    const double first = biome::kNoise[0].weight * v.first;
    if (s == 0) return first - kRange.weight * (v.second - (offset ? kRange.high : 0));
    if (kRange.low <= -biome::kOpen) return first;
    return first - kRange.weight * ((offset ? kRange.low : 0) - v.second);
}

// The score of a place, as settings.hpp describes it.
double score_of(const Values &v) {
    if (kRange.weight == 0) return sum_of(v, 0, true);
    const double below = kRange.low <= -biome::kOpen ? 0 : kRange.low - v.second;
    return biome::kNoise[0].weight * v.first - kRange.weight * std::max({0., v.second - kRange.high, below});
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) return fprintf(stderr, "usage: %s SEED [WORLDS]\n", argv[0]), 2;
    const uint64_t known = uint64_t(strtoll(argv[1], nullptr, 10));
    const int worlds = argc > 2 ? atoi(argv[2]) : 8;
    constexpr int kSums = kRange.weight != 0 ? 2 : 1;
    worldgen::Random random(20261223);
    auto table = std::make_unique<scan::SideTable[]>(2);
    auto world_scan = std::make_unique<scan::WorldScan>();
    double side_error = 0, pair_error = 0, score_error = 0, mean_error = 0;    // the last one in steps
    double meeting_error = 0, meeting_share = 0;          // the share: of what is allowed in that world
    long wrong = 0, sites = 0, weak = 0, misplaced = 0;
    for (int w = 0; w < worlds; w++) {
        const worldgen::World world(w == 0 ? known : random.next());
        const auto noise0 = world.low_octaves(biome::kNoise[0].noise, 1);
        const auto noise1 = world.low_octaves(biome::kNoise[1].noise, 1);
        std::vector<double> first[2], second[2];
        for (int side = 0; side < 2; side++) {
            scan::SideTable &t = table[side];
            t.build(noise0, noise1, side);
            first[side] = blurred(noise0.level[0].side[side], 0), second[side] = blurred(noise1.level[0].side[side], 1);
            const auto &pairs = t.pairs();
            const int pair_step = side ? 1 : t.kPairStep;
            for (int s = 0; s < kSums; s++) {
                int most = -32768;
                for (int x = 0; x < kUnits; x++) {
                    int row_max = -32768;
                    for (int z = 0; z < kUnits; z++) {
                        const Values v{first[side][x * kUnits + z], second[side][x * kUnits + z]};
                        side_error = std::max(side_error, std::fabs(t.score[s][x][z] / double(kSteps) - sum_of(v, s, side == 0)));
                        if (x % pair_step == 0) row_max = std::max<int>(row_max, pairs[s][x][z]);
                        if (t.kSmooth && x % pair_step == 0) {
                            double mean = 0;
                            for (int d = 0; d < 25; d++)
                                mean += share_of(d / 5) * share_of(d % 5) * t.score[s][(x + d / 5 - 2) & (kUnits - 1)][(z + d % 5 - 2) & (kUnits - 1)];
                            mean_error = std::max(mean_error, std::fabs(pairs[s][x][z] - mean));
                        }
                    }
                    for (int z = 0; z < scan::kLanes; z++) wrong += t.score[s][x][kUnits + z] != t.score[s][x][z];
                    if (x % pair_step) continue;
                    for (int z = 0; z < scan::kLanes; z++) wrong += pairs[s][x][kUnits + z] != pairs[s][x][z];
                    wrong += t.row_max[s][x] != row_max;
                    most = std::max(most, row_max);
                }
                wrong += t.most[s] != most;
            }
        }
        const auto score = [&](int a, int b) {            // of a unit of side A meeting one of side B, from the tables
            int least = 1 << 20;
            for (int s = 0; s < kSums; s++)
                least = std::min(least, table[0].score[s][a / kUnits][a % kUnits] + table[1].score[s][b / kUnits][b % kUnits]);
            return least / double(kSteps);
        };
        const auto values = [&](int a, int b) { return Values{first[0][a] + first[1][b], second[0][a] + second[1][b]}; };
        for (int i = 0; i < kPairs; i++) {
            const int a = int(random.bounded(kUnits * kUnits)), b = int(random.bounded(kUnits * kUnits));
            const Values v = values(a, b);
            for (int s = 0; s < kSums; s++) {
                const int sum = table[0].score[s][a / kUnits][a % kUnits] + table[1].score[s][b / kUnits][b % kUnits];
                pair_error = std::max(pair_error, std::fabs(sum / double(kSteps) - sum_of(v, s, true)));
            }
            score_error = std::max(score_error, std::fabs(score(a, b) - score_of(v)));
        }
        // Side B is taken up to 3/4 of a unit beside the place, along x and along z. The score changes by no more over that than
        // where the table of side B, or that of its means, is steepest.
        int steepest_x = 0, steepest_z = 0;
        for (int s = 0; s < kSums; s++)
            for (int x = 0; x < kUnits; x++)
                for (int z = 0; z < kUnits; z++) {
                    const auto &b = table[1].pairs()[s];
                    steepest_x = std::max(steepest_x, std::abs(b[(x + 1) & (kUnits - 1)][z] - b[x][z]));
                    steepest_z = std::max(steepest_z, std::abs(b[x][(z + 1) & (kUnits - 1)] - b[x][z]));
                }
        const double meeting_tolerance = .75 * (steepest_x + steepest_z) / kSteps + 2 * kTolerance;
        // A site's place is a unit of side A; side B is there at its nearest half unit, rounded up to a whole one.
        const std::vector<scan::Site> &found = world_scan->run(noise0, noise1);
        for (size_t i = 0; i < found.size(); i++) {
            const scan::Site &site = found[i];
            misplaced += std::max(std::abs(site.x), std::abs(site.z)) > worldgen::kBorder || (i && found[i - 1].score < site.score);
            for (size_t j = 0; j < i; j++)
                misplaced += std::max(std::abs(site.x - found[j].x), std::abs(site.z - found[j].z)) < 3 * 2 * scan::kCell;

            const auto unit_a = [](int q) { return q / (2 * scan::kCell) & (kUnits - 1); };
            const auto unit_b = [](int q) { return (int(std::floor(q * worldgen::kSideB / scan::kCell + .5)) + 1) >> 1 & (kUnits - 1); };
            const int a = unit_a(site.x) * kUnits + unit_a(site.z), b = unit_b(site.x) * kUnits + unit_b(site.z);
            double score = score_of(values(a, b));
            if (biome::kSite.smooth) {                    // the tables hold each side's means
                int least = 1 << 20;
                for (int s = 0; s < kSums; s++)
                    least = std::min(least, table[0].pairs()[s][a / kUnits][a % kUnits] + table[1].pairs()[s][b / kUnits][b % kUnits]);
                score = least / double(kSteps);
            }
            sites++, weak += score < biome::kSite.place - 2 * kTolerance;
            // The same score from the places that the game samples for this site.
            const double x = site.x / (2. * scan::kCell), z = site.z / (2. * scan::kCell);
            const auto there = [&](int dx, int dz) {
                Values v{0, 0};
                for (int side = 0; side < 2; side++) {
                    const double scale = side ? worldgen::kSideB : 1;
                    v.first += blurred_at(noise0.level[0].side[side], 0, x * scale + dx, z * scale + dz);
                    v.second += blurred_at(noise1.level[0].side[side], 1, x * scale + dx, z * scale + dz);
                }
                return v;
            };
            double direct = score_of(there(0, 0));
            if (biome::kSite.smooth) {
                direct = 1e9;
                for (int s = 0; s < kSums; s++) {
                    double mean = 0;
                    for (int d = 0; d < 25; d++) mean += share_of(d / 5) * share_of(d % 5) * sum_of(there(d / 5 - 2, d % 5 - 2), s, true);
                    direct = std::min(direct, mean);
                }
            }
            meeting_error = std::max(meeting_error, std::fabs(direct - score));
            meeting_share = std::max(meeting_share, std::fabs(direct - score) / meeting_tolerance);
        }
    }
    constexpr double kMeanTolerance = 5;                  // steps: each halving rounds down
    const bool accurate = mean_error <= kMeanTolerance && side_error <= kTolerance && pair_error <= 2 * kTolerance && score_error <= 2 * kTolerance &&
                          meeting_share <= 1;
    printf("%d worlds, %s, %d sums, second noise every %d units: off by at most %.5f per side, %.5f per pair's sum, %.5f per score, %.1f steps per mean "
           "(a step is %.5f)%s; %ld wrong maxima or copies; %ld sites, %ld below the place score, "
           "%.3f off at most where the sides meet (%.2f of what is allowed), %ld misplaced\n", worlds, biome::kName, kSums,
           smooth::kStep<1>, side_error, pair_error, score_error, mean_error, 1 / double(kSteps), accurate ? "" : ", too much", wrong, sites, weak, meeting_error, meeting_share, misplaced);
    return !accurate || wrong || !sites || weak || misplaced;
}
