// The place scan. On the processor: its fast first pass and its shares against plain loops over the side tables, in one world.
// Both use the same side tables, so a fault in those would not show here; the window's weights are looked at by themselves.
// Then graphics cards against the processor: same worlds, same places, same shares, same looks.
//   compare_gpu [WORLDS=3] [FIRST=0] [MIN_SHARE of biome.hpp]
#include "card_scan.hpp"
#include "gate.hpp"
#include "system.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace places {

struct PlaceScanTest {
    static constexpr int kRows = 100, kShifts = 40;       // rows of tiles for the first pass: kRows in each of kShifts periods of side A
    static constexpr int kShares = 60;                    // tiles of each kind whose shares are compared

    const RuleTable &rule = rule_table();
    const Calibration &first_pass = calibration();
    PlaceScan scan;
    SideTable side[kMeans][2];                            // the reference's own, means as entries
    size_t combinations = 0, tiles = 0, passing = 0, at_seam = 0, shares = 0, wrong = 0;

    explicit PlaceScanTest(worldgen::World &world) {
        const auto never = [] { return false; };
        scan.prepare(world, never);
        build_tables(world, first_pass, never, side);
    }

    static int64_t centre_of_b(int64_t centre) { return rounded(side_b_phase(centre * kCentreStep), kCentreShift); }

    int entry(int mean, int s, int64_t x, int64_t z) const {    // of side A or B at a centre
        const int m = side[mean][s].means_side;
        if (s) x = centre_of_b(x), z = centre_of_b(z);
        return side[mean][s].means[size_t(z & (m - 1)) * m + (x & (m - 1))];
    }

    bool centre_passes(int64_t x, int64_t z) const {      // in centres
        uint32_t levels = 0;
        for (int n = 0; n < kMeans; n++) {
            if (!rule.needs(noise_of(n))) continue;
            levels |= uint32_t(std::clamp((entry(n, 0, x, z) + entry(n, 1, x, z)) / kLevelSteps, 0, kLevels - 1)) << level_shift(n);
        }
        return first_pass.passes(levels);
    }

    // The first pass also rules tiles out by bounds of each side's entries: those of all centres of a tile must lie within them.
    void compare_bounds(int t, int first_tile, int tile_z) {
        for (int n = 0; n < kMeans; n++) {
            if (!rule.needs(noise_of(n))) continue;
            const int m = side[n][0].means_side;
            const int64_t x = int64_t(first_tile + t) * kTileCentres, z = int64_t(tile_z) * kTileCentres;
            const size_t row[2] = {size_t(tile_z & (m / kTileCentres - 1)), size_t(centre_of_b(z) & (m - 1))};
            for (int s = 0; s < 2; s++) {
                const size_t tile = row[s] * kPeriodTiles + t;
                for (int i = 0; i < kTileCentres * kTileCentres; i++) {
                    const int value = entry(n, s, x + i % kTileCentres, z + i / kTileCentres);
                    wrong += value < scan.tiles_[n][s].low[tile] || value > scan.tiles_[n][s].high[tile];
                }
            }
        }
    }

    // Whether side B's centres of a tile are not four entries in a row of some table: one is left out, or the table starts again.
    bool seam(int tile_x) const {
        const int64_t x = int64_t(tile_x) * kTileCentres, first = centre_of_b(x), last = centre_of_b(x + kTileCentres - 1);
        if (last - first != kTileCentres - 1) return true;
        for (int n = 0; n < kNoises; n++)
            if (rule.needs(n) && (first & (side[n][0].means_side - 1)) > (last & (side[n][0].means_side - 1))) return true;
        return false;
    }

    // The point i of a window row or column that starts at point `first`: its index in the table of side A or B.
    template <int Spacing> static uint32_t index(int s, int first, int i, int shift) {
        if (!s) return uint32_t(first + i * Spacing) >> shift;
        const uint32_t phase = side_b_phase(int64_t(first) * kPoint) + uint32_t(i) * kPhaseStep<Spacing>;
        return rounded(phase, kPointShift + shift);
    }

    // What a point counts, by the cell number of the noises except that of kSoft, and the value of that one.
    double count(int cell, int value) const {
        if constexpr (kSoftNoise < 0) return rule.cell[cell] == worldgen::Cell::Counted;
        else {
            const double middle = ((value >> 4) * 16 + 8) / double(kValueScale);    // the scan takes values in steps of 16
            double chance = 0, below = 0;
            for (int l = 0; l <= kBounds[kSoftNoise]; l++) {
                const double above = l == kBounds[kSoftNoise] ? 1
                    : .5 * std::erfc((middle - kBound[kSoftNoise][l]) / biome::kSoft.spread / std::sqrt(2.));
                if (rule.cell[cell + l * kStride[kSoftNoise]] == worldgen::Cell::Counted) chance += above - below;
                below = above;
            }
            return std::round(255 * chance);
        }
    }

    // The largest share of the tile's centres, from every Spacing-th point; the first one if several are equal.
    template <int Spacing> Place best_centre(int x, int z) const {
        const auto &weights = kWindowWeights<Spacing>;
        const int first_x = x / kPoint - kRadius, first_z = z / kPoint - kRadius, window = int(weights.size());
        Place best{-1, {}};
        for (int d = 0; d < kTileCentres; d++)
            for (int c = 0; c < kTileCentres; c++) {
                int32_t share = 0;
                for (int k = 0; k < window; k++) {
                    int32_t across = 0;
                    for (int i = 0; i < window; i++) {
                        int cell = 0, soft = 0;
                        for (int n = 0; n < kNoises; n++) {
                            if (!rule.needs(n)) continue;
                            const int shift = point_shift(n), m = side[n][0].points_side;
                            int value = 0;
                            for (int s = 0; s < 2; s++) {
                                const uint32_t column = index<Spacing>(s, first_x, c * kCentre / Spacing + i, shift);
                                const uint32_t row = index<Spacing>(s, first_z, d * kCentre / Spacing + k, shift);
                                value += side[n][s].points[size_t(row & (m - 1)) * m + (column & (m - 1))];
                            }
                            if (is_soft(n)) soft = std::clamp(value, -32768, 32767);
                            else cell += kCellParts(n, value);
                        }
                        across += weights[i] * int32_t(count(cell, soft));
                    }
                    share += weights[k] * (across >> kPointBits);
                }
                if (share > best.share) best = {share, {x + c * kCentreStep, z + d * kCentreStep}};
            }
        return best;
    }

    static bool same(const Place &a, const Place &b) { return a.share == b.share && a.at.x == b.at.x && a.at.z == b.at.z; }

    // Whether a look at every Spacing-th point and the finer ones let the tile through at this cut.
    template <int Spacing> bool looks_pass(int x, int z, int32_t cut) const {
        if (best_centre<Spacing>(x, z).share < cut - kLookError<Spacing>) return false;
        if constexpr (Spacing > 1) return looks_pass<Spacing / 2>(x, z, cut);
        else return true;
    }

    template <int Spacing> void compare_share(int x, int z) {
        shares++;
        wrong += !same(scan.look(x, z, Spacing), best_centre<Spacing>(x, z));
        if constexpr (Spacing > 1) compare_share<Spacing / 2>(x, z);
    }

    // The shares of a tile, and what the looks find with the cut at the tile's share and just above it.
    void compare_shares(int tile_x, int tile_z) {
        const int x = tile_x * kTile, z = tile_z * kTile;
        compare_share<kFirstLook>(x, z);
        const Place best = best_centre<1>(x, z);
        for (const int32_t cut : {best.share, best.share + 1}) {
            scan.found_.clear();
            scan.take_tile(x, z, cut);
            const bool expected = looks_pass<kFirstLook>(x, z, cut);
            wrong += scan.found_.size() != size_t(expected) || (expected && !same(scan.found_[0], best));
        }
    }

    // The first pass rules tiles out by the levels' scores: those of every combination in `good` must reach min_score.
    void compare_scores() {
        for (uint32_t levels = 0; levels < 1u << (kLevelBits * kMeans); levels++) {
            if (!first_pass.passes(levels)) continue;
            int sum = 0;
            for (int n = 0; n < kMeans; n++)
                if (rule.needs(noise_of(n))) sum += first_pass.score[n][levels >> level_shift(n) & (kLevels - 1)];
            combinations++, wrong += sum < first_pass.min_score;
        }
    }

    // They must add up to 2^15 and fall evenly to both sides; those of the looks must reach from one edge of the window to the other.
    // The middle one takes what rounding leaves, so it can be a little smaller than its neighbours.
    template <int Spacing> void check_weights() {
        const auto &weights = kWindowWeights<Spacing>;
        const int last = int(weights.size()) - 1;
        int sum = 0;
        for (int i = 0; i <= last; i++) {
            sum += weights[i];
            wrong += weights[i] != weights[last - i] || (i > 0 && i < last / 2 && weights[i] < weights[i - 1]);
        }
        wrong += sum != 1 << 15 || (Spacing <= kFirstLook && last * Spacing != 2 * kRadius);
        if constexpr (Spacing > 1) check_weights<Spacing / 2>();
    }

    // The periods of side A must hold every tile of the world once.
    void check_shifts() {
        int next = -kEndTile;
        for (int shift = -PlaceScan::kEndShift; shift < PlaceScan::kEndShift; shift++) {
            const auto [first, end] = PlaceScan::tiles_of_shift(shift * kPeriodTiles);
            if (first >= end) continue;
            wrong += shift * kPeriodTiles + first != next;
            next = shift * kPeriodTiles + end;
        }
        wrong += next != kEndTile;
    }

    void run() {
        check_weights<std::max(2, kFirstLook)>();         // the means of smooth noises take every second point in any case
        check_shifts();
        compare_scores();
        std::mt19937 random(1);
        const auto between = [&](int low, int high) { return std::uniform_int_distribution<int>(low, high)(random); };
        constexpr int kEndShift = PlaceScan::kEndShift;
        std::vector<std::pair<int, int>> let_through, kept_out;
        for (int s = 0; s < kShifts; s++) {
            const int first_tile = (s == 0 ? -kEndShift : s == 1 ? kEndShift - 1 : between(-kEndShift, kEndShift - 1)) * kPeriodTiles;
            scan.place_shift(first_tile);
            for (int r = 0; r < kRows; r++) {
                const int tile_z = between(-kEndTile, kEndTile - 1);
                bool passed[kPeriodTiles];
                scan.test_row(tile_z, passed);
                for (int t = 0; t < kPeriodTiles; t++) {
                    bool expected = false;
                    for (int i = 0; i < kTileCentres * kTileCentres && !expected; i++)
                        expected = centre_passes(int64_t(first_tile + t) * kTileCentres + i % kTileCentres,
                                                 int64_t(tile_z) * kTileCentres + i / kTileCentres);
                    tiles++, wrong += passed[t] != expected;
                    compare_bounds(t, first_tile, tile_z);
                    if (expected) passing++, at_seam += seam(first_tile + t), let_through.push_back({first_tile + t, tile_z});
                    else if (t == r) kept_out.push_back({first_tile + t, tile_z});
                }
            }
        }
        for (const auto &some : {let_through, kept_out})          // spread evenly over each list
            for (size_t i = 0, n = std::min<size_t>(kShares, some.size()); i < n; i++) {
                const auto [tile_x, tile_z] = some[i * some.size() / n];
                compare_shares(tile_x, tile_z);
            }
        // Tiles whose points go over the end of a table's row: side A's rows start again after every period of each noise.
        for (int n = 0; n < kNoises; n++)
            if (rule.needs(n)) compare_shares(period_of(n) / kTile - 1, between(-kEndTile, kEndTile - 1));
    }
};

}  // namespace places

using Clock = std::chrono::steady_clock;
static double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

int main(int argc, char **argv) {
    const size_t worlds = argc > 1 ? strtoul(argv[1], nullptr, 10) : 3, first = argc > 2 ? strtoul(argv[2], nullptr, 10) : 0;
    const double min_share = argc > 3 ? atof(argv[3]) : double(biome::kMinShare);
    const auto never = [] { return false; };
    if (!worlds) {
        fprintf(stderr, "compare_gpu [WORLDS=3] [FIRST=0] [MIN_SHARE]: at least one world\n");
        return 2;
    }
    places::calibration();                                // not part of the times below; ends the program if hardly any world passes
    const std::vector<uint64_t> seeds = gate::first_worlds(0, UINT64_MAX / 2, first + worlds, usable_threads());

    worldgen::World checked(seeds[first]);
    places::PlaceScanTest test(checked);
    test.run();
    printf("processor against plain loops: %zu good combinations, %zu tiles, %zu pass (%zu of them at a seam), %zu shares: %zu wrong\n",
           test.combinations, test.tiles, test.passing, test.at_seam, test.shares, test.wrong);
    if (test.wrong) return 1;

    struct Expected { std::vector<places::Place> places; places::ScanCounts counts; };
    std::vector<Expected> expected;
    auto began = Clock::now();
    for (size_t w = 0; w < worlds; w++) {
        worldgen::World world(seeds[first + w]);
        places::PlaceScan scan;
        const auto &places = scan.run(world, min_share, never);
        expected.push_back({places, scan.counts});
        printf("world %lld: %zu places, looks %llu %llu %llu\n", static_cast<long long>(seeds[first + w]),
               places.size(), static_cast<unsigned long long>(scan.counts.looks[2]),
               static_cast<unsigned long long>(scan.counts.looks[1]), static_cast<unsigned long long>(scan.counts.looks[0]));
    }
    printf("processor: %.2f s per world\n", seconds_since(began) / double(worlds));
    int failures = 0, cards = 0;
    for (auto open : {places::open_cuda_scan, places::open_opencl_scan}) {
        const auto card = open(-1, &places::calibration());
        if (!card) continue;
        cards++;
        size_t wrong = 0, found = 0;
        began = Clock::now();
        for (size_t w = 0; w < worlds; w++) {
            worldgen::World world(seeds[first + w]);
            places::PlaceScan scan(card.get());
            const auto &places = scan.run(world, min_share, never);
            found += places.size();
            const Expected &e = expected[w];
            bool same = places.size() == e.places.size() && std::ranges::equal(scan.counts.looks, e.counts.looks);
            for (size_t i = 0; same && i < places.size(); i++)
                same = places[i].share == e.places[i].share && places[i].at.x == e.places[i].at.x && places[i].at.z == e.places[i].at.z;
            wrong += !same;
        }
        printf("%s: %zu places, %zu of %zu worlds differ, %.2f s per world: %s\n", card->name().c_str(), found, wrong, worlds,
               seconds_since(began) / double(worlds), wrong ? "FAILED" : found ? "ok" : "ok, but no place to compare");
        failures += wrong > 0;
    }
    if (!cards && !places::broken_cards) printf("no graphics card to compare with\n");
    return failures || places::broken_cards;
}
