#include "zones.hpp"
#include "share.hpp"

namespace zones {

namespace {

using biome::kAxis, biome::kMinShare, biome::kShare, simd::Floats, simd::Ints;

// Highest share that is still possible once the first noise, or the second one too, is known.
struct Best {
    float first[kAxis[0].bins] = {}, second[kAxis[0].bins][kAxis[1].bins] = {};
    constexpr Best() {
        for (int i = 0; i < kAxis[0].bins; i++)
            for (int j = 0; j < kAxis[1].bins; j++) {
                for (float share : kShare[i][j]) second[i][j] = std::max(second[i][j], share);
                first[i] = std::max(first[i], second[i][j]);
            }
    }
};
constexpr Best kBest;

// Bins of eight values on an axis.
template <int Axis> Ints bins(Floats value) {
    constexpr biome::ShareAxis axis = kAxis[Axis];
    if (axis.absolute) value = simd::magnitude(value);
    const Ints bin = __builtin_convertvector((value - axis.low) / axis.width, Ints);    // rounds up below 0, which is bin 0 anyway
    const Ints low = bin < 0 ? Ints{} : bin, last = Ints{} + (axis.bins - 1);
    return low > last ? last : low;
}

// Values of the first noise outside this range leave every point below kMinShare.
struct Range {
    float low = -biome::kOpen, high = biome::kOpen;
    constexpr Range() {
        if (kAxis[0].absolute) return;
        int first = 0, last = kAxis[0].bins - 1;
        while (first < last && kBest.first[first] < kMinShare) first++;
        while (first < last && kBest.first[last] < kMinShare) last--;
        if (first > 0) low = kAxis[0].low + float(first) * kAxis[0].width;
        if (last < kAxis[0].bins - 1) high = kAxis[0].low + float(last + 1) * kAxis[0].width;
    }
};
constexpr Range kRange;

struct LowOctaves {
    AxisNoise<0> noise0;
    AxisNoise<1> noise1;
    AxisNoise<2> noise2;
};

// The points where the biome's share is at least kMinShare. Keeps the shares.
template <class Shares> struct LikelyCells {
    const LowOctaves &low;
    std::vector<Shares> &shares;

    TileMasks rough_tile(int x, int z, int step) const {
        Shares &out = shares.emplace_back();              // zeros
        Floats value0[8] = {}, value1[8] = {}, value2[8] = {};
        unsigned rows = 255;                              // with points that can still reach kMinShare
        const auto keep = [&](auto &&possible) {
            for (unsigned left = rows; left; left &= left - 1) {
                const int j = __builtin_ctz(left);
                if (!simd::mask_of(possible(j))) rows &= ~(1u << j);
            }
            return rows != 0;
        };
        for (int k = 0; k < low.noise0.kParts; k++) {
            low.noise0.add_tile(k, x, z, step, rows, value0);
            const float rest = low.noise0.rest(k + 1) + worldgen::kSafeMargin;
            if (!keep([&](int j) { return (value0[j] >= kRange.low - rest) & (value0[j] <= kRange.high + rest); })) return {};
        }
        for (int k = 0; k < low.noise1.kParts; k++) low.noise1.add_tile(k, x, z, step, rows, value1);
        Ints cell[8];
        const auto pair_possible = [&](int j) {
            cell[j] = bins<0>(value0[j]) * kAxis[1].bins + bins<1>(value1[j]);
            return simd::gather(kBest.second[0], cell[j]) >= kMinShare;
        };
        if (!keep(pair_possible)) return {};
        if (kAxis[2].bins > 1)
            for (int k = 0; k < low.noise2.kParts; k++) low.noise2.add_tile(k, x, z, step, rows, value2);
        TileMasks masks{};
        for (; rows; rows &= rows - 1) {
            const int j = __builtin_ctz(rows);
            const Floats share = simd::gather(kShare[0][0], cell[j] * kAxis[2].bins + bins<2>(value2[j]));
            const Ints likely = share >= kMinShare;
            const Floats kept = likely ? share : Floats{};
            __builtin_memcpy(&out[size_t(8 * j)], &kept, sizeof kept);
            masks.counted |= uint64_t(simd::mask_of(likely)) << 8 * j;
        }
        return masks;
    }
};

}  // namespace

void rank_by_window(Zone &zone, int reach) {
    constexpr int kStep = biome::kZoneStep;
    const auto [left, right] = std::minmax_element(zone.points.begin(), zone.points.end(), [](auto &a, auto &b) { return a.at.x < b.at.x; });
    const auto [low, high] = std::minmax_element(zone.points.begin(), zone.points.end(), [](auto &a, auto &b) { return a.at.z < b.at.z; });
    const int x0 = left->at.x, z0 = low->at.z, columns = (right->at.x - x0) / kStep + 1, rows = (high->at.z - z0) / kStep + 1;
    // sums[(columns + 1) * j + i]: the shares of all points in the first j rows and i columns.
    std::vector<float> sums(size_t(columns + 1) * (rows + 1));
    for (const LikelyPoint &p : zone.points) sums[size_t(columns + 1) * ((p.at.z - z0) / kStep + 1) + (p.at.x - x0) / kStep + 1] = p.share;
    for (int j = 1; j <= rows; j++) {
        float row = 0;
        for (int i = 1; i <= columns; i++) {
            float &sum = sums[size_t(columns + 1) * j + i];
            row += sum;
            sum = row + (&sum)[-(columns + 1)];
        }
    }
    const int around = reach / kStep;
    for (LikelyPoint &p : zone.points) {
        const int i = (p.at.x - x0) / kStep, j = (p.at.z - z0) / kStep;
        const int i0 = std::max(0, i - around), i1 = std::min(columns, i + around + 1);
        const float *upper = &sums[size_t(columns + 1) * std::max(0, j - around)], *lower = &sums[size_t(columns + 1) * std::min(rows, j + around + 1)];
        p.rank = (lower[i1] - lower[i0] - upper[i1] + upper[i0]) * float(kStep) * kStep * 16;
    }
}

std::vector<Zone> &ZoneFinder::run(const worldgen::World &world, const worldgen::WorldNoise &noise0,
                                   const worldgen::WorldNoise &noise1,
                                   const std::vector<scan::Site> &sites, double min_blocks) {
    // Quarts that a fill goes from its start; the points looked at around a site, each way; what a coarse fill has to reach
    // of min_blocks.
    constexpr int kReach = 32000, kLooks = 3;
    constexpr double kCoarseShare = .8;
    static_assert(scan::kCell % kCoarse == 0 && kCoarse % biome::kZoneStep == 0, "sites and both lattices have to line up");

    const LowOctaves low{AxisNoise<0>(noise0), AxisNoise<1>(noise1),
                         AxisNoise<2>(world.low_octaves(kAxis[2].noise, kAxis[2].octaves))};
    coarse_.clear(), fine_.clear(), zones_.clear();
    const LikelyCells<Shares> coarse{low, coarse_.shares}, fine{low, fine_.shares};
    // Expected area of the last fill: the shares of its points times the area of one.
    const auto expected = [](const Grid &grid, int step) {
        double sum = 0;
        grid.flood.each_tile([&](int k, int, int, uint64_t counted) {
            for (; counted; counted &= counted - 1) sum += grid.shares[size_t(k)][size_t(__builtin_ctzll(counted))];
        });
        return sum * step * step * 16;
    };
    // The zone of a likely point, unless an earlier fill had it.
    const auto fill = [&](const scan::Site &site, int x, int z) {
        if (!fine_.flood.can_start(fine, x, z)) return;
        fine_.flood.run(fine, x, z, kReach, Flood::Eight);
        const double blocks = expected(fine_, biome::kZoneStep);
        if (blocks < min_blocks) return;
        Zone &zone = zones_.emplace_back(Zone{site, blocks, {}});
        fine_.flood.each_tile([&](int k, int x0, int z0, uint64_t counted) {
            for (; counted; counted &= counted - 1) {
                const int i = __builtin_ctzll(counted);
                const float share = fine_.shares[size_t(k)][size_t(i)];
                zone.points.push_back({share, {x0 + i % 8 * biome::kZoneStep, z0 + i / 8 * biome::kZoneStep}, share});
            }
        });
    };

    const auto coarse_share = [&](int x, int z) {
        const TileFlood::Place place = coarse_.flood.place(coarse, x, z);
        return coarse_.shares[size_t(place.tile)][size_t(place.bit)];
    };

    for (const scan::Site &site : sites) {
        // A site is a peak of a blurred octave and may have no share itself. The fills start at the site if it has one, else
        // at the likeliest point around it.
        Point start{site.x, site.z};
        float share = coarse_share(start.x, start.z);
        if (share == 0)
            for (int b = -kLooks; b <= kLooks; b++)
                for (int a = -kLooks; a <= kLooks; a++) {
                    const int x = site.x + a * kCoarse, z = site.z + b * kCoarse;
                    if (const float there = coarse_share(x, z); there > share) share = there, start = {x, z};
                }
        if (share == 0) continue;
        // A coarse fill tells cheaply that there is nothing large. Where an earlier one went already, only the fine fill can say
        // whether this belongs to a zone that is known: the lattices do not always agree on what hangs together.
        if (coarse_.flood.can_start(coarse, start.x, start.z)) {
            coarse_.flood.run(coarse, start.x, start.z, kReach, Flood::Eight);
            if (expected(coarse_, kCoarse) < kCoarseShare * min_blocks) continue;
        }
        fill(site, start.x, start.z);
    }
    std::stable_sort(zones_.begin(), zones_.end(), [](const Zone &a, const Zone &b) { return a.blocks > b.blocks; });
    return zones_;
}

}  // namespace zones
