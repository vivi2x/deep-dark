#include "calibration.hpp"
#include "gate.hpp"
#include "system.hpp"
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>

namespace places {

namespace {

constexpr int kWorlds = 4, kSamples = 1 << 20;            // samples per world

// At least kWorlds of them, or none if stopped() becomes true.
const std::vector<uint64_t> &worlds_within_limits(int threads, const std::function<bool()> &stopped, std::chrono::minutes limit) {
    using Clock = std::chrono::steady_clock;
    static std::vector<uint64_t> out;                     // kept for the next calibration
    if (!out.empty()) return out;
    const auto end = Clock::now() + limit;
    out = gate::first_worlds(0, UINT64_MAX / 2, kWorlds, threads, [&] { return stopped() || Clock::now() >= end; });
    if (out.size() >= kWorlds) return out;
    const size_t found = out.size();
    out.clear();
    if (stopped()) return out;
    fprintf(stderr, "found only %zu of the %d worlds needed to start in %d minutes: this computer is too slow or too busy,\n"
            "or hardly any world passes kLimits and kMinWorldScore of biome.hpp\n", found, kWorlds, int(limit.count()));
    exit(1);
}

// The noises at random places of one world. All pairs of the two sides occur in a world.
struct WorldSample {
    std::vector<float> means[kMeans];
    double variance[kNoises];                             // inside a window
};
void sample(uint64_t seed, unsigned number, WorldSample &out) {
    worldgen::World world(seed);
    for (int n = 0; n < kNoises; n++) {
        SideTable side[2];
        for (int s = 0; s < 2; s++) build_side(world.noise(kOrder[n]), n, s, side[s]);
        std::mt19937 random(unsigned(n * kWorlds) + number + 1);
        const size_t points_mask = side[0].points.size() - 1, means_mask = side[0].means.size() - 1;
        const auto pair = [&](const Table &a, const Table &b, size_t mask) {
            const int from_a = a[random() & mask];
            return float(from_a + b[random() & mask]) / kValueScale;
        };
        double points_square = 0, means_square = 0;
        out.means[n].reserve(kSamples);
        for (int i = 0; i < kSamples; i++) {
            const float point = pair(side[0].points, side[1].points, points_mask), mean = pair(side[0].means, side[1].means, means_mask);
            points_square += double(point) * point, means_square += double(mean) * mean;
            out.means[n].push_back(mean);
        }
        out.variance[n] = (points_square - means_square) / kSamples;
        if (!is_soft(n)) continue;
        SideTable variance[2];
        for (int s = 0; s < 2; s++) build_variance(side[s], variance[s]);
        for (int i = 0; i < kSamples; i++) out.means[kMeans - 1].push_back(pair(variance[0].means, variance[1].means, means_mask));
    }
}

// Middle part of the values, and a little more on both sides.
Calibration::Range range_of(std::vector<float> values) {
    const size_t outside = values.size() / 10000;
    const auto value_at = [&](size_t i) {
        std::nth_element(values.begin(), values.begin() + long(i), values.end());
        return values[i];
    };
    const float low = value_at(outside), high = value_at(values.size() - 1 - outside), margin = .08f * (high - low);
    return {low - margin, high + margin};
}

// The biome's expected share for each combination of the noises' levels, from their variances inside a window.
std::vector<double> expected_shares(const Calibration::Range *range, const double (&variance)[kNoises]) {
    // share: the biome's share for each combination of a level (noises done so far) and a cell (the others).
    const RuleTable &rule = rule_table();
    std::vector<double> share(kCells);
    for (int i = 0; i < kCells; i++) share[i] = rule.cell[i] == worldgen::Cell::Counted;
    // Many cells per noise: the last one first, so that the levels of the first ones do not come on top of them.
    size_t done = 1;
    for (int i = 0; i < kNoises; i++, done *= kLevels) {
        const int n = kDepth ? kNoises - 1 - i : i;
        const double spread = std::sqrt(std::max(1e-4, variance[n]));    // standard deviation inside a window
        const Calibration::Range &r = range[n];
        const float width = (r.high - r.low) / kLevels;
        const int cells = kBounds[n] + 1;
        const size_t after = kDepth ? done : size_t(kStride[n]), before = share.size() / after / size_t(cells);
        std::vector<double> next(before * kLevels * after, 0);
        for (int l = 0; l < kLevels; l++) {
            const double mean = r.low + (l + .5) * width;
            const auto below = [&](int bound) {           // part of the window's points below this bound
                return bound < 0 ? 0. : bound >= cells - 1 ? 1. : .5 * std::erfc((mean - kBound[n][bound]) / spread / std::sqrt(2.));
            };
            for (int c = 0; c < cells; c++) {
                // All cells of a noise that is left out have the same share. Adding up parts of it would round, and the cut
                // below would then keep only some of the levels.
                const double part = rule.needs(n) ? below(c) - below(c - 1) : c == 0;
                for (size_t b = 0; b < before; b++)
                    for (size_t a = 0; a < after; a++) next[(b * kLevels + l) * after + a] += part * share[(b * cells + c) * after + a];
            }
        }
        share = std::move(next);
    }
    return share;
}

// How often each combination of a world's levels occurs, for `digits` levels of its number from digit `first` on. The noises are
// independent, so even the rarest ones need no more samples.
std::vector<double> chances(const double (&part)[kMeans][kLevels], int first, int digits) {
    std::vector<double> out{1};
    for (int d = first + digits; d-- > first;) {
        int mean = 0;
        while (level_shift(mean) != d * kLevelBits) mean++;
        std::vector<double> next;
        next.reserve(out.size() * kLevels);
        for (const double p : out)
            for (const double q : part[mean]) next.push_back(p * q);
        out = std::move(next);
    }
    return out;
}

// The smallest share that still counts if the combinations with the best shares are to be `part` of all places. Sorting all of them
// would take many seconds with a kSoft, so they are first put into groups of nearly the same share.
class BestShares {
public:
    template <class Chance> BestShares(const std::vector<double> &share, const Chance &chance) : share_(share), in_group_(group_of(2)) {
        for (uint32_t i = 0; i < share.size(); i++) in_group_[group_of(share[i])] += chance(i);
    }
    template <class Chance> double cut(double part, const Chance &chance) const {
        double sum = 0;
        size_t group = in_group_.size() - 1;
        while (group > 0 && sum + in_group_[group] < part) sum += in_group_[group--];
        std::vector<std::pair<double, double>> last;      // share and chance
        for (uint32_t i = 0; i < share_.size(); i++)
            if (group_of(share_[i]) == group) last.push_back({share_[i], chance(i)});
        std::sort(last.rbegin(), last.rend());
        for (const auto &[share, more] : last)
            if ((sum += more) >= part) return share;
        return last.empty() ? 0 : last.back().first;
    }

private:
    const std::vector<double> &share_;
    std::vector<double> in_group_;
    // The exponent and the first 8 bits behind the point: rises with the share.
    static size_t group_of(double share) { return std::bit_cast<uint32_t>(float(std::max(0., share))) >> 15; }
};

// The logarithm of the best share that a combination with the level can have, scaled to fit. If the noises decided independently,
// the sum would be that of the share itself.
void set_scores(const std::vector<double> &share, Calibration &c) {
    const auto level = [](uint32_t combination, int mean) { return int(combination >> level_shift(mean)) & (kLevels - 1); };
    double best[kMeans][kLevels] = {}, highest = 0, lowest = 0;
    for (uint32_t i = 0; i < share.size(); i++) {
        if (!c.passes(i)) continue;
        highest = std::max(highest, share[i]);
        for (int n = 0; n < kMeans; n++) best[n][level(i, n)] = std::max(best[n][level(i, n)], share[i]);
    }
    const auto sum_of = [&](uint32_t i, const auto &of_level) {
        double sum = 0;
        for (int n = 0; n < kMeans; n++) sum += of_level[n][level(i, n)];
        return sum;
    };
    double exact[kMeans][kLevels];
    for (int n = 0; n < kMeans; n++)
        for (int l = 0; l < kLevels; l++) exact[n][l] = std::log(best[n][l] / highest);
    for (uint32_t i = 0; i < share.size(); i++)
        if (c.passes(i)) lowest = std::min(lowest, sum_of(i, exact));
    const double scale = lowest < 0 ? 120 / -lowest : 1;
    for (int n = 0; n < kMeans; n++)
        for (int l = 0; l < kLevels; l++) c.score[n][l] = int8_t(best[n][l] > 0 ? std::ceil(scale * exact[n][l]) : -128);
    for (uint32_t i = 0; i < share.size(); i++)
        if (c.passes(i)) c.min_score = std::min(c.min_score, int(sum_of(i, c.score)));
}

std::vector<Calibration> own;                             // the search's, once it is built

}  // namespace

std::vector<Calibration> calibrations(std::span<const float> parts, int threads, const std::function<bool()> &stopped,
                                      std::chrono::minutes limit) {
    Calibration shared{};                                 // the ranges are the same for all
    const std::vector<uint64_t> &worlds = worlds_within_limits(threads, stopped, limit);
    if (worlds.empty()) return {};
    std::vector<WorldSample> samples(kWorlds);
    {
        std::atomic<int> next{0};
        std::vector<std::jthread> pool;
        for (int t = 0; t < std::min(threads, kWorlds); t++) pool.emplace_back([&] {
            for (int w; (w = next++) < kWorlds && !stopped();) sample(worlds[w], unsigned(w), samples[w]);
        });
    }
    if (stopped()) return {};
    double level_part[kWorlds][kMeans][kLevels] = {};     // of the samples
    double variance[kNoises] = {};                        // inside a window
    for (int n = 0; n < kMeans; n++) {
        std::vector<float> means;
        for (const WorldSample &w : samples) means.insert(means.end(), w.means[n].begin(), w.means[n].end());
        if (n < kNoises)
            for (const WorldSample &w : samples) variance[n] += w.variance[n] / kWorlds;
        Calibration::Range &r = shared.range[n] = range_of(means);
        if (n == kNoises) r.high = (r.low + r.high) / 2;  // no good places lie in the upper half: the last level holds it all
        const float width = (r.high - r.low) / kLevels;
        for (int w = 0; w < kWorlds; w++)
            for (const float mean : samples[w].means[n])
                level_part[w][n][std::clamp(int((mean - r.low) / width), 0, kLevels - 1)] += 1. / kSamples;
    }
    samples.clear();
    std::vector<double> share;
    if constexpr (kSoftNoise < 0) {
        share = expected_shares(shared.range, variance);
    } else {
        const Calibration::Range &r = shared.range[kNoises];
        share.reserve(size_t(1) << (kLevelBits * kMeans));
        for (int l = 0; l < kLevels; l++) {               // the variance has the highest place in the number of a combination
            // The octaves that the tables lack add theirs.
            variance[kSoftNoise] = r.low + (l + .5) * (r.high - r.low) / kLevels + biome::kSoft.spread * biome::kSoft.spread;
            const std::vector<double> part = expected_shares(shared.range, variance);
            share.insert(share.end(), part.begin(), part.end());
        }
    }

    constexpr int kLowDigits = 3;
    std::vector<double> low[kWorlds], high[kWorlds];
    for (int w = 0; w < kWorlds; w++)
        low[w] = chances(level_part[w], 0, kLowDigits), high[w] = chances(level_part[w], kLowDigits, kMeans - kLowDigits);
    const auto chance = [&](uint32_t i) {
        constexpr int kLowBits = kLowDigits * kLevelBits;
        double sum = 0;
        for (int w = 0; w < kWorlds; w++) sum += high[w][i >> kLowBits] * low[w][i & ((1u << kLowBits) - 1)];
        return sum / kWorlds;
    };
    const BestShares best(share, chance);
    std::vector<Calibration> out;
    for (const float part : parts) {
        const double cut = best.cut(double(part), chance);
        Calibration &c = out.emplace_back(shared);
        c.good.assign(share.size() / 32, 0);
        int first[kMeans], last[kMeans];
        for (int n = 0; n < kMeans; n++) first[n] = kLevels, last[n] = -1;
        for (uint32_t i = 0; i < share.size(); i++) {
            if (share[i] < cut) continue;
            c.good[i >> 5] |= 1u << (i & 31);
            for (int n = 0; n < kMeans; n++) {
                const int level = int(i >> level_shift(n)) & (kLevels - 1);
                first[n] = std::min(first[n], level), last[n] = std::max(last[n], level);
            }
        }
        for (int n = 0; n < kMeans; n++) {                // the outer levels hold everything beyond them
            c.least[n] = int16_t(first[n] == 0 ? INT16_MIN : first[n] * kLevelSteps);
            c.most[n] = int16_t(last[n] == kLevels - 1 ? INT16_MAX : (last[n] + 1) * kLevelSteps - 1);
        }
        double part_within[kMeans] = {};
        for (int n = 0; n < kMeans; n++) {
            c.order[n] = n;
            for (int w = 0; w < kWorlds; w++)
                for (int l = first[n]; l <= last[n]; l++) part_within[n] += level_part[w][n][l];
        }
        std::ranges::stable_sort(c.order, {}, [&](int n) { return part_within[n]; });
        set_scores(share, c);
    }
    return out;
}

bool prepare_calibration(int threads, const std::function<bool()> &stopped) {
    own = calibrations({&biome::kFirstPass, 1}, threads, stopped);
    return !own.empty();
}

const Calibration &calibration() {
    [[maybe_unused]] static const bool ready = !own.empty() || prepare_calibration(usable_threads(), [] { return false; });
    return own.front();
}

}  // namespace places
