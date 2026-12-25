#include "half_spaces.hpp"
#include <cmath>
#include <random>

namespace places {

namespace {

using Weights = std::array<float, kMeans>;
using Levels = std::array<int8_t, kMeans>;
constexpr int kLargestWeight = 64;

class HalfSpaceFinder {
public:
    explicit HalfSpaceFinder(const Calibration &first_pass) {
        for (int n = 0; n < kMeans; n++) rises_[n] = falls_[n] = rule_table().needs(noise_of(n));
        for (uint32_t i = 0; i < first_pass.good.size() * 32; i++) {
            if (!first_pass.passes(i)) continue;
            bool between = false;                         // two good ones: then no weighted sum is lowest here alone
            Levels levels;
            for (int n = 0; n < kMeans; n++) {
                const uint32_t one = 1u << level_shift(n);
                const int level = levels[n] = int8_t(i >> level_shift(n) & (kLevels - 1));
                // The outer levels hold everything beyond them, so a sum that falls towards a good one has no lowest value.
                if (level == 0) rises_[n] = false;
                if (level == kLevels - 1) falls_[n] = false;
                between |= level > 0 && level < kLevels - 1 && first_pass.passes(i - one) && first_pass.passes(i + one);
            }
            if (!between) edge_.push_back(levels);
        }
        // Nearly the distribution in the worlds: a noise's range spans 8 standard deviations. Its variance has only the lower half.
        for (Weights &place : places_)
            for (int n = 0; n < kMeans; n++)
                place[n] = n < kNoises ? std::normal_distribution<float>(kLevels / 2, kLevels / 8)(random_)
                                       : std::normal_distribution<float>(10, 4)(random_);
    }

    // False if none rules out any of the places left.
    bool next(HalfSpace &out) {
        constexpr int kStarts = 6;
        Weights best{};
        size_t fewest = places_.size();
        for (int start = 0; start < kStarts; start++) {
            Weights weights{};
            for (int n = 0; n < kMeans; n++) {
                const float weight = std::uniform_real_distribution<float>(-1, 1)(random_);
                weights[n] = allowed(n, weight) ? weight : allowed(n, -weight) ? -weight : 0;
            }
            size_t left = places_within(weights);
            for (float step = .5f; step > .03f; step /= 2)
                for (int n = 0; n < kMeans; n++)
                    for (const float change : {step, -step})
                        for (Weights other = weights; allowed(n, other[n] += change);) {
                            const size_t fewer = places_within(other);
                            if (fewer >= left) break;
                            weights = other, left = fewer;
                        }
            if (left < fewest) fewest = left, best = weights;
        }
        if (fewest == places_.size()) return false;
        std::erase_if(places_, [&, least = least_of(best)](const Weights &place) { return sum_of(best, place) < least; });

        float largest = 0;
        for (const float weight : best) largest = std::max(largest, std::abs(weight));
        for (int n = 0; n < kMeans; n++) out.weight[n] = int32_t(std::lround(best[n] / largest * kLargestWeight));
        out.least = INT32_MAX;
        for (const Levels &levels : edge_) {
            int32_t sum = 0;
            for (int n = 0; n < kMeans; n++)
                sum += out.weight[n] * (out.weight[n] > 0 ? levels[n] * kLevelSteps : (levels[n] + 1) * kLevelSteps - 1);
            out.least = std::min(out.least, sum);
        }
        return true;
    }

private:
    bool rises_[kMeans], falls_[kMeans];                  // whether a mean may have a weight above or below 0
    std::vector<Levels> edge_;                            // the good combinations where a weighted sum can be lowest
    std::mt19937 random_{1};
    std::vector<Weights> places_ = std::vector<Weights>(1 << 14);    // random ones, in levels, that all half-spaces so far let through

    bool allowed(int n, float weight) const { return weight == 0 || (weight > 0 ? rises_[n] : falls_[n]); }
    static float sum_of(const Weights &weights, const Weights &place) {
        float sum = 0;
        for (int n = 0; n < kMeans; n++) sum += weights[n] * place[n];
        return sum;
    }
    float least_of(const Weights &weights) const {
        float least = INFINITY;
        for (const Levels &levels : edge_) {
            float sum = 0;
            for (int n = 0; n < kMeans; n++) sum += weights[n] * float(levels[n] + (weights[n] < 0));
            least = std::min(least, sum);
        }
        return least;
    }
    size_t places_within(const Weights &weights) const {
        const float least = least_of(weights);
        size_t count = 0;
        for (const Weights &place : places_) count += sum_of(weights, place) >= least;
        return count;
    }
};

}  // namespace

std::vector<HalfSpace> half_spaces_around(const Calibration &first_pass, int most) {
    HalfSpaceFinder finder(first_pass);
    std::vector<HalfSpace> out;
    for (HalfSpace next; int(out.size()) < most && finder.next(next);) out.push_back(next);
    return out;
}

}  // namespace places
