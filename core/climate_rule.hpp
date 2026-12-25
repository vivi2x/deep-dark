#pragma once
// Evaluates a biome's rule at one point or at 8 x 8 points. A Shape says which climates are the biome:
//   kNeeds         the noises that decide, in the order in which they are worked out: the cheapest that rules out most first
//   margin(...)    from their values, as floats or simd::Floats: > 0 inside the biome. The size is the difference of the two
//                  smallest distances in the biome tree: how clear the case is.
// If every noise only has to lie in its range, the distance to the nearest end of a range is the margin, and there is nothing to
// write.
#include "biome.hpp"
#include "climate.hpp"
#include <tuple>
#include <utility>

namespace worldgen {

using biome::kOpen;

// Outside low..high a point never has the biome.
struct Need {
    NoiseId noise;
    int octaves;                                          // all that the noise has
    float low = -kOpen, high = kOpen;
    bool only_range = false;                              // inside the range the value makes no difference
};

// Distance of a value to the range low..high, 0 inside.
template <class V> V outside(const V &v, float low, float high) {
    return simd::larger(simd::larger(low - v, v - high), V{});
}
template <class V> V length(const V &a, const V &b) { return simd::root(a * a + b * b); }

template <class Shape>
class ClimateRule {
public:
    template <class World>
    explicit ClimateRule(World &world) : ClimateRule(world, Index{}) {}

    float margin(double x, double z) const { return at_point(x, z, Index{}); }

    // The same for 64 points: add(noise, k, rows, sum) adds part k of a noise at each of them, for these rows at least.
    template <class Add>
    void margins(const Add &add, simd::Floats (&out)[8]) const { at_tile(add, out, Index{}); }

    // The margin for these values, [NoiseId].
    template <class V> static V margin_for(const V (&climate)[kNoiseCount]) { return margin_for(climate, Index{}); }

private:
    static constexpr int kCount = int(std::size(Shape::kNeeds));
    using Index = std::make_index_sequence<kCount>;
    template <class> struct NoisesOf;
    template <size_t... N> struct NoisesOf<std::index_sequence<N...>> {
        using Type = std::tuple<FastNoise<Shape::kNeeds[N].octaves>...>;
    };
    typename NoisesOf<Index>::Type noise_;

    static constexpr bool kOnlyRanges = [] {
        for (const Need &need : Shape::kNeeds)
            if (!need.only_range) return false;
        return true;
    }();

    template <class World, size_t... N>
    ClimateRule(World &world, std::index_sequence<N...>) : noise_(world.noise(Shape::kNeeds[N].noise)...) {}

    // What a noise's sum says when the parts still missing are at most `rest`. Clear cases only, by more than kSafeMargin.
    template <class V> static auto ruled_out(const Need &need, const V &sum, float rest) {
        return (sum < need.low - rest - kSafeMargin) | (sum > need.high + rest + kSafeMargin);
    }
    template <class V> static auto settled(const Need &need, const V &sum, float rest) {
        return (sum > need.low + rest + kSafeMargin) & (sum < need.high - rest - kSafeMargin);
    }
    template <class V, size_t... N> static V margin_of(const V (&value)[kCount], std::index_sequence<N...>) {
        if constexpr (!kOnlyRanges) return Shape::margin(value[N]...);
        V least = value[0] - Shape::kNeeds[0].low;
        ((least = simd::smaller(least, simd::smaller(value[N] - Shape::kNeeds[N].low, Shape::kNeeds[N].high - value[N]))), ...);
        return least;
    }

    template <class V, size_t... N> static V margin_for(const V *climate, std::index_sequence<N...> index) {
        const V value[kCount] = {climate[Shape::kNeeds[N].noise]...};
        return margin_of(value, index);
    }

    template <size_t... N> float at_point(double x, double z, std::index_sequence<N...> index) const {
        float value[kCount] = {};
        const auto possible = [&]<size_t I>(std::integral_constant<size_t, I>) {
            constexpr Need kNeed = Shape::kNeeds[I];
            const auto &noise = std::get<I>(noise_);
            for (int k = 0; k < noise.kParts; k++) {
                value[I] += noise.part(k, x, z);
                if (ruled_out(kNeed, value[I], noise.rest(k + 1))) return false;
                if (kNeed.only_range && settled(kNeed, value[I], noise.rest(k + 1))) break;
            }
            return true;
        };
        if (!(possible(std::integral_constant<size_t, N>{}) && ...)) return -1;
        return margin_of(value, index);
    }

    template <class Add, size_t... N>
    void at_tile(const Add &add, simd::Floats (&out)[8], std::index_sequence<N...> index) const {
        simd::Floats value[8][kCount] = {};
        int left[8];                                      // points that no noise has ruled out
        std::fill(left, left + 8, 255);
        const auto possible = [&]<size_t I>(std::integral_constant<size_t, I>) {
            constexpr Need kNeed = Shape::kNeeds[I];
            constexpr bool kHasRange = kNeed.low > -kOpen || kNeed.high < kOpen;
            const auto &noise = std::get<I>(noise_);
            simd::Floats sum[8] = {};
            unsigned open = 0;                            // rows in which the next part can matter
            for (int j = 0; j < 8; j++) open |= unsigned(left[j] != 0) << j;
            const unsigned asked = open;
            for (int k = 0; k < noise.kParts && open; k++) {
                add(noise, k, open, sum);
                if (!kHasRange) continue;
                const float rest = noise.rest(k + 1);
                for (unsigned rows = open; rows; rows &= rows - 1) {
                    const int j = __builtin_ctz(rows);
                    left[j] &= ~simd::mask_of(ruled_out(kNeed, sum[j], rest));
                    const int unsettled = kNeed.only_range ? left[j] & ~simd::mask_of(settled(kNeed, sum[j], rest)) : left[j];
                    if (!unsettled) open &= ~(1u << j);
                }
            }
            for (int j = 0; j < 8; j++) value[j][I] = sum[j];
            for (unsigned rows = asked; rows; rows &= rows - 1)
                if (left[__builtin_ctz(rows)]) return true;
            return false;
        };
        const bool any = (possible(std::integral_constant<size_t, N>{}) && ...);
        const simd::Floats no = simd::all(-1);
        for (int j = 0; j < 8; j++) {
            if (any && left[j]) {
                const simd::Floats margin = margin_of(value[j], index);    // nvcc refuses it inside the choice
                out[j] = simd::lanes_of(left[j]) ? margin : no;
            } else {
                out[j] = no;
            }
        }
    }
};

}  // namespace worldgen
