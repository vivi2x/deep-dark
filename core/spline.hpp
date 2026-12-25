#pragma once
// The game's terrain spline and the depth that follows from it, for one point or eight. The table is constant, so every node
// becomes its own piece of code with its numbers built in: the compiler works out what constant children allow, and only
// the children of the interval that a point lies in are evaluated.
#include "simd.hpp"
#include "worldgen_data.hpp"
#include <cstddef>
#include <type_traits>
#include <utility>

namespace worldgen {
namespace spline {

// The inputs, in the order of the generator's SPLINE_AXES.
constexpr int kInputs = 4;

// Node I at the inputs `in`. V is float, exactly as the game rounds, or simd::Floats, in floats alone and close to it. Of
// eight lanes only those with a bit in `need` must come out right; the others hold anything.
template <int I, class V> V value(const V (&in)[kInputs], int need);

// Between the points K - 1 and K of node I: a cubic through the values of their children, with their slopes.
template <int I, int K, class V> V between_points(const V (&in)[kInputs], int need) {
    constexpr SplineNode node = spline_nodes[I];
    constexpr SplinePoint low = spline_points[node.first + K - 1], high = spline_points[node.first + K];
    constexpr float width = high.location - low.location;
    const V a = value<low.node>(in, need);
    V b = a;
    if constexpr (high.node != low.node) b = value<high.node>(in, need);
    // Two equal constants with flat ends: nothing to interpolate.
    if constexpr (low.node == high.node && spline_nodes[low.node].points == 0 && low.slope == 0 && high.slope == 0) return a;
    const V x = in[node.axis], rise = b - a;
    const V p = low.slope * width - rise, q = -high.slope * width + rise;
    if constexpr (std::is_same_v<V, float>) {
        const float t = (x - low.location) / width, bend = t * (1.f - t);
        const auto lerp = [t](double from, double to) { return from + t * (to - from); };
        return float(lerp(a, b) + bend * lerp(p, q));
    } else {
        constexpr float per_width = 1.f / width;
        const V t = (x - low.location) * per_width;
        return a + t * rise + t * (1.f - t) * (p + t * (q - p));
    }
}

// Beyond the first or last point of node I: a straight line.
template <int I, int K, class V> V beyond(const V (&in)[kInputs], int need) {
    constexpr SplineNode node = spline_nodes[I];
    constexpr SplinePoint end = spline_points[node.first + K];
    const V at_end = value<end.node>(in, need);
    if constexpr (end.slope == 0) return at_end;
    else return at_end + end.slope * (in[node.axis] - end.location);
}

// Node I where Low to High of its locations lie below the input: halves that range until the interval is known. A location
// itself belongs to the interval that ends there.
template <int I, int Low, int High, class V> V search(const V (&in)[kInputs], int need) {
    constexpr SplineNode node = spline_nodes[I];
    if constexpr (Low == High) {
        if constexpr (Low == 0) return beyond<I, 0>(in, need);
        else if constexpr (Low == node.points) return beyond<I, Low - 1>(in, need);
        else return between_points<I, Low>(in, need);
    } else {
        constexpr int kMiddle = (Low + High) / 2;
        constexpr float location = spline_points[node.first + kMiddle].location;
        if constexpr (std::is_same_v<V, float>) {
            if (in[node.axis] > location) return search<I, kMiddle + 1, High>(in, need);
            return search<I, Low, kMiddle>(in, need);
        } else {
            const int above = need & simd::mask_of(in[node.axis] > location);
            if (above == need) return search<I, kMiddle + 1, High>(in, need);
            if (!above) return search<I, Low, kMiddle>(in, need);
            const V upper = search<I, kMiddle + 1, High>(in, above), lower = search<I, Low, kMiddle>(in, need & ~above);
            return simd::choose(simd::lanes_of(above), upper, lower);
        }
    }
}

// A node with constant children has all its pieces known in advance: row K, for K locations below the input, is the cubic
// a + t rise + t (1 - t) (p + t bend) with t = (x - from) per_width. So eight points pick their rows without a branch.
struct alignas(32) Pieces {
    float from[simd::kLanes], per_width[simd::kLanes], a[simd::kLanes], rise[simd::kLanes], p[simd::kLanes],
        bend[simd::kLanes];
};
constexpr bool constant_children(const SplineNode &node) {
    for (int k = 0; k < node.points; k++)
        if (spline_nodes[spline_points[node.first + k].node].points) return false;
    return node.points < simd::kLanes;                    // one row more than points
}
constexpr Pieces pieces_of(const SplineNode &node) {
    Pieces out{};
    for (int k = 0; k <= node.points; k++) {
        const SplinePoint low = spline_points[node.first + (k ? k - 1 : 0)];
        const float a = spline_nodes[low.node].value;
        out.from[k] = low.location, out.a[k] = a;
        if (k == 0 || k == node.points) {                 // a straight line, t = x - from
            out.per_width[k] = 1.f, out.rise[k] = low.slope;
            continue;
        }
        const SplinePoint high = spline_points[node.first + k];
        const float width = high.location - low.location, rise = spline_nodes[high.node].value - a;
        const float p = low.slope * width - rise, q = -high.slope * width + rise;
        out.per_width[k] = 1.f / width, out.rise[k] = rise, out.p[k] = p, out.bend[k] = q - p;
    }
    return out;
}
template <int I> inline constexpr Pieces pieces = pieces_of(spline_nodes[I]);

template <int I, size_t... K> simd::Floats from_pieces(const simd::Floats &x, std::index_sequence<K...>) {
    constexpr int kFirst = spline_nodes[I].first;
    const simd::Ints row = -(simd::Ints{} + ... + (x > spline_points[kFirst + K].location));    // a true lane is -1
    const Pieces *all = &pieces<I>;
#if __GNUC__ < 14
    asm("" : "+r"(all));                                  // GCC 12 and 13 get rows wrong that they know while compiling
#endif
    const auto column = [&row](const float *from) { return simd::pick(simd::load<simd::Floats>(from), row); };
    const simd::Floats t = (x - column(all->from)) * column(all->per_width);
    return column(all->a) + t * column(all->rise) + t * (1.f - t) * (column(all->p) + t * column(all->bend));
}

template <int I, class V> V value(const V (&in)[kInputs], int need) {
    constexpr SplineNode node = spline_nodes[I];
    if constexpr (node.points == 0) return V{} + node.value;
    else if constexpr (!std::is_same_v<V, float> && constant_children(node))
        return from_pieces<I>(in[node.axis], std::make_index_sequence<node.points>{});
    else return search<I, 0, node.points>(in, need);
}

// The weirdness folded into the valleys and ridges that the terrain follows.
template <class V> V folded(const V &w) {
    return -(simd::magnitude(simd::magnitude(w) - 0.6666667f) - 0.33333334f) * 3.f;
}

// The depth is 1 - height / 128 - 0.50375 plus the spline's value. The constant is split in two: 83 / 160 - 0.015.
constexpr double depth_at(int height) { return 1.0 - height / 128.0 - 83.0 / 160.0; }
constexpr float kShift = 0.015f;

}  // namespace spline

// The climate value `depth` at this height, from continentalness, erosion and weirdness. Only the rounding of the last bit can
// differ from the game's.
inline float terrain_depth(float c, float e, float w, int height) {
    const float in[spline::kInputs] = {c, e, spline::folded(w), w};
    const float offset = spline::value<0>(in, 1) + spline::kShift;
    return float(spline::depth_at(height) + offset);
}

// The same for eight points, within 1e-6 of it.
inline simd::Floats terrain_depth(const simd::Floats &c, const simd::Floats &e, const simd::Floats &w, int height) {
    const simd::Floats in[spline::kInputs] = {c, e, spline::folded(w), w};
    return spline::value<0>(in, (1 << simd::kLanes) - 1) + spline::kShift + float(spline::depth_at(height));
}

}  // namespace worldgen
