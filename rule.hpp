#pragma once
// Where deep dark is.
#include "biome.hpp"
#include "climate_rule.hpp"

namespace biome {

// The biome tree picks the box nearest to the climate. So deep down only the deep dark's (depth 1.1, erosion up to
// -0.375) and the surface biomes' copies at depth 1, which cover everything else, can win.
struct Shape {
    static constexpr worldgen::Need kNeeds[] = {
        {worldgen::Erosion, 4, -biome::kOpen, .165f},       // above it, no terrain is deep enough for deep dark to win
        {worldgen::Continentalness, 9}, {worldgen::Weirdness, 3}};

    template <class V> static V margin(const V &e, const V &c, const V &w) {
        using worldgen::outside, worldgen::length, biome::kOpen;
        const V depth = worldgen::terrain_depth(c, e, w, kHeight);
        return outside(depth, -kOpen, 1.f) - length(outside(e, -kOpen, -.375f), depth - 1.1f);
    }
};
using Rule = worldgen::ClimateRule<Shape>;

}  // namespace biome
