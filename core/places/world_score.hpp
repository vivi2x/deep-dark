#pragma once
// Optional second part of the gate: how much of the biome a world can be expected to hold, from the lowest octaves of a few
// noises (biome::kWorldScore). Biomes with kPairs (gate.hpp) take it from pair_score.cpp, all others from world_score.cpp.
#include "biome.hpp"
#include "seed_walk.hpp"

namespace gate {

// Sum of the terms, 0 without any. -infinity as soon as the terms that are left cannot bring it to `least`.
float world_score(Fork world, float least);

}  // namespace gate
