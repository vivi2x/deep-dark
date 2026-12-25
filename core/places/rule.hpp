#pragma once
// Where the biome is, from temperature, humidity, weirdness, erosion and continentalness. At the surface these five decide alone, and
// the biome tree is asked once per cell between the bounds that the game's table uses.
// Below the ground the depth decides too. It follows from the last three, but along no bounds of theirs, so a biome measured there
// brings a Shape (climate_rule.hpp) in shape.hpp. That gives the exact answers for the fills. The place scan takes shares, so for
// it a table with many even levels is good enough: the Shape's answer for the middle of each cell.
#include "biome.hpp"
#include "climate.hpp"
#include <array>
#if __has_include("shape.hpp")
#include "shape.hpp"
#define WITH_DEPTH
#endif

namespace places {

using worldgen::NoiseId;

constexpr int kNoises = 5;
constexpr NoiseId kOrder[kNoises] = {worldgen::Temperature, worldgen::Humidity, worldgen::Weirdness,
                                     worldgen::Erosion, worldgen::Continentalness};
#ifdef WITH_DEPTH
constexpr bool kDepth = true;
constexpr int kMostBounds = 49;
constexpr int kBounds[kNoises] = {0, 37, 49, 45, 49};     // temperature makes no difference down there
constexpr auto kBound = [] {
    constexpr float kFirst[kNoises] = {0, .2f, -1.2f, -1.1f, -1.2f}, kStep[kNoises] = {0, .025f, .05f, .05f, .05f};
    std::array<std::array<float, kMostBounds>, kNoises> bound{};
    for (int n = 0; n < kNoises; n++)
        for (int k = 0; k < kBounds[n]; k++) bound[n][k] = kFirst[n] + float(k) * kStep[n];
    return bound;
}();
#else
constexpr bool kDepth = false;
constexpr int kMostBounds = 13;
constexpr int kBounds[kNoises] = {4, 4, 13, 6, 6};
constexpr float kBound[kNoises][kMostBounds] = {
    {-.45f, -.15f, .2f, .55f},
    {-.35f, -.1f, .1f, .3f},
    {-.9333f, -.7666f, -.5666f, -.4f, -.2666f, -.05f, 0, .05f, .2666f, .4f, .5666f, .7666f, .9333f},
    {-.7799f, -.375f, -.2225f, .05f, .45f, .55f},
    {-1.05f, -.455f, -.19f, -.11f, .03f, .3f}};
#endif
// Cells are numbered with the first noise as the highest digit; kStride is what one level of a noise adds.
constexpr auto kStride = [] {
    std::array<int, kNoises> stride{};
    stride[kNoises - 1] = 1;
    for (int n = kNoises - 1; n > 0; n--) stride[n - 1] = stride[n] * (kBounds[n] + 1);
    return stride;
}();
constexpr int kCells = (kBounds[0] + 1) * kStride[0];
constexpr int kFillCells = kDepth ? 0 : kCells;           // of the tables for the fills at the surface

// The game cuts climate values to whole 1/10000, and the fast noises are off by about 1e-5, also at places from FastShift. Closer to
// a bound than this the biome tree has to decide.
constexpr float kNearBound = 1.5e-4f;

struct RuleTable {
    std::array<worldgen::Cell, kCells> cell;              // of the middle of the cell
    std::array<std::array<uint8_t, kFillCells>, kNoises> possible;    // [noise][cell]: whether the levels up to this noise can still
                                                                  // give the biome or a crossed cell
    uint32_t decides = 0;                                 // bit n: whether noise n makes a difference anywhere. The others are left out.
    // The bounds between which all levels of the last noise give the same as this one.
    std::array<float, kFillCells> same_from, same_to;
    RuleTable();
    bool needs(int noise) const { return decides >> noise & 1; }
};
const RuleTable &rule_table();

inline int level_of(int noise, float value) {
    int level = 0;
    while (level < kBounds[noise] && value >= kBound[noise][level]) level++;
    return level;
}

// A climate noise with all octaves that the game gives it.
constexpr int octaves_of(NoiseId noise) { return worldgen::kNoiseTable[noise].levels; }
template <int Noise> using FullNoise = worldgen::FastNoise<octaves_of(kOrder[Noise])>;

struct Noises {
    FullNoise<0> temperature;
    FullNoise<1> humidity;
    FullNoise<2> weirdness;
    FullNoise<3> erosion;
    FullNoise<4> continentalness;

    template <class World>
    explicit Noises(World &world)
        : temperature(world.noise(kOrder[0])), humidity(world.noise(kOrder[1])), weirdness(world.noise(kOrder[2])),
          erosion(world.noise(kOrder[3])), continentalness(world.noise(kOrder[4])) {}
};

}  // namespace places

namespace biome {

#ifdef WITH_DEPTH
using Rule = worldgen::ClimateRule<Shape>;
#else
struct Rule {
    places::Noises noise;
    const places::RuleTable &table = places::rule_table();

    template <class World> explicit Rule(World &world) : noise(world) {}

    // 1 in the biome, -1 outside, 0 so close to a bound that the biome tree has to decide.
    float margin(double x, double z) const {
        const float value[places::kNoises] = {noise.temperature(x, z), noise.humidity(x, z), noise.weirdness(x, z),
                                              noise.erosion(x, z), noise.continentalness(x, z)};
        int cell = 0;
        for (int n = 0; n < places::kNoises; n++) {
            const int level = places::level_of(n, value[n]);
            if (places::level_of(n, value[n] - places::kNearBound) != places::level_of(n, value[n] + places::kNearBound)) return 0;
            cell += level * places::kStride[n];
        }
        return table.cell[cell] == worldgen::Cell::Counted ? 1 : -1;
    }
};
#endif

}  // namespace biome
