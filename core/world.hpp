#pragma once
// One world at the height of biome::kHeight: its climate noises, what the game has at a quart, and the biome's fast rule.
// Coordinates are quarts. One thread per World: it builds noises and rule when they are first asked for.
#include "biome.hpp"
#include "climate.hpp"
#include "rule.hpp"                                       // biome::Rule: the biome's own, or else that of places/
#include <array>
#include <optional>

// What a biome.hpp may leave out: rivers interrupt the biome, and nothing lies there in place of one.
namespace biome_defaults {
constexpr bool kCrossesRivers = false;
constexpr std::array<int, 0> kAlsoCrossed{};
}
namespace biome { using namespace biome_defaults; }

namespace worldgen {

class World {
public:
    struct Shifted { double x, z; };

    explicit World(uint64_t seed) {
        Random random(seed);
        a_ = random.next(), b_ = random.next();           // every noise of the world starts from these two
    }
    World(const World &) = delete;                        // rules keep references into it

    // Only the lowest octaves of a noise, without building the rest.
    WorldNoise low_octaves(NoiseId id, int octaves) const {
        WorldNoise noise;
        noise.build(a_, b_, id, octaves);
        return noise;
    }
    // The complete noise. The reference holds as long as the World.
    const WorldNoise &noise(NoiseId id) {
        std::optional<WorldNoise> &noise = noises_[id];
        if (!noise) noise.emplace().build(a_, b_, id);
        return *noise;
    }
    // Where the game samples the climate of a quart: a few quarts away from it.
    Shifted shifted(int x, int z) {
        const WorldNoise &shift = noise(Offset);
        return {x + shift.sample(x, z) * 4, z + shift.sample(z, x, 0) * 4};
    }
    void climate(int x, int z, Climate &q) {
        const Shifted at = shifted(x, z);
        const auto value = [&](NoiseId id) { return float(noise(id).sample(at.x, at.z)); };
        const float temperature = value(Temperature), humidity = value(Humidity);
        const float c = value(Continentalness), e = value(Erosion), w = value(Weirdness);
        const float values[] = {temperature, humidity, c, e, terrain_depth(c, e, w, biome::kHeight), w};
        for (int i = 0; i < 6; i++) q[i] = int64_t(10000.f * values[i]);
    }
    // Whether the game has the biome here, exactly: the rule where it is clear enough, else the biome tree.
    bool counts(int x, int z) {
        const Shifted at = shifted(x, z);
        const float margin = rule().margin(at.x, at.z);
        if (std::fabs(margin) > kSafeMargin) return margin > 0;
        Climate q;
        climate(x, z, q);
        return tree_biome(q) == biome::kId;
    }
    // What the quart is to the measurement, always by the biome tree.
    Cell cell(int x, int z) {
        Climate q;
        climate(x, z, q);
        return cell_of(q, biome::kId, biome::kCrossesRivers, biome::kAlsoCrossed);
    }
    // The rule without the game's position shift: close, and much cheaper.
    bool roughly_counts(int x, int z) { return rule().margin(x, z) >= 0; }

private:
    uint64_t a_, b_;
    std::optional<WorldNoise> noises_[kNoiseCount];
    std::optional<biome::Rule> rule_;

    const biome::Rule &rule() {
        if (!rule_) rule_.emplace(*this);
        return *rule_;
    }
};

}  // namespace worldgen
