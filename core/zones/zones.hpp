#pragma once
// Zones: connected areas where the biome is likely, judged from the largest octaves of up to three noises (biome::kAxis). A zone's
// size is its expected area of the biome.
#include "flood.hpp"
#include "tile_flood.hpp"
#include "world_scan.hpp"

namespace zones {

// Bin of a value on an axis of biome::kShare.
template <int Axis> int bin(float value) {
    constexpr biome::ShareAxis axis = biome::kAxis[Axis];
    if (axis.absolute) value = std::fabs(value);
    return std::clamp(int(std::floor((value - axis.low) / axis.width)), 0, axis.bins - 1);
}
template <int Axis> using AxisNoise = worldgen::FastNoise<biome::kAxis[Axis].octaves>;
static_assert(biome::kAxis[0].noise == biome::kNoise[0].noise && biome::kAxis[1].noise == biome::kNoise[1].noise);

struct LikelyPoint {
    float share;
    Point at;
    float rank;                                           // the share, or what rank_by_window makes of it
};

struct Zone {
    scan::Site site;
    double blocks = 0;                                    // expected area of the biome in blocks^2
    std::vector<LikelyPoint> points;                      // kZoneStep quarts apart
};

// Ranks each point by the expected area in blocks^2 within `reach` quarts each way: long, thin parts of a zone come last.
void rank_by_window(Zone &zone, int reach);

class ZoneFinder {
public:
    // Zones of at least min_blocks around the sites, largest first. noise0 and noise1 are the largest octaves of
    // biome::kNoise, as many as biome::kAxis asks for.
    std::vector<Zone> &run(const worldgen::World &world, const worldgen::WorldNoise &noise0,
                           const worldgen::WorldNoise &noise1, const std::vector<scan::Site> &sites, double min_blocks);

private:
    using Shares = std::array<float, 64>;                 // of a tile's points, 0 below biome::kMinShare
    struct Grid {
        TileFlood flood;
        std::vector<Shares> shares;                       // by tile number
        void clear() { flood.clear(), shares.clear(); }
    };
    static constexpr int kCoarse = 256;                   // quarts between the points of the first fill
    Grid coarse_{TileFlood{kCoarse}, {}}, fine_{TileFlood{biome::kZoneStep}, {}};
    std::vector<Zone> zones_;
};

}  // namespace zones
