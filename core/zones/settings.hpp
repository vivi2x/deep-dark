#pragma once
// What biome.hpp of a biome with the zone style is made of. pair/noises.hpp has the constants of the gate, world_scan.hpp and
// searcher.hpp say how the others are used.
#include "pair/noises.hpp"

namespace biome {

constexpr Blur kNarrow{7, 1.f / 8};                       // sigma 1 lattice unit
constexpr Blur kWide{9, 1.f / 18};                        // sigma 1.5
constexpr Blur kWidest{9, 1.f / 32};                      // sigma 2

// kSite: which places the world scan hands on. Lengths are lattice units of the first noise.
struct SiteRule {
    float place;                                          // lowest score of a place; the scan's time depends on it
    float low, high;                                      // a unit of the surroundings with the score `low` counts 0, from `high` on 1
    int reach;                                            // the surroundings are this many units each way
    float weight;                                         // what they must add up to
    bool smooth = false;                                  // place is the mean over 5 x 5 units: a broad place passes a lower limit than
                                                          // a peak, and trying every second unit of side A is enough. For wide places
};

// kScanRange: in the world scan the second noise does not count with its weight in kNoise, but takes `weight` times its
// distance from low..high off the score; -kOpen as `low`: no value is too low. Weight 0: as in kNoise.
struct ScanRange { float weight, low, high; };

// kAxis[3]: axes of the table kShare in share.hpp, the share of points that have the biome given the low octaves of three
// noises. The first two are the noises of kNoise. The third may have a single bin, then it is not used. The outer bins hold
// everything beyond them. Points with a share of at least kMinShare form a zone.
struct ShareAxis {
    worldgen::NoiseId noise;
    int octaves, bins;
    float low, width;                                     // lower edge of the first bin, width of a bin
    bool absolute;                                        // of the absolute value
};

// kSizes: cuts as shares of the size to look for.
struct SizeShares {
    double zone;                                          // expected area of a zone that gets flood fills
    double rest = 0;                                      // expected area that a zone's fills have left out, for another fill
    struct { int reach; double least; } window = {0, 0};  // expected area within so many quarts each way of a point (a multiple of
                                                          // kZoneStep) that gets a fill, the largest first. Reach 0: no such cut,
                                                          // the likeliest points come first
    double look = 0;                                      // 64-quart fill that gets a 16-quart one; 0: no such fill
    double coarse;                                        // 16-quart fill that gets finer ones
    double step8;                                         // 8-quart fill that gets a 4-quart one. It can miss links that both
                                                          // 16 and 4 quarts see
    double step4;                                         // 4-quart fill that gets the last one
    double candidate;                                     // last fill worth a measurement
    double log;                                           // 16-quart fill written to the sites file
};

}  // namespace biome

// What a biome.hpp may leave out.
namespace biome_defaults {
constexpr biome::ScanRange kScanRange{};
constexpr int kZoneStep = 128;                            // quarts between the points of a zone, or 256
}
namespace biome { using namespace biome_defaults; }
