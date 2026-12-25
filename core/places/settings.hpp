#pragma once
// What biome.hpp of a biome with the place style is made of. gate.hpp, place_scan.hpp and searcher.hpp say how the numbers are
// used.
#include "pair/noises.hpp"

namespace biome {

// kLimits[]: which worlds are searched. An octave is flattest where the plane y = 0 cuts its lattice cells in the middle, so
// its random y offset says how far the noise swings.
struct OffsetLimit {
    worldgen::NoiseId noise;
    int octave;                                           // -10 to 0; its lattice cells have 2^-octave quarts
    float limit;                                          // the offset is at most this far from the middle (0 to .5) on both
                                                          // sides; negative: at least that far
    bool of_sum = false;                                  // the two distances together are at most `limit`
};

// kWorldScore[]: how much of the biome a world that passes the limits can be expected to hold. The score is the sum over the terms of
//   weight * ln(mean of exp(linear v + square v^2))
// over all pairs of a place on side A of the noise and one on side B, which all occur in a world. v is the sum of the two window
// means, kept between the caps. The gate drops worlds below kMinWorldScore, and the best ones are searched first.
struct WorldTerm {
    worldgen::NoiseId noise;
    int octaves;                                          // the largest ones of the noise
    int spacing;                                          // quarts between the points of the tables, a power of two
    float window;                                         // sigma of the Gaussian window in quarts
    float weight, linear, square;                         // weight: above 0
    bool of_square = false;                               // the means are those of each side's squares
    float cap_low = -std::numeric_limits<float>::infinity(), cap_high = std::numeric_limits<float>::infinity();
};

// kSizes: cuts as shares of the size to look for.
struct SizeShares {
    double coarse = .65;                                  // coarse fill that gets a 4-quart fill. A higher cut saves time, but
                                                          // the coarse grid splits some large patches
    double step4 = .6;                                    // 4-quart fill written to the sites file, if the coarse one passed
    double exact = .95;                                   // 4-quart fill that gets an exact one
    double candidate = .998;                              // exact fill worth a measurement
};

// kBand, for a biome that temperature (T) and continentalness (C) decide alone, both between two bounds: without a graphics card
// the places come from band_finder.hpp, which says how the numbers are used.
struct Band {
    float low_t, high_t, low_c, high_c;
    float zero_c;                                         // the middle of C's range; or, where low C is good and C has no
                                                          // other bound that matters, a value far above it and weight_c > 0
    float weight_c, weight_t;
    double min_share;                                     // lowest expected share of a place. It has a value of its own beside
                                                          // kMinShare, since it comes from the lowest octaves only and the
                                                          // finder takes more of a processor's time than the fills
    constexpr bool used() const { return weight_t != 0; }
};

// kSoft, for a biome that needs one noise in so narrow a band that its fine octaves decide single points at random: the search
// takes the expected share instead of the share. Its tables of this noise hold the largest octaves only, and a point counts
// with the chance that the others leave it in the biome.
struct Soft {
    worldgen::NoiseId noise;
    int octaves;                                          // the largest ones, which the tables hold
    float spread;                                         // standard deviation of the sum of the others
    constexpr bool used() const { return spread > 0; }
};

// kNoise, for a biome whose size hangs on two noises that are extreme at the same place: the gate of pair/ takes
// the place of kLimits and kWorldScore, and site_finder.hpp that of the place scan. pair/noises.hpp describes it and the gate's
// constants. The scan of a world has these:
//   kMinSite      lowest score of a site: the weighted sum of both noises
//   kSiteSpacing  quarts between two sites of a world, along one axis at least

// Other constants:
//   kWide       width of the window in which the share of the biome is taken: sigma = 180 quarts * kWide, .5 to 4
//   kPoint      quarts between the points in the window: 64, or 32 for small and ragged patches, with tables four times as large
//   kCentreStep quarts between window centres, a power of two; 0: 128 * kWide
//   kMinShare   lowest share in the window for a place that is searched; with kNoise, lowest part of its starts (Searcher::start)
//   kFirstPass  part of random places that the first pass lets through
//   kLookGain, kSecondTerm    without kNoise only with a world score that graphics cards can take, see pair_score.hpp: how far its first look may
//               read low, and the most that the second term adds to the first in worlds that matter
//   kFillStep   step of the coarse fill in quarts, a divisor of 64; thin arms need a small one

}  // namespace biome

// What a biome.hpp may leave out.
namespace biome_defaults {
constexpr float kFirstPass = .001f;
constexpr int kFillStep = 16;
constexpr int kPoint = 64, kCentreStep = 0;
constexpr biome::SizeShares kSizes{};
constexpr biome::Band kBand{};
constexpr biome::Soft kSoft{};
constexpr std::array<biome::WorldTerm, 0> kWorldScore{};
constexpr std::array<biome::ClimateNoise, 0> kNoise{};
constexpr float kMinWorldScore = 0;
constexpr float kSecondTerm = 0;
}
namespace biome { using namespace biome_defaults; }
