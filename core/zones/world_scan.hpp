#pragma once
// Finds the places of a world whose surroundings suit the biome, from the lowest octaves of biome::kNoise alone, blurred. The score
// of a place is their weighted sum, or with biome::kScanRange the first one minus what the second one lies outside its range.
// Side A of both octaves repeats every 256 lattice units. Side B has a slightly longer period, so each shift of a side-A cell meets
// another side-B cell, and two small tables describe the world. The scan works on whole lattice units of the first noise:
//   1. pairs of cells that score biome::kSite.place together, or their means over 5 x 5 cells if kSite.smooth
//   2. how much of the surroundings of such a pair scores well: this tells large places far better than the score itself
#include "biome.hpp"
#include "simd.hpp"
#include "smooth_table.hpp"
#include "world.hpp"

namespace scan {

using worldgen::WorldNoise;

// Half a lattice unit in quarts.
constexpr int kCell = 1 << (-worldgen::kNoiseTable[biome::kNoise[0].noise].level[0].octave - 1);
constexpr int kUnits = 256;                               // lattice units in a period
constexpr int kLanes = simd::kBytes / 2;

// The score is the smallest of one or two sums that split into a part per side. With a range: the first noise minus the second
// one's excess over it, and the first noise minus the shortfall, or alone if the range has no lower end.
constexpr int kSums = biome::kScanRange.weight != 0 ? 2 : 1;

// Position in quarts. score: how many lattice units of the surroundings suit the biome, see biome::SiteRule.
struct Site { float score; int x, z; };

// One side's part of the sums, in steps of 1 / kSteps. A row runs along z; its first entries follow behind the end once more.
struct SideTable {
    static constexpr bool kSmooth = biome::kSite.smooth;
    static constexpr int kPairStep = kSmooth ? 2 : 1;     // every how many units of side A are tried
    static const float kPerUnit;                          // steps per noise unit

    int16_t score[kSums][kUnits][kUnits + kLanes], mean[kSums][kUnits][kUnits + kLanes];    // mean: only if kSmooth
    // What the pairs are made of; on side A only every kPairStep-th row has it. The highest value of a row and of all.
    const auto &pairs() const { return kSmooth ? mean : score; }
    int16_t row_max[kSums][kUnits], most[kSums];

    void build(const WorldNoise &noise0, const WorldNoise &noise1, int side);

private:
    void smooth_row(int s, int x);
};

// The best sites, some lattice units apart, best first. The noises are those of biome::kNoise; they need only their lowest octave.
class WorldScan {
public:
    const std::vector<Site> &run(const WorldNoise &noise0, const WorldNoise &noise1);

private:
    SideTable a_, b_;
    std::vector<Site> found_, sites_;

    void pair_up();
    void look_around(int x, int z, int shift_x, int shift_z);
    void thin_out();
};

}  // namespace scan
