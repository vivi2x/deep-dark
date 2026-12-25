#pragma once
// Scores the whole world on half lattice units from the lowest octaves of biome::kNoise alone, blurred about as widely as a
// record place: their weighted sum. Side A of both octaves repeats every 256 lattice units. Side B has a slightly longer period,
// so each shift of a side-A cell meets another side-B cell, and two small tables describe the world.
#include "smooth_table.hpp"
#include "world.hpp"

namespace scan {

constexpr int kSide = 512, kPlane = 256 * 256;            // half units in a period; those of one parity

struct Site { float score; int x, z; };                   // position in quarts

// One side's part of the sum on all half units.
struct PeriodTable {
    std::vector<uint16_t> cell = std::vector<uint16_t>(4 * kPlane);
    uint16_t row_max[kSide], max;                         // maximum over z per x, and of all

    void build(const worldgen::Lattice &p0, const worldgen::Lattice &p1);
};

// The best sites, at least kSiteSpacing quarts apart, best first. The noises are those of biome::kNoise; they need only their
// lowest octave.
class PairScan {
public:
    const std::vector<Site> &run(const worldgen::WorldNoise &noise0, const worldgen::WorldNoise &noise1);

private:
    PeriodTable a_, b_;                                   // one per side
    std::vector<Site> raw_, sites_;

    void pair_up(const PeriodTable &side, const PeriodTable &other, bool side_is_a);
    void thin_out();
};

}  // namespace scan
