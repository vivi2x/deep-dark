#pragma once
// Finds the places of a world for a biome with a kNoise: where the lowest octaves of its two noises together are high enough
// (pair_scan.hpp), and enough of the points from which the flood fills start have the biome. The other noises get their say
// only there. A world takes a processor milliseconds, so no graphics card is needed.
#include "place_scan.hpp"
#include <memory>

namespace scan { class PairScan; }

namespace places {

class SiteFinder {
public:
    explicit SiteFinder(CardScan * = nullptr);            // the same interface as PlaceScan
    ~SiteFinder();
    // Places with at least this share of the starts, best first.
    const std::vector<Place> &run(worldgen::World &world, double min_share, const std::function<bool()> &stopped);

private:
    const std::unique_ptr<scan::PairScan> scan_;
    std::vector<Place> places_;
};

}  // namespace places
