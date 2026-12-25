#include "pair_scan.hpp"
#include "searcher.hpp"

namespace places {

SiteFinder::SiteFinder(CardScan *) : scan_(std::make_unique<scan::PairScan>()) {}
SiteFinder::~SiteFinder() = default;

const std::vector<Place> &SiteFinder::run(worldgen::World &world, double min_share, const std::function<bool()> &stopped) {
    constexpr int kStarts = Searcher::kStarts, kAll = kStarts * kStarts;
    // Most sites have hardly any of the biome. So the starts are looked at in an order that spreads the first ones over all of
    // them, and a site is dropped once it is more than kBehind starts behind the share.
    constexpr int kScatter = 31, kBehind = 2;
    static_assert(kAll == 81);                            // kScatter reaches every start
    places_.clear();
    const auto &sites = scan_->run(world.low_octaves(biome::kNoise[0].noise, 1),
                                   world.low_octaves(biome::kNoise[1].noise, 1));
    if (sites.empty()) return places_;
    const FastCells cells(world);
    for (const scan::Site &site : sites) {
        if (stopped()) return places_;
        const Place place{0, {site.x, site.z}};
        int counted = 0;
        for (int from = 0; from < kAll && counted + kBehind >= min_share * from; from += simd::kLanes) {
            const int n = std::min(simd::kLanes, kAll - from);
            int x[simd::kLanes] = {}, z[simd::kLanes] = {};
            for (int i = 0; i < n; i++) {
                const int start = (from + i) * kScatter % kAll;
                const Point p = Searcher::start(place, start % kStarts, start / kStarts);
                x[i] = p.x, z[i] = p.z;
            }
            counted += std::popcount(unsigned(cells.rough(x, z, n).counted));
        }
        const double share = double(counted) / kAll;
        if (counted && share >= min_share) places_.push_back({int32_t(std::ldexp(share, kShareBits)), place.at});
    }
    std::stable_sort(places_.begin(), places_.end(), [](const Place &a, const Place &b) { return a.share > b.share; });
    return places_;
}

}  // namespace places
