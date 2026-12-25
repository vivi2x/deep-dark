#pragma once
// Searches one world for large areas of the biome, from the place scan down to an exact flood fill. The measurer has the last
// word on sizes.
#include "band_finder.hpp"
#include "card_scan.hpp"
#include "fast_cells.hpp"
#include "gpu/cards.hpp"
#include "search_counters.hpp"
#include "site_finder.hpp"
#include "tile_flood.hpp"
#include <cstdio>
#include <optional>

constexpr char kAreas[] = "places";                       // SearchCounters::areas

struct Patch {
    static constexpr char kHeader[] = "seed,x,z,share,coarse,step4,fine";
    double share = 0;                 // of the biome in the window of the place; with a kNoise in the place's starts
    double coarse = 0, step4 = 0, fine = 0;               // flood fills in blocks^2, 0 if not done
    Point at{};                                           // well inside once fine reaches the candidate size
    std::string line(int64_t seed) const {
        char text[160];
        snprintf(text, sizeof text, "%lld,%d,%d,%.4f,%.0f,%.0f,%.0f", static_cast<long long>(seed), at.x * 4 + 2,
                 at.z * 4 + 2, share, coarse, step4, fine);
        return text;
    }
};

// One per thread.
class Searcher {
public:
    static constexpr bool kPaired = std::size(biome::kNoise) > 0;    // places from the site finder, seeds from the gate of pair/
    static constexpr bool kUsesCard = !kPaired;
    // Bytes that so many threads need at most, about; card: whether one scans the worlds.
    static double memory(int threads, bool card) { return card ? 300e6 + threads * 100e6 : threads * (kPaired ? 100e6 : 350e6); }
    // Before the first Searcher and before open(). False if stopped() has ended it. A biome with a kBand needs the first pass
    // only on a card, and open() sees to that. Without threads (serve=) no world is scanned.
    static bool prepare(int threads, const std::function<bool()> &stopped) {
        if constexpr (kPaired) return true;
        else return !threads || biome::kBand.used() || places::prepare_calibration(threads, stopped);
    }
    // Graphics cards that scan the worlds for all threads.
    using Cards = places::CardPool;
    // Adds this card and returns its name; empty if it cannot do it.
    static std::string open(Cards &cards, const gpu::Card &from) {
        if constexpr (kUsesCard) {
            if (auto card = from.cuda ? places::open_cuda_scan(from.number) : places::open_opencl_scan(from.number)) {
                const std::string name = card->name();
                cards.add(std::move(card));
                return name;
            }
        }
        return {};
    }

    // target() is the size to look for in blocks^2. It is asked before every flood fill, so finds of other threads count at
    // once; infinity ends the search of a world. report() gets every patch whose coarse and 4-quart fills reach their cuts in
    // biome::kSizes.
    Searcher(Cards *cards, SearchCounters &counters, std::function<double()> target, std::function<void(const Patch &)> report)
        : cards_(cards && !cards->empty() ? cards : nullptr), counters_(counters), target_(std::move(target)), report_(std::move(report)) {
        if (cards_ || !biome::kBand.used()) scan_.emplace();
    }

    void search(uint64_t seed);
    // Its second half: flood fills from these places, in this order. Patches seen since start_world() are left out.
    void start_world() { coarse_.clear(), finer_.clear(), measured_.clear(); }
    void search_places(worldgen::World &world, const std::vector<places::Place> &places);

    // The flood fills of a place start from kStarts x kStarts points in its window, since it can hold several patches.
    static constexpr int kStarts = 9, kReach = 9600;      // kReach: how far a fill goes, in quarts
    static Point start(const places::Place &place, int i, int j) {
        constexpr int kSpacing = int(64 * biome::kWide);
        static_assert(kSpacing % biome::kFillStep == 0);
        return {place.at.x + (i - kStarts / 2) * kSpacing, place.at.z + (j - kStarts / 2) * kSpacing};
    }

private:
    Cards *const cards_;                                  // null: the processor scans
    SearchCounters &counters_;
    const std::function<double()> target_;
    const std::function<void(const Patch &)> report_;
    std::optional<std::conditional_t<kPaired, places::SiteFinder, places::PlaceScan>> scan_;
    places::BandFinder band_;                             // in its place without a card, if the biome has a kBand
    static constexpr int kFineStep = std::min(4, biome::kFillStep);
    static constexpr size_t kMostTiles = 1 << 21;         // of the coarse fills: thin biomes have 100,000 places in a world
    TileFlood coarse_{biome::kFillStep}, finer_{kFineStep};    // the fills of this world
    TileFlood exact_{1};                          // those of one patch
    std::vector<double> measured_;                        // sizes of the exact fills in this world
    std::vector<Point> cells_;

    template <class Scan> const std::vector<places::Place> &scan_world(Scan &scan, worldgen::World &world, const std::function<bool()> &stopped) {
        if constexpr (std::is_same_v<Scan, places::PlaceScan>)
            if (cards_) return *cards_->with_card([&](places::CardScan *card) {
                scan.use(card, places::calibration());
                return &scan.run(world, double(biome::kMinShare), stopped);
            });
        return scan.run(world, double(biome::kMinShare), stopped);
    }
    void search_place(const places::FastCells &cells, const places::Place &place);
    void measure(const places::FastCells &cells, const FloodArea &area, Patch &patch);
};
