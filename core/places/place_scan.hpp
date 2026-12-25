#pragma once
// Finds the places of a world where the biome has a large share of a Gaussian window (sigma 180 quarts * kWide):
//   1. first pass   at the window centres, the expected share from the window means of the noises
//   2. looks        the share at the 16 centres of a tile from every kFirstLook-th point, then from twice as many along each axis
//   3. share        the same from all points: the rule itself, integers only, so every device finds the same
// With a kSoft it is the expected share: a point counts 0 to 255.
// The best centre of a tile is a place.
#include "calibration.hpp"
#include "flood.hpp"
#include <bit>
#include <functional>
#include <type_traits>

namespace places {

constexpr int kTileCentres = 4;                           // along one axis
constexpr int kTile = kTileCentres * kCentreStep;         // quarts
constexpr int kShareBits = 30;                            // a share of 1 is 2^30
constexpr int kPointBits = kSoftNoise < 0 ? 0 : 8;        // of what a point counts; the sums along x lose them again
constexpr int kReach = worldgen::kBorder - int(600 * biome::kWide);   // places closer to the border are cut off by it anyway
constexpr int kEndTile = kReach / kTile;                  // tiles -kEndTile to kEndTile - 1 along each axis

constexpr int kPeriodTiles = kPeriod / kTile, kPeriodCentres = kPeriodTiles * kTileCentres;

// Side B's phase -> its window centre or point, and the phase between two points.
constexpr int kCentreShift = 32 - std::countr_zero(unsigned(kPeriod / kCentreStep)), kPointShift = 32 - std::countr_zero(unsigned(kSide));
constexpr uint32_t rounded(uint32_t phase, int shift) { return (phase + (1u << (shift - 1))) >> shift; }
template <int Spacing> constexpr uint32_t kPhaseStep = uint32_t((uint64_t(Spacing) << kPointShift) * 337 / 331);

// Largest error allowed for a look at every Spacing-th point. The expected share (kSoft) varies less.
constexpr double kFirstError = kSoftNoise < 0 ? .09 : .03, kNextError = kSoftNoise < 0 ? .04 : .03;
template <int Spacing> constexpr int32_t kLookError =
    Spacing == 1 ? 0 : int32_t((Spacing == kFirstLook ? kFirstError : kNextError) * (1 << kShareBits));

// What a point's value adds to its cell number, for the sum of both sides in steps of 16. The noise of kSoft adds nothing.
constexpr int kValues = 4096;
using CellPart = std::conditional_t<(kCells > 1 << 16), uint32_t, uint16_t>;
struct CellParts {
    CellPart part[kNoises][kValues];
    int16_t from[kNoises][kMostBounds];                   // the same as bounds: the lowest value of each level above 0
    CellParts();
    int operator()(int noise, int value) const { return part[noise][std::clamp((value + 32768) >> 4, 0, kValues - 1)]; }
};
extern const CellParts kCellParts;
static_assert(kSoftNoise < 0 || !kDepth, "kSoft is for the bounds at the surface");

// What a point counts, by its cell number: 1 in the biome, else 0. With a kSoft that is only the number of a row; the rows lie
// behind the cells, one for each set of levels that the noise of kSoft may have there, and give the chance of such a level,
// 0 to 255, by the value from its tables in steps of 16.
std::vector<uint8_t> point_values();

// The tables of a world that a scan reads, with the window means as entries of the first pass. Incomplete once stopped() is true.
void build_tables(worldgen::World &world, const Calibration &first_pass, const std::function<bool()> &stopped,
                  SideTable (&side)[kMeans][2]);

struct Place { int32_t share; Point at; };

struct ScanCounts { uint64_t looks[3] = {}; };            // tiles whose share was taken from every 1st, 2nd and 4th point

class CardScan;

class PlaceScan {
public:
    // A graphics card for all stages, or null for the processor. The card must have been opened with the same first pass.
    explicit PlaceScan(CardScan *card = nullptr, const Calibration &first_pass = calibration()) { use(card, first_pass); }
    void use(CardScan *card, const Calibration &first_pass) { card_ = card, first_pass_ = &first_pass; }    // from the next run on
    // Places with at least this share, best first, and none closer than 400 * kWide quarts to a better one. stopped() is asked
    // now and then; the result is incomplete once it is true.
    const std::vector<Place> &run(worldgen::World &world, double min_share, const std::function<bool()> &stopped);
    ScanCounts counts;                                    // of the last run

private:
    friend struct PlaceScanTest;                          // tests/compare_scan.cpp
    const RuleTable &rule_ = rule_table();
    const std::vector<uint8_t> point_value_ = point_values();
    CardScan *card_;
    const Calibration *first_pass_;
    // For the processor; a card makes tables of its own.
    SideTable side_[kMeans][2];                           // the last one has only means if it is the variance
    // For the first pass. Side B's tables hold it as it lies there for the shift that is being scanned.
    //   low, high  [tile row or, for side B, means row][tile]: the lowest and highest entry of a side among a tile's centres
    //   entries_b  [means row][centre]
    struct Bounds { std::vector<int16_t> low, high; };
    Bounds reach_of_b_[kMeans], tiles_[kMeans][2];        // reach_of_b_: for a tile that starts at each entry of side B
    std::vector<int16_t> entries_b_[kMeans];
    uint32_t column_b_[kPeriodCentres];                   // before it is wrapped to the noise's table
    int8_t score_up_to_[kMeans][kLevels], score_from_[kMeans][kLevels];    // the highest score of the levels up to / from one
    std::vector<Place> found_, places_;

    bool prepare(worldgen::World &world, const std::function<bool()> &stopped);    // false if stopped
    void prepare_bounds(int mean);
    void place_side_b(int mean);
    void place_shift(int first_tile);                     // side B for the period of tiles from first_tile on
    void test_row(int tile_z, bool (&passed)[kPeriodTiles]) const;    // the first pass over a row of these tiles
    void test_tiles(int tile_z, int8_t (&smooth)[kPeriodTiles], int8_t (&all)[kPeriodTiles]) const;
    void test_centres(int row, const int8_t (&smooth)[kPeriodTiles], const int8_t (&all)[kPeriodTiles], bool (&passed)[kPeriodTiles]) const;
    static constexpr int kEndShift = kEndTile / kPeriodTiles + 1;     // the world has periods -kEndShift to kEndShift - 1
    static std::pair<int, int> tiles_of_shift(int first_tile);        // those of them that lie in the world: first and end
    void scan_shift(int first_tile, int32_t min_share, const std::function<bool()> &stopped);
    void take_tile(int x, int z, int32_t min_share);      // the looks at a tile; a place of at least this share goes to found_
    Place look(int x, int z, int spacing) const;          // best_centre from every spacing-th point, for the test
    template <int Spacing> void share_tile(int x, int z, int32_t min_share);
    template <int Spacing> struct Points;
    template <int Spacing> void fetch_tile(int x, int z) const;
    template <int Spacing> Place best_centre(int x, int z) const;
    void thin_out(const std::function<bool()> &stopped);
};

}  // namespace places
