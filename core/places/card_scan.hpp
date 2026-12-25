#pragma once
// The place scan on a graphics card: the stages of place_scan.hpp with the same integers, so it finds the same places. The
// kernels are in scan.cl, for OpenCL and CUDA.
#include "half_spaces.hpp"
#include "place_scan.hpp"
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>

namespace places {

// Cards that are there but cannot take the scan, for tests/.
inline int broken_cards = 0;

struct Found { uint32_t tile; int32_t share; uint32_t centre; };    // tiles row by row from the north-west corner, centres 0 to 15

constexpr int kHalfSpaces = 4;

// A mean of the first pass: where its tables of side A and side B start, their length along an axis, its level_shift(), the least
// and most of the sum, and its weight in each half-space.
struct MeanRow { int32_t start_a, start_b, side, digit, least, most, weight[kHalfSpaces]; };

// The first pass tests all half-spaces of half_spaces.hpp together, in words with a field of 8 bits for each: the steps of a side's
// weighted sum above `base`, cut to 0 .. kTop. Adding the words of side A and side B carries nothing from field to field. The two
// fields of a weighted sum s add up to floor((s - 2 base) / step) or one less, and base is such that this is at least kTop - 1 for
// every place in the half-space. A side cut at kTop is enough by itself, and one cut at 0 adds too much, so no such place is lost.
// There is a word for each centre of side A, then of side B, `side` along an axis. Behind them lie those of whole tiles, with the
// highest value of each field among a tile's centres: side B's for a tile that starts at each entry, then side A's.
struct Packing { int32_t side, base[kHalfSpaces], step[kHalfSpaces]; };
// pack_tiles runs in groups of 256 words, one for each 4 x 4 centres of a side.
static_assert([] { for (int n = 0; n < kMeans; n++) if (means_per_side(n) < 64) return false; return true; }());
constexpr int kTop = 63;
constexpr int kPackedReach = 6 * kLevelSteps;             // what a field tells apart of a side's entry, for a single mean of weight 1

// What the kernels build a world's tables from: one octave of a side, and where a point lies in its lattice along one axis.
struct AxisPoint { float fraction; int32_t cell; };
struct CardOctave {
    int32_t period, axis;                                 // points; index of its first AxisPoint: `period` along x, then along z
    int32_t layer;                                        // layer, rest, fade: the lattice's ground
    float rest, fade, weight;
    uint8_t permutation[256];
};
struct WorldOctaves {
    std::vector<CardOctave> octaves;                      // those of a side one after the other, the largest one first
    std::vector<AxisPoint> axis;
    int first[kNoises][2], end[kNoises][2];               // in `octaves`
    explicit WorldOctaves(worldgen::World &world);
};
// Window means of one side. raw: where the means of the noise of kSoft lie before they become entries, or -1; the variance needs
// them, and takes their place.
struct MeansJob { int32_t points, side, means, means_side, centre, radius, entries, raw, squares; };

// Tables of all noises lie in one array, side A before side B.
template <int (*Side)(int)> constexpr int table_start(int noise, int side) {
    int start = 0;
    for (int n = 0; n < noise; n++) start += 2 * Side(n) * Side(n);
    return start + side * Side(noise) * Side(noise);
}
constexpr int kAllPoints = table_start<points_per_side>(kNoises - 1, 2), kAllMeans = table_start<means_per_side>(kMeans - 1, 2);

// Constants of scan.cl. `NOISE(n)` lines come once per noise, in kOrder.
constexpr int K_TILES = 2 * kEndTile;                     // along one axis
constexpr int K_FIRST_CENTRE = -kEndTile * kTileCentres, K_CENTRE = kCentre, K_RADIUS = kRadius;
constexpr int K_TILE_POINTS = kTileCentres * kCentre, K_FIRST_POINT = -kEndTile * K_TILE_POINTS - kRadius;
constexpr int K_VALUES = kValues, K_CELLS = kCells, K_SOFT_NOISE = kSoftNoise, K_POINT_BITS = kPointBits;
constexpr int K_POINT_SHIFT = kPointShift, K_LEVEL_BITS = kLevelBits, K_LEVEL_SHIFT = std::countr_zero(unsigned(kLevelSteps));
constexpr int K_VALUE_SCALE = int(kValueScale);
constexpr int K_LIST = 1 << 23;                           // tiles that a list can hold
constexpr int K_GROUP_TILES = 2048;                       // per work-group of the first pass
constexpr int K_HALF_SPACES = kHalfSpaces, K_TOP = kTop;
constexpr int K_PHASE_STEP_1 = int(kPhaseStep<1>), K_PHASE_STEP_2 = int(kPhaseStep<2>), K_PHASE_STEP_4 = int(kPhaseStep<4>);
#define NOISE(n) \
    constexpr int K_POINTS_SIDE_##n = points_per_side(n), K_SMOOTH_##n = point_shift(n), \
                  K_POINTS_A_##n = table_start<points_per_side>(n, 0), K_POINTS_B_##n = table_start<points_per_side>(n, 1);
NOISE(0) NOISE(1) NOISE(2) NOISE(3) NOISE(4)
#undef NOISE

// What the kernels read and what is the same for every world.
struct CardTables {
    std::vector<uint16_t> centre_b;                       // [centre along an axis]: side B's centre
    std::vector<uint32_t> phase_b;                        // [tile along an axis]: side B's phase at the first point of its windows
    std::vector<MeanRow> means;                           // those that make a difference, in Calibration::order
    Packing packing;
    std::vector<uint32_t> good;                           // Calibration::good
    std::vector<CellPart> part;                           // [noise][value]: CellParts
    std::vector<uint8_t> point_value;                     // point_values()
    std::vector<int16_t> entries;                         // [mean][value + 2^15]: Calibration::entry
    std::vector<int16_t> weights;                         // of the windows with spacing 1, 2 and 4, kMostWeights each
    // Entries of the buffers that every world fills anew: octaves, their AxisPoints, sums of octaves, and packed words.
    size_t octaves, axis, sums = 0, packed;
    static constexpr int kMostWeights = 2 * kRadius + 1;
    explicit CardTables(const Calibration &first_pass);
};

class CardScan {
public:
    virtual ~CardScan() = default;
    virtual std::string name() const = 0;
    // Adds the best centre of every tile with at least this share, in any order. Callers on several threads take turns.
    void run(const WorldOctaves &world, int32_t min_share, const std::function<bool()> &stopped,
             std::vector<Place> &found, ScanCounts &counts);

protected:
    const uint32_t decides_ = rule_table().decides;       // for the shares: which noises make a difference
    virtual void begin() {}
    virtual void finish() noexcept = 0;                   // waits until the card is idle
    // Building the tables. The world must stay until the next first_pass() is through.
    static constexpr int kMostRows = kSide * (kPeriod / kCentreStep);    // means along x
    virtual void upload(const WorldOctaves &world) = 0;
    // Adds this octave to the sum of the finer ones, a tile with finer_side points along an axis (0: none) in buffer 1 - to. The
    // result goes to buffer `to`, or as points to the table that starts at `points` if that is not negative.
    virtual void add_octave(int octave, int period, int finer_side, int to, int points) = 0;
    virtual void window_means(const MeansJob &job, int point_shift) = 0;
    virtual void pack_means() = 0;                        // after all window_means() of a world
    // There are two lists of tiles. Both return the length of the list they wrote: the first pass writes list 0, a look or the
    // share the other list than the one it reads. The first pass may find more than K_LIST tiles; the list is then useless.
    virtual unsigned first_pass(uint32_t first_tile, unsigned tiles) = 0;
    virtual unsigned share(int spacing, int list, unsigned tiles, int32_t min_share) = 0;
    virtual void read(int list, std::vector<Found> &out) = 0;    // out.size() entries

private:
    std::mutex mutex_;
    void build_tables(const WorldOctaves &world);
    void scan(const WorldOctaves &world, int32_t min_share, const std::function<bool()> &stopped, std::vector<Place> &found,
              ScanCounts &counts);
};

// Null if this build or this computer cannot do it. Without a first pass they take calibration(), and only once a card is there.
std::unique_ptr<CardScan> open_cuda_scan(int device, const Calibration *first_pass = nullptr);
std::unique_ptr<CardScan> open_opencl_scan(int device, const Calibration *first_pass = nullptr);
inline std::unique_ptr<CardScan> open_best_scan(const Calibration &first_pass) {
    auto card = open_cuda_scan(-1, &first_pass);
    return card ? std::move(card) : open_opencl_scan(-1, &first_pass);
}

// All cards of a search. A world goes to the one that will be through with it first, so a slow card holds no thread up for long.
class CardPool {
public:
    void add(std::unique_ptr<CardScan> card) { cards_.push_back({std::move(card)}); }
    bool empty() const { return cards_.empty(); }
    template <class Use> auto with_card(Use &&use) {      // use(CardScan *) scans one world
        const Turn turn(*this);
        return use(turn.card.scan.get());
    }

private:
    using Clock = std::chrono::steady_clock;
    struct Card {
        std::unique_ptr<CardScan> scan;
        int worlds = 0;                                   // waiting and in work
        bool warm = false;                                // through a first world; that one may be disturbed and is not timed
        double seconds = 0;                               // per world, a running mean; 0 before the second
        Clock::time_point last_end{};
        // Until a card is through this world. One not yet timed gets one world at a time, the first card all that find no other.
        double wait() const { return seconds > 0 ? (worlds + 1) * seconds : worlds ? HUGE_VAL : 0; }
    };
    struct Turn {
        CardPool &pool;
        Card &card;
        const Clock::time_point start = Clock::now();
        explicit Turn(CardPool &p) : pool(p), card(p.next()) {}
        ~Turn() {
            const std::lock_guard lock(pool.mutex_);
            const auto now = Clock::now();
            const double taken = std::chrono::duration<double>(now - std::max(start, card.last_end)).count();
            if (card.warm) card.seconds = card.seconds > 0 ? .9 * card.seconds + .1 * taken : taken;
            card.warm = true;
            card.last_end = now;
            card.worlds--;
        }
    };
    std::mutex mutex_;
    std::vector<Card> cards_;

    Card &next() {
        const std::lock_guard lock(mutex_);
        Card &card = *std::ranges::min_element(cards_, {}, &Card::wait);
        card.worlds++;
        return card;
    }
};

}  // namespace places
