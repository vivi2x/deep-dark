#include "pair_scan.hpp"
#include "meetings.hpp"
#include "pair/gate.hpp"                                // not the one beside this file

namespace scan {

namespace {

// Half a lattice unit in quarts.
constexpr int kCell = 1 << (-worldgen::kNoiseTable[biome::kNoise[0].noise].level[0].octave - 1);
constexpr int kPeriod = kCell * kSide;
constexpr float kScale = 20000;                           // steps per noise unit: an entry is value * kScale + kBias
constexpr int kBias = 40000;
static_assert((gate::size_of(gate::kWeight[0]) + gate::size_of(gate::kWeight[1])) * kScale < 65535 - kBias);    // entries have 16 bits
constexpr int kNeed = int(biome::kMinSite * kScale) + 2 * kBias;    // sum of both sides' entries that a site needs

// One plane per parity, so that a column along z is contiguous within a plane.
int cell_index(int i, int j) { return ((i & 1) * 2 + (j & 1)) * kPlane + (i >> 1) * 256 + (j >> 1); }
// Where the two sides meet, the same in every world: for each row (or column) of either side those of the other that it meets
// inside the world, with the position in quarts. A position is one of side A, on whole multiples of kCell; side B is there at
// its nearest half unit.
struct Meeting { int row, at; };
struct Meetings {
    std::vector<Meeting> of_a[kSide], of_b[kSide];

    Meetings() {
        for (int i = 0; i < kSide; i++) {
            const Shifts shifts = shifts_of(i * kCell, kPeriod);
            for (int k = shifts.first; k <= shifts.last; k++) {
                const int at = i * kCell + k * kPeriod, j = side_b_half(at, kCell) & (kSide - 1);
                of_a[i].push_back({j, at});
                of_b[j].push_back({i, at});
            }
        }
    }
};
const Meetings kMeetings;

}  // namespace

void PeriodTable::build(const worldgen::Lattice &p0, const worldgen::Lattice &p1) {
    smooth::NoiseSlice<0, biome::kNoise[0].scan_blur> slice0(p0, gate::kWeight[0], kScale);
    smooth::NoiseSlice<1, biome::kNoise[1].scan_blur> slice1(p1, gate::kWeight[1], kScale);
    for (int parity = 0; parity < 4; parity++) {
        const float bias0 = slice0.build(parity >> 1, parity & 1), bias1 = slice1.build(parity >> 1, parity & 1);
        const uint16_t offset = uint16_t(int(std::floor(float(kBias) - (bias0 + bias1) * kScale + .5f)));    // sums wrap around
        for (int x = 0; x < 256; x++) {
            uint16_t *line = &cell[size_t(parity) * kPlane + size_t(x) * 256];
            uint16_t half[2][128] = {};
            for (int odd = 0; odd < 2; odd++) {
                slice0.template add_half_column<0>(x, odd, half[odd]);
                slice1.template add_half_column<0>(x, odd, half[odd]);
            }
            for (int z = 0; z < 256; z++) line[z] = uint16_t(half[z & 1][z >> 1] + offset);
            row_max[2 * x + (parity >> 1)] = 0;
        }
    }
    for (int i = 0; i < kSide; i++)
        for (int odd = 0; odd < 2; odd++) {
            const uint16_t *line = &cell[cell_index(i, odd)];
            row_max[i] = std::max(row_max[i], *std::max_element(line, line + 256));
        }
    max = *std::max_element(row_max, row_max + kSide);
}

// Of two entries that reach the need together, one brings at least half of it. So only the cells of either side from half on
// look for partners.
void PairScan::pair_up(const PeriodTable &side, const PeriodTable &other, bool side_is_a) {
    const auto &meetings = side_is_a ? kMeetings.of_a : kMeetings.of_b;
    constexpr int kHalf = (kNeed + 1) / 2;
    const int least = std::max(kNeed - other.max, kHalf);    // for a cell to have partners at all
    for (int i = 0; i < kSide; i++) {
        if (side.row_max[i] < least) continue;
        for (int j = 0; j < kSide; j++) {
            const int entry = side.cell[cell_index(i, j)], rest = kNeed - entry;    // rest: what its partner must bring
            if (entry < least) continue;
            for (const auto &[row, x] : meetings[i]) {
                if (other.row_max[row] < rest) continue;
                for (const auto &[column, z] : meetings[j]) {
                    const int partner = other.cell[cell_index(row, column)];
                    if (partner < rest) continue;
                    if (!side_is_a && partner >= kHalf) continue;    // found from side A already
                    raw_.push_back({float(entry + partner - 2 * kBias) / kScale, x, z});
                }
            }
        }
    }
}

const std::vector<Site> &PairScan::run(const worldgen::WorldNoise &noise0, const worldgen::WorldNoise &noise1) {
    raw_.clear();
    a_.build(noise0.level[0].side[0], noise1.level[0].side[0]);
    b_.build(noise0.level[0].side[1], noise1.level[0].side[1]);
    pair_up(a_, b_, true);
    pair_up(b_, a_, false);
    thin_out();
    return sites_;
}

// A biome's sites can be very many here, and only the best are searched.
void PairScan::thin_out() { pick_sites(raw_, biome::kSiteSpacing, 2000, sites_); }

}  // namespace scan
