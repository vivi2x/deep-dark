#include "card_scan.hpp"
#include <algorithm>
#include <cmath>

namespace places {

CardTables::CardTables(const Calibration &first_pass) {
    for (int c = 0; c < K_TILES * kTileCentres; c++)
        centre_b.push_back(uint16_t(rounded(side_b_phase(int64_t(c + K_FIRST_CENTRE) * kCentreStep), kCentreShift)));
    for (int t = 0; t < K_TILES; t++) phase_b.push_back(side_b_phase((int64_t(t) * K_TILE_POINTS + K_FIRST_POINT) * kPoint));
    std::vector<HalfSpace> half_spaces = half_spaces_around(first_pass, kHalfSpaces);
    half_spaces.resize(kHalfSpaces);                      // one without weights holds every place
    packing.side = 0;
    for (const int n : first_pass.order) {
        if (!rule_table().needs(noise_of(n))) continue;
        MeanRow &mean = means.emplace_back(MeanRow{table_start<means_per_side>(n, 0), table_start<means_per_side>(n, 1),
                                                   means_per_side(n), level_shift(n), first_pass.least[n], first_pass.most[n], {}});
        for (size_t h = 0; h < kHalfSpaces; h++) mean.weight[h] = half_spaces[h].weight[n];
        packing.side = std::max(packing.side, mean.side);
    }
    for (size_t h = 0; h < kHalfSpaces; h++) {
        double square = 0;
        for (const int32_t weight : half_spaces[h].weight) square += double(weight) * weight;
        packing.step[h] = std::max(1, int(std::ceil(std::sqrt(square) * kPackedReach / kTop)));
        packing.base[h] = (half_spaces[h].least - packing.step[h] * kTop) >> 1;
    }
    packed = size_t(packing.side) * size_t(packing.side) * 3 + size_t(packing.side / kTileCentres) * size_t(packing.side / kTileCentres);
    good = first_pass.good;
    for (int n = 0; n < kMeans; n++)
        for (int value = INT16_MIN; value <= INT16_MAX; value++) entries.push_back(first_pass.entry(n, int16_t(value)));
    part.assign(&kCellParts.part[0][0], &kCellParts.part[0][0] + kNoises * kValues);
    point_value = point_values();
    weights.resize(3 * kMostWeights);
    std::copy(kWindowWeights<1>.begin(), kWindowWeights<1>.end(), weights.begin());
    std::copy(kWindowWeights<2>.begin(), kWindowWeights<2>.end(), weights.begin() + kMostWeights);    // smooth noises need it for their means too
    if constexpr (kFirstLook >= 4) std::copy(kWindowWeights<4>.begin(), kWindowWeights<4>.end(), weights.begin() + 2 * kMostWeights);
    worldgen::World any(0);
    const WorldOctaves world(any);
    octaves = world.octaves.size(), axis = world.axis.size();
    for (int n = 0; n < kNoises; n++)                     // the largest octave of a side goes straight into the points
        for (int s = 0; s < 2 && rule_table().needs(n); s++)
            for (int k = world.first[n][s] + 1; k < world.end[n][s]; k++)
                sums = std::max(sums, size_t(world.octaves[size_t(k)].period) * size_t(world.octaves[size_t(k)].period));
    sums = std::max(sums, size_t(1));                     // cards make no empty buffers
}

WorldOctaves::WorldOctaves(worldgen::World &world) {
    for (int n = 0; n < kNoises; n++)
        for (int s = 0; s < 2 && rule_table().needs(n); s++) {
            first[n][s] = int(octaves.size());
            const int spacing = kPoint << point_shift(n);
            for (const auto &[lattice, frequency, weight] : octaves_of(world.noise(kOrder[n]), n, s)) {
                const double step = spacing * frequency;
                CardOctave &out = octaves.emplace_back();
                const worldgen::Slice &ground = lattice->ground;
                out = {int(256 / step), int(axis.size()), ground.layer, float(ground.rest), float(ground.fade), weight, {}};
                std::ranges::copy(lattice->permutation, out.permutation);
                for (const double offset : {lattice->origin.x, lattice->origin.z})
                    for (int i = 0; i < out.period; i++) {
                        const double at = offset + i * step, cell = std::floor(at);
                        axis.push_back({float(at - cell), int(cell) & 255});
                    }
            }
            end[n][s] = int(octaves.size());
        }
}

// Bit for bit the tables of build_tables() in place_scan.hpp.
void CardScan::build_tables(const WorldOctaves &world) {
    upload(world);
    for (int n = 0; n < kNoises; n++)
        for (int s = 0; s < 2 && rule_table().needs(n); s++) {
            const int points = table_start<points_per_side>(n, s), shift = point_shift(n);
            int finer_side = 0;
            for (int k = world.end[n][s] - 1; k >= world.first[n][s]; k--) {
                const int period = world.octaves[size_t(k)].period;
                add_octave(k, period, finer_side, k & 1, k == world.first[n][s] ? points : -1);
                finer_side = period;
            }
            const int raw = is_soft(n) ? table_start<means_per_side>(kMeans - 1, s) : -1;
            const auto means_of = [&](int mean) {
                window_means({points, points_per_side(n), table_start<means_per_side>(mean, s), means_per_side(mean), kCentre >> shift,
                              kRadius >> shift, mean << 16, raw, mean != n}, shift);
            };
            means_of(n);
            if (is_soft(n)) means_of(kMeans - 1);
        }
    pack_means();
}

void CardScan::run(const WorldOctaves &world, int32_t min_share, const std::function<bool()> &stopped,
                   std::vector<Place> &found, ScanCounts &counts) {
    std::lock_guard lock(mutex_);
    if (stopped()) return;
    begin();
    try {
        scan(world, min_share, stopped, found, counts);
    } catch (...) {
        finish();                                         // it may still read the world, which goes away now
        throw;
    }
}

void CardScan::scan(const WorldOctaves &world, int32_t min_share, const std::function<bool()> &stopped,
                    std::vector<Place> &found, ScanCounts &counts) {
    build_tables(world);
    // Waiting for a launch costs a busy thread about 2 ms, so a launch takes many tiles, and fewer if a list cannot hold those it finds.
    constexpr uint32_t kTiles = uint32_t(K_TILES) * uint32_t(K_TILES), kMostTiles = 1 << 26;
    std::vector<Found> best;
    for (uint32_t first = 0, launched, most = kMostTiles; first < kTiles && (!first || !stopped()); first += launched) {
        launched = std::min(most, kTiles - first);
        unsigned tiles = first_pass(first, launched);
        if (tiles > unsigned(K_LIST)) {
            most /= 2, launched = 0;
            continue;
        }
        int list = 0;
        const auto stage = [&]<int Spacing>() {
            if (Spacing > kFirstLook || !tiles) return;
            counts.looks[std::countr_zero(unsigned(Spacing))] += tiles;
            tiles = share(Spacing, list, tiles, min_share - kLookError<Spacing>);
            list ^= 1;
        };
        stage.template operator()<4>(), stage.template operator()<2>(), stage.template operator()<1>();
        best.resize(tiles);
        if (tiles) read(list, best);
        for (const Found &f : best)
            found.push_back({f.share, {(int(f.tile % K_TILES) - kEndTile) * kTile + int(f.centre % kTileCentres) * kCentreStep,
                                       (int(f.tile / K_TILES) - kEndTile) * kTile + int(f.centre / kTileCentres) * kCentreStep}});
    }
}

#ifndef WITH_CUDA
std::unique_ptr<CardScan> open_cuda_scan(int, const Calibration *) { return nullptr; }
#endif
#ifndef WITH_OPENCL
std::unique_ptr<CardScan> open_opencl_scan(int, const Calibration *) { return nullptr; }
#endif

}  // namespace places
