#pragma once
// Finds the places of a world for a biome with a kBand, when no graphics card does the place scan. Such a biome needs
// temperature and continentalness to stay inside their bounds over a wide area, and nothing else. So every cell of 512 quarts
// gets a score from Gaussian windows over nearly the whole climate:
//   score = weight_c * mean((C - zero_c)^2) + weight_t * mean((T - middle of its range)^2)
// C and T are sums of two sides that repeat, so the means come from small tables per side plus products between the sides:
//   mean((a + b)^2) = mean(a^2) + mean(b^2) + 2 mean(a b),   mean(a b) = product of the means + products of the slopes
// The best cells then get the share of the biome that their window can be expected to hold, from few points first and from
// many at the end.
#include "fast_noise.hpp"
#include "place_scan.hpp"

namespace places {

class BandFinder {
public:
    // Places with at least the share kBand.min_share, best first. stopped() is asked now and then; the result is incomplete once
    // it is true.
    const std::vector<Place> &run(worldgen::World &world, const std::function<bool()> &stopped);

private:
    static constexpr int kOctaves = 4;                    // of continentalness; the smaller ones vary too fast to matter here
    // The values of one side of a noise over its period. A row goes on behind its end with its first points.
    struct Grid {
        static constexpr int kPoints = 2048, kRow = kPoints + 64;
        int step;                                         // quarts between points
        std::vector<float> value;
        const float *at(int i, int j) const { return &value[size_t(j & (kPoints - 1)) * kRow + (i & (kPoints - 1))]; }
    };
    struct Side { Grid t, c; std::vector<int16_t> table; };    // a row of each table in turn
    struct Cell { float score; int x, z; };               // centre in quarts

    Side a_, b_;
    std::vector<Cell> cells_;
    std::vector<Place> places_;

    template <int Shift, int Octaves> static void fill(Grid &grid, const worldgen::FastNoise<Octaves> &noise, int side);
    template <int Index> static void build(Side &side, const worldgen::FastNoise<2> &temperature,
                                          const worldgen::FastNoise<kOctaves> &continentalness);
    template <class F> void each_run(bool others, const std::function<bool()> &stopped, F &&f) const;
    void scan(const std::function<bool()> &stopped);
    template <int Step, int Rows, int Columns> void fetch(int x, int z) const;
    template <int Step, int Parts, int Rows, int Columns> void probabilities(int x, int z, float (&out)[Rows][Columns]) const;
    void keep_best(size_t count);
};

}  // namespace places
