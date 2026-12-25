#include "tables.hpp"
#include "octave_rows.hpp"
#include <algorithm>

namespace places {

namespace {

// Means of a table over the window around every centre, first along x, then along z.
class WindowMeans {
public:
    WindowMeans(int points, int means, int shift)
        : n_(points), m_(means), centre_(kCentre >> shift), radius_(kRadius >> shift),
          weights_(shift ? kWindowWeights<2>.data() : kWindowWeights<1>.data()), wrapped_(n_ + 2 * radius_), across_(size_t(n_) * m_) {}
    void add_row(int j, const int16_t *row) {
        for (int i = 0; i < n_ + 2 * radius_; i++) wrapped_[i] = row[(i - radius_) & (n_ - 1)];
        for (int c = 0; c < m_; c++) {
            int32_t mean = 1 << 14;
            for (int k = 0; k <= 2 * radius_; k++) mean += int32_t(wrapped_[c * centre_ + k]) * weights_[k];
            across_[size_t(j) * m_ + c] = int16_t(mean >> 15);
        }
    }
    void finish(Table &out) const {
        const int m = m_;                                 // a copy: the compiler has to see that writing to `mean` leaves it alone
        out.resize(size_t(m) * m);
        std::vector<int32_t> mean(m);
        for (int d = 0; d < m; d++) {
            std::fill(mean.begin(), mean.end(), 1 << 14);
            for (int k = 0; k <= 2 * radius_; k++) {
                const int16_t *row = &across_[size_t((d * centre_ + k - radius_) & (n_ - 1)) * m];
                const int16_t weight = weights_[k];
                for (int c = 0; c < m; c++) mean[c] += int32_t(row[c]) * weight;
            }
            for (int c = 0; c < m; c++) out[size_t(d) * m + c] = int16_t(mean[c] >> 15);
        }
    }

private:
    const int n_, m_, centre_, radius_;
    const int16_t *const weights_;
    std::vector<int16_t> wrapped_, across_;               // across_[row][centre]: means along x
};

}  // namespace

std::vector<SideOctave> octaves_of(const worldgen::WorldNoise &noise, int noise_index, int side) {
    constexpr float kSmallest = .004f;                    // octaves below it that are finer than the points change nothing
    const int spacing = kPoint << point_shift(noise_index);
    std::vector<SideOctave> octaves;
    for (int k = 0; k < (is_soft(noise_index) ? biome::kSoft.octaves : noise.levels); k++) {
        const worldgen::LevelSpec &level = noise.spec().level[k];
        const float weight = float(noise.spec().factor * level.weight);
        if (spacing * level.frequency <= 1 || weight >= kSmallest)
            octaves.push_back({&noise.level[k].side[side], level.frequency, weight});
    }
    return octaves;
}

void build_side(const worldgen::WorldNoise &noise, int noise_index, int side, SideTable &out) {
    const int n = points_per_side(noise_index), m = means_per_side(noise_index), shift = point_shift(noise_index);
    out.points_side = n, out.means_side = m;
    out.points.resize(size_t(n) * n);

    std::vector<OctaveRows> octaves;
    for (const auto &[lattice, frequency, weight] : octaves_of(noise, noise_index, side))
        octaves.emplace_back(*lattice, frequency, weight, kPoint << shift);
    const SumRows sum(octaves);
    WindowMeans means(n, m, shift);
    std::vector<float> line(n);
    for (int j = 0; j < n; j++) {
        sum.row(j, line.data());
        int16_t *row = &out.points[size_t(j) * n];
        for (int i = 0; i < n; i++) row[i] = int16_t(std::lrintf(std::clamp(line[i] * kValueScale, -32767.f, 32767.f)));
        means.add_row(j, row);
    }
    means.finish(out.means);
}

void build_variance(const SideTable &from, SideTable &out) {
    const int n = from.points_side, m = out.means_side = from.means_side;
    WindowMeans squares(n, m, point_shift(kSoftNoise));
    std::vector<int16_t> row(n);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) row[i] = int16_t(square_of(from.points[size_t(j) * n + i]));
        squares.add_row(j, row.data());
    }
    squares.finish(out.means);
    for (size_t i = 0; i < out.means.size(); i++) out.means[i] = int16_t(out.means[i] - square_of(from.means[i]));
}

}  // namespace places
