#include "box_amplitude.hpp"
#include <bit>

namespace gate {

namespace {

// e^x for -87 < x < 88 with a relative error below 0.0002, in a form that compilers vectorise.
inline float fast_exp(float x) {
    const float y = x * 1.44269504f + 127.f;              // power of two, biased as in a float
    const int whole = int(y);
    const float f = y - float(whole);
    return std::bit_cast<float>(whole << 23) * (1.f + f * (.6951786f + f * (.2261726f + f * .0782448f)));
}

// The lowest octave of a noise on one side.
template <int Noise> worldgen::Lattice octave(Fork world, int side) {
    worldgen::Lattice p;
    p.build(side_random<Noise>(world, side));
    return p;
}

// One side of a seed for a soft maximum: the weighted sum of both noises' lowest octaves.
class SoftSide {
public:
    explicit SoftSide(const worldgen::Lattice (&octaves)[2])
        : slice0_(octaves[0], kWeight[0], kScale), slice1_(octaves[1], kWeight[1], kScale) {}

    float look() {
        slice0_.build(0, 0), slice1_.build(0, 0);
        float total = 0;
        for (int x = 0; x < 256; x++) total += half_column<kGateBlur[0].look_skip, kGateBlur[1].look_skip>(x, x & 1);
        return score_of(total, kLookPoints);
    }
    // Takes in the points of one parity.
    void add(int parity) {
        slice0_.build(parity & 1, parity >> 1), slice1_.build(parity & 1, parity >> 1);
        for (int x = 0; x < 256; x++)
            for (int odd = 0; odd < 2; odd++) total_ += half_column<0, 0>(x, odd);
    }
    float score(int points) const { return score_of(total_, points); }

private:
    smooth::NoiseSlice<0, kGateBlur[0].blur> slice0_;
    smooth::NoiseSlice<1, kGateBlur[1].blur> slice1_;
    float total_ = 0;                                     // of the points so far

    template <int Skip0, int Skip1>
    float half_column(int x, int odd) const {
        uint16_t line[128] = {};
        slice0_.template add_half_column<Skip0>(x, odd, line);
        slice1_.template add_half_column<Skip1>(x, odd, line);
        const float bias = slice0_.bias(Skip0) + slice1_.bias(Skip1);
        float value[128], part[8] = {}, sum = 0;
        for (int j = 0; j < 128; j++) value[j] = fast_exp(float(line[j]) * (kSharpness / kScale) - kSharpness * bias);
        for (int j = 0; j < 128; j += 8)
            for (int k = 0; k < 8; k++) part[k] += value[j + k];
        for (float p : part) sum += p;
        return sum;
    }
};

// Amplitude of a seed, or 0 as soon as it cannot reach the cut.
float soft_amplitude(Fork world, float min_amplitude, float slack) {
    const worldgen::Lattice side_a[2] = {octave<0>(world, 0), octave<1>(world, 0)};
    const int spread_a = box::kLooks ? box::spread(side_a) : 0;
    if (spread_a < box::kLeastSpreadA) return 0;
    worldgen::Lattice side_b[2];
    const auto open_b = [&] { side_b[0] = octave<0>(world, 1), side_b[1] = octave<1>(world, 1); };
    if (box::kLooks) {
        open_b();
        if (spread_a + box::spread(side_b) < box::kLeastSpreads) return 0;
    }
    SoftSide a(side_a);
    const float look_a = a.look();
    if (look_a < biome::kMinSideA - slack) return 0;
    if (!box::kLooks) open_b();
    SoftSide b(side_b);
    if (look_a + b.look() < min_amplitude - biome::kLookGain) return 0;
    a.add(0), b.add(0);
    if (a.score(kWholePoints) + b.score(kWholePoints) < min_amplitude - biome::kFinerGain) return 0;
    for (int parity = 1; parity < 4; parity++) a.add(parity), b.add(parity);
    return a.score(kPoints) + b.score(kPoints);
}

float box_amplitude(Fork world, float slack) {
    const worldgen::Lattice side_a[2] = {octave<0>(world, 0), octave<1>(world, 0)};
    const int spread_a = box::spread(side_a);
    if (spread_a < box::kLeastSpreadA) return 0;
    const worldgen::Lattice side_b[2] = {octave<0>(world, 1), octave<1>(world, 1)};
    const int spread_b = box::spread(side_b);
    if (spread_a + spread_b < box::kLeastSpreads) return 0;
    const float a = box::amplitude(side_a);
    if (a < biome::kMinSideA - slack || a + float(spread_b) * box::kSpreadStep < biome::kMinSideAAndSpreadB - slack) return 0;
    return a + box::amplitude(side_b);
}

float gated_amplitude(Fork world, float min_amplitude, float slack, const std::function<bool()> &stopped) {
    if (!phase_fits<0>(world) || !phase_fits<1>(world)) return 0;
    if (phase_score(world) < biome::kMinScore || stopped()) return 0;
    const float amp = kSoft ? soft_amplitude(world, min_amplitude, slack) : box_amplitude(world, slack);
    return amp >= min_amplitude ? amp : 0;
}

}  // namespace

float amplitude_of(uint64_t seed, float min_amplitude) {
    return gated_amplitude(fork_world(Random(seed)), min_amplitude, 0, [] { return false; });
}

float phase_score(Fork world) {
    float score = 0;
    for (const biome::ScoreTerm &term : biome::kScore) {
        const worldgen::NoiseSpec &spec = worldgen::kNoiseTable[term.noise];
        const worldgen::Words octave = worldgen::kOctaveName[spec.level[0].octave + term.octave + 10];
        Random sides = sides_of(world, spec.name);
        for (int side = 0; side < 2; side++) {
            const uint64_t a = sides.next(), b = sides.next();
            const float distance = float(phase_distance(a ^ octave.a, b ^ octave.b)) * 0x1p-31f;
            score += distance * (term.linear + distance * term.square);
        }
    }
    return score;
}

void gate_on_cpu(uint64_t start, uint64_t count, float min_amplitude, std::vector<Seed> &out,
                 const std::function<bool()> &stopped, float slack) {
    min_amplitude -= slack;
    walk(start, count, [&](uint64_t seed, Fork world) {
        const float amp = gated_amplitude(world, min_amplitude, slack, stopped);
        if (amp) out.push_back({seed, amp});
    });
}

}  // namespace gate
