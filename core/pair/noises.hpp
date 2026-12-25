#pragma once
// The constants of biome.hpp for a pair of noises whose lowest octaves decide where the biome is large. gate.hpp says how the
// numbers are used.
#include "noise.hpp"
#include <array>
#include <limits>

namespace biome {

// A Gaussian blur, cut off at 3.5 lattice units, and the lattice columns that it needs.
struct Blur {
    int columns;
    float falloff;                                        // 1 / (2 sigma^2) in half units
};

// kNoise[2]: the two noises whose lowest octaves decide where the biome is large. Lattice units of the first one are as large
// as those of the second, or twice as large.
struct ClimateNoise {
    worldgen::NoiseId noise;
    float weight;                                         // in the amplitude and in the score of a site; negative: low values are wanted
    Blur scan_blur;                                       // of the world scan
    float max_phase = 1;                                  // sum of both sides' distances of the lowest octave from the cell middle;
                                                          // 1: no such test, only for the second noise
};

// kGateBlur[2], for a soft maximum only: how the gate reads each noise.
struct GateBlur {
    Blur blur;
    int look_skip;                                        // columns that the gate's first look leaves out at either end of the blur
};

// kScore[]: logarithm of how much likelier than average a seed is to hold a large place. The terms are the two sides'
// distances (0 to 1) of an octave from the middle of its lattice cell.
struct ScoreTerm {
    worldgen::NoiseId noise;
    int octave;                                           // of the noise, 0 = the lowest
    float linear, square;                                 // weights of the distance and of its square
};

// Other constants of the gate:
//   kMinScore         lowest score; kScorePass is the share of the seeds that reach it after the phase test
//   kSharpness        0: the amplitude of box_amplitude.hpp; else a soft maximum (gate.hpp)
//   kMinSideA         what side A must reach before side B is worked out: of a soft maximum, in its first look
// How much the sides' lattice columns vary (box_amplitude.hpp):
//   kMinSpreadA, kMinSpreads   least spread of side A, and of both sides together: quick looks before the amplitudes. A soft
//                              maximum has them only if kMinSpreads is set
//   kMinSideAAndSpreadB        only for kSharpness 0: what side A's amplitude and side B's spread must reach together before
//                              side B's amplitude
// For all again:
//   kLowestAmplitude  lowest cut of the gate
// A soft maximum has these too:
//   kGateBlur         see above
//   kGateScale        integer steps per noise unit in the gate's 16-bit tables. More steps round less; how many fit depends
//                     on kNoise, and the build checks it
//   kLookGain         the looks of both sides read at most this far below the amplitude
//   kFinerGain        whole lattice units read at most this far below half units

constexpr float kOpen = 9;                                // no bound, also in a shape.hpp: -kOpen as `low`, kOpen as `high`

}  // namespace biome

// What a biome.hpp may leave out.
namespace biome_defaults {
constexpr std::array<biome::ScoreTerm, 0> kScore{};
constexpr float kMinScore = -std::numeric_limits<float>::infinity(), kScorePass = 1;
constexpr float kSharpness = 0, kMinSpreadA = 0, kMinSpreads = 0, kMinSideAAndSpreadB = 0;
constexpr biome::GateBlur kGateBlur[2] = {{{7, 1.f / 8}, 1}, {{7, 1.f / 8}, 1}};
constexpr float kGateScale = 14000.f;
constexpr float kLookGain = 0, kFinerGain = 0;
}
namespace biome { using namespace biome_defaults; }
