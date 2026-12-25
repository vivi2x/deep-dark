#pragma once
// Half-spaces around the good combinations of a first pass, for the cards. A half-space is a weighted sum of the window means that
// is at least `least` in every good combination. Such a sum is one of side A plus one of side B, so a single number per side tests
// all means of a place at once, and few of the places that a half-space lets through are not good.
#include "calibration.hpp"

namespace places {

struct HalfSpace {
    int32_t weight[kMeans];
    int32_t least;                                        // of the weighted sum of both sides' entries
};
// At most `most` of them, each chosen to rule out as many random places as it can of those that the ones before let through.
std::vector<HalfSpace> half_spaces_around(const Calibration &first_pass, int most);

}  // namespace places
