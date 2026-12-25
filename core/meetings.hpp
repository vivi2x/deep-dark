#pragma once
// What the whole-world scans share: where side A of a noise meets side B, and picking the best sites apart from each other.
// Side A repeats every 256 lattice units. Side B is sampled at the coordinate times kSideB, so whatever lies one period of side A
// further on meets another part of side B.
#include "noise.hpp"
#include <algorithm>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace scan {

constexpr int kBorderMargin = 3000;                       // quarts: sites this close to the world border are of no use

// The periods of side A in which place a (quarts, 0 <= a < period) lies far enough inside the world: a + k * period.
struct Shifts { int first, last; };                       // both included
constexpr Shifts shifts_of(int a, int period) {
    constexpr int kLimit = worldgen::kBorder - kBorderMargin;
    return {-((kLimit + a) / period), (kLimit - a) / period};
}

// Side B's nearest half unit at quart `at`, counted from the world's middle. cell: quarts in half a lattice unit.
inline int side_b_half(int at, int cell) { return int(std::floor(at * worldgen::kSideB / cell + .5)); }

// Puts the best of `found` into `picked`, best first and at most `most`: one is left out if a better one is less than `spacing`
// quarts from it on both axes. Equal scores go by position. Sorts found. A Site has score, x and z.
template <class Site>
void pick_sites(std::vector<Site> &found, int spacing, size_t most, std::vector<Site> &picked) {
    std::sort(found.begin(), found.end(),
              [](const Site &a, const Site &b) { return std::tie(b.score, a.x, a.z) < std::tie(a.score, b.x, b.z); });
    // Squares of `spacing` quarts: each holds at most one picked site, and all that are too close lie in the nine around.
    std::unordered_map<uint64_t, Site> taken;
    const auto square = [spacing](int v) { return v >= 0 ? v / spacing : ~(~v / spacing); };
    const auto key = [](int i, int j) { return uint64_t(uint32_t(i)) << 32 | uint32_t(j); };
    picked.clear();
    for (const Site &site : found) {
        if (picked.size() >= most) break;
        const int i = square(site.x), j = square(site.z);
        bool close = false;
        for (int k = 0; k < 9 && !close; k++) {
            const auto other = taken.find(key(i + k % 3 - 1, j + k / 3 - 1));
            close = other != taken.end() && std::abs(other->second.x - site.x) < spacing && std::abs(other->second.z - site.z) < spacing;
        }
        if (close) continue;
        taken.emplace(key(i, j), site);
        picked.push_back(site);
    }
}

}  // namespace scan
