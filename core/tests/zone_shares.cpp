// Zone style: the share of a point is worked out twice, by zones::bin in plain code and in zones.cpp for eight points at a time.
// If the two drift apart, zones vanish silently. So in the worlds of FILE every site of the world scan with a plain share of at
// least kMinShare has to be in a zone, every point of a zone has to keep its plain share, every neighbour that has such a share
// has to be in the same zone, and the shares have to add up to the zone's area. A difference beside a bin edge is rounding.
//   test_shares FILE     lines of SEED,...
#include "share.hpp"
#include "zones.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>

namespace {

using biome::kAxis, biome::kMinShare, zones::Zone;

constexpr int kStep = biome::kZoneStep;
// The two sums of a noise differ by less (fast_noise.hpp). kSafeMargin would take in a fifth of the values of a .02 bin.
constexpr double kEdge = 1e-5;

template <int Axis> bool beside_edge(float value) {
    constexpr biome::ShareAxis axis = kAxis[Axis];
    if (axis.absolute) value = std::fabs(value);
    const double at = (double(value) - axis.low) / axis.width, edge = std::round(at);      // in bins
    return edge >= 1 && edge <= axis.bins - 1 && std::fabs(at - edge) * axis.width <= kEdge;
}

struct Share { float share; bool edge; };

struct Plain {
    zones::AxisNoise<0> noise0;
    zones::AxisNoise<1> noise1;
    zones::AxisNoise<2> noise2;
    Share at(Point p) const {
        const float a = noise0(p.x, p.z), b = noise1(p.x, p.z), c = noise2(p.x, p.z);
        return {biome::kShare[zones::bin<0>(a)][zones::bin<1>(b)][zones::bin<2>(c)],
                beside_edge<0>(a) || beside_edge<1>(b) || beside_edge<2>(c)};
    }
};

uint64_t key(Point p) { return uint64_t(uint32_t(p.x)) << 32 | uint32_t(p.z); }

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return fprintf(stderr, "usage: %s FILE\n", argv[0]), 2;
    std::set<long long> seeds;
    std::ifstream file(argv[1]);
    for (std::string line; std::getline(file, line);)
        if (const long long seed = strtoll(line.c_str(), nullptr, 10)) seeds.insert(seed);    // 0 is the header
    auto world_scan = std::make_unique<scan::WorldScan>();
    zones::ZoneFinder finder;
    long sites = 0, found_zones = 0, points = 0, beside = 0, errors = 0;
    for (const long long seed : seeds) {
        const worldgen::World world{uint64_t(seed)};
        const auto noise0 = world.low_octaves(kAxis[0].noise, kAxis[0].octaves);
        const auto noise1 = world.low_octaves(kAxis[1].noise, kAxis[1].octaves);
        const Plain plain{zones::AxisNoise<0>(noise0), zones::AxisNoise<1>(noise1),
                          zones::AxisNoise<2>(world.low_octaves(kAxis[2].noise, kAxis[2].octaves))};
        const std::vector<scan::Site> found = world_scan->run(noise0, noise1);
        const std::vector<Zone> &zones = finder.run(world, noise0, noise1, found, 1);    // of any size
        std::unordered_map<uint64_t, size_t> zone_of;
        for (size_t i = 0; i < zones.size(); i++)
            for (const auto &p : zones[i].points) zone_of.emplace(key(p.at), i);
        sites += long(found.size()), found_zones += long(zones.size());
        for (const scan::Site &site : found) {
            const Share here = plain.at({site.x, site.z});
            if (here.share >= kMinShare && !zone_of.count(key({site.x, site.z}))) ++(here.edge ? beside : errors);
        }
        for (size_t i = 0; i < zones.size(); i++) {
            double sum = 0;
            for (const auto &p : zones[i].points) {
                points++, sum += p.share;
                const Share here = plain.at(p.at);
                if (p.share != here.share || here.share < kMinShare) ++(here.edge ? beside : errors);
                for (int n = 0; n < 9; n++) {
                    const Point q{p.at.x + (n % 3 - 1) * kStep, p.at.z + (n / 3 - 1) * kStep};
                    if (std::max(std::abs(q.x), std::abs(q.z)) > worldgen::kBorder) continue;
                    const auto other = zone_of.find(key(q));
                    if (other != zone_of.end() && other->second == i) continue;
                    if (const Share there = plain.at(q); there.share >= kMinShare) ++(there.edge ? beside : errors);
                }
            }
            errors += std::fabs(sum * kStep * kStep * 16 - zones[i].blocks) > 1e-6 * zones[i].blocks;
        }
    }
    printf("%zu worlds, %s: %ld sites, %ld zones, %ld points, %ld differences beside a bin edge, %ld errors\n", seeds.size(),
           biome::kName, sites, found_zones, points, beside, errors);
    return errors || !found_zones;
}
