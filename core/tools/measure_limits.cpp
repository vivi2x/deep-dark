// Shows which octaves decide where large patches are, for kLimits of a biome.hpp of the place style.
//   measure_limits LIST
// LIST has one line per patch, the seed first: the sites file of a search with this biome.hpp. The y offset of an octave is random.
// Where its distance from the middle of a cell differs between the worlds of the patches and all worlds that the gate lets
// through, a limit helps. The average of those is .25 without limits; with some, the octaves without a limit change too.
#include "gate.hpp"
#include "system.hpp"
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

// Worlds with large patches that are enough to show which octaves matter.
constexpr size_t kEnoughWorlds = 160;

constexpr size_t kGateWorlds = 20000;                     // to compare with; a world score may leave time for no more than kEnoughWorlds
constexpr std::chrono::seconds kGateTime{30};

struct Octave { worldgen::NoiseId noise; const char *name; int octave; };

// Those that a limit can be worth: the smaller ones change within every large patch.
std::vector<Octave> large_octaves() {
    constexpr struct { worldgen::NoiseId noise; const char *name; } kNames[] = {
        {worldgen::Temperature, "Temperature"}, {worldgen::Humidity, "Humidity"}, {worldgen::Weirdness, "Weirdness"},
        {worldgen::Erosion, "Erosion"}, {worldgen::Continentalness, "Continentalness"}};
    std::vector<Octave> out;
    for (const auto &[noise, name] : kNames) {
        const worldgen::NoiseSpec &spec = worldgen::kNoiseTable[noise];
        for (int i = 0; i < spec.levels && spec.level[i].octave <= -5; i++)
            out.push_back({noise, name, spec.level[i].octave});
    }
    return out;
}

// Mean of both sides' distances from the middle of a cell.
double distance_in(uint64_t seed, const Octave &o) {
    gate::Random sides = gate::sides_of(gate::fork_world(gate::Random(seed)), worldgen::kNoiseTable[o.noise].name);
    const double side_a = gate::next_distance(sides, o.octave);
    return (side_a + gate::next_distance(sides, o.octave)) / 2;
}

int main(int argc, char **argv) {
    std::ifstream in(argc == 2 ? argv[1] : "");
    if (!in) {
        if (argc == 2) fprintf(stderr, "%s: %s\n", argv[1], strerror(errno));
        else fprintf(stderr, "measure_limits LIST\n");
        return 2;
    }
    std::map<uint64_t, double> worlds;                    // patches in each
    double patches = 0, squares = 0;
    for (std::string line; std::getline(in, line);) {
        char *end;
        const uint64_t seed = uint64_t(strtoll(line.c_str(), &end, 10));
        if (end != line.c_str()) worlds[seed]++, patches++;    // else a header
    }
    if (worlds.empty()) {
        fprintf(stderr, "%s: no seeds\n", argv[1]);
        return 1;
    }
    for (const auto &[seed, n] : worlds) squares += n * n;
    const double worth = patches * patches / squares;     // worlds; patches of one world share its offsets

    const auto end = std::chrono::steady_clock::now() + kGateTime;
    const auto worlds_from_gate = [](size_t wanted, const std::function<bool()> &stopped) {
        return gate::first_worlds(1ULL << 50, 1ULL << 51, wanted, usable_threads(), stopped);
    };
    fprintf(stderr, "Looking for %zu worlds that pass the gate. With a world score that takes minutes.\n", kEnoughWorlds);
    std::vector<uint64_t> all = worlds_from_gate(kEnoughWorlds, [] { return false; });
    std::vector<uint64_t> more = worlds_from_gate(kGateWorlds, [&] { return std::chrono::steady_clock::now() > end; });
    if (more.size() > all.size()) all = std::move(more);

    printf("%.0f patches in %zu worlds, against %zu worlds from the gate. Mean distance from the middle of a cell:\n"
           "                       patches  gate   by chance\n", patches, worlds.size(), all.size());
    for (const Octave &o : large_octaves()) {
        double sum = 0, sum_all = 0, squares_all = 0;
        for (const auto &[seed, n] : worlds) sum += n * distance_in(seed, o);
        for (const uint64_t seed : all) {
            const double d = distance_in(seed, o);
            sum_all += d, squares_all += d * d;
        }
        const double mean = sum / patches, expected = sum_all / double(all.size());
        const double variance = squares_all / double(all.size()) - expected * expected;
        const double chance = 3 * std::sqrt(variance * (1 / worth + 1 / double(all.size())));
        const double low = expected - chance, high = expected + chance;
        const char *use = mean < low ? "  flat: a limit above 0" : mean > high ? "  lively: a limit below 0" : "";
        printf("%-16s%4d     %.3f  %.3f  %.3f to %.3f%s\n", o.name, o.octave, mean, expected, low, high, use);
    }
    if (worlds.size() < kEnoughWorlds)
        printf("Fewer than %zu worlds: octaves that matter can be missing here. Search longer or for smaller patches.\n", kEnoughWorlds);
}
