#include "options.hpp"
#include "gate.hpp"
#include "system.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>

// Filled in by print_help().
static const char *const kHelp = R"(Searches random Minecraft worlds for very large areas of %s until you press Ctrl+C.

  %s-search [option=value ...]

  out=PREFIX        output files PREFIX.sites.csv and PREFIX.finds.csv (default: %s)
  min_size=N        size to look for, in million blocks^2 (default: starts at %g and rises to %g with the finds;
                    %g with seeds=)
  threads=N         processor threads for the search (default: as many as this process and
                    the free memory allow)
  gpu=auto          auto, cuda, opencl or none
  device=N          use only this graphics card (default: all)
  seeds=FILE        search the seeds in this file, one per line or a finds file, instead of gating new ones
  start=N count=N   part of the seed walk to gate (default: random start, no end)
  seconds=N         stop after this time
)";
constexpr bool kShares = gate::kOnCards && !gate::kScoreAfterCard;    // seeds that are gated completely, with other computers
static const char *const kAmpHelp = "  amp=N             fixed gate cut instead of the automatic one, at least %.4g.\n"
                                    "                    Without it only the best seeds are searched, also with count=\n";
static const char *const kNetworkHelp = R"(
Several computers:
  serve=ADDR:PORT   share the graphics card's gated seeds; threads=0 only gates. No authentication: trusted networks only
  pull=HOST:PORT    fetch gated seeds from a computer that serves them
)";

static void print_help(FILE *out) {
    fprintf(out, kHelp, biome::kName, PROGRAM, PROGRAM, biome::kStartSize, biome::kGoalSize, biome::kGoalSize);
    if (gate::kRanked) fprintf(out, kAmpHelp, gate::kLowestCut);
    if (kShares) fputs(kNetworkHelp, out);
}

template <class Number, class Parse>
static Number parse(const std::string &text, Parse &&function) {
    size_t used = 0;
    const Number value = Number(function(text, &used));
    if (used != text.size()) throw std::invalid_argument(text);
    return value;
}

Options read_options(int argc, char **argv) {
    Options o;
    bool have_start = false, have_threads = false;
    for (int i = 1; i < argc; i++) {
        const std::string argument = argv[i];
        if (argument == "-h" || argument == "--help" || argument == "help") {
            print_help(stdout);
            exit(0);
        }
        const size_t equals = argument.find('=');
        const std::string key = argument.substr(0, equals), value = equals == std::string::npos ? "" : argument.substr(equals + 1);
        const auto real = [](const std::string &s, size_t *n) { return std::stod(s, n); };
        const auto integer = [](const std::string &s, size_t *n) { return std::stoi(s, n); };
        const auto position = [](const std::string &s, size_t *n) {
            if (s.find('-') != std::string::npos) throw std::invalid_argument(s);
            return std::stoull(s, n);
        };
        const size_t colon = value.rfind(':');
        const bool is_address = colon != std::string::npos && colon > 0 && colon + 1 < value.size();
        bool ok = !value.empty();
        try {
            if (!ok) {}
            else if (key == "out") o.out = value;
            else if (key == "min_size") ok = (o.min_size = parse<double>(value, real)) > 0 && o.min_size <= 1000;
            else if (key == "threads") ok = (o.threads = parse<int>(value, integer)) >= 0, have_threads = true;
            else if (key == "gpu") o.gpu = value, ok = value == "auto" || value == "cuda" || value == "opencl" || value == "none";
            else if (key == "device") ok = (o.device = parse<int>(value, integer)) >= 0;
            else if (key == "seeds") o.seeds = value;
            else if (key == "start") o.start = parse<uint64_t>(value, position), have_start = true;
            else if (key == "count") ok = (o.count = parse<uint64_t>(value, position)) > 0;
            else if (key == "seconds") ok = (o.seconds = parse<double>(value, real)) > 0;
            else if (key == "amp") ok = gate::kRanked && (o.amp = parse<float>(value, real)) >= gate::kLowestCut;
            else if (key == "serve") o.serve = value, ok = kShares && is_address;
            else if (key == "pull") o.pull = value, ok = kShares && is_address;
            else ok = false;
        } catch (const std::logic_error &) {
            ok = false;
        }
        if (!ok) {
            fprintf(stderr, "wrong option: %s\n\n", argument.c_str());
            print_help(stderr);
            exit(2);
        }
    }
    if (!have_start) {
        std::random_device device;
        o.start = uint64_t(device()) << 32 | device();
    }
    o.start = o.start / gate::kRun * gate::kRun;
    o.default_threads = !have_threads;
    o.threads = have_threads ? std::min(o.threads, usable_threads()) : usable_threads();
    if (o.threads == 0 && o.serve.empty()) {
        fprintf(stderr, "threads=0 only makes sense together with serve=\n");
        exit(2);
    }
    o.start_size = o.min_size;
    if (o.min_size == 0) {                                // a slow processor alone finds the start size within minutes
        o.min_size = biome::kGoalSize;
        o.start_size = o.seeds.empty() ? biome::kStartSize : o.min_size;
    }
    return o;
}
