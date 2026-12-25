#pragma once
// Command line: key=value pairs, all optional.
#include <cstdint>
#include <optional>
#include <string>

struct Options {
    std::string out = PROGRAM;                            // PREFIX.sites.csv and PREFIX.finds.csv
    std::string gpu = "auto";                             // auto, cuda, opencl or none
    std::string seeds;                                    // file with seeds to search instead of gating
    std::string serve, pull;                              // ADDRESS:PORT, HOST:PORT
    uint64_t start = 0, count = 0;                        // walk positions of the gate; count 0 = endless
    double seconds = 0;                                   // time limit, 0 = none
    double min_size = 0, start_size = 0;                  // million blocks^2; the size rises from start_size to min_size
    std::optional<float> amp;                             // fixed gate cut, else balanced
    int threads = 0;
    bool default_threads = false;                         // no threads= was given
    int device = -1;                                      // -1 = all cards
};

// Fills in the sizes, random start and thread count; exits with a message on a wrong option.
Options read_options(int argc, char **argv);
