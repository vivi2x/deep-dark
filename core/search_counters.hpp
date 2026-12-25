#pragma once
// What the search threads have done so far, for the status.
#include <atomic>
#include <cstdint>

struct SearchCounters {
    std::atomic<uint64_t> seeds{0}, areas{0}, flood_fills{0};    // areas: zones or places
};
