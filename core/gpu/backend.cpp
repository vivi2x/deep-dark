// What all graphics backends share, and stand-ins for those that this build leaves out.
#include "backend.hpp"
#include <algorithm>
#include <cstdio>

namespace gpu {

unsigned checked_count(int stage, unsigned count, unsigned capacity) {
    if (count > capacity) fprintf(stderr, "gate: buffer %d is full, %u seeds dropped\n", stage, count - capacity);
    return std::min(count, capacity);
}

#ifndef WITH_CUDA
std::unique_ptr<Gate> open_cuda_gate(int) { return nullptr; }
#endif
#ifndef WITH_OPENCL
std::unique_ptr<Gate> open_opencl_gate(int) { return nullptr; }
#endif

}  // namespace gpu
