// For biomes whose worlds only a processor gates, see gate::kOnCards.
#include "gpu/backend.hpp"

static_assert(!gate::kOnCards);

std::unique_ptr<gpu::Gate> gpu::open_cuda_gate(int) { return nullptr; }
std::unique_ptr<gpu::Gate> gpu::open_opencl_gate(int) { return nullptr; }
