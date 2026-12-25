#include "cards.hpp"
#include <cstdio>
#include <cuda_runtime.h>

int gpu::count_cuda_cards() {
    int count = 0;
    const cudaError_t error = cudaGetDeviceCount(&count);
    if (error == cudaSuccess) return count;
    if (error != cudaErrorNoDevice) fprintf(stderr, "CUDA does not work here: %s\n", cudaGetErrorString(error));
    return 0;
}
