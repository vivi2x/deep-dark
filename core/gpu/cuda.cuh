#pragma once
// Card and host memory and the command stream of the CUDA programs.
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace gpu::cuda {

inline void check(cudaError_t error, const char *what) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("CUDA error: ") + what + ": " + cudaGetErrorString(error));
}
inline void check_launch(const char *kernel) { check(cudaGetLastError(), kernel); }

// CUDA lists the fastest card first. Returns -1 without a usable card; otherwise the card is current in this thread.
inline int open_device(int wanted, cudaDeviceProp &card) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess) return -1;
    const int device = wanted < 0 ? 0 : wanted;
    return device < devices && cudaSetDevice(device) == cudaSuccess && cudaGetDeviceProperties(&card, device) == cudaSuccess ? device : -1;
}

inline void check_memory(cudaError_t error, const char *what) {
    if (error != cudaSuccess) throw std::runtime_error(what);
}

// Uninitialised arrays on the card and in host memory that the card can access directly.
template <class T> class CardArray {
public:
    explicit CardArray(size_t size) { check_memory(cudaMalloc(&data_, size * sizeof(T)), "not enough card memory"); }
    ~CardArray() { cudaFree(data_); }
    CardArray(const CardArray &) = delete;
    CardArray &operator=(const CardArray &) = delete;
    operator T *() const { return data_; }

private:
    T *data_;
};
template <class T> class HostArray {
public:
    explicit HostArray(size_t size) { check_memory(cudaMallocHost(&data_, size * sizeof(T)), "not enough pinned memory"); }
    ~HostArray() { cudaFreeHost(data_); }
    HostArray(const HostArray &) = delete;
    HostArray &operator=(const HostArray &) = delete;
    operator T *() const { return data_; }

private:
    T *data_;
};

class Stream {
public:
    Stream() { check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream"); }
    ~Stream() { cudaStreamDestroy(stream_); }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
    operator cudaStream_t() const { return stream_; }

    void clear(void *card, size_t bytes) { check(cudaMemsetAsync(card, 0, bytes, stream_), "clear"); }
    void download(void *host, const void *card, size_t bytes) {
        check(cudaMemcpyAsync(host, card, bytes, cudaMemcpyDeviceToHost, stream_), "download");
    }
    void wait() { check(cudaStreamSynchronize(stream_), "wait"); }

private:
    cudaStream_t stream_;
};

}  // namespace gpu::cuda
