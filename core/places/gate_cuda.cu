// The gate of card_gate.hpp in CUDA.
#include "card_gate.hpp"
#include "gpu/cuda.cuh"
#include <bit>

namespace gpu {
namespace {

using namespace cuda;

__device__ int clamp(int value, int low, int high) { return value < low ? low : value > high ? high : value; }
__device__ unsigned atomic_inc(unsigned *counter) { return atomicAdd(counter, 1u); }
__device__ uint64_t rotate(uint64_t x, int k) { return worldgen::rotate_left(x, k); }

// OpenCL's words for gate.cl
#define __kernel __global__
#define GROUP_SIZE(n)
#define FUNCTION __device__
#define LOCAL_ARRAY __shared__
#define UNROLL _Pragma("unroll")
#define __global
#define __local
#define uint unsigned
#define uchar uint8_t
#define ulong uint64_t
#define barrier(memory) __syncthreads()
#define get_local_id(axis) threadIdx.x
#define get_group_id(axis) blockIdx.x
#define get_num_groups(axis) gridDim.x
#define get_global_id(axis) (blockIdx.x * blockDim.x + threadIdx.x)
#define clz __clz
#define exp expf
#define log logf
#define fabs fabsf
#include "gate.cl"
#undef exp
#undef log
#undef fabs

uint64_t free_memory() {
    size_t free, total;
    check(cudaMemGetInfo(&free, &total), "memory size");
    return free;
}

class CudaGate final : public CardGate {
public:
    CudaGate(int device, std::string name) : CardGate(free_memory() / 2, UINT64_MAX), device_(device), name_(std::move(name)) {
        static_assert(sizeof(Lattice) == kLatticeBytes);
    }
    std::string name() const override { return name_ + " (CUDA)"; }

protected:
    void begin() override { check(cudaSetDevice(device_), "device"); }
    void clear_count() override { stream_.clear(card_count_, sizeof(unsigned)); }
    unsigned count() override {
        stream_.download(host_count_, card_count_, sizeof(unsigned));
        stream_.wait();
        return *host_count_;
    }
    void limit(uint64_t first_run, unsigned runs) override {    // a batch is a multiple of GROUP runs
        gpu::limit<<<runs / GROUP, GROUP, 0, stream_>>>(first_run, std::bit_cast<Limits>(kCardLimits), seeds_[0], card_count_, capacity_);
        check_launch("limit");
    }
    void stage(const gate::PairStage &stage, float min_score, int list, unsigned first, unsigned n) override {
        const biome::WorldTerm &t = biome::kWorldScore[stage.term];
        const gate::OctaveName name = gate::name_of(t);
        for (int side = 0; side < 2; side++) {
            init_octave<<<(n + INIT_GROUP - 1) / INIT_GROUP, INIT_GROUP, 0, stream_>>>(seeds_[list], first, n, side,
                                                                                       name.noise.a, name.noise.b,
                                                                                       name.octave.a, name.octave.b,
                                                                                       octaves_[side]);
            check_launch("init_octave");
        }
        score_pairs<<<std::min(n, kBlocks), GROUP, 0, stream_>>>(
            seeds_[list], scores_[list], first, n, octaves_[0], octaves_[1], stage.term > 0, stage.look, gate::octave_weight(t), t.weight,
            t.linear, t.square, gate::highest_exponent(t), gate::log_offset(t, stage.points()), min_score, seeds_[1 - list],
            scores_[1 - list], card_count_, capacity_);
        check_launch("score_pairs");
    }
    void read(int list, std::vector<uint64_t> &seeds, std::vector<float> &scores) override {
        stream_.download(seeds.data(), seeds_[list], seeds.size() * sizeof seeds[0]);
        stream_.download(scores.data(), scores_[list], scores.size() * sizeof scores[0]);
        stream_.wait();
    }

private:
    static constexpr unsigned kBlocks = 1024;             // per launch of a stage
    const int device_;
    const std::string name_;
    Stream stream_;
    CardArray<uint64_t> seeds_[2]{CardArray<uint64_t>(capacity_), CardArray<uint64_t>(capacity_)};
    CardArray<float> scores_[2]{CardArray<float>(capacity_), CardArray<float>(capacity_)};
    CardArray<Lattice> octaves_[2]{CardArray<Lattice>(kLaunch), CardArray<Lattice>(kLaunch)};
    CardArray<unsigned> card_count_{1};
    HostArray<unsigned> host_count_{1};
};

}  // namespace

std::unique_ptr<Gate> open_cuda_gate(int wanted) {
    cudaDeviceProp card;
    const int device = open_device(wanted, card);
    if (device < 0) return nullptr;
    try {
        return std::make_unique<CudaGate>(device, card.name);
    } catch (const std::runtime_error &e) {
        fprintf(stderr, "gate on %s: %s\n", card.name, e.what());
        broken_cards++;
        return nullptr;
    }
}

}  // namespace gpu
