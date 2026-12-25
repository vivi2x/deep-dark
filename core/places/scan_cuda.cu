// The place scan of card_scan.hpp in CUDA.
#include "card_scan.hpp"
#include "gpu/cuda.cuh"

namespace places {
namespace {

using namespace gpu::cuda;

__device__ int clamp(int value, int low, int high) { return value < low ? low : value > high ? high : value; }
__device__ float clamp(float value, float low, float high) { return value < low ? low : value > high ? high : value; }
__device__ unsigned atomic_inc(unsigned *counter) { return atomicAdd(counter, 1u); }

// `from` must be a multiple of 4 entries from the start of its array.
__device__ short4 vload4(size_t i, const int16_t *from) { return reinterpret_cast<const short4 *>(from)[i]; }

// OpenCL's words for scan.cl
#define __kernel __global__
#define GROUP_SIZE
#define FUNCTION __device__
#define LOCAL_ARRAY __shared__
#define __global
#define __local
#define uint unsigned
#define ushort uint16_t
#define uchar uint8_t
#define CELL_PART CellPart
#define barrier(memory) __syncthreads()
#define get_local_id(axis) threadIdx.x
#define get_group_id(axis) blockIdx.x
#include "scan.cl"

template <class T> class CardTable {                      // a table that never changes
public:
    CardTable(const std::vector<T> &from, Stream &stream) : data_(from.size()) {
        check(cudaMemcpyAsync(data_, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, stream), "upload");
        stream.wait();
    }
    operator const T *() const { return data_; }

private:
    CardArray<T> data_;
};

class CudaScan final : public CardScan {
public:
    CudaScan(int device, std::string name, const CardTables &t)
        : device_(device), name_(std::move(name)),
          sums_{CardArray<float>(t.sums), CardArray<float>(t.sums)}, octaves_(t.octaves), axis_(t.axis),
          centre_b_(t.centre_b, stream_), phase_b_(t.phase_b, stream_),
          rows_(t.means, stream_), means_used_(int(t.means.size())), packing_(t.packing),
          packed_(t.packed), good_(t.good, stream_),
          part_(t.part, stream_), entries_(t.entries, stream_), point_value_(t.point_value, stream_), weights_(t.weights, stream_) {}
    std::string name() const override { return name_ + " (CUDA)"; }

protected:
    void begin() override { check(cudaSetDevice(device_), "device"); }
    void finish() noexcept override { cudaStreamSynchronize(stream_); }
    void upload(const WorldOctaves &world) override {
        copy<CardOctave>(octaves_, world.octaves), copy<AxisPoint>(axis_, world.axis);
    }
    void add_octave(int octave, int period, int finer_side, int to, int points) override {
        places::add_octave<<<period, GROUP, 0, stream_>>>(octaves_, axis_, octave, finer_side, sums_[1 - to], sums_[to], points_, points);
        check_launch("add_octave");
    }
    void window_means(const MeansJob &job, int point_shift) override {
        const int16_t *weights = weights_ + point_shift * CardTables::kMostWeights;
        mean_rows<<<job.side, GROUP, 0, stream_>>>(points_, weights, job, rows_of_means_);
        mean_columns<<<job.means_side * job.means_side / GROUP, GROUP, 0, stream_>>>(rows_of_means_, weights, entries_, job, means_);
        check_launch("window_means");
    }

    void pack_means() override {
        const int centres = packing_.side * packing_.side, tiles = centres + centres / (kTileCentres * kTileCentres);
        pack_centres<<<2 * centres / GROUP, GROUP, 0, stream_>>>(means_, rows_, means_used_, packing_, packed_);
        pack_tiles<<<tiles / GROUP, GROUP, 0, stream_>>>(packing_, packed_);
        check_launch("pack_means");
    }

    unsigned first_pass(uint32_t first_tile, unsigned tiles) override {
        stream_.clear(card_count_, sizeof(unsigned));
        places::first_pass<<<(tiles + K_GROUP_TILES - 1) / K_GROUP_TILES, GROUP, 0, stream_>>>(
            packed_, packing_, means_, centre_b_, rows_, means_used_, good_, first_tile, tiles, list_[0], card_count_);
        check_launch("first_pass");
        return read_count();
    }
    unsigned share(int spacing, int list, unsigned tiles, int32_t min_share) override {
        stream_.clear(card_count_, sizeof(unsigned));
        const auto kernel = spacing == 1 ? share_1 : spacing == 2 ? share_2 : share_4;
        const int16_t *weights = weights_ + std::countr_zero(unsigned(spacing)) * CardTables::kMostWeights;
        kernel<<<tiles, GROUP, 0, stream_>>>(points_, phase_b_, part_, point_value_, weights, decides_, list_[list], min_share,
                                             list_[1 - list], card_count_);
        check_launch("share");
        return read_count();
    }
    void read(int list, std::vector<Found> &out) override {
        stream_.download(out.data(), list_[list], out.size() * sizeof(Found));
        stream_.wait();
    }

private:
    const int device_;
    const std::string name_;
    Stream stream_;
    CardArray<int16_t> means_{size_t(kAllMeans)}, points_{size_t(kAllPoints)}, rows_of_means_{size_t(kMostRows)};
    CardArray<float> sums_[2];
    CardArray<CardOctave> octaves_;
    CardArray<AxisPoint> axis_;
    const CardTable<uint16_t> centre_b_;
    const CardTable<uint32_t> phase_b_;
    const CardTable<MeanRow> rows_;
    const int means_used_;
    const Packing packing_;
    CardArray<uint32_t> packed_;
    const CardTable<uint32_t> good_;
    const CardTable<CellPart> part_;
    const CardTable<int16_t> entries_;
    const CardTable<uint8_t> point_value_;
    const CardTable<int16_t> weights_;
    CardArray<Found> list_[2]{CardArray<Found>(K_LIST), CardArray<Found>(K_LIST)};
    CardArray<unsigned> card_count_{1};
    HostArray<unsigned> host_count_{1};

    template <class T> void copy(T *to, const std::vector<T> &from) {
        check(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, stream_), "upload");
    }
    unsigned read_count() {
        stream_.download(host_count_, card_count_, sizeof(unsigned));
        stream_.wait();
        return *host_count_;
    }
};

}  // namespace

std::unique_ptr<CardScan> open_cuda_scan(int wanted, const Calibration *first_pass) {
    cudaDeviceProp card;
    const int device = open_device(wanted, card);
    if (device < 0) return nullptr;
    try {
        return std::make_unique<CudaScan>(device, card.name, CardTables(first_pass ? *first_pass : calibration()));
    } catch (const std::runtime_error &e) {
        fprintf(stderr, "place scan on %s: %s\n", card.name, e.what());
        broken_cards++;
        return nullptr;
    }
}

}  // namespace places
