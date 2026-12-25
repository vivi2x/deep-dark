// The place scan of card_scan.hpp in OpenCL.
#include "card_scan.hpp"
#include "gpu/opencl.hpp"
#include "scan_cl.h"

namespace places {
namespace {

using namespace gpu::opencl;

std::string constants() {
    std::string text = sizeof(CellPart) == 4 ? "#define CELL_PART uint\n" : "#define CELL_PART ushort\n";
#define CONSTANT(name) text += "#define " #name " (" + std::to_string(name) + ")\n";
#define NOISE(n) CONSTANT(K_POINTS_SIDE_##n) CONSTANT(K_SMOOTH_##n) CONSTANT(K_POINTS_A_##n) CONSTANT(K_POINTS_B_##n)
    CONSTANT(K_TILES) CONSTANT(K_FIRST_CENTRE) CONSTANT(K_CENTRE) CONSTANT(K_RADIUS) CONSTANT(K_TILE_POINTS) CONSTANT(K_FIRST_POINT)
    CONSTANT(K_VALUES) CONSTANT(K_CELLS) CONSTANT(K_SOFT_NOISE) CONSTANT(K_POINT_BITS)
    CONSTANT(K_VALUE_SCALE) CONSTANT(K_LIST) CONSTANT(K_GROUP_TILES) CONSTANT(K_HALF_SPACES) CONSTANT(K_TOP)
    CONSTANT(K_POINT_SHIFT) CONSTANT(K_LEVEL_BITS) CONSTANT(K_LEVEL_SHIFT)
    CONSTANT(K_PHASE_STEP_1) CONSTANT(K_PHASE_STEP_2) CONSTANT(K_PHASE_STEP_4)
    NOISE(0) NOISE(1) NOISE(2) NOISE(3) NOISE(4)
#undef NOISE
#undef CONSTANT
    return text;
}

class OpenclScan final : public CardScan {
public:
    OpenclScan(cl_device_id device, const CardTables &t)
        : name_(device_name(device)), card_(device, constants() + kKernelSource),
          sums_{card_.buffer(t.sums * 4), card_.buffer(t.sums * 4)}, octaves_(card_.buffer(t.octaves * sizeof(CardOctave))),
          axis_(card_.buffer(t.axis * sizeof(AxisPoint))), centre_b_(card_.buffer(t.centre_b)),
          phase_b_(card_.buffer(t.phase_b)), rows_(card_.buffer(t.means)),
          means_used_(cl_int(t.means.size())), packing_(t.packing),
          packed_(card_.buffer(t.packed * 4)), good_(card_.buffer(t.good)),
          part_(card_.buffer(t.part)), entries_(card_.buffer(t.entries)), point_value_(card_.buffer(t.point_value)) {
        for (int i = 0; i < 3; i++) {
            const auto from = t.weights.begin() + i * CardTables::kMostWeights;
            weights_[i] = card_.buffer(std::vector<int16_t>(from, from + CardTables::kMostWeights));
        }
    }
    std::string name() const override { return name_ + " (OpenCL)"; }

protected:
    void finish() noexcept override { card_.finish(); }
    void upload(const WorldOctaves &world) override {
        card_.write(octaves_, 0, world.octaves.data(), world.octaves.size() * sizeof(CardOctave), false);
        card_.write(axis_, 0, world.axis.data(), world.axis.size() * sizeof(AxisPoint), false);
    }
    void add_octave(int octave, int period, int finer_side, int to, int points) override {
        card_.launch(add_octave_, size_t(period) * kGroup, kGroup, octaves_, axis_, octave, finer_side, sums_[1 - to], sums_[to],
                     points_, points);
    }
    void window_means(const MeansJob &job, int point_shift) override {
        card_.launch(mean_rows_, size_t(job.side) * kGroup, kGroup, points_, weights_[point_shift], job, rows_of_means_);
        card_.launch(mean_columns_, size_t(job.means_side) * size_t(job.means_side), kGroup, rows_of_means_, weights_[point_shift],
                     entries_, job, means_);
        card_.flush();                                    // the card can start
    }

    void pack_means() override {
        const size_t centres = size_t(packing_.side) * size_t(packing_.side), tiles = centres + centres / (kTileCentres * kTileCentres);
        card_.launch(pack_centres_, 2 * centres, kGroup, means_, rows_, means_used_, packing_, packed_);
        card_.launch(pack_tiles_, tiles, kGroup, packing_, packed_);
        card_.flush();
    }

    unsigned first_pass(uint32_t first_tile, unsigned tiles) override {
        card_.clear(count_, 4);
        const size_t groups = (tiles + K_GROUP_TILES - 1) / K_GROUP_TILES;
        card_.launch(first_pass_, groups * kGroup, kGroup, packed_, packing_, means_, centre_b_, rows_, means_used_, good_,
                     cl_uint(first_tile), cl_uint(tiles), list_[0], count_);
        return read_count();
    }
    unsigned share(int spacing, int list, unsigned tiles, int32_t min_share) override {
        const int i = std::countr_zero(unsigned(spacing));
        card_.clear(count_, 4);
        card_.launch(share_[i], tiles * kGroup, kGroup, points_, phase_b_, part_, point_value_, weights_[i], cl_uint(decides_),
                     list_[list], cl_int(min_share), list_[1 - list], count_);
        return read_count();
    }
    void read(int list, std::vector<Found> &out) override { card_.read(list_[list], out.data(), out.size() * sizeof(Found)); }

private:
    static constexpr size_t kGroup = 256;
    const std::string name_;
    Program card_;
    const cl_kernel add_octave_ = card_.kernel("add_octave"), mean_rows_ = card_.kernel("mean_rows"),
        mean_columns_ = card_.kernel("mean_columns"), pack_centres_ = card_.kernel("pack_centres"),
        pack_tiles_ = card_.kernel("pack_tiles"),
        first_pass_ = card_.kernel("first_pass"),
        share_[3] = {card_.kernel("share_1"), card_.kernel("share_2"), card_.kernel("share_4")};
    const cl_mem means_ = card_.buffer(size_t(kAllMeans) * 2), points_ = card_.buffer(size_t(kAllPoints) * 2),
        rows_of_means_ = card_.buffer(size_t(kMostRows) * 2), sums_[2], octaves_, axis_, centre_b_, phase_b_, rows_;
    const cl_int means_used_;
    const Packing packing_;
    const cl_mem packed_, good_, part_, entries_, point_value_;
    cl_mem weights_[3];
    const cl_mem list_[2] = {card_.buffer(K_LIST * sizeof(Found)), card_.buffer(K_LIST * sizeof(Found))}, count_ = card_.buffer(4);

    unsigned read_count() {
        cl_uint n;
        card_.read(count_, &n, 4);
        return n;
    }
};

}  // namespace

std::unique_ptr<CardScan> open_opencl_scan(int number, const Calibration *first_pass) {
    const cl_device_id device = choose_device(number, "place scan");
    if (!device) return nullptr;
    try {
        return std::make_unique<OpenclScan>(device, CardTables(first_pass ? *first_pass : calibration()));
    } catch (const std::runtime_error &e) {
        fprintf(stderr, "%s cannot run the place scan: %s\n", device_name(device).c_str(), e.what());
        broken_cards++;
        return nullptr;
    }
}

}  // namespace places
