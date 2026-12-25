// The gate of card_gate.hpp in OpenCL.
#include "card_gate.hpp"
#include "gate_cl.h"
#include "gpu/opencl.hpp"

namespace gpu {
namespace {

using namespace opencl;

std::string constants() {
    std::string text;
    const auto whole = [&](const char *name, uint64_t value, const char *suffix) {
        text += std::string("#define ") + name + " " + std::to_string(value) + suffix + "\n";
    };
    const auto real = [&](const char *name, float value) {
        char line[64];
        snprintf(line, sizeof line, "#define %s %af\n", name, double(value));
        text += line;
    };
#define HASH(name) whole(#name, name, "UL")
#define NUMBER(name) whole(#name, uint64_t(name), "")
#define REAL(name) real(#name, name)
    HASH(K_SEED_XOR), HASH(K_GOLDEN);
    NUMBER(K_LIMITS), NUMBER(K_RUN), NUMBER(K_COLUMNS), NUMBER(K_BINS);
    REAL(K_FALLOFF), REAL(K_SCALE);
#undef HASH
#undef NUMBER
#undef REAL
    return text;
}

class OpenclGate final : public CardGate {
public:
    explicit OpenclGate(cl_device_id device)
        : CardGate(device_info<cl_ulong>(device, CL_DEVICE_GLOBAL_MEM_SIZE) / 2,
                   device_info<cl_ulong>(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE)),
          name_(device_name(device)), groups_(32 * std::max(1u, device_info<cl_uint>(device, CL_DEVICE_MAX_COMPUTE_UNITS))),
          card_(device, constants() + kKernelSource) {}
    std::string name() const override { return name_ + " (OpenCL)"; }

protected:
    void clear_count() override { card_.clear(count_, 4); }
    unsigned count() override {
        cl_uint n;
        card_.read(count_, &n, 4);
        return n;
    }
    void limit(uint64_t first_run, unsigned runs) override {
        card_.launch(limit_, runs, kGroup, cl_ulong(first_run), kCardLimits, seeds_[0], count_, cl_uint(capacity_));
    }
    void stage(const gate::PairStage &stage, float min_score, int list, unsigned first, unsigned n) override {
        const biome::WorldTerm &t = biome::kWorldScore[stage.term];
        const gate::OctaveName name = gate::name_of(t);
        for (cl_int side = 0; side < 2; side++)
            card_.launch(init_octave_, n, kInitGroup, seeds_[list], cl_uint(first), cl_uint(n), side, cl_ulong(name.noise.a),
                         cl_ulong(name.noise.b), cl_ulong(name.octave.a), cl_ulong(name.octave.b), octaves_[side]);
        card_.launch(score_pairs_, std::min(n, groups_) * kGroup, kGroup, seeds_[list], scores_[list], cl_uint(first), cl_uint(n),
                     octaves_[0], octaves_[1], cl_int(stage.term > 0), cl_int(stage.look), gate::octave_weight(t), t.weight, t.linear,
                     t.square, gate::highest_exponent(t), gate::log_offset(t, stage.points()), min_score, seeds_[1 - list],
                     scores_[1 - list], count_, cl_uint(capacity_));
        card_.flush();
    }
    void read(int list, std::vector<uint64_t> &seeds, std::vector<float> &scores) override {
        card_.read(seeds_[list], seeds.data(), seeds.size() * sizeof seeds[0]);
        card_.read(scores_[list], scores.data(), scores.size() * sizeof scores[0]);
    }

private:
    static constexpr size_t kGroup = 256, kInitGroup = 64;
    const std::string name_;
    const unsigned groups_;                               // per launch of a stage
    Program card_;
    const cl_kernel limit_ = card_.kernel("limit"), init_octave_ = card_.kernel("init_octave"), score_pairs_ = card_.kernel("score_pairs");
    const cl_mem seeds_[2] = {card_.buffer(capacity_ * 8ul), card_.buffer(capacity_ * 8ul)},
                 scores_[2] = {card_.buffer(capacity_ * 4ul), card_.buffer(capacity_ * 4ul)},
                 octaves_[2] = {card_.buffer(kLaunch * kLatticeBytes), card_.buffer(kLaunch * kLatticeBytes)},
                 count_ = card_.buffer(4);
};

}  // namespace

std::unique_ptr<Gate> open_opencl_gate(int number) {
    const cl_device_id device = choose_device(number, "gate");
    if (!device) return nullptr;
    try {
        return std::make_unique<OpenclGate>(device);
    } catch (const std::runtime_error &e) {
        fprintf(stderr, "%s cannot run the gate: %s\n", device_name(device).c_str(), e.what());
        broken_cards++;
        return nullptr;
    }
}

}  // namespace gpu
