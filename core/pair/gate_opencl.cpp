// Host side of gate.cl.
#include "gpu/backend.hpp"
#include "gpu/opencl.hpp"
#include "gate_buffers.hpp"
#include "box_amplitude.hpp"
#include "gate_cl.h"
#include <cinttypes>

namespace gpu {
namespace {

using namespace opencl;
using gate::Seed;

constexpr size_t kGroup = 256, kInitGroup = 64, kBoxGroup = 128;
constexpr int kColumns[2] = {gate::kGateBlur[0].blur.columns, gate::kGateBlur[1].blur.columns},
              kMostColumns = std::max(kColumns[0], kColumns[1]);
constexpr size_t kTableBytes = 2048, kWorkBytes = 4608 + 16 * kMostColumns;    // struct Work in gate.cl: a table, and all the rest
constexpr int kTables = 2 * (kColumns[0] + kColumns[1]);
constexpr int kLookTables = kTables - 4 * (gate::kGateBlur[0].look_skip + gate::kGateBlur[1].look_skip);
constexpr size_t kSideBytes = 576;                        // struct Side in gate.cl
constexpr cl_uint kLaunch = 1 << 16;                      // seeds per launch of the stages of the amplitude

// Tables of a soft maximum that fit into this card's local memory.
int local_tables(cl_device_id device) {
    return int(std::min<cl_ulong>(kTables, (device_info<cl_ulong>(device, CL_DEVICE_LOCAL_MEM_SIZE) - kWorkBytes) / kTableBytes));
}

// Kernel constants from gate.hpp and biome.hpp.
std::string constants(int local_tables) {
    using namespace worldgen;
    std::string text;
    char line[192];
    auto hash = [&](const std::string &name, uint64_t value) {
        snprintf(line, sizeof line, "#define K_%s 0x%" PRIx64 "UL\n", name.c_str(), value);
        text += line;
    };
    auto number = [&](const std::string &name, int value) {
        snprintf(line, sizeof line, "#define K_%s %d\n", name.c_str(), value);
        text += line;
    };
    auto real = [&](const std::string &name, float value) {
        snprintf(line, sizeof line, "#define K_%s %af\n", name.c_str(), value);
        text += line;
    };
    hash("SEED_XOR", kSeedXor), hash("GOLDEN", kGolden);
    number("RUN", gate::kRun), number("MOST_COLUMNS", kMostColumns);
    number("LOOK_TABLES", kLookTables), number("LOCAL_TABLES", local_tables);
    number("STEP_1", smooth::kStep<1>), number("SOFT", gate::kSoft);
    number("POINTS", gate::kPoints), number("WHOLE_POINTS", gate::kWholePoints), number("LOOK_POINTS", gate::kLookPoints);
    real("SCALE", gate::kScale), real("SHARPNESS", gate::kSharpness), real("EXPONENT", gate::kSharpness * 1.44269504f);
    number("REACH", gate::box::kReach), number("SUMS", gate::box::kSums), number("WIDTH", gate::box::kWidth);
    number("WEIGHT_Q_0", gate::box::weight_of(0)), number("WEIGHT_Q_1", gate::box::weight_of(1));
    number("MIDDLE", gate::box::kMiddle), real("SHARP", gate::box::kSharp);
    real("SPREAD_STEP", gate::box::kSpreadStep), real("MIN_SIDE_A", biome::kMinSideA);
    number("DISTANCES", gate::box::kDistances);
    for (int i = 0; i < 2; i++) {
        const std::string noise = std::to_string(i);
        text += "#define K_PRODUCTS_" + noise + " ";
        for (int d = 0; d < gate::box::kDistances; d++) text += std::to_string(gate::box::products(i, d)) + ", ";
        text += "\n";
        hash("NAME_A_" + noise, gate::kName[i].a), hash("NAME_B_" + noise, gate::kName[i].b);
        hash("OCTAVE_A_" + noise, gate::kLowestName[i].a), hash("OCTAVE_B_" + noise, gate::kLowestName[i].b);
        snprintf(line, sizeof line, "#define K_PHASE_LIMIT_%d %uu\n", i, gate::kPhaseLimit[i]);
        text += line;
        number("COLUMNS_" + noise, kColumns[i]), number("LOOK_SKIP_" + noise, gate::kGateBlur[i].look_skip);
        real("WEIGHT_" + noise, gate::kWeight[i]), real("FALLOFF_" + noise, gate::kGateBlur[i].blur.falloff);
    }
    text += "#define K_SCORE(TERM)";
    for (const biome::ScoreTerm &term : biome::kScore) {
        const NoiseSpec &spec = kNoiseTable[term.noise];
        const Words octave = kOctaveName[spec.level[0].octave + term.octave + 10];
        snprintf(line, sizeof line, " TERM(0x%" PRIx64 "UL, 0x%" PRIx64 "UL, 0x%" PRIx64 "UL, 0x%" PRIx64 "UL, %af, %af)",
                 spec.name.a, spec.name.b, octave.a, octave.b, term.linear, term.square);
        text += line;
    }
    text += "\n";
    return text;
}

class OpenclGate final : public Gate {
public:
    explicit OpenclGate(cl_device_id device)
        : name_(device_name(device)), groups_(32 * std::max(1u, device_info<cl_uint>(device, CL_DEVICE_MAX_COMPUTE_UNITS))),
          card_(device, constants(local_tables(device)) + kKernelSource) {
        const char *names[kKernels] = {"phase", "score", "init_side", "spread", gate::kSoft ? "look_a" : "box_side", "look_b", "amplitude"};
        for (int k = 0; k < (gate::kSoft ? kKernels : LookB); k++) kernel_[k] = card_.kernel(names[k]);

        // The largest batch whose buffers take at most half of the card's memory.
        const cl_ulong memory = device_info<cl_ulong>(device, CL_DEVICE_GLOBAL_MEM_SIZE) / 2;
        const cl_ulong largest = device_info<cl_ulong>(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE);
        const cl_ulong spill = !gate::kSoft ? 16 : std::max<cl_ulong>(16, cl_ulong(groups_) * (kTables - local_tables(device)) * kTableBytes);
        auto fits = [&](uint64_t batch) {
            const cl_ulong phase = 8ULL * phase_capacity(batch);
            return phase + kScoredBytes * score_capacity(batch) + 2 * kLaunch * kSideBytes + spill <= memory && phase <= largest;
        };
        max_batch_ = kMaxBatch;
        while (max_batch_ > kMinBatch && !fits(max_batch_)) max_batch_ /= 2;
        const size_t scored = score_capacity(max_batch_);
        phase_seeds_ = card_.buffer(8ul * phase_capacity(max_batch_)), scored_seeds_ = card_.buffer(scored * 8);
        seeds_a_ = card_.buffer(scored * 8), values_a_ = card_.buffer(scored * 4);      // two lists of seeds
        seeds_b_ = card_.buffer(scored * 8), values_b_ = card_.buffer(scored * 4);
        side_a_ = card_.buffer(kLaunch * kSideBytes), side_b_ = card_.buffer(kLaunch * kSideBytes), spill_ = card_.buffer(spill);
        out_seeds_ = card_.buffer(kMaxPassed * 8), out_amplitudes_ = card_.buffer(kMaxPassed * 4);
        for (cl_mem &c : counter_) c = card_.buffer(4);
    }
    std::string name() const override { return name_ + " (OpenCL)"; }
    uint64_t max_batch() const override { return max_batch_; }

    void run(uint64_t start, uint64_t count, float min_amplitude, std::vector<Seed> &out) override {
        for (cl_mem c : counter_) card_.clear(c, 4);

        const cl_uint phase_cap = phase_capacity(max_batch_), score_cap = score_capacity(max_batch_);
        launch(Phase, count / gate::kRun, kGroup, cl_ulong(start / gate::kRun), phase_seeds_, counter_[0], phase_cap);
        const cl_uint after_phase = read_count(0, phase_cap);
        if (!after_phase) return;
        launch(Score, after_phase, kGroup, phase_seeds_, after_phase, cl_float(biome::kMinScore), scored_seeds_, counter_[1], score_cap);
        const cl_uint after_score = read_count(1, score_cap);
        const bool looks = !gate::kSoft || gate::box::kLooks;
        const cl_uint after_looks = looks ? spreads(after_score) : after_score;
        if (!after_looks) return;
        if (gate::kSoft) soft_stages(looks ? seeds_b_ : scored_seeds_, after_looks, min_amplitude);
        else box_stages(after_looks, min_amplitude);
        const cl_uint passed = read_count(4, kMaxPassed);
        if (!passed) return;
        std::vector<cl_ulong> seeds(passed);
        std::vector<cl_float> amplitudes(passed);
        card_.read(out_seeds_, seeds.data(), passed * 8ul);
        card_.read(out_amplitudes_, amplitudes.data(), passed * 4ul);
        for (cl_uint i = 0; i < passed; i++) out.push_back({seeds[i], amplitudes[i]});
    }

private:
    enum KernelId { Phase, Score, InitSide, Spread, LookA, BoxSide = LookA, LookB, Amplitude, kKernels };

    const std::string name_;
    const cl_uint groups_;                                // work-groups per launch of the looks and the amplitude
    Program card_;
    cl_kernel kernel_[kKernels];
    uint64_t max_batch_;
    cl_mem phase_seeds_, scored_seeds_, seeds_a_, values_a_, seeds_b_, values_b_, side_a_, side_b_, spill_, out_seeds_, out_amplitudes_, counter_[5];

    // The looks at the spreads of the seeds after the score: those that go on are in seeds_b_, side B's spreads in values_b_.
    cl_uint spreads(cl_uint after_score) {
        const cl_uint score_cap = score_capacity(max_batch_);
        const auto look = [&](cl_mem seeds, cl_mem before, cl_uint n, cl_int side, cl_mem out, cl_mem out_values) {
            if (!n) return n;
            check(clSetKernelArg(kernel_[Spread], 9, kInitGroup * 64, nullptr), "argument");
            launch(Spread, n, kInitGroup, seeds, before, n, side, cl_int(side ? gate::box::kLeastSpreads : gate::box::kLeastSpreadA),
                   out, out_values, counter_[2 + side], score_cap);
            return read_count(2 + side, score_cap);
        };
        const cl_uint after_a = look(scored_seeds_, values_b_, after_score, 0, seeds_a_, values_a_);
        const cl_uint after_looks = look(seeds_a_, values_a_, after_a, 1, seeds_b_, values_b_);
        for (int stage : {2, 3}) card_.clear(counter_[stage], 4);
        return after_looks;
    }
    // The amplitude of `count` seeds: the passed ones go to out_seeds_, their number to the last counter. Look B's results may
    // overwrite `seeds`, which is no longer needed then.
    void soft_stages(cl_mem seeds, cl_uint count, float min_amplitude) {
        const cl_uint score_cap = score_capacity(max_batch_);
        in_launches(count, [&](cl_uint first, cl_uint n) {
            init_side(seeds, first, n, 0, side_a_);
            launch(LookA, std::min(n, groups_) * kGroup, kGroup, seeds, first, n, side_a_, cl_float(biome::kMinSideA),
                   spill_, seeds_a_, values_a_, counter_[2], score_cap);
        });
        const cl_uint after_a = read_count(2, score_cap);
        in_launches(after_a, [&](cl_uint first, cl_uint n) {
            init_side(seeds_a_, first, n, 1, side_b_);
            launch(LookB, std::min(n, groups_) * kGroup, kGroup, seeds_a_, values_a_, first, n, side_b_,
                   cl_float(min_amplitude - biome::kLookGain), spill_, seeds_b_, counter_[3], score_cap);
        });
        const cl_uint after_b = after_a ? read_count(3, score_cap) : 0;
        in_launches(after_b, [&](cl_uint first, cl_uint n) {
            init_side(seeds_b_, first, n, 0, side_a_);
            init_side(seeds_b_, first, n, 1, side_b_);
            launch(Amplitude, std::min(n, groups_) * kGroup, kGroup, seeds_b_, first, n, side_a_, side_b_,
                   cl_float(min_amplitude - biome::kFinerGain), min_amplitude, spill_,
                   out_seeds_, out_amplitudes_, counter_[4], kMaxPassed);
        });
    }
    void box_stages(cl_uint count, float min_amplitude) {
        const cl_uint score_cap = score_capacity(max_batch_);
        add_side(seeds_b_, values_b_, count, 0, biome::kMinSideAAndSpreadB, seeds_a_, values_a_, 2, score_cap);
        add_side(seeds_a_, values_a_, read_count(2, score_cap), 1, min_amplitude, out_seeds_, out_amplitudes_, 4, kMaxPassed);
    }
    void add_side(cl_mem seeds, cl_mem values, cl_uint count, int side, float least, cl_mem out_seeds, cl_mem out_values, int stage,
                  cl_uint capacity) {
        in_launches(count, [&](cl_uint first, cl_uint n) {
            init_side(seeds, first, n, side, side_a_);
            launch(BoxSide, std::min(n, groups_) * kBoxGroup, kBoxGroup, seeds, values, first, n, side_a_, cl_int(side), cl_float(least),
                   out_seeds, out_values, counter_[stage], capacity);
        });
    }
    template <class... Arguments> void launch(KernelId id, size_t items, size_t group, const Arguments &...arguments) {
        card_.launch(kernel_[id], items, group, arguments...);
    }
    void init_side(cl_mem seeds, cl_uint first, cl_uint n, cl_int side, cl_mem sides) {
        check(clSetKernelArg(kernel_[InitSide], 5, kInitGroup * 256, nullptr), "argument");
        launch(InitSide, n, kInitGroup, seeds, first, first + n, side, sides);
    }
    template <class Stage>
    void in_launches(cl_uint count, Stage stage) {
        for (cl_uint first = 0; first < count; first += kLaunch) {
            stage(first, std::min(kLaunch, count - first));
            card_.flush();
        }
    }
    cl_uint read_count(int stage, cl_uint capacity) {
        cl_uint n;
        card_.read(counter_[stage], &n, 4);
        return checked_count(stage, n, capacity);
    }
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
