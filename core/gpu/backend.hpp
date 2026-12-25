#pragma once
// What a graphics card can take over. Each function returns null if this build or this machine cannot do it, and then
// says why on stderr if the card exists but is unsuitable.
#include "gate.hpp"
#include <memory>
#include <string>

namespace gpu {

class Gate {
public:
    static constexpr uint64_t kMaxBatch = 1ULL << 32;     // walk positions per call; larger ones gain nothing
    virtual ~Gate() = default;
    virtual std::string name() const = 0;
    virtual uint64_t max_batch() const = 0;               // kMaxBatch, or less on a card with little memory
    // Same contract as gate::gate_on_cpu; count is a multiple of kRun * 256.
    virtual void run(uint64_t start, uint64_t count, float min_amplitude, std::vector<gate::Seed> &out) = 0;
};

// Cards that are there but cannot take the gate, for tests/.
inline int broken_cards = 0;

// Seeds that fit; reports if some did not.
unsigned checked_count(int stage, unsigned count, unsigned capacity);

std::unique_ptr<Gate> open_cuda_gate(int device);
std::unique_ptr<Gate> open_opencl_gate(int device);

}  // namespace gpu
