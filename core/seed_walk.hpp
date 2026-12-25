#pragma once
// The order in which seeds are tried, and the first random numbers of a world: what the gates of both styles share.
#include "noise.hpp"
#include <vector>

namespace gate {

using worldgen::Random;

// Seeds are walked in runs of 128: run r holds the seeds x ^ kSeedXor with x = r, r + kGolden, r + 2 kGolden, ...
// The second state word of a seed is then the first one of the next, which saves half of the mixing. Position p of the
// walk is seed number p % 128 of run p / 128.
constexpr int kRun = 128;

struct Seed {
    uint64_t seed;
    float amplitude;                                      // how good it is; the pool hands out the highest first
};

// First two draws of a world; every noise forks from them.
struct Fork { uint64_t a, b; };
HOST_DEVICE inline Fork fork_world(Random world) {
    const uint64_t a = world.next();
    return {a, world.next()};
}
// Random numbers from which a noise draws its two sides. name: of the noise.
HOST_DEVICE inline Random sides_of(Fork world, worldgen::Words name) { return Random(world.a ^ name.a, world.b ^ name.b); }

// Distance of an octave's y offset from the middle of its lattice cell, in units of 2^-32. The offset is 256 times the
// second draw, so its fraction starts at bit 55 of that draw.
HOST_DEVICE inline uint32_t phase_distance(uint64_t a, uint64_t b) {
    Random random(a, b);
    random.next();
    const int32_t d = int32_t(uint32_t(random.next() >> 24) ^ 0x80000000u);
    return d < 0 ? 0u - uint32_t(d) : uint32_t(d);
}

// Calls f(seed, fork) for the seeds at walk positions [start, start + count). count: a multiple of kRun.
template <class F> void walk(uint64_t start, uint64_t count, F &&f) {
    for (uint64_t run = start / kRun, left = count / kRun; left > 0; run++, left--) {
        uint64_t x = run, state = worldgen::mix(x);
        for (int i = 0; i < kRun; i++) {
            const uint64_t seed = x ^ worldgen::kSeedXor, next_state = worldgen::mix(x += worldgen::kGolden);
            f(seed, fork_world(Random(state, next_state)));
            state = next_state;
        }
    }
}

}  // namespace gate
