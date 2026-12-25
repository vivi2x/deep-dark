// The size of the patch at a place, with our own flood fill over World::cell(): slow, and the reference for everything faster.
//   flood SEED X Z [STEP]     X and Z in blocks, STEP: quarts between the points. With 1 it is the size of the measurement.
#include "flood.hpp"
#include <charconv>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kReach = 24000;                             // quarts from the place on each axis

template <class T> bool parse(const char *text, T &value) {
    const char *end = text + std::strlen(text);
    const auto [stop, error] = std::from_chars(text, end, value);
    return error == std::errc() && stop == end && stop != text;
}

}  // namespace

int main(int argc, char **argv) {
    int64_t seed;
    int x, z, step = 1;
    if (argc < 4 || argc > 5 || !parse(argv[1], seed) || !parse(argv[2], x) || !parse(argv[3], z) ||
        (argc == 5 && (!parse(argv[4], step) || step < 1 || step > kReach))) {
        std::fprintf(stderr, "usage: flood SEED X Z [STEP]     X Z in blocks, STEP in quarts\n");
        return 2;
    }
    worldgen::World world{uint64_t(seed)};
    const int x0 = x >> 2, z0 = z >> 2;                   // rounds down: the quart of the block
    if (std::max(std::abs(int64_t(x0)), std::abs(int64_t(z0))) > worldgen::kBorder || world.cell(x0, z0) != worldgen::Cell::Counted) {
        std::fprintf(stderr, "no %s at %d %d\n", biome::kName, x, z);
        return 1;
    }
    const auto cells = [&](const int *px, const int *pz, int n) {
        CellMasks masks{0, 0};
        for (int i = 0; i < n; i++) {
            const worldgen::Cell cell = world.cell(px[i], pz[i]);
            masks.counted |= int(cell == worldgen::Cell::Counted) << i;
            masks.crossed |= int(cell == worldgen::Cell::Crossed) << i;
        }
        return masks;
    };
    // Coarse points need the diagonals too: else a thin link between them breaks the patch.
    Flood flood;
    const FloodArea area = flood.run_eight(cells, x0, z0, step, kReach, step == 1 ? Flood::Four : Flood::Eight);
    std::printf("%.0f blocks^2%s\n", area.blocks(step),
                area.cut_off ? " (cut off: the patch reaches farther than the fill)" : "");
}
