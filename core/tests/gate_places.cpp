// The gate on known large places that it has to let through at its lowest cut. A comparison of devices cannot see a rule that
// drops them, since all of them share it.
//   test_gate FILE         a header line, then "seed,..." per place
#include "gate.hpp"
#include <cinttypes>
#include <cstdio>

int main(int argc, char **argv) {
    FILE *file = argc > 1 ? fopen(argv[1], "r") : nullptr;
    if (!file) return fprintf(stderr, "usage: test_gate FILE\n"), 1;
    char line[256];
    int places = 0, dropped = 0;
    for (int number = 0; fgets(line, sizeof line, file); number++) {
        int64_t seed;
        if (!number || sscanf(line, "%" SCNd64, &seed) != 1) continue;
        places++;
        if (gate::amplitude_of(uint64_t(seed), gate::kLowestCut) != 0) continue;
        dropped++;
        printf("the gate drops seed %" PRId64 "\n", seed);
    }
    fclose(file);
    printf("gate: %d of %d known places pass\n", places - dropped, places);
    return !places || dropped;
}
