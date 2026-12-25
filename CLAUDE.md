# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Searches random Minecraft Java 26.3 worlds (default world type) for very large connected deep dark areas. A size is the area in
blocks² at Y=-64, counted in 4x4-block cells that touch side by side. See `README.md` and `core/README.md` (all program options,
output files, platform notes).

## Commands

```sh
git submodule update --init          # MC-Measure, if the clone was not recursive
make -j                              # bin/deep-dark-search, bin/flood, bin/mcmeasure
make CUDA=0                          # or OPENCL=0, CUDA=/path: which graphics card parts to build
make -j check                        # all checks
make check-tiles                     # one check
make clean

bin/deep-dark-search                 # runs until Ctrl+C
bin/deep-dark-search seeds=tests/known_finds.csv out=scratch/t      # search given seeds only
bin/deep-dark-search gpu=none start=0 count=128 min_size=1          # short repeatable run
bin/flood SEED X Z                   # size of the area at a point
bin/mcmeasure SEED X Z -64           # the same by the independent program
```

There is no linter. The build uses `-Wall -Wextra`.

Checks: `check-worldgen` (against `tests/reference.csv`, taken from the game), `check-scan`, `check-shares`, `check-tiles`,
`check-pool`, `check-flood`, `check-options`, `check-search` (the whole search must find the known places), `check-gpu`,
`check-gate-places` (the gate must keep `tests/gate_places.csv`). `check-flood` and `check-pool` use `PLACE` and `SIZE` from the
`Makefile`.

`make data SERVER_JAR=...` regenerates `core/worldgen_data.hpp` and `make reference SERVER_JAR=...` regenerates
`tests/reference.csv`, both from Mojang's server jar. Do not edit either by hand.

## Architecture

### Shared core and biome files

`core/` is the same in every biome search repository. **Change it in the `biome-core` repository only**, not here. What belongs to
deep dark is at the top level:

- `Makefile`: `PROGRAM`, `STYLE`, and the known place for the checks.
- `biome.hpp`: the constants of the gate, scan axes and size cuts. `core/zones/settings.hpp` and `core/pair/noises.hpp` define
  its types.
- `rule.hpp`: `biome::Rule`, which climates are deep dark. `core/world.hpp` includes it by this name.
- `share.hpp`: a measured table, written by `bin/measure_share > share.hpp` (`make bin/measure_share`). Measure it again if
  `kAxis` changes.

`core/` supports two styles, `zones` and `places`. **This repository is `STYLE := zones`**, so it builds `core/pair/` (the gate),
`core/zones/` and `core/gpu/`. `core/places/` and the Makefile branches and tests for it are not used here.

### Pipeline

`core/main.cpp` connects the stages, each on its own threads:

1. Gate (`core/pair/`): rules out almost all seeds from their random numbers. It runs on graphics cards, else on the search
   threads. It exists as CPU (`gate.cpp`), CUDA (`gate_cuda.cu`) and OpenCL (`gate.cl`, `gate_opencl.cpp`) code, which must agree
   (`check-gpu`).
2. `SeedPool`: queue of the best passed seeds. Its cut adapts. `core/network.*` can share it between computers (`serve=`,
   `pull=`).
3. `Searcher` (`core/zones/`, on the CPU): `world_scan` finds likely sites, `zones` builds connected likely areas using
   `share.hpp`, then flood fills go from coarse to fine (`find_piece` in `searcher.hpp`).
4. `Measurer` (`core/measurer.*`): exact size. A new largest find is also measured by `bin/mcmeasure` (`core/confirmer.cpp`).

`Target` (`core/target.hpp`) is the size being searched for. It rises as finds come in, and the `kSizes` cuts in `biome.hpp` are
shares of it. Everything before the measurement is an estimate, so a change to a cut or gate constant trades speed against missed
places.

Coordinates inside the code are mostly quarts (4 blocks). CSV files and command lines use blocks.

## Rules that are easy to break

- Keep `-ffp-contract=off`. The game rounds after every operation, and fused instructions change the last bits of the world
  generation.
- Code must build on Windows with MSYS2 GCC too. CUDA is off there, and `core/system_windows.cpp` replaces `system.cpp`.

## Files

`finds.csv` is the committed dataset of discovered seeds. A run writes `deep-dark.finds.csv`, `.confirmed.csv` and `.sites.csv`,
which git ignores. Earlier finds in `PREFIX.finds.csv` affect the target size of the next run with the same `out=`.
