# deep-dark

Finds very large deep dark areas in Minecraft Java 26.3 (default world type) by searching whole random worlds with the
graphics card and the processor, adapting to the computer by itself.

A size is the area in blocks² of the connected deep dark at Y=-64, counted in cells of 4 x 4 blocks that touch side by
side.

## Discovered seeds

[finds.csv](finds.csv) is a dataset of discovered seeds, with position and size.

Check one with `bin/flood SEED X Z` or [MC-Measure](https://github.com/ImAchievers/MC-Measure): `bin/mcmeasure SEED X Z -64`
(-64 is the height). A search has every new largest find confirmed by MC-Measure.

## Quick start

Linux needs `make`, `gcc`, `g++` (C++20) and, for a graphics card, the CUDA toolkit (NVIDIA) or OpenCL.

Windows needs [MSYS2](https://www.msys2.org) and the usual driver of the graphics card. Open "MSYS2 UCRT64" from the start menu,
install the tools, and go on in the same window:

```sh
pacman -S --needed git make diffutils mingw-w64-ucrt-x86_64-{gcc,opencl-headers,opencl-icd}
```

```sh
git clone --recursive https://github.com/vivi2x/deep-dark.git
cd deep-dark
make -j
bin/deep-dark-search
```

It runs until Ctrl+C, with a status every 10 seconds. Output: `deep-dark.finds.csv` (measured), `deep-dark.sites.csv`
(estimates).

The size it looks for rises as finds come in; `min_size=N` sets a fixed one, in million blocks².
All options: [core/README.md](core/README.md).

## License

MIT, see [LICENSE](LICENSE). What comes from others: [THIRD_PARTY.md](THIRD_PARTY.md).
