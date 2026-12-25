# core

What all biome search programs share. This folder is the same in every biome repository, so it holds both ways to search,
although most biomes use only one of them. Change it in biome-core only.

## Options

| Option | Meaning |
|---|---|
| `out=PREFIX` | names of the output files (default: the program's name without `-search`) |
| `min_size=N` | fixed size to look for, in million blocks² (default: rises to the goal with the finds; the goal with `seeds=`) |
| `threads=N` | search threads (default: as many as this process and the free memory allow) |
| `gpu=auto` | `auto`, `cuda`, `opencl` or `none` |
| `device=N` | use only this graphics card (default: all; a processor's own graphics only if there is no other) |
| `seeds=FILE` | search the seeds in this file, for example `finds.csv`, instead of random ones |
| `start=N count=N` | part of the seed walk, for repeatable runs |
| `seconds=N` | stop after this time |
| `amp=N` | fixed gate cut instead of the automatic one, not in every biome |
| `serve=ADDR:PORT`, `pull=HOST:PORT` | share seeds between computers, not in every biome |

`bin/NAME-search help` shows what the program takes.

## Building

`make` builds for the graphics cards that it finds the tools for, CUDA or OpenCL, and says at the end which these were. Without
them the search runs on the processor alone, much slower in most biomes. `make CUDA=/path` names the folder of the CUDA toolkit, and `CUDA=0` or
`OPENCL=0` leaves that part out. To build for another computer, use
`OPT="-O3 -march=x86-64-v3"` (processors with AVX2, nearly all since 2015; plain `-O3` runs on older ones too, but half as fast)
and, for CUDA, `ARCH=-arch=all`.

On Windows it builds with the GCC of [MSYS2](https://www.msys2.org) (UCRT64) and uses every card, NVIDIA's too, through OpenCL. The
programs need no other files and run without MSYS2 as well.

`make -j check` checks the program on this computer.

## Output

- `PREFIX.finds.csv`: measured places (`seed,x,z,blocks2`)
- `PREFIX.confirmed.csv`: the largest ones with a second size, `mc_measure`, from [MC-Measure](https://github.com/ImAchievers/MC-Measure)
- `PREFIX.sites.csv`: every promising place with its estimates

The size to look for rises with the finds, so a fast computer soon looks for very large ones only, and a slow one still finds
something. Finds of earlier runs in `PREFIX.finds.csv` count.

## How it works

There are two ways to search. `STYLE` in the biome's Makefile says which one it uses.

Zone search (`zones`):

1. Random numbers alone rule out almost every seed.
2. The best remaining seeds wait in a queue.
3. Each of these worlds is scanned as a whole for places where the needed climate is likely.
4. Flood fills measure the best places, coarse first, then fine.
5. The measurement gives the final size.

Place search (`places`):

1. The random numbers, and in some biomes a score of the noises, pick the worlds worth searching. With a score the best ones
   wait in a queue.
2. Each world is scanned for windows that hold much of the biome.
3. Flood fills measure the best places, coarse first, then fine.
4. The measurement gives the final size.

The measurement counts the connected area of the biome at its height: cells of 4 x 4 blocks that touch side by side, and for
some biomes through rivers, which are not counted. Everything before it is an estimate, so a large place can be missed.

A find that is larger than all before it is measured again by MC-Measure, a program by others with a world generation of its own.
The search prints whether both agree. This takes up to a minute or so, on two threads beside the search. `git clone --recursive` brings
MC-Measure along; else `make` fetches it.

## Several computers

Where graphics cards can do the whole gate, which is every zone search and some place searches, one computer can hand its
gated seeds to others:

```sh
bin/NAME-search serve=192.168.1.10:4000                   # searches, and shares its seeds
bin/NAME-search pull=192.168.1.10:4000                    # takes them, and gates its own as well
```

The first one needs a graphics card. `threads=0 serve=...` only gates; `gpu=none pull=...` only searches.

**There is no authentication: use it in a trusted network only.**

## Graphics cards and memory

A search uses all graphics cards of the computer. CUDA and OpenCL number them differently, so `device=N` may need `gpu=` too.

A thread of a place search can need 350 MB of memory. With little free memory the search starts fewer of them.
