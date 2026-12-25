# What comes from others

| Component | Source | License | Use |
|---|---|---|---|
| `core/worldgen_data.hpp` | written by `core/tools/worldgen_data.py` from the reports of Minecraft's own data generator (`make data`) | Minecraft is © Mojang | Minecraft 26.3 biome tree and terrain spline |
| `MC-Measure/` (git submodule) with its copy of [Cubiomes](https://github.com/Cubitect/cubiomes) | [ImAchievers/MC-Measure](https://github.com/ImAchievers/MC-Measure) | MIT, © 2026 ImAchievers; Cubiomes: MIT, © 2020 Cubitect | a separate program, `bin/mcmeasure`, that confirms the largest finds |

Two ideas come from [COMMISSION](https://github.com/MinecraftAtHome/COMMISSION) by MinecraftAtHome: screening seeds by the
noise's y offset, and scanning the world as shifted copies of the periodic first noise side. No COMMISSION code is included.

Some of the seeds in `finds.csv` and `tests/` were discovered by others and come from public lists.
