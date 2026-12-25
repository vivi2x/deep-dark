#!/usr/bin/env python3
"""Writes core/worldgen_data.hpp, the terrain spline and the biome tree, from the game's own data generator.

    worldgen_data.py SERVER_JAR > core/worldgen_data.hpp

SERVER_JAR: Minecraft Java server.jar, from the version manifest at piston-meta.mojang.com. Needs the Java that it needs.
"""
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import textwrap
import zipfile
from pathlib import Path

# The inputs of the spline, in the order in which core/spline.hpp gathers them.
SPLINE_AXES = ["continents", "erosion", "ridges_folded", "ridges"]
# The six climate values, then the offset, which the game's tree treats like a seventh.
DIMENSIONS = ["temperature", "humidity", "continentalness", "erosion", "depth", "weirdness", "offset"]
# Per node of the biome tree: 6 in 26.2, 19 in 26.3. It only decides between biomes that are exactly equally near. 6 stays:
# sizes are compared with a list measured like 26.2.
CHILDREN = 6


def as_float(value):
    """The game calculates with 32-bit floats."""
    return struct.unpack("f", struct.pack("f", value))[0]


def run_data_generator(server_jar, folder):
    subprocess.run(["java", "-DbundlerMainClass=net.minecraft.data.Main", "-jar", Path(server_jar).resolve(),
                    "--reports", "--server", "--output", "out"], cwd=folder, check=True, stdout=sys.stderr)
    return Path(folder) / "out"


# ---- the terrain spline
def find_spline(node):
    """The one spline inside a density function."""
    if not isinstance(node, dict):
        return None
    if node.get("type") == "minecraft:spline":
        return node["spline"]
    return next((found for found in map(find_spline, node.values()) if found), None)


def flatten_spline(root):
    """Nodes (axis, value, [(location, derivative, child)]) with the root first and equal nodes only once."""
    nodes, index_of = [], {}

    def add(spline):
        key = json.dumps(spline, sort_keys=True)
        if key not in index_of:
            index = index_of[key] = len(nodes)
            nodes.append(None)
            if isinstance(spline, dict):
                axis = SPLINE_AXES.index(spline["coordinate"].removeprefix("minecraft:overworld/"))
                points = [(p["location"], p["derivative"], add(p["value"])) for p in spline["points"]]
                nodes[index] = (axis, 0.0, points)
            else:
                nodes[index] = (0, spline, [])
        return index_of[key]

    add(root)
    return nodes


# ---- the biome tree, built like the game's Climate.RTree
class Node:
    def __init__(self, box, children=(), biome=0):
        self.box, self.children, self.biome = box, list(children), biome    # box: (min, max) for each dimension


def parent_of(children):
    box = [(min(low for low, _ in sides), max(high for _, high in sides)) for sides in zip(*(c.box for c in children))]
    return Node(box, children)


def centre(node, dimension):
    low, high = node.box[dimension]
    return int((low + high) / 2)                          # towards zero, as in Java


def sort_by(nodes, first_dimension, absolute):
    """By the centres in first_dimension, ties by those of the following dimensions. Stable."""
    order = [(first_dimension + k) % len(DIMENSIONS) for k in range(len(DIMENSIONS))]
    size = abs if absolute else int
    nodes.sort(key=lambda node: [size(centre(node, d)) for d in order])


def buckets_of(nodes):
    size = int(CHILDREN ** math.floor(math.log(len(nodes) - 0.01) / math.log(CHILDREN)))
    return [parent_of(nodes[i:i + size]) for i in range(0, len(nodes), size)]


def cost(node):
    return sum(high - low for low, high in node.box)


def build_tree(nodes):
    if len(nodes) == 1:
        return nodes[0]
    if len(nodes) <= CHILDREN:
        return parent_of(sorted(nodes, key=lambda node: sum(abs(centre(node, d)) for d in range(len(DIMENSIONS)))))
    splits = []                                           # (total cost, dimension, buckets)
    for dimension in range(len(DIMENSIONS)):
        sort_by(nodes, dimension, False)                  # each sort starts from the order that the last one left
        buckets = buckets_of(nodes)
        splits.append((sum(map(cost, buckets)), dimension, buckets))
    _, dimension, buckets = min(splits, key=lambda split: split[0])    # the first of equally cheap ones
    sort_by(buckets, dimension, True)
    return parent_of([build_tree(bucket.children) for bucket in buckets])


def biome_ids():
    """The numbers of the biomes, as in biome.hpp (kId), by name."""
    lines = Path(__file__).with_name("biome_ids.txt").read_text().splitlines()
    return {name: int(number) for number, name in map(str.split, lines)}


def biome_leaves(report):
    def quantize(value):
        return int(as_float(as_float(value) * 10000))

    def interval(value):
        low, high = value if isinstance(value, list) else (value, value)
        return quantize(low), quantize(high)

    ids, leaves = biome_ids(), []
    for entry in report["biomes"]:
        box = [interval(entry["parameters"][d]) for d in DIMENSIONS]
        leaves.append(Node(box, biome=ids[entry["biome"].removeprefix("minecraft:")]))
    return leaves


def breadth_first(root):
    """All nodes, the children of each one side by side."""
    nodes = [root]
    for node in nodes:                                    # grows while it is walked
        nodes += node.children
    return nodes


# ---- the header
def wrapped(items):
    return textwrap.fill(", ".join(items) + ",", width=125, initial_indent="    ", subsequent_indent="    ",
                         break_long_words=False, break_on_hyphens=False)


def braced(items):
    return "{" + ", ".join(map(str, items)) + "}"


def hex_float(value):
    return re.sub(r"\.?0+p", "p", as_float(value).hex()) + "f"    # exact, without the zeros at the end


def header(version, spline, tree):
    assert all(low == high == 0 for node in tree for low, high in node.box[6:]), "a lookup would have to add the offsets"
    nodes, points = [], []
    for axis, value, its_points in spline:
        nodes.append(braced([axis, len(its_points), len(points), hex_float(value)]))
        points += [braced([hex_float(location), hex_float(slope), child]) for location, slope, child in its_points]
    index_of = {node: i for i, node in enumerate(tree)}

    def tree_text(node):
        low, high = zip(*node.box[:6])
        first = index_of[node.children[0]] if node.children else 0
        return braced([braced(low), braced(high), first, len(node.children), node.biome])

    return f"""// Generated by core/tools/worldgen_data.py from the data generator of Minecraft Java {version}: do not edit.
#pragma once
#include <cstdint>

namespace worldgen {{

// The terrain spline, its root first. A node with points follows one of the inputs (continentalness, erosion, folded ridges,
// weirdness: its axis) through points[first] and the ones behind it; a node without points is the constant value.
struct SplineNode {{
    uint8_t axis, points;
    uint16_t first;
    float value;
}};
struct SplinePoint {{
    float location, slope;
    uint16_t node;                                        // the value there
}};
inline constexpr SplineNode spline_nodes[] = {{
{wrapped(nodes)}
}};
inline constexpr SplinePoint spline_points[] = {{
{wrapped(points)}
}};

// A node of the biome tree: the box of climate values below it, and its children side by side, or the biome of a leaf.
struct TreeNode {{
    int16_t low[6], high[6];
    uint16_t first;
    uint8_t children, biome;
}};
inline constexpr TreeNode biome_tree[] = {{
{wrapped(map(tree_text, tree))}
}};

}}  // namespace worldgen"""


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    server_jar = sys.argv[1]
    with zipfile.ZipFile(server_jar) as jar:
        version = json.loads(jar.read("version.json"))["id"]
    with tempfile.TemporaryDirectory() as folder:
        out = run_data_generator(server_jar, folder)
        offset = json.loads((out / "data/minecraft/worldgen/density_function/overworld/offset.json").read_text())
        biomes = json.loads((out / "reports/biome_parameters/minecraft/overworld.json").read_text())
    tree = breadth_first(build_tree(biome_leaves(biomes)))
    spline = find_spline(offset)
    if spline is None:
        sys.exit("worldgen_data.py: the game's offset.json has no spline")
    print(header(version, flatten_spline(spline), tree))


if __name__ == "__main__":
    main()
