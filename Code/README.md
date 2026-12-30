# Code Directory - Minecraft Generation

This directory contains the active Python package implementing Minecraft Java Edition 1.16.1 procedural generation algorithms, figure renderers, and native vector SVG diagrams.

## Running From the Repository Root

`Code/` is an importable Python package with a unified CLI entry point:

```bash
# List all render targets
python -m Code --list

# Render one or more figures (optionally overriding the world seed)
python -m Code --only readme_diagrams structure_placement --seed 42

# Render every README visualization into Plots/
python -m Code

# Refresh Plots/manifest.json without re-rendering
python -m Code --write-manifest
```

Running `python Code/render_all.py` from the repository root or `cd Code && python render_all.py` is also supported.

## Core Library (`Code/core/`)

| Module | Purpose |
|---|---|
| `constants.py` | Java 1.16.1 structure spacings, separations, salts, stronghold rings, and all 11 Ender Dragon phase names |
| `lcg.py` | Bit-exact 48-bit `java.util.Random` (`MinecraftLCG`), region seed, and population seed |
| `vanilla_noise.py` | Java 1.16.1 Perlin, octave Perlin, simplex, and Double Perlin samplers |
| `vanilla_biomes.py` | Complete Overworld `BiomeLayers` graph and five-biome Nether multi-noise classifier |
| `vanilla_terrain.py` | Three-dimensional density and `WORLD_SURFACE_WG` base-height sampling |
| `structures.py` | Exact Java 1.16.1 random-spread candidates (uniform default; triangular for Ocean Monument, Woodland Mansion, and End City), Pillager Outpost gates, and shared Nether fortress/bastion roll |
| `strongholds.py` | Java 1.16.1 8-ring, 128-stronghold preliminary polar candidate iterator |
| `end_generation.py` | End simplex noise (`advance(17292)`), spike layout, 20 gateways, outer-island field, End City 4-corner rotation height gate, and 32-bit overflow mask |
| `dragon.py` | Exact 24-node End navigation graph, adjacency bitmasks, 11 phase types, and reduced-order 2D steering |
| `cubiomes_bridge.py` & `cubiomes_sampler.mjs` | Fast Java 1.16.1 Cubiomes WASM terrain, relief, and structure-viability bridge (with pure-Python fallback) |
| `minecraft_visuals.py` | Cartographic NW-hillshaded Overworld/Nether terrain renderer and fallback samplers |
| `design_system.py` | Shared zero-text-bloat Slate Card layout system and bundled Gabarito typography registration |
| `svg_legends.py` | Native 880px swatch-only vector SVG legend strip generator for README figures |
| `structure_visuals.py` | Top-down architectural structure schematic helpers |
| `end_visuals.py` | Central End island, fountain, obsidian spikes, and crystal drawing helpers |
| `rendering.py` | Atomic GIF palette optimization and metadata inspection |
| `style.py` | Shared dark-theme Matplotlib palette |

## Visualization Generators (`Code/*.py`)

| Script | Output(s) in `Plots/` | Summary |
|---|---|---|
| `readme_diagrams.py` | 4 flow SVGs + 4 legend SVGs | GitHub-native 880px vector architecture diagrams and legend strips |
| `mathematical_foundations.py` | `lcg_bit_extraction.png`, `brownian_noise_composition.png` | 48-bit LCG state extraction and weighted fractal Brownian octave composition |
| `seed_loading.py` | `seed_loading.gif`, `seed_loading_nether.gif`, `seed_loading_end.gif` | Overworld, Nether, and End 21x21 chunk preparation beside 45x45 async dependency halos |
| `structure_placement.py` | `structure_placement.gif` | Two-card Overworld regional structure placement and live region anatomy |
| `multi_structure_generation.py` | `multi_structure_generation.gif` | Two-card Nether shared 27x27 fortress/bastion roll and 25x25 portals |
| `end_structure_generation.py` | `end_structure_placement.gif` | Two-card End City 20x20 grid, 9x9 triangular window, and 4-corner height-60 gate |
| `stronghold_distribution.py` | `stronghold_rings.png` | 128 stronghold candidates across 8 rings plus first-ring relocation detail |
| `end_dimension_overview.py` | `end_dimension_overview.png` | World-border 32-bit overflow lattice, central fight arena, and outer-island ring |
| `dragon_pathfinding.py` | `dragon_pathfinding_hero.gif`, 3 detail clips, `dragon_trajectory_ensemble.gif` | Ender Dragon 24-node graph navigation, 11-phase state machine, and 480-route ensemble |
| `render_all.py` | All of the above + `manifest.json` | Unified deterministic CLI renderer with memory cleanup and provenance manifest |

## Verification

Run the numerical, Cubiomes WASM differential parity, and asset integrity tests from the repository root:

```bash
python -m unittest discover -s tests -v
```
