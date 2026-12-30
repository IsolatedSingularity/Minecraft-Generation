# Code Directory - Minecraft Generation

This directory contains the active Python package implementing Minecraft Java Edition 1.16.1 procedural generation algorithms and figure renderers.

## Running From the Repository Root

`Code/` is an importable Python package with a unified CLI entry point:

```bash
# List all render targets
python -m Code --list

# Render one or more figures (optionally overriding the world seed)
python -m Code --only lcg_bit_extraction stronghold_rings --seed 42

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
| `minecraft_visuals.py` | Terrain cache loader, live Overworld/Nether fallback samplers, and textured terrain raster helpers |
| `structure_visuals.py` | Top-down architectural legend schematics for Overworld and Nether structures |
| `end_visuals.py` | Central End island, fountain, obsidian spikes, and crystal drawing helpers |
| `rendering.py` | Atomic GIF palette optimization and metadata inspection |
| `style.py` | Shared dark-theme Matplotlib typography and palette |

## Visualization Generators (`Code/*.py`)

| Script | Output(s) in `Plots/` | Summary |
|---|---|---|
| `readme_diagrams.py` | `world_generation_flow.svg`, `noise_composition_flow.svg`, `structure_candidate_flow.svg`, `dragon_navigation_flow.svg` | Static architectural flow figures for the root README |
| `mathematical_foundations.py` | `lcg_bit_extraction.png`, `brownian_noise_composition.png` | 48-bit LCG state extraction and weighted fractal Brownian octave composition |
| `seed_loading.py` | `seed_loading.gif` | 21x21 spawn region progression and 45x45 dependency-halo tracker |
| `structure_placement.py` | `structure_placement.gif` | Java 1.16.1 Overworld structure candidates over seed-42 terrain |
| `multi_structure_generation.py` | `multi_structure_generation.gif` | Java 1.16.1 Nether shared fortress/bastion grid and independent ruined portals |
| `stronghold_distribution.py` | `stronghold_rings.png` | 128 stronghold candidates across 8 rings plus first-ring 112-block search detail |
| `end_dimension_overview.py` | `end_dimension_overview.png` | World-border 32-bit overflow lattice, central fight arena, and outer-island ring |
| `end_structure_generation.py` | `end_structure_generation.png` | End City 4-sample height-60 qualification gate and outer gateways |
| `dragon_pathfinding.py` | `dragon_pathfinding_hero.gif`, `dragon_holding_strafe.gif`, `dragon_landing_perch.gif`, `dragon_takeoff.gif`, `dragon_trajectory_ensemble.gif` | Ender Dragon 24-node graph navigation, 11-phase state machine, and 480-route ensemble |
| `render_all.py` | All of the above + `manifest.json` | Unified deterministic CLI renderer with memory cleanup and provenance manifest |

## Verification

Run the numerical, Cubiomes WASM differential parity, and asset integrity tests from the repository root:

```bash
python -m unittest discover -s tests -v
```
