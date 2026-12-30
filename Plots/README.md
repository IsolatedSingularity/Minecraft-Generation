# Plots Directory - Minecraft Generation Visualizations

This directory contains only the active publication figures, animations, vector SVG flow diagrams, and vector SVG legend strips referenced by the root `README.md`, together with `manifest.json` tracking render provenance and source hashes.

## Active Visualizations

| File | Generator | Description |
|---|---|---|
| `dragon_pathfinding_hero.gif` | `Code/dragon_pathfinding.py` | Slate Card 24-node graph pathfinding, all 11 Java 1.16.1 dragon phases, crystal HUD, and steering effects |
| `dragon_pathfinding.gif` | Legacy archive (`1280x720`, 25 fps) | Original fast diamond-dragon pathfinding animation preserved at the bottom of `README.md` |
| `dragon_holding_strafe.gif` | `Code/dragon_pathfinding.py` | Slate Card detail clip: holding pattern and fireball strafing |
| `dragon_landing_perch.gif` | `Code/dragon_pathfinding.py` | Slate Card detail clip: landing approach, sitting phases, and charging player |
| `dragon_takeoff.gif` | `Code/dragon_pathfinding.py` | Slate Card detail clip: damage-triggered takeoff and return to outer ring |
| `dragon_trajectory_ensemble.gif` | `Code/dragon_pathfinding.py` | Slate Card 480-route landing ensemble with zero-masked occupancy and enlarged top 10 legal-edge bars |
| `lcg_bit_extraction.png` | `Code/mathematical_foundations.py` | Slate Card 48-bit LED register, LSB periodicity strip, and high-bit vs. low-bit 2D phase-space proof |
| `brownian_noise_composition.png` | `Code/mathematical_foundations.py` | Cumulative 1-to-4 octave topographic build-up, stacked 1D octave waves, and filled `z = 0` elevation profile |
| `seed_loading.gif` | `Code/seed_loading.py` | Slate Card 1:1 Overworld 21x21 spawn region (seed 314159) beside 45x45 async dependency halo |
| `seed_loading_nether.gif` | `Code/seed_loading.py` | Compact Nether 21x21 chunk preparation over Multi-Noise biomes and Y=31 lava sea |
| `seed_loading_end.gif` | `Code/seed_loading.py` | Compact End central-arena chunk preparation showing island and spikes emerging at `FEATURES` |
| `structure_placement.gif` | `Code/structure_placement.py` | Two-card Overworld 8x8 structure map (4,096x4,096 blocks, seed 42) and magnified active region |
| `multi_structure_generation.gif` | `Code/multi_structure_generation.py` | Two-card Nether 6x6 map (2,592x2,592 blocks, seed 42) with shared 27x27 roll, 25x25 portals, and 5-slot roll indicator |
| `end_structure_placement.gif` | `Code/end_structure_generation.py` | Two-card End City 20x20 grid (6,400x6,400 blocks, seed 42) with magnified 9x9 window and rotated 4-corner `H_min >= 60` gate |
| `stronghold_rings.png` | `Code/stronghold_distribution.py` | Three-card 128 seeded stronghold candidates over hillshaded seed-42 biomes, Ring-1 relocation zoom, and ring counts |
| `end_dimension_overview.png` | `Code/end_dimension_overview.py` | Three-card 32-bit overflow moire lattice, central fight arena, and first outer-island ring |
| `world_generation_flow.svg` | `Code/readme_diagrams.py` | 880px native vector SVG: seed-to-world pipeline |
| `noise_composition_flow.svg` | `Code/readme_diagrams.py` | 880px native vector SVG: multi-octave noise composition |
| `structure_candidate_flow.svg` | `Code/readme_diagrams.py` | 880px native vector SVG: uniform vs. triangular structure candidate pipeline |
| `dragon_navigation_flow.svg` | `Code/readme_diagrams.py` | 880px native vector SVG: Ender Dragon 24-node graph, 11 phases, and steering loop |
| `legend_lcg_bits.svg` | `Code/core/svg_legends.py` | Java 48-bit LCG state update and returned/internal bit legend strip |
| `legend_brownian_noise.svg` | `Code/core/svg_legends.py` | Brownian noise octave curve and normalized field scale legend strip |
| `legend_spawn_statuses.svg` | `Code/core/svg_legends.py` | Shared 12-status chunk pipeline legend for Overworld, Nether, and End chunk preparation |
| `legend_overworld_structures.svg` | `Code/core/svg_legends.py` | Overworld structure marker and biome palette legend strip |
| `legend_nether_structures.svg` | `Code/core/svg_legends.py` | Nether structure, grid, Multi-Noise biome, and lava legend strip |
| `legend_strongholds.svg` | `Code/core/svg_legends.py` | Stronghold ring band, search radius, and relocation marker legend strip |
| `legend_end_overview.svg` | `Code/core/svg_legends.py` | End dimension overflow, spike, gateway, and void gulf legend strip |
| `legend_end_structures.svg` | `Code/core/svg_legends.py` | End City, outer gateway, height contour, and viridis scale legend strip |

## Mathematical Basis (Java 1.16.1)

- **Java Random LCG**: `seed = (0x5DEECE66D * seed + 0xB) & ((1 << 48) - 1)`
- **Region Seed**: `world_seed + 341873128712 * region_x + 132897987541 * region_z + salt` (signed 64-bit)
- **Spread Rule**: Uniform `nextInt(spacing - separation)` by default; triangular `(nextInt(w) + nextInt(w)) // 2` for Ocean Monuments, Woodland Mansions, and End Cities
- **Stronghold Rings**: 8 rings with counts `[3, 6, 10, 15, 21, 28, 36, 9]` (128 total; Ring 1 spans 1,408 to 2,688 blocks)
- **Dragon Perch Roll**: `P(perch) = 1 / (3 + crystals_alive)`

## Regenerating Outputs

From the repository root:

```bash
python -m Code --list
python -m Code --only end_structure_placement --seed 42
python -m Code
```

See `docs/ROADMAP.md` for project phases and `Plots/manifest.json` for per-target source provenance.
