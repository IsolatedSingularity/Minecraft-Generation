# Plots Directory - Minecraft Generation Visualizations

This directory contains only the active publication figures, animations, and vector SVG flow diagrams referenced by the root `README.md`, together with `manifest.json` tracking render provenance and source hashes.

## Active Visualizations

| File | Generator | Description |
|---|---|---|
| `dragon_pathfinding_hero.gif` | `Code/dragon_pathfinding.py` | 24-node graph pathfinding, all 11 Java 1.16.1 dragon phases, crystal HUD, and steering effects |
| `dragon_holding_strafe.gif` | `Code/dragon_pathfinding.py` | Detail clip: holding pattern and fireball strafing |
| `dragon_landing_perch.gif` | `Code/dragon_pathfinding.py` | Detail clip: landing approach, sitting phases, and charging player |
| `dragon_takeoff.gif` | `Code/dragon_pathfinding.py` | Detail clip: damage-triggered takeoff and return to outer ring |
| `dragon_trajectory_ensemble.gif` | `Code/dragon_pathfinding.py` | 480 seeded landing approaches with transparent zero-masked binary occupancy and top 10 legal-edge usage |
| `lcg_bit_extraction.png` | `Code/mathematical_foundations.py` | 64 exact 48-bit Java Random updates and high-bit extraction raster |
| `brownian_noise_composition.png` | `Code/mathematical_foundations.py` | Four per-octave normalized spatial scales with explicit weights, combined field, and true-scale 1D slice |
| `seed_loading.gif` | `Code/seed_loading.py` | 1:1 block-scale 21x21 spawn region (seed 314159) with dependency-constrained async frontier and unified 45x45 tracker |
| `structure_placement.gif` | `Code/structure_placement.py` | Regional 8x8 Overworld structure map (4,096x4,096 blocks, seed 42) with viable vs. rejected gating and live region anatomy |
| `multi_structure_generation.gif` | `Code/multi_structure_generation.py` | Regional 6x6 Nether map (2,592x2,592 blocks, seed 42) with shared 27x27 fortress/bastion roll, 25x25 portals, and basalt-delta gating |
| `stronghold_rings.png` | `Code/stronghold_distribution.py` | 128 seeded stronghold candidates over hillshaded seed-42 biomes plus Ring-1 biome-search relocation detail |
| `end_dimension_overview.png` | `Code/end_dimension_overview.py` | 32-bit overflow moire lattice, central fight arena, and first outer-island ring |
| `end_structure_generation.png` | `Code/end_structure_generation.py` | High-resolution End stone relief, 20 outer gateways, and rotated 4-corner `WORLD_SURFACE_WG` height-60 End City gate |
| `world_generation_flow.svg` | `Code/readme_diagrams.py` | Publication-grade vector SVG: seed-to-world pipeline |
| `noise_composition_flow.svg` | `Code/readme_diagrams.py` | Publication-grade vector SVG: multi-octave noise composition |
| `structure_candidate_flow.svg` | `Code/readme_diagrams.py` | Publication-grade vector SVG: uniform vs. triangular structure candidate pipeline |
| `dragon_navigation_flow.svg` | `Code/readme_diagrams.py` | Publication-grade vector SVG: Ender Dragon 24-node graph, 11 phases, and steering loop |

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
python -m Code --only structure_placement --seed 42
python -m Code
```

See `docs/ROADMAP.md` for project status and `Plots/manifest.json` for per-target source provenance.
