# Plots Directory - Minecraft Generation Visualizations

This directory contains only the active publication figures, animations, and flow diagrams referenced by the root `README.md`, together with `manifest.json` tracking render provenance and source hashes.

## Active Visualizations

| File | Generator | Description |
|---|---|---|
| `dragon_pathfinding_hero.gif` | `Code/dragon_pathfinding.py` | 24-node graph pathfinding, all 11 Java 1.16.1 dragon phases, crystal HUD, and steering effects |
| `dragon_holding_strafe.gif` | `Code/dragon_pathfinding.py` | Detail clip: holding pattern and fireball strafing |
| `dragon_landing_perch.gif` | `Code/dragon_pathfinding.py` | Detail clip: landing approach, sitting phases, and charging player |
| `dragon_takeoff.gif` | `Code/dragon_pathfinding.py` | Detail clip: damage-triggered takeoff and return to outer ring |
| `dragon_trajectory_ensemble.gif` | `Code/dragon_pathfinding.py` | 480 seeded landing approaches with binary cell occupancy and top 10 legal-edge usage |
| `lcg_bit_extraction.png` | `Code/mathematical_foundations.py` | 64 exact 48-bit Java Random updates and high-bit extraction raster |
| `brownian_noise_composition.png` | `Code/mathematical_foundations.py` | Four weighted octaves, combined field, and 1D cross-section slice |
| `seed_loading.gif` | `Code/seed_loading.py` | 21x21 spawn region (441 chunks) progressing to `FULL` beside its 45x45 dependency tracker |
| `structure_placement.gif` | `Code/structure_placement.py` | Java 1.16.1 Overworld structure candidates (scheduled for Phase 2 redesign and regeneration) |
| `multi_structure_generation.gif` | `Code/multi_structure_generation.py` | Java 1.16.1 Nether fortress, bastion, and ruined-portal candidates (scheduled for Phase 2 redesign and regeneration) |
| `stronghold_rings.png` | `Code/stronghold_distribution.py` | 128 seeded stronghold candidates across 8 rings and first-ring 112-block search detail |
| `end_dimension_overview.png` | `Code/end_dimension_overview.py` | 32-bit overflow moire lattice, central fight arena, and first outer-island ring |
| `end_structure_generation.png` | `Code/end_structure_generation.py` | End City 4-sample `WORLD_SURFACE_WG` height-60 qualification gate |
| `world_generation_flow.svg` | `Code/readme_diagrams.py` | Seed-to-world pipeline diagram |
| `noise_composition_flow.svg` | `Code/readme_diagrams.py` | Multi-octave noise composition diagram |
| `structure_candidate_flow.svg` | `Code/readme_diagrams.py` | Random-spread structure candidate diagram |
| `dragon_navigation_flow.svg` | `Code/readme_diagrams.py` | Ender Dragon graph, phase, and steering diagram |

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
python -m Code --only lcg_bit_extraction
python -m Code
```

See `docs/ROADMAP.md` for planned Phase 2 visual upgrades and `Plots/manifest.json` for per-target source provenance.
