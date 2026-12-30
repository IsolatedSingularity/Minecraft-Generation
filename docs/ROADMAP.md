# Minecraft Generation Roadmap

This roadmap tracks the phased cleanup, accuracy hardening, visual redesign, and interactive viewer upgrades for **Minecraft Generation**. Every phase includes explicit testing and QA exit gates that must pass before moving to the next phase.

---

## Version & Accuracy Policy

- **Primary target (Python simulations & math study)**: **Minecraft Java Edition 1.16.1**, verified against the private local 1.16.1 source corpus (`Game Reference/`) and vendored Cubiomes (`Viewer/vendor/cubiomes/`, pinned to `MC_1_16_1`).
- **Later-version extensions (latest Prism instance / Java 1.21+)**: Kept explicitly separated and labeled rather than silently mixed into 1.16.1 claims. Planned uses:
  1. Adding a version switcher (`1.16.1` vs `1.21+`) in **Seed Atlas** using the `MC_1_21` support already compiled inside vendored Cubiomes.
  2. Refreshing the **3D Structure Viewer** later-version overlay (`Assets/minecraft_later_versions/viewer/`) from the local Prism client JAR.
  3. Adding an explicit **1.16.1 vs. Modern (1.18+/1.21+)** comparison study (2D biome layers vs. 6D Continentalness/Erosion/Weirdness noise splines and noise caves).
- **Parity contract**: Every output is explicitly classified as one of:
  1. *Source-exact* (Java RNG, structure candidate coordinates, biome IDs, 128 stronghold candidates, End overflow predicate, 24-node dragon topology, 11 phase transitions).
  2. *Base-density / heightmap exact* (Overworld/Nether/End density stacks and `WORLD_SURFACE_WG` base heights without full carver/decorator block serialization).
  3. *Deliberately modeled presentation* (async chunk-loading worker schedule, 2D planar dragon steering, visual relief shading).

---

## Phase 1: Repository Cleanup, Indexing & P0 Accuracy Fix

**Goals:**
1. **Fix P0-1 (Critical)**: Invert `StructureConfig.uniform` in `Code/core/structures.py` so **uniform** spread is the default and only `OCEAN_MONUMENT`, `WOODLAND_MANSION`, and `END_CITY` use **triangular** spread, matching Java 1.16.1 `StructureFeature.method_27219()` and Cubiomes.
2. **Fix core drift**: Update `Code/core/constants.py` `DRAGON_STATES` to all 11 Java 1.16.1 phases; remove legacy sine-wave `Code/core/noise.py`; clean `Code/core/__init__.py`.
3. **Prune bloat (~105 MB tracked)**:
   - Remove the 13 unreferenced plots, `Plots/archive/legacy-2026-07-26/`, and the 48.7 MB legacy `Plots/dragon_pathfinding.gif`.
   - Remove 8 legacy/orphaned scripts in `Code/` (`minecraftStructureAnalysis_backup.py`, `minecraftGeneration.py`, `minecraftMathematicalAnalysis.py`, `minecraftExtendedAnimations.py`, `minecraftAnimations.py`, `minecraftStructureAnalysis.py`, `oneshot_dragon.py`, `redstone_quasi_connectivity.py`) and stray empty `Code/tests/`.
   - Remove stale `.jenova-research/` and untracked `OPEN_PROBLEMS.md` (relevant long-term research ideas preserved below).
4. **Reorganize & index**:
   - Keep familiar top-level names (`Code/`, `Plots/`, `Assets/`, `Viewer/`, `Audits/`) and add `docs/`.
   - Move `archives/` to `docs/research/viewer_1_16_1_archive/` and `NEW; Map Mod/` to `docs/research/xaero_world_map/`.
   - Move root `pngfind.com-ender-dragon-png-6585528.png` into `Assets/sprites/ender_dragon.png`.
   - Make `Code/` cleanly importable from the repository root (`python -m Code ...` and `python Code/render_all.py`) and add CLI flags (`--list`, `--only`, `--seed`) plus `Plots/manifest.json` staleness tracking.
   - Deduplicate `.gitignore` and refresh `README.md`, `Code/README.md`, `Plots/README.md`, `docs/INDEX.md`, and `AGENTS.md`.

**Phase 1 Testing & QA Gates:**
- [x] **Cubiomes differential parity suite** (`tests/test_cubiomes_parity.py` + `tests/cubiomes_oracle.mjs` + frozen `tests/fixtures/cubiomes_1_16_1_oracle.json`): verifies all 11 Overworld structures, Nether Fortress/Bastion/Ruined Portal, End City, Pillager Outpost 1/5 + village exclusion, all 128 Stronghold candidates (exact first pre-search candidate + 8-ring radial bands), and Overworld/Nether biomes across 5 seeds (`42`, `0`, `-1`, `-4172144997902289642`, `1234567890123456789`) and negative/positive regions.
- [x] **Python unit & asset test suite**: `python -m unittest discover -s tests -v` passes (41/41 tests, zero skipped checks).
- [x] **Import & CLI smoke checks**: `python -m Code --list`, `python Code/render_all.py --list`, and `cd Code && python render_all.py --list` all succeed cleanly.
- [x] **Viewer smoke suite**: All 5 Node smoke tests (`builtins`, `client-assets`, `worldgen-registry`, `later-assets`, `legacy1161`) pass after reorganization.
- [x] **CI hardening**: `.github/workflows/tests.yml` runs Python tests, root CLI check, Viewer smoke suite, and live Cubiomes WASM differential parity checks on push and PRs.

---

## Phase 2: Visual Redesign & Regeneration (Overworld, Nether, Spawn, Diagrams, Secondary Figures)

**Goals:**
1. **Overworld & Nether Structure Placement Overhaul** (`Code/structure_placement.py`, `Code/multi_structure_generation.py`):
   - Replace the 52,480-block sub-Nyquist 161x161 noise soup with a **legible regional scale** (approx. 8x8 regions = 4,096x4,096 blocks for Overworld; 6x6 regions = 2,592x2,592 blocks for Nether) rendered with smooth, high-resolution (>=512x512) hillshaded biome maps (retiring aliased `mod 16` block-texture sampling at macro scale).
   - Render visible region grids (`32x32` Overworld, `27x27` + `25x25` Nether), active candidate windows (`24x24`, `23x23`, `15x15`), **matching** icons between map and legend, and a clear distinction between **biome-viable** structures and **biome-rejected** candidates.
   - Add a working, terrain-backed single-region anatomy inset showing the live LCG roll and `(offset_x, offset_z)` under the corrected Phase 1 spread rules.
   - Keep animated GIFs sharp (128-256 colors with stable palette) while shrinking file size from ~28-30 MB down to ~3-8 MB each.
2. **Preparing Spawn Region Upgrade** (`Code/seed_loading.py`):
   - Support arbitrary seeds via CLI (with a visually varied default seed showcasing rivers, coastlines, forests, and hills instead of flat snow).
   - Replace the rigid concentric square wave with a realistic **simulated asynchronous worker pool** (priority ticket frontier + dependency-halo backpressure).
   - Differentiate visual passes beyond stage 5 (`BIOMES` -> `NOISE` relief -> `SURFACE` -> `FEATURES` vegetation/water cues -> `LIGHT` shading -> `FULL` completion highlight).
   - Unify the tracker and legend color palettes so all displayed statuses match 1:1.
3. **Publication-Grade Vector SVG Diagrams** (`Code/readme_diagrams.py`):
   - Replace the bare rounded-box Matplotlib flowcharts with structured, publication-grade dark-theme SVG diagrams featuring subsystem grouping, exact formulas/bit-widths (`48-bit LCG`, `32x32 / 24x24`, `P = 1/(3 + c)`), orthogonal/curved routing, and clear typographic hierarchy.
4. **Secondary Figure Polish**:
   - **Stronghold Rings** (`stronghold_distribution.py`): Fix Ring 1 (`±3,100` blocks) so it renders high-res smooth biomes instead of upscaling a 19x19 crop from the 52k cache.
   - **End Structure Generation** (`end_structure_generation.py`): Increase heightmap sampling resolution (e.g., 360-450 px instead of 101 px), smooth End-stone relief, and improve contrast of qualified/rejected End City starts and outer gateways.
   - **Brownian Noise Composition** (`mathematical_foundations.py`): Normalize each octave panel to its own amplitude range with explicit weight badges (`x1`, `x1/2`, `x1/4`, `x1/8`) so Octaves 2 and 3 are clearly visible, while keeping the 1D profile slice in true weighted scale.
   - **Dragon Trajectory Ensemble** (`dragon_pathfinding.py`): Mask zero-density heatmap bins to transparent (`alpha=0`) so the dark bounding square no longer clips the End island contour.
5. **Memory & Manifest Discipline**:
   - Explicit Matplotlib figure cleanup (`plt.close('all')` + `gc.collect()`) between renders in `Code/render_all.py`.
   - Record updated source hashes, seeds, and parameters in `Plots/manifest.json`.

**Phase 2 Testing & QA Gates:**
- [x] **Visual inspection QA**: Visually inspected all 3 upgraded PNGs (`brownian_noise_composition.png`, `stronghold_rings.png`, `end_structure_generation.png`), extracted frames of all 4 updated GIFs (`structure_placement.gif`, `multi_structure_generation.gif`, `seed_loading.gif`, `dragon_trajectory_ensemble.gif`), and XML-validated all 4 native vector SVGs—catching and fixing label overlaps, edge-region terrain padding, and palette drift.
- [x] **Numerical accuracy QA**: Verified rendered Overworld and Nether candidates and viability against the Java 1.16.1 Cubiomes WASM oracle (`tests/test_cubiomes_parity.py`, 41/41 passing).
- [x] **Any-seed smoke QA**: Rendered LCG, Brownian, Strongholds, Overworld, Nether, and Spawn Region for both positive (`1337`) and signed 64-bit negative (`-735619973123456789`) seeds cleanly with zero hardcoded seed assumptions.
- [x] **Asset budget & timing QA**: `tests/test_assets.py` passes with tighter file-size budgets (`structure_placement.gif` 15.39 MB vs. 29.82 MB; `multi_structure_generation.gif` 12.24 MB vs. 27.63 MB; total `Plots/` down to 101.51 MB from 230.7 MB).
- [x] **Memory & manifest hygiene**: `Code/render_all.py` calls `plt.close('all')` + `gc.collect()` after every render target and updates `Plots/manifest.json` with current SHA-256 source hashes.

---

## Phase 3: Interactive Viewer Hardening, Xaero-Style Map & Modern-Version Bridge

**Goals:**
1. **Fix `PRE_IMPLEMENTATION_QA.md` Viewer Bugs**:
   - `P1-1`: Prevent 32,768 `StructureHit` buffer overflow on large viewports (chunked/paginated queries or zoom-gated caps + graceful cancellation).
   - `P1-2`: Run `mc1161-smoke` / WASM checks in PR CI so wrapper C source and committed `mc1161.wasm` cannot drift.
   - `P1-5`: Add `worker.onerror` and `worker.onmessageerror` recovery so dead workers never leave promises hanging.
   - `P2-5 / P2-7 / P2-8`: Harden URL hash coordinate validation, bound malformed NBT allocations in `Viewer/src/nbt.js`, and clamp default Seed Atlas navigation to the vanilla Java 1.16.1 world border (`±29,999,984`) with an explicit extended-math option.
   - Replace `Viewer/previews/seed-map.png` with a clean, fully loaded capture (removing `"Biome loading..."`).
2. **Xaero-Inspired Map Rendering Upgrades** (from `docs/research/xaero_world_map/`):
   - Cleaner biome shading, slope/contour relief, legible Nether cave-layer controls (`Top Y` style), and crisp structure iconography.
3. **Latest Prism Instance / Modern Minecraft Bridge (Java 1.21+)**:
   - Expose a version selector in Seed Atlas (`Java 1.16.1` vs `Java 1.21+`) leveraging the `MC_1_21` tables already inside `Viewer/vendor/cubiomes/`.
   - Refresh the 3D Structure Viewer later-version overlay from the local Prism client JAR when desired.
   - Optional: add a dedicated **1.16.1 vs. Modern Worldgen** comparison notebook/figure (2D layers vs. 6D climate splines + noise caves).

**Phase 3 Testing & QA Gates:**
- [ ] **Viewport stress test**: Enable all Overworld structure layers at 25k, 30k, 90k, and 140k spans without overflow, crash, or stale results.
- [ ] **Worker fault injection test**: Force a worker error mid-request and confirm pending promises reject cleanly and worker pool recovers.
- [ ] **World-border & hash fuzz tests**: Validate `±29,999,984`, `NaN`, `Infinity`, and malformed URL fragments.
- [ ] **NBT parser fuzz test**: Confirm truncated/negative/oversized NBT inputs fail fast with controlled errors.
- [ ] **WASM + Viewer build & audit**: `npm run build`, all Viewer smoke tests, and `mc1161-smoke` pass in CI.

---

## Future Research Backlog (Preserved Ideas)

- **Multi-Octave 3D Noise Acceleration**: Optional Numba/C/WASM acceleration for dense 3D volumetric slices (`vanilla_terrain.py`).
- **Stronghold Angular Anisotropy Study**: Quantify statistical deviations in the 128-stronghold polar distribution under Java's 48-bit LCG.
- **Ender Dragon Stationary Distribution**: Analytic Markov-chain stationary distribution over the 24-node graph as a function of living crystals (`P(perch) = 1 / (3 + c)`).
- **Local Workspace Hygiene (Optional)**: Externalize gitignored `.oracle-bin/` (~1.83 GB of local Emscripten/build caches) outside the repository directory when convenient, and optionally inspect `.git` object history (~924 MB from historical large GIFs).
