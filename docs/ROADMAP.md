# Minecraft Generation Roadmap

This roadmap tracks the phased cleanup, accuracy hardening, visual design-system overhaul, and interactive viewer upgrades for **Minecraft Generation**. Every phase includes explicit testing and QA exit gates that must pass before moving to the next phase.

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
- **Visual Minimalism & Zero-Text-Bloat Policy (Enforced in `AGENTS.md`)**:
  - `README.md` carries all prose, titles, and explanations; plots never bake in figure titles, uppercase eyebrows, subtitles, card headers, live telemetry counters, status banners, or legends.
  - Standalone `880px` vector legend SVGs contain only geometric markers, color swatches, or colorbars plus concise labels (zero header banners or explanatory captions).
  - Flow SVGs use a single concise title (no top subtitle row) and draw explicit, symmetrical, full filled `<polygon>` arrowheads with straight lead-in stubs instead of SVG `<marker>`.

---

## Phase 1: Repository Cleanup, Indexing & P0 Accuracy Fix (Complete)

**Goals:**
1. Fixed P0-1 (`StructureFeature.method_27219()` uniform vs. triangular inversion in `Code/core/structures.py`), updated `DRAGON_STATES` to all 11 phases, removed fake `Code/core/noise.py`.
2. Pruned ~106.7 MB of unreferenced/legacy plots (`Plots/archive/`, 13 unused plots, 48.7 MB legacy dragon GIF) and 8 dead/orphaned scripts.
3. Consolidated research under `docs/research/`, moved dragon sprite to `Assets/sprites/ender_dragon.png`, added `docs/INDEX.md`, root-runnable `python -m Code` CLI, `Plots/manifest.json`, and Cubiomes WASM differential oracle.

**Phase 1 Testing & QA Gates:**
- [x] **Cubiomes differential parity suite** (`tests/test_cubiomes_parity.py` + `tests/cubiomes_oracle.mjs` + `tests/fixtures/cubiomes_1_16_1_oracle.json`) across 5 seeds (`42`, `0`, `-1`, `-4172144997902289642`, `1234567890123456789`).
- [x] **Python unit & asset test suite**: 41/41 tests passing.
- [x] **Import & CLI smoke checks**: `python -m Code --list`, `python Code/render_all.py --list`, and `cd Code && python render_all.py --list`.
- [x] **Viewer smoke suite**: All 5 Node smoke checks passing.
- [x] **CI hardening**: `.github/workflows/tests.yml` runs Python tests, CLI check, live Cubiomes WASM parity, and Viewer smoke checks.

---

## Phase 2: Accuracy-Backed Visual Rebuild (Complete)

**Goals:**
1. Built fast Java 1.16.1 Cubiomes WASM terrain & viability bridge (`Code/core/cubiomes_sampler.mjs`, `Code/core/cubiomes_bridge.py`) with pure-Python fallback and smooth cartographic hillshaded rendering.
2. Rebuilt Overworld/Nether structure placement at legible regional scales, upgraded Preparing Spawn Region with 1:1 block scale and dependency-constrained async frontier, upgraded Strongholds, End Structures, Brownian Noise, 4 flow SVGs, and transparent Dragon Ensemble heatmap mask.

**Phase 2 Testing & QA Gates:**
- [x] **Visual inspection QA** across all regenerated PNGs, GIFs, and SVGs.
- [x] **Numerical accuracy QA** against Cubiomes 1.16.1 oracle (41/41 passing).
- [x] **Any-seed smoke QA** across positive (`1337`) and signed 64-bit negative (`-735619973123456789`) seeds.
- [x] **Asset budget & timing QA**: `Plots/` reduced from 230.7 MB to 101.51 MB.
- [x] **Memory & manifest hygiene**: `plt.close('all')` + `gc.collect()` and synced `Plots/manifest.json`.

---

## Phase 2.5: Slate Card Design System, Vector Legend Strips & Dimension Parity (Complete)

**Goals:**
1. **Shared Slate Card Design System** (`Code/core/design_system.py` + `Code/core/svg_legends.py`):
   - Register bundled **Gabarito** sans-serif (`Viewer/tools/fonts/`) globally in Matplotlib so Windows and Linux CI share crisp editorial typography (retiring `DejaVu Sans` prototype defaults).
   - Unify surfaces onto deep midnight slate (`#090C14`) with elevated rounded cards (`#0F1624`, `#1E293B` hairline borders), generous padding, minimal card headers outside plot areas, and **zero legends baked inside animations**.
   - Generate crisp GitHub-native (`880px`-wide) vector SVG legend strips placed beneath figures in `README.md`.
2. **Flow SVG Polish** (`Code/readme_diagrams.py`):
   - Redesign all 4 flow diagrams at native GitHub README width (`880px`) with single-line titles (zero top subtitles) and larger typography so they are crisp and readable inline without opening a new tab.
   - Replace SVG `<marker>` with explicit, full, symmetrical filled `<polygon>` arrowheads preceded by straight lead-in stubs so every arrowhead is crisp, color-matched, and never half-clipped.
3. **Spawn Preparation Suite** (`Code/seed_loading.py`):
   - Restyle Overworld Spawn Region (`Plots/seed_loading.gif`) into the decluttered Slate Card system (zero baked-in legend, zero floating map HUD boxes).
   - Add side-by-side **Nether** (`Plots/seed_loading_nether.gif`) and **End** (`Plots/seed_loading_end.gif`) chunk-loading animations in a 2-column table below Overworld, sharing one sleek vector SVG legend (`Plots/legend_spawn_statuses.svg`).
4. **Overworld, Nether & New End Structure Placement Suite**:
   - Declutter Overworld (`Plots/structure_placement.gif`) and Nether (`Plots/multi_structure_generation.gif`) to pure two-card layouts (Main Map + Active Region Anatomy / Dice Roll), moving legends into `Plots/legend_overworld_structures.svg` and `Plots/legend_nether_structures.svg`.
   - Replace static `Plots/end_structure_generation.png` with an animated **End Region Structure Placement** GIF (`Plots/end_structure_placement.gif`) matching the Overworld/Nether two-card format (`20x20` chunk grid + magnified `9x9` triangular window & rotated 4-corner `H_min >= 60` height gate) plus `Plots/legend_end_structures.svg`.
5. **Dragon Trajectory Ensemble Card Polish** (`Code/dragon_pathfinding.py`):
   - Restyle `Plots/dragon_trajectory_ensemble.gif` onto the same decluttered Slate Card & Gabarito design system while preserving its 480-route density and legal-edge chart.

**Phase 2.5 Testing & QA Gates:**
- [x] **Visual inspection QA (SVGs + GIFs)**: Rasterized and visually inspected all 4 flow SVGs, all 4 vector SVG legend strips (`880px` native width, flush color-matched arrowheads), and early/mid/final frames of all 7 animations (Overworld/Nether/End spawn, Overworld/Nether/End structures, Dragon Ensemble) with crisp Gabarito typography and zero overlap.
- [x] **Numerical accuracy & Cubiomes parity QA**: Full `python -m unittest discover -s tests -v` passed (**42/42 OK**, 0 skips, 0 failures, including End City 4-corner rotation gate parity and SVG XML/width checks).
- [x] **Any-seed smoke QA**: Verified custom seeds (`1337`, `-735619973123456789`) render cleanly across Overworld, Nether, and End chunk-loading and structure placement animations.
- [x] **Asset budget & layout integrity QA**: `tests/test_assets.py` passed; all 25 files in `Plots/` (**98.89 MB**, down from 230.7 MB originally) are referenced in `README.md`, zero dead assets remain, and `Plots/manifest.json` is synced.
- [x] **Viewer smoke QA**: All 5 Node Viewer smoke checks (`builtins`, `client-assets`, `worldgen-registry`, `later-assets`, `legacy1161`) passed.

---

## Phase 3: Design-System Overhaul for Remaining Static Figures & Hero Consistency (Complete)

**Goals:**
1. Restyled all remaining static figures onto the unified **Slate Card & Gabarito Design System** (eliminating pitch-black backgrounds, generic `DejaVu Sans`, baked-in prose titles/footers, and internal legends) paired with standalone `880px` vector SVG legend strips:
   - **Java's 48-Bit Clockwork** (`Plots/lcg_bit_extraction.png` + `Plots/legend_lcg_bits.svg`): 48-bit hardware LED register, horizontal zoomed `b3..b0` periodicity strip (periods 2, 4, 8, 16), and side-by-side high-16-bit uniform vs. low-4-bit 16-state periodic 2D phase space.
   - **Brownian Noise Composition** (`Plots/brownian_noise_composition.png` + `Plots/legend_brownian_noise.svg`): Cumulative `1 -> 2 -> 3 -> 4` octave dark topographic ocean/emerald/parchment build-up with sea-level contours, stacked non-overlapping `1x / 1/2 / 1/4 / 1/8` 1D waves, and filled `z = 0` elevation cross-section.
   - **Stronghold Candidate Rings** (`Plots/stronghold_rings.png` + `Plots/legend_strongholds.svg`): Monochromatic Ender Eye teal-to-cyan-to-ice 8-ring ramp over hillshaded biomes, gold relocated Ring-1 diamonds with unoccluded radial labels, and ring-count chart.
   - **End Dimension Overview** (`Plots/end_dimension_overview.png` + `Plots/legend_end_overview.svg`): Three-card `±30M` overflow lattice, central arena, and outer-island seed ring.
2. Completed the Slate Card & Gabarito pass on `Plots/dragon_pathfinding_hero.gif` (kept at the top of `README.md` and inside the dragon section), its 3 headerless detail clips (`dragon_holding_strafe.gif`, `dragon_landing_perch.gif`, `dragon_takeoff.gif`), and scaled up the right-hand bar chart labels, bar width, and colormap contrast in `Plots/dragon_trajectory_ensemble.gif` while matching the left card height.
3. Restored the original fast 25 fps diamond-dragon simulation (`Plots/dragon_pathfinding.gif`, downscaled cleanly to `1280 x 720` with a true-color 224-color global palette at **9.01 MB**, preserving all 1,500 frames and exact 60s duration) under `## Legacy Simulation` at the very bottom of `README.md`.

**Phase 3 Testing & QA Gates:**
- [x] **Visual inspection QA**: Inspected all 4 regenerated static PNGs, early/mid/final frames of `dragon_pathfinding_hero.gif`, `dragon_trajectory_ensemble.gif`, and `dragon_pathfinding.gif`, mid frames of all 3 detail clips, and exact Gabarito pixel bounding boxes for all 4 new `880px` SVG legend strips (zero text collisions, crisp contrast, cohesive typography).
- [x] **Numerical & asset integrity QA**: Full `python -m unittest discover -s tests -v` passed (**42/42 OK**, 0 skips, 0 failures), any-seed smoke QA passed for positive (`1337`) and signed 64-bit negative (`-735619973123456789`) seeds across all 4 static figures, `Plots/` holds 28 referenced assets (**106.69 MB**, zero unreferenced files, down from 230.7 MB originally), and `Plots/manifest.json` reports all 14 targets `"current"`.
- [x] **Viewer smoke QA**: All 5 Node Viewer smoke tests (`builtins`, `client-assets`, `worldgen-registry`, `later-assets`, `legacy1161`) passed.

---

## Phase 4: Interactive Viewer Hardening, Xaero-Style Map & Modern-Version Bridge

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
   - Optional: add a dedicated **1.16.1 vs. Modern Worldgen** comparison figure (2D layers vs. 6D climate splines + noise caves).

**Phase 4 Testing & QA Gates:**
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
