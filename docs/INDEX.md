# Repository Index

This index maps every active directory in **Minecraft Generation** and separates active Java 1.16.1 simulation code, interactive web viewers, archived research, and private local references.

## Directory Map

| Path | Role | Tracked in Git |
|---|---|---|
| [`Code/`](../Code/README.md) | Active Python package: Java 1.16.1 generation algorithms (`Code/core/`) and figure/animation renderers (`Code/*.py`) | Yes |
| [`Plots/`](../Plots/README.md) | Rendered PNG, GIF, and SVG figures referenced by the root `README.md`, plus `manifest.json` | Yes |
| [`Assets/`](../Assets/minecraft_1_16_1/README.md) | Minimal provenance-tracked textures, terrain caches, dragon sprite (`Assets/sprites/`), and viewer bundles | Yes |
| [`Viewer/`](../Viewer/README.md) | Local & GitHub Pages interactive tools: **Seed Atlas** (Cubiomes WASM + OpenLayers) and **3D Structure Viewer** (Three.js + Vue) | Yes |
| [`tests/`](../tests/) | Python unit tests, Cubiomes differential parity oracle, and rendered asset integrity checks | Yes |
| [`docs/`](./ROADMAP.md) | Roadmap, this index, and archived research bundles (`docs/research/`) | Yes |
| [`Audits/`](../Audits/) | Historical mathematical audits and Java 1.16.1 reflection oracles (`VanillaBiomeOracle.java`, `VanillaTerrainCache.java`) | Partial (`audit-*.md` ignored) |
| [`resources/`](../resources/) | Visual reference screenshots for End dimension overview | Yes |
| `Game Reference/` | Private local Minecraft Java 1.16.1 source/data corpus (never committed) | Ignored |
| `.oracle-bin/` | Local Emscripten/build/QA cache artifacts | Ignored |

## Quick Commands (Run From Repository Root)

```powershell
# Run the full Python unit, Cubiomes parity, and asset integrity suite
python -m unittest discover -s tests -v

# List available figure renderers
python -m Code --list

# Render a specific figure or custom seed
python -m Code --only lcg_bit_extraction --seed 42

# Render all README visualizations (CPU-intensive)
python -m Code

# Run Viewer asset & structure smoke tests
node Viewer/tests/builtins-smoke.mjs
node Viewer/tests/client-assets-smoke.mjs
node Viewer/tests/worldgen-registry-smoke.mjs
node Viewer/tests/later-assets-smoke.mjs
node Viewer/tests/legacy1161-smoke.mjs

# Start the local interactive Seed Atlas and 3D Structure Viewer
.\Viewer\start.ps1
```

## Research Subdirectories

- [`docs/research/viewer_1_16_1_archive/`](research/viewer_1_16_1_archive/README.md) — Completed research snapshot and handoff notes that informed `Viewer/` (Cubiomes + Ewan Structure Viewer integration). Historical reference only.
- [`docs/research/xaero_world_map/`](research/xaero_world_map/README.md) — Research pack and implementation spec for Xaero-style map rendering and cave-layer controls (planned for Phase 3).
- [`PRE_IMPLEMENTATION_QA.md`](../PRE_IMPLEMENTATION_QA.md) — Adversarial QA findings tracking Viewer and parity hardening targets.
