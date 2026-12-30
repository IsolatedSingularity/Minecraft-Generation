/**
 * Fast Java 1.16.1 Cubiomes WASM sampler for Python visualization generators.
 *
 * Reads a JSON request from stdin and writes either JSON or raw binary payloads
 * to the requested output path, supporting:
 *   - Exact Java 1.16.1 biome rasters (Overworld, Nether, End) at scales 1, 4, 16, 64
 *   - Exact height/relief rasters (Overworld approx height, Nether navigable cave floor,
 *     End surface height)
 *   - Exact candidate + Cubiomes viability lists (all 1.16.1 structures & 128 strongholds)
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import createCubiomes from "../../Viewer/src/seed-map/generated/mc1161.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const WASM_PATH = path.join(
  REPO_ROOT,
  "Viewer",
  "src",
  "seed-map",
  "generated",
  "mc1161.wasm"
);

const DIM_MAP = {
  nether: -1,
  overworld: 0,
  end: 1,
};

const TYPE_NAMES = {
  0: "village",
  1: "desert_pyramid",
  2: "jungle_pyramid",
  3: "swamp_hut",
  4: "igloo",
  5: "ocean_ruin",
  6: "shipwreck",
  7: "ocean_monument",
  8: "woodland_mansion",
  9: "pillager_outpost",
  10: "ruined_portal",
  11: "fortress",
  12: "bastion",
  13: "end_city",
  14: "stronghold",
};

function splitSeed(seedText) {
  const seed = BigInt.asUintN(64, BigInt(String(seedText)));
  return [Number((seed >> 32n) & 0xffffffffn), Number(seed & 0xffffffffn)];
}

async function loadApi() {
  const wasmBinary = fs.readFileSync(WASM_PATH);
  const mod = await createCubiomes({
    instantiateWasm(imports, receive) {
      WebAssembly.instantiate(wasmBinary, imports).then((r) =>
        receive(r.instance)
      );
      return {};
    },
  });
  return {
    mod,
    create: mod.cwrap("mc_create", "number", ["number", "number", "number"]),
    destroy: mod.cwrap("mc_destroy", null, ["number"]),
    biomeTile: mod.cwrap("mc_biome_tile", "number", [
      "number",
      "number",
      "number",
      "number",
      "number",
      "number",
      "number",
      "number",
    ]),
    heightTile: mod.cwrap("mc_height_tile", "number", [
      "number",
      "number",
      "number",
      "number",
      "number",
      "number",
      "number",
    ]),
    structures: mod.cwrap("mc_structures", "number", [
      "number",
      "number",
      "number",
      "number",
      "number",
      "number",
      "number",
      "number",
    ]),
    stride: mod.cwrap("mc_structure_stride", "number", [])(),
  };
}

function sampleSurface(api, req) {
  const dim = DIM_MAP[req.dimension];
  if (dim === undefined) throw new Error(`Unknown dimension: ${req.dimension}`);
  const [hi, lo] = splitSeed(req.seed);
  const ctx = api.create(hi, lo, dim);
  if (!ctx) throw new Error("mc_create failed");

  try {
    const scale = Number(req.scale);
    const width = Number(req.width);
    const height = Number(req.height);
    const sampleX = Number(req.sample_x);
    const sampleZ = Number(req.sample_z);
    const sampleY = Number(req.sample_y ?? 63);
    const count = width * height;

    const biomePtr = api.mod._malloc(count * 4);
    let biomes;
    try {
      const rc = api.biomeTile(
        ctx,
        scale,
        sampleX,
        sampleZ,
        width,
        height,
        sampleY,
        biomePtr
      );
      if (rc !== 0) throw new Error(`mc_biome_tile failed (${rc})`);
      biomes = new Int32Array(api.mod.HEAP32.buffer, biomePtr, count).slice();
    } finally {
      api.mod._free(biomePtr);
    }

    let heights = null;
    if (req.include_height) {
      // Overworld mapApproxHeight always operates at 1:4 scale; Nether & End accept 1,2,4,8,16.
      let hScale = scale;
      let hSampleX = sampleX;
      let hSampleZ = sampleZ;
      let hW = width;
      let hH = height;
      if (dim === 0) {
        // Compute at 1:4 covering the exact block span, then sample/resample in Python or directly.
        const minBlockX = sampleX * scale;
        const minBlockZ = sampleZ * scale;
        const spanX = width * scale;
        const spanZ = height * scale;
        hScale = 4;
        hSampleX = Math.floor(minBlockX / 4);
        hSampleZ = Math.floor(minBlockZ / 4);
        hW = Math.max(1, Math.ceil(spanX / 4));
        hH = Math.max(1, Math.ceil(spanZ / 4));
        // Cap huge height grids by falling back to coarser strides when > 1024px wide.
        if (hW > 1024 || hH > 1024) {
          heights = null;
        } else {
          const hCount = hW * hH;
          const hPtr = api.mod._malloc(hCount * 4);
          try {
            const rc = api.heightTile(ctx, 4, hSampleX, hSampleZ, hW, hH, hPtr);
            if (rc === 0) {
              heights = {
                width: hW,
                height: hH,
                scale: 4,
                sample_x: hSampleX,
                sample_z: hSampleZ,
                data: new Float32Array(api.mod.HEAPF32.buffer, hPtr, hCount).slice(),
              };
            }
          } finally {
            api.mod._free(hPtr);
          }
        }
      } else if ([1, 2, 4, 8, 16].includes(scale)) {
        const hPtr = api.mod._malloc(count * 4);
        try {
          const rc = api.heightTile(ctx, scale, sampleX, sampleZ, width, height, hPtr);
          if (rc === 0) {
            heights = {
              width,
              height,
              scale,
              sample_x: sampleX,
              sample_z: sampleZ,
              data: new Float32Array(api.mod.HEAPF32.buffer, hPtr, count).slice(),
            };
          }
        } finally {
          api.mod._free(hPtr);
        }
      }
    }

    let structures = null;
    if (req.structure_mask && Number(req.structure_mask) !== 0) {
      const [minX, minZ, maxX, maxZ] = req.structure_box;
      const cap = Number(req.structure_capacity ?? 32768);
      const ptr = api.mod._malloc(cap * api.stride);
      try {
        const n = api.structures(
          ctx,
          minX,
          minZ,
          maxX,
          maxZ,
          Number(req.structure_mask) >>> 0,
          ptr,
          cap
        );
        if (n < 0) throw new Error(`mc_structures capacity exceeded (${n})`);
        const ints = api.stride / 4;
        const view = new Int32Array(api.mod.HEAP32.buffer, ptr, n * ints);
        structures = [];
        for (let i = 0; i < n; i++) {
          const b = i * ints;
          structures.push({
            type: TYPE_NAMES[view[b]],
            block_x: view[b + 1],
            block_z: view[b + 2],
            chunk_x: view[b + 1] >> 4,
            chunk_z: view[b + 2] >> 4,
            viable: view[b + 3] !== 0,
            viable_raw: view[b + 3],
          });
        }
      } finally {
        api.mod._free(ptr);
      }
    }

    if (req.biomes_out) {
      fs.writeFileSync(req.biomes_out, Buffer.from(biomes.buffer));
    }
    if (req.heights_out && heights) {
      fs.writeFileSync(req.heights_out, Buffer.from(heights.data.buffer));
    }

    return {
      ok: true,
      width,
      height,
      scale,
      sample_x: sampleX,
      sample_z: sampleZ,
      has_heights: Boolean(heights),
      height_meta: heights
        ? {
            width: heights.width,
            height: heights.height,
            scale: heights.scale,
            sample_x: heights.sample_x,
            sample_z: heights.sample_z,
          }
        : null,
      structures,
    };
  } finally {
    api.destroy(ctx);
  }
}

const raw = fs.readFileSync(0, "utf8");
const request = JSON.parse(raw);
const api = await loadApi();
const response = sampleSurface(api, request);
process.stdout.write(JSON.stringify(response));
