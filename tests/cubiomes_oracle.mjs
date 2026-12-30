/**
 * Headless Java 1.16.1 Cubiomes WASM oracle runner for differential parity tests.
 *
 * Uses the committed prebuilt Viewer WASM binary (mc1161.wasm) directly in Node
 * without requiring Emscripten or a C compiler.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import createCubiomes from "../Viewer/src/seed-map/generated/mc1161.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const WASM_PATH = path.join(
  REPO_ROOT,
  "Viewer",
  "src",
  "seed-map",
  "generated",
  "mc1161.wasm"
);

const DIM_NETHER = -1;
const DIM_OVERWORLD = 0;
const DIM_END = 1;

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

const SEEDS = [
  "42",
  "0",
  "-1",
  "-4172144997902289642",
  "1234567890123456789",
];

const BIOME_POINTS = [
  [0, 0],
  [25, 25],
  [-25, 10],
  [250, -175],
  [-32, 0],
  [-128, -128],
  [128, 96],
  [-64, 192],
];

function splitSeed(seedText) {
  const seed = BigInt.asUintN(64, BigInt(seedText));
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

function queryStructures(api, ctx, minX, minZ, maxX, maxZ, mask, capacity = 16384) {
  const ptr = api.mod._malloc(capacity * api.stride);
  try {
    const count = api.structures(ctx, minX, minZ, maxX, maxZ, mask, ptr, capacity);
    if (count < 0) {
      throw new Error(`Cubiomes structure buffer overflow (${count})`);
    }
    const intsPerHit = api.stride / 4;
    const view = new Int32Array(api.mod.HEAP32.buffer, ptr, count * intsPerHit);
    const hits = [];
    for (let i = 0; i < count; i++) {
      const base = i * intsPerHit;
      hits.push({
        type: TYPE_NAMES[view[base]],
        block_x: view[base + 1],
        block_z: view[base + 2],
        chunk_x: view[base + 1] >> 4,
        chunk_z: view[base + 2] >> 4,
        viable: view[base + 3],
      });
    }
    return hits;
  } finally {
    api.mod._free(ptr);
  }
}

function queryBiomePoints(api, ctx, points) {
  const ptr = api.mod._malloc(4);
  try {
    return points.map(([bx, bz]) => {
      const rc = api.biomeTile(ctx, 4, bx, bz, 1, 1, 0, ptr);
      if (rc !== 0) {
        throw new Error(`mc_biome_tile failed (${rc}) at ${bx},${bz}`);
      }
      const biomeId = new Int32Array(api.mod.HEAP32.buffer, ptr, 1)[0];
      return { bx, bz, biome_id: biomeId };
    });
  } finally {
    api.mod._free(ptr);
  }
}

function groupByType(hits) {
  const grouped = {};
  for (const hit of hits) {
    if (!grouped[hit.type]) grouped[hit.type] = [];
    grouped[hit.type].push({
      chunk_x: hit.chunk_x,
      chunk_z: hit.chunk_z,
      block_x: hit.block_x,
      block_z: hit.block_z,
      viable: hit.viable,
    });
  }
  for (const list of Object.values(grouped)) {
    list.sort((a, b) => a.chunk_x - b.chunk_x || a.chunk_z - b.chunk_z);
  }
  return grouped;
}

async function generateOracle() {
  const api = await loadApi();
  const overworldMask =
    (1 << 0) |
    (1 << 1) |
    (1 << 2) |
    (1 << 3) |
    (1 << 4) |
    (1 << 5) |
    (1 << 6) |
    (1 << 7) |
    (1 << 9) |
    (1 << 10);
  const mansionMask = 1 << 8;
  const strongholdMask = 1 << 14;
  const netherMask = (1 << 10) | (1 << 11) | (1 << 12);
  const endMask = 1 << 13;

  const overworldBox = [-1536, -1536, 1535, 1535];
  const mansionBox = [-3840, -3840, 3839, 3839];
  const netherBox = [-1296, -1296, 1295, 1295];
  const endBox = [-2048, -2048, 2047, 2047];

  const seedsData = {};
  for (const seedText of SEEDS) {
    const [hi, lo] = splitSeed(seedText);

    const owCtx = api.create(hi, lo, DIM_OVERWORLD);
    const owHits = queryStructures(api, owCtx, ...overworldBox, overworldMask);
    const mansionHits = queryStructures(api, owCtx, ...mansionBox, mansionMask);
    const strongholds = queryStructures(
      api,
      owCtx,
      -30000,
      -30000,
      30000,
      30000,
      strongholdMask
    );
    const owBiomes = queryBiomePoints(api, owCtx, BIOME_POINTS);
    api.destroy(owCtx);

    const nCtx = api.create(hi, lo, DIM_NETHER);
    const nHits = queryStructures(api, nCtx, ...netherBox, netherMask);
    const nBiomes = queryBiomePoints(api, nCtx, BIOME_POINTS);
    api.destroy(nCtx);

    const eCtx = api.create(hi, lo, DIM_END);
    const eHits = queryStructures(api, eCtx, ...endBox, endMask);
    api.destroy(eCtx);

    seedsData[seedText] = {
      overworld_box: overworldBox,
      overworld_structures: groupByType(owHits),
      mansion_box: mansionBox,
      woodland_mansions: groupByType(mansionHits).woodland_mansion || [],
      strongholds: strongholds.map((h) => [h.block_x, h.block_z]),
      overworld_biomes_q4: owBiomes,
      nether_box: netherBox,
      nether_structures: groupByType(nHits),
      nether_biomes_q4: nBiomes,
      end_box: endBox,
      end_cities: groupByType(eHits).end_city || [],
    };
  }

  return {
    minecraft_version: "Java 1.16.1",
    engine: "Cubiomes MC_1_16_1 (Viewer/src/seed-map/generated/mc1161.wasm)",
    seeds: seedsData,
  };
}

const args = process.argv.slice(2);
const writeIdx = args.indexOf("--write");
const data = await generateOracle();
const json = JSON.stringify(data, null, 2) + "\n";
if (writeIdx !== -1 && args[writeIdx + 1]) {
  const outPath = path.resolve(args[writeIdx + 1]);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, json, "utf8");
  console.error(`Wrote Cubiomes oracle fixture to ${outPath}`);
} else {
  process.stdout.write(json);
}
