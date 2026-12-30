"""Differential parity tests comparing Python 1.16.1 ports against Cubiomes.

Validates every supported Java 1.16.1 structure family, all 128 stronghold
candidates, and Overworld/Nether biome sampling across positive, zero, and
signed 64-bit negative seeds and both positive and negative regions.

Runs against the committed Cubiomes golden fixture and, whenever Node.js is
available on PATH, also cross-checks the fixture live against the compiled
``Viewer/src/seed-map/generated/mc1161.wasm`` binary.
"""

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'Code') not in sys.path:
    sys.path.insert(0, str(ROOT / 'Code'))

from core.strongholds import generate_stronghold_candidates
from core.structures import (
    DESERT_PYRAMID,
    END_CITY,
    IGLOO,
    JUNGLE_PYRAMID,
    NETHER_RUINED_PORTAL,
    NETHER_SHARED,
    OCEAN_MONUMENT,
    OCEAN_RUIN,
    OVERWORLD_RUINED_PORTAL,
    PILLAGER_OUTPOST,
    SHIPWRECK,
    SWAMP_HUT,
    VILLAGE,
    WOODLAND_MANSION,
    candidate_in_region,
    nether_shared_candidate,
    pillager_outpost_attempt_roll,
    pillager_outpost_source_gate,
)
from core.vanilla_biomes import NetherBiomeSource, OverworldBiomeSource

FIXTURE_PATH = ROOT / 'tests' / 'fixtures' / 'cubiomes_1_16_1_oracle.json'
ORACLE_SCRIPT = ROOT / 'tests' / 'cubiomes_oracle.mjs'

OVERWORLD_STANDARD_CONFIGS = {
    'village': VILLAGE,
    'desert_pyramid': DESERT_PYRAMID,
    'jungle_pyramid': JUNGLE_PYRAMID,
    'swamp_hut': SWAMP_HUT,
    'igloo': IGLOO,
    'ocean_ruin': OCEAN_RUIN,
    'shipwreck': SHIPWRECK,
    'ocean_monument': OCEAN_MONUMENT,
    'ruined_portal': OVERWORLD_RUINED_PORTAL,
}


def _regions_for_box(min_x, min_z, max_x, max_z, spacing):
    min_rx = math.floor((min_x >> 4) / spacing)
    max_rx = math.floor((max_x >> 4) / spacing)
    min_rz = math.floor((min_z >> 4) / spacing)
    max_rz = math.floor((max_z >> 4) / spacing)
    return range(min_rx, max_rx + 1), range(min_rz, max_rz + 1)


def _in_box(chunk_x, chunk_z, box):
    min_x, min_z, max_x, max_z = box
    block_x = chunk_x * 16
    block_z = chunk_z * 16
    return min_x <= block_x <= max_x and min_z <= block_z <= max_z


class CubiomesParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE_PATH.read_text(encoding='utf-8'))

    def test_live_wasm_oracle_matches_committed_fixture(self):
        node = shutil.which('node')
        if node is None:
            self.skipTest('node not available on PATH for live WASM check')
        proc = subprocess.run(
            [node, str(ORACLE_SCRIPT)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        live = json.loads(proc.stdout)
        self.assertEqual(live, self.fixture)

    def test_overworld_standard_structures_match_cubiomes(self):
        for seed_text, record in self.fixture['seeds'].items():
            seed = int(seed_text)
            box = record['overworld_box']
            for name, config in OVERWORLD_STANDARD_CONFIGS.items():
                rx_range, rz_range = _regions_for_box(*box, config.spacing)
                actual = sorted(
                    (item['chunk_x'], item['chunk_z'])
                    for rx in rx_range
                    for rz in rz_range
                    for item in (candidate_in_region(seed, rx, rz, config),)
                    if _in_box(item['chunk_x'], item['chunk_z'], box)
                )
                expected = sorted(
                    (hit['chunk_x'], hit['chunk_z'])
                    for hit in record['overworld_structures'].get(name, [])
                )
                self.assertEqual(
                    actual, expected,
                    f'Mismatch for {name} on seed {seed_text}',
                )

    def test_woodland_mansions_match_cubiomes(self):
        for seed_text, record in self.fixture['seeds'].items():
            seed = int(seed_text)
            box = record['mansion_box']
            rx_range, rz_range = _regions_for_box(
                *box, WOODLAND_MANSION.spacing,
            )
            actual = sorted(
                (item['chunk_x'], item['chunk_z'])
                for rx in rx_range
                for rz in rz_range
                for item in (
                    candidate_in_region(seed, rx, rz, WOODLAND_MANSION),
                )
                if _in_box(item['chunk_x'], item['chunk_z'], box)
            )
            expected = sorted(
                (hit['chunk_x'], hit['chunk_z'])
                for hit in record['woodland_mansions']
            )
            self.assertEqual(
                actual, expected,
                f'Mismatch for woodland_mansion on seed {seed_text}',
            )

    def test_pillager_outpost_attempt_and_village_exclusion_match_cubiomes(self):
        for seed_text, record in self.fixture['seeds'].items():
            seed = int(seed_text)
            box = record['overworld_box']
            rx_range, rz_range = _regions_for_box(
                *box, PILLAGER_OUTPOST.spacing,
            )
            actual = sorted(
                (item['chunk_x'], item['chunk_z'])
                for rx in rx_range
                for rz in rz_range
                for item in (
                    candidate_in_region(seed, rx, rz, PILLAGER_OUTPOST),
                )
                if _in_box(item['chunk_x'], item['chunk_z'], box)
                and pillager_outpost_attempt_roll(
                    seed, item['chunk_x'], item['chunk_z'],
                )
            )
            expected_hits = record['overworld_structures'].get(
                'pillager_outpost', [],
            )
            expected = sorted(
                (hit['chunk_x'], hit['chunk_z']) for hit in expected_hits
            )
            self.assertEqual(
                actual, expected,
                f'Mismatch for pillager_outpost attempts on seed {seed_text}',
            )
            # Every biome-viable Cubiomes outpost must pass Python's village exclusion gate.
            for hit in expected_hits:
                if hit['viable']:
                    self.assertTrue(
                        pillager_outpost_source_gate(
                            seed, hit['chunk_x'], hit['chunk_z'],
                        ),
                        f'Viable outpost rejected by Python gate: seed={seed_text} hit={hit}',
                    )

    def test_nether_fortress_bastion_and_portal_match_cubiomes(self):
        for seed_text, record in self.fixture['seeds'].items():
            seed = int(seed_text)
            box = record['nether_box']

            rx_range, rz_range = _regions_for_box(*box, NETHER_SHARED.spacing)
            fortresses = []
            bastions = []
            for rx in rx_range:
                for rz in rz_range:
                    item = nether_shared_candidate(seed, rx, rz)
                    if not _in_box(item['chunk_x'], item['chunk_z'], box):
                        continue
                    pair = (item['chunk_x'], item['chunk_z'])
                    if item['name'] == 'fortress':
                        fortresses.append(pair)
                    else:
                        bastions.append(pair)

            expected_fortress = sorted(
                (hit['chunk_x'], hit['chunk_z'])
                for hit in record['nether_structures'].get('fortress', [])
            )
            expected_bastion = sorted(
                (hit['chunk_x'], hit['chunk_z'])
                for hit in record['nether_structures'].get('bastion', [])
            )
            self.assertEqual(
                sorted(fortresses), expected_fortress,
                f'Mismatch for fortress on seed {seed_text}',
            )
            self.assertEqual(
                sorted(bastions), expected_bastion,
                f'Mismatch for bastion on seed {seed_text}',
            )

            prx_range, prz_range = _regions_for_box(
                *box, NETHER_RUINED_PORTAL.spacing,
            )
            portals = sorted(
                (item['chunk_x'], item['chunk_z'])
                for rx in prx_range
                for rz in prz_range
                for item in (
                    candidate_in_region(seed, rx, rz, NETHER_RUINED_PORTAL),
                )
                if _in_box(item['chunk_x'], item['chunk_z'], box)
            )
            expected_portals = sorted(
                (hit['chunk_x'], hit['chunk_z'])
                for hit in record['nether_structures'].get('ruined_portal', [])
            )
            self.assertEqual(
                portals, expected_portals,
                f'Mismatch for nether ruined_portal on seed {seed_text}',
            )

    def test_end_city_candidates_match_cubiomes(self):
        for seed_text, record in self.fixture['seeds'].items():
            seed = int(seed_text)
            box = record['end_box']
            rx_range, rz_range = _regions_for_box(*box, END_CITY.spacing)
            actual = []
            for rx in rx_range:
                for rz in rz_range:
                    item = candidate_in_region(seed, rx, rz, END_CITY)
                    if not _in_box(item['chunk_x'], item['chunk_z'], box):
                        continue
                    block_x = item['chunk_x'] * 16
                    block_z = item['chunk_z'] * 16
                    # Cubiomes getStructurePos(End_City) enforces x^2 + z^2 >= 1008^2.
                    if block_x * block_x + block_z * block_z >= 1008 * 1008:
                        actual.append((item['chunk_x'], item['chunk_z']))
            expected = sorted(
                (hit['chunk_x'], hit['chunk_z']) for hit in record['end_cities']
            )
            self.assertEqual(
                sorted(actual), expected,
                f'Mismatch for end_city on seed {seed_text}',
            )

    def test_stronghold_candidates_match_cubiomes_first_and_ring_bands(self):
        from core.constants import STRONGHOLD_RINGS

        for seed_text, record in self.fixture['seeds'].items():
            seed = int(seed_text)
            py_candidates = generate_stronghold_candidates(seed)
            cb_strongholds = record['strongholds']
            self.assertEqual(len(py_candidates), 128)
            self.assertEqual(len(cb_strongholds), 128)

            # Stronghold #0 precedes any locateBiome() RNG draw, so Cubiomes'
            # relocated staircase (cx*16+4, cz*16+4) must stay within the
            # 112-block locateBiome square around Python's preliminary point.
            cand0 = py_candidates[0]
            cb0_x, cb0_z = cb_strongholds[0]
            self.assertLessEqual(
                max(abs(cand0['x'] - cb0_x), abs(cand0['z'] - cb0_z)),
                128,
                f'Stronghold #0 seed={seed_text}: '
                f'py=({cand0["x"]},{cand0["z"]}) vs cb=({cb0_x},{cb0_z})',
            )

            # In Java 1.16.1 (pre-1.19.3), locateBiome() mutates the same Random
            # stream used for later strongholds, shifting subsequent radii/angles
            # while preserving the 8-ring populations and radial bands.
            idx = 0
            for ring_number, ring in enumerate(STRONGHOLD_RINGS, start=1):
                for _ in range(ring['count']):
                    cb_x, cb_z = cb_strongholds[idx]
                    radius = math.hypot(cb_x, cb_z)
                    self.assertGreaterEqual(
                        radius, ring['min_radius'] - 170,
                        f'Stronghold #{idx} ring {ring_number} seed={seed_text}',
                    )
                    self.assertLessEqual(
                        radius, ring['max_radius'] + 170,
                        f'Stronghold #{idx} ring {ring_number} seed={seed_text}',
                    )
                    idx += 1

    def test_overworld_and_nether_biomes_match_cubiomes(self):
        for seed_text, record in self.fixture['seeds'].items():
            seed = int(seed_text)
            ow_source = OverworldBiomeSource(seed)
            for sample in record['overworld_biomes_q4']:
                actual = ow_source.sample(sample['bx'], sample['bz'])
                self.assertEqual(
                    actual, sample['biome_id'],
                    f'Overworld biome mismatch seed={seed_text} at ({sample["bx"]},{sample["bz"]})',
                )
            n_source = NetherBiomeSource(seed)
            for sample in record['nether_biomes_q4']:
                actual = n_source.sample(sample['bx'], sample['bz'])
                self.assertEqual(
                    actual, sample['biome_id'],
                    f'Nether biome mismatch seed={seed_text} at ({sample["bx"]},{sample["bz"]})',
                )


if __name__ == '__main__':
    unittest.main()
