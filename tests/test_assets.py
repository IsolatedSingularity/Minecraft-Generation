"""Integrity checks for the retained README visualizations and repo layout."""

import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / 'Plots'

RENDERED_GIFS = {
    'dragon_pathfinding_hero.gif': (1200, 700, 420),
    'dragon_pathfinding.gif': (1200, 680, 1400),
    'dragon_holding_strafe.gif': (900, 500, 88),
    'dragon_landing_perch.gif': (900, 500, 88),
    'dragon_takeoff.gif': (900, 500, 80),
    # The 3.2 s final hold is coalesced into the final optimized GIF frame.
    'dragon_trajectory_ensemble.gif': (1400, 700, 220),
    # Unchanged wave/hold frames are coalesced while loop timing is preserved.
    'seed_loading.gif': (1200, 600, 45),
    'seed_loading_nether.gif': (720, 390, 40),
    'seed_loading_end.gif': (720, 390, 40),
    'structure_placement.gif': (1200, 600, 70),
    'multi_structure_generation.gif': (1200, 600, 50),
    'end_structure_placement.gif': (1200, 600, 70),
}

SVG_ASSETS = (
    'world_generation_flow.svg',
    'noise_composition_flow.svg',
    'dragon_navigation_flow.svg',
    'structure_candidate_flow.svg',
    'legend_lcg_bits.svg',
    'legend_brownian_noise.svg',
    'legend_spawn_statuses.svg',
    'legend_overworld_structures.svg',
    'legend_nether_structures.svg',
    'legend_strongholds.svg',
    'legend_end_overview.svg',
    'legend_end_structures.svg',
)

README_ASSETS = (
    'dragon_pathfinding_hero.gif',
    'dragon_pathfinding.gif',
    'dragon_holding_strafe.gif',
    'dragon_landing_perch.gif',
    'dragon_takeoff.gif',
    'dragon_trajectory_ensemble.gif',
    'lcg_bit_extraction.png',
    'brownian_noise_composition.png',
    'end_dimension_overview.png',
    'end_structure_placement.gif',
    'seed_loading.gif',
    'seed_loading_nether.gif',
    'seed_loading_end.gif',
    'structure_placement.gif',
    'multi_structure_generation.gif',
    'stronghold_rings.png',
    *SVG_ASSETS,
)


class AssetIntegrityTests(unittest.TestCase):
    def test_retained_gifs_decode_and_are_bounded(self):
        maximum_sizes = {
            'dragon_pathfinding_hero.gif': 32 * 1024 * 1024,
            'dragon_pathfinding.gif': 16 * 1024 * 1024,
            'dragon_trajectory_ensemble.gif': 40 * 1024 * 1024,
            'structure_placement.gif': 20 * 1024 * 1024,
            'multi_structure_generation.gif': 20 * 1024 * 1024,
            'end_structure_placement.gif': 20 * 1024 * 1024,
            'seed_loading.gif': 8 * 1024 * 1024,
            'seed_loading_nether.gif': 5 * 1024 * 1024,
            'seed_loading_end.gif': 5 * 1024 * 1024,
        }
        for name, dimensions in RENDERED_GIFS.items():
            minimum_width, minimum_height, minimum_frames = dimensions
            asset = PLOTS / name
            self.assertTrue(asset.is_file(), name)
            with Image.open(asset) as image:
                self.assertGreaterEqual(image.width, minimum_width, name)
                self.assertGreaterEqual(image.height, minimum_height, name)
                self.assertGreaterEqual(image.n_frames, minimum_frames, name)
                image.seek(image.n_frames - 1)
                image.convert('RGB').getpixel((0, 0))
            self.assertLess(
                asset.stat().st_size,
                maximum_sizes.get(name, 8 * 1024 * 1024),
                name,
            )

    def test_static_figures_are_high_resolution(self):
        for name in (
            'lcg_bit_extraction.png',
            'brownian_noise_composition.png',
            'stronghold_rings.png',
            'end_dimension_overview.png',
        ):
            with Image.open(PLOTS / name) as image:
                self.assertGreaterEqual(image.width, 2200, name)
                self.assertGreaterEqual(image.height, 1000, name)

    def test_deliberately_slow_animations_retain_their_timing(self):
        expected_duration_ranges = {
            'dragon_pathfinding_hero.gif': (43_000, 47_000),
            'dragon_pathfinding.gif': (58_000, 62_000),
            'dragon_holding_strafe.gif': (7_000, 9_000),
            'dragon_landing_perch.gif': (7_000, 9_000),
            'dragon_takeoff.gif': (7_000, 9_000),
            'dragon_trajectory_ensemble.gif': (31_000, 33_500),
            'seed_loading.gif': (6_800, 7_600),
            'seed_loading_nether.gif': (6_400, 7_200),
            'seed_loading_end.gif': (6_400, 7_200),
            'structure_placement.gif': (10_000, 13_500),
            'multi_structure_generation.gif': (10_000, 14_000),
            'end_structure_placement.gif': (10_000, 13_500),
        }
        for name, (minimum_ms, maximum_ms) in expected_duration_ranges.items():
            with Image.open(PLOTS / name) as image:
                total_ms = 0
                for frame_index in range(image.n_frames):
                    image.seek(frame_index)
                    total_ms += image.info.get('duration', 0)
            self.assertGreaterEqual(total_ms, minimum_ms, name)
            self.assertLessEqual(total_ms, maximum_ms, name)

    def test_trajectory_final_state_lingers(self):
        with Image.open(PLOTS / 'dragon_trajectory_ensemble.gif') as image:
            final_dwell_ms = 0
            for frame_index in range(max(0, image.n_frames - 25), image.n_frames):
                image.seek(frame_index)
                final_dwell_ms += image.info.get('duration', 0)
            self.assertGreaterEqual(final_dwell_ms, 2_000)

    def test_readme_references_retained_assets_only(self):
        root_text = (ROOT / 'README.md').read_text(encoding='utf-8')
        for name in README_ASSETS:
            self.assertTrue((PLOTS / name).is_file(), name)
            self.assertIn(f'Plots/{name}', root_text, name)
        plot_media = sorted(
            p.name for p in PLOTS.iterdir()
            if p.is_file() and p.suffix.lower() in {'.png', '.gif', '.svg'}
        )
        self.assertEqual(plot_media, sorted(README_ASSETS))
        intro_section = root_text.split('## From one seed to a world', 1)[0]
        self.assertIn('Plots/dragon_pathfinding_hero.gif', intro_section)
        self.assertIn('## Legacy Simulation', root_text)
        self.assertTrue(
            root_text.rstrip().endswith('Plots/dragon_pathfinding.gif)')
        )

    def test_svg_diagrams_and_legends_are_valid_xml_at_native_width(self):
        forbidden_legend_phrases = (
            'cyan box',
            'outer halo',
            'solid = viable',
            'solid gold grid',
            '20x20 chunk grid',
        )
        for name in SVG_ASSETS:
            path = PLOTS / name
            self.assertTrue(path.is_file(), name)
            raw = path.read_text(encoding='utf-8')
            root = ET.parse(path).getroot()
            self.assertEqual(root.attrib.get('width'), '880', name)
            if name.endswith('_flow.svg'):
                # Enforce full explicit polygon arrowheads instead of SVG <marker>
                self.assertNotIn('<marker', raw, name)
            if name.startswith('legend_'):
                lowered = raw.lower()
                for phrase in forbidden_legend_phrases:
                    self.assertNotIn(phrase, lowered, f'{name} contains bloat: {phrase}')

    def test_repo_layout_sprites_docs_and_manifest(self):
        self.assertTrue((ROOT / 'Assets' / 'sprites' / 'ender_dragon.png').is_file())
        self.assertTrue((ROOT / 'docs' / 'ROADMAP.md').is_file())
        self.assertTrue((ROOT / 'docs' / 'INDEX.md').is_file())
        self.assertTrue(
            (ROOT / 'docs' / 'research' / 'viewer_1_16_1_archive' / 'README.md').is_file()
        )
        self.assertTrue(
            (ROOT / 'docs' / 'research' / 'xaero_world_map' / 'README.md').is_file()
        )
        manifest_path = PLOTS / 'manifest.json'
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertEqual(manifest['minecraft_version'], 'Java 1.16.1')
        for target in (
            'readme_diagrams', 'lcg_bit_extraction',
            'brownian_noise_composition', 'stronghold_rings',
            'end_dimension_overview', 'seed_loading', 'seed_loading_nether',
            'seed_loading_end', 'structure_placement',
            'multi_structure_generation', 'end_structure_placement',
            'dragon_hero', 'dragon_clips', 'dragon_ensemble',
        ):
            self.assertIn(target, manifest['targets'], target)
            self.assertEqual(
                manifest['targets'][target]['status'], 'current', target,
            )

    def test_active_readmes_exclude_redstone_content(self):
        for relative in ('README.md', 'Code/README.md', 'Plots/README.md'):
            text = (ROOT / relative).read_text(encoding='utf-8').lower()
            self.assertNotIn('redstone', text, relative)
            self.assertNotIn('quasi-connectivity', text, relative)
            self.assertNotIn('mc-108', text, relative)

    def test_active_documentation_has_no_em_dash(self):
        for relative in ('README.md', 'Code/README.md', 'Plots/README.md'):
            text = (ROOT / relative).read_text(encoding='utf-8')
            self.assertNotIn('\N{EM DASH}', text, relative)

    def test_root_readme_math_uses_supported_macros(self):
        text = (ROOT / 'README.md').read_text(encoding='utf-8')
        self.assertNotIn(r'\operatorname', text)
        self.assertNotIn(r'\mathsf', text)
        for block in text.split('$$')[1::2]:
            depth = 0
            for character in block:
                depth += character == '{'
                depth -= character == '}'
                self.assertGreaterEqual(depth, 0, block)
            self.assertEqual(depth, 0, block)

    def test_root_readme_uses_static_flow_figures(self):
        text = (ROOT / 'README.md').read_text(encoding='utf-8')
        self.assertNotIn('```mermaid', text)
        for name in SVG_ASSETS:
            asset = PLOTS / name
            self.assertTrue(asset.is_file(), name)
            self.assertIn(f'Plots/{name}', text, name)

    def test_root_readme_uses_human_section_titles(self):
        text = (ROOT / 'README.md').read_text(encoding='utf-8')
        for mechanical_title in (
            '#### The idea', '#### The matching code',
            '#### The mathematics', '#### The animation',
        ):
            self.assertNotIn(mechanical_title, text)


if __name__ == '__main__':
    unittest.main()
