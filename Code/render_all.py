"""Render active README visualizations from deterministic inputs.

Supports execution from either the repository root (``python -m Code`` or
``python Code/render_all.py``) or inside ``Code/`` (``python render_all.py``).
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dragon_pathfinding import (
    create_dragon_detail_clips,
    create_dragon_pathfinding_animation,
    create_trajectory_ensemble_animation,
)
from end_dimension_overview import create_end_dimension_overview
from end_structure_generation import create_end_structure_generation
from mathematical_foundations import (
    create_brownian_composition_figure,
    create_lcg_bit_figure,
)
from multi_structure_generation import create_multi_structure_animation
from readme_diagrams import create_readme_diagrams
from seed_loading import (
    DEFAULT_END_SPAWN_SEED,
    DEFAULT_NETHER_SPAWN_SEED,
    DEFAULT_SPAWN_SEED,
    create_end_loading_animation,
    create_nether_loading_animation,
    create_seed_loading_animation,
)
from stronghold_distribution import create_stronghold_distribution
from structure_placement import create_structure_placement_animation


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _target_specs(plots, seed=None):
    """Return ordered renderer definitions with outputs and source dependencies."""
    default_seed = 42 if seed is None else int(seed)
    spawn_seed = DEFAULT_SPAWN_SEED if seed is None else int(seed)
    nether_spawn_seed = DEFAULT_NETHER_SPAWN_SEED if seed is None else int(seed)
    end_spawn_seed = DEFAULT_END_SPAWN_SEED if seed is None else int(seed)
    return [
        {
            'id': 'readme_diagrams',
            'label': 'README flow & legend SVGs',
            'seed': None,
            'outputs': [
                'world_generation_flow.svg',
                'noise_composition_flow.svg',
                'structure_candidate_flow.svg',
                'dragon_navigation_flow.svg',
                'legend_lcg_bits.svg',
                'legend_brownian_noise.svg',
                'legend_spawn_statuses.svg',
                'legend_overworld_structures.svg',
                'legend_nether_structures.svg',
                'legend_strongholds.svg',
                'legend_end_overview.svg',
                'legend_end_structures.svg',
            ],
            'sources': [
                'Code/readme_diagrams.py',
                'Code/core/svg_legends.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_readme_diagrams(plots),
        },
        {
            'id': 'end_dimension_overview',
            'label': 'End dimension structure',
            'seed': default_seed,
            'outputs': ['end_dimension_overview.png'],
            'sources': [
                'Code/end_dimension_overview.py',
                'Code/core/end_generation.py',
                'Code/core/end_visuals.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_end_dimension_overview(
                plots / 'end_dimension_overview.png', seed=default_seed,
            ),
        },
        {
            'id': 'lcg_bit_extraction',
            'label': 'LCG bit extraction',
            'seed': default_seed,
            'outputs': ['lcg_bit_extraction.png'],
            'sources': [
                'Code/mathematical_foundations.py',
                'Code/core/lcg.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_lcg_bit_figure(
                plots / 'lcg_bit_extraction.png', seed=default_seed,
            ),
        },
        {
            'id': 'brownian_noise_composition',
            'label': 'Brownian noise composition',
            'seed': default_seed,
            'outputs': ['brownian_noise_composition.png'],
            'sources': [
                'Code/mathematical_foundations.py',
                'Code/core/end_generation.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_brownian_composition_figure(
                plots / 'brownian_noise_composition.png', seed=default_seed,
            ),
        },
        {
            'id': 'stronghold_rings',
            'label': 'Stronghold rings',
            'seed': default_seed,
            'outputs': ['stronghold_rings.png'],
            'sources': [
                'Code/stronghold_distribution.py',
                'Code/core/strongholds.py',
                'Code/core/minecraft_visuals.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_stronghold_distribution(
                plots / 'stronghold_rings.png', seed=default_seed,
            ),
        },
        {
            'id': 'end_structure_placement',
            'label': 'End City placement',
            'seed': default_seed,
            'outputs': ['end_structure_placement.gif'],
            'sources': [
                'Code/end_structure_generation.py',
                'Code/core/end_generation.py',
                'Code/core/structures.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_end_structure_generation(
                plots / 'end_structure_placement.gif', seed=default_seed,
            ),
        },
        {
            'id': 'dragon_hero',
            'label': 'Dragon hero',
            'seed': default_seed,
            'outputs': ['dragon_pathfinding_hero.gif'],
            'sources': [
                'Code/dragon_pathfinding.py',
                'Code/core/dragon.py',
                'Code/core/end_visuals.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_dragon_pathfinding_animation(
                plots / 'dragon_pathfinding_hero.gif',
            ),
        },
        {
            'id': 'dragon_clips',
            'label': 'Dragon detail clips',
            'seed': default_seed,
            'outputs': [
                'dragon_holding_strafe.gif',
                'dragon_landing_perch.gif',
                'dragon_takeoff.gif',
            ],
            'sources': [
                'Code/dragon_pathfinding.py',
                'Code/core/dragon.py',
                'Code/core/end_visuals.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_dragon_detail_clips(plots),
        },
        {
            'id': 'dragon_ensemble',
            'label': 'Dragon ensemble',
            'seed': default_seed,
            'outputs': ['dragon_trajectory_ensemble.gif'],
            'sources': [
                'Code/dragon_pathfinding.py',
                'Code/core/dragon.py',
                'Code/core/end_visuals.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_trajectory_ensemble_animation(
                plots / 'dragon_trajectory_ensemble.gif',
            ),
        },
        {
            'id': 'seed_loading',
            'label': 'Overworld spawn loading',
            'seed': spawn_seed,
            'outputs': ['seed_loading.gif'],
            'sources': [
                'Code/seed_loading.py',
                'Code/core/minecraft_visuals.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_seed_loading_animation(
                plots / 'seed_loading.gif', seed=spawn_seed,
            ),
        },
        {
            'id': 'seed_loading_nether',
            'label': 'Nether chunk loading',
            'seed': nether_spawn_seed,
            'outputs': ['seed_loading_nether.gif'],
            'sources': [
                'Code/seed_loading.py',
                'Code/core/minecraft_visuals.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_nether_loading_animation(
                plots / 'seed_loading_nether.gif', seed=nether_spawn_seed,
            ),
        },
        {
            'id': 'seed_loading_end',
            'label': 'End chunk loading',
            'seed': end_spawn_seed,
            'outputs': ['seed_loading_end.gif'],
            'sources': [
                'Code/seed_loading.py',
                'Code/core/end_generation.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_end_loading_animation(
                plots / 'seed_loading_end.gif', seed=end_spawn_seed,
            ),
        },
        {
            'id': 'structure_placement',
            'label': 'Overworld structures',
            'seed': default_seed,
            'outputs': ['structure_placement.gif'],
            'sources': [
                'Code/structure_placement.py',
                'Code/core/structures.py',
                'Code/core/minecraft_visuals.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_structure_placement_animation(
                plots / 'structure_placement.gif', seed=default_seed,
            ),
        },
        {
            'id': 'multi_structure_generation',
            'label': 'Nether structures',
            'seed': default_seed,
            'outputs': ['multi_structure_generation.gif'],
            'sources': [
                'Code/multi_structure_generation.py',
                'Code/core/structures.py',
                'Code/core/minecraft_visuals.py',
                'Code/core/design_system.py',
            ],
            'render': lambda: create_multi_structure_animation(
                plots / 'multi_structure_generation.gif', seed=default_seed,
            ),
        },
    ]


def build_manifest(root, plots, rendered_ids=None, seed=None, pending_phase3=()):
    """Create or update Plots/manifest.json with source and output hashes."""
    manifest_path = plots / 'manifest.json'
    existing = {}
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding='utf-8')).get('targets', {})
        except (ValueError, OSError):
            existing = {}

    rendered_ids = set(rendered_ids or ())
    pending_phase3 = set(pending_phase3)
    targets = {}
    for spec in _target_specs(plots, seed=seed):
        target_id = spec['id']
        source_hashes = {
            rel: _sha256_file(root / rel)
            for rel in spec['sources']
            if (root / rel).is_file()
        }
        output_info = {}
        for filename in spec['outputs']:
            out_path = plots / filename
            output_info[filename] = {
                'exists': out_path.is_file(),
                'bytes': out_path.stat().st_size if out_path.is_file() else 0,
            }
        prev = existing.get(target_id, {})
        if target_id in rendered_ids:
            status = 'current'
            rendered_source_hashes = source_hashes
        elif target_id in pending_phase3:
            status = 'pending_phase3_design_system'
            rendered_source_hashes = prev.get('rendered_source_hashes', {})
        else:
            status = prev.get('status', 'untracked_pre_manifest')
            rendered_source_hashes = prev.get('rendered_source_hashes', {})

        targets[target_id] = {
            'label': spec['label'],
            'seed': spec['seed'],
            'status': status,
            'outputs': output_info,
            'current_source_hashes': source_hashes,
            'rendered_source_hashes': rendered_source_hashes,
        }

    payload = {
        'schema_version': 1,
        'minecraft_version': 'Java 1.16.1',
        'targets': targets,
    }
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    return manifest_path


def _render(label, render):
    start = time.perf_counter()
    try:
        output = render()
    finally:
        plt.close('all')
        gc.collect()
    elapsed = time.perf_counter() - start
    print(f'{label}: {elapsed:.1f}s')
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Render Minecraft Java 1.16.1 visualizations into Plots/.',
    )
    parser.add_argument(
        '--list', action='store_true',
        help='List available render target IDs and exit.',
    )
    parser.add_argument(
        '--only', nargs='+', metavar='TARGET',
        help='Render only the specified target ID(s).',
    )
    parser.add_argument(
        '--seed', type=int, default=None,
        help='Override the world seed for seed-dependent targets.',
    )
    parser.add_argument(
        '--write-manifest', action='store_true',
        help='Update Plots/manifest.json without re-rendering figures.',
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    plots = root / 'Plots'
    plots.mkdir(exist_ok=True)
    specs = _target_specs(plots, seed=args.seed)
    by_id = {spec['id']: spec for spec in specs}

    if args.list:
        for spec in specs:
            outputs = ', '.join(spec['outputs'])
            print(f"{spec['id']:28s}  {spec['label']:28s}  [{outputs}]")
        return 0

    if args.write_manifest:
        path = build_manifest(root, plots, seed=args.seed)
        print(f'Updated {path}')
        return 0

    selected = specs
    if args.only:
        unknown = [name for name in args.only if name not in by_id]
        if unknown:
            print(f"Unknown target(s): {', '.join(unknown)}", file=sys.stderr)
            print(f"Valid targets: {', '.join(by_id)}", file=sys.stderr)
            return 2
        selected = [by_id[name] for name in args.only]

    rendered_ids = []
    for spec in selected:
        _render(spec['label'], spec['render'])
        rendered_ids.append(spec['id'])

    build_manifest(root, plots, rendered_ids=rendered_ids, seed=args.seed)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
