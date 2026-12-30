"""Java 1.16.1 stronghold candidate-ring visualization."""

from pathlib import Path
import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge

from core.constants import STRONGHOLD_RINGS
from core.cubiomes_bridge import cubiomes_available, query_cubiomes_structures
from core.minecraft_visuals import draw_minecraft_terrain
from core.strongholds import generate_stronghold_candidates
from core.style import COLORS, apply_style, style_axis


apply_style()

RING_COLORS = [
    '#FB7185', '#F59E72', '#F6C85F', '#A5D66A',
    '#43D9C2', '#65C7F7', '#A78BFA', '#E879F9',
]


def _panel_label(ax, label):
    ax.text(
        0.02, 0.978, label, transform=ax.transAxes,
        ha='left', va='top', color=COLORS['text'],
        fontsize=11.5, fontweight='black', zorder=20,
        bbox=dict(
            boxstyle='round,pad=0.22', facecolor=COLORS['background'],
            edgecolor=COLORS['grid'], linewidth=0.7, alpha=0.88,
        ),
    )


def _ring_band(ax, ring, color):
    ax.add_patch(Wedge(
        (0, 0), ring['max_radius'], 0, 360,
        width=ring['max_radius'] - ring['min_radius'],
        facecolor=color, edgecolor='none', alpha=0.095, zorder=2,
    ))
    ax.add_patch(Circle(
        (0, 0), ring['min_radius'], fill=False,
        edgecolor=color, linewidth=0.90, linestyle=':', alpha=0.82,
        zorder=3,
    ))
    ax.add_patch(Circle(
        (0, 0), ring['max_radius'], fill=False,
        edgecolor=color, linewidth=1.22, alpha=0.90, zorder=3,
    ))


def _cubiomes_strongholds(seed):
    if not cubiomes_available():
        return []
    try:
        return query_cubiomes_structures(
            seed=int(seed),
            dimension='overworld',
            structure_names=['stronghold'],
            block_box=[-26000, -26000, 26000, 26000],
        )
    except Exception:
        return []


def create_stronghold_distribution(save_path, dpi=200, seed=42):
    candidates = generate_stronghold_candidates(seed)
    first_ring = candidates[:3]
    relocated = _cubiomes_strongholds(seed)
    relocated_ring1 = relocated[:3] if len(relocated) >= 3 else []

    figure = plt.figure(figsize=(15.8, 9.8), facecolor=COLORS['background'])
    grid = figure.add_gridspec(
        2, 2, width_ratios=[1.68, 1.0], height_ratios=[1.05, 0.80],
        left=0.055, right=0.98, top=0.905, bottom=0.105,
        wspace=0.16, hspace=0.25,
    )
    ring_axis = figure.add_subplot(grid[:, 0])
    first_axis = figure.add_subplot(grid[0, 1])
    count_axis = figure.add_subplot(grid[1, 1])

    maximum = STRONGHOLD_RINGS[-1]['max_radius'] + 1700
    draw_minecraft_terrain(
        ring_axis, (-maximum, maximum, -maximum, maximum),
        seed=seed, dimension='overworld', resolution=512, alpha=0.52,
        coordinate_scale=1.0, relief_strength=0.65,
    )
    for index, (ring, color) in enumerate(zip(STRONGHOLD_RINGS, RING_COLORS)):
        _ring_band(ring_axis, ring, color)
        subset = [item for item in candidates if item['ring'] == index + 1]
        ring_axis.scatter(
            [item['x'] for item in subset],
            [item['z'] for item in subset],
            s=88 if index == 0 else 48,
            marker='o', c=color,
            edgecolors=COLORS['text'] if index == 0 else '#090B12',
            linewidths=0.65 if index == 0 else 0.35,
            alpha=0.96, zorder=6,
        )
        # Stagger ring badges cleanly along a clean NE ray
        angle = math.radians(20.0 + index * 3.8)
        midpoint = (ring['min_radius'] + ring['max_radius']) / 2.0
        ring_axis.text(
            midpoint * math.cos(angle), midpoint * math.sin(angle),
            f"R{index + 1} ({ring['count']})",
            color=COLORS['text'], fontsize=7.6, fontweight='bold',
            ha='center', va='center', zorder=8,
            bbox=dict(
                boxstyle='round,pad=0.20', facecolor=COLORS['background'],
                edgecolor=color, linewidth=0.85, alpha=0.92,
            ),
        )
    for item in first_ring:
        ring_axis.plot(
            [0, item['x']], [0, item['z']],
            color=COLORS['gold'], linewidth=0.95, alpha=0.68, zorder=5,
        )
    ring_axis.scatter(
        [0], [0], marker='*', s=175, c=COLORS['text'],
        edgecolors=COLORS['gold'], linewidths=0.85, zorder=9,
    )
    ring_axis.set_xlim(-maximum, maximum)
    ring_axis.set_ylim(-maximum, maximum)
    ring_axis.set_xlabel('Block X')
    ring_axis.set_ylabel('Block Z')
    ring_axis.set_title(
        f'All 128 seeded polar-ring candidates (seed {seed})',
        fontsize=12.2, fontweight='bold', pad=8,
    )
    style_axis(ring_axis, equal=True, grid=False)
    _panel_label(ring_axis, '(a)')

    first_limit = 3100
    draw_minecraft_terrain(
        first_axis, (-first_limit, first_limit, -first_limit, first_limit),
        seed=seed, dimension='overworld', resolution=512, alpha=0.72,
        coordinate_scale=1.0, relief_strength=1.0,
    )
    first_config = STRONGHOLD_RINGS[0]
    first_axis.add_patch(Wedge(
        (0, 0), first_config['max_radius'], 0, 360,
        width=first_config['max_radius'] - first_config['min_radius'],
        facecolor=RING_COLORS[0], edgecolor='none', alpha=0.12, zorder=2,
    ))
    first_axis.add_patch(Circle(
        (0, 0), first_config['min_radius'], fill=False,
        edgecolor=RING_COLORS[0], linewidth=1.05, linestyle=':', zorder=3,
    ))
    first_axis.add_patch(Circle(
        (0, 0), first_config['max_radius'], fill=False,
        edgecolor=RING_COLORS[0], linewidth=1.2, zorder=3,
    ))
    for index, item in enumerate(first_ring, start=1):
        first_axis.add_patch(Circle(
            (item['x'], item['z']), 112, fill=False,
            edgecolor=COLORS['gold'], linewidth=1.25,
            linestyle='--', alpha=0.96, zorder=7,
        ))
        first_axis.plot(
            [0, item['x']], [0, item['z']],
            color=COLORS['text'], linewidth=0.80, alpha=0.52, zorder=5,
        )
        first_axis.scatter(
            [item['x']], [item['z']], s=115, c=RING_COLORS[0],
            edgecolors=COLORS['text'], linewidths=0.85, zorder=8,
        )
        first_axis.text(
            item['x'], item['z'], str(index),
            color=COLORS['text'], fontsize=7.8, fontweight='bold',
            ha='center', va='center', zorder=9,
        )

    if relocated_ring1:
        rx = [item['block_x'] for item in relocated_ring1]
        rz = [item['block_z'] for item in relocated_ring1]
        first_axis.scatter(
            rx, rz, s=95, marker='D', c=COLORS['cyan'],
            edgecolors='#090B12', linewidths=0.85, zorder=10,
        )
        # Highlight exact biome-search snap for Stronghold #1 (precedes RNG coupling)
        first_axis.annotate(
            '',
            xy=(relocated_ring1[0]['block_x'], relocated_ring1[0]['block_z']),
            xytext=(first_ring[0]['x'], first_ring[0]['z']),
            arrowprops=dict(
                arrowstyle='->', color=COLORS['cyan'], lw=1.35, shrinkA=5, shrinkB=5,
            ),
            zorder=11,
        )

    first_axis.scatter(
        [0], [0], marker='*', s=130, c=COLORS['text'],
        edgecolors=COLORS['gold'], linewidths=0.75, zorder=8,
    )
    legend_handles = [
        Line2D([], [], marker='o', linestyle='none', markersize=6.8,
               markerfacecolor=RING_COLORS[0], markeredgecolor=COLORS['text'],
               label='Ring-iterator candidate'),
        Line2D([], [], color=COLORS['gold'], linestyle='--', linewidth=1.2,
               label='112-block biome search'),
    ]
    if relocated_ring1:
        legend_handles.append(
            Line2D([], [], marker='D', linestyle='none', markersize=6.2,
                   markerfacecolor=COLORS['cyan'], markeredgecolor='#090B12',
                   label='Relocated stronghold (1.16.1)')
        )
    first_axis.legend(
        handles=legend_handles, loc='lower right', fontsize=7.2,
        facecolor=COLORS['panel'], edgecolor=COLORS['grid'], framealpha=0.92,
    )
    first_axis.set_xlim(-first_limit, first_limit)
    first_axis.set_ylim(-first_limit, first_limit)
    first_axis.set_xlabel('Block X')
    first_axis.set_ylabel('Block Z')
    first_axis.set_title(
        'First ring over hillshaded biomes (1,408 to 2,688 blocks)',
        fontsize=11.4, fontweight='bold', pad=8,
    )
    style_axis(first_axis, equal=True, grid=False)
    _panel_label(first_axis, '(b)')

    counts = [ring['count'] for ring in STRONGHOLD_RINGS]
    bars = count_axis.bar(
        range(1, 9), counts, color=RING_COLORS,
        edgecolor=COLORS['text'], linewidth=0.55, alpha=0.94,
    )
    for bar, ring in zip(bars, STRONGHOLD_RINGS):
        count_axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.85,
            f"n={ring['count']}",
            ha='center', va='bottom', color=COLORS['text'],
            fontsize=8.0, fontweight='bold',
        )
    count_axis.text(
        0.98, 0.94, '3+6+10+15+21+28+36+9 = 128',
        transform=count_axis.transAxes, ha='right', va='top',
        color=COLORS['muted'], fontsize=8.4, family='monospace',
    )
    count_axis.set_ylim(0, 44)
    count_axis.set_xticks(
        range(1, 9),
        [
            f"R{index}\n{ring['min_radius'] / 1000:.1f}-{ring['max_radius'] / 1000:.1f}"
            for index, ring in enumerate(STRONGHOLD_RINGS, start=1)
        ],
    )
    count_axis.tick_params(axis='x', labelsize=7.0)
    count_axis.set_xlabel('Ring and radial band (thousands of blocks)')
    count_axis.set_ylabel('Stronghold count')
    count_axis.set_title(
        'Ring populations and radial bands',
        fontsize=11.4, fontweight='bold', pad=8,
    )
    style_axis(count_axis, grid=True)
    _panel_label(count_axis, '(c)')

    figure.suptitle(
        'STRONGHOLD CANDIDATE RINGS',
        color=COLORS['text'], fontsize=18, fontweight='black', y=0.972,
    )
    figure.text(
        0.50, 0.018,
        'Java 1.16.1 eight-ring iterator over exact seed-42 biomes. '
        'Relocated Ring-1 markers show the 112-block locateBiome() search and shared-RNG drift.',
        ha='center', va='center', color=COLORS['muted'], fontsize=8.8,
    )
    figure.savefig(
        save_path, dpi=dpi, facecolor=COLORS['background'],
        edgecolor='none', bbox_inches='tight',
    )
    plt.close(figure)
    return str(save_path)


def main():
    root = Path(__file__).resolve().parents[1]
    plots = root / 'Plots'
    plots.mkdir(exist_ok=True)
    create_stronghold_distribution(plots / 'stronghold_rings.png')


if __name__ == '__main__':
    main()
