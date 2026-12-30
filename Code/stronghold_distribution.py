"""Java 1.16.1 stronghold candidate-ring visualization (Slate Card design).

Follows the Visual Minimalism & Zero-Text-Bloat Rule (zero baked-in titles,
subtitles, footer captions, panel badges, or internal legends; paired with
``Plots/legend_strongholds.svg`` and prose in README.md):
  - Left card        : All 128 seeded polar-ring candidates across 8 rings over
                       hillshaded Java 1.16.1 biomes.
  - Top-right card   : First-ring zoom (1,408 to 2,688 blocks) showing the 3
                       candidates, 112-block search circles, and relocated
                       Java 1.16.1 stronghold positions.
  - Bottom-right card: Eight ring populations and radial spans.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge

from core.constants import STRONGHOLD_RINGS
from core.cubiomes_bridge import cubiomes_available, query_cubiomes_structures
from core.design_system import (
    THEME,
    add_card,
    apply_design_system,
    create_card_figure,
    style_map_axis,
)
from core.minecraft_visuals import draw_minecraft_terrain
from core.strongholds import generate_stronghold_candidates


apply_design_system()

RING_COLORS = [
    '#FB7185', '#F59E72', '#F6C85F', '#A5D66A',
    '#43D9C2', '#65C7F7', '#A78BFA', '#E879F9',
]


def _ring_band(ax, ring, color):
    ax.add_patch(Wedge(
        (0, 0), ring['max_radius'], 0, 360,
        width=ring['max_radius'] - ring['min_radius'],
        facecolor=color, edgecolor='none', alpha=0.10, zorder=2,
    ))
    ax.add_patch(Circle(
        (0, 0), ring['min_radius'], fill=False,
        edgecolor=color, linewidth=0.90, linestyle=':', alpha=0.80,
        zorder=3,
    ))
    ax.add_patch(Circle(
        (0, 0), ring['max_radius'], fill=False,
        edgecolor=color, linewidth=1.22, alpha=0.88, zorder=3,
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

    figure = create_card_figure(figsize=(14.4, 8.6))
    add_card(figure, (0.020, 0.036, 0.562, 0.928), accent=RING_COLORS[0])
    add_card(figure, (0.600, 0.422, 0.380, 0.542), accent=THEME['cyan'])
    add_card(figure, (0.600, 0.036, 0.380, 0.360), accent=THEME['violet'])

    ring_axis = figure.add_axes([0.072, 0.104, 0.490, 0.818])
    first_axis = figure.add_axes([0.650, 0.484, 0.308, 0.442])
    count_axis = figure.add_axes([0.654, 0.114, 0.304, 0.244])

    maximum = STRONGHOLD_RINGS[-1]['max_radius'] + 1700
    draw_minecraft_terrain(
        ring_axis, (-maximum, maximum, -maximum, maximum),
        seed=seed, dimension='overworld', resolution=560, alpha=0.56,
        coordinate_scale=1.0, relief_strength=0.72,
    )
    for index, (ring, color) in enumerate(zip(STRONGHOLD_RINGS, RING_COLORS)):
        _ring_band(ring_axis, ring, color)
        subset = [item for item in candidates if item['ring'] == index + 1]
        ring_axis.scatter(
            [item['x'] for item in subset],
            [item['z'] for item in subset],
            s=88 if index == 0 else 48,
            marker='o', c=color,
            edgecolors=THEME['text'] if index == 0 else '#090C14',
            linewidths=0.70 if index == 0 else 0.40,
            alpha=0.96, zorder=6,
        )
    for item in first_ring:
        ring_axis.plot(
            [0, item['x']], [0, item['z']],
            color=THEME['amber'], linewidth=1.0, alpha=0.72, zorder=5,
        )
    ring_axis.scatter(
        [0], [0], marker='*', s=185, c=THEME['text'],
        edgecolors=THEME['amber'], linewidths=0.85, zorder=9,
    )
    ring_axis.set_xlim(-maximum, maximum)
    ring_axis.set_ylim(-maximum, maximum)
    ring_axis.set_aspect('equal')
    overview_ticks = [-20000, -10000, 0, 10000, 20000]
    overview_labels = ['-20k', '-10k', '0', '10k', '20k']
    ring_axis.set_xticks(overview_ticks, overview_labels)
    ring_axis.set_yticks(overview_ticks, overview_labels)
    ring_axis.set_xlabel('Block X', fontsize=8.8, labelpad=4)
    ring_axis.set_ylabel('Block Z', fontsize=8.8, labelpad=4)
    style_map_axis(ring_axis, show_ticks=True, tick_size=8.0)

    first_limit = 3100
    draw_minecraft_terrain(
        first_axis, (-first_limit, first_limit, -first_limit, first_limit),
        seed=seed, dimension='overworld', resolution=512, alpha=0.75,
        coordinate_scale=1.0, relief_strength=1.0,
    )
    first_config = STRONGHOLD_RINGS[0]
    first_axis.add_patch(Wedge(
        (0, 0), first_config['max_radius'], 0, 360,
        width=first_config['max_radius'] - first_config['min_radius'],
        facecolor=RING_COLORS[0], edgecolor='none', alpha=0.13, zorder=2,
    ))
    first_axis.add_patch(Circle(
        (0, 0), first_config['min_radius'], fill=False,
        edgecolor=RING_COLORS[0], linewidth=1.05, linestyle=':', zorder=3,
    ))
    first_axis.add_patch(Circle(
        (0, 0), first_config['max_radius'], fill=False,
        edgecolor=RING_COLORS[0], linewidth=1.25, zorder=3,
    ))
    for index, item in enumerate(first_ring, start=1):
        first_axis.add_patch(Circle(
            (item['x'], item['z']), 112, fill=False,
            edgecolor=THEME['amber'], linewidth=1.35,
            linestyle='--', alpha=0.96, zorder=7,
        ))
        first_axis.plot(
            [0, item['x']], [0, item['z']],
            color=THEME['text'], linewidth=0.82, alpha=0.52, zorder=5,
        )
        first_axis.scatter(
            [item['x']], [item['z']], s=120, c=RING_COLORS[0],
            edgecolors=THEME['text'], linewidths=0.9, zorder=8,
        )
        radius = max((item['x'] ** 2 + item['z'] ** 2) ** 0.5, 1.0)
        label_offset = 240.0
        first_axis.text(
            item['x'] + label_offset * item['x'] / radius,
            item['z'] + label_offset * item['z'] / radius,
            str(index),
            color=THEME['text'], fontsize=8.4, fontweight='bold',
            ha='center', va='center', zorder=12,
            bbox=dict(
                boxstyle='circle,pad=0.18', facecolor='#090C14',
                edgecolor=RING_COLORS[0], linewidth=0.9, alpha=0.92,
            ),
        )

    if relocated_ring1:
        rx = [item['block_x'] for item in relocated_ring1]
        rz = [item['block_z'] for item in relocated_ring1]
        first_axis.scatter(
            rx, rz, s=96, marker='D', c=THEME['cyan'],
            edgecolors='#090C14', linewidths=0.9, zorder=10,
        )
        first_axis.annotate(
            '',
            xy=(relocated_ring1[0]['block_x'], relocated_ring1[0]['block_z']),
            xytext=(first_ring[0]['x'], first_ring[0]['z']),
            arrowprops=dict(
                arrowstyle='->', color=THEME['cyan'], lw=1.45, shrinkA=5, shrinkB=5,
            ),
            zorder=11,
        )

    first_axis.scatter(
        [0], [0], marker='*', s=135, c=THEME['text'],
        edgecolors=THEME['amber'], linewidths=0.8, zorder=8,
    )
    first_axis.set_xlim(-first_limit, first_limit)
    first_axis.set_ylim(-first_limit, first_limit)
    first_axis.set_aspect('equal')
    zoom_ticks = [-3000, -1500, 0, 1500, 3000]
    zoom_labels = ['-3k', '-1.5k', '0', '1.5k', '3k']
    first_axis.set_xticks(zoom_ticks, zoom_labels)
    first_axis.set_yticks(zoom_ticks, zoom_labels)
    first_axis.set_xlabel('Block X', fontsize=8.2, labelpad=3)
    first_axis.set_ylabel('Block Z', fontsize=8.2, labelpad=3)
    style_map_axis(first_axis, show_ticks=True, tick_size=7.6)

    counts = [ring['count'] for ring in STRONGHOLD_RINGS]
    bars = count_axis.bar(
        range(1, 9), counts, color=RING_COLORS,
        edgecolor='#090C14', linewidth=0.65, width=0.68, alpha=0.95, zorder=3,
    )
    for bar, ring in zip(bars, STRONGHOLD_RINGS):
        count_axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.9,
            str(ring['count']),
            ha='center', va='bottom', color=THEME['text'],
            fontsize=8.4, fontweight='bold', zorder=4,
        )
    count_axis.set_ylim(0, 43)
    count_axis.set_yticks([0, 10, 20, 30, 40])
    count_axis.set_xticks(
        range(1, 9),
        [
            f"R{index}\n{ring['min_radius'] / 1000:.1f}-{ring['max_radius'] / 1000:.1f}k"
            for index, ring in enumerate(STRONGHOLD_RINGS, start=1)
        ],
    )
    count_axis.set_facecolor(THEME['card'])
    count_axis.grid(axis='y', color=THEME['grid'], alpha=0.52, linewidth=0.65)
    count_axis.set_axisbelow(True)
    for side in ('top', 'right'):
        count_axis.spines[side].set_visible(False)
    for side in ('bottom', 'left'):
        count_axis.spines[side].set_color(THEME['inner_border'])
        count_axis.spines[side].set_linewidth(0.9)
    count_axis.tick_params(axis='x', colors=THEME['muted'], labelsize=7.1, length=0, pad=4)
    count_axis.tick_params(axis='y', colors=THEME['muted'], labelsize=7.8, length=3.0, width=0.7)
    count_axis.set_ylabel('Count', fontsize=8.4, labelpad=4)

    figure.savefig(save_path, dpi=dpi, facecolor=THEME['canvas'])
    plt.close(figure)
    return str(save_path)


def main():
    root = Path(__file__).resolve().parents[1]
    plots = root / 'Plots'
    plots.mkdir(exist_ok=True)
    create_stronghold_distribution(plots / 'stronghold_rings.png')


if __name__ == '__main__':
    main()
