"""Three-card Java 1.16.1 End dimension overview (Slate Card design).

Follows the Visual Minimalism & Zero-Text-Bloat Rule (zero baked-in titles,
panel badges, or explanatory labels; paired with ``Plots/legend_end_overview.svg``
and prose in README.md):
  - Left card        : World-border signed 32-bit overflow lattice (-30M..+30M).
  - Top-right card   : Central fight geometry (10 spikes, exit fountain, 20 gateways).
  - Bottom-right card: First outer-island seed ring beyond the 1,024-block gulf.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle
import numpy as np

from core.design_system import (
    THEME,
    add_card,
    apply_design_system,
    create_card_figure,
    style_map_axis,
)
from core.end_generation import (
    end_overflow_generation_mask,
    gateway_positions,
    outer_island_seed_field,
)
from core.end_visuals import (
    ISLAND_CMAP,
    draw_central_island,
    draw_end_fountain,
    draw_end_spikes,
)


apply_design_system()


def _draw_million_scale_overflow(ax):
    """Draw exact point samples of the modular radial overflow field."""
    limit = 30_000_000.0
    resolution = 1501
    coordinates = np.linspace(-limit, limit, resolution)
    x, z = np.meshgrid(coordinates, coordinates)
    generated = end_overflow_generation_mask(x, z)
    colormap = ListedColormap(['#06080F', '#D6D7A8'])
    ax.imshow(
        generated.astype(float),
        extent=(-limit, limit, -limit, limit),
        origin='lower', interpolation='nearest', cmap=colormap,
        vmin=0.0, vmax=1.0, zorder=1,
    )
    ticks = [-30_000_000, -15_000_000, 0, 15_000_000, 30_000_000]
    labels = ['-30M', '-15M', '0', '15M', '30M']
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal')
    ax.set_xlabel('Block X', fontsize=8.8, labelpad=4)
    ax.set_ylabel('Block Z', fontsize=8.8, labelpad=4)
    style_map_axis(ax, show_ticks=True, tick_size=8.0)


def _draw_central_geometry(ax, seed):
    draw_central_island(ax, seed=seed, extent=112, alpha=0.66, zorder=0)
    ax.add_patch(Circle(
        (0, 0), 42, fill=False, edgecolor=THEME['muted'],
        linewidth=0.85, linestyle=':', alpha=0.78,
    ))
    ax.add_patch(Circle(
        (0, 0), 96, fill=False, edgecolor=THEME['cyan'],
        linewidth=0.95, linestyle='--', alpha=0.74,
    ))
    draw_end_spikes(
        ax, seed=seed, crystals_alive=10,
        radius_override=5.0, zorder=5, tower_edgecolor='none',
        cage_linewidth=1.55, cage_extent=3.25,
    )
    draw_end_fountain(ax, active=True, zorder=8)
    ax.add_patch(Circle(
        (0, 0), 8.0, fill=False, edgecolor=THEME['amber'],
        linewidth=1.35, alpha=0.95, zorder=10,
    ))
    ax.add_patch(Circle(
        (0, 0), 5.6, facecolor=THEME['portal'], edgecolor='none',
        alpha=0.14, zorder=7,
    ))

    gateways = gateway_positions()
    ax.scatter(
        [item['x'] for item in gateways],
        [item['z'] for item in gateways],
        s=26, c=THEME['cyan'], marker='s',
        edgecolors=THEME['text'], linewidths=0.40, zorder=7,
    )
    for item in gateways[::2]:
        ax.text(
            item['x'] * 1.11, item['z'] * 1.11, str(item['index']),
            color=THEME['muted'], fontsize=6.4,
            ha='center', va='center',
        )
    ax.set_xlim(-122, 122)
    ax.set_ylim(-122, 122)
    ax.set_aspect('equal')
    ax.set_xticks([-96, -42, 0, 42, 96])
    ax.set_yticks([-96, -42, 0, 42, 96])
    ax.set_xlabel('Block X', fontsize=8.0, labelpad=2)
    ax.set_ylabel('Block Z', fontsize=8.0, labelpad=2)
    ax.grid(color=THEME['grid'], alpha=0.42, linewidth=0.6)
    style_map_axis(ax, show_ticks=True, tick_size=7.4)


def _draw_local_outer_islands(ax, seed):
    """Show the first outer-island source ring as separate seed sites."""
    limit = 3_600.0
    sites = outer_island_seed_field(seed, max_coordinate_blocks=int(limit))
    radii = np.hypot(sites['block_x'], sites['block_z'])
    first_ring = (radii > 1_024.0) & (radii <= limit)
    strength = 22.0 - sites['falloff'][first_ring]
    ax.scatter(
        sites['block_x'][first_ring], sites['block_z'][first_ring],
        s=2.6 + 1.15 * strength,
        c=strength, cmap=ISLAND_CMAP, vmin=1.0, vmax=13.0,
        marker='o', linewidths=0, alpha=0.80, zorder=2,
    )
    ax.add_patch(Circle(
        (0, 0), 1_024, fill=False, edgecolor=THEME['end_stone'],
        linewidth=1.15, linestyle='--', alpha=0.88, zorder=5,
    ))
    draw_central_island(
        ax, seed=seed, extent=180, resolution=121,
        alpha=0.98, zorder=7,
    )
    ax.add_patch(Circle(
        (0, 0), 185, fill=False, edgecolor=THEME['end_stone'],
        linewidth=0.85, alpha=0.72, zorder=8,
    ))
    ax.scatter(
        [0], [0], s=32, marker='D', c=THEME['portal'],
        edgecolors=THEME['text'], linewidths=0.60, zorder=9,
    )
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal')
    ax.set_xticks([-3_000, 0, 3_000], ['-3k', '0', '3k'])
    ax.set_yticks([-3_000, 0, 3_000], ['-3k', '0', '3k'])
    ax.set_xlabel('Block X', fontsize=8.0, labelpad=2)
    ax.set_ylabel('Block Z', fontsize=8.0, labelpad=2)
    style_map_axis(ax, show_ticks=True, tick_size=7.4)
    ax.set_facecolor('#06080F')


def create_end_dimension_overview(save_path, dpi=200, seed=42):
    figure = create_card_figure(figsize=(14.4, 8.6))
    add_card(figure, (0.020, 0.036, 0.562, 0.928), accent=THEME['end_stone'])
    add_card(figure, (0.600, 0.514, 0.380, 0.450), accent=THEME['cyan'])
    add_card(figure, (0.600, 0.036, 0.380, 0.450), accent=THEME['teal'])

    overflow = figure.add_axes([0.074, 0.104, 0.488, 0.818])
    geometry = figure.add_axes([0.654, 0.576, 0.302, 0.354])
    local_islands = figure.add_axes([0.654, 0.098, 0.302, 0.354])

    _draw_million_scale_overflow(overflow)
    _draw_central_geometry(geometry, seed)
    _draw_local_outer_islands(local_islands, seed)

    figure.savefig(save_path, dpi=dpi, facecolor=THEME['canvas'])
    plt.close(figure)
    return str(save_path)


def main():
    root = Path(__file__).resolve().parents[1]
    plots = root / 'Plots'
    plots.mkdir(exist_ok=True)
    create_end_dimension_overview(plots / 'end_dimension_overview.png')


if __name__ == '__main__':
    main()
