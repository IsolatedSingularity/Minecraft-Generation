"""End City candidates and high-resolution Java 1.16.1 generated-height visualization."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from core.cubiomes_bridge import cubiomes_available, sample_cubiomes_surface
from core.end_generation import (
    end_city_height_candidates,
    outer_gateway_positions,
)
from core.style import COLORS, apply_style, style_axis


apply_style()


def _end_surface_rgba(height):
    """Render smooth NW-hillshaded End-stone outer islands over deep void."""
    mask = np.ma.getmaskarray(height)
    values = np.asarray(height.filled(0.0), dtype=float)
    smooth = gaussian_filter(values, sigma=0.75)
    gx = sobel(smooth, axis=1) / 8.0
    gz = sobel(smooth, axis=0) / 8.0
    slope = (-0.65 * gx + 0.65 * gz) * 0.032
    elev = np.clip((values - 54.0) / 28.0, -0.25, 0.28)
    shade = np.clip(0.95 + slope + elev, 0.62, 1.24)

    low_stone = np.asarray(to_rgb('#A7A474'))
    high_stone = np.asarray(to_rgb('#E6E4B0'))
    t = np.clip((values - 42.0) / 36.0, 0.0, 1.0)[..., None]
    base = (1.0 - t) * low_stone + t * high_stone

    output = np.zeros((*values.shape, 4), dtype=float)
    output[..., :3] = np.clip(base * shade[..., None], 0.0, 1.0)
    output[..., 3] = np.where(mask, 0.0, 0.96)
    return output


def _high_res_end_heights(seed, limit, resolution=451):
    """Sample high-res End surface heights via Cubiomes (Python fallback)."""
    if cubiomes_available():
        sampled = sample_cubiomes_surface(
            seed=int(seed),
            dimension='end',
            x_extent=(-float(limit), float(limit)),
            z_extent=(-float(limit), float(limit)),
            resolution=int(resolution),
            include_height=True,
            scale_override=16,
        )
        heights = sampled['heights']
        if heights is not None:
            coords = np.linspace(-float(limit), float(limit), int(resolution))
            return coords, np.ma.masked_where(heights <= 0.5, heights)
    return None, None


def create_end_structure_generation(save_path, dpi=210, seed=42):
    """Render high-res End base terrain and the exact End City four-height gate."""
    limit = 3600.0
    coords_cb, height_cb = _high_res_end_heights(seed, limit, resolution=451)
    py_res = 1 if height_cb is not None else 121
    all_candidates, height_x, generated_height = end_city_height_candidates(
        seed, max_coordinate_blocks=int(limit), resolution=py_res,
    )
    if height_cb is not None:
        height_x, generated_height = coords_cb, height_cb

    cities = [item for item in all_candidates if item['qualified']]
    rejected = [item for item in all_candidates if not item['qualified']]
    outer_gateways = outer_gateway_positions(seed)

    figure = plt.figure(figsize=(16.8, 8.6), facecolor=COLORS['background'])
    grid = figure.add_gridspec(
        1, 3, width_ratios=[1.0, 1.0, 0.032],
        left=0.045, right=0.955, top=0.815, bottom=0.08, wspace=0.08,
    )
    axis = figure.add_subplot(grid[0, 0])
    height_axis = figure.add_subplot(grid[0, 1])
    colorbar_axis = figure.add_subplot(grid[0, 2])

    axis.set_facecolor('#06080F')
    axis.imshow(
        _end_surface_rgba(generated_height),
        extent=(height_x[0], height_x[-1], height_x[0], height_x[-1]),
        origin='lower', interpolation='bilinear', zorder=1,
    )
    # Subtle 20x20 chunk (320-block) End City placement grid
    for coord in range(-3200, 3201, 320):
        axis.axvline(coord, color='#64748B', linewidth=0.35, alpha=0.20, zorder=2)
        axis.axhline(coord, color='#64748B', linewidth=0.35, alpha=0.20, zorder=2)

    axis.add_patch(Circle(
        (0, 0), 1024, fill=False, edgecolor=COLORS['end_stone'],
        linewidth=1.35, linestyle='--', alpha=0.88, zorder=3,
    ))
    axis.text(
        0, -780, '1,024-block void gulf', color=COLORS['end_stone'],
        fontsize=8.0, fontweight='bold', ha='center', va='center',
        alpha=0.92, zorder=4,
    )
    axis.scatter(
        [item['x'] for item in outer_gateways],
        [item['z'] for item in outer_gateways],
        s=42, marker='D', c=COLORS['cyan'], alpha=0.92,
        edgecolors='#06080F', linewidths=0.75, zorder=8,
    )
    axis.scatter(
        [item['block_x'] for item in cities],
        [item['block_z'] for item in cities],
        s=48, marker='s', c='#D946EF',
        edgecolors=COLORS['text'], linewidths=0.75, alpha=0.96, zorder=9,
    )

    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_xlabel('Block X')
    axis.set_ylabel('Block Z')
    axis.set_title(
        f'Hillshaded End terrain & {len(cities)} qualified End City starts (seed {seed})',
        fontsize=11.4, fontweight='bold', pad=44,
    )
    style_axis(axis, equal=True, grid=False)
    axis.legend(
        handles=[
            Line2D(
                [], [], marker='D', linestyle='none', markersize=6.8,
                markerfacecolor=COLORS['cyan'], markeredgecolor='#06080F',
                label='Modeled outer gateway (20)',
            ),
            Line2D(
                [], [], marker='s', linestyle='none', markersize=7.0,
                markerfacecolor='#D946EF', markeredgecolor=COLORS['text'],
                label=f'Qualified End City ({len(cities)})',
            ),
            Patch(
                facecolor=COLORS['end_stone'], edgecolor='#77745F',
                alpha=0.88, label='End stone (20x20 chunk grid)',
            ),
        ],
        loc='lower left', bbox_to_anchor=(0.0, 1.015), ncol=3,
        borderaxespad=0.0, columnspacing=1.0, handletextpad=0.45,
        frameon=True, facecolor=COLORS['panel'],
        edgecolor=COLORS['grid'], framealpha=0.96, fontsize=7.4,
    )

    height_axis.set_facecolor('#06080F')
    height_image = height_axis.imshow(
        generated_height,
        extent=(height_x[0], height_x[-1], height_x[0], height_x[-1]),
        origin='lower', cmap='viridis',
        vmin=20.0, vmax=80.0,
        interpolation='bilinear', zorder=1,
    )
    height_axis.contour(
        height_x, height_x, generated_height.filled(0.0), levels=[60.0],
        colors=['#F8FAFC'], linewidths=0.75, alpha=0.72, zorder=2,
    )
    height_axis.add_patch(Circle(
        (0, 0), 1024, fill=False, edgecolor=COLORS['end_stone'],
        linewidth=1.0, linestyle='--', alpha=0.82, zorder=3,
    ))
    height_axis.scatter(
        [item['block_x'] for item in rejected],
        [item['block_z'] for item in rejected],
        s=22, marker='x', c='#FB7185', linewidths=0.85,
        alpha=0.72, zorder=4,
    )
    height_axis.scatter(
        [item['block_x'] for item in cities],
        [item['block_z'] for item in cities],
        s=36, marker='s', c='#D946EF',
        edgecolors=COLORS['text'], linewidths=0.65, alpha=0.96, zorder=5,
    )

    # Highlight one qualified 20x20 region & its 9x9 triangular window
    if cities:
        featured = min(
            cities,
            key=lambda item: abs(item['block_x'] - 1700) + abs(item['block_z'] - 1400),
        )
        rx0 = featured['region_x'] * 20 * 16
        rz0 = featured['region_z'] * 20 * 16
        height_axis.add_patch(Rectangle(
            (rx0, rz0), 320, 320, fill=False,
            edgecolor=COLORS['gold'], linewidth=1.35, zorder=7,
        ))
        height_axis.add_patch(Rectangle(
            (rx0, rz0), 9 * 16, 9 * 16, facecolor=COLORS['gold'],
            edgecolor=COLORS['gold'], linewidth=0.9, linestyle='--',
            alpha=0.22, zorder=6,
        ))

    height_axis.set_xlim(-limit, limit)
    height_axis.set_ylim(-limit, limit)
    height_axis.set_xlabel('Block X')
    height_axis.set_ylabel('Block Z')
    height_axis.set_title(
        f'Surface height & 4-sample H >= 60 gate ({len(cities)} pass, {len(rejected)} reject)',
        fontsize=11.4, fontweight='bold', pad=44,
    )
    style_axis(height_axis, equal=True, grid=False)
    height_axis.legend(
        handles=[
            Line2D(
                [], [], color='#F8FAFC', linewidth=1.4,
                label='Height = 60 contour',
            ),
            Line2D(
                [], [], marker='s', linestyle='none', markersize=6.8,
                markerfacecolor='#D946EF', markeredgecolor=COLORS['text'],
                label='Pass (H_min >= 60)',
            ),
            Line2D(
                [], [], marker='x', linestyle='none', markersize=6.5,
                color='#FB7185', markeredgewidth=1.2,
                label='Reject (H_min < 60)',
            ),
        ],
        loc='lower left', bbox_to_anchor=(0.0, 1.015), ncol=3,
        borderaxespad=0.0, columnspacing=1.0, handletextpad=0.45,
        frameon=True, facecolor=COLORS['panel'],
        edgecolor=COLORS['grid'], framealpha=0.96, fontsize=7.4,
    )

    colorbar = figure.colorbar(
        height_image, cax=colorbar_axis, orientation='vertical',
    )
    colorbar.set_label('WORLD_SURFACE_WG height (Y)', fontsize=8.4, labelpad=7)
    colorbar.set_ticks((20, 35, 50, 60, 70, 80))
    colorbar.ax.tick_params(labelsize=7.6, pad=2)
    colorbar.outline.set_edgecolor(COLORS['grid'])
    figure.suptitle(
        'END STRUCTURE GENERATION',
        color=COLORS['text'], fontsize=18, fontweight='black', y=0.972,
    )
    figure.text(
        0.50, 0.022,
        '20x20 chunk regions with 9x9 triangular windows (gold example) and exact rotated 4-corner H_min >= 60 qualification.',
        ha='center', va='center', color=COLORS['muted'], fontsize=9.0,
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
    create_end_structure_generation(plots / 'end_structure_generation.png')


if __name__ == '__main__':
    main()
