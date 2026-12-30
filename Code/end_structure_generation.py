"""Java 1.16.1 End City structure placement animation (Slate Card design).

Replaces the older static End structure PNG with a decluttered two-card
animation matching the Overworld and Nether structure-placement format (zero
baked-in legend; paired with ``Plots/legend_end_structures.svg`` in README.md):
  - Left card : Outer End islands over a 20x20 chunk grid with 20 modeled outer
                gateways and progressive reveal of qualified vs. rejected End
                City candidates.
  - Right card: Magnified active 20x20 region over WORLD_SURFACE_WG viridis
                heightmap + H=60 contour, displaying the 9x9 triangular window
                and the 4 exact rotated height-sample corners.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from core.cubiomes_bridge import cubiomes_available, sample_cubiomes_surface
from core.design_system import (
    THEME,
    add_card,
    apply_design_system,
    create_card_figure,
    style_map_axis,
)
from core.end_generation import (
    end_city_height_candidates,
    outer_gateway_positions,
)
from core.rendering import optimize_gif


apply_design_system()


def _end_surface_rgba(height):
    """Render smooth NW-hillshaded End stone over deep void."""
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


def create_end_structure_generation(save_path, seed=42, fps=8, duration=12):
    """Render the animated two-card End City placement & 4-corner height gate."""
    limit = 3200.0  # 200 chunks radius = exact 20x20 End City region grid
    margin = 400.0
    sample_limit = limit + margin
    coords_cb, height_cb = _high_res_end_heights(seed, sample_limit, resolution=451)
    py_res = 1 if height_cb is not None else 121
    all_candidates, height_x, generated_height = end_city_height_candidates(
        seed, max_coordinate_blocks=int(limit), resolution=py_res,
    )
    if height_cb is not None:
        height_x, generated_height = coords_cb, height_cb

    outer_gateways = outer_gateway_positions(seed)
    end_rgba = _end_surface_rgba(generated_height)
    total_frames = int(fps * duration)
    span_blocks = int(limit * 2)

    fig = create_card_figure(
        figsize=(12.6, 6.8),
        eyebrow='Java 1.16.1  ·  20x20 Triangular Grid & H_min >= 60 Gate',
        title='End City Structure Placement',
        subtitle=f'Seed {seed}  ·  {span_blocks:,} x {span_blocks:,} blocks (20x20 chunk regions)',
    )
    left_card = add_card(
        fig, (0.030, 0.055, 0.555, 0.815),
        title='Outer Islands & Gateways',
        accent=THEME['purpur'],
        right_label='0 / 0 qualified',
    )
    right_card = add_card(
        fig, (0.606, 0.055, 0.364, 0.815),
        title='Active 20 x 20 Region',
        accent=THEME['purpur'],
        right_label='H_MIN GATE',
    )

    axis = fig.add_axes([0.068, 0.125, 0.488, 0.660])
    anatomy_ax = fig.add_axes([0.642, 0.240, 0.300, 0.540])

    # Left card: Outer islands + 20x20 chunk grid + 20 gateways + spiral End Cities
    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_aspect('equal')
    style_map_axis(axis, show_ticks=True, tick_size=7.6)
    axis.set_xlabel('Block X', fontsize=8.4)
    axis.set_ylabel('Block Z', fontsize=8.4)
    axis.set_facecolor('#06080F')
    axis.imshow(
        end_rgba,
        extent=(height_x[0], height_x[-1], height_x[0], height_x[-1]),
        origin='lower', interpolation='bilinear', zorder=1,
    )
    for coord in range(-3200, 3201, 320):
        lw = 0.75 if coord == 0 else 0.42
        alpha = 0.38 if coord == 0 else 0.20
        axis.axvline(coord, color='#94A3B8', linewidth=lw, alpha=alpha, zorder=2)
        axis.axhline(coord, color='#94A3B8', linewidth=lw, alpha=alpha, zorder=2)
    axis.add_patch(Circle(
        (0, 0), 1024, fill=False, edgecolor=THEME['end_stone'],
        linewidth=1.35, linestyle='--', alpha=0.88, zorder=3,
    ))
    axis.scatter(
        [item['x'] for item in outer_gateways],
        [item['z'] for item in outer_gateways],
        s=42, marker='D', c=THEME['portal'], alpha=0.92,
        edgecolors='#06080F', linewidths=0.75, zorder=6,
    )

    qual_col = axis.scatter(
        [], [], s=58, marker='s', c='#D946EF',
        edgecolors='#F8FAFC', linewidths=0.85, alpha=0.98, zorder=9,
    )
    rej_col = axis.scatter(
        [], [], s=22, marker='x', c='#FB7185',
        linewidths=0.85, alpha=0.58, zorder=5,
    )
    active_region = Rectangle(
        (0, 0), 320, 320, fill=False,
        edgecolor='#D946EF', linewidth=2.0, alpha=0.0, zorder=11,
    )
    active_window = Rectangle(
        (0, 0), 144, 144, facecolor='#D946EF', edgecolor='#D946EF',
        linewidth=1.0, linestyle='--', alpha=0.0, zorder=4,
    )
    active_ring = Circle(
        (0, 0), 85, fill=False, edgecolor=THEME['text'],
        linewidth=1.5, alpha=0.0, zorder=12,
    )
    axis.add_patch(active_window)
    axis.add_patch(active_region)
    axis.add_patch(active_ring)

    # Right card: Magnified 20x20 region over viridis heightmap + H=60 contour + 4 corners
    anatomy_ax.set_aspect('equal')
    style_map_axis(anatomy_ax, show_ticks=True, tick_size=7.0)
    anatomy_ax.set_facecolor('#06080F')
    anatomy_ax.imshow(
        generated_height,
        extent=(height_x[0], height_x[-1], height_x[0], height_x[-1]),
        origin='lower', cmap='viridis', vmin=20.0, vmax=80.0,
        interpolation='bilinear', zorder=1,
    )
    anatomy_ax.contour(
        height_x, height_x, generated_height.filled(0.0), levels=[60.0],
        colors=['#F8FAFC'], linewidths=0.95, alpha=0.82, zorder=2,
    )
    anat_region = Rectangle(
        (0, 0), 320, 320, fill=False, edgecolor='#D946EF', linewidth=1.9, zorder=5,
    )
    anat_window = Rectangle(
        (0, 0), 144, 144, facecolor='#D946EF', edgecolor='#D946EF',
        linewidth=1.15, linestyle='--', alpha=0.18, zorder=4,
    )
    anat_sep_x = Rectangle((0, 0), 176, 320, facecolor='#090C14', alpha=0.48, zorder=3)
    anat_sep_z = Rectangle((0, 0), 144, 176, facecolor='#090C14', alpha=0.48, zorder=3)
    anat_cross_v = anatomy_ax.axvline(0, color='#F8FAFC', linewidth=0.8, linestyle=':', alpha=0.75, zorder=6)
    anat_cross_h = anatomy_ax.axhline(0, color='#F8FAFC', linewidth=0.8, linestyle=':', alpha=0.75, zorder=6)
    anat_corners = anatomy_ax.scatter(
        [], [], s=46, marker='o', c=THEME['amber'],
        edgecolors='#090C14', linewidths=0.85, zorder=10,
    )
    anat_point = anatomy_ax.scatter(
        [], [], s=130, marker='s', c='#D946EF',
        edgecolors='#F8FAFC', linewidths=1.1, zorder=9,
    )
    anatomy_ax.add_patch(anat_sep_x)
    anatomy_ax.add_patch(anat_sep_z)
    anatomy_ax.add_patch(anat_window)
    anatomy_ax.add_patch(anat_region)

    spec_line_1 = fig.text(
        0.628, 0.160, '', color=THEME['text'], fontsize=9.1,
        family='monospace', fontweight='bold', va='center', ha='left',
    )
    spec_line_2 = fig.text(
        0.628, 0.115, '', color=THEME['muted'], fontsize=8.6,
        family='monospace', va='center', ha='left',
    )

    hold_frames = max(1, int(fps * 1.6))
    scan_frames = max(2, total_frames - hold_frames)
    qualified_all = [c for c in all_candidates if c['qualified']]
    final_focus = qualified_all[-1] if qualified_all else all_candidates[-1]

    def update(frame_index):
        if frame_index >= scan_frames:
            shown = len(all_candidates)
            item = final_focus
        else:
            progress = frame_index / max(scan_frames - 1, 1)
            shown = min(len(all_candidates), max(1, round(progress * len(all_candidates))))
            item = all_candidates[shown - 1]
            if frame_index % 2 == 0:
                recent = [c for c in all_candidates[max(0, shown - 8):shown] if c['qualified']]
                if recent:
                    item = recent[-1]

        vis = all_candidates[:shown]
        q_pts = [(e['block_x'], e['block_z']) for e in vis if e['qualified']]
        r_pts = [(e['block_x'], e['block_z']) for e in vis if not e['qualified']]
        qual_col.set_offsets(np.asarray(q_pts, dtype=float) if q_pts else np.empty((0, 2)))
        rej_col.set_offsets(np.asarray(r_pts, dtype=float) if r_pts else np.empty((0, 2)))

        rx0 = item['region_x'] * 320
        rz0 = item['region_z'] * 320
        bx, bz = item['block_x'], item['block_z']

        active_region.set_xy((rx0, rz0))
        active_region.set_alpha(0.95)
        active_window.set_xy((rx0, rz0))
        active_window.set_alpha(0.20)
        active_ring.center = (bx, bz)
        active_ring.set_alpha(0.95)

        pad = 44.0
        anatomy_ax.set_xlim(rx0 - pad, rx0 + 320 + pad)
        anatomy_ax.set_ylim(rz0 - pad, rz0 + 320 + pad)
        anat_region.set_xy((rx0, rz0))
        anat_window.set_xy((rx0, rz0))
        anat_sep_x.set_xy((rx0 + 144, rz0))
        anat_sep_z.set_xy((rx0, rz0 + 144))
        anat_cross_v.set_xdata([bx, bx])
        anat_cross_h.set_ydata([bz, bz])
        anat_point.set_offsets([[bx, bz]])
        anat_point.set_facecolor('#D946EF' if item['qualified'] else '#FB7185')
        anat_corners.set_offsets(np.asarray(item['sample_positions'], dtype=float))

        left_card['right_label'].set_text(f'{len(q_pts):2d} / {shown:3d} qualified')
        rot_short = item['rotation'].replace('COUNTERCLOCKWISE_', 'CCW ').replace('CLOCKWISE_', 'CW ')
        right_card['title'].set_text(f"Region ({item['region_x']}, {item['region_z']})  ·  {rot_short}")
        right_card['right_label'].set_text('QUALIFIED' if item['qualified'] else 'REJECTED')
        right_card['right_label'].set_color(THEME['green'] if item['qualified'] else THEME['coral'])

        hs = ', '.join(str(v) for v in item['sample_heights'])
        cmp_sym = '>=' if item['qualified'] else '<'
        spec_line_1.set_text(
            f"TRIANGULAR (9x9)   offset ({item['offset_x']}, {item['offset_z']})"
        )
        spec_line_2.set_text(
            f"4-corner Y=[{hs}]  H_min={item['min_height']} {cmp_sym} 60"
        )
        return []

    animation = FuncAnimation(
        fig, update, frames=total_frames, interval=1000 / fps, blit=False,
    )
    animation.save(save_path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    optimize_gif(save_path, colors=192)
    return str(save_path)


def main():
    root = Path(__file__).resolve().parents[1]
    plots = root / 'Plots'
    plots.mkdir(exist_ok=True)
    create_end_structure_generation(plots / 'end_structure_placement.gif')


if __name__ == '__main__':
    main()
