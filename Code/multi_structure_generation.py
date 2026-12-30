"""Java 1.16.1 Nether structure placement animation (Slate Card design).

Decluttered two-card visualization (zero baked-in legend; paired with
``Plots/legend_nether_structures.svg`` in README.md):
  - Left card : 6x6 shared-region Nether map (2,592 x 2,592 blocks) over
                hillshaded Multi-Noise biomes and Y=31 lava seas.
  - Right card: Magnified active 27x27 region stacked above a live 5-slot
                ``random.nextInt(5)`` dice-roll convergence strip.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np

from core.constants import (
    NETHER_RUINED_PORTAL_SPACING,
    NETHER_STRUCTURE_SPACING,
)
from core.cubiomes_bridge import cubiomes_available, query_cubiomes_structures
from core.design_system import (
    THEME,
    add_card,
    apply_design_system,
    create_card_figure,
    style_map_axis,
)
from core.minecraft_visuals import (
    cartographic_terrain_rgba,
    minecraft_nether_biome_grid,
    nether_surface_sample,
)
from core.rendering import optimize_gif
from core.structures import (
    NETHER_RUINED_PORTAL,
    candidate_in_region,
    nether_shared_candidate,
)


apply_design_system()

NETHER_STYLES = {
    'fortress':       ('s', '#FF4D6D', 84),
    'bastion':        ('D', '#FBBF24', 84),
    'bastion_reject': ('x', '#FB7185', 66),
    'ruined_portal':  ('*', '#C084FC', 96),
}


def _spiral_regions(radius):
    values = [
        (x, z) for x in range(-radius, radius + 1)
        for z in range(-radius, radius + 1)
    ]
    return sorted(values, key=lambda item: (
        max(abs(item[0]), abs(item[1])),
        np.arctan2(item[1], item[0]),
    ))


def _biome_at_chunk(biomes, chunk_x, chunk_z, minimum, maximum):
    scale = (biomes.shape[0] - 1) / float(maximum - minimum)
    column = int(np.clip(round((chunk_x - minimum) * scale), 0, biomes.shape[1] - 1))
    row = int(np.clip(round((chunk_z - minimum) * scale), 0, biomes.shape[0] - 1))
    return str(biomes[row, column])


def _cubiomes_nether_viability(seed, minimum_chunk, maximum_chunk):
    if not cubiomes_available():
        return None
    try:
        hits = query_cubiomes_structures(
            seed=int(seed),
            dimension='nether',
            structure_names=['fortress', 'bastion', 'ruined_portal'],
            block_box=[
                int(minimum_chunk) * 16 - 32,
                int(minimum_chunk) * 16 - 32,
                int(maximum_chunk) * 16 + 32,
                int(maximum_chunk) * 16 + 32,
            ],
        )
        return {
            (h['type'], int(h['chunk_x']), int(h['chunk_z'])): bool(h['viable'])
            for h in hits
        }
    except Exception:
        return None


def nether_structure_candidates(
    seed=42, region_radius=3, resolution=256, display_half_width=None,
):
    """Return exact candidate-stage Nether structure layers with viability."""
    if display_half_width is None:
        half = int(region_radius) * NETHER_STRUCTURE_SPACING
        minimum = -half
        maximum = half
    else:
        minimum = -int(display_half_width)
        maximum = int(display_half_width)
        region_radius = int(np.ceil(int(display_half_width) / NETHER_STRUCTURE_SPACING)) + 1

    biomes = minecraft_nether_biome_grid(
        seed, resolution=resolution,
        x_extent=(minimum, maximum), z_extent=(minimum, maximum),
        coordinate_scale=16.0, showcase=False,
    )
    viability_map = _cubiomes_nether_viability(seed, minimum, maximum)

    regions = _spiral_regions(region_radius + 1)
    shared = []
    portals = []
    for region_x, region_z in regions:
        shared_item = nether_shared_candidate(seed, region_x, region_z)
        if not (
            minimum <= shared_item['chunk_x'] <= maximum
            and minimum <= shared_item['chunk_z'] <= maximum
        ):
            continue
        biome = _biome_at_chunk(
            biomes, shared_item['chunk_x'], shared_item['chunk_z'],
            minimum, maximum,
        )
        shared_item['biome'] = biome
        fallback_viable = True if shared_item['name'] == 'fortress' else (biome != 'basalt_deltas')
        if viability_map is not None:
            shared_item['viable'] = viability_map.get(
                (shared_item['name'], int(shared_item['chunk_x']), int(shared_item['chunk_z'])),
                fallback_viable,
            )
        else:
            shared_item['viable'] = fallback_viable
        shared.append(shared_item)

    first_portal_region = int(np.floor(minimum / NETHER_RUINED_PORTAL_SPACING)) - 1
    last_portal_region = int(np.floor(maximum / NETHER_RUINED_PORTAL_SPACING)) + 1
    for region_x in range(first_portal_region, last_portal_region + 1):
        for region_z in range(first_portal_region, last_portal_region + 1):
            portal = candidate_in_region(
                seed, region_x, region_z, NETHER_RUINED_PORTAL,
            )
            if not (
                minimum <= portal['chunk_x'] <= maximum
                and minimum <= portal['chunk_z'] <= maximum
            ):
                continue
            portal['biome'] = _biome_at_chunk(
                biomes, portal['chunk_x'], portal['chunk_z'], minimum, maximum,
            )
            portal['viable'] = True
            portals.append(portal)

    shared.sort(key=lambda item: (
        max(abs(item['region_x']), abs(item['region_z'])),
        np.arctan2(item['region_z'], item['region_x']),
    ))
    portals.sort(key=lambda item: (
        max(abs(item['region_x']), abs(item['region_z'])),
        np.arctan2(item['region_z'], item['region_x']),
    ))
    return shared, portals, biomes, (minimum, maximum)


def create_multi_structure_animation(
    save_path, seed=42, region_radius=3, fps=8, duration=12,
):
    shared, portals, _, (minimum, maximum) = nether_structure_candidates(
        seed=seed, region_radius=region_radius, resolution=325,
    )
    margin = 32
    t_min, t_max = minimum - margin, maximum + margin
    biome_ids, heights, lava = nether_surface_sample(
        seed, resolution=384,
        x_extent=(t_min, t_max), z_extent=(t_min, t_max),
        coordinate_scale=16.0,
    )
    terrain_rgba = cartographic_terrain_rgba(
        biome_ids, heights=heights, dimension='nether', lava=lava, relief_strength=1.05,
    )
    total_frames = int(fps * duration)
    span_blocks = (maximum - minimum) * 16

    fig = create_card_figure(
        figsize=(12.6, 6.8),
        eyebrow='Java 1.16.1  ·  Shared 27x27 Roll & 25x25 Portals',
        title='Nether Structure Placement',
        subtitle=f'Seed {seed}  ·  {span_blocks:,} x {span_blocks:,} blocks (6x6 shared regions)',
    )
    left_card = add_card(
        fig, (0.030, 0.055, 0.555, 0.815),
        title='Regional Map (162 x 162 chunks)',
        accent=THEME['amber'],
        right_label='0 Fort · 0 Bast',
    )
    right_card = add_card(
        fig, (0.606, 0.055, 0.364, 0.815),
        title='Active 27 x 27 Region',
        accent=THEME['amber'],
        right_label='ROLL',
    )

    axis = fig.add_axes([0.068, 0.125, 0.488, 0.660])
    anatomy_ax = fig.add_axes([0.656, 0.320, 0.272, 0.460])
    roll_ax = fig.add_axes([0.628, 0.115, 0.320, 0.125])

    axis.set_xlim(minimum, maximum)
    axis.set_ylim(minimum, maximum)
    axis.set_aspect('equal')
    style_map_axis(axis, show_ticks=True, tick_size=7.6)
    axis.set_xlabel('Nether Chunk X', fontsize=8.4)
    axis.set_ylabel('Nether Chunk Z', fontsize=8.4)
    axis.imshow(
        terrain_rgba, extent=(t_min, t_max, t_min, t_max),
        origin='lower', interpolation='bilinear', zorder=0,
    )
    for r in range(-region_radius - 1, region_radius + 2):
        val = r * NETHER_STRUCTURE_SPACING
        if minimum <= val <= maximum:
            lw = 0.95 if r == 0 else 0.68
            alpha = 0.55 if r == 0 else 0.34
            axis.axvline(val, color='#FDE68A', linewidth=lw, alpha=alpha, zorder=2)
            axis.axhline(val, color='#FDE68A', linewidth=lw, alpha=alpha, zorder=2)
    for r in range(-region_radius - 2, region_radius + 3):
        val = r * NETHER_RUINED_PORTAL_SPACING
        if minimum <= val <= maximum:
            axis.axvline(val, color='#C084FC', linewidth=0.52, alpha=0.25, linestyle=':', zorder=2)
            axis.axhline(val, color='#C084FC', linewidth=0.52, alpha=0.25, linestyle=':', zorder=2)
    axis.scatter([0], [0], marker='+', s=95, c=THEME['text'], linewidths=1.3, zorder=12)

    fort_col = axis.scatter(
        [], [], s=NETHER_STYLES['fortress'][2], marker='s',
        c=NETHER_STYLES['fortress'][1], edgecolors='#F8FAFC',
        linewidths=0.95, alpha=0.98, zorder=8,
    )
    bast_ok_col = axis.scatter(
        [], [], s=NETHER_STYLES['bastion'][2], marker='D',
        c=NETHER_STYLES['bastion'][1], edgecolors='#090C14',
        linewidths=0.95, alpha=0.98, zorder=8,
    )
    bast_rej_col = axis.scatter(
        [], [], s=NETHER_STYLES['bastion_reject'][2], marker='x',
        c=NETHER_STYLES['bastion_reject'][1], linewidths=1.8, alpha=0.96, zorder=9,
    )
    portal_col = axis.scatter(
        [], [], s=NETHER_STYLES['ruined_portal'][2], marker='*',
        c=NETHER_STYLES['ruined_portal'][1], edgecolors='#090C14',
        linewidths=0.75, alpha=0.92, zorder=7,
    )

    active_shared = Rectangle(
        (0, 0), NETHER_STRUCTURE_SPACING, NETHER_STRUCTURE_SPACING,
        fill=False, edgecolor='#FDE68A', linewidth=2.1, alpha=0.0, zorder=11,
    )
    active_window = Rectangle(
        (0, 0), 23, 23, facecolor='#FDE68A', edgecolor='#FDE68A',
        linewidth=1.0, linestyle='--', alpha=0.0, zorder=4,
    )
    active_ring = Circle(
        (0, 0), 4.5, fill=False, edgecolor=THEME['text'],
        linewidth=1.5, alpha=0.0, zorder=12,
    )
    axis.add_patch(active_window)
    axis.add_patch(active_shared)
    axis.add_patch(active_ring)

    # Magnified 27x27 region inside right card (zero overlapping text!)
    anatomy_ax.set_aspect('equal')
    style_map_axis(anatomy_ax, show_ticks=True, tick_size=7.0)
    anatomy_ax.imshow(
        terrain_rgba, extent=(t_min, t_max, t_min, t_max),
        origin='lower', interpolation='bilinear', zorder=0,
    )
    anatomy_region = Rectangle(
        (0, 0), 27, 27, fill=False, edgecolor='#FDE68A', linewidth=1.9, zorder=5,
    )
    anatomy_window = Rectangle(
        (0, 0), 23, 23, facecolor='#FDE68A', edgecolor='#FDE68A',
        linewidth=1.1, linestyle='--', alpha=0.18, zorder=4,
    )
    anatomy_sep_x = Rectangle((0, 0), 4, 27, facecolor='#090C14', alpha=0.48, zorder=3)
    anatomy_sep_z = Rectangle((0, 0), 23, 4, facecolor='#090C14', alpha=0.48, zorder=3)
    anatomy_cross_v = anatomy_ax.axvline(0, color='#F8FAFC', linewidth=0.85, linestyle=':', alpha=0.8, zorder=6)
    anatomy_cross_h = anatomy_ax.axhline(0, color='#F8FAFC', linewidth=0.85, linestyle=':', alpha=0.8, zorder=6)
    anatomy_point = anatomy_ax.scatter(
        [], [], s=130, marker='s', c='#FF4D6D',
        edgecolors='#F8FAFC', linewidths=1.1, zorder=9,
    )
    anatomy_ax.add_patch(anatomy_sep_x)
    anatomy_ax.add_patch(anatomy_sep_z)
    anatomy_ax.add_patch(anatomy_window)
    anatomy_ax.add_patch(anatomy_region)

    spec_line = fig.text(
        0.788, 0.268, '', color=THEME['text_soft'], fontsize=8.5,
        family='monospace', ha='center', va='center',
    )

    # Clean 5-slot nextInt(5) dice-roll strip
    roll_ax.set_xlim(0, 5)
    roll_ax.set_ylim(0, 1.35)
    roll_ax.axis('off')
    roll_ax.text(
        0.0, 1.28, 'SHARED ROLL:  random.nextInt(5)',
        color=THEME['muted'], fontsize=7.8, fontweight='bold', va='top',
    )
    roll_boxes = []
    for slot in range(5):
        is_fort = slot < 2
        base_col = '#FF4D6D' if is_fort else '#FBBF24'
        box = FancyBboxPatch(
            (slot + 0.08, 0.14), 0.84, 0.78,
            boxstyle='round,pad=0.0,rounding_size=0.10',
            facecolor=base_col, edgecolor='#090C14',
            linewidth=1.0, alpha=0.24, zorder=2,
        )
        roll_ax.add_patch(box)
        roll_ax.text(
            slot + 0.50, 0.64, str(slot), ha='center', va='center',
            color=THEME['text'], fontsize=10.5, fontweight='bold', zorder=3,
        )
        roll_ax.text(
            slot + 0.50, 0.32, 'FORT' if is_fort else 'BAST',
            ha='center', va='center', color=THEME['text'],
            fontsize=6.5, fontweight='bold', zorder=3,
        )
        roll_boxes.append((box, base_col))

    roll_summary = fig.text(
        0.788, 0.086, '', color=THEME['muted'], fontsize=8.0,
        family='monospace', ha='center', va='center',
    )

    hold_frames = max(1, int(fps * 1.5))
    scan_frames = max(2, total_frames - hold_frames)

    def update(frame_index):
        if frame_index >= scan_frames:
            shared_count = len(shared)
            portal_count = len(portals)
        else:
            progress = frame_index / max(scan_frames - 1, 1)
            shared_count = max(1, min(len(shared), round(progress * len(shared))))
            portal_count = max(0, min(len(portals), round(progress * len(portals))))

        vis_shared = shared[:shared_count]
        fort_pts = [(e['chunk_x'], e['chunk_z']) for e in vis_shared if e['name'] == 'fortress']
        bast_ok_pts = [
            (e['chunk_x'], e['chunk_z'])
            for e in vis_shared if e['name'] == 'bastion' and e['viable']
        ]
        bast_rej_pts = [
            (e['chunk_x'], e['chunk_z'])
            for e in vis_shared if e['name'] == 'bastion' and not e['viable']
        ]
        portal_pts = [(e['chunk_x'], e['chunk_z']) for e in portals[:portal_count]]

        fort_col.set_offsets(np.asarray(fort_pts, dtype=float) if fort_pts else np.empty((0, 2)))
        bast_ok_col.set_offsets(np.asarray(bast_ok_pts, dtype=float) if bast_ok_pts else np.empty((0, 2)))
        bast_rej_col.set_offsets(np.asarray(bast_rej_pts, dtype=float) if bast_rej_pts else np.empty((0, 2)))
        portal_col.set_offsets(np.asarray(portal_pts, dtype=float) if portal_pts else np.empty((0, 2)))

        item = shared[shared_count - 1]
        rx0 = item['region_x'] * NETHER_STRUCTURE_SPACING
        rz0 = item['region_z'] * NETHER_STRUCTURE_SPACING
        cx, cz = item['chunk_x'], item['chunk_z']

        active_shared.set_xy((rx0, rz0))
        active_shared.set_alpha(0.95)
        active_window.set_xy((rx0, rz0))
        active_window.set_alpha(0.20)
        active_ring.center = (cx, cz)
        active_ring.set_alpha(0.95)

        pad = 3.5
        anatomy_ax.set_xlim(rx0 - pad, rx0 + 27 + pad)
        anatomy_ax.set_ylim(rz0 - pad, rz0 + 27 + pad)
        anatomy_region.set_xy((rx0, rz0))
        anatomy_window.set_xy((rx0, rz0))
        anatomy_sep_x.set_xy((rx0 + 23, rz0))
        anatomy_sep_z.set_xy((rx0, rz0 + 23))
        anatomy_cross_v.set_xdata([cx, cx])
        anatomy_cross_h.set_ydata([cz, cz])
        anatomy_point.set_offsets([[cx, cz]])

        if item['name'] == 'fortress':
            p_color, status_text = '#FF4D6D', 'FORTRESS'
        elif item['viable']:
            p_color, status_text = '#FBBF24', 'BASTION'
        else:
            p_color, status_text = '#FB7185', 'BASALT REJ'
        anatomy_point.set_facecolor(p_color)

        n_fort = len(fort_pts)
        n_bast = len(bast_ok_pts) + len(bast_rej_pts)
        pct_f = 100.0 * n_fort / max(shared_count, 1)
        pct_b = 100.0 * n_bast / max(shared_count, 1)

        left_card['right_label'].set_text(f'{n_fort} Fort · {n_bast} Bast · {portal_count} Port')
        right_card['title'].set_text(f"Region ({item['region_x']}, {item['region_z']})  ·  Roll {item['type_roll']}")
        right_card['right_label'].set_text(status_text)
        right_card['right_label'].set_color(p_color)
        spec_line.set_text(
            f"offset ({item['offset_x']},{item['offset_z']})  ·  chunk ({cx},{cz})  ·  {item['biome']}"
        )

        for slot, (box, _) in enumerate(roll_boxes):
            is_active = slot == item['type_roll']
            box.set_alpha(0.96 if is_active else 0.22)
            box.set_edgecolor('#F8FAFC' if is_active else '#090C14')
            box.set_linewidth(2.0 if is_active else 0.8)

        roll_summary.set_text(
            f'{pct_f:.0f}% Fort / {pct_b:.0f}% Bast ({len(bast_rej_pts)} basalt-rej)  ·  Theory 40/60%'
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
    create_multi_structure_animation(plots / 'multi_structure_generation.gif')


if __name__ == '__main__':
    main()
