"""Java 1.16.1 Nether structure candidate animation.

Renders a legible 6x6 shared-region Nether view (2,592 x 2,592 blocks) over
exact Java 1.16.1 Multi-Noise biomes, navigable cave-floor relief, and the Y=31
lava sea. Displays the shared 27x27 fortress/bastion grid (exact 2/5 vs. 3/5
roll and basalt-delta bastion rejection), the independent 25x25 ruined-portal
grid, and a live active-region + dice-roll breakdown panel.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle
import numpy as np

from core.constants import (
    NETHER_RUINED_PORTAL_SPACING,
    NETHER_STRUCTURE_SPACING,
)
from core.cubiomes_bridge import cubiomes_available, query_cubiomes_structures
from core.minecraft_visuals import (
    NETHER_TERRAIN_CLASSES,
    biome_texture_swatch,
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
from core.style import COLORS, apply_style


apply_style()

NETHER_STYLES = {
    'fortress':       ('s', '#FF4D6D', 'Nether fortress (27/4, roll 0..1)', 82),
    'bastion':        ('D', '#FBBF24', 'Bastion viable (27/4, roll 2..4)', 82),
    'bastion_reject': ('x', '#FB7185', 'Bastion rejected (Basalt deltas)', 64),
    'ruined_portal':  ('*', '#C084FC', 'Ruined portal (25/10 independent)', 96),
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
    """Return exact candidate-stage Nether structure layers with viability.

    The shared 27-chunk grid and its 2/5 fortress, 3/5 bastion source roll are
    exact. Bastions fail the later biome gate in basalt deltas; fortresses and
    ruined portals accept all five Nether biomes.
    """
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


def _draw_legend(axis):
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis('off')
    axis.text(
        0.0, 0.99, 'STRUCTURE LAYERS',
        color=COLORS['text'], fontsize=8.4, fontweight='bold', va='top',
    )
    for index, key in enumerate(('fortress', 'bastion', 'bastion_reject', 'ruined_portal')):
        y = 0.89 - index * 0.095
        marker, color, label, _ = NETHER_STYLES[key]
        edge = '#F8FAFC' if key == 'fortress' else '#090B12'
        lw = 0.9 if key != 'bastion_reject' else 1.5
        scatter_kwargs = dict(s=50, marker=marker, c=color, linewidths=lw, zorder=5)
        if key != 'bastion_reject':
            scatter_kwargs['edgecolors'] = edge
        axis.scatter([0.04], [y], **scatter_kwargs)
        axis.text(
            0.10, y, label, color=COLORS['text'],
            fontsize=6.9, va='center', ha='left',
        )

    axis.text(
        0.0, 0.46, '1.16.1 MULTI-NOISE BIOMES & LAVA',
        color=COLORS['text'], fontsize=8.4, fontweight='bold', va='top',
    )
    items = list(NETHER_TERRAIN_CLASSES.items())
    for index, (name, biome) in enumerate(items):
        col = index // 3
        row = index % 3
        x = 0.0 + 0.50 * col
        y = 0.365 - row * 0.11
        axis.imshow(
            biome_texture_swatch(name, 20, cartographic=True),
            extent=(x, x + 0.085, y - 0.036, y + 0.036),
            origin='lower', interpolation='nearest', aspect='auto', zorder=2,
        )
        axis.add_patch(Rectangle(
            (x, y - 0.036), 0.085, 0.072,
            facecolor='none', edgecolor=COLORS['grid'], linewidth=0.55, zorder=3,
        ))
        axis.text(
            x + 0.105, y, biome.label, color=COLORS['muted'],
            fontsize=6.8, va='center', ha='left',
        )
    axis.text(
        0.0, 0.01,
        'Solid grid: 27x27 shared (window 23x23)  |  Dotted: 25x25 portals (window 15x15)',
        color=COLORS['muted'], fontsize=6.1, va='bottom',
    )


def create_multi_structure_animation(
    save_path, seed=42, region_radius=3, fps=8, duration=12,
):
    shared, portals, _, (minimum, maximum) = nether_structure_candidates(
        seed=seed, region_radius=region_radius, resolution=325,
    )
    # Pad terrain raster by 32 chunks so magnified edge regions stay full-bleed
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

    figure = plt.figure(figsize=(12.8, 7.6), facecolor=COLORS['background'])
    grid = figure.add_gridspec(
        3, 2,
        width_ratios=[1.48, 1.0],
        height_ratios=[1.05, 0.36, 0.85],
        left=0.055, right=0.98, top=0.89, bottom=0.075,
        wspace=0.14, hspace=0.26,
    )
    axis = figure.add_subplot(grid[:, 0])
    anatomy_ax = figure.add_subplot(grid[0, 1])
    roll_ax = figure.add_subplot(grid[1, 1])
    legend_ax = figure.add_subplot(grid[2, 1])

    axis.set_xlim(minimum, maximum)
    axis.set_ylim(minimum, maximum)
    axis.set_aspect('equal')
    axis.set_xlabel('Nether chunk X (1 chunk = 16 blocks)')
    axis.set_ylabel('Nether chunk Z')
    axis.set_facecolor('#120B10')
    axis.set_title(
        f'Seed {seed}  |  {span_blocks:,} x {span_blocks:,} blocks ({maximum - minimum}x{maximum - minimum} chunks)',
        fontsize=10.5, fontweight='bold', pad=8,
    )
    axis.tick_params(colors=COLORS['muted'], labelsize=8)
    for spine in axis.spines.values():
        spine.set_color(COLORS['grid'])

    axis.imshow(
        terrain_rgba, extent=(t_min, t_max, t_min, t_max),
        origin='lower', interpolation='bilinear', zorder=0,
    )
    # 27x27 shared Fortress/Bastion grid
    for r in range(-region_radius - 1, region_radius + 2):
        val = r * NETHER_STRUCTURE_SPACING
        if minimum <= val <= maximum:
            lw = 1.0 if r == 0 else 0.72
            alpha = 0.55 if r == 0 else 0.34
            axis.axvline(val, color='#FDE68A', linewidth=lw, alpha=alpha, zorder=2)
            axis.axhline(val, color='#FDE68A', linewidth=lw, alpha=alpha, zorder=2)
    # 25x25 independent Ruined Portal grid
    for r in range(-region_radius - 2, region_radius + 3):
        val = r * NETHER_RUINED_PORTAL_SPACING
        if minimum <= val <= maximum:
            axis.axvline(val, color='#C084FC', linewidth=0.55, alpha=0.25, linestyle=':', zorder=2)
            axis.axhline(val, color='#C084FC', linewidth=0.55, alpha=0.25, linestyle=':', zorder=2)
    axis.scatter([0], [0], marker='+', s=95, c=COLORS['text'], linewidths=1.3, zorder=12)

    fort_col = axis.scatter(
        [], [], s=NETHER_STYLES['fortress'][3], marker='s',
        c=NETHER_STYLES['fortress'][1], edgecolors='#F8FAFC',
        linewidths=0.95, alpha=0.98, zorder=8,
    )
    bast_ok_col = axis.scatter(
        [], [], s=NETHER_STYLES['bastion'][3], marker='D',
        c=NETHER_STYLES['bastion'][1], edgecolors='#090B12',
        linewidths=0.95, alpha=0.98, zorder=8,
    )
    bast_rej_col = axis.scatter(
        [], [], s=NETHER_STYLES['bastion_reject'][3], marker='x',
        c=NETHER_STYLES['bastion_reject'][1], linewidths=1.7, alpha=0.96, zorder=9,
    )
    portal_col = axis.scatter(
        [], [], s=NETHER_STYLES['ruined_portal'][3], marker='*',
        c=NETHER_STYLES['ruined_portal'][1], edgecolors='#090B12',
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
        (0, 0), 4.5, fill=False, edgecolor=COLORS['text'],
        linewidth=1.5, alpha=0.0, zorder=12,
    )
    axis.add_patch(active_window)
    axis.add_patch(active_shared)
    axis.add_patch(active_ring)

    # Top-right: Magnified 27x27 Shared Region Anatomy
    anatomy_ax.set_facecolor('#120B10')
    anatomy_ax.set_aspect('equal')
    anatomy_ax.tick_params(colors=COLORS['muted'], labelsize=7)
    for spine in anatomy_ax.spines.values():
        spine.set_color(COLORS['grid'])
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
    anatomy_sep_x = Rectangle((0, 0), 4, 27, facecolor='#090B12', alpha=0.48, zorder=3)
    anatomy_sep_z = Rectangle((0, 0), 23, 4, facecolor='#090B12', alpha=0.48, zorder=3)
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
    anatomy_ax.set_xlabel('Nether chunk X (27x27 region)', fontsize=7.6)
    anatomy_ax.set_ylabel('Chunk Z', fontsize=7.6)
    anatomy_title = anatomy_ax.set_title('ACTIVE 27x27 REGION', fontsize=9.0, fontweight='bold', pad=5)
    anatomy_badge = anatomy_ax.text(
        0.03, 0.96, '', transform=anatomy_ax.transAxes, ha='left', va='top',
        color=COLORS['text'], fontsize=7.1, family='monospace', fontweight='bold',
        bbox=dict(
            boxstyle='round,pad=0.28', facecolor=COLORS['background'],
            edgecolor='#FDE68A', linewidth=0.9, alpha=0.92,
        ),
        zorder=12,
    )

    # Middle-right: Live nextInt(5) Dice-Roll Bar
    roll_ax.set_xlim(0, 5)
    roll_ax.set_ylim(0, 1.55)
    roll_ax.axis('off')
    roll_ax.text(
        0.0, 1.48, 'SHARED REGION ROLL:  random.nextInt(5)',
        color=COLORS['text'], fontsize=8.0, fontweight='bold', va='top',
    )
    roll_boxes = []
    for slot in range(5):
        is_fort = slot < 2
        base_col = '#FF4D6D' if is_fort else '#FBBF24'
        box = Rectangle(
            (slot + 0.06, 0.48), 0.88, 0.62,
            facecolor=base_col, edgecolor='#090B12',
            linewidth=1.0, alpha=0.26, zorder=2,
        )
        roll_ax.add_patch(box)
        roll_ax.text(
            slot + 0.50, 0.84, str(slot), ha='center', va='center',
            color=COLORS['text'], fontsize=9.5, fontweight='bold', zorder=3,
        )
        roll_ax.text(
            slot + 0.50, 0.60, 'FORT' if is_fort else 'BAST',
            ha='center', va='center', color=COLORS['text'],
            fontsize=6.2, fontweight='bold', zorder=3,
        )
        roll_boxes.append((box, base_col))
    roll_summary = roll_ax.text(
        0.0, 0.14, '', color=COLORS['muted'], fontsize=6.5,
        family='monospace', va='center',
    )

    _draw_legend(legend_ax)
    figure.suptitle(
        'NETHER STRUCTURE GENERATION  |  SHARED 27x27 ROLL & 25x25 PORTALS',
        color=COLORS['text'], fontsize=15.0, fontweight='black', y=0.965,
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
            p_color, status_text = '#FF4D6D', 'FORTRESS (VIABLE 5/5)'
        elif item['viable']:
            p_color, status_text = '#FBBF24', 'BASTION (VIABLE)'
        else:
            p_color, status_text = '#FB7185', 'BASTION REJECTED (BASALT)'
        anatomy_point.set_facecolor(p_color)
        anatomy_title.set_text(
            f"REGION ({item['region_x']}, {item['region_z']})  |  ROLL = {item['type_roll']}"
        )
        anatomy_badge.set_text(
            f"offset=({item['offset_x']},{item['offset_z']}) in 23x23  chunk=({cx},{cz})\n"
            f"biome={item['biome']}  ->  {status_text}"
        )
        anatomy_badge.get_bbox_patch().set_edgecolor(p_color)

        for slot, (box, _) in enumerate(roll_boxes):
            is_active = slot == item['type_roll']
            box.set_alpha(0.96 if is_active else 0.22)
            box.set_edgecolor('#F8FAFC' if is_active else '#090B12')
            box.set_linewidth(2.0 if is_active else 0.8)

        n_fort = len(fort_pts)
        n_bast = len(bast_ok_pts) + len(bast_rej_pts)
        pct_f = 100.0 * n_fort / max(shared_count, 1)
        pct_b = 100.0 * n_bast / max(shared_count, 1)
        roll_summary.set_text(
            f'Observed: {n_fort} Fort ({pct_f:.0f}%), '
            f'{n_bast} Bast ({pct_b:.0f}%, {len(bast_rej_pts)} basalt-rej) | '
            f'Theory 40/60%'
        )
        return []

    animation = FuncAnimation(
        figure, update, frames=total_frames, interval=1000 / fps, blit=False,
    )
    animation.save(save_path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(figure)
    optimize_gif(save_path, colors=160)
    return str(save_path)


def main():
    root = Path(__file__).resolve().parents[1]
    plots = root / 'Plots'
    plots.mkdir(exist_ok=True)
    create_multi_structure_animation(plots / 'multi_structure_generation.gif')


if __name__ == '__main__':
    main()
