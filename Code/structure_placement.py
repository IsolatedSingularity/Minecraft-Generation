"""Java 1.16.1 Overworld structure placement animation.

Renders a legible regional view (8x8 village regions = 4,096 x 4,096 blocks)
over smooth hillshaded Java 1.16.1 biomes, showing exact candidate-stage
placement (uniform default vs. triangular monuments/mansions), Cubiomes
biome-viability gating, and a live magnified active-region anatomy panel.
"""

from pathlib import Path
import math

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
import numpy as np

from core.cubiomes_bridge import cubiomes_available, query_cubiomes_structures
from core.minecraft_visuals import (
    OVERWORLD_BIOMES,
    biome_texture_swatch,
    cartographic_terrain_rgba,
    minecraft_biome_grid,
    overworld_surface_sample,
)
from core.rendering import optimize_gif
from core.structures import (
    OVERWORLD_STRUCTURES,
    candidate_in_region,
    pillager_outpost_source_gate,
    structure_biome_compatible,
)
from core.style import COLORS, apply_style


apply_style()

# Consistent 1:1 map-and-legend marker styles for all 11 Overworld structure families.
STRUCTURE_STYLES = {
    'village':          ('o', '#FACC15', 'Village (32/8 U)', 76),
    'desert_pyramid':   ('^', '#FB923C', 'Desert pyramid (32/8 U)', 72),
    'jungle_pyramid':   ('v', '#4ADE80', 'Jungle pyramid (32/8 U)', 72),
    'swamp_hut':        ('s', '#A3E635', 'Swamp hut (32/8 U)', 64),
    'pillager_outpost': ('P', '#F43F5E', 'Pillager outpost (32/8 U)', 76),
    'igloo':            ('h', '#E2E8F0', 'Igloo (32/8 U)', 70),
    'woodland_mansion': ('D', '#C084FC', 'Woodland mansion (80/20 T)', 88),
    'ocean_monument':   ('X', '#22D3EE', 'Ocean monument (32/5 T)', 84),
    'shipwreck':        ('>', '#60A5FA', 'Shipwreck (24/4 U)', 58),
    'ocean_ruin':       ('<', '#38BDF8', 'Ocean ruin (20/8 U)', 54),
    'ruined_portal':    ('*', '#E879F9', 'Ruined portal (40/15 U)', 88),
}


def _biome_at_chunk(biomes, chunk_x, chunk_z, minimum, maximum):
    scale = (biomes.shape[0] - 1) / float(maximum - minimum)
    column = int(np.clip(round((chunk_x - minimum) * scale), 0, biomes.shape[1] - 1))
    row = int(np.clip(round((chunk_z - minimum) * scale), 0, biomes.shape[0] - 1))
    return str(biomes[row, column])


def _regions_covering(minimum, maximum, spacing):
    first = math.floor(minimum / spacing) - 1
    last = math.floor(maximum / spacing) + 1
    values = [
        (region_x, region_z)
        for region_x in range(first, last + 1)
        for region_z in range(first, last + 1)
    ]
    return sorted(values, key=lambda item: (
        max(abs(item[0]), abs(item[1])),
        math.atan2(item[1], item[0]),
    ))


def _cubiomes_viability_lookup(seed, minimum_chunk, maximum_chunk):
    if not cubiomes_available():
        return None
    try:
        names = [cfg.name for cfg in OVERWORLD_STRUCTURES]
        hits = query_cubiomes_structures(
            seed=int(seed),
            dimension='overworld',
            structure_names=names,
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


def overworld_structure_candidates(
    seed=42, region_radius=4, resolution=385, max_per_structure=None,
):
    """Return exact Java 1.16.1 candidate starts with biome-viability metadata.

    ``region_radius`` defines the map half-width in 32-chunk units (default 4
    gives an 8x8 village-region span = 4,096 x 4,096 blocks). Each structure
    uses its exact Java 1.16.1 spacing, separation, salt, and uniform vs.
    triangular offset rule.
    """
    half_width = int(region_radius) * 32
    minimum = -half_width
    maximum = half_width
    biomes = minecraft_biome_grid(
        seed, resolution=resolution,
        x_extent=(minimum, maximum), z_extent=(minimum, maximum),
        coordinate_scale=16.0, showcase=False,
    )
    viability_map = _cubiomes_viability_lookup(seed, minimum, maximum)

    accepted = []
    for config in OVERWORLD_STRUCTURES:
        compatible = []
        for region_x, region_z in _regions_covering(
            minimum, maximum, config.spacing,
        ):
            item = candidate_in_region(seed, region_x, region_z, config)
            if not (
                minimum <= item['chunk_x'] <= maximum
                and minimum <= item['chunk_z'] <= maximum
            ):
                continue
            biome = _biome_at_chunk(
                biomes, item['chunk_x'], item['chunk_z'], minimum, maximum,
            )
            if (
                config.name == 'pillager_outpost'
                and not pillager_outpost_source_gate(
                    seed, item['chunk_x'], item['chunk_z'],
                )
            ):
                continue
            context_match = structure_biome_compatible(config.name, biome)
            if viability_map is not None:
                viable = viability_map.get(
                    (config.name, int(item['chunk_x']), int(item['chunk_z'])),
                    context_match,
                )
            else:
                viable = context_match
            item['biome'] = biome
            item['biome_context_match'] = context_match
            item['viable'] = bool(viable)
            item['spacing'] = config.spacing
            item['separation'] = config.separation
            item['uniform'] = config.uniform
            compatible.append(item)
        compatible.sort(key=lambda item: (
            math.hypot(item['chunk_x'], item['chunk_z']),
            math.atan2(item['chunk_z'], item['chunk_x']),
        ))
        if max_per_structure is not None:
            compatible = compatible[:int(max_per_structure)]
        accepted.extend(compatible)
    accepted.sort(key=lambda item: (
        math.hypot(item['chunk_x'], item['chunk_z']), item['name'],
    ))
    return accepted, biomes, (minimum, maximum)


def _draw_legend(axis, present_biomes):
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis('off')

    axis.text(
        0.0, 0.99, 'OVERWORLD STRUCTURES  (U = UNIFORM, T = TRIANGULAR)',
        color=COLORS['text'], fontsize=7.9, fontweight='bold', va='top',
    )
    axis.text(
        0.0, 0.925, 'Solid marker = biome-viable   |   Faint x = candidate rejected by biome',
        color=COLORS['muted'], fontsize=6.5, va='top',
    )
    names = [cfg.name for cfg in OVERWORLD_STRUCTURES]
    for index, name in enumerate(names):
        col = index // 6
        row = index % 6
        x = 0.03 + 0.51 * col
        y = 0.845 - row * 0.072
        marker, color, label, _ = STRUCTURE_STYLES[name]
        axis.scatter(
            [x], [y], s=42, marker=marker, c=color,
            edgecolors='#090B12', linewidths=0.55, zorder=5,
        )
        axis.text(
            x + 0.042, y, label, color=COLORS['text'],
            fontsize=6.5, va='center', ha='left',
        )

    axis.text(
        0.0, 0.385, 'BIOMES PRESENT IN THIS CROP',
        color=COLORS['text'], fontsize=7.9, fontweight='bold', va='top',
    )
    shown_biomes = [
        key for key in OVERWORLD_BIOMES if key in present_biomes
    ][:10]
    for index, key in enumerate(shown_biomes):
        col = index // 5
        row = index % 5
        x = 0.0 + 0.51 * col
        y = 0.315 - row * 0.064
        axis.imshow(
            biome_texture_swatch(key, 18, cartographic=True),
            extent=(x, x + 0.065, y - 0.020, y + 0.020),
            origin='lower', interpolation='nearest', aspect='auto', zorder=3,
        )
        axis.add_patch(Rectangle(
            (x, y - 0.020), 0.065, 0.040,
            facecolor='none', edgecolor=COLORS['grid'], linewidth=0.5, zorder=4,
        ))
        axis.text(
            x + 0.082, y, OVERWORLD_BIOMES[key].label,
            color=COLORS['muted'], fontsize=6.4, va='center', ha='left',
        )


def create_structure_placement_animation(
    save_path, seed=42, region_radius=4, fps=8, duration=12,
):
    candidates, biome_families, (minimum, maximum) = overworld_structure_candidates(
        seed=seed, region_radius=region_radius, resolution=512,
    )
    # Sample terrain with a 40-chunk safety margin so the magnified Active Region
    # Anatomy panel stays full-bleed even when scanning edge regions.
    margin = 40
    t_min, t_max = minimum - margin, maximum + margin
    biome_ids, heights = overworld_surface_sample(
        seed, resolution=576,
        x_extent=(t_min, t_max), z_extent=(t_min, t_max),
        coordinate_scale=16.0,
    )
    terrain_rgba = cartographic_terrain_rgba(
        biome_ids, heights=heights, dimension='overworld', relief_strength=1.0,
    )
    present_biomes = set(np.unique(biome_families))
    total_frames = int(fps * duration)
    span_blocks = (maximum - minimum) * 16

    figure = plt.figure(figsize=(12.8, 7.6), facecolor=COLORS['background'])
    grid = figure.add_gridspec(
        2, 2,
        width_ratios=[1.48, 1.0],
        height_ratios=[1.08, 0.92],
        left=0.055, right=0.98, top=0.89, bottom=0.075,
        wspace=0.14, hspace=0.22,
    )
    axis = figure.add_subplot(grid[:, 0])
    anatomy_ax = figure.add_subplot(grid[0, 1])
    legend_ax = figure.add_subplot(grid[1, 1])

    axis.set_xlim(minimum, maximum)
    axis.set_ylim(minimum, maximum)
    axis.set_aspect('equal')
    axis.set_xlabel('Chunk X (1 chunk = 16 blocks)')
    axis.set_ylabel('Chunk Z')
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
    # Crisp 32x32 village-scale region grid
    for coord in range(math.floor(minimum / 32) * 32, maximum + 1, 32):
        lw = 0.95 if coord == 0 else 0.60
        alpha = 0.55 if coord == 0 else 0.30
        axis.axvline(coord, color='#F8FAFC', linewidth=lw, alpha=alpha, zorder=2)
        axis.axhline(coord, color='#F8FAFC', linewidth=lw, alpha=alpha, zorder=2)
    axis.scatter([0], [0], marker='+', s=95, c=COLORS['text'], linewidths=1.3, zorder=10)

    viable_collections = {}
    rejected_collections = {}
    for config in OVERWORLD_STRUCTURES:
        marker, color, _, size = STRUCTURE_STYLES[config.name]
        viable_collections[config.name] = axis.scatter(
            [], [], s=size, marker=marker, c=color,
            edgecolors='#090B12', linewidths=0.85, alpha=0.97, zorder=8,
        )
        rejected_collections[config.name] = axis.scatter(
            [], [], s=18, marker='x', c=color,
            linewidths=0.70, alpha=0.40, zorder=5,
        )

    current_region = Rectangle(
        (0, 0), 32, 32, fill=False,
        edgecolor=COLORS['cyan'], linewidth=2.0, alpha=0.0, zorder=11,
    )
    current_window = Rectangle(
        (0, 0), 24, 24, facecolor=COLORS['cyan'],
        edgecolor=COLORS['cyan'], linewidth=1.1, linestyle='--',
        alpha=0.0, zorder=4,
    )
    active_ring = Circle(
        (0, 0), 5.5, fill=False, edgecolor=COLORS['text'],
        linewidth=1.5, alpha=0.0, zorder=12,
    )
    axis.add_patch(current_window)
    axis.add_patch(current_region)
    axis.add_patch(active_ring)

    # Top-right: Magnified Active Region Anatomy
    anatomy_ax.set_facecolor(COLORS['panel'])
    anatomy_ax.set_aspect('equal')
    anatomy_ax.tick_params(colors=COLORS['muted'], labelsize=7)
    for spine in anatomy_ax.spines.values():
        spine.set_color(COLORS['grid'])
    anatomy_bg = anatomy_ax.imshow(
        terrain_rgba, extent=(t_min, t_max, t_min, t_max),
        origin='lower', interpolation='bilinear', zorder=0,
    )
    anatomy_region = Rectangle(
        (0, 0), 32, 32, fill=False, edgecolor=COLORS['cyan'],
        linewidth=1.9, zorder=5,
    )
    anatomy_window = Rectangle(
        (0, 0), 24, 24, facecolor=COLORS['cyan'], edgecolor=COLORS['cyan'],
        linewidth=1.2, linestyle='--', alpha=0.18, zorder=4,
    )
    anatomy_sep_x = Rectangle(
        (0, 0), 8, 32, facecolor='#090B12', edgecolor='none', alpha=0.42, zorder=3,
    )
    anatomy_sep_z = Rectangle(
        (0, 0), 24, 8, facecolor='#090B12', edgecolor='none', alpha=0.42, zorder=3,
    )
    anatomy_cross_v = anatomy_ax.axvline(0, color=COLORS['gold'], linewidth=0.9, linestyle=':', alpha=0.85, zorder=6)
    anatomy_cross_h = anatomy_ax.axhline(0, color=COLORS['gold'], linewidth=0.9, linestyle=':', alpha=0.85, zorder=6)
    anatomy_point = anatomy_ax.scatter(
        [], [], s=125, marker='o', c=COLORS['gold'],
        edgecolors='#090B12', linewidths=1.1, zorder=9,
    )
    anatomy_ax.add_patch(anatomy_sep_x)
    anatomy_ax.add_patch(anatomy_sep_z)
    anatomy_ax.add_patch(anatomy_window)
    anatomy_ax.add_patch(anatomy_region)
    anatomy_ax.set_xlabel('Chunk X (magnified region)', fontsize=7.8)
    anatomy_ax.set_ylabel('Chunk Z', fontsize=7.8)
    anatomy_title = anatomy_ax.set_title('ACTIVE REGION ANATOMY', fontsize=9.2, fontweight='bold', pad=6)
    anatomy_badge = anatomy_ax.text(
        0.03, 0.96, '', transform=anatomy_ax.transAxes, ha='left', va='top',
        color=COLORS['text'], fontsize=7.3, family='monospace', fontweight='bold',
        bbox=dict(
            boxstyle='round,pad=0.30', facecolor=COLORS['background'],
            edgecolor=COLORS['cyan'], linewidth=0.9, alpha=0.93,
        ),
        zorder=12,
    )
    anatomy_counter = anatomy_ax.text(
        0.97, 0.04, '', transform=anatomy_ax.transAxes, ha='right', va='bottom',
        color=COLORS['text'], fontsize=7.2, family='monospace',
        bbox=dict(
            boxstyle='round,pad=0.26', facecolor=COLORS['background'],
            edgecolor=COLORS['grid'], alpha=0.90,
        ),
        zorder=12,
    )

    _draw_legend(legend_ax, present_biomes)
    figure.suptitle(
        'OVERWORLD STRUCTURE PLACEMENT  |  JAVA 1.16.1 CANDIDATES & BIOME GATES',
        color=COLORS['text'], fontsize=15.0, fontweight='black', y=0.965,
    )

    # Prefer showing an interior viable village/monument in the final hold frames
    hold_frames = max(1, int(fps * 1.6))
    scan_frames = max(2, total_frames - hold_frames)
    interior_viable = [
        item for item in candidates
        if item['viable']
        and item['name'] in ('village', 'ocean_monument', 'pillager_outpost', 'igloo', 'swamp_hut')
        and abs(item['chunk_x']) < (maximum - 32)
        and abs(item['chunk_z']) < (maximum - 32)
    ]
    viable_list = interior_viable or [c for c in candidates if c['viable']]
    final_focus = viable_list[-1] if viable_list else candidates[-1]

    def update(frame_index):
        if frame_index >= scan_frames:
            shown = len(candidates)
            item = final_focus
        else:
            progress = frame_index / max(scan_frames - 1, 1)
            shown = min(len(candidates), max(1, round(progress * len(candidates))))
            item = candidates[shown - 1]
            # Snap focus to a nearby viable structure when available so viewers see rich passes & rejects
            if frame_index % 2 == 0:
                window_slice = candidates[max(0, shown - 8):shown]
                viable_recent = [c for c in window_slice if c['viable']]
                if viable_recent:
                    item = viable_recent[-1]

        visible = candidates[:shown]
        viable_count = 0
        for config in OVERWORLD_STRUCTURES:
            v_pts = [
                (e['chunk_x'], e['chunk_z'])
                for e in visible if e['name'] == config.name and e['viable']
            ]
            r_pts = [
                (e['chunk_x'], e['chunk_z'])
                for e in visible if e['name'] == config.name and not e['viable']
            ]
            viable_count += len(v_pts)
            viable_collections[config.name].set_offsets(
                np.asarray(v_pts, dtype=float) if v_pts else np.empty((0, 2))
            )
            rejected_collections[config.name].set_offsets(
                np.asarray(r_pts, dtype=float) if r_pts else np.empty((0, 2))
            )

        spacing = item['spacing']
        window = item['window']
        sep = item['separation']
        rx0 = item['region_x'] * spacing
        rz0 = item['region_z'] * spacing
        cx, cz = item['chunk_x'], item['chunk_z']
        marker, color, _, _ = STRUCTURE_STYLES[item['name']]

        current_region.set_xy((rx0, rz0))
        current_region.set_width(spacing)
        current_region.set_height(spacing)
        current_region.set_alpha(0.95)
        current_window.set_xy((rx0, rz0))
        current_window.set_width(window)
        current_window.set_height(window)
        current_window.set_alpha(0.20)
        active_ring.center = (cx, cz)
        active_ring.set_alpha(0.95)

        pad = max(4, spacing * 0.14)
        anatomy_ax.set_xlim(rx0 - pad, rx0 + spacing + pad)
        anatomy_ax.set_ylim(rz0 - pad, rz0 + spacing + pad)
        anatomy_region.set_xy((rx0, rz0))
        anatomy_region.set_width(spacing)
        anatomy_region.set_height(spacing)
        anatomy_window.set_xy((rx0, rz0))
        anatomy_window.set_width(window)
        anatomy_window.set_height(window)
        anatomy_sep_x.set_xy((rx0 + window, rz0))
        anatomy_sep_x.set_width(sep)
        anatomy_sep_x.set_height(spacing)
        anatomy_sep_z.set_xy((rx0, rz0 + window))
        anatomy_sep_z.set_width(window)
        anatomy_sep_z.set_height(sep)
        anatomy_cross_v.set_xdata([cx, cx])
        anatomy_cross_h.set_ydata([cz, cz])
        anatomy_point.set_offsets([[cx, cz]])
        anatomy_point.set_facecolor(color if item['viable'] else '#FB7185')
        anatomy_point.set_edgecolor('#F8FAFC' if item['viable'] else '#090B12')

        spread = 'UNIFORM nextInt' if item['uniform'] else 'TRIANGULAR avg'
        gate_status = 'VIABLE START' if item['viable'] else 'BIOME REJECTED'
        anatomy_title.set_text(
            f"{item['name'].replace('_', ' ').upper()}  |  REGION ({item['region_x']}, {item['region_z']})"
        )
        anatomy_badge.set_text(
            f'{spread}({window})  offset=({item["offset_x"]},{item["offset_z"]})\n'
            f'chunk=({cx},{cz})  biome={item["biome"]}\n'
            f'gate: {gate_status}'
        )
        anatomy_badge.get_bbox_patch().set_edgecolor(
            COLORS['green'] if item['viable'] else COLORS['coral']
        )
        anatomy_counter.set_text(f'Viable: {viable_count:3d} / {shown:3d} scanned')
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
    create_structure_placement_animation(plots / 'structure_placement.gif')


if __name__ == '__main__':
    main()
