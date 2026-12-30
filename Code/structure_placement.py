"""Java 1.16.1 Overworld structure placement animation (Slate Card design).

Decluttered two-card visualization (zero baked-in legend; paired with
``Plots/legend_overworld_structures.svg`` in README.md):
  - Left card : 8x8 village-region map (4,096 x 4,096 blocks) over smooth
                hillshaded Java 1.16.1 biomes with viable vs. rejected gating.
  - Right card: Magnified full-bleed active region anatomy showing candidate
                window, separation gap, rolled offset, and gate status.
"""

from pathlib import Path
import math

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle
import numpy as np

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


apply_design_system()

# Exact 1:1 marker styles matching Plots/legend_overworld_structures.svg
STRUCTURE_STYLES = {
    'village':          ('o', '#FACC15', 'Village', 78),
    'desert_pyramid':   ('^', '#FB923C', 'Desert pyramid', 74),
    'jungle_pyramid':   ('v', '#4ADE80', 'Jungle pyramid', 74),
    'swamp_hut':        ('s', '#A3E635', 'Swamp hut', 66),
    'pillager_outpost': ('P', '#F43F5E', 'Pillager outpost', 78),
    'igloo':            ('h', '#E2E8F0', 'Igloo', 72),
    'woodland_mansion': ('D', '#C084FC', 'Woodland mansion', 90),
    'ocean_monument':   ('X', '#22D3EE', 'Ocean monument', 86),
    'shipwreck':        ('>', '#60A5FA', 'Shipwreck', 60),
    'ocean_ruin':       ('<', '#38BDF8', 'Ocean ruin', 56),
    'ruined_portal':    ('*', '#E879F9', 'Ruined portal', 90),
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
    """Return exact Java 1.16.1 candidate starts with biome-viability metadata."""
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


def create_structure_placement_animation(
    save_path, seed=42, region_radius=4, fps=8, duration=12,
):
    candidates, _, (minimum, maximum) = overworld_structure_candidates(
        seed=seed, region_radius=region_radius, resolution=512,
    )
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
    total_frames = int(fps * duration)
    span_blocks = (maximum - minimum) * 16

    fig = create_card_figure(
        figsize=(12.6, 6.8),
        eyebrow='Java 1.16.1  ·  Overworld Random-Spread Grids',
        title='Overworld Structure Placement',
        subtitle=f'Seed {seed}  ·  {span_blocks:,} x {span_blocks:,} blocks (8x8 village regions)',
    )
    left_card = add_card(
        fig, (0.030, 0.055, 0.555, 0.815),
        title='Regional Map (256 x 256 chunks)',
        accent=THEME['cyan'],
        right_label='0 / 0 viable',
    )
    right_card = add_card(
        fig, (0.606, 0.055, 0.364, 0.815),
        title='Active Region',
        accent=THEME['cyan'],
        right_label='SCANNING',
    )

    axis = fig.add_axes([0.068, 0.125, 0.488, 0.660])
    anatomy_ax = fig.add_axes([0.642, 0.240, 0.300, 0.540])

    axis.set_xlim(minimum, maximum)
    axis.set_ylim(minimum, maximum)
    axis.set_aspect('equal')
    style_map_axis(axis, show_ticks=True, tick_size=7.6)
    axis.set_xlabel('Chunk X', fontsize=8.4)
    axis.set_ylabel('Chunk Z', fontsize=8.4)
    axis.imshow(
        terrain_rgba, extent=(t_min, t_max, t_min, t_max),
        origin='lower', interpolation='bilinear', zorder=0,
    )
    for coord in range(math.floor(minimum / 32) * 32, maximum + 1, 32):
        lw = 0.90 if coord == 0 else 0.55
        alpha = 0.52 if coord == 0 else 0.28
        axis.axvline(coord, color='#F8FAFC', linewidth=lw, alpha=alpha, zorder=2)
        axis.axhline(coord, color='#F8FAFC', linewidth=lw, alpha=alpha, zorder=2)
    axis.scatter([0], [0], marker='+', s=95, c=THEME['text'], linewidths=1.3, zorder=10)

    viable_collections = {}
    rejected_collections = {}
    for config in OVERWORLD_STRUCTURES:
        marker, color, _, size = STRUCTURE_STYLES[config.name]
        viable_collections[config.name] = axis.scatter(
            [], [], s=size, marker=marker, c=color,
            edgecolors='#090C14', linewidths=0.85, alpha=0.97, zorder=8,
        )
        rejected_collections[config.name] = axis.scatter(
            [], [], s=18, marker='x', c=color,
            linewidths=0.70, alpha=0.40, zorder=5,
        )

    current_region = Rectangle(
        (0, 0), 32, 32, fill=False,
        edgecolor=THEME['cyan'], linewidth=2.0, alpha=0.0, zorder=11,
    )
    current_window = Rectangle(
        (0, 0), 24, 24, facecolor=THEME['cyan'],
        edgecolor=THEME['cyan'], linewidth=1.0, linestyle='--',
        alpha=0.0, zorder=4,
    )
    active_ring = Circle(
        (0, 0), 5.5, fill=False, edgecolor=THEME['text'],
        linewidth=1.5, alpha=0.0, zorder=12,
    )
    axis.add_patch(current_window)
    axis.add_patch(current_region)
    axis.add_patch(active_ring)

    # Magnified Active Region card (zero overlapping text over terrain!)
    anatomy_ax.set_aspect('equal')
    style_map_axis(anatomy_ax, show_ticks=True, tick_size=7.0)
    anatomy_ax.imshow(
        terrain_rgba, extent=(t_min, t_max, t_min, t_max),
        origin='lower', interpolation='bilinear', zorder=0,
    )
    anatomy_region = Rectangle(
        (0, 0), 32, 32, fill=False, edgecolor=THEME['cyan'], linewidth=1.9, zorder=5,
    )
    anatomy_window = Rectangle(
        (0, 0), 24, 24, facecolor=THEME['cyan'], edgecolor=THEME['cyan'],
        linewidth=1.15, linestyle='--', alpha=0.18, zorder=4,
    )
    anatomy_sep_x = Rectangle((0, 0), 8, 32, facecolor='#090C14', alpha=0.46, zorder=3)
    anatomy_sep_z = Rectangle((0, 0), 24, 8, facecolor='#090C14', alpha=0.46, zorder=3)
    anatomy_cross_v = anatomy_ax.axvline(0, color=THEME['amber'], linewidth=0.9, linestyle=':', alpha=0.85, zorder=6)
    anatomy_cross_h = anatomy_ax.axhline(0, color=THEME['amber'], linewidth=0.9, linestyle=':', alpha=0.85, zorder=6)
    anatomy_point = anatomy_ax.scatter(
        [], [], s=135, marker='o', c=THEME['amber'],
        edgecolors='#090C14', linewidths=1.15, zorder=9,
    )
    anatomy_ax.add_patch(anatomy_sep_x)
    anatomy_ax.add_patch(anatomy_sep_z)
    anatomy_ax.add_patch(anatomy_window)
    anatomy_ax.add_patch(anatomy_region)

    # Clean structured readout below anatomy axes inside the card
    spec_line_1 = fig.text(
        0.628, 0.160, '', color=THEME['text'], fontsize=9.3,
        family='monospace', fontweight='bold', va='center', ha='left',
    )
    spec_line_2 = fig.text(
        0.628, 0.115, '', color=THEME['muted'], fontsize=8.8,
        family='monospace', va='center', ha='left',
    )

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
            if frame_index % 2 == 0:
                recent = [c for c in candidates[max(0, shown - 8):shown] if c['viable']]
                if recent:
                    item = recent[-1]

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
        _, color, label, _ = STRUCTURE_STYLES[item['name']]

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

        pad = max(3.5, spacing * 0.12)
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
        anatomy_point.set_facecolor(color if item['viable'] else THEME['coral'])
        anatomy_point.set_edgecolor('#F8FAFC' if item['viable'] else '#090C14')

        left_card['right_label'].set_text(f'{viable_count:3d} / {shown:3d} viable')
        right_card['title'].set_text(f"{label}  ·  R({item['region_x']}, {item['region_z']})")
        right_card['right_label'].set_text('VIABLE' if item['viable'] else 'REJECTED')
        right_card['right_label'].set_color(THEME['green'] if item['viable'] else THEME['coral'])

        spread = 'UNIFORM' if item['uniform'] else 'TRIANGULAR'
        spec_line_1.set_text(
            f'{spread} ({window}x{window})   offset ({item["offset_x"]}, {item["offset_z"]})'
        )
        spec_line_2.set_text(
            f'chunk ({cx}, {cz})   biome: {item["biome"]}'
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
    create_structure_placement_animation(plots / 'structure_placement.gif')


if __name__ == '__main__':
    main()
