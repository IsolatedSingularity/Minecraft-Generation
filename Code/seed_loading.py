"""Java 1.16.1 chunk-status preparation animations for Overworld, Nether, and End.

Renders decluttered Slate Card visualizations (zero legends baked inside the
GIFs; paired with ``Plots/legend_spawn_statuses.svg`` in README.md):
  - ``Plots/seed_loading.gif``        : Full-width Overworld 21x21 spawn region
  - ``Plots/seed_loading_nether.gif`` : Compact Nether 21x21 chunk preparation
  - ``Plots/seed_loading_end.gif``    : Compact End central-arena chunk preparation
"""

from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from core.design_system import (
    CHUNK_STATUS_COLORS,
    CHUNK_STATUS_SHORT,
    THEME,
    add_card,
    apply_design_system,
    create_card_figure,
    style_map_axis,
)
from core.end_generation import (
    central_island_projection,
    gateway_positions,
    spike_layout,
)
from core.minecraft_visuals import (
    WATER_BIOME_IDS,
    cartographic_terrain_rgba,
    nether_surface_sample,
    overworld_surface_sample,
)
from core.rendering import optimize_gif


apply_design_system()

DEFAULT_SPAWN_SEED = 314159
DEFAULT_NETHER_SPAWN_SEED = 42
DEFAULT_END_SPAWN_SEED = 42

STATUS_NAMES = [
    'EMPTY', 'STRUCTURE_STARTS', 'STRUCTURE_REFS', 'BIOMES', 'NOISE',
    'SURFACE', 'CARVERS', 'LIQUID_CARVERS', 'FEATURES', 'LIGHT',
    'SPAWN', 'HEIGHTMAPS', 'FULL',
]
STATUS_SHORT = list(CHUNK_STATUS_SHORT)
VANILLA_STATUS_COLORS = list(CHUNK_STATUS_COLORS)
STATUS_COLORS = list(CHUNK_STATUS_COLORS)

DEPENDENCY_STATUS_BY_DISTANCE = {
    1: 8,   # FEATURES
    2: 7,   # LIQUID_CARVERS
    **{distance: 1 for distance in range(3, 11)},  # STRUCTURE_STARTS
}
FULL_STATUS = len(STATUS_NAMES) - 1
SPAWN_RADIUS = 10
TRACKER_RADIUS = 22

_TREE_BIOME_IDS = frozenset({
    4, 5, 6, 18, 19, 21, 22, 23, 27, 28, 29, 30, 31, 32, 33, 34,
    132, 133, 134, 149, 151, 155, 156, 157, 158, 160, 161, 168, 169,
})


def _distance_grid(radius):
    return np.fromfunction(
        lambda row, column: np.maximum(
            np.abs(row - radius), np.abs(column - radius),
        ),
        (2 * radius + 1, 2 * radius + 1), dtype=float,
    )


def _animation_progress(frame_index, fps, duration, full_hold):
    total_frames = int(round(float(fps) * float(duration)))
    hold_frames = int(round(float(fps) * float(full_hold)))
    generation_frames = total_frames - hold_frames
    if generation_frames < 2:
        raise ValueError('duration must leave at least two generation frames')
    return (
        1.0 if int(frame_index) >= generation_frames
        else int(frame_index) / max(generation_frames - 1, 1)
    )


@lru_cache(maxsize=16)
def _async_schedule_grid(
    tracker_radius=TRACKER_RADIUS, spawn_radius=SPAWN_RADIUS, schedule_seed=1161042,
):
    """Build deterministic async completion timestamps obeying 1.16.1 dependencies."""
    size = 2 * tracker_radius + 1
    distances = _distance_grid(tracker_radius)
    dependency_distance = distances - spawn_radius

    target = np.zeros((size, size), dtype=int)
    target[distances <= spawn_radius] = FULL_STATUS
    for dist, status in DEPENDENCY_STATUS_BY_DISTANCE.items():
        target[dependency_distance == dist] = status

    rng = np.random.default_rng(int(schedule_seed))
    rows, cols = np.indices((size, size), dtype=float)
    dy = rows - tracker_radius
    dx = cols - tracker_radius
    euclid = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx)
    angular_wave = (
        0.75 * np.sin(3.0 * angle + 0.35 * euclid)
        + 0.55 * np.cos(2.0 * angle - 0.25 * euclid)
    )
    chunk_jitter = rng.uniform(-0.85, 0.95, size=(size, size))
    center_priority = euclid * 0.92 + np.where(distances <= 1, 0.0, angular_wave + chunk_jitter)
    center_priority[tracker_radius, tracker_radius] = -0.5

    stage_time = np.full((FULL_STATUS + 1, size, size), np.inf, dtype=float)
    stage_time[0] = 0.0
    step_cost = rng.uniform(0.65, 1.35, size=(FULL_STATUS + 1, size, size))
    base_start = np.maximum(0.0, center_priority - float(np.min(center_priority)))

    for status in range(1, FULL_STATUS + 1):
        eligible = target >= status
        if status == 1:
            t = base_start + step_cost[status] * 0.45
        else:
            prev_self = stage_time[status - 1]
            if status in (6, 7, 8, 9, 12):
                req_stage = 1 if status <= 7 else (status - 2)
                padded = np.pad(stage_time[req_stage], 1, mode='edge')
                neigh_ready = np.zeros((size, size), dtype=float)
                for dr in range(3):
                    for dc in range(3):
                        neigh_ready = np.maximum(
                            neigh_ready, padded[dr:dr + size, dc:dc + size],
                        )
                t = np.maximum(
                    prev_self,
                    np.where(np.isfinite(neigh_ready), neigh_ready, prev_self),
                ) + step_cost[status]
            else:
                t = prev_self + step_cost[status] * 0.85
        stage_time[status] = np.where(eligible, t, np.inf)

    active_times = stage_time[1:][np.isfinite(stage_time[1:])]
    max_time = float(np.max(active_times))
    stage_time[1:] = np.where(np.isfinite(stage_time[1:]), stage_time[1:] / max_time, np.inf)
    return target, stage_time


def loading_tracker_snapshot(
    frame_index, fps=10, duration=6, full_hold=1,
    spawn_radius=SPAWN_RADIUS, tracker_radius=TRACKER_RADIUS,
    schedule_seed=1161042,
):
    """Return the 45x45 spawn region plus lower-status dependency shells."""
    progress = _animation_progress(frame_index, fps, duration, full_hold)
    target, stage_time = _async_schedule_grid(tracker_radius, spawn_radius, schedule_seed)
    hidden = target == 0

    if progress <= 0.0:
        stages = np.zeros_like(target)
    elif progress >= 1.0:
        stages = target.copy()
    else:
        reached = stage_time[1:] <= (progress + 1e-9)
        stages = np.sum(reached, axis=0).astype(int)
        stages = np.minimum(stages, target)
    return stages, hidden


def chunk_status_snapshot(
    frame_index, fps=10, duration=6, full_hold=1, radius=10,
    schedule_seed=1161042,
):
    """Return the 21x21 spawn region chunk statuses extracted from the async schedule."""
    tracker_stages, _ = loading_tracker_snapshot(
        frame_index, fps=fps, duration=duration, full_hold=full_hold,
        spawn_radius=radius, tracker_radius=TRACKER_RADIUS,
        schedule_seed=schedule_seed,
    )
    offset = TRACKER_RADIUS - radius
    stages = tracker_stages[offset:offset + 2 * radius + 1, offset:offset + 2 * radius + 1]
    hidden = np.zeros(stages.shape, dtype=bool)
    return stages, np.ones(stages.shape, dtype=float), hidden


def _precompute_overworld_layers(biome_ids, heights, seed):
    h, w = biome_ids.shape
    rng = np.random.default_rng(abs(int(seed)) % (2 ** 32))

    flat_biomes = cartographic_terrain_rgba(
        biome_ids, heights=None, dimension='overworld', flat=True, shoreline_accent=False,
    )[..., :3]

    smooth_h = gaussian_filter(np.asarray(heights, dtype=float), sigma=0.8)
    gx = sobel(smooth_h, axis=1) / 8.0
    gz = sobel(smooth_h, axis=0) / 8.0
    norm_h = np.clip((smooth_h - 46.0) / 56.0, 0.0, 1.0)
    slope = np.clip((-0.65 * gx + 0.65 * gz) * 0.055, -0.25, 0.25)
    noise_val = np.clip(0.18 + 0.68 * norm_h + slope, 0.08, 0.96)
    noise_rgb = np.stack([noise_val * 0.80, noise_val * 0.88, noise_val * 1.00], axis=-1)

    surface_rgb = cartographic_terrain_rgba(
        biome_ids, heights=heights, dimension='overworld',
        relief_strength=0.55, shoreline_accent=False,
    )[..., :3] * 0.86

    carved_rgb = cartographic_terrain_rgba(
        biome_ids, heights=heights, dimension='overworld',
        relief_strength=0.72, shoreline_accent=True,
    )[..., :3] * 0.90

    features_rgb = carved_rgb.copy()
    is_wooded = np.isin(biome_ids, list(_TREE_BIOME_IDS))
    is_water = np.isin(biome_ids, list(WATER_BIOME_IDS))
    canopy_dots = (rng.random((h, w)) < 0.22) & is_wooded
    canopy_shade = (rng.random((h, w)) < 0.14) & is_wooded
    features_rgb[canopy_dots] = np.clip(features_rgb[canopy_dots] * 0.72, 0.0, 1.0)
    features_rgb[canopy_shade] = np.clip(features_rgb[canopy_shade] * 1.14 + 0.02, 0.0, 1.0)
    meadow = (~is_wooded) & (~is_water) & (rng.random((h, w)) < 0.06)
    features_rgb[meadow] = np.clip(features_rgb[meadow] * 1.08, 0.0, 1.0)

    lit_rgb = cartographic_terrain_rgba(
        biome_ids, heights=heights, dimension='overworld',
        relief_strength=1.18, shoreline_accent=True,
    )[..., :3]
    lit_rgb[canopy_dots] = np.clip(lit_rgb[canopy_dots] * 0.74, 0.0, 1.0)
    lit_rgb[canopy_shade] = np.clip(lit_rgb[canopy_shade] * 1.15 + 0.02, 0.0, 1.0)
    lit_rgb[meadow] = np.clip(lit_rgb[meadow] * 1.07, 0.0, 1.0)

    return {
        'biomes': flat_biomes,
        'noise': noise_rgb,
        'surface': surface_rgb,
        'carved': carved_rgb,
        'features': features_rgb,
        'lit': lit_rgb,
    }


def _precompute_nether_layers(biome_ids, heights, lava, seed):
    h, w = biome_ids.shape
    rng = np.random.default_rng((abs(int(seed)) + 17) % (2 ** 32))

    flat_biomes = cartographic_terrain_rgba(
        biome_ids, heights=None, dimension='nether', lava=None, flat=True,
    )[..., :3]

    smooth_h = gaussian_filter(np.asarray(heights, dtype=float), sigma=0.8)
    gx = sobel(smooth_h, axis=1) / 8.0
    gz = sobel(smooth_h, axis=0) / 8.0
    norm_h = np.clip((smooth_h - 31.0) / 55.0, 0.0, 1.0)
    slope = np.clip((-0.6 * gx + 0.6 * gz) * 0.04, -0.22, 0.22)
    nv = np.clip(0.16 + 0.66 * norm_h + slope, 0.08, 0.94)
    noise_rgb = np.stack([nv * 0.96, nv * 0.78, nv * 0.80], axis=-1)

    surface_rgb = cartographic_terrain_rgba(
        biome_ids, heights=heights, dimension='nether', lava=None, relief_strength=0.72,
    )[..., :3] * 0.88

    # Liquid carvers bring in the glowing Y=31 lava sea!
    carved_rgb = cartographic_terrain_rgba(
        biome_ids, heights=heights, dimension='nether', lava=lava, relief_strength=0.85,
    )[..., :3] * 0.92

    # Features add warped/crimson fungus & basalt-pillar texture flecks on land
    features_rgb = carved_rgb.copy()
    land = ~np.asarray(lava, dtype=bool)
    fungi_biome = np.isin(biome_ids, [171, 172]) & land
    dots = (rng.random((h, w)) < 0.18) & fungi_biome
    features_rgb[dots] = np.clip(features_rgb[dots] * 1.24 + 0.04, 0.0, 1.0)

    lit_rgb = cartographic_terrain_rgba(
        biome_ids, heights=heights, dimension='nether', lava=lava, relief_strength=1.18,
    )[..., :3]
    lit_rgb[dots] = np.clip(lit_rgb[dots] * 1.22 + 0.04, 0.0, 1.0)

    return {
        'biomes': flat_biomes,
        'noise': noise_rgb,
        'surface': surface_rgb,
        'carved': carved_rgb,
        'features': features_rgb,
        'lit': lit_rgb,
    }


def _precompute_end_layers(seed, resolution=252):
    """Build stage layers for the 21x21 central End island (spikes appear at FEATURES)."""
    coords, _, proj = central_island_projection(seed, extent_blocks=168.0, resolution=resolution)
    gx_grid, gz_grid = np.meshgrid(coords, coords)
    island_mask = ~np.ma.getmaskarray(proj)
    elev = np.asarray(proj.filled(0.0), dtype=float)
    void_rgb = np.asarray(to_rgb('#070A12'))

    # Stage 3: BIOMES (the_end central island vs outer void)
    biomes_rgb = np.broadcast_to(void_rgb, (resolution, resolution, 3)).copy()
    biomes_rgb[island_mask] = to_rgb('#2A2644')

    # Stage 4: NOISE (grayscale sculpted island elevation dome)
    smooth = gaussian_filter(elev, sigma=1.1)
    gx = sobel(smooth, axis=1) / 8.0
    gz = sobel(smooth, axis=0) / 8.0
    slope = np.clip((-0.65 * gx + 0.65 * gz) * 1.2, -0.25, 0.25)
    noise_rgb = np.broadcast_to(void_rgb, (resolution, resolution, 3)).copy()
    nv = np.clip(0.28 + 0.56 * elev + slope, 0.14, 0.92)
    noise_rgb[island_mask] = np.stack([nv * 0.85, nv * 0.87, nv * 0.96], axis=-1)[island_mask]

    # Stage 5-7: SURFACE & CARVERS (hillshaded End stone)
    low_stone = np.asarray(to_rgb('#9E9B6C'))
    high_stone = np.asarray(to_rgb('#E4E2AE'))
    shade = np.clip(0.92 + slope * 0.9 + 0.18 * elev, 0.65, 1.20)
    surface_rgb = np.broadcast_to(void_rgb, (resolution, resolution, 3)).copy()
    stone = ((1.0 - elev[..., None]) * low_stone + elev[..., None] * high_stone) * shade[..., None]
    surface_rgb[island_mask] = np.clip(stone[island_mask], 0.0, 1.0)
    carved_rgb = surface_rgb.copy()

    # Stage 8: FEATURES (10 obsidian spikes, iron cages, central Exit Fountain & gateways!)
    features_rgb = surface_rgb.copy()
    # Central Exit Fountain at (0, 0)
    r_center = np.hypot(gx_grid, gz_grid)
    fountain_rim = (r_center <= 8.5) & (r_center >= 4.5)
    fountain_core = r_center < 4.5
    features_rgb[fountain_rim] = to_rgb('#64748B')
    features_rgb[fountain_core] = to_rgb('#2DD4BF')

    # 10 Obsidian Spikes + glowing crystal cores + cage rims
    for spike in spike_layout(seed):
        dist = np.hypot(gx_grid - spike['x'], gz_grid - spike['z'])
        rad = max(4.2, float(spike['radius']) * 1.15)
        features_rgb[dist <= rad] = to_rgb('#1D1230')
        features_rgb[dist <= 1.9] = to_rgb('#E879F9')
        if spike['caged']:
            cage = (np.abs(gx_grid - spike['x']) <= rad + 1.8) & (np.abs(gz_grid - spike['z']) <= rad + 1.8) & (dist > rad)
            features_rgb[cage] = to_rgb('#94A3B8')

    # Subtle cyan markers on the 20 post-fight gateway circle (R=96)
    for gw in gateway_positions():
        dist = np.hypot(gx_grid - gw['x'], gz_grid - gw['z'])
        features_rgb[dist <= 2.4] = to_rgb('#38BDF8')

    lit_rgb = np.clip(features_rgb * 1.07, 0.0, 1.0)
    lit_rgb[~island_mask] = features_rgb[~island_mask]

    return {
        'biomes': biomes_rgb,
        'noise': noise_rgb,
        'surface': surface_rgb,
        'carved': carved_rgb,
        'features': features_rgb,
        'lit': lit_rgb,
    }


def _compose_world_rgba(layers, chunk_stages, prev_stages):
    height, width, _ = layers['lit'].shape
    output = np.empty((height, width, 4), dtype=float)
    output[..., :3] = to_rgb('#080B12')
    output[..., 3] = 1.0

    rows = np.floor(np.linspace(0, 21, height, endpoint=False)).astype(int)
    cols = np.floor(np.linspace(0, 21, width, endpoint=False)).astype(int)
    st = chunk_stages[np.ix_(rows, cols)]

    early = (st >= 1) & (st <= 2)
    output[early, :3] = to_rgb('#182132')
    output[st == 3, :3] = layers['biomes'][st == 3]
    output[st == 4, :3] = layers['noise'][st == 4]
    output[st == 5, :3] = layers['surface'][st == 5]
    carve_mask = (st == 6) | (st == 7)
    output[carve_mask, :3] = layers['carved'][carve_mask]
    output[st == 8, :3] = layers['features'][st == 8]
    lit_mask = (st >= 9) & (st < 12)
    output[lit_mask, :3] = layers['lit'][lit_mask] * 0.94
    output[st >= 12, :3] = layers['lit'][st >= 12]

    if prev_stages is not None:
        just_full = (chunk_stages == FULL_STATUS) & (prev_stages < FULL_STATUS)
        if np.any(just_full):
            jf_px = just_full[np.ix_(rows, cols)]
            output[jf_px, :3] = np.clip(
                0.78 * output[jf_px, :3] + 0.22 * np.asarray(to_rgb('#E0F2FE')),
                0.0, 1.0,
            )
    return output


def _render_spawn_card_gif(
    save_path,
    layers,
    *,
    figsize,
    eyebrow,
    title,
    subtitle,
    left_card_title,
    right_card_title,
    accent,
    fps=10,
    duration=7.2,
    full_hold=1.2,
    schedule_seed=1161042,
    compact=False,
):
    """Shared Slate Card animation builder for Overworld, Nether, and End."""
    total_frames = int(round(fps * duration))
    radius = SPAWN_RADIUS
    tracker_radius = TRACKER_RADIUS
    display_radius = 10.5

    init_stages, _, _ = chunk_status_snapshot(
        0, fps=fps, duration=duration, full_hold=full_hold,
        radius=radius, schedule_seed=schedule_seed,
    )
    init_world = _compose_world_rgba(layers, init_stages, None)

    fig = create_card_figure(
        figsize=figsize,
        eyebrow=None if compact else eyebrow,
        title=title,
        subtitle=subtitle,
    )

    if compact:
        left_rect = (0.028, 0.055, 0.565, 0.805)
        right_rect = (0.612, 0.055, 0.360, 0.805)
        left_card = add_card(fig, left_rect, left_card_title, accent=accent, right_label='0 / 441', radius=0.022)
        right_card = add_card(fig, right_rect, right_card_title, accent=accent, right_label='0%', radius=0.022)
        axis = fig.add_axes([0.052, 0.105, 0.515, 0.655])
        tracker = fig.add_axes([0.635, 0.245, 0.314, 0.510])
        bar_ax = fig.add_axes([0.635, 0.135, 0.314, 0.055])
        fig.text(
            0.792, 0.095, '21x21 FULL  ·  45x45 halo',
            color=THEME['muted'], fontsize=7.6, ha='center', va='center',
        )
    else:
        left_rect = (0.030, 0.055, 0.555, 0.815)
        right_rect = (0.606, 0.055, 0.364, 0.815)
        left_card = add_card(fig, left_rect, left_card_title, accent=accent, right_label='0 / 441 FULL')
        right_card = add_card(fig, right_rect, right_card_title, accent=accent, right_label='0%')
        axis = fig.add_axes([0.068, 0.125, 0.488, 0.660])
        tracker = fig.add_axes([0.636, 0.245, 0.304, 0.535])
        bar_ax = fig.add_axes([0.636, 0.140, 0.304, 0.052])
        fig.text(
            0.788, 0.095, 'Inner 21x21 -> FULL   ·   Outer halo -> FEATURES / LIQUID / STARTS',
            color=THEME['muted'], fontsize=8.0, ha='center', va='center',
        )

    world_image = axis.imshow(
        init_world, origin='lower', interpolation='nearest',
        extent=(-display_radius, display_radius, -display_radius, display_radius),
    )
    axis.set_aspect('equal')
    axis.set_xlim(-display_radius, display_radius)
    axis.set_ylim(-display_radius, display_radius)
    style_map_axis(axis, show_ticks=not compact, tick_size=7.8)
    if not compact:
        axis.set_xlabel('Chunk X', fontsize=8.6)
        axis.set_ylabel('Chunk Z', fontsize=8.6)
        axis.set_xticks([-10, -5, 0, 5, 10])
        axis.set_yticks([-10, -5, 0, 5, 10])
    axis.scatter([0], [0], marker='+', s=72 if compact else 95, c=THEME['text'], linewidths=1.2, zorder=8)
    for boundary in np.arange(-10.5, 11.5, 1.0):
        axis.axvline(boundary, color='#090C14', linewidth=0.25, alpha=0.35, zorder=4)
        axis.axhline(boundary, color='#090C14', linewidth=0.25, alpha=0.35, zorder=4)

    tracker.set_aspect('equal')
    style_map_axis(tracker, show_ticks=False)
    t_stages, t_hidden = loading_tracker_snapshot(
        0, fps=fps, duration=duration, full_hold=full_hold,
        spawn_radius=radius, tracker_radius=tracker_radius,
        schedule_seed=schedule_seed,
    )
    tracker_cmap = ListedColormap(CHUNK_STATUS_COLORS)
    tracker_image = tracker.imshow(
        np.ma.masked_where(t_hidden | (t_stages == 0), t_stages),
        origin='lower', interpolation='nearest',
        cmap=tracker_cmap, vmin=0, vmax=len(CHUNK_STATUS_COLORS) - 1,
    )
    tracker.add_patch(Rectangle(
        (-0.5, -0.5), 2 * tracker_radius + 1, 2 * tracker_radius + 1,
        fill=False, edgecolor='#334155', linewidth=0.8, linestyle='--', alpha=0.75,
    ))
    tracker.add_patch(Rectangle(
        (tracker_radius - radius - 0.5, tracker_radius - radius - 0.5),
        2 * radius + 1, 2 * radius + 1, fill=False,
        edgecolor=accent, linewidth=1.35, alpha=0.95,
    ))
    tracker.add_patch(Rectangle(
        (tracker_radius - 0.5, tracker_radius - 0.5), 1, 1, fill=False,
        edgecolor=THEME['amber'], linewidth=1.5,
    ))

    bar_ax.set_xlim(0, 441)
    bar_ax.set_ylim(0, 1)
    style_map_axis(bar_ax, show_ticks=False)
    bar_ax.set_facecolor('#0B101B')
    bar_patches = []
    for idx in range(1, FULL_STATUS + 1):
        patch = Rectangle((0, 0), 0, 1, facecolor=CHUNK_STATUS_COLORS[idx], edgecolor='none', zorder=2)
        bar_ax.add_patch(patch)
        bar_patches.append((idx, patch))

    state = {'prev': None}

    def update(frame_index):
        stages, _, _ = chunk_status_snapshot(
            frame_index, fps=fps, duration=duration,
            full_hold=full_hold, radius=radius, schedule_seed=schedule_seed,
        )
        world_image.set_data(_compose_world_rgba(layers, stages, state['prev']))
        state['prev'] = stages.copy()

        ts, th = loading_tracker_snapshot(
            frame_index, fps=fps, duration=duration, full_hold=full_hold,
            spawn_radius=radius, tracker_radius=tracker_radius,
            schedule_seed=schedule_seed,
        )
        tracker_image.set_data(np.ma.masked_where(th | (ts == 0), ts))

        full_chunks = int(np.count_nonzero(stages == FULL_STATUS))
        pct = round(100.0 * float(np.sum(stages)) / (stages.size * FULL_STATUS))
        left_card['right_label'].set_text(
            f'{full_chunks:3d} / 441' if compact else f'{full_chunks:3d} / 441 FULL'
        )
        right_card['right_label'].set_text(f'{pct:3d}%')

        cursor = 0.0
        for idx, patch in reversed(bar_patches):
            cnt = int(np.count_nonzero(stages == idx))
            patch.set_x(cursor)
            patch.set_width(cnt)
            cursor += cnt
        return []

    animation = FuncAnimation(
        fig, update, frames=total_frames, interval=1000 / fps, blit=False,
    )
    animation.save(save_path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    optimize_gif(save_path, colors=200)
    return str(save_path)


def create_seed_loading_animation(
    save_path, seed=DEFAULT_SPAWN_SEED, fps=10, duration=7.2, full_hold=1.2,
):
    """Render the full-width Overworld spawn-region preparation GIF."""
    biome_ids, heights = overworld_surface_sample(
        seed, resolution=336,
        x_extent=(-168, 168), z_extent=(-168, 168), coordinate_scale=1.0,
    )
    layers = _precompute_overworld_layers(biome_ids, heights, seed)
    return _render_spawn_card_gif(
        save_path,
        layers,
        figsize=(12.6, 6.8),
        eyebrow='Java 1.16.1  ·  Start-Ticket Chunk Pipeline',
        title='Preparing the Overworld Spawn Region',
        subtitle=f'Seed {seed}  ·  336 x 336 blocks (1:1 scale)',
        left_card_title='21 x 21 Spawn Region',
        right_card_title='45 x 45 Dependency Halo',
        accent=THEME['cyan'],
        fps=fps,
        duration=duration,
        full_hold=full_hold,
        schedule_seed=1161042,
        compact=False,
    )


def create_nether_loading_animation(
    save_path, seed=DEFAULT_NETHER_SPAWN_SEED, fps=10, duration=6.8, full_hold=1.2,
):
    """Render the compact Nether 21x21 chunk-preparation GIF."""
    # Center on (-320, 480) on seed 42 (or origin for custom seeds) for rich lava/biome variety
    cx, cz = (-320, 480) if int(seed) == 42 else (0, 0)
    biome_ids, heights, lava = nether_surface_sample(
        seed, resolution=252,
        x_extent=(cx - 168, cx + 168), z_extent=(cz - 168, cz + 168),
        coordinate_scale=1.0,
    )
    layers = _precompute_nether_layers(biome_ids, heights, lava, seed)
    return _render_spawn_card_gif(
        save_path,
        layers,
        figsize=(7.6, 4.7),
        eyebrow=None,
        title='Nether Chunk Preparation',
        subtitle=f'Seed {seed}  ·  Multi-Noise + Y=31 lava',
        left_card_title='21 x 21 Region',
        right_card_title='Halo',
        accent=THEME['amber'],
        fps=fps,
        duration=duration,
        full_hold=full_hold,
        schedule_seed=1161088,
        compact=True,
    )


def create_end_loading_animation(
    save_path, seed=DEFAULT_END_SPAWN_SEED, fps=10, duration=6.8, full_hold=1.2,
):
    """Render the compact End central-island chunk-preparation GIF."""
    layers = _precompute_end_layers(seed, resolution=252)
    return _render_spawn_card_gif(
        save_path,
        layers,
        figsize=(7.6, 4.7),
        eyebrow=None,
        title='End Arena Chunk Preparation',
        subtitle=f'Seed {seed}  ·  Island + spikes at FEATURES',
        left_card_title='21 x 21 Arena',
        right_card_title='Halo',
        accent=THEME['violet'],
        fps=fps,
        duration=duration,
        full_hold=full_hold,
        schedule_seed=1161099,
        compact=True,
    )


def main():
    root = Path(__file__).resolve().parents[1]
    plots = root / 'Plots'
    plots.mkdir(exist_ok=True)
    create_seed_loading_animation(plots / 'seed_loading.gif')
    create_nether_loading_animation(plots / 'seed_loading_nether.gif')
    create_end_loading_animation(plots / 'seed_loading_end.gif')


if __name__ == '__main__':
    main()
