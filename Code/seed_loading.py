"""Java 1.16.1 spawn preparation and asynchronous chunk-status visualization.

The 13-status order, 21x21 start-ticket spawn region (441 FULL chunks),
surrounding dependency shells (FEATURES, LIQUID_CARVERS, STRUCTURE_STARTS),
and exact Java 1.16.1 biomes/heights are source-backed. Worker execution uses
a deterministic dependency-constrained multi-worker schedule so chunks advance
organically rather than as a rigid concentric square wave.
"""

from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.patches import Rectangle
import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from core.minecraft_visuals import (
    WATER_BIOME_IDS,
    cartographic_terrain_rgba,
    overworld_surface_sample,
)
from core.rendering import optimize_gif
from core.style import COLORS, apply_style


apply_style()

# Visually varied Java 1.16.1 seed with 12 biomes at spawn (mountains, ocean,
# deep ocean, taiga, plains, river, beach, forest). Overridable via --seed.
DEFAULT_SPAWN_SEED = 314159

STATUS_NAMES = [
    'EMPTY', 'STRUCTURE_STARTS', 'STRUCTURE_REFS', 'BIOMES', 'NOISE',
    'SURFACE', 'CARVERS', 'LIQUID_CARVERS', 'FEATURES', 'LIGHT',
    'SPAWN', 'HEIGHTMAPS', 'FULL',
]
STATUS_SHORT = [
    'EMPTY', 'STARTS', 'REFS', 'BIOMES', 'NOISE', 'SURFACE', 'CARVE',
    'LIQUID', 'FEATURES', 'LIGHT', 'SPAWN', 'MAPS', 'FULL',
]

# Unified 13-status palette inspired by LevelLoadingScreen.STATUS_TO_COLOR,
# tuned for dark UI legibility and shared 1:1 between tracker and legend.
VANILLA_STATUS_COLORS = [
    '#0E121A',  # 0 EMPTY
    '#475569',  # 1 STRUCTURE_STARTS
    '#5C6B57',  # 2 STRUCTURE_REFS
    '#65A30D',  # 3 BIOMES
    '#94A3B8',  # 4 NOISE
    '#A18A56',  # 5 SURFACE
    '#78716C',  # 6 CARVERS
    '#2563EB',  # 7 LIQUID_CARVERS
    '#22C55E',  # 8 FEATURES
    '#E2E8F0',  # 9 LIGHT
    '#F97316',  # 10 SPAWN
    '#38BDF8',  # 11 HEIGHTMAPS
    '#F8FAFC',  # 12 FULL
]
STATUS_COLORS = list(VANILLA_STATUS_COLORS)

# ChunkStatus.DISTANCE_TO_TARGET_GENERATION_STATUS in Java 1.16.1.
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


@lru_cache(maxsize=8)
def _async_schedule_grid(tracker_radius=TRACKER_RADIUS, spawn_radius=SPAWN_RADIUS):
    """Build deterministic async completion timestamps obeying 1.16.1 dependencies.

    Returns ``(target, start_times, finish_times)`` where each chunk advances
    through stages ``1..target[r, c]`` along a realistic jagged multi-worker
    frontier instead of a rigid square wave.
    """
    size = 2 * tracker_radius + 1
    distances = _distance_grid(tracker_radius)
    dependency_distance = distances - spawn_radius

    target = np.zeros((size, size), dtype=int)
    target[distances <= spawn_radius] = FULL_STATUS
    for dist, status in DEPENDENCY_STATUS_BY_DISTANCE.items():
        target[dependency_distance == dist] = status

    # Smooth angular + per-chunk deterministic worker jitter (purely spatial)
    rng = np.random.default_rng(1161042)
    rows, cols = np.indices((size, size), dtype=float)
    dy = rows - tracker_radius
    dx = cols - tracker_radius
    euclid = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx)
    # Organic spiral-wave modulation + per-chunk thread scheduling variance
    angular_wave = 0.75 * np.sin(3.0 * angle + 0.35 * euclid) + 0.55 * np.cos(2.0 * angle - 0.25 * euclid)
    chunk_jitter = rng.uniform(-0.85, 0.95, size=(size, size))
    # Guarantee spawn center leads cleanly while outer chunks vary organically
    center_priority = euclid * 0.92 + np.where(distances <= 1, 0.0, angular_wave + chunk_jitter)
    center_priority[tracker_radius, tracker_radius] = -0.5

    # Compute earliest time each chunk reaches each status while strictly
    # respecting neighbor-halo prerequisite ordering (1-chunk dependency for
    # stages >= 6).
    stage_time = np.full((FULL_STATUS + 1, size, size), np.inf, dtype=float)
    stage_time[0] = 0.0
    step_cost = rng.uniform(0.65, 1.35, size=(FULL_STATUS + 1, size, size))
    # Base start wave proportional to distance + organic jitter
    base_start = np.maximum(0.0, center_priority - float(np.min(center_priority)))

    for status in range(1, FULL_STATUS + 1):
        eligible = target >= status
        if status == 1:
            t = base_start + step_cost[status] * 0.45
        else:
            prev_self = stage_time[status - 1]
            if status in (6, 7, 8, 9, 12):
                # Neighbor dependency: require 3x3 Chebyshev-1 neighborhood to
                # have reached a prerequisite stage before advancing.
                req_stage = 1 if status <= 7 else (status - 2)
                padded = np.pad(stage_time[req_stage], 1, mode='edge')
                neigh_ready = np.zeros((size, size), dtype=float)
                for dr in range(3):
                    for dc in range(3):
                        neigh_ready = np.maximum(
                            neigh_ready, padded[dr:dr + size, dc:dc + size],
                        )
                # Only gate by neighbors that actually exist in the active halo
                t = np.maximum(prev_self, np.where(np.isfinite(neigh_ready), neigh_ready, prev_self)) + step_cost[status]
            else:
                t = prev_self + step_cost[status] * 0.85
        stage_time[status] = np.where(eligible, t, np.inf)

    # Normalize all active completion times strictly into (0.0, 1.0]
    active_times = stage_time[1:][np.isfinite(stage_time[1:])]
    max_time = float(np.max(active_times))
    stage_time[1:] = np.where(np.isfinite(stage_time[1:]), stage_time[1:] / max_time, np.inf)
    return target, stage_time


def loading_tracker_snapshot(
    frame_index, fps=10, duration=6, full_hold=1,
    spawn_radius=SPAWN_RADIUS, tracker_radius=TRACKER_RADIUS,
):
    """Return the 45x45 spawn region plus lower-status dependency shells."""
    progress = _animation_progress(frame_index, fps, duration, full_hold)
    target, stage_time = _async_schedule_grid(tracker_radius, spawn_radius)
    hidden = target == 0

    if progress <= 0.0:
        stages = np.zeros_like(target)
    elif progress >= 1.0:
        stages = target.copy()
    else:
        # Highest status whose normalized completion timestamp <= progress
        reached = stage_time[1:] <= (progress + 1e-9)
        stages = np.sum(reached, axis=0).astype(int)
        stages = np.minimum(stages, target)
    return stages, hidden


def chunk_status_snapshot(frame_index, fps=10, duration=6, full_hold=1, radius=10):
    """Return the 21x21 spawn region chunk statuses extracted from the async schedule."""
    tracker_stages, _ = loading_tracker_snapshot(
        frame_index, fps=fps, duration=duration, full_hold=full_hold,
        spawn_radius=radius, tracker_radius=TRACKER_RADIUS,
    )
    offset = TRACKER_RADIUS - radius
    stages = tracker_stages[offset:offset + 2 * radius + 1, offset:offset + 2 * radius + 1]
    hidden = np.zeros(stages.shape, dtype=bool)
    return stages, np.ones(stages.shape, dtype=float), hidden


def _precompute_stage_layers(biome_ids, heights, seed):
    """Precompute distinct visual layers so every pipeline phase changes the map."""
    h, w = biome_ids.shape
    rng = np.random.default_rng(abs(int(seed)) % (2 ** 32))

    # Stage 3: Flat cartographic biome colors
    flat_biomes = cartographic_terrain_rgba(
        biome_ids, heights=None, dimension='overworld', flat=True, shoreline_accent=False,
    )[..., :3]

    # Stage 4: Grayscale hillshaded elevation noise field
    smooth_h = gaussian_filter(np.asarray(heights, dtype=float), sigma=0.8)
    gx = sobel(smooth_h, axis=1) / 8.0
    gz = sobel(smooth_h, axis=0) / 8.0
    norm_h = np.clip((smooth_h - 46.0) / 56.0, 0.0, 1.0)
    slope = np.clip((-0.65 * gx + 0.65 * gz) * 0.055, -0.25, 0.25)
    noise_val = np.clip(0.18 + 0.68 * norm_h + slope, 0.08, 0.96)
    noise_rgb = np.stack([
        noise_val * 0.80,
        noise_val * 0.88,
        noise_val * 1.00,
    ], axis=-1)

    # Stage 5: Base surface (gentle lighting, muted pre-lighting saturation)
    surface_rgb = cartographic_terrain_rgba(
        biome_ids, heights=heights, dimension='overworld',
        relief_strength=0.55, shoreline_accent=False,
    )[..., :3] * 0.86

    # Stage 6-7: Carvers / Liquid carvers (crisp coastlines + deeper bathymetry)
    carved_rgb = cartographic_terrain_rgba(
        biome_ids, heights=heights, dimension='overworld',
        relief_strength=0.72, shoreline_accent=True,
    )[..., :3] * 0.90

    # Stage 8: Features (canopy / tree / foliage micro-detail in wooded biomes)
    features_rgb = carved_rgb.copy()
    is_wooded = np.isin(biome_ids, list(_TREE_BIOME_IDS))
    is_water = np.isin(biome_ids, list(WATER_BIOME_IDS))
    canopy_dots = (rng.random((h, w)) < 0.22) & is_wooded
    canopy_shade = (rng.random((h, w)) < 0.14) & is_wooded
    features_rgb[canopy_dots] = np.clip(features_rgb[canopy_dots] * 0.72, 0.0, 1.0)
    features_rgb[canopy_shade] = np.clip(features_rgb[canopy_shade] * 1.14 + 0.02, 0.0, 1.0)
    # Subtle plains/meadow wildflowers/grass variance
    meadow = (~is_wooded) & (~is_water) & (rng.random((h, w)) < 0.06)
    features_rgb[meadow] = np.clip(features_rgb[meadow] * 1.08, 0.0, 1.0)

    # Stage 9-12: Full daylight lighting pass (rich contrast & NW sunlight)
    lit_base = cartographic_terrain_rgba(
        biome_ids, heights=heights, dimension='overworld',
        relief_strength=1.18, shoreline_accent=True,
    )[..., :3]
    lit_rgb = lit_base.copy()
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


def _compose_world_rgba(layers, chunk_stages, prev_stages):
    """Compose the 21x21 spawn region raster with active-worker and FULL flash cues."""
    height, width, _ = layers['lit'].shape
    output = np.empty((height, width, 4), dtype=float)
    output[..., :3] = to_rgb(COLORS['background'])
    output[..., 3] = 1.0

    rows = np.floor(np.linspace(0, 21, height, endpoint=False)).astype(int)
    cols = np.floor(np.linspace(0, 21, width, endpoint=False)).astype(int)
    st = chunk_stages[np.ix_(rows, cols)]

    # Blueprint slate for STRUCTURE_STARTS / STRUCTURE_REFS
    early = (st >= 1) & (st <= 2)
    output[early, :3] = to_rgb('#1B2333')
    output[st == 3, :3] = layers['biomes'][st == 3]
    output[st == 4, :3] = layers['noise'][st == 4]
    output[st == 5, :3] = layers['surface'][st == 5]
    carve_mask = (st == 6) | (st == 7)
    output[carve_mask, :3] = layers['carved'][carve_mask]
    output[st == 8, :3] = layers['features'][st == 8]
    lit_mask = (st >= 9) & (st < 12)
    output[lit_mask, :3] = layers['lit'][lit_mask] * 0.94
    output[st >= 12, :3] = layers['lit'][st >= 12]

    # Subtle completion gleam for chunks that JUST transitioned to FULL this frame
    if prev_stages is not None:
        just_full = (chunk_stages == FULL_STATUS) & (prev_stages < FULL_STATUS)
        if np.any(just_full):
            jf_px = just_full[np.ix_(rows, cols)]
            output[jf_px, :3] = np.clip(
                0.76 * output[jf_px, :3] + 0.24 * np.asarray(to_rgb('#E0F2FE')),
                0.0, 1.0,
            )
    return output


def create_seed_loading_animation(
    save_path, seed=DEFAULT_SPAWN_SEED, fps=10, duration=7.2, full_hold=1.2,
):
    """Render progressive terrain stages beside a unified 45x45 async tracker."""
    total_frames = int(round(fps * duration))
    radius = SPAWN_RADIUS
    tracker_radius = TRACKER_RADIUS
    display_radius = 10.5
    # Exact 1:1 block resolution: 21 chunks * 16 blocks = 336 pixels!
    resolution = 336

    biome_ids, heights = overworld_surface_sample(
        seed, resolution=resolution,
        x_extent=(-168, 168), z_extent=(-168, 168), coordinate_scale=1.0,
    )
    layers = _precompute_stage_layers(biome_ids, heights, seed)
    initial_stages, _, _ = chunk_status_snapshot(
        0, fps=fps, duration=duration, full_hold=full_hold, radius=radius,
    )
    initial_world = _compose_world_rgba(layers, initial_stages, None)

    figure = plt.figure(figsize=(13.0, 7.4), facecolor=COLORS['background'])
    grid = figure.add_gridspec(
        1, 2, width_ratios=[1.55, 1.0],
        left=0.055, right=0.98, top=0.885, bottom=0.095, wspace=0.10,
    )
    axis = figure.add_subplot(grid[0, 0])
    side = figure.add_subplot(grid[0, 1])
    side.set_xlim(0, 1)
    side.set_ylim(0, 1)
    side.axis('off')

    world_image = axis.imshow(
        initial_world, origin='lower', interpolation='nearest',
        extent=(-display_radius, display_radius, -display_radius, display_radius),
    )
    axis.set_aspect('equal')
    axis.set_xlim(-display_radius, display_radius)
    axis.set_ylim(-display_radius, display_radius)
    axis.set_xlabel('Chunk X (relative to world spawn)')
    axis.set_ylabel('Chunk Z')
    axis.set_title(
        f'21 x 21 SPAWN REGION  |  441 CHUNKS (1:1 BLOCK SCALE, SEED {seed})',
        fontsize=10.4, fontweight='bold', pad=8,
    )
    axis.scatter([0], [0], marker='+', s=95, c=COLORS['text'], linewidths=1.3, zorder=8)
    for spine in axis.spines.values():
        spine.set_color(COLORS['grid'])
    axis.tick_params(colors=COLORS['muted'], labelsize=8)

    for boundary in np.arange(-10.5, 11.5, 1.0):
        axis.axvline(boundary, color='#090B12', linewidth=0.30, alpha=0.42, zorder=4)
        axis.axhline(boundary, color='#090B12', linewidth=0.30, alpha=0.42, zorder=4)

    hud_text = axis.text(
        0.02, 0.98, '', transform=axis.transAxes, ha='left', va='top',
        color=COLORS['text'], fontsize=8.8, fontweight='bold', family='monospace',
        bbox=dict(
            boxstyle='round,pad=0.34', facecolor=COLORS['panel'],
            edgecolor=COLORS['cyan'], linewidth=0.9, alpha=0.94,
        ),
        zorder=9,
    )

    # Right column top: 45x45 Dependency-Halo Tracker (exact unified palette!)
    tracker = side.inset_axes([0.06, 0.42, 0.88, 0.56])
    tracker.set_title(
        '45 x 45 DEPENDENCY HALO + ASYNC FRONTIER',
        fontsize=8.4, fontweight='bold', pad=5,
    )
    tracker.set_aspect('equal')
    tracker.set_xticks([])
    tracker.set_yticks([])
    tracker.set_facecolor('#080A10')
    for spine in tracker.spines.values():
        spine.set_color(COLORS['grid'])

    tracker_stages, tracker_hidden = loading_tracker_snapshot(
        0, fps=fps, duration=duration, full_hold=full_hold,
        spawn_radius=radius, tracker_radius=tracker_radius,
    )
    tracker_cmap = ListedColormap(VANILLA_STATUS_COLORS)
    tracker_image = tracker.imshow(
        np.ma.masked_where(tracker_hidden | (tracker_stages == 0), tracker_stages),
        origin='lower', interpolation='nearest',
        cmap=tracker_cmap, vmin=0, vmax=len(VANILLA_STATUS_COLORS) - 1,
    )
    # Outer boundary, 21x21 START ticket boundary (cyan), and spawn chunk (gold)
    tracker.add_patch(Rectangle(
        (-0.5, -0.5), 2 * tracker_radius + 1, 2 * tracker_radius + 1,
        fill=False, edgecolor='#475569', linewidth=0.9, linestyle='--', alpha=0.7,
    ))
    tracker.add_patch(Rectangle(
        (tracker_radius - radius - 0.5, tracker_radius - radius - 0.5),
        2 * radius + 1, 2 * radius + 1, fill=False,
        edgecolor=COLORS['cyan'], linewidth=1.35, alpha=0.95,
    ))
    tracker.add_patch(Rectangle(
        (tracker_radius - 0.5, tracker_radius - 0.5), 1, 1, fill=False,
        edgecolor=COLORS['gold'], linewidth=1.6,
    ))

    # Right column middle: Live stacked progress bar across all 441 chunks
    progress_text = side.text(
        0.50, 0.365, '0% PIPELINE', ha='center', va='center',
        color=COLORS['text'], fontsize=15.5, fontweight='black',
    )
    bar_ax = side.inset_axes([0.06, 0.285, 0.88, 0.048])
    bar_ax.set_xlim(0, 441)
    bar_ax.set_ylim(0, 1)
    bar_ax.set_xticks([])
    bar_ax.set_yticks([])
    bar_ax.set_facecolor('#111622')
    for spine in bar_ax.spines.values():
        spine.set_color(COLORS['grid'])
        spine.set_linewidth(0.7)
    bar_patches = []
    for idx in range(1, FULL_STATUS + 1):
        patch = Rectangle(
            (0, 0), 0, 1, facecolor=VANILLA_STATUS_COLORS[idx],
            edgecolor='none', zorder=2,
        )
        bar_ax.add_patch(patch)
        bar_patches.append((idx, patch))

    # Right column bottom: Complete 12-active-status unified legend (exact 1:1 color match!)
    side.text(
        0.06, 0.252, 'CHUNK STATUS KEY (1:1 TRACKER & PROGRESS BAR COLORS)',
        color=COLORS['muted'], fontsize=6.6, fontweight='bold', va='top',
    )
    strip = side.inset_axes([0.06, 0.02, 0.88, 0.21])
    strip.set_xlim(0, 4)
    strip.set_ylim(0, 3)
    strip.axis('off')
    stage_boxes = []
    for pos, idx in enumerate(range(1, FULL_STATUS + 1)):
        col = pos % 4
        row = pos // 4
        x = col * 1.01
        y = 2.15 - row * 0.96
        box = Rectangle(
            (x, y), 0.21, 0.44, facecolor=VANILLA_STATUS_COLORS[idx],
            edgecolor='#090B12', linewidth=0.6,
        )
        strip.add_patch(box)
        strip.text(
            x + 0.26, y + 0.22, STATUS_SHORT[idx], va='center', ha='left',
            color=COLORS['text'], fontsize=6.5, fontweight='bold',
        )
        stage_boxes.append((idx, box))

    figure.suptitle(
        'PREPARING THE SPAWN REGION  |  ASYNC CHUNK STATUS PIPELINE',
        color=COLORS['text'], fontsize=15.5, fontweight='black', y=0.962,
    )

    state_cache = {'prev': None}

    def update(frame_index):
        stages, _, _ = chunk_status_snapshot(
            frame_index, fps=fps, duration=duration,
            full_hold=full_hold, radius=radius,
        )
        world_image.set_data(_compose_world_rgba(layers, stages, state_cache['prev']))
        prev = state_cache['prev']
        active_workers = (
            int(np.count_nonzero(stages > prev)) if prev is not None
            else int(np.count_nonzero(stages > 0))
        )
        state_cache['prev'] = stages.copy()

        t_stages, t_hidden = loading_tracker_snapshot(
            frame_index, fps=fps, duration=duration,
            full_hold=full_hold, spawn_radius=radius,
            tracker_radius=tracker_radius,
        )
        tracker_image.set_data(np.ma.masked_where(
            t_hidden | (t_stages == 0), t_stages,
        ))

        full_chunks = int(np.count_nonzero(stages == FULL_STATUS))
        pipeline_pct = 100.0 * float(np.sum(stages)) / (stages.size * FULL_STATUS)
        hud_text.set_text(
            f'FULL CHUNKS  {full_chunks:3d} / 441\n'
            f'ADVANCING    {active_workers:3d} chunks/step'
        )
        progress_text.set_text(f'{round(pipeline_pct):d}% REGION PIPELINE')

        # Update stacked stage histogram bar (highest status on left -> FULL fills left-to-right!)
        cursor = 0.0
        for idx, patch in reversed(bar_patches):
            cnt = int(np.count_nonzero(stages == idx))
            patch.set_x(cursor)
            patch.set_width(cnt)
            cursor += cnt

        frontier_stage = int(np.max(stages))
        for idx, box in stage_boxes:
            active_here = np.any(stages == idx)
            box.set_edgecolor(
                COLORS['cyan'] if idx == frontier_stage
                else (COLORS['text'] if active_here else '#1E293B')
            )
            box.set_linewidth(1.5 if idx == frontier_stage else (0.9 if active_here else 0.5))
        return []

    animation = FuncAnimation(
        figure, update, frames=total_frames, interval=1000 / fps, blit=False,
    )
    animation.save(save_path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(figure)
    optimize_gif(save_path, colors=240)
    return str(save_path)


def main():
    root = Path(__file__).resolve().parents[1]
    plots = root / 'Plots'
    plots.mkdir(exist_ok=True)
    create_seed_loading_animation(plots / 'seed_loading.gif')


if __name__ == '__main__':
    main()
