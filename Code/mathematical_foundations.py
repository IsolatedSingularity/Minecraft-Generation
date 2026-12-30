"""Static figures for the README's mathematical foundations (Slate Card design).

Follows the Visual Minimalism & Zero-Text-Bloat Rule (zero baked-in figure
titles, subtitles, panel prose headers, floating badges, or internal legends;
paired with standalone 880px vector SVG legend strips and README prose).
"""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import numpy as np
from scipy.ndimage import sobel

from core.design_system import (
    THEME,
    add_card,
    apply_design_system,
    create_card_figure,
    style_map_axis,
)
from core.end_generation import SimplexNoise2D
from core.lcg import MinecraftLCG


apply_design_system()


TOPO_CMAP = LinearSegmentedColormap.from_list(
    'slate_topo',
    [
        (0.00, '#07111F'),
        (0.24, '#0D2742'),
        (0.44, '#145870'),
        (0.495, '#1D8498'),
        (0.505, '#1D5E4A'),
        (0.64, '#2E8A64'),
        (0.79, '#7EA86A'),
        (0.91, '#D9D6AE'),
        (1.00, '#F5F4E6'),
    ],
)


def create_lcg_bit_figure(save_path, dpi=200, seed=42, calls=32, lag_samples=2048):
    """Hardware 48-bit LED register, LSB periodicity strip, and 2D phase-space proof."""
    register_calls = max(int(calls), 16)
    total_steps = max(int(lag_samples), register_calls + 2)

    random = MinecraftLCG(seed)
    states = np.empty(total_steps, dtype=np.uint64)
    hi16 = np.empty(total_steps, dtype=np.uint32)
    for step in range(total_steps):
        hi16[step] = random.next_bits(16)
        states[step] = random.seed

    bit_rows = np.array([
        [(int(state) >> shift) & 1 for shift in range(47, -1, -1)]
        for state in states[:register_calls]
    ], dtype=np.uint8)

    figure = create_card_figure(figsize=(14.4, 8.2))
    add_card(figure, (0.020, 0.036, 0.568, 0.928), accent=THEME['cyan'])
    add_card(figure, (0.606, 0.514, 0.374, 0.450), accent=THEME['cyan'])
    add_card(figure, (0.606, 0.036, 0.374, 0.450), accent=THEME['coral'])

    # --- Left card top: 48-bit Hardware LED Register ---
    reg_ax = figure.add_axes([0.070, 0.324, 0.494, 0.598])
    reg_ax.set_facecolor('#080C14')
    reg_ax.axvspan(-0.6, 15.5, facecolor=THEME['cyan'], alpha=0.075, zorder=0.5)
    reg_ax.axvspan(43.5, 47.6, facecolor=THEME['coral'], alpha=0.095, zorder=0.5)
    reg_ax.axvline(15.5, color=THEME['cyan'], linewidth=1.75, alpha=0.92, zorder=4)
    reg_ax.axvline(43.5, color=THEME['coral'], linewidth=1.25, linestyle='--', alpha=0.80, zorder=4)

    rows_grid, cols_grid = np.meshgrid(
        np.arange(register_calls), np.arange(48), indexing='ij',
    )
    high_mask = cols_grid <= 15
    mid_mask = (cols_grid >= 16) & (cols_grid <= 43)
    low_mask = cols_grid >= 44
    ones = bit_rows == 1
    zeros = ~ones

    # Recessed 0-bit sockets
    reg_ax.scatter(
        cols_grid[zeros & high_mask], rows_grid[zeros & high_mask],
        s=19, marker='s', c='#132338', edgecolors='none', zorder=1.5,
    )
    reg_ax.scatter(
        cols_grid[zeros & mid_mask], rows_grid[zeros & mid_mask],
        s=17, marker='s', c='#101726', edgecolors='none', zorder=1.5,
    )
    reg_ax.scatter(
        cols_grid[zeros & low_mask], rows_grid[zeros & low_mask],
        s=19, marker='s', c='#24131E', edgecolors='none', zorder=1.5,
    )

    # Lit 1-bit LEDs with subtle glow on returned high bits and periodic low bits
    reg_ax.scatter(
        cols_grid[ones & high_mask], rows_grid[ones & high_mask],
        s=86, marker='o', c=THEME['cyan'], alpha=0.18, edgecolors='none', zorder=2.2,
    )
    reg_ax.scatter(
        cols_grid[ones & high_mask], rows_grid[ones & high_mask],
        s=26, marker='s', c=THEME['cyan'], edgecolors='none', zorder=2.8,
    )
    reg_ax.scatter(
        cols_grid[ones & mid_mask], rows_grid[ones & mid_mask],
        s=23, marker='s', c='#768BB4', alpha=0.86, edgecolors='none', zorder=2.6,
    )
    reg_ax.scatter(
        cols_grid[ones & low_mask], rows_grid[ones & low_mask],
        s=82, marker='o', c=THEME['coral'], alpha=0.22, edgecolors='none', zorder=2.2,
    )
    reg_ax.scatter(
        cols_grid[ones & low_mask], rows_grid[ones & low_mask],
        s=26, marker='s', c=THEME['coral'], edgecolors='none', zorder=2.8,
    )

    reg_ax.set_xlim(-0.75, 47.75)
    reg_ax.set_ylim(register_calls - 0.35, -0.65)
    reg_ax.set_xticks([0, 7, 15, 23, 31, 39, 44, 47])
    reg_ax.set_xticklabels(['47', '40', '32', '24', '16', '8', '3', '0'])
    reg_ax.set_yticks([0, 7, 15, 23, register_calls - 1])
    reg_ax.set_yticklabels(['1', '8', '16', '24', str(register_calls)])
    reg_ax.set_xlabel('Bit', fontsize=8.6, labelpad=3)
    reg_ax.set_ylabel('Call', fontsize=8.6, labelpad=4)
    style_map_axis(reg_ax, show_ticks=True, tick_size=7.8)

    # --- Left card bottom: Zoomed LSB periodicity strip (bits 3..0 across calls 1..32) ---
    lsb_ax = figure.add_axes([0.070, 0.098, 0.494, 0.148])
    lsb_ax.set_facecolor('#080C14')
    lsb_bits = bit_rows[:, 44:48].T  # shape (4, register_calls): rows b3, b2, b1, b0
    l_rows, l_cols = np.meshgrid(np.arange(4), np.arange(register_calls), indexing='ij')

    for divider in range(4, register_calls, 4):
        lsb_ax.axvline(
            divider - 0.5, color=THEME['coral'],
            linewidth=0.85 if divider % 16 else 1.25,
            linestyle=':' if divider % 16 else '--',
            alpha=0.28 if divider % 16 else 0.55,
            zorder=1,
        )

    l_ones = lsb_bits == 1
    l_zeros = ~l_ones
    lsb_ax.scatter(
        l_cols[l_zeros], l_rows[l_zeros],
        s=54, marker='s', c='#24131E', edgecolors='#3A1E2E', linewidths=0.45, zorder=2,
    )
    lsb_ax.scatter(
        l_cols[l_ones], l_rows[l_ones],
        s=190, marker='o', c=THEME['coral'], alpha=0.18, edgecolors='none', zorder=2.4,
    )
    lsb_ax.scatter(
        l_cols[l_ones], l_rows[l_ones],
        s=68, marker='s', c=THEME['coral'], edgecolors='#FFE4E8', linewidths=0.45, zorder=3,
    )
    lsb_ax.set_xlim(-0.7, register_calls - 0.3)
    lsb_ax.set_ylim(3.65, -0.65)
    lsb_ax.set_xticks([0, 7, 15, 23, register_calls - 1])
    lsb_ax.set_xticklabels(['1', '8', '16', '24', str(register_calls)])
    lsb_ax.set_yticks([0, 1, 2, 3])
    lsb_ax.set_yticklabels(['b3', 'b2', 'b1', 'b0'])
    lsb_ax.set_xlabel('Call', fontsize=8.4, labelpad=3)
    style_map_axis(lsb_ax, show_ticks=True, tick_size=7.6)

    # --- Top-right card: High-16-bit 2D phase space (U_n, U_{n+1}) ---
    high_ax = figure.add_axes([0.666, 0.578, 0.284, 0.352])
    u = hi16.astype(np.float64) / 65536.0
    high_ax.scatter(
        u[:-1], u[1:], s=7.5, c=THEME['cyan'],
        alpha=0.52, edgecolors='none', zorder=3,
    )
    high_ax.set_xlim(-0.02, 1.02)
    high_ax.set_ylim(-0.02, 1.02)
    high_ax.set_aspect('equal')
    high_ax.set_xticks([0.0, 0.5, 1.0])
    high_ax.set_yticks([0.0, 0.5, 1.0])
    high_ax.set_xlabel(r'$U_n$', fontsize=8.8, labelpad=2)
    high_ax.set_ylabel(r'$U_{n+1}$', fontsize=8.8, labelpad=2)
    high_ax.grid(color=THEME['grid'], alpha=0.45, linewidth=0.6)
    high_ax.set_axisbelow(True)
    style_map_axis(high_ax, show_ticks=True, tick_size=7.6)

    # --- Bottom-right card: Low-4-bit 2D phase space (L_n, L_{n+1}) ---
    low_ax = figure.add_axes([0.666, 0.100, 0.284, 0.352])
    lo4 = (states & np.uint64(0xF)).astype(np.float64) / 16.0
    # Draw faint 16x16 discrete state lattice
    for pos in np.arange(16) / 16.0:
        low_ax.axvline(pos, color=THEME['grid'], linewidth=0.45, alpha=0.35, zorder=1)
        low_ax.axhline(pos, color=THEME['grid'], linewidth=0.45, alpha=0.35, zorder=1)
    # Closed 16-state deterministic orbit across the first 17 transitions
    orbit_x = lo4[:17]
    orbit_y = lo4[1:18]
    low_ax.plot(
        orbit_x, orbit_y, color=THEME['coral'],
        linewidth=1.15, alpha=0.45, zorder=2.5,
    )
    low_ax.scatter(
        orbit_x[:16], orbit_y[:16], s=185, marker='o',
        c=THEME['coral'], alpha=0.20, edgecolors='none', zorder=3,
    )
    low_ax.scatter(
        orbit_x[:16], orbit_y[:16], s=48, marker='o',
        c=THEME['coral'], edgecolors='#F8FAFC', linewidths=0.85, zorder=4,
    )
    low_ax.set_xlim(-0.04, 1.00)
    low_ax.set_ylim(-0.04, 1.00)
    low_ax.set_aspect('equal')
    low_ax.set_xticks([0.0, 0.5, 1.0])
    low_ax.set_yticks([0.0, 0.5, 1.0])
    low_ax.set_xlabel(r'$L_n$', fontsize=8.8, labelpad=2)
    low_ax.set_ylabel(r'$L_{n+1}$', fontsize=8.8, labelpad=2)
    style_map_axis(low_ax, show_ticks=True, tick_size=7.6)

    figure.savefig(save_path, dpi=dpi, facecolor=THEME['canvas'])
    plt.close(figure)
    return str(save_path)


def _shaded_topographic_rgb(field, scale):
    """Map a normalized noise height field onto the dark topographic palette with NW hillshade."""
    norm = np.clip(field / scale, -1.0, 1.0)
    t = 0.5 * (norm + 1.0)
    rgba = TOPO_CMAP(t)
    rgb = rgba[..., :3].copy()

    gx = sobel(norm, axis=1) / 8.0
    gz = sobel(norm, axis=0) / 8.0
    slope = (-0.70 * gx + 0.70 * gz) * 1.15
    shade = np.clip(1.0 + slope, 0.76, 1.24)
    # Keep deeper ocean flatter than sculpted highland ridges
    land_weight = np.where(norm >= 0.0, 1.0, 0.35)
    effective_shade = 1.0 + (shade - 1.0) * land_weight
    return np.clip(rgb * effective_shade[..., None], 0.0, 1.0)


def create_brownian_composition_figure(save_path, dpi=200, seed=42):
    """Cumulative 1->4 octave topographic build-up, stacked 1D waves, and filled z=0 slice."""
    span = 1.6
    coordinates = np.linspace(-span, span, 321)
    grid_x, grid_z = np.meshgrid(coordinates, coordinates)
    sampler = SimplexNoise2D(seed)
    raw_octaves = [
        sampler.sample_grid(
            grid_x * (2.0 ** index),
            grid_z * (2.0 ** index),
        )
        for index in range(4)
    ]
    weights = [0.5 ** index for index in range(4)]
    octaves = [weight * raw for weight, raw in zip(weights, raw_octaves)]
    cumulative = [np.sum(octaves[: index + 1], axis=0) for index in range(4)]
    shared_scale = max(float(np.max(np.abs(cumulative[-1]))), 1e-6)

    figure = create_card_figure(figsize=(14.4, 8.2))

    # --- Top row: 4 cumulative topographic cards (1 -> 2 -> 3 -> 4 octaves) ---
    top_accents = (THEME['cyan'], THEME['teal'], THEME['green'], '#E9E4C5')
    card_w = 0.228
    card_h = 0.468
    col_x = (0.020, 0.264, 0.508, 0.752)
    top_y = 0.496

    for index, (cx, accent, field) in enumerate(zip(col_x, top_accents, cumulative)):
        add_card(figure, (cx, top_y, card_w, card_h), accent=accent)
        ax = figure.add_axes([cx + 0.032, top_y + 0.056, card_w - 0.044, card_h - 0.094])
        rgb = _shaded_topographic_rgb(field, shared_scale)
        ax.imshow(
            rgb, extent=(-span, span, -span, span), origin='lower',
            interpolation='bilinear', zorder=1,
        )
        norm = field / shared_scale
        ax.contour(
            coordinates, coordinates, norm,
            levels=[-0.55, -0.28, 0.28, 0.55],
            colors=['#07111F'], linewidths=0.55, alpha=0.28, zorder=2,
        )
        ax.contour(
            coordinates, coordinates, norm,
            levels=[0.0],
            colors=['#7DD3FC'], linewidths=1.10, alpha=0.84, zorder=3,
        )
        if index == 3:
            ax.axhline(
                0.0, color='#F8FAFC', linewidth=1.15,
                linestyle=':', alpha=0.88, zorder=4,
            )
        ax.set_aspect('equal')
        ax.set_xticks([-1.5, 0.0, 1.5], ['-1.5', '0', '1.5'])
        ax.set_yticks([-1.5, 0.0, 1.5], ['-1.5', '0', '1.5'])
        ax.set_xlabel('x', fontsize=8.2, labelpad=2)
        if index == 0:
            ax.set_ylabel('z', fontsize=8.2, labelpad=2)
        style_map_axis(ax, show_ticks=True, tick_size=7.4)

    # --- Bottom-left card: Stacked non-overlapping 1D octave waveforms at z = 0 ---
    add_card(figure, (0.020, 0.036, 0.470, 0.432), accent=THEME['cyan'])
    stack_ax = figure.add_axes([0.072, 0.104, 0.398, 0.320])
    center = len(coordinates) // 2
    wave_colors = (THEME['cyan'], THEME['teal'], THEME['green'], THEME['amber'])
    baselines = (3.0, 2.0, 1.0, 0.0)
    base_amp = max(float(np.max(np.abs(octaves[0][center]))), 1e-6)
    amp_scale = 0.42 / base_amp

    for field, color, base_y in zip(octaves, wave_colors, baselines):
        y = base_y + field[center] * amp_scale
        stack_ax.axhline(base_y, color=THEME['inner_border'], linewidth=0.8, alpha=0.75, zorder=1)
        stack_ax.fill_between(
            coordinates, base_y, y, color=color, alpha=0.16, zorder=2,
        )
        stack_ax.plot(coordinates, y, color=color, linewidth=1.75, zorder=3)

    stack_ax.set_xlim(-span, span)
    stack_ax.set_ylim(-0.55, 3.55)
    stack_ax.set_xticks([-1.5, -0.75, 0.0, 0.75, 1.5], ['-1.5', '-0.75', '0', '0.75', '1.5'])
    stack_ax.set_yticks(list(baselines), ['1x', '1/2', '1/4', '1/8'])
    stack_ax.set_xlabel('x', fontsize=8.4, labelpad=2)
    stack_ax.set_facecolor(THEME['card'])
    stack_ax.grid(axis='x', color=THEME['grid'], alpha=0.45, linewidth=0.6)
    stack_ax.set_axisbelow(True)
    for side in ('top', 'right'):
        stack_ax.spines[side].set_visible(False)
    for side in ('bottom', 'left'):
        stack_ax.spines[side].set_color(THEME['inner_border'])
        stack_ax.spines[side].set_linewidth(0.9)
    stack_ax.tick_params(axis='x', colors=THEME['muted'], labelsize=7.8, length=3.0, width=0.7)
    stack_ax.tick_params(axis='y', colors=THEME['text_soft'], labelsize=8.6, length=0, pad=6)

    # --- Bottom-right card: Filled 1D terrain elevation profile at z = 0 ---
    add_card(figure, (0.510, 0.036, 0.470, 0.432), accent='#E9E4C5')
    prof_ax = figure.add_axes([0.570, 0.104, 0.390, 0.320])
    broad_profile = cumulative[0][center] / shared_scale
    final_profile = cumulative[-1][center] / shared_scale

    prof_ax.fill_between(
        coordinates, final_profile, 0.0,
        where=(final_profile < 0.0), interpolate=True,
        color='#145870', alpha=0.48, zorder=2,
    )
    prof_ax.fill_between(
        coordinates, 0.0, final_profile,
        where=(final_profile >= 0.0), interpolate=True,
        color='#2E8A64', alpha=0.38, zorder=2,
    )
    prof_ax.fill_between(
        coordinates, 0.42, final_profile,
        where=(final_profile >= 0.42), interpolate=True,
        color='#E9E4C5', alpha=0.32, zorder=2.5,
    )
    prof_ax.axhline(0.0, color='#7DD3FC', linewidth=1.15, alpha=0.82, zorder=3)
    prof_ax.plot(
        coordinates, broad_profile, color=THEME['cyan'],
        linewidth=1.35, linestyle='--', alpha=0.65, zorder=4,
    )
    prof_ax.plot(
        coordinates, final_profile, color='#F8FAFC',
        linewidth=2.30, zorder=5,
    )
    prof_ax.set_xlim(-span, span)
    prof_ax.set_ylim(-1.05, 1.05)
    prof_ax.set_xticks([-1.5, -0.75, 0.0, 0.75, 1.5], ['-1.5', '-0.75', '0', '0.75', '1.5'])
    prof_ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    prof_ax.set_xlabel('x', fontsize=8.4, labelpad=2)
    prof_ax.set_ylabel('N(x, 0)', fontsize=8.4, labelpad=3)
    prof_ax.set_facecolor(THEME['card'])
    prof_ax.grid(color=THEME['grid'], alpha=0.45, linewidth=0.6)
    prof_ax.set_axisbelow(True)
    for side in ('top', 'right'):
        prof_ax.spines[side].set_visible(False)
    for side in ('bottom', 'left'):
        prof_ax.spines[side].set_color(THEME['inner_border'])
        prof_ax.spines[side].set_linewidth(0.9)
    prof_ax.tick_params(colors=THEME['muted'], labelsize=7.8, length=3.0, width=0.7)

    figure.savefig(save_path, dpi=dpi, facecolor=THEME['canvas'])
    plt.close(figure)
    return str(save_path)


def main():
    root = Path(__file__).resolve().parents[1]
    plots = root / 'Plots'
    plots.mkdir(exist_ok=True)
    create_lcg_bit_figure(plots / 'lcg_bit_extraction.png')
    create_brownian_composition_figure(plots / 'brownian_noise_composition.png')


if __name__ == '__main__':
    main()
