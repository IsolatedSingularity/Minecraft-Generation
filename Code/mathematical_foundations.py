"""Static figures for the README's mathematical foundations (Slate Card design).

Follows the Visual Minimalism & Zero-Text-Bloat Rule (zero baked-in figure
titles, subtitles, panel prose headers, floating badges, or internal legends;
paired with standalone 880px vector SVG legend strips and README prose).
"""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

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


def create_lcg_bit_figure(save_path, dpi=200, seed=42, calls=64):
    """Show exact 48-bit state updates and the high bits returned to callers."""
    random = MinecraftLCG(seed)
    states = []
    for _ in range(int(calls)):
        random.next_bits(16)
        states.append(random.seed)

    states = np.asarray(states, dtype=np.uint64)
    bit_rows = np.array([
        [(int(state) >> shift) & 1 for shift in range(47, -1, -1)]
        for state in states[:24]
    ])

    figure = create_card_figure(figsize=(12.8, 5.6))
    add_card(figure, (0.022, 0.048, 0.422, 0.904), accent=THEME['cyan'])
    add_card(figure, (0.462, 0.048, 0.516, 0.904), accent=THEME['violet'])

    state_axis = figure.add_axes([0.088, 0.148, 0.334, 0.744])
    bit_axis = figure.add_axes([0.520, 0.148, 0.438, 0.744])

    calls_axis = np.arange(1, len(states) + 1)
    normalized = states.astype(np.float64) / float(1 << 48)
    state_axis.plot(
        calls_axis, normalized, color=THEME['cyan'], linewidth=1.25,
        alpha=0.62, zorder=2,
    )
    state_axis.scatter(
        calls_axis, normalized, c=THEME['amber'], s=30,
        edgecolors=THEME['canvas'], linewidths=0.45, zorder=3,
    )
    state_axis.set_xlim(0.2, len(states) + 0.8)
    state_axis.set_ylim(-0.04, 1.04)
    state_axis.set_xticks([1, 16, 32, 48, 64])
    state_axis.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    state_axis.set_xlabel('Call', fontsize=9.0, labelpad=5)
    state_axis.set_ylabel(r'$X_n / 2^{48}$', fontsize=9.5, labelpad=5)
    state_axis.set_facecolor(THEME['card'])
    state_axis.grid(color=THEME['grid'], alpha=0.52, linewidth=0.65)
    state_axis.set_axisbelow(True)
    for side in ('top', 'right'):
        state_axis.spines[side].set_visible(False)
    for side in ('bottom', 'left'):
        state_axis.spines[side].set_color(THEME['inner_border'])
        state_axis.spines[side].set_linewidth(0.95)
    state_axis.tick_params(colors=THEME['muted'], labelsize=8.2, length=3.0, width=0.7)

    bit_axis.imshow(
        bit_rows, aspect='auto', interpolation='nearest', origin='upper',
        cmap=ListedColormap(['#151E2E', '#C084FC']),
        vmin=0, vmax=1, zorder=1,
    )
    bit_axis.set_xticks(np.arange(-0.5, 48, 1), minor=True)
    bit_axis.set_yticks(np.arange(-0.5, 24, 1), minor=True)
    bit_axis.grid(which='minor', color=THEME['canvas'], linewidth=0.55, alpha=0.55, zorder=2)
    bit_axis.tick_params(which='minor', length=0)

    bit_axis.axvspan(-0.5, 15.5, facecolor=THEME['cyan'], alpha=0.14, zorder=3)
    bit_axis.axvline(15.5, color=THEME['cyan'], linewidth=2.0, alpha=0.95, zorder=4)

    bit_axis.set_xticks([0, 7, 15, 23, 31, 39, 47])
    bit_axis.set_xticklabels(['47', '40', '32', '24', '16', '8', '0'])
    bit_axis.set_yticks([0, 5, 11, 17, 23])
    bit_axis.set_yticklabels(['1', '6', '12', '18', '24'])
    bit_axis.set_xlabel('Bit', fontsize=9.0, labelpad=5)
    bit_axis.set_ylabel('Call', fontsize=9.0, labelpad=5)
    style_map_axis(bit_axis, show_ticks=True, tick_size=8.2)
    bit_axis.set_facecolor('#151E2E')

    figure.savefig(save_path, dpi=dpi, facecolor=THEME['canvas'])
    plt.close(figure)
    return str(save_path)


def create_brownian_composition_figure(save_path, dpi=200, seed=42):
    """Show four color-keyed spatial octaves, their sum, and true-scale z=0 slice."""
    coordinates = np.linspace(-3.2, 3.2, 261)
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
    combined = np.sum(octaves, axis=0)

    # Display each octave normalized to [-1, 1] for 2D legibility while keeping
    # the 1D z = 0 slice in exact weighted amplitude.
    display_fields = [
        raw / max(float(np.max(np.abs(raw))), 1e-6) for raw in raw_octaves
    ]
    sum_max = max(float(np.max(np.abs(combined))), 1e-6)
    display_fields.append(combined / sum_max)

    octave_colors = (THEME['cyan'], THEME['amber'], THEME['coral'], THEME['violet'])
    card_accents = (
        THEME['cyan'], THEME['amber'], THEME['coral'],
        THEME['violet'], THEME['text'], THEME['teal'],
    )

    figure = create_card_figure(figsize=(13.4, 8.2))

    card_w = 0.3067
    card_h = 0.454
    col_x = (0.022, 0.3467, 0.6713)
    row_y = (0.514, 0.032)
    card_rects = [
        (col_x[col], row_y[row], card_w, card_h)
        for row in range(2)
        for col in range(3)
    ]

    for rect, accent in zip(card_rects, card_accents):
        add_card(figure, rect, accent=accent)

    for index, (rect, field) in enumerate(zip(card_rects[:5], display_fields)):
        cx, cy, cw, ch = rect
        axis = figure.add_axes([cx + 0.044, cy + 0.056, cw - 0.066, ch - 0.094])
        axis.imshow(
            field, extent=(-3.2, 3.2, -3.2, 3.2), origin='lower',
            cmap='coolwarm', vmin=-1.0, vmax=1.0,
            interpolation='bilinear', zorder=1,
        )
        if index == 4:
            axis.axhline(
                0.0, color='#F8FAFC', linewidth=0.95,
                linestyle=':', alpha=0.68, zorder=3,
            )
        axis.set_aspect('equal')
        axis.set_xticks([-3, 0, 3])
        axis.set_yticks([-3, 0, 3])
        axis.set_xlabel('x', fontsize=8.4, labelpad=2)
        axis.set_ylabel('z', fontsize=8.4, labelpad=2)
        style_map_axis(axis, show_ticks=True, tick_size=7.8)

    cx, cy, cw, ch = card_rects[5]
    profile_axis = figure.add_axes([cx + 0.058, cy + 0.060, cw - 0.080, ch - 0.100])
    center = len(coordinates) // 2
    for field, color in zip(octaves, octave_colors):
        profile_axis.plot(
            coordinates, field[center], linewidth=1.35, color=color,
            alpha=0.84, zorder=3,
        )
    profile_axis.plot(
        coordinates, combined[center], color=THEME['text'],
        linewidth=2.45, zorder=5,
    )
    profile_axis.axhline(0.0, color=THEME['inner_border'], linewidth=0.9, linestyle=':', zorder=2)
    profile_axis.set_xlim(-3.2, 3.2)
    profile_axis.set_xticks([-3, 0, 3])
    profile_axis.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    profile_axis.set_xlabel('x', fontsize=8.4, labelpad=2)
    profile_axis.set_ylabel('N(x, 0)', fontsize=8.4, labelpad=2)
    profile_axis.set_facecolor(THEME['card'])
    profile_axis.grid(color=THEME['grid'], alpha=0.50, linewidth=0.65)
    profile_axis.set_axisbelow(True)
    for side in ('top', 'right'):
        profile_axis.spines[side].set_visible(False)
    for side in ('bottom', 'left'):
        profile_axis.spines[side].set_color(THEME['inner_border'])
        profile_axis.spines[side].set_linewidth(0.9)
    profile_axis.tick_params(colors=THEME['muted'], labelsize=7.8, length=3.0, width=0.7)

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
