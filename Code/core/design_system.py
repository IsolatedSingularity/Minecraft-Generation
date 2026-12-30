"""Unified Slate Card Design System for Minecraft Generation figures.

Aligns every Matplotlib visualization with the native vector SVG flow diagrams
and legend strips:
  - Deep midnight-slate canvas (#090C14) instead of flat black
  - Elevated rounded cards (#0F1624) with subtle hairline borders (#1E293B)
  - Bundled Gabarito sans-serif typography (zero DejaVu Sans fallback warnings)
  - Clean card headers positioned cleanly outside map/data surfaces
"""

from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch


_ROOT = Path(__file__).resolve().parents[2]
_FONTS_DIR = _ROOT / 'Viewer' / 'tools' / 'fonts'

THEME = {
    'canvas': '#090C14',
    'card': '#0F1624',
    'card_alt': '#131C2E',
    'card_border': '#1E293B',
    'inner_border': '#26344C',
    'grid': '#1E2A3F',
    'text': '#F1F5F9',
    'text_soft': '#CBD5E1',
    'muted': '#8A9BB3',
    'cyan': '#38BDF8',
    'teal': '#2DD4BF',
    'violet': '#A78BFA',
    'magenta': '#E879F9',
    'coral': '#FB7185',
    'amber': '#FBBF24',
    'green': '#4ADE80',
    'orange': '#FB923C',
    'end_stone': '#D6D7A8',
    'purpur': '#D946EF',
    'portal': '#2DD4BF',
}

# Canonical 13-status chunk pipeline palette shared 1:1 by Overworld, Nether,
# End spawn animations and Plots/legend_spawn_statuses.svg.
CHUNK_STATUS_SHORT = [
    'EMPTY', 'STARTS', 'REFS', 'BIOMES', 'NOISE', 'SURFACE', 'CARVE',
    'LIQUID', 'FEATURES', 'LIGHT', 'SPAWN', 'MAPS', 'FULL',
]
CHUNK_STATUS_COLORS = [
    '#0C1018',  # 0 EMPTY
    '#475569',  # 1 STRUCTURE_STARTS
    '#5E7059',  # 2 STRUCTURE_REFS
    '#65A30D',  # 3 BIOMES
    '#94A3B8',  # 4 NOISE
    '#B5945B',  # 5 SURFACE
    '#78716C',  # 6 CARVERS
    '#2563EB',  # 7 LIQUID_CARVERS
    '#22C55E',  # 8 FEATURES
    '#E2E8F0',  # 9 LIGHT
    '#F97316',  # 10 SPAWN
    '#38BDF8',  # 11 HEIGHTMAPS
    '#F8FAFC',  # 12 FULL
]


@lru_cache(maxsize=1)
def register_fonts():
    """Register bundled Gabarito TTF fonts with Matplotlib (cross-platform)."""
    loaded = False
    if _FONTS_DIR.is_dir():
        for name in ('Gabarito-Regular.ttf', 'Gabarito-Bold.ttf'):
            font_path = _FONTS_DIR / name
            if font_path.is_file():
                font_manager.fontManager.addfont(str(font_path))
                loaded = True
    return 'Gabarito' if loaded else 'DejaVu Sans'


def apply_design_system():
    """Configure Matplotlib rcParams to match the Slate Card design language."""
    primary_font = register_fonts()
    mpl.rcParams.update({
        'figure.facecolor': THEME['canvas'],
        'savefig.facecolor': THEME['canvas'],
        'axes.facecolor': THEME['card'],
        'axes.edgecolor': THEME['inner_border'],
        'axes.labelcolor': THEME['muted'],
        'axes.titlecolor': THEME['text'],
        'xtick.color': THEME['muted'],
        'ytick.color': THEME['muted'],
        'text.color': THEME['text'],
        'font.family': 'sans-serif',
        'font.sans-serif': [primary_font, 'Segoe UI', 'DejaVu Sans'],
        'font.monospace': ['Consolas', 'DejaVu Sans Mono', 'monospace'],
        'font.size': 10,
        'axes.linewidth': 0.9,
        'grid.color': THEME['grid'],
        'grid.alpha': 0.50,
        'grid.linewidth': 0.65,
        'legend.facecolor': THEME['card_alt'],
        'legend.edgecolor': THEME['card_border'],
        'legend.labelcolor': THEME['text'],
    })
    return primary_font


def create_card_figure(figsize=(12.8, 7.0), title=None, subtitle=None, eyebrow=None):
    """Create a deep-slate figure with a clean editorial top header."""
    apply_design_system()
    fig = mpl.pyplot.figure(figsize=figsize, facecolor=THEME['canvas'])
    if eyebrow:
        fig.text(
            0.032, 0.968, eyebrow.upper(),
            color=THEME['cyan'], fontsize=8.4, fontweight='bold',
            va='top', ha='left',
        )
    if title:
        fig.text(
            0.032, 0.942 if eyebrow else 0.962, title,
            color=THEME['text'], fontsize=16.5, fontweight='bold',
            va='top', ha='left',
        )
    if subtitle:
        fig.text(
            0.968, 0.940 if eyebrow else 0.958, subtitle,
            color=THEME['muted'], fontsize=9.6,
            va='top', ha='right',
        )
    return fig


def add_card(
    fig,
    rect,
    title=None,
    accent=None,
    right_label=None,
    facecolor=None,
    radius=0.016,
):
    """Draw an elevated rounded Slate Card container directly in figure coords.

    ``rect`` is ``(left, bottom, width, height)`` in figure fraction units.
    Returns a dict with the card patch and optional dynamic header text artists.
    """
    left, bottom, width, height = rect
    card = FancyBboxPatch(
        (left, bottom), width, height,
        boxstyle=f'round,pad=0.0,rounding_size={radius}',
        transform=fig.transFigure,
        facecolor=facecolor or THEME['card'],
        edgecolor=THEME['card_border'],
        linewidth=1.15,
        zorder=-2.0,
    )
    fig.add_artist(card)

    accent_color = accent or THEME['cyan']
    # Clean top accent bar inset inside the card's top border
    bar_pad = min(0.016, width * 0.04)
    bar_h = 0.0045
    bar = FancyBboxPatch(
        (left + bar_pad, bottom + height - bar_h - 0.003),
        max(0.02, width * 0.16), bar_h,
        boxstyle='round,pad=0.0,rounding_size=0.002',
        transform=fig.transFigure,
        facecolor=accent_color,
        edgecolor='none',
        alpha=0.92,
        zorder=-1.0,
    )
    fig.add_artist(bar)

    title_artist = None
    right_artist = None
    header_y = bottom + height - 0.024
    if title is not None:
        title_artist = fig.text(
            left + bar_pad, header_y, title,
            color=THEME['text'], fontsize=10.6, fontweight='bold',
            va='top', ha='left', zorder=2.0,
        )
    if right_label is not None:
        right_artist = fig.text(
            left + width - bar_pad, header_y, right_label,
            color=THEME['muted'], fontsize=9.0, family='monospace',
            va='top', ha='right', zorder=2.0,
        )
    return {
        'patch': card,
        'accent_bar': bar,
        'title': title_artist,
        'right_label': right_artist,
    }


def style_map_axis(ax, show_ticks=True, tick_size=7.5):
    """Apply clean, restrained framing to a map axis inside a Slate Card."""
    ax.set_zorder(2.0)
    ax.set_facecolor('#080B12')
    for spine in ax.spines.values():
        spine.set_color(THEME['inner_border'])
        spine.set_linewidth(0.9)
    if show_ticks:
        ax.tick_params(
            colors=THEME['muted'], labelsize=tick_size,
            length=3.0, width=0.7, pad=3,
        )
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    return ax
