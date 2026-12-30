"""Unified Slate Card Design System for Minecraft Generation figures.

Enforces the project's Visual Minimalism & Zero-Text-Bloat Rule:
  - Deep midnight-slate canvas (#090C14) instead of flat black
  - Elevated rounded Slate Cards (#0F1624) with subtle hairline borders (#1E293B)
  - Bundled Gabarito sans-serif typography (zero DejaVu Sans fallback warnings)
  - Zero baked-in figure titles, eyebrows, subtitles, card headers, counters,
    status banners, or legends inside animated plots (prose lives in README.md;
    legends live in standalone 880px vector SVG strips)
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
# End chunk-preparation animations and Plots/legend_spawn_statuses.svg.
CHUNK_STATUS_SHORT = [
    'Empty', 'Starts', 'Refs', 'Biomes', 'Noise', 'Surface', 'Carvers',
    'Liquid', 'Features', 'Light', 'Spawn', 'Heightmaps', 'Full',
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


def create_card_figure(figsize=(12.2, 6.2)):
    """Create a clean, headerless deep-slate figure canvas."""
    apply_design_system()
    return mpl.pyplot.figure(figsize=figsize, facecolor=THEME['canvas'])


def add_card(
    fig,
    rect,
    accent=None,
    facecolor=None,
    radius=0.016,
    show_accent_bar=True,
):
    """Draw a clean, text-free elevated rounded Slate Card in figure coords."""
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

    bar = None
    if show_accent_bar:
        accent_color = accent or THEME['cyan']
        bar_pad = min(0.016, width * 0.04)
        bar_h = 0.0048
        bar = FancyBboxPatch(
            (left + bar_pad, bottom + height - bar_h - 0.003),
            max(0.022, width * 0.14), bar_h,
            boxstyle='round,pad=0.0,rounding_size=0.002',
            transform=fig.transFigure,
            facecolor=accent_color,
            edgecolor='none',
            alpha=0.90,
            zorder=-1.0,
        )
        fig.add_artist(bar)
    return {'patch': card, 'accent_bar': bar}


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
