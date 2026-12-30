"""Generate ultra-clean GitHub-native (880px) vector SVG legend strips.

Follows the Visual Minimalism & Zero-Text-Bloat Rule: legends contain ONLY
geometric markers, color swatches, or colorbars paired with concise labels
(zero header banners, zero right-hand explanation sentences, zero spacing prose).
"""

from html import escape
import math
from pathlib import Path

from .design_system import CHUNK_STATUS_COLORS, CHUNK_STATUS_SHORT
from .minecraft_visuals import NETHER_TERRAIN_CLASSES, OVERWORLD_BIOMES


SANS = "Gabarito, system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'Cascadia Code', 'SFMono-Regular', Consolas, monospace"

CARD = '#0F1624'
BORDER = '#1E293B'
DIVIDER = '#1E293B'
TEXT = '#F1F5F9'
MUTED = '#CBD5E1'


def _svg_card_shell(width, height, aria_label, accent):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(aria_label)}">',
        f'  <rect x="0.75" y="0.75" width="{width - 1.5}" height="{height - 1.5}" rx="12" '
        f'fill="{CARD}" stroke="{BORDER}" stroke-width="1.3"/>',
        f'  <rect x="18" y="0.75" width="64" height="3.0" rx="1.5" fill="{accent}"/>',
    ]


def _marker_svg(shape, cx, cy, color, r=6.2, stroke='#090C14'):
    """Draw an exact geometric SVG equivalent of Matplotlib scatter markers."""
    if shape == 'o':
        return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" stroke="{stroke}" stroke-width="1.3"/>'
    if shape == 's':
        s = r * 1.75
        return (
            f'  <rect x="{cx - s / 2:.1f}" y="{cy - s / 2:.1f}" width="{s:.1f}" height="{s:.1f}" '
            f'rx="1.4" fill="{color}" stroke="{stroke}" stroke-width="1.3"/>'
        )
    if shape == '^':
        pts = f'{cx:.1f},{cy - r:.1f} {cx + r * 0.95:.1f},{cy + r * 0.85:.1f} {cx - r * 0.95:.1f},{cy + r * 0.85:.1f}'
        return f'  <polygon points="{pts}" fill="{color}" stroke="{stroke}" stroke-width="1.2"/>'
    if shape == 'v':
        pts = f'{cx - r * 0.95:.1f},{cy - r * 0.85:.1f} {cx + r * 0.95:.1f},{cy - r * 0.85:.1f} {cx:.1f},{cy + r:.1f}'
        return f'  <polygon points="{pts}" fill="{color}" stroke="{stroke}" stroke-width="1.2"/>'
    if shape == '>':
        pts = f'{cx - r * 0.85:.1f},{cy - r * 0.9:.1f} {cx + r:.1f},{cy:.1f} {cx - r * 0.85:.1f},{cy + r * 0.9:.1f}'
        return f'  <polygon points="{pts}" fill="{color}" stroke="{stroke}" stroke-width="1.2"/>'
    if shape == '<':
        pts = f'{cx + r * 0.85:.1f},{cy - r * 0.9:.1f} {cx - r:.1f},{cy:.1f} {cx + r * 0.85:.1f},{cy + r * 0.9:.1f}'
        return f'  <polygon points="{pts}" fill="{color}" stroke="{stroke}" stroke-width="1.2"/>'
    if shape == 'D':
        pts = f'{cx:.1f},{cy - r * 1.1:.1f} {cx + r * 1.1:.1f},{cy:.1f} {cx:.1f},{cy + r * 1.1:.1f} {cx - r * 1.1:.1f},{cy:.1f}'
        return f'  <polygon points="{pts}" fill="{color}" stroke="{stroke}" stroke-width="1.3"/>'
    if shape == 'h':
        pts = ' '.join(
            f'{cx + r * 1.05 * math.cos(math.radians(60 * k + 30)):.1f},'
            f'{cy + r * 1.05 * math.sin(math.radians(60 * k + 30)):.1f}'
            for k in range(6)
        )
        return f'  <polygon points="{pts}" fill="{color}" stroke="{stroke}" stroke-width="1.2"/>'
    if shape == 'P':
        a, b = r * 0.38, r * 1.02
        pts = (
            f'{cx - a:.1f},{cy - b:.1f} {cx + a:.1f},{cy - b:.1f} {cx + a:.1f},{cy - a:.1f} '
            f'{cx + b:.1f},{cy - a:.1f} {cx + b:.1f},{cy + a:.1f} {cx + a:.1f},{cy + a:.1f} '
            f'{cx + a:.1f},{cy + b:.1f} {cx - a:.1f},{cy + b:.1f} {cx - a:.1f},{cy + a:.1f} '
            f'{cx - b:.1f},{cy + a:.1f} {cx - b:.1f},{cy - a:.1f} {cx - a:.1f},{cy - a:.1f}'
        )
        return f'  <polygon points="{pts}" fill="{color}" stroke="{stroke}" stroke-width="1.1"/>'
    if shape == 'X':
        d = r * 0.9
        return (
            f'  <g stroke="{color}" stroke-width="2.6" stroke-linecap="round">'
            f'<line x1="{cx - d:.1f}" y1="{cy - d:.1f}" x2="{cx + d:.1f}" y2="{cy + d:.1f}"/>'
            f'<line x1="{cx + d:.1f}" y1="{cy - d:.1f}" x2="{cx - d:.1f}" y2="{cy + d:.1f}"/>'
            f'</g>'
        )
    if shape == 'x':
        d = r * 0.78
        return (
            f'  <g stroke="{color}" stroke-width="2.1" stroke-linecap="round">'
            f'<line x1="{cx - d:.1f}" y1="{cy - d:.1f}" x2="{cx + d:.1f}" y2="{cy + d:.1f}"/>'
            f'<line x1="{cx + d:.1f}" y1="{cy - d:.1f}" x2="{cx - d:.1f}" y2="{cy + d:.1f}"/>'
            f'</g>'
        )
    if shape == '*':
        coords = []
        for k in range(10):
            rad = r * 1.15 if k % 2 == 0 else r * 0.48
            ang = math.radians(-90 + 36 * k)
            coords.append(f'{cx + rad * math.cos(ang):.1f},{cy + rad * math.sin(ang):.1f}')
        return f'  <polygon points="{" ".join(coords)}" fill="{color}" stroke="{stroke}" stroke-width="1.0"/>'
    return ''


def build_spawn_status_legend():
    w, h = 880, 86
    lines = _svg_card_shell(w, h, 'Chunk generation status legend', '#38BDF8')
    col_w = (w - 44) / 6.0
    for idx in range(1, 13):
        pos = idx - 1
        row = pos // 6
        col = pos % 6
        x = 24 + col * col_w
        y = 22 + row * 32
        swatch = CHUNK_STATUS_COLORS[idx]
        stroke = '#38BDF8' if idx == 12 else '#334155'
        lines.append(
            f'  <rect x="{x:.1f}" y="{y:.1f}" width="18" height="14" rx="3.5" '
            f'fill="{swatch}" stroke="{stroke}" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{x + 26:.1f}" y="{y + 11.2:.1f}" fill="{TEXT}" '
            f'font-family="{SANS}" font-size="12.2" font-weight="600">{CHUNK_STATUS_SHORT[idx]}</text>'
        )
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


def build_overworld_legend():
    w, h = 880, 158
    lines = _svg_card_shell(w, h, 'Overworld structures and biome legend', '#38BDF8')
    structures = [
        ('o', '#FACC15', 'Village'),
        ('^', '#FB923C', 'Desert pyramid'),
        ('v', '#4ADE80', 'Jungle pyramid'),
        ('s', '#A3E635', 'Swamp hut'),
        ('P', '#F43F5E', 'Pillager outpost'),
        ('h', '#E2E8F0', 'Igloo'),
        ('>', '#60A5FA', 'Shipwreck'),
        ('<', '#38BDF8', 'Ocean ruin'),
        ('*', '#E879F9', 'Ruined portal'),
        ('X', '#22D3EE', 'Ocean monument'),
        ('D', '#C084FC', 'Woodland mansion'),
        ('x', '#94A3B8', 'Rejected'),
    ]
    col_w = (w - 44) / 4.0
    for i, (shape, color, label) in enumerate(structures):
        row = i // 4
        col = i % 4
        x = 26 + col * col_w
        y = 26 + row * 26
        lines.append(_marker_svg(shape, x + 7, y, color, r=6.0))
        lines.append(
            f'  <text x="{x + 22:.1f}" y="{y + 4.2:.1f}" fill="{TEXT}" '
            f'font-family="{SANS}" font-size="12.0" font-weight="600">{escape(label)}</text>'
        )

    lines.append(f'  <line x1="22" y1="96" x2="{w - 22}" y2="96" stroke="{DIVIDER}" stroke-width="1"/>')
    biome_keys = [
        'deep_water', 'water', 'shore', 'plains', 'forest',
        'dark_forest', 'taiga', 'swamp', 'snowy_tundra', 'mountains',
    ]
    b_col_w = (w - 44) / 5.0
    for i, key in enumerate(biome_keys):
        b = OVERWORLD_BIOMES[key]
        row = i // 5
        col = i % 5
        x = 24 + col * b_col_w
        y = 115 + row * 25
        lines.append(
            f'  <rect x="{x:.1f}" y="{y - 6:.1f}" width="16" height="12" rx="3" '
            f'fill="{b.base_color}" stroke="#334155" stroke-width="0.9"/>'
        )
        lines.append(
            f'  <text x="{x + 23:.1f}" y="{y + 4:.1f}" fill="{MUTED}" '
            f'font-family="{SANS}" font-size="11.5">{escape(b.label)}</text>'
        )
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


def build_nether_legend():
    w, h = 880, 96
    lines = _svg_card_shell(w, h, 'Nether structures and biome legend', '#FBBF24')
    items = [
        ('s', '#FF4D6D', '#F8FAFC', 'Nether fortress'),
        ('D', '#FBBF24', '#090C14', 'Bastion'),
        ('x', '#FB7185', '#FB7185', 'Bastion rejected'),
        ('*', '#C084FC', '#090C14', 'Ruined portal'),
    ]
    col_w = (w - 44) / 4.0
    for i, (shape, color, stroke, label) in enumerate(items):
        x = 26 + i * col_w
        y = 28
        lines.append(_marker_svg(shape, x + 7, y, color, r=6.3, stroke=stroke))
        lines.append(
            f'  <text x="{x + 22:.1f}" y="{y + 4.2:.1f}" fill="{TEXT}" '
            f'font-family="{SANS}" font-size="12.2" font-weight="600">{escape(label)}</text>'
        )

    lines.append(f'  <line x1="22" y1="49" x2="{w - 22}" y2="49" stroke="{DIVIDER}" stroke-width="1"/>')
    n_items = list(NETHER_TERRAIN_CLASSES.items())
    b_col_w = (w - 44) / 6.0
    for i, (_, biome) in enumerate(n_items):
        x = 22 + i * b_col_w
        y = 71
        label = 'Lava sea' if 'Lava' in biome.label else biome.label
        lines.append(
            f'  <rect x="{x:.1f}" y="{y - 7:.1f}" width="16" height="14" rx="3" '
            f'fill="{biome.base_color}" stroke="#334155" stroke-width="0.9"/>'
        )
        lines.append(
            f'  <text x="{x + 22:.1f}" y="{y + 4:.1f}" fill="{MUTED}" '
            f'font-family="{SANS}" font-size="11.2">{escape(label)}</text>'
        )
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


def build_end_legend():
    w, h = 880, 96
    lines = _svg_card_shell(w, h, 'End City and terrain legend', '#D946EF')
    items = [
        ('s', '#D946EF', '#F8FAFC', 'End City'),
        ('x', '#FB7185', '#FB7185', 'Rejected'),
        ('D', '#2DD4BF', '#090C14', 'Outer gateway'),
        ('o', '#FBBF24', '#090C14', 'Height sample'),
    ]
    col_w = (w - 44) / 4.0
    for i, (shape, color, stroke, label) in enumerate(items):
        x = 26 + i * col_w
        y = 28
        lines.append(_marker_svg(shape, x + 7, y, color, r=6.2, stroke=stroke))
        lines.append(
            f'  <text x="{x + 22:.1f}" y="{y + 4.2:.1f}" fill="{TEXT}" '
            f'font-family="{SANS}" font-size="12.2" font-weight="600">{escape(label)}</text>'
        )

    lines.append(f'  <line x1="22" y1="49" x2="{w - 22}" y2="49" stroke="{DIVIDER}" stroke-width="1"/>')
    lines.append(
        '  <rect x="26" y="64" width="18" height="14" rx="3" fill="#D8D7A4" stroke="#64748B" stroke-width="0.9"/>'
        f'  <text x="52" y="75" fill="{MUTED}" font-family="{SANS}" font-size="11.5">End stone</text>'
    )
    lines.append(
        '  <line x1="200" y1="71" x2="234" y2="71" stroke="#D6D7A8" stroke-width="1.8" stroke-dasharray="5 3"/>'
        f'  <text x="242" y="75" fill="{MUTED}" font-family="{SANS}" font-size="11.5">Void gulf</text>'
    )
    lines.append(
        '  <line x1="380" y1="71" x2="414" y2="71" stroke="#F8FAFC" stroke-width="1.8"/>'
        f'  <text x="422" y="75" fill="{MUTED}" font-family="{SANS}" font-size="11.5">Y = 60 contour</text>'
    )
    lines.append(
        '  <defs><linearGradient id="endViridis" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#440154"/>'
        '<stop offset="35%" stop-color="#31688E"/>'
        '<stop offset="70%" stop-color="#35B779"/>'
        '<stop offset="100%" stop-color="#FDE725"/>'
        '</linearGradient></defs>'
        '  <rect x="676" y="64" width="128" height="13" rx="3" fill="url(#endViridis)" stroke="#334155" stroke-width="0.8"/>'
        f'  <text x="668" y="74.5" text-anchor="end" fill="{MUTED}" font-family="{MONO}" font-size="10.2">Y=20</text>'
        f'  <text x="812" y="74.5" fill="{MUTED}" font-family="{MONO}" font-size="10.2">Y=80</text>'
    )
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


def build_lcg_legend():
    w, h = 880, 56
    lines = _svg_card_shell(w, h, 'Java 48-bit LCG hardware register and phase space legend', '#38BDF8')
    y = 31.0
    # 1. Returned high bit (47..32)
    lines.append(
        f'  <circle cx="31" cy="{y:.1f}" r="8.5" fill="#38BDF8" fill-opacity="0.20"/>'
        f'  <rect x="25.5" y="{y - 5.5:.1f}" width="11" height="11" rx="2" fill="#38BDF8"/>'
        f'  <text x="46" y="{y + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="11.8" font-weight="600">Returned (47..32)</text>'
    )
    # 2. Internal bit (31..4)
    lines.append(
        f'  <rect x="196" y="{y - 5.5:.1f}" width="11" height="11" rx="2" fill="#768BB4"/>'
        f'  <text x="215" y="{y + 4.2:.1f}" fill="{MUTED}" font-family="{SANS}" font-size="11.8" font-weight="600">Internal (31..4)</text>'
    )
    # 3. Periodic low bit (3..0)
    lines.append(
        f'  <circle cx="352" cy="{y:.1f}" r="8.5" fill="#FB7185" fill-opacity="0.22"/>'
        f'  <rect x="346.5" y="{y - 5.5:.1f}" width="11" height="11" rx="2" fill="#FB7185"/>'
        f'  <text x="367" y="{y + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="11.8" font-weight="600">Low bit (3..0)</text>'
    )
    # 4. Bit 0 socket
    lines.append(
        f'  <rect x="492" y="{y - 5.5:.1f}" width="11" height="11" rx="2" fill="#132338" stroke="#334155" stroke-width="0.9"/>'
        f'  <text x="511" y="{y + 4.2:.1f}" fill="{MUTED}" font-family="{SANS}" font-size="11.8" font-weight="600">Bit 0</text>'
    )
    # 5. High-bit pair
    lines.append(
        f'  <circle cx="590" cy="{y - 3:.1f}" r="2.2" fill="#38BDF8"/>'
        f'  <circle cx="597" cy="{y + 2:.1f}" r="2.2" fill="#38BDF8"/>'
        f'  <circle cx="592" cy="{y + 4:.1f}" r="2.2" fill="#38BDF8"/>'
        f'  <circle cx="598" cy="{y - 4:.1f}" r="2.2" fill="#38BDF8"/>'
        f'  <text x="609" y="{y + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="11.8" font-weight="600">High-bit pairs</text>'
    )
    # 6. Low-bit cycle
    lines.append(
        f'  <line x1="734" y1="{y + 3:.1f}" x2="746" y2="{y - 3:.1f}" stroke="#FB7185" stroke-width="1.4" stroke-opacity="0.7"/>'
        f'  <circle cx="734" cy="{y + 3:.1f}" r="3.4" fill="#FB7185" stroke="#F8FAFC" stroke-width="0.9"/>'
        f'  <circle cx="746" cy="{y - 3:.1f}" r="3.4" fill="#FB7185" stroke="#F8FAFC" stroke-width="0.9"/>'
        f'  <text x="758" y="{y + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="11.8" font-weight="600">16-state cycle</text>'
    )
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


def build_brownian_legend():
    w, h = 880, 92
    lines = _svg_card_shell(w, h, 'Brownian noise octaves and topographic elevation legend', '#2DD4BF')
    series = [
        ('#38BDF8', 2.4, 'Octave 0 (1x)'),
        ('#2DD4BF', 2.4, 'Octave 1 (1/2)'),
        ('#4ADE80', 2.4, 'Octave 2 (1/4)'),
        ('#FBBF24', 2.4, 'Octave 3 (1/8)'),
        ('#F8FAFC', 3.4, '4-octave sum'),
    ]
    col_w = (w - 44) / 5.0
    for i, (color, sw, label) in enumerate(series):
        x = 24 + i * col_w
        y = 28.0
        lines.append(
            f'  <line x1="{x:.1f}" y1="{y:.1f}" x2="{x + 22:.1f}" y2="{y:.1f}" '
            f'stroke="{color}" stroke-width="{sw:.1f}" stroke-linecap="round"/>'
        )
        lines.append(
            f'  <text x="{x + 30:.1f}" y="{y + 4.2:.1f}" fill="{TEXT}" '
            f'font-family="{SANS}" font-size="12.0" font-weight="600">{escape(label)}</text>'
        )

    lines.append(f'  <line x1="22" y1="48" x2="{w - 22}" y2="48" stroke="{DIVIDER}" stroke-width="1"/>')
    lines.append(
        '  <defs><linearGradient id="topoGrad" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#07111F"/>'
        '<stop offset="28%" stop-color="#145870"/>'
        '<stop offset="49%" stop-color="#1D8498"/>'
        '<stop offset="51%" stop-color="#1D5E4A"/>'
        '<stop offset="72%" stop-color="#7EA86A"/>'
        '<stop offset="92%" stop-color="#D9D6AE"/>'
        '<stop offset="100%" stop-color="#F5F4E6"/>'
        '</linearGradient></defs>'
    )
    lines.append(
        f'  <text x="116" y="73.5" text-anchor="end" fill="{MUTED}" font-family="{SANS}" font-size="11.4">Ocean (-1)</text>'
        '  <rect x="126" y="63" width="320" height="13" rx="3.5" fill="url(#topoGrad)" stroke="#334155" stroke-width="0.9"/>'
        f'  <text x="456" y="73.5" fill="{MUTED}" font-family="{SANS}" font-size="11.4">Highland (+1)</text>'
        f'  <line x1="572" y1="69.5" x2="600" y2="69.5" stroke="#7DD3FC" stroke-width="1.8"/>'
        f'  <text x="608" y="73.5" fill="{MUTED}" font-family="{SANS}" font-size="11.4">Sea level (0)</text>'
        f'  <line x1="726" y1="69.5" x2="754" y2="69.5" stroke="#F8FAFC" stroke-width="1.6" stroke-dasharray="3 3"/>'
        f'  <text x="762" y="73.5" fill="{MUTED}" font-family="{SANS}" font-size="11.4">z = 0 slice</text>'
    )
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


def build_strongholds_legend():
    w, h = 880, 96
    lines = _svg_card_shell(w, h, 'Stronghold rings and biome search legend', '#2DD4BF')
    # Row 1: markers
    y1 = 28.0
    lines.append(_marker_svg('o', 34, y1, '#2DD4BF', r=6.0, stroke='#F1F5F9'))
    lines.append(f'  <text x="49" y="{y1 + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="12.0" font-weight="600">Ring candidate</text>')

    lines.append(
        f'  <circle cx="238" cy="{y1:.1f}" r="6.8" fill="none" stroke="#E2E8F0" stroke-width="1.7" stroke-dasharray="3.5 2.5"/>'
        f'  <text x="254" y="{y1 + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="12.0" font-weight="600">112m biome search</text>'
    )

    lines.append(_marker_svg('D', 466, y1, '#FBBF24', r=6.0, stroke='#090C14'))
    lines.append(f'  <text x="481" y="{y1 + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="12.0" font-weight="600">Relocated stronghold</text>')

    lines.append(_marker_svg('*', 706, y1, '#F1F5F9', r=6.6, stroke='#2DD4BF'))
    lines.append(f'  <text x="722" y="{y1 + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="12.0" font-weight="600">World origin</text>')

    lines.append(f'  <line x1="22" y1="49" x2="{w - 22}" y2="49" stroke="{DIVIDER}" stroke-width="1"/>')
    rings = [
        ('#2DD4BF', 'R1 (3)'),
        ('#22D3EE', 'R2 (6)'),
        ('#38BDF8', 'R3 (10)'),
        ('#60A5FA', 'R4 (15)'),
        ('#81B8F8', 'R5 (21)'),
        ('#A5CEF9', 'R6 (28)'),
        ('#C8E1FA', 'R7 (36)'),
        ('#E2EEFA', 'R8 (9)'),
    ]
    col_w = (w - 44) / 8.0
    for i, (color, label) in enumerate(rings):
        x = 24 + i * col_w
        y = 71.0
        lines.append(
            f'  <rect x="{x:.1f}" y="{y - 6.5:.1f}" width="14" height="13" rx="3" '
            f'fill="{color}" stroke="#090C14" stroke-width="0.9"/>'
        )
        lines.append(
            f'  <text x="{x + 20:.1f}" y="{y + 4.0:.1f}" fill="{MUTED}" '
            f'font-family="{SANS}" font-size="11.4" font-weight="600">{label}</text>'
        )
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


def build_end_overview_legend():
    w, h = 880, 56
    lines = _svg_card_shell(w, h, 'End dimension overview legend', '#D6D7A8')
    y = 31.0
    # 1. End stone
    lines.append(
        f'  <rect x="24" y="{y - 7:.1f}" width="16" height="14" rx="3" fill="#D6D7A8" stroke="#475569" stroke-width="0.9"/>'
        f'  <text x="48" y="{y + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="12.0" font-weight="600">End stone</text>'
    )
    # 2. Void
    lines.append(
        f'  <rect x="164" y="{y - 7:.1f}" width="16" height="14" rx="3" fill="#06080F" stroke="#475569" stroke-width="1.0"/>'
        f'  <text x="188" y="{y + 4.2:.1f}" fill="{MUTED}" font-family="{SANS}" font-size="12.0" font-weight="600">Void</text>'
    )
    # 3. Obsidian spike
    lines.append(
        f'  <circle cx="286" cy="{y:.1f}" r="6.8" fill="#2A1E3B" stroke="#A78BFA" stroke-width="1.2"/>'
        f'  <circle cx="286" cy="{y:.1f}" r="2.4" fill="#F4ECFF"/>'
        f'  <text x="302" y="{y + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="12.0" font-weight="600">Obsidian spike</text>'
    )
    # 4. Exit gateway
    lines.append(_marker_svg('s', 458, y, '#38BDF8', r=5.4, stroke='#F1F5F9'))
    lines.append(f'  <text x="473" y="{y + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="12.0" font-weight="600">Gateway</text>')
    # 5. 1,024m void gulf
    lines.append(
        f'  <line x1="578" y1="{y:.1f}" x2="608" y2="{y:.1f}" stroke="#D6D7A8" stroke-width="1.8" stroke-dasharray="5 3"/>'
        f'  <text x="616" y="{y + 4.2:.1f}" fill="{MUTED}" font-family="{SANS}" font-size="12.0" font-weight="600">1,024m gulf</text>'
    )
    # 6. Origin
    lines.append(_marker_svg('D', 754, y, '#2DD4BF', r=5.8, stroke='#F1F5F9'))
    lines.append(f'  <text x="769" y="{y + 4.2:.1f}" fill="{TEXT}" font-family="{SANS}" font-size="12.0" font-weight="600">Origin (0, 0)</text>')
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


LEGEND_BUILDERS = {
    'legend_lcg_bits.svg': build_lcg_legend,
    'legend_brownian_noise.svg': build_brownian_legend,
    'legend_spawn_statuses.svg': build_spawn_status_legend,
    'legend_overworld_structures.svg': build_overworld_legend,
    'legend_nether_structures.svg': build_nether_legend,
    'legend_strongholds.svg': build_strongholds_legend,
    'legend_end_overview.svg': build_end_overview_legend,
    'legend_end_structures.svg': build_end_legend,
}


def create_svg_legends(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, builder in LEGEND_BUILDERS.items():
        path = output_dir / name
        path.write_text(builder(), encoding='utf-8', newline='\n')
        outputs.append(str(path))
    return outputs
