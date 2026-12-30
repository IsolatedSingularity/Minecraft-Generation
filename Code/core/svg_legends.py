"""Generate crisp GitHub-native vector SVG legend strips matching the flow SVGs.

By keeping legends out of animated GIFs and rendering them as dedicated 880px
vector SVG cards directly below each figure in README.md, animations stay clean
and uncluttered while legends remain razor-sharp at any zoom level.
"""

from html import escape
from pathlib import Path

from .design_system import CHUNK_STATUS_COLORS, CHUNK_STATUS_SHORT
from .minecraft_visuals import NETHER_TERRAIN_CLASSES, OVERWORLD_BIOMES


SANS = "Gabarito, system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'Cascadia Code', 'SFMono-Regular', Consolas, monospace"

BG = '#090C14'
CARD = '#0F1624'
BORDER = '#1E293B'
DIVIDER = '#1E293B'
TEXT = '#F1F5F9'
MUTED = '#94A3B8'


def _svg_shell(width, height, aria_label, header_left, header_right, accent):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(aria_label)}">',
        f'  <rect x="0.75" y="0.75" width="{width - 1.5}" height="{height - 1.5}" rx="12" '
        f'fill="{CARD}" stroke="{BORDER}" stroke-width="1.3"/>',
        f'  <rect x="18" y="0.75" width="76" height="3.2" rx="1.6" fill="{accent}"/>',
        f'  <text x="20" y="25" fill="{TEXT}" font-family="{SANS}" '
        f'font-size="11.5" font-weight="700" letter-spacing="0.8">{escape(header_left)}</text>',
        f'  <text x="{width - 20}" y="25" text-anchor="end" fill="{MUTED}" '
        f'font-family="{MONO}" font-size="10.2">{escape(header_right)}</text>',
        f'  <line x1="20" y1="35" x2="{width - 20}" y2="35" stroke="{DIVIDER}" stroke-width="1"/>',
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
        import math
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
        import math
        coords = []
        for k in range(10):
            rad = r * 1.15 if k % 2 == 0 else r * 0.48
            ang = math.radians(-90 + 36 * k)
            coords.append(f'{cx + rad * math.cos(ang):.1f},{cy + rad * math.sin(ang):.1f}')
        return f'  <polygon points="{" ".join(coords)}" fill="{color}" stroke="{stroke}" stroke-width="1.0"/>'
    return ''


def build_spawn_status_legend():
    w, h = 880, 126
    lines = _svg_shell(
        w, h,
        'Chunk status pipeline legend',
        'CHUNK GENERATION STATUS KEY  (13 ORDERED JAVA 1.16.1 STAGES)',
        'CYAN BOX = 21x21 START TICKET (FULL)  ·  OUTER HALO = DEPENDENCIES',
        '#38BDF8',
    )
    # 2 clean rows of 6 statuses (1..12; EMPTY is dark void)
    col_w = (w - 40) / 6.0
    for idx in range(1, 13):
        pos = idx - 1
        row = pos // 6
        col = pos % 6
        x = 20 + col * col_w
        y = 54 + row * 34
        swatch = CHUNK_STATUS_COLORS[idx]
        stroke = '#38BDF8' if idx == 12 else '#334155'
        lines.append(
            f'  <rect x="{x:.1f}" y="{y:.1f}" width="18" height="14" rx="3.5" '
            f'fill="{swatch}" stroke="{stroke}" stroke-width="1.2"/>'
        )
        lines.append(
            f'  <text x="{x + 25:.1f}" y="{y + 11:.1f}" fill="{TEXT}" '
            f'font-family="{SANS}" font-size="11.5" font-weight="700">{CHUNK_STATUS_SHORT[idx]}</text>'
        )
        lines.append(
            f'  <text x="{x + 92:.1f}" y="{y + 10.5:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="9.5">#{idx:02d}</text>'
        )
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


def build_overworld_legend():
    w, h = 880, 212
    lines = _svg_shell(
        w, h,
        'Overworld structure placement legend',
        'OVERWORLD STRUCTURES & BIOMES',
        'SOLID = VIABLE START  ·  FAINT X = BIOME REJECTED  ·  U = UNIFORM  ·  T = TRIANGULAR',
        '#38BDF8',
    )
    structures = [
        ('o', '#FACC15', 'Village', '32/8 U'),
        ('^', '#FB923C', 'Desert pyramid', '32/8 U'),
        ('v', '#4ADE80', 'Jungle pyramid', '32/8 U'),
        ('s', '#A3E635', 'Swamp hut', '32/8 U'),
        ('P', '#F43F5E', 'Pillager outpost', '32/8 U'),
        ('h', '#E2E8F0', 'Igloo', '32/8 U'),
        ('>', '#60A5FA', 'Shipwreck', '24/4 U'),
        ('<', '#38BDF8', 'Ocean ruin', '20/8 U'),
        ('*', '#E879F9', 'Ruined portal', '40/15 U'),
        ('X', '#22D3EE', 'Ocean monument', '32/5 T'),
        ('D', '#C084FC', 'Woodland mansion', '80/20 T'),
        ('x', '#94A3B8', 'Rejected candidate', 'biome gate'),
    ]
    col_w = (w - 40) / 4.0
    for i, (shape, color, label, tag) in enumerate(structures):
        row = i // 4
        col = i % 4
        x = 24 + col * col_w
        y = 58 + row * 28
        lines.append(_marker_svg(shape, x + 7, y, color, r=6.0))
        lines.append(
            f'  <text x="{x + 21:.1f}" y="{y + 4:.1f}" fill="{TEXT}" '
            f'font-family="{SANS}" font-size="11.5" font-weight="600">{escape(label)}</text>'
        )
        lines.append(
            f'  <text x="{x + col_w - 16:.1f}" y="{y + 3.5:.1f}" text-anchor="end" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="9.5">{escape(tag)}</text>'
        )

    lines.append(f'  <line x1="20" y1="138" x2="{w - 20}" y2="138" stroke="{DIVIDER}" stroke-width="1"/>')
    biome_keys = [
        'deep_water', 'water', 'shore', 'plains', 'forest',
        'dark_forest', 'taiga', 'swamp', 'snowy_tundra', 'mountains',
    ]
    b_col_w = (w - 40) / 5.0
    for i, key in enumerate(biome_keys):
        b = OVERWORLD_BIOMES[key]
        row = i // 5
        col = i % 5
        x = 22 + col * b_col_w
        y = 156 + row * 26
        lines.append(
            f'  <rect x="{x:.1f}" y="{y - 6:.1f}" width="16" height="12" rx="3" '
            f'fill="{b.base_color}" stroke="#334155" stroke-width="0.9"/>'
        )
        lines.append(
            f'  <text x="{x + 23:.1f}" y="{y + 4:.1f}" fill="{MUTED}" '
            f'font-family="{SANS}" font-size="11.0">{escape(b.label)}</text>'
        )
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


def build_nether_legend():
    w, h = 880, 152
    lines = _svg_shell(
        w, h,
        'Nether structure placement legend',
        'NETHER STRUCTURES, GRIDS & MULTI-NOISE BIOMES',
        'SOLID GOLD GRID = 27x27 SHARED (23x23 WINDOW)  ·  DOTTED VIOLET = 25x25 PORTALS',
        '#FBBF24',
    )
    items = [
        ('s', '#FF4D6D', '#F8FAFC', 'Nether fortress', 'roll 0..1 · 5/5'),
        ('D', '#FBBF24', '#090C14', 'Bastion (viable)', 'roll 2..4 · 4/5'),
        ('x', '#FB7185', '#FB7185', 'Bastion rejected', 'Basalt deltas'),
        ('*', '#C084FC', '#090C14', 'Ruined portal', '25/10 grid'),
    ]
    col_w = (w - 40) / 4.0
    for i, (shape, color, stroke, label, tag) in enumerate(items):
        x = 24 + i * col_w
        y = 60
        lines.append(_marker_svg(shape, x + 7, y, color, r=6.3, stroke=stroke))
        lines.append(
            f'  <text x="{x + 21:.1f}" y="{y + 1:.1f}" fill="{TEXT}" '
            f'font-family="{SANS}" font-size="11.6" font-weight="600">{escape(label)}</text>'
        )
        lines.append(
            f'  <text x="{x + 21:.1f}" y="{y + 15:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="9.5">{escape(tag)}</text>'
        )

    lines.append(f'  <line x1="20" y1="90" x2="{w - 20}" y2="90" stroke="{DIVIDER}" stroke-width="1"/>')
    n_items = list(NETHER_TERRAIN_CLASSES.items())
    b_col_w = (w - 40) / 6.0
    for i, (_, biome) in enumerate(n_items):
        x = 20 + i * b_col_w
        y = 116
        lines.append(
            f'  <rect x="{x:.1f}" y="{y - 7:.1f}" width="16" height="14" rx="3" '
            f'fill="{biome.base_color}" stroke="#334155" stroke-width="0.9"/>'
        )
        lines.append(
            f'  <text x="{x + 22:.1f}" y="{y + 4:.1f}" fill="{MUTED}" '
            f'font-family="{SANS}" font-size="10.8">{escape(biome.label)}</text>'
        )
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


def build_end_legend():
    w, h = 880, 146
    lines = _svg_shell(
        w, h,
        'End structure placement legend',
        'END CITIES, OUTER GATEWAYS & 4-CORNER HEIGHT GATE',
        '20x20 CHUNK GRID  ·  9x9 TRIANGULAR WINDOW  ·  PASS WHEN MIN(4 CORNERS) >= 60',
        '#D946EF',
    )
    items = [
        ('s', '#D946EF', '#F8FAFC', 'Qualified End City', 'H_min >= 60'),
        ('x', '#FB7185', '#FB7185', 'Rejected candidate', 'H_min < 60'),
        ('D', '#2DD4BF', '#090C14', 'Outer gateway (20)', 'R ~ 1,024m'),
        ('o', '#FBBF24', '#090C14', '4 rotated samples', '5-block corners'),
    ]
    col_w = (w - 40) / 4.0
    for i, (shape, color, stroke, label, tag) in enumerate(items):
        x = 24 + i * col_w
        y = 60
        lines.append(_marker_svg(shape, x + 7, y, color, r=6.2, stroke=stroke))
        lines.append(
            f'  <text x="{x + 21:.1f}" y="{y + 1:.1f}" fill="{TEXT}" '
            f'font-family="{SANS}" font-size="11.6" font-weight="600">{escape(label)}</text>'
        )
        lines.append(
            f'  <text x="{x + 21:.1f}" y="{y + 15:.1f}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="9.5">{escape(tag)}</text>'
        )

    lines.append(f'  <line x1="20" y1="88" x2="{w - 20}" y2="88" stroke="{DIVIDER}" stroke-width="1"/>')
    # Bottom strip: End stone swatch, Void gulf dashed line, H=60 white contour, and mini viridis height ramp
    lines.append(
        f'  <rect x="24" y="106" width="18" height="14" rx="3" fill="#D8D7A4" stroke="#64748B" stroke-width="0.9"/>'
        f'  <text x="49" y="117" fill="{MUTED}" font-family="{SANS}" font-size="11.0">Hillshaded End stone</text>'
    )
    lines.append(
        f'  <line x1="210" y1="113" x2="244" y2="113" stroke="#D6D7A8" stroke-width="1.8" stroke-dasharray="5 3"/>'
        f'  <text x="252" y="117" fill="{MUTED}" font-family="{SANS}" font-size="11.0">1,024-block void gulf</text>'
    )
    lines.append(
        f'  <line x1="418" y1="113" x2="452" y2="113" stroke="#F8FAFC" stroke-width="1.8"/>'
        f'  <text x="460" y="117" fill="{MUTED}" font-family="{SANS}" font-size="11.0">WORLD_SURFACE_WG = 60 contour</text>'
    )
    # Compact viridis ramp for active-region heightmap
    lines.append(
        '  <defs><linearGradient id="endViridis" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#440154"/>'
        '<stop offset="35%" stop-color="#31688E"/>'
        '<stop offset="70%" stop-color="#35B779"/>'
        '<stop offset="100%" stop-color="#FDE725"/>'
        '</linearGradient></defs>'
        '  <rect x="698" y="106" width="110" height="13" rx="3" fill="url(#endViridis)" stroke="#334155" stroke-width="0.8"/>'
        f'  <text x="692" y="116" text-anchor="end" fill="{MUTED}" font-family="{MONO}" font-size="9.6">Y=20</text>'
        f'  <text x="814" y="116" fill="{MUTED}" font-family="{MONO}" font-size="9.6">Y=80</text>'
    )
    lines.append('</svg>')
    return '\n'.join(lines) + '\n'


LEGEND_BUILDERS = {
    'legend_spawn_statuses.svg': build_spawn_status_legend,
    'legend_overworld_structures.svg': build_overworld_legend,
    'legend_nether_structures.svg': build_nether_legend,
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
