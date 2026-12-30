"""Render GitHub-native (880px) dark-theme vector SVG architecture diagrams.

Designed at native GitHub README width (880px) with bold Gabarito typography
and clean single-line titles (zero top subtitles). Every connector uses explicit
filled ``<polygon>`` arrowheads preceded by a straight lead-in stub so every
arrowhead is full, symmetrical, color-matched, and immune to SVG ``<marker>``
clipping or Bezier tangent distortion across browsers.
"""

from html import escape
from pathlib import Path

from core.svg_legends import create_svg_legends


ACCENTS = {
    'cyan': '#38BDF8',
    'teal': '#2DD4BF',
    'violet': '#A78BFA',
    'amber': '#FBBF24',
    'coral': '#FB7185',
    'green': '#4ADE80',
    'muted': '#64748B',
}

UI = {
    'bg_top': '#0B101B',
    'bg_bot': '#080B13',
    'dot': '#172135',
    'frame': '#1E293B',
    'zone_fill': '#0D1424',
    'card_fill': '#11192B',
    'card_stroke': '#26354F',
    'badge_fill': '#090E1A',
    'text': '#F1F5F9',
    'muted': '#94A3B8',
}

SANS = "Gabarito, system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'Cascadia Code', 'SFMono-Regular', Consolas, monospace"

ARROW_LEN = 10.5
ARROW_HALF_W = 5.2
TIP_GAP = 1.5


def _arrow_polygon(tip_x, tip_y, direction, color):
    """Return a crisp, full, symmetrical filled triangle arrowhead."""
    if direction == 'right':
        bx = tip_x - ARROW_LEN
        pts = f'{tip_x:.1f},{tip_y:.1f} {bx:.1f},{tip_y - ARROW_HALF_W:.1f} {bx:.1f},{tip_y + ARROW_HALF_W:.1f}'
    elif direction == 'left':
        bx = tip_x + ARROW_LEN
        pts = f'{tip_x:.1f},{tip_y:.1f} {bx:.1f},{tip_y - ARROW_HALF_W:.1f} {bx:.1f},{tip_y + ARROW_HALF_W:.1f}'
    elif direction == 'down':
        by = tip_y - ARROW_LEN
        pts = f'{tip_x:.1f},{tip_y:.1f} {tip_x - ARROW_HALF_W:.1f},{by:.1f} {tip_x + ARROW_HALF_W:.1f},{by:.1f}'
    elif direction == 'up':
        by = tip_y + ARROW_LEN
        pts = f'{tip_x:.1f},{tip_y:.1f} {tip_x - ARROW_HALF_W:.1f},{by:.1f} {tip_x + ARROW_HALF_W:.1f},{by:.1f}'
    else:
        raise ValueError(f'Unknown arrow direction: {direction}')
    return f'  <polygon points="{pts}" fill="{color}"/>'


def _svg_header(width, height, title):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        '  <defs>',
        '    <pattern id="dotGrid" width="22" height="22" patternUnits="userSpaceOnUse">',
        f'      <circle cx="2" cy="2" r="1.05" fill="{UI["dot"]}"/>',
        '    </pattern>',
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        f'      <stop offset="0%" stop-color="{UI["bg_top"]}"/>',
        f'      <stop offset="100%" stop-color="{UI["bg_bot"]}"/>',
        '    </linearGradient>',
        '    <filter id="cardShadow" x="-6%" y="-10%" width="112%" height="128%">',
        '      <feDropShadow dx="0" dy="4" stdDeviation="5" flood-color="#000000" flood-opacity="0.45"/>',
        '    </filter>',
        '  </defs>',
        f'  <rect x="0.75" y="0.75" width="{width - 1.5}" height="{height - 1.5}" rx="14" '
        f'fill="url(#bgGrad)" stroke="{UI["frame"]}" stroke-width="1.3"/>',
        f'  <rect x="1.5" y="1.5" width="{width - 3}" height="{height - 3}" rx="13" '
        f'fill="url(#dotGrid)" opacity="0.85"/>',
        f'  <text x="24" y="32" fill="{UI["text"]}" font-family="{SANS}" '
        f'font-size="15.8" font-weight="700" letter-spacing="0.35">{escape(title)}</text>',
    ]


def _zone(x, y, w, h, label, accent_name):
    color = ACCENTS[accent_name]
    return [
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="11" '
        f'fill="{UI["zone_fill"]}" fill-opacity="0.78" '
        f'stroke="{color}" stroke-opacity="0.42" stroke-width="1.15" stroke-dasharray="4 4"/>',
        f'  <text x="{x + 12}" y="{y + 19}" fill="{color}" '
        f'font-family="{SANS}" font-size="10.4" font-weight="700" letter-spacing="0.9">'
        f'{escape(label.upper())}</text>',
    ]


def _card(x, y, w, h, title, detail, accent_name, badge=None):
    color = ACCENTS[accent_name]
    lines = [
        '  <g filter="url(#cardShadow)">',
        f'    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" '
        f'fill="{UI["card_fill"]}" stroke="{UI["card_stroke"]}" stroke-width="1.15"/>',
        f'    <rect x="{x}" y="{y}" width="5" height="{h}" rx="2.5" fill="{color}"/>',
        '  </g>',
    ]
    title_y = y + (24 if badge else 26)
    lines.append(
        f'  <text x="{x + 15}" y="{title_y}" fill="{UI["text"]}" '
        f'font-family="{SANS}" font-size="13.6" font-weight="700">{escape(title)}</text>'
    )
    if detail:
        lines.append(
            f'  <text x="{x + 15}" y="{title_y + 17.5}" fill="{UI["muted"]}" '
            f'font-family="{SANS}" font-size="11.2">{escape(detail)}</text>'
        )
    if badge:
        by = y + h - 28
        bw = w - 26
        lines.append(
            f'  <rect x="{x + 14}" y="{by}" width="{bw}" height="20" rx="5" '
            f'fill="{UI["badge_fill"]}" stroke="{color}" stroke-opacity="0.38" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x + 21}" y="{by + 14}" fill="{color}" '
            f'font-family="{MONO}" font-size="10.2" font-weight="600">{escape(badge)}</text>'
        )
    return lines


def _curve(x1, y1, x2, y2, accent_name, label=None, lx=None, ly=None, dashed=False):
    """Horizontal connector with straight lead-in stub and full triangle arrowhead."""
    color = ACCENTS[accent_name]
    rightward = x2 >= x1
    tip_x = x2 - TIP_GAP if rightward else x2 + TIP_GAP
    base_x = tip_x - ARROW_LEN if rightward else tip_x + ARROW_LEN
    join_x = base_x + 1.2 if rightward else base_x - 1.2
    dash = ' stroke-dasharray="5 4"' if dashed else ''

    if abs(y2 - y1) < 1.0:
        d = f'M {x1:.1f} {y1:.1f} L {join_x:.1f} {y2:.1f}'
    else:
        span = abs(base_x - x1)
        stub_out = min(7.0, span * 0.14)
        stub_in = max(10.0, min(14.0, span * 0.24))
        s1 = x1 + stub_out if rightward else x1 - stub_out
        s2 = base_x - stub_in if rightward else base_x + stub_in
        mid_x = 0.5 * (s1 + s2)
        d = (
            f'M {x1:.1f} {y1:.1f} L {s1:.1f} {y1:.1f} '
            f'C {mid_x:.1f} {y1:.1f}, {mid_x:.1f} {y2:.1f}, {s2:.1f} {y2:.1f} '
            f'L {join_x:.1f} {y2:.1f}'
        )

    out = [
        f'  <path d="{d}" fill="none" stroke="{color}" stroke-width="2.1" '
        f'stroke-linecap="butt"{dash}/>',
        _arrow_polygon(tip_x, y2, 'right' if rightward else 'left', color),
    ]
    if label:
        tx = lx if lx is not None else (x1 + base_x) / 2.0
        ty = ly if ly is not None else (y1 + y2) / 2.0 - 9.0
        pill_w = max(50.0, len(label) * 6.8 + 14.0)
        out.append(
            f'  <rect x="{tx - pill_w / 2:.1f}" y="{ty - 11:.1f}" width="{pill_w:.1f}" '
            f'height="17" rx="4.5" fill="{UI["bg_bot"]}" stroke="{color}" '
            f'stroke-opacity="0.32" stroke-width="0.8"/>'
        )
        out.append(
            f'  <text x="{tx:.1f}" y="{ty + 1:.1f}" text-anchor="middle" '
            f'fill="{color}" font-family="{MONO}" font-size="9.8" font-weight="600">'
            f'{escape(label)}</text>'
        )
    return out


def _vline(x, y1, y2, accent_name, label=None, dashed=False):
    """Vertical connector ending cleanly in a full symmetrical triangle arrowhead."""
    color = ACCENTS[accent_name]
    downward = y2 >= y1
    tip_y = y2 - TIP_GAP if downward else y2 + TIP_GAP
    base_y = tip_y - ARROW_LEN if downward else tip_y + ARROW_LEN
    join_y = base_y + 1.2 if downward else base_y - 1.2
    dash = ' stroke-dasharray="4 3"' if dashed else ''
    out = [
        f'  <path d="M {x:.1f} {y1:.1f} L {x:.1f} {join_y:.1f}" fill="none" '
        f'stroke="{color}" stroke-width="2.1" stroke-linecap="butt"{dash}/>',
        _arrow_polygon(x, tip_y, 'down' if downward else 'up', color),
    ]
    if label:
        mid_y = (y1 + base_y) / 2.0
        pill_w = max(62.0, len(label) * 6.6 + 14.0)
        out.append(
            f'  <rect x="{x - pill_w / 2:.1f}" y="{mid_y - 9:.1f}" width="{pill_w:.1f}" '
            f'height="17" rx="4.5" fill="{UI["bg_bot"]}" stroke="{color}" '
            f'stroke-opacity="0.35" stroke-width="0.8"/>'
        )
        out.append(
            f'  <text x="{x:.1f}" y="{mid_y + 3:.1f}" text-anchor="middle" '
            f'fill="{color}" font-family="{MONO}" font-size="9.6" font-weight="600">'
            f'{escape(label)}</text>'
        )
    return out


def _build_world_generation_flow():
    w, h = 880, 384
    s = _svg_header(w, h, 'JAVA 1.16.1 PROCEDURAL WORLD GENERATION PIPELINE')
    s += _zone(18, 48, 200, 316, '1. Deterministic RNG', 'cyan')
    s += _zone(258, 48, 410, 146, '2A. Terrain & Biomes', 'teal')
    s += _zone(258, 218, 410, 146, '2B. Structure Placement', 'violet')
    s += _zone(700, 48, 162, 316, '3. Output', 'amber')

    s += _card(32, 82, 172, 102, 'World Seed', 'Signed 64-bit input', 'cyan', 'W in [-2^63, 2^63)')
    s += _card(32, 222, 172, 110, 'Java Random', '48-bit LCG state', 'cyan', '(a*X + 11) mod 2^48')

    s += _card(272, 82, 172, 96, 'Noise Stacks', 'Perlin / Double Perlin', 'teal', '1:4 biomes + 3D')
    s += _card(480, 82, 172, 96, 'Biomes & Height', 'Layers / MultiNoise', 'teal', 'WORLD_SURFACE_WG')

    s += _card(272, 252, 172, 96, 'Region Spread', 'Per-family salt & grid', 'violet', 'uniform | triangular')
    s += _card(480, 252, 172, 96, 'Start Gates', 'Biome, height, spacing', 'violet', 'viable | rejected')

    s += _card(714, 152, 134, 112, 'Chunk', '13 ordered stages', 'amber', 'EMPTY -> FULL')

    s += _vline(118, 184, 222, 'cyan')
    s += _curve(204, 258, 272, 130, 'teal')
    s += _curve(204, 294, 272, 300, 'violet')
    s += _curve(444, 130, 480, 130, 'teal')
    s += _curve(444, 300, 480, 300, 'violet')
    s += _vline(566, 178, 252, 'teal', label='biome / H query', dashed=True)
    s += _curve(652, 130, 714, 186, 'amber')
    s += _curve(652, 300, 714, 232, 'amber')
    s.append('</svg>')
    return '\n'.join(s) + '\n'


def _build_noise_composition_flow():
    w, h = 880, 386
    s = _svg_header(w, h, 'MULTI-OCTAVE FRACTAL NOISE COMPOSITION')
    s += _zone(18, 48, 230, 318, 'Octaves (f = 2^k, p = 2^-k)', 'cyan')
    s += _zone(288, 48, 336, 318, 'Superposition & Fields', 'violet')
    s += _zone(660, 48, 202, 318, 'Dimension Output', 'green')

    s += _card(32, 80, 202, 82, 'Octave 0: Broad', 'Continents · weight 1.00', 'cyan', '1.00 * eta(1x, 1z)')
    s += _card(32, 174, 202, 82, 'Octave 1: Regional', 'Hills & basins · weight 0.50', 'teal', '0.50 * eta(2x, 2z)')
    s += _card(32, 268, 202, 82, 'Octaves 2..n: Fine', 'Coastlines · weight <= 0.25', 'violet', 'p^k * eta(f^k x, f^k z)')

    s += _card(302, 152, 140, 114, 'Weighted Sum', 'Additive stack', 'violet', 'Sum p^k eta_k')
    s += _card(476, 152, 134, 114, 'Climate / 3D', '4D Nether + 3D', 'amber', 'T, H, density')

    s += _card(674, 88, 174, 108, 'Terrain Relief', 'Overworld & End Y', 'green', 'density(x,y,z) > 0')
    s += _card(674, 230, 174, 108, 'Nether Biomes', '5-point MultiNoise', 'coral', 'argmin ||c - c_b||^2')

    s += _curve(234, 121, 302, 178, 'cyan')
    s += _curve(234, 215, 302, 215, 'teal')
    s += _curve(234, 309, 302, 246, 'violet')
    s += _curve(442, 209, 476, 209, 'violet')
    s += _curve(610, 188, 674, 142, 'green')
    s += _curve(610, 230, 674, 284, 'coral')
    s.append('</svg>')
    return '\n'.join(s) + '\n'


def _build_structure_candidate_flow():
    w, h = 880, 376
    s = _svg_header(w, h, 'JAVA 1.16.1 STRUCTURE PLACEMENT: CANDIDATE TO VIABLE START')
    s += _zone(18, 48, 200, 306, '1. Region Seed', 'cyan')
    s += _zone(268, 48, 314, 306, '2. Spread Rule (method_27219)', 'violet')
    s += _zone(622, 48, 240, 306, '3. Candidate & Gates', 'amber')

    s += _card(32, 82, 172, 100, 'Region Grid', 'Spacing d, sep s', 'cyan', 'R = floor(chunk / d)')
    s += _card(32, 218, 172, 114, 'Region LCG', '64-bit linear hash', 'cyan', 'W+K1*Rx+K2*Rz+salt')

    s += _card(282, 82, 286, 108, 'Uniform Spread (10 families)', 'Villages, temples, huts, portals...', 'teal', 'J = nextInt(d - s)')
    s += _card(282, 222, 286, 108, 'Triangular Spread (3 large)', 'Monuments, Mansions, End Cities', 'violet', 'J = (nextInt(w)+nextInt(w))//2')

    s += _card(636, 82, 212, 104, 'Candidate Chunk', 'Grid origin + offset', 'amber', 'c = (d*Rx+Jx, d*Rz+Jz)')
    s += _card(636, 224, 212, 106, 'Biome & Height Gate', 'Outpost 1/5, biome, H>=60', 'green', 'VIABLE | REJECTED')

    s += _vline(118, 182, 218, 'cyan')
    s += _curve(204, 258, 282, 136, 'teal', label='true', lx=241, ly=174)
    s += _curve(204, 290, 282, 276, 'violet', label='false', lx=241, ly=302)
    s += _curve(568, 136, 636, 116, 'amber')
    s += _curve(568, 276, 636, 154, 'amber')
    s += _vline(742, 186, 224, 'green')
    s.append('</svg>')
    return '\n'.join(s) + '\n'


def _build_dragon_navigation_flow():
    w, h = 880, 390
    s = _svg_header(w, h, 'ENDER DRAGON AI: 24-NODE GRAPH, 11 PHASES & STEERING')
    s += _zone(34, 48, 214, 292, '1. Fight State', 'coral')
    s += _zone(288, 48, 270, 292, '2. Graph Planner', 'violet')
    s += _zone(602, 48, 260, 292, '3. Flight Controller', 'cyan')

    s += _card(48, 82, 186, 104, 'PhaseType (11)', 'Holding, Strafe, Perch...', 'coral', 'PhaseManager state')
    s += _card(48, 214, 186, 106, 'Living Crystals', '0..10 active towers', 'amber', 'P(perch) = 1/(3 + c)')

    s += _card(302, 82, 242, 104, '24-Node Ring Graph', '12 outer · 8 mid · 4 inner', 'violet', 'radii 60m / 40m / 20m')
    s += _card(302, 214, 242, 106, 'Shortest Legal Path', 'Exact adjacency bitmasks', 'violet', 'w(u,v) = ||x_u - x_v||_2')

    s += _card(616, 82, 232, 104, 'Inertial Steering', '50 deg clamp + momentum', 'cyan', 'v *= s(align) damping')
    s += _card(616, 214, 232, 106, 'Pose & Fight Events', 'Advances trail & checks hit', 'teal', 'arrival | crystal | dmg')

    s += _curve(234, 134, 302, 134, 'coral')
    s += _curve(234, 267, 302, 267, 'amber')
    s += _vline(423, 186, 214, 'violet')
    s += _curve(544, 267, 616, 134, 'cyan', label='target', lx=578, ly=190)
    s += _vline(732, 186, 214, 'teal')

    # Clean orthogonal rounded feedback loop ending in a full horizontal triangle
    tip_x = 48 - TIP_GAP
    join_x = tip_x - ARROW_LEN + 1.2
    loop_d = (
        f'M 732 320 L 732 358 Q 732 370 720 370 '
        f'L 26 370 Q 14 370 14 358 L 14 146 Q 14 134 26 134 L {join_x:.1f} 134'
    )
    s += [
        f'  <path d="{loop_d}" fill="none" stroke="{ACCENTS["muted"]}" '
        f'stroke-width="2.0" stroke-dasharray="5 4" stroke-linecap="butt"/>',
        _arrow_polygon(tip_x, 134, 'right', ACCENTS['muted']),
        f'  <rect x="306" y="361" width="268" height="19" rx="5" fill="{UI["bg_bot"]}" '
        f'stroke="{ACCENTS["muted"]}" stroke-opacity="0.35" stroke-width="0.9"/>',
        f'  <text x="440" y="374" text-anchor="middle" fill="{UI["muted"]}" '
        f'font-family="{MONO}" font-size="10.0" font-weight="600">'
        f'waypoint reached / crystal break / damage</text>',
    ]
    s.append('</svg>')
    return '\n'.join(s) + '\n'


BUILDERS = {
    'world_generation_flow.svg': _build_world_generation_flow,
    'noise_composition_flow.svg': _build_noise_composition_flow,
    'structure_candidate_flow.svg': _build_structure_candidate_flow,
    'dragon_navigation_flow.svg': _build_dragon_navigation_flow,
}


def create_readme_diagrams(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, builder in BUILDERS.items():
        path = output_dir / name
        path.write_text(builder(), encoding='utf-8', newline='\n')
        outputs.append(str(path))
    outputs.extend(create_svg_legends(output_dir))
    return outputs


def main():
    root = Path(__file__).resolve().parents[1]
    create_readme_diagrams(root / 'Plots')


if __name__ == '__main__':
    main()
