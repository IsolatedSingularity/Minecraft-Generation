"""Render GitHub-native (880px) dark-theme vector SVG architecture diagrams.

Designed at native GitHub README width (880px) with bold Gabarito typography
so every diagram reads clearly inline without opening a new tab. Arrowheads use
``markerUnits="userSpaceOnUse"`` with dedicated color-matched markers and
horizontal/vertical entry tangents so tips sit flush against card borders.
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


def _arrow_defs():
    defs = []
    for name, color in ACCENTS.items():
        defs.append(
            f'    <marker id="arrow-{name}" markerUnits="userSpaceOnUse" '
            f'viewBox="0 0 12 12" refX="10" refY="6" markerWidth="11" markerHeight="11" orient="auto">'
            f'<path d="M 1.5 2 L 10.5 6 L 1.5 10 L 3.8 6 z" fill="{color}"/>'
            f'</marker>'
        )
    return defs


def _svg_header(width, height, title, subtitle):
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
        *_arrow_defs(),
        '  </defs>',
        f'  <rect x="0.75" y="0.75" width="{width - 1.5}" height="{height - 1.5}" rx="14" '
        f'fill="url(#bgGrad)" stroke="{UI["frame"]}" stroke-width="1.3"/>',
        f'  <rect x="1.5" y="1.5" width="{width - 3}" height="{height - 3}" rx="13" '
        f'fill="url(#dotGrid)" opacity="0.85"/>',
        f'  <text x="24" y="34" fill="{UI["text"]}" font-family="{SANS}" '
        f'font-size="16.5" font-weight="700" letter-spacing="0.3">{escape(title)}</text>',
        f'  <text x="24" y="55" fill="{UI["muted"]}" font-family="{SANS}" '
        f'font-size="12.2">{escape(subtitle)}</text>',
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
        f'font-family="{SANS}" font-size="13.8" font-weight="700">{escape(title)}</text>'
    )
    if detail:
        lines.append(
            f'  <text x="{x + 15}" y="{title_y + 17.5}" fill="{UI["muted"]}" '
            f'font-family="{SANS}" font-size="11.3">{escape(detail)}</text>'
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
            f'font-family="{MONO}" font-size="10.4" font-weight="600">{escape(badge)}</text>'
        )
    return lines


def _curve(x1, y1, x2, y2, accent_name, label=None, lx=None, ly=None, dashed=False):
    """Smooth horizontal-tangent cubic curve whose arrowhead kisses x2 cleanly."""
    color = ACCENTS[accent_name]
    end_x = x2 - 2.0 if x2 >= x1 else x2 + 2.0
    dx = max(18.0, abs(end_x - x1) * 0.48)
    c1x = x1 + dx if end_x >= x1 else x1 - dx
    c2x = end_x - dx if end_x >= x1 else end_x + dx
    dash = ' stroke-dasharray="5 4"' if dashed else ''
    d = f'M {x1:.1f} {y1:.1f} C {c1x:.1f} {y1:.1f}, {c2x:.1f} {y2:.1f}, {end_x:.1f} {y2:.1f}'
    out = [
        f'  <path d="{d}" fill="none" stroke="{color}" stroke-width="2.1" '
        f'stroke-linecap="round"{dash} marker-end="url(#arrow-{accent_name})"/>'
    ]
    if label:
        tx = lx if lx is not None else (x1 + end_x) / 2.0
        ty = ly if ly is not None else (y1 + y2) / 2.0 - 9.0
        pill_w = max(54.0, len(label) * 6.8 + 14.0)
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
    color = ACCENTS[accent_name]
    end_y = y2 - 2.0 if y2 > y1 else y2 + 2.0
    dash = ' stroke-dasharray="4 3"' if dashed else ''
    out = [
        f'  <path d="M {x:.1f} {y1:.1f} L {x:.1f} {end_y:.1f}" fill="none" '
        f'stroke="{color}" stroke-width="2.0" stroke-linecap="round"{dash} '
        f'marker-end="url(#arrow-{accent_name})"/>'
    ]
    if label:
        mid_y = (y1 + end_y) / 2.0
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
    w, h = 880, 410
    s = _svg_header(
        w, h,
        'JAVA 1.16.1 PROCEDURAL WORLD GENERATION PIPELINE',
        'One signed 64-bit seed drives deterministic noise, biome selection, structure placement, and chunks.',
    )
    s += _zone(18, 74, 210, 316, '1. Deterministic RNG', 'cyan')
    s += _zone(256, 74, 412, 146, '2A. Terrain & Biomes', 'teal')
    s += _zone(256, 244, 412, 146, '2B. Structure Placement', 'violet')
    s += _zone(696, 74, 166, 316, '3. Output', 'amber')

    s += _card(32, 108, 182, 104, 'World Seed', 'Signed 64-bit input', 'cyan', 'W in [-2^63, 2^63)')
    s += _card(32, 248, 182, 110, 'Java Random', '48-bit LCG state', 'cyan', '(a*X + 11) mod 2^48')

    s += _card(270, 108, 180, 96, 'Noise Stacks', 'Perlin / Double Perlin', 'teal', '1:4 biomes + 3D')
    s += _card(474, 108, 180, 96, 'Biomes & Height', 'Layers / MultiNoise', 'teal', 'WORLD_SURFACE_WG')

    s += _card(270, 278, 180, 96, 'Region Spread', 'Per-family salt & grid', 'violet', 'uniform | triangular')
    s += _card(474, 278, 180, 96, 'Start Gates', 'Biome, height, spacing', 'violet', 'viable | rejected')

    s += _card(710, 178, 138, 112, 'Chunk', '13 ordered stages', 'amber', 'EMPTY -> FULL')

    s += _vline(123, 212, 248, 'cyan')
    s += _curve(214, 286, 270, 156, 'teal')
    s += _curve(214, 318, 270, 326, 'violet')
    s += _curve(450, 156, 474, 156, 'teal')
    s += _curve(450, 326, 474, 326, 'violet')
    s += _vline(564, 204, 278, 'teal', label='biome / H query', dashed=True)
    s += _curve(654, 156, 710, 218, 'amber')
    s += _curve(654, 326, 710, 254, 'amber')
    s.append('</svg>')
    return '\n'.join(s) + '\n'


def _build_noise_composition_flow():
    w, h = 880, 412
    s = _svg_header(
        w, h,
        'MULTI-OCTAVE FRACTAL NOISE COMPOSITION',
        'Coarse octaves shape continents; each higher octave doubles frequency and halves weight.',
    )
    s += _zone(18, 74, 242, 316, 'Octaves (f = 2^k, p = 2^-k)', 'cyan')
    s += _zone(294, 74, 336, 316, 'Superposition & Fields', 'violet')
    s += _zone(662, 74, 200, 316, 'Dimension Output', 'green')

    s += _card(32, 106, 214, 82, 'Octave 0: Broad', 'Continents · weight 1.00', 'cyan', '1.00 * eta(1x, 1z)')
    s += _card(32, 200, 214, 82, 'Octave 1: Regional', 'Hills & basins · weight 0.50', 'teal', '0.50 * eta(2x, 2z)')
    s += _card(32, 294, 214, 82, 'Octaves 2..n: Fine', 'Coastlines · weight <= 0.25', 'violet', 'p^k * eta(f^k x, f^k z)')

    s += _card(308, 180, 146, 108, 'Weighted Sum', 'Additive stack', 'violet', 'Sum p^k eta_k')
    s += _card(476, 180, 140, 108, 'Climate / 3D', '4D Nether + 3D', 'amber', 'T, H, density')

    s += _card(676, 114, 172, 108, 'Terrain Relief', 'Overworld & End Y', 'green', 'density(x,y,z) > 0')
    s += _card(676, 256, 172, 108, 'Nether Biomes', '5-point MultiNoise', 'coral', 'argmin ||c - c_b||^2')

    s += _curve(246, 147, 308, 210, 'cyan')
    s += _curve(246, 241, 308, 234, 'teal')
    s += _curve(246, 335, 308, 258, 'violet')
    s += _curve(454, 234, 476, 234, 'violet')
    s += _curve(616, 216, 676, 168, 'green')
    s += _curve(616, 252, 676, 310, 'coral')
    s.append('</svg>')
    return '\n'.join(s) + '\n'


def _build_structure_candidate_flow():
    w, h = 880, 400
    s = _svg_header(
        w, h,
        'JAVA 1.16.1 STRUCTURE PLACEMENT: CANDIDATE TO VIABLE START',
        'Each region rolls one candidate chunk via StructureFeature.method_27219 before biome/height checks.',
    )
    s += _zone(18, 74, 214, 304, '1. Region Seed', 'cyan')
    s += _zone(266, 74, 322, 304, '2. Spread Rule (method_27219)', 'violet')
    s += _zone(620, 74, 242, 304, '3. Candidate & Gates', 'amber')

    s += _card(32, 108, 186, 102, 'Region Grid', 'Spacing d, sep s', 'cyan', 'R = floor(chunk / d)')
    s += _card(32, 244, 186, 114, 'Region LCG', '64-bit linear hash', 'cyan', 'W+K1*Rx+K2*Rz+salt')

    s += _card(280, 108, 294, 108, 'Uniform Spread (10 families)', 'Villages, temples, huts, portals...', 'teal', 'J = nextInt(d - s)')
    s += _card(280, 246, 294, 108, 'Triangular Spread (3 large)', 'Monuments, Mansions, End Cities', 'violet', 'J = (nextInt(w)+nextInt(w))//2')

    s += _card(634, 108, 214, 104, 'Candidate Chunk', 'Grid origin + offset', 'amber', 'c = (d*Rx+Jx, d*Rz+Jz)')
    s += _card(634, 248, 214, 106, 'Biome & Height Gate', 'Outpost 1/5, biome, H>=60', 'green', 'VIABLE | REJECTED')

    s += _vline(125, 210, 244, 'cyan')
    s += _curve(218, 286, 280, 162, 'teal', label='true', lx=249, ly=198)
    s += _curve(218, 316, 280, 300, 'violet', label='false', lx=249, ly=326)
    s += _curve(574, 162, 634, 152, 'amber')
    s += _curve(574, 300, 634, 174, 'amber')
    s += _vline(741, 212, 248, 'green')
    s.append('</svg>')
    return '\n'.join(s) + '\n'


def _build_dragon_navigation_flow():
    w, h = 880, 415
    s = _svg_header(
        w, h,
        'ENDER DRAGON AI: 24-NODE GRAPH, 11 PHASES & STEERING',
        'Phase transitions pick legal ring targets; inertial steering converts waypoints into smooth flight.',
    )
    s += _zone(26, 74, 226, 292, '1. Fight State', 'coral')
    s += _zone(284, 74, 280, 292, '2. Graph Planner', 'violet')
    s += _zone(596, 74, 266, 292, '3. Flight Controller', 'cyan')

    s += _card(40, 108, 198, 104, 'PhaseType (11)', 'Holding, Strafe, Perch...', 'coral', 'PhaseManager state')
    s += _card(40, 238, 198, 108, 'Living Crystals', '0..10 active towers', 'amber', 'P(perch) = 1/(3 + c)')

    s += _card(298, 108, 252, 104, '24-Node Ring Graph', '12 outer · 8 mid · 4 inner', 'violet', 'radii 60m / 40m / 20m')
    s += _card(298, 238, 252, 108, 'Shortest Legal Path', 'Exact adjacency bitmasks', 'violet', 'w(u,v) = ||x_u - x_v||_2')

    s += _card(610, 108, 238, 104, 'Inertial Steering', '50 deg clamp + momentum', 'cyan', 'v *= s(align) damping')
    s += _card(610, 238, 238, 108, 'Pose & Fight Events', 'Advances trail & checks hit', 'teal', 'arrival | crystal | dmg')

    s += _curve(238, 160, 298, 160, 'coral')
    s += _curve(238, 292, 298, 292, 'amber')
    s += _vline(424, 212, 238, 'violet')
    s += _curve(550, 292, 610, 160, 'cyan', label='target', lx=580, ly=214)
    s += _vline(729, 212, 238, 'teal')

    # Clean orthogonal rounded feedback loop along the bottom margin back into PhaseType
    loop_d = (
        'M 729 346 L 729 384 Q 729 396 717 396 '
        'L 24 396 Q 12 396 12 384 L 12 172 Q 12 160 24 160 L 38 160'
    )
    s += [
        f'  <path d="{loop_d}" fill="none" stroke="{ACCENTS["muted"]}" '
        f'stroke-width="1.9" stroke-dasharray="5 4" stroke-linecap="round" '
        f'marker-end="url(#arrow-muted)"/>',
        f'  <rect x="306" y="387" width="268" height="19" rx="5" fill="{UI["bg_bot"]}" '
        f'stroke="{ACCENTS["muted"]}" stroke-opacity="0.35" stroke-width="0.9"/>',
        f'  <text x="440" y="400" text-anchor="middle" fill="{UI["muted"]}" '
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
