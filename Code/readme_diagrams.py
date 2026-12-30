"""Render publication-grade dark-theme vector SVG architecture diagrams.

Generates crisp native SVG figures (with subsystem groups, mathematical badges,
curved connectors, and clean typography) referenced by the root README.
"""

from html import escape
from pathlib import Path


PALETTE = {
    'bg': '#090C14',
    'bg_grid': '#151D2E',
    'frame': '#1E293B',
    'zone_fill': '#0D1321',
    'zone_stroke': '#23304A',
    'card_fill': '#111827',
    'card_stroke': '#27344D',
    'badge_fill': '#0A0F1B',
    'text': '#F1F5F9',
    'muted': '#94A3B8',
    'edge': '#64748B',
    'cyan': '#38BDF8',
    'teal': '#2DD4BF',
    'violet': '#A78BFA',
    'amber': '#FBBF24',
    'coral': '#FB7185',
    'green': '#4ADE80',
}

SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'Cascadia Code', 'SFMono-Regular', Consolas, monospace"


def _svg_header(width, height, title, subtitle):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        '  <defs>',
        '    <pattern id="dotGrid" width="22" height="22" patternUnits="userSpaceOnUse">',
        f'      <circle cx="2" cy="2" r="1" fill="{PALETTE["bg_grid"]}"/>',
        '    </pattern>',
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0A0E18"/>',
        '      <stop offset="100%" stop-color="#070A11"/>',
        '    </linearGradient>',
        '    <filter id="cardShadow" x="-8%" y="-12%" width="116%" height="132%">',
        '      <feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#000000" flood-opacity="0.45"/>',
        '    </filter>',
        '    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{PALETTE["edge"]}"/>',
        '    </marker>',
        '    <marker id="arrowCyan" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{PALETTE["cyan"]}"/>',
        '    </marker>',
        '    <marker id="arrowViolet" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{PALETTE["violet"]}"/>',
        '    </marker>',
        '    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{PALETTE["amber"]}"/>',
        '    </marker>',
        '    <marker id="arrowCoral" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{PALETTE["coral"]}"/>',
        '    </marker>',
        '  </defs>',
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="14" '
        f'fill="url(#bgGrad)" stroke="{PALETTE["frame"]}" stroke-width="1.2"/>',
        f'  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="14" fill="url(#dotGrid)" opacity="0.85"/>',
        f'  <text x="28" y="34" fill="{PALETTE["text"]}" font-family="{SANS}" '
        f'font-size="14.5" font-weight="700" letter-spacing="0.4">{escape(title)}</text>',
        f'  <text x="28" y="53" fill="{PALETTE["muted"]}" font-family="{SANS}" '
        f'font-size="11.2">{escape(subtitle)}</text>',
    ]


def _zone(x, y, w, h, label, accent=None):
    stroke = accent or PALETTE['zone_stroke']
    return [
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="11" '
        f'fill="{PALETTE["zone_fill"]}" fill-opacity="0.72" '
        f'stroke="{stroke}" stroke-opacity="0.45" stroke-width="1.1" stroke-dasharray="4 4"/>',
        f'  <text x="{x + 12}" y="{y + 17}" fill="{accent or PALETTE["muted"]}" '
        f'font-family="{SANS}" font-size="9.5" font-weight="700" letter-spacing="1.0">'
        f'{escape(label.upper())}</text>',
    ]


def _card(x, y, w, h, title, detail, accent, badge=None):
    lines = [
        '  <g filter="url(#cardShadow)">',
        f'    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" '
        f'fill="{PALETTE["card_fill"]}" stroke="{PALETTE["card_stroke"]}" stroke-width="1.1"/>',
        f'    <rect x="{x}" y="{y}" width="4.5" height="{h}" rx="2.2" fill="{accent}"/>',
        '  </g>',
    ]
    title_y = y + (23 if badge else 25)
    lines.append(
        f'  <text x="{x + 15}" y="{title_y}" fill="{PALETTE["text"]}" '
        f'font-family="{SANS}" font-size="12.2" font-weight="700">{escape(title)}</text>'
    )
    if detail:
        lines.append(
            f'  <text x="{x + 15}" y="{title_y + 16}" fill="{PALETTE["muted"]}" '
            f'font-family="{SANS}" font-size="10.2">{escape(detail)}</text>'
        )
    if badge:
        by = y + h - 24
        bw = w - 26
        lines.append(
            f'  <rect x="{x + 14}" y="{by}" width="{bw}" height="17" rx="4" '
            f'fill="{PALETTE["badge_fill"]}" stroke="{accent}" stroke-opacity="0.35" stroke-width="0.9"/>'
        )
        lines.append(
            f'  <text x="{x + 20}" y="{by + 12}" fill="{accent}" '
            f'font-family="{MONO}" font-size="9.4" font-weight="600">{escape(badge)}</text>'
        )
    return lines


def _curve(x1, y1, x2, y2, color=None, marker='arrow', label=None, lx=None, ly=None, dashed=False):
    stroke = color or PALETTE['edge']
    dx = (x2 - x1) * 0.48
    dash = ' stroke-dasharray="5 4"' if dashed else ''
    d = f'M {x1:.1f} {y1:.1f} C {x1 + dx:.1f} {y1:.1f}, {x2 - dx:.1f} {y2:.1f}, {x2:.1f} {y2:.1f}'
    out = [
        f'  <path d="{d}" fill="none" stroke="{stroke}" stroke-width="1.85"{dash} '
        f'marker-end="url(#{marker})"/>'
    ]
    if label:
        tx = lx if lx is not None else (x1 + x2) / 2.0
        ty = ly if ly is not None else (y1 + y2) / 2.0 - 7.0
        pill_w = max(46, len(label) * 6.0 + 12)
        out.append(
            f'  <rect x="{tx - pill_w / 2:.1f}" y="{ty - 10:.1f}" width="{pill_w:.1f}" '
            f'height="15" rx="4" fill="{PALETTE["bg"]}" fill-opacity="0.92"/>'
        )
        out.append(
            f'  <text x="{tx:.1f}" y="{ty + 1:.1f}" text-anchor="middle" '
            f'fill="{color or PALETTE["muted"]}" font-family="{MONO}" font-size="9.0">{escape(label)}</text>'
        )
    return out


def _build_world_generation_flow():
    w, h = 1120, 360
    s = _svg_header(
        w, h,
        'JAVA 1.16.1 PROCEDURAL WORLD GENERATION PIPELINE',
        'A single signed 64-bit world seed fans into deterministic terrain, biome, and structure subsystems.',
    )
    s += _zone(22, 72, 344, 266, 'Deterministic Seeding', PALETTE['cyan'])
    s += _zone(392, 72, 474, 124, 'Terrain & Biome Branch', PALETTE['teal'])
    s += _zone(392, 212, 474, 126, 'Structure Qualification Branch', PALETTE['violet'])
    s += _zone(892, 72, 206, 266, 'Chunk Output', PALETTE['amber'])

    s += _card(36, 152, 146, 94, 'World Seed', 'Signed 64-bit input', PALETTE['cyan'], 'long W in [-2^63, 2^63)')
    s += _card(208, 152, 144, 94, 'Java Random', '48-bit LCG state', PALETTE['cyan'], '(a*X + 11) mod 2^48')

    s += _card(408, 102, 206, 80, 'Noise & Climate Fields', 'Octave Perlin / Double Perlin', PALETTE['teal'], '1:4 biomes + 3D density')
    s += _card(646, 102, 206, 80, 'Biomes & Base Height', 'Layer graph / MultiNoise', PALETTE['teal'], 'WORLD_SURFACE_WG')

    s += _card(408, 242, 206, 82, 'Structure Candidates', 'Per-region salt + spread', PALETTE['violet'], 'uniform | triangular')
    s += _card(646, 242, 206, 82, 'Qualification Gates', 'Biome, height & exclusion', PALETTE['violet'], 'isViable / H_min >= 60')

    s += _card(906, 148, 178, 102, 'Chunk Pipeline', '13 ordered statuses', PALETTE['amber'], 'EMPTY -> ... -> FULL')

    s += _curve(182, 199, 204, 199, PALETTE['cyan'], 'arrowCyan')
    s += _curve(352, 184, 404, 142, PALETTE['teal'], 'arrow', 'octave seeds', 376, 146)
    s += _curve(352, 214, 404, 283, PALETTE['violet'], 'arrowViolet', 'region seeds', 376, 268)
    s += _curve(614, 142, 642, 142, PALETTE['teal'], 'arrow')
    s += _curve(614, 283, 642, 283, PALETTE['violet'], 'arrowViolet')
    # Cross-dependency: biomes/heights feed structure gates
    s += [
        f'  <path d="M 749 182 L 749 238" fill="none" stroke="{PALETTE["teal"]}" '
        f'stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arrow)"/>',
        f'  <rect x="698" y="199" width="102" height="15" rx="4" fill="{PALETTE["bg"]}"/>',
        f'  <text x="749" y="210" text-anchor="middle" fill="{PALETTE["teal"]}" '
        f'font-family="{MONO}" font-size="8.8">biome / height query</text>',
    ]
    s += _curve(852, 142, 902, 184, PALETTE['amber'], 'arrowAmber')
    s += _curve(852, 283, 902, 216, PALETTE['amber'], 'arrowAmber')
    s.append('</svg>')
    return '\n'.join(s) + '\n'


def _build_noise_composition_flow():
    w, h = 1120, 355
    s = _svg_header(
        w, h,
        'MULTI-OCTAVE FRACTAL NOISE COMPOSITION',
        'Coarse octaves carve continents; each finer octave doubles spatial frequency while halving amplitude.',
    )
    s += _zone(22, 72, 290, 262, 'Independent Octaves (f = 2^k, p = 2^-k)', PALETTE['cyan'])
    s += _zone(344, 72, 466, 262, 'Linear Superposition & Sampling', PALETTE['violet'])
    s += _zone(842, 72, 256, 262, 'World Features', PALETTE['green'])

    s += _card(38, 102, 258, 66, 'Octave 0: Continental Scale', 'Slow undulations, weight 1.00', PALETTE['cyan'], '1.000 * eta(1x, 1z)')
    s += _card(38, 178, 258, 66, 'Octave 1: Regional Relief', 'Hills & basins, weight 0.50', PALETTE['teal'], '0.500 * eta(2x, 2z)')
    s += _card(38, 254, 258, 66, 'Octaves 2..n: Fine Detail', 'Coastlines & crags, weight <= 0.25', PALETTE['violet'], 'p^k   * eta(f^k x, f^k z)')

    s += _card(364, 152, 198, 96, 'Weighted Sum', 'Additive octave stack', PALETTE['violet'], 'Sum_{k} p^k eta(f^k x, f^k z)')
    s += _card(596, 152, 198, 96, 'Climate & Density', '3D terrain + Nether 4D', PALETTE['amber'], 'T, H, alt, weirdness')

    s += _card(860, 104, 220, 92, 'Overworld & End Relief', 'Base density & surface Y', PALETTE['green'], 'density(x, y, z) > 0')
    s += _card(860, 214, 220, 92, 'Nether Multi-Noise', 'Nearest 5-biome point', PALETTE['coral'], 'argmin ||c - c_b||^2')

    s += _curve(296, 135, 360, 182, PALETTE['cyan'], 'arrowCyan')
    s += _curve(296, 211, 360, 200, PALETTE['teal'], 'arrow')
    s += _curve(296, 287, 360, 218, PALETTE['violet'], 'arrowViolet')
    s += _curve(562, 200, 592, 200, PALETTE['violet'], 'arrowViolet')
    s += _curve(794, 186, 856, 150, PALETTE['amber'], 'arrowAmber')
    s += _curve(794, 214, 856, 260, PALETTE['coral'], 'arrowCoral')
    s.append('</svg>')
    return '\n'.join(s) + '\n'


def _build_structure_candidate_flow():
    w, h = 1120, 365
    s = _svg_header(
        w, h,
        'JAVA 1.16.1 STRUCTURE PLACEMENT: CANDIDATE STAGE TO VIABLE START',
        'Every region picks one deterministic candidate chunk via StructureFeature.method_27219 before biome/height gates run.',
    )
    s += _zone(22, 72, 424, 270, '1. Region Partition & LCG Seeding', PALETTE['cyan'])
    s += _zone(468, 72, 332, 270, '2. Spread Rule (method_27219)', PALETTE['violet'])
    s += _zone(822, 72, 276, 270, '3. Post-Candidate Gates', PALETTE['amber'])

    s += _card(36, 154, 186, 98, 'Region Coordinates', 'Spacing d, separation s', PALETTE['cyan'], 'R = floor(chunk / d)')
    s += _card(248, 154, 184, 98, 'Region Seed + LCG', 'Linear salt hash (64-bit)', PALETTE['cyan'], 'W + K1*Rx + K2*Rz + salt')

    s += _card(484, 102, 300, 96, 'Uniform Spread (Default: 10 families)', 'Villages, temples, huts, outposts, portals', PALETTE['teal'], 'J = nextInt(d - s)')
    s += _card(484, 224, 300, 96, 'Triangular Spread (3 large families)', 'Monuments, Mansions, End Cities', PALETTE['violet'], 'J = (nextInt(w) + nextInt(w)) // 2')

    s += _card(838, 102, 244, 96, 'Candidate Chunk', 'Grid anchor + jitter', PALETTE['amber'], 'c = (d*Rx + Jx, d*Rz + Jz)')
    s += _card(838, 224, 244, 96, 'Biome & Feature Gates', 'Outpost 1/5, biome, H >= 60', PALETTE['green'], 'VIABLE start | REJECTED')

    s += _curve(222, 203, 244, 203, PALETTE['cyan'], 'arrowCyan')
    s += _curve(432, 188, 480, 150, PALETTE['teal'], 'arrow', 'true', 456, 154)
    s += _curve(432, 218, 480, 272, PALETTE['violet'], 'arrowViolet', 'false', 456, 260)
    s += _curve(784, 150, 834, 144, PALETTE['amber'], 'arrowAmber')
    s += _curve(784, 272, 834, 162, PALETTE['amber'], 'arrowAmber')
    s += [
        f'  <path d="M 960 198 L 960 220" fill="none" stroke="{PALETTE["amber"]}" '
        f'stroke-width="1.9" marker-end="url(#arrowAmber)"/>',
    ]
    s.append('</svg>')
    return '\n'.join(s) + '\n'


def _build_dragon_navigation_flow():
    w, h = 1120, 365
    s = _svg_header(
        w, h,
        'ENDER DRAGON AI: 24-NODE GRAPH, 11 PHASES & CONTINUOUS STEERING',
        'Discrete phase transitions pick legal targets on three concentric rings; continuous steering executes the turn.',
    )
    s += _zone(22, 72, 274, 266, 'Fight State Inputs', PALETTE['coral'])
    s += _zone(322, 72, 434, 266, 'Discrete Graph Planner', PALETTE['violet'])
    s += _zone(782, 72, 316, 266, 'Continuous Flight Controller', PALETTE['cyan'])

    s += _card(38, 102, 242, 94, 'Active PhaseType (11 states)', 'Holding, Strafe, Approach, Sitting...', PALETTE['coral'], 'PhaseManager transition')
    s += _card(38, 220, 242, 94, 'Living End Crystals (0..10)', 'Controls perch roll on holding', PALETTE['amber'], 'P(perch) = 1 / (3 + c)')

    s += _card(338, 154, 188, 98, '24-Node Ring Graph', '12 outer · 8 mid · 4 inner', PALETTE['violet'], 'radii 60m / 40m / 20m')
    s += _card(554, 154, 188, 98, 'Shortest Legal Path', 'Exact adjacency bitmasks', PALETTE['violet'], 'w(u,v) = ||x_u - x_v||_2')

    s += _card(798, 102, 284, 94, 'Inertial Yaw Steering', '50 deg clamp + turn momentum', PALETTE['cyan'], 'v *= s(align) damping')
    s += _card(798, 220, 284, 94, 'Pose, Trail & Effects', 'Updates dragon & triggers phase', PALETTE['teal'], 'next waypoint | perch')

    s += _curve(280, 149, 334, 190, PALETTE['coral'], 'arrowCoral')
    s += _curve(280, 267, 334, 218, PALETTE['amber'], 'arrowAmber')
    s += _curve(526, 203, 550, 203, PALETTE['violet'], 'arrowViolet')
    s += _curve(742, 203, 794, 149, PALETTE['cyan'], 'arrowCyan', 'target node', 768, 162)
    s += [
        f'  <path d="M 940 196 L 940 216" fill="none" stroke="{PALETTE["cyan"]}" '
        f'stroke-width="1.85" marker-end="url(#arrowCyan)"/>',
    ]
    # Feedback loop back along bottom edge
    s += [
        f'  <path d="M 798 286 C 640 344, 340 344, 159 344 C 82 344, 12 318, 12 246 '
        f'C 12 184, 18 148, 34 148" fill="none" stroke="{PALETTE["muted"]}" '
        f'stroke-width="1.45" stroke-dasharray="5 4" marker-end="url(#arrow)"/>',
        f'  <rect x="430" y="334" width="212" height="16" rx="4" fill="{PALETTE["bg"]}"/>',
        f'  <text x="536" y="345" text-anchor="middle" fill="{PALETTE["muted"]}" '
        f'font-family="{MONO}" font-size="9.0">arrival / crystal break / damage</text>',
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
    return outputs


def main():
    root = Path(__file__).resolve().parents[1]
    create_readme_diagrams(root / 'Plots')


if __name__ == '__main__':
    main()
