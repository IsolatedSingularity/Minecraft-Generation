"""Python bridge to the vendored Java 1.16.1 Cubiomes WASM engine.

Uses ``Code/core/cubiomes_sampler.mjs`` via Node.js to sample exact Java 1.16.1
biomes, relief heights, and Cubiomes ``isViableStructurePos`` qualification for
arbitrary 64-bit world seeds in milliseconds. Callers should check
``cubiomes_available()`` and retain pure-Python fallbacks when Node.js is absent.
"""

from functools import lru_cache
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


_CORE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CORE_DIR.parents[1]
_SAMPLER_SCRIPT = _CORE_DIR / 'cubiomes_sampler.mjs'
_WASM_BINARY = _REPO_ROOT / 'Viewer' / 'src' / 'seed-map' / 'generated' / 'mc1161.wasm'

VIEWER_TYPE_BITS = {
    'village': 0,
    'desert_pyramid': 1,
    'jungle_pyramid': 2,
    'swamp_hut': 3,
    'igloo': 4,
    'ocean_ruin': 5,
    'shipwreck': 6,
    'ocean_monument': 7,
    'woodland_mansion': 8,
    'pillager_outpost': 9,
    'ruined_portal': 10,
    'fortress': 11,
    'bastion': 12,
    'end_city': 13,
    'stronghold': 14,
}


@lru_cache(maxsize=1)
def cubiomes_available():
    """Return True if Node.js and the compiled mc1161.wasm binary are usable."""
    return (
        shutil.which('node') is not None
        and _SAMPLER_SCRIPT.is_file()
        and _WASM_BINARY.is_file()
    )


def _choose_scale(span_blocks, target_resolution, dimension):
    """Select the cleanest Cubiomes scale matching the desired resolution."""
    ideal = float(span_blocks) / max(float(target_resolution), 1.0)
    if dimension == 'overworld':
        allowed = (1, 4, 16, 64)
    else:
        allowed = (1, 2, 4, 8, 16)
    # Pick the largest scale <= ideal, or smallest allowed if zoomed in.
    chosen = allowed[0]
    for candidate in allowed:
        if candidate <= ideal * 1.15:
            chosen = candidate
    return chosen


def _resample_2d(array, out_h, out_w, nearest=False):
    """Resize a 2D array to (out_h, out_w) using exact index mapping."""
    in_h, in_w = array.shape
    if in_h == out_h and in_w == out_w:
        return array
    rows = np.linspace(0.0, in_h - 1.0, out_h)
    cols = np.linspace(0.0, in_w - 1.0, out_w)
    if nearest:
        r_idx = np.clip(np.rint(rows).astype(np.int64), 0, in_h - 1)
        c_idx = np.clip(np.rint(cols).astype(np.int64), 0, in_w - 1)
        return array[np.ix_(r_idx, c_idx)]
    # Bilinear interpolation for smooth height fields
    r0 = np.floor(rows).astype(np.int64)
    c0 = np.floor(cols).astype(np.int64)
    r1 = np.minimum(r0 + 1, in_h - 1)
    c1 = np.minimum(c0 + 1, in_w - 1)
    dr = (rows - r0)[:, None]
    dc = (cols - c0)[None, :]
    v00 = array[np.ix_(r0, c0)]
    v01 = array[np.ix_(r0, c1)]
    v10 = array[np.ix_(r1, c0)]
    v11 = array[np.ix_(r1, c1)]
    return (
        v00 * (1.0 - dr) * (1.0 - dc)
        + v01 * (1.0 - dr) * dc
        + v10 * dr * (1.0 - dc)
        + v11 * dr * dc
    )


def sample_cubiomes_surface(
    seed,
    dimension,
    x_extent,
    z_extent=None,
    resolution=512,
    include_height=True,
    structure_names=None,
    structure_box=None,
    scale_override=None,
):
    """Sample exact Java 1.16.1 biomes, relief heights, and optional structures.

    Returns ``dict`` with keys:
      - ``biomes``: int32 array shaped ``(resolution, resolution)`` with row 0 at ``min_z``
      - ``heights``: float32 array shaped ``(resolution, resolution)`` or ``None``
      - ``structures``: list of dicts or ``None``
      - ``scale``: native Cubiomes sampling scale used
    """
    if not cubiomes_available():
        raise RuntimeError('Cubiomes WASM sampler requires Node.js and mc1161.wasm')

    if z_extent is None:
        z_extent = x_extent
    min_x, max_x = float(x_extent[0]), float(x_extent[1])
    min_z, max_z = float(z_extent[0]), float(z_extent[1])
    span = max(max_x - min_x, max_z - min_z)
    scale = int(scale_override) if scale_override is not None else _choose_scale(
        span, resolution, dimension,
    )

    sample_x = math.floor(min_x / scale)
    sample_z = math.floor(min_z / scale)
    native_w = max(2, math.ceil(max_x / scale) - sample_x + 1)
    native_h = max(2, math.ceil(max_z / scale) - sample_z + 1)

    mask = 0
    if structure_names:
        for name in structure_names:
            mask |= 1 << VIEWER_TYPE_BITS[name]
    if structure_box is None:
        structure_box = [
            int(math.floor(min_x)),
            int(math.floor(min_z)),
            int(math.ceil(max_x)),
            int(math.ceil(max_z)),
        ]

    with tempfile.TemporaryDirectory(prefix='mcgen-cb-') as tmp:
        biomes_file = Path(tmp) / 'biomes.bin'
        heights_file = Path(tmp) / 'heights.bin'
        req = {
            'seed': str(int(seed)),
            'dimension': str(dimension),
            'scale': scale,
            'sample_x': sample_x,
            'sample_z': sample_z,
            'width': native_w,
            'height': native_h,
            'sample_y': 63 if dimension == 'overworld' else 16,
            'include_height': bool(include_height),
            'biomes_out': str(biomes_file),
            'heights_out': str(heights_file),
            'structure_mask': int(mask),
            'structure_box': [int(v) for v in structure_box],
        }
        proc = subprocess.run(
            [shutil.which('node'), str(_SAMPLER_SCRIPT)],
            input=json.dumps(req),
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        meta = json.loads(proc.stdout)
        native_biomes = np.fromfile(biomes_file, dtype=np.int32).reshape(
            native_h, native_w,
        )
        native_heights = None
        if meta.get('has_heights') and heights_file.is_file():
            hm = meta['height_meta']
            native_heights = np.fromfile(heights_file, dtype=np.float32).reshape(
                hm['height'], hm['width'],
            )

    # Map native grid onto exact requested (x_extent, z_extent) plot coordinates.
    # Cubiomes row index iz corresponds to block_z = (sample_z + iz) * scale, so
    # row 0 is already min_z (compatible with Matplotlib origin='lower').
    target_res = int(resolution)
    xs = np.linspace(min_x, max_x, target_res)
    zs = np.linspace(min_z, max_z, target_res)
    bx_idx = np.clip(np.rint(xs / scale - sample_x).astype(np.int64), 0, native_w - 1)
    bz_idx = np.clip(np.rint(zs / scale - sample_z).astype(np.int64), 0, native_h - 1)
    biomes_out = native_biomes[np.ix_(bz_idx, bx_idx)]

    heights_out = None
    if native_heights is not None:
        hm = meta['height_meta']
        h_scale = float(hm['scale'])
        hx = np.clip(xs / h_scale - float(hm['sample_x']), 0.0, hm['width'] - 1.0)
        hz = np.clip(zs / h_scale - float(hm['sample_z']), 0.0, hm['height'] - 1.0)
        r0 = np.floor(hz).astype(np.int64)
        c0 = np.floor(hx).astype(np.int64)
        r1 = np.minimum(r0 + 1, hm['height'] - 1)
        c1 = np.minimum(c0 + 1, hm['width'] - 1)
        dr = (hz - r0)[:, None]
        dc = (hx - c0)[None, :]
        h00 = native_heights[np.ix_(r0, c0)]
        h01 = native_heights[np.ix_(r0, c1)]
        h10 = native_heights[np.ix_(r1, c0)]
        h11 = native_heights[np.ix_(r1, c1)]
        heights_out = (
            h00 * (1.0 - dr) * (1.0 - dc)
            + h01 * (1.0 - dr) * dc
            + h10 * dr * (1.0 - dc)
            + h11 * dr * dc
        ).astype(np.float32)

    return {
        'biomes': biomes_out,
        'heights': heights_out,
        'structures': meta.get('structures'),
        'scale': scale,
    }


def query_cubiomes_structures(seed, dimension, structure_names, block_box):
    """Query exact Cubiomes Java 1.16.1 structure candidates + viability."""
    result = sample_cubiomes_surface(
        seed=seed,
        dimension=dimension,
        x_extent=(block_box[0], block_box[0] + 64),
        z_extent=(block_box[1], block_box[1] + 64),
        resolution=4,
        include_height=False,
        structure_names=structure_names,
        structure_box=block_box,
        scale_override=16,
    )
    return result['structures'] or []
