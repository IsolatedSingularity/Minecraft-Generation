"""Source-faithful Minecraft 1.16.1 terrain backdrops and cartographic rendering.

Combines fast exact Java 1.16.1 Cubiomes WASM sampling (when Node.js is
available) with the pure-Python biome/density port and provenance-tracked caches
as a fallback. Provides clean cartographic hillshaded biome rendering at
regional/world scale (avoiding aliased 16x16 texture modulo noise) alongside
block-textured swatches for legends and close-up views.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel

from .cubiomes_bridge import cubiomes_available, sample_cubiomes_surface
from .vanilla_biomes import NetherBiomeSource, OVERWORLD_FAMILY, OverworldBiomeSource
from .vanilla_terrain import VanillaTerrainSampler


@dataclass(frozen=True)
class BiomeDefinition:
    key: str
    label: str
    dimension: str
    base_color: str
    accent_color: str
    texture: str


OVERWORLD_BIOMES = {
    item.key: item for item in (
        BiomeDefinition('deep_water', 'Deep ocean', 'overworld', '#15345B', '#0E2442', 'water_still.png'),
        BiomeDefinition('water', 'Ocean & river', 'overworld', '#286496', '#4688B8', 'water_still.png'),
        BiomeDefinition('shore', 'Beach & shore', 'overworld', '#D8C589', '#BEA668', 'sand.png'),
        BiomeDefinition('plains', 'Plains', 'overworld', '#7CB04E', '#97C462', 'grass_block_top.png'),
        BiomeDefinition('forest', 'Forest', 'overworld', '#3F7D40', '#295F30', 'grass_block_top.png'),
        BiomeDefinition('dark_forest', 'Dark forest', 'overworld', '#2C5934', '#1C3F25', 'podzol_top.png'),
        BiomeDefinition('desert', 'Desert', 'overworld', '#DFC67A', '#EDD79A', 'sand.png'),
        BiomeDefinition('savanna', 'Savanna', 'overworld', '#A8A355', '#82813B', 'grass_block_top.png'),
        BiomeDefinition('jungle', 'Jungle', 'overworld', '#2E803B', '#1C5E2B', 'grass_block_top.png'),
        BiomeDefinition('swamp', 'Swamp', 'overworld', '#556D4C', '#385242', 'grass_block_top.png'),
        BiomeDefinition('taiga', 'Taiga', 'overworld', '#4E7663', '#31574B', 'podzol_top.png'),
        BiomeDefinition('snowy_tundra', 'Snowy & frozen', 'overworld', '#D6E3E8', '#A9C3D0', 'snow.png'),
        BiomeDefinition('mountains', 'Mountains', 'overworld', '#7F868C', '#A6AEB5', 'stone.png'),
        BiomeDefinition('badlands', 'Badlands', 'overworld', '#C46D43', '#E49B58', 'red_sand.png'),
        BiomeDefinition('mushroom_fields', 'Mushroom fields', 'overworld', '#97699B', '#C998B4', 'mycelium_top.png'),
    )
}

NETHER_BIOMES = {
    item.key: item for item in (
        BiomeDefinition('nether_wastes', 'Nether wastes', 'nether', '#632931', '#823942', 'netherrack.png'),
        BiomeDefinition('crimson_forest', 'Crimson forest', 'nether', '#A5283C', '#D64156', 'crimson_nylium.png'),
        BiomeDefinition('warped_forest', 'Warped forest', 'nether', '#167C77', '#2FB8AC', 'warped_nylium.png'),
        BiomeDefinition('soul_sand_valley', 'Soul sand valley', 'nether', '#5D463B', '#876B59', 'soul_sand.png'),
        BiomeDefinition('basalt_deltas', 'Basalt deltas', 'nether', '#44424E', '#6E6B7B', 'basalt_top.png'),
    )
}
NETHER_TERRAIN_CLASSES = {
    **NETHER_BIOMES,
    'lava': BiomeDefinition('lava', 'Lava sea (Y=31)', 'nether', '#EE7B24', '#FFC94B', 'lava_still.png'),
}

# Fine-grained cartographic RGB table for raw Java 1.16.1 biome IDs.
# Preserves recognizable sub-biome variety (warm/frozen oceans, birch forest,
# ice spikes, wooded hills) while staying cohesive on dark scientific figures.
_RAW_BIOME_HEX = {
    # Oceans & Rivers
    0: '#245E8F',    # ocean
    7: '#2E72A6',    # river
    10: '#5587B2',   # frozen_ocean
    11: '#6D9CC0',   # frozen_river
    24: '#153860',   # deep_ocean
    44: '#2C82A6',   # warm_ocean
    45: '#25749C',   # lukewarm_ocean
    46: '#215482',   # cold_ocean
    47: '#1B5E82',   # deep_warm_ocean
    48: '#184F78',   # deep_lukewarm_ocean
    49: '#133A63',   # deep_cold_ocean
    50: '#274E76',   # deep_frozen_ocean
    # Plains, Forest, Birch, Dark Forest
    1: '#7DB34F',    # plains
    129: '#8DC054',  # sunflower_plains
    4: '#3D7C3E',    # forest
    18: '#356E37',   # wooded_hills
    132: '#56944B',  # flower_forest
    27: '#598D49',   # birch_forest
    28: '#4E8040',   # birch_forest_hills
    155: '#649852',  # tall_birch_forest
    156: '#578947',  # tall_birch_hills
    29: '#2C5934',   # dark_forest
    157: '#244B2B',  # dark_forest_hills
    # Taiga & Snowy
    5: '#4A7561',    # taiga
    19: '#3F6755',   # taiga_hills
    133: '#456D5A',  # taiga_mountains
    32: '#5B6D51',   # giant_tree_taiga
    33: '#506147',   # giant_tree_taiga_hills
    160: '#5E7254',  # giant_spruce_taiga
    161: '#53664A',  # giant_spruce_taiga_hills
    30: '#8FAFB5',   # snowy_taiga
    31: '#7F9FA6',   # snowy_taiga_hills
    158: '#86A5AC',  # snowy_taiga_mountains
    12: '#D5E2E7',   # snowy_tundra
    13: '#BFCFD6',   # snowy_mountains
    140: '#A5D3E8',  # ice_spikes
    # Warm & Arid
    2: '#E1C87C',    # desert
    17: '#D4B96A',   # desert_hills
    130: '#D8BE70',  # desert_lakes
    35: '#A8A555',   # savanna
    36: '#9A974B',   # savanna_plateau
    163: '#9F9C50',  # shattered_savanna
    164: '#928F46',  # shattered_savanna_plateau
    37: '#C56D43',   # badlands
    38: '#B27147',   # wooded_badlands_plateau
    39: '#D27D4C',   # badlands_plateau
    165: '#D97443',  # eroded_badlands
    166: '#B8744A',  # modified_wooded_badlands_plateau
    167: '#CB794A',  # modified_badlands_plateau
    # Jungle & Swamp
    21: '#2E843C',   # jungle
    22: '#277434',   # jungle_hills
    23: '#459044',   # jungle_edge
    149: '#2A7B38',  # modified_jungle
    151: '#428A42',  # modified_jungle_edge
    168: '#398A42',  # bamboo_jungle
    169: '#317A3A',  # bamboo_jungle_hills
    6: '#526C4A',    # swamp
    134: '#4A6343',  # swamp_hills
    # Mountains, Shore, Mushroom
    3: '#7F868C',    # mountains
    20: '#747D80',   # mountain_edge
    34: '#68796A',   # wooded_mountains
    131: '#8D9398',  # gravelly_mountains
    162: '#858B91',  # modified_gravelly_mountains
    16: '#E0CE92',   # beach
    25: '#8C9096',   # stone_shore
    26: '#CDD9DC',   # snowy_beach
    14: '#98699B',   # mushroom_fields
    15: '#AA7CAD',   # mushroom_field_shore
    # Nether
    8: '#632931',    # nether_wastes
    170: '#5D463B',  # soul_sand_valley
    171: '#A5283C',  # crimson_forest
    172: '#167C77',  # warped_forest
    173: '#44424E',  # basalt_deltas
}

WATER_BIOME_IDS = frozenset({0, 7, 10, 11, 24, 44, 45, 46, 47, 48, 49, 50})

OVERWORLD_BLOCKS = {key: value.base_color for key, value in OVERWORLD_BIOMES.items()}
NETHER_BLOCKS = {
    'netherrack': NETHER_BIOMES['nether_wastes'].base_color,
    'crimson': NETHER_BIOMES['crimson_forest'].base_color,
    'warped': NETHER_BIOMES['warped_forest'].base_color,
    'soul_sand': NETHER_BIOMES['soul_sand_valley'].base_color,
    'basalt': NETHER_BIOMES['basalt_deltas'].base_color,
    'lava': NETHER_TERRAIN_CLASSES['lava'].base_color,
}

_ROOT = Path(__file__).resolve().parents[2]
_TEXTURES = _ROOT / 'Assets' / 'minecraft_1_16_1' / 'textures' / 'block'
_SAMPLES = _ROOT / 'Assets' / 'minecraft_1_16_1' / 'terrain_samples'

_OVERWORLD_CACHES = (
    (42, -1536, 1536, -1536, 1536, 'overworld_seed_42_center_3072.png'),
    (42, -26240, 26240, -26240, 26240, 'overworld_seed_42_52480.png'),
    (-4172144997902289642, -168, 168, -168, 168,
     'overworld_spawn_seed_neg4172144997902289642.png'),
)
_NETHER_CACHES = (
    (42, -26240, 26240, -26240, 26240, 'nether_seed_42_52480.png'),
)

_NETHER_NAME = {
    8: 'nether_wastes', 170: 'soul_sand_valley', 171: 'crimson_forest',
    172: 'warped_forest', 173: 'basalt_deltas',
}

_TEXTURE_TINT = {
    'deep_water': '#2B5F91', 'water': '#3E78AE', 'plains': '#7FAE55',
    'forest': '#4C8A43', 'savanna': '#A8A85A', 'jungle': '#3C863D',
    'swamp': '#66784A',
}


def _coordinate_grid(resolution, x_extent, z_extent, coordinate_scale):
    x_values = np.linspace(float(x_extent[0]), float(x_extent[1]), int(resolution))
    z_values = np.linspace(float(z_extent[0]), float(z_extent[1]), int(resolution))
    return np.meshgrid(x_values * float(coordinate_scale), z_values * float(coordinate_scale))


@lru_cache(maxsize=None)
def _load_cache(filename):
    pixels = np.asarray(Image.open(_SAMPLES / filename).convert('RGBA'))
    pixels = np.flipud(pixels)
    if not np.all(pixels[..., 2] == 1):
        raise ValueError(f'Unsupported terrain-cache format: {filename}')
    return pixels[..., 0].astype(np.int16), pixels[..., 1].astype(np.int16)


def _best_cache(seed, block_x_extent, block_z_extent):
    choices = []
    for item in _OVERWORLD_CACHES:
        cache_seed, min_x, max_x, min_z, max_z, filename = item
        if int(seed) != cache_seed:
            continue
        if (min_x <= block_x_extent[0] and max_x >= block_x_extent[1]
                and min_z <= block_z_extent[0] and max_z >= block_z_extent[1]):
            ids, _ = _load_cache(filename)
            step = max((max_x - min_x) / max(ids.shape[1] - 1, 1),
                       (max_z - min_z) / max(ids.shape[0] - 1, 1))
            choices.append((step, item))
    return min(choices, default=(None, None), key=lambda value: value[0])[1]


def _sample_cache(cache, block_x, block_z):
    _, min_x, max_x, min_z, max_z, filename = cache
    ids, heights = _load_cache(filename)
    columns = np.rint((block_x - min_x) * (ids.shape[1] - 1) / (max_x - min_x))
    rows = np.rint((block_z - min_z) * (ids.shape[0] - 1) / (max_z - min_z))
    columns = np.clip(columns.astype(int), 0, ids.shape[1] - 1)
    rows = np.clip(rows.astype(int), 0, ids.shape[0] - 1)
    return ids[rows, columns], heights[rows, columns]


@lru_cache(maxsize=None)
def _load_nether_cache(filename):
    pixels = np.flipud(np.asarray(Image.open(_SAMPLES / filename).convert('RGBA')))
    if not np.all(pixels[..., 2] == 1):
        raise ValueError(f'Unsupported Nether terrain-cache format: {filename}')
    return pixels[..., 0].astype(np.int16), pixels[..., 1].astype(bool)


def _best_nether_cache(seed, block_x_extent, block_z_extent):
    for item in _NETHER_CACHES:
        cache_seed, min_x, max_x, min_z, max_z, _ = item
        if (int(seed) == cache_seed and min_x <= block_x_extent[0]
                and max_x >= block_x_extent[1] and min_z <= block_z_extent[0]
                and max_z >= block_z_extent[1]):
            return item
    return None


def _sample_nether_cache(cache, block_x, block_z):
    _, min_x, max_x, min_z, max_z, filename = cache
    ids, lava = _load_nether_cache(filename)
    columns = np.rint((block_x - min_x) * (ids.shape[1] - 1) / (max_x - min_x))
    rows = np.rint((block_z - min_z) * (ids.shape[0] - 1) / (max_z - min_z))
    columns = np.clip(columns.astype(int), 0, ids.shape[1] - 1)
    rows = np.clip(rows.astype(int), 0, ids.shape[0] - 1)
    return ids[rows, columns], lava[rows, columns]


def overworld_surface_sample(
    seed, resolution=256, x_extent=(-4096.0, 4096.0), z_extent=None,
    coordinate_scale=1.0, prefer_cubiomes=True,
):
    """Return raw biome IDs and surface heights on a plot grid."""
    if z_extent is None:
        z_extent = x_extent
    min_x = float(x_extent[0]) * float(coordinate_scale)
    max_x = float(x_extent[1]) * float(coordinate_scale)
    min_z = float(z_extent[0]) * float(coordinate_scale)
    max_z = float(z_extent[1]) * float(coordinate_scale)

    if prefer_cubiomes and cubiomes_available() and int(resolution) > 1:
        sampled = sample_cubiomes_surface(
            seed=int(seed),
            dimension='overworld',
            x_extent=(min_x, max_x),
            z_extent=(min_z, max_z),
            resolution=int(resolution),
            include_height=True,
        )
        heights = sampled['heights']
        if heights is None:
            heights = np.full(sampled['biomes'].shape, 64.0, dtype=np.float32)
        return sampled['biomes'].astype(np.int16), heights

    block_x, block_z = _coordinate_grid(resolution, x_extent, z_extent, coordinate_scale)
    block_x_extent = (float(np.min(block_x)), float(np.max(block_x)))
    block_z_extent = (float(np.min(block_z)), float(np.max(block_z)))
    cache = _best_cache(seed, block_x_extent, block_z_extent)
    if cache is not None:
        return _sample_cache(cache, block_x, block_z)

    biome_source = OverworldBiomeSource(int(seed))
    biome_ids = biome_source.sample_grid(
        np.floor_divide(np.rint(block_x).astype(np.int64), 4),
        np.floor_divide(np.rint(block_z).astype(np.int64), 4),
    )
    terrain = VanillaTerrainSampler(int(seed), 'overworld')
    heights = terrain.height_points(
        np.rint(block_x).astype(np.int64), np.rint(block_z).astype(np.int64),
    )
    return biome_ids, heights


def nether_surface_sample(
    seed, resolution=256, x_extent=(-2048.0, 2048.0), z_extent=None,
    coordinate_scale=1.0, prefer_cubiomes=True,
):
    """Return raw Nether biome IDs, navigable floor heights, and lava mask."""
    if z_extent is None:
        z_extent = x_extent
    min_x = float(x_extent[0]) * float(coordinate_scale)
    max_x = float(x_extent[1]) * float(coordinate_scale)
    min_z = float(z_extent[0]) * float(coordinate_scale)
    max_z = float(z_extent[1]) * float(coordinate_scale)

    if prefer_cubiomes and cubiomes_available() and int(resolution) > 1:
        sampled = sample_cubiomes_surface(
            seed=int(seed),
            dimension='nether',
            x_extent=(min_x, max_x),
            z_extent=(min_z, max_z),
            resolution=int(resolution),
            include_height=True,
        )
        heights = sampled['heights']
        if heights is None:
            heights = np.full(sampled['biomes'].shape, 48.0, dtype=np.float32)
        lava = heights <= 31.5
        return sampled['biomes'].astype(np.int16), heights, lava

    block_x, block_z = _coordinate_grid(resolution, x_extent, z_extent, coordinate_scale)
    cache = _best_nether_cache(
        seed, (float(np.min(block_x)), float(np.max(block_x))),
        (float(np.min(block_z)), float(np.max(block_z))),
    )
    if cache is not None:
        ids, lava = _sample_nether_cache(cache, block_x, block_z)
        heights = np.where(lava, 31.0, 56.0).astype(np.float32)
        return ids, heights, lava

    source = NetherBiomeSource(int(seed))
    ids = source.sample_grid(block_x / 4.0, block_z / 4.0)
    coarse_resolution = min(int(resolution), 97)
    coarse_x, coarse_z = _coordinate_grid(
        coarse_resolution, x_extent, z_extent, coordinate_scale,
    )
    density = VanillaTerrainSampler(int(seed), 'nether').density_points(
        np.rint(coarse_x).astype(np.int64), 31,
        np.rint(coarse_z).astype(np.int64),
    )
    rows = np.rint(np.linspace(0, coarse_resolution - 1, int(resolution))).astype(int)
    lava = density[np.ix_(rows, rows)] <= 0.0
    heights = np.where(lava, 31.0, 56.0).astype(np.float32)
    return ids.astype(np.int16), heights, lava


def _family_grid(biome_ids, dimension):
    output = np.empty(np.asarray(biome_ids).shape, dtype='<U20')
    mapping = OVERWORLD_FAMILY if dimension == 'overworld' else _NETHER_NAME
    fallback = 'plains' if dimension == 'overworld' else 'nether_wastes'
    for value in np.unique(biome_ids):
        output[biome_ids == value] = mapping.get(int(value), fallback)
    return output


def minecraft_biome_grid(
    seed, resolution=256, x_extent=(-4096.0, 4096.0), z_extent=None,
    coordinate_scale=1.0, showcase=False,
):
    """Return exact Java 1.16.1 Overworld biome families."""
    biome_ids, _ = overworld_surface_sample(
        seed, resolution, x_extent, z_extent, coordinate_scale,
    )
    return _family_grid(biome_ids, 'overworld')


def minecraft_nether_biome_grid(
    seed, resolution=256, x_extent=(-2048.0, 2048.0), z_extent=None,
    coordinate_scale=1.0, showcase=False,
):
    """Return the exact 1.16.1 four-field MultiNoise classification."""
    biome_ids, _, _ = nether_surface_sample(
        seed, resolution, x_extent, z_extent, coordinate_scale,
    )
    return _family_grid(biome_ids, 'nether')


def _raw_biome_rgb(biome_ids, dimension='overworld'):
    """Map raw Java 1.16.1 biome IDs cleanly to cartographic RGB."""
    ids = np.asarray(biome_ids)
    families = _family_grid(ids, dimension)
    definitions = OVERWORLD_BIOMES if dimension == 'overworld' else NETHER_BIOMES
    output = np.zeros((*ids.shape, 3), dtype=float)
    for name, definition in definitions.items():
        output[families == name] = to_rgb(definition.base_color)
    for raw_id in np.unique(ids):
        hex_color = _RAW_BIOME_HEX.get(int(raw_id))
        if hex_color is not None:
            output[ids == raw_id] = to_rgb(hex_color)
    return output


def cartographic_terrain_rgba(
    biome_ids,
    heights=None,
    dimension='overworld',
    lava=None,
    flat=False,
    relief_strength=1.0,
    shoreline_accent=True,
):
    """Render clean, smooth hillshaded Minecraft biomes without texture aliasing."""
    rgb = _raw_biome_rgb(biome_ids, dimension=dimension)

    if not flat and heights is not None:
        h = np.asarray(heights, dtype=float)
        if dimension == 'overworld':
            # Smooth gentle NW directional lighting + elevation hypsometry
            smooth_h = gaussian_filter(h, sigma=0.8)
            gx = sobel(smooth_h, axis=1) / 8.0
            gz = sobel(smooth_h, axis=0) / 8.0
            # NW light vector (-x, +z) in origin='lower' coordinates
            slope_shade = (-0.65 * gx + 0.65 * gz) * 0.045 * relief_strength
            elev_tint = np.clip((h - 64.0) / 70.0, -0.16, 0.22) * 0.55 * relief_strength
            is_water = np.isin(biome_ids, list(WATER_BIOME_IDS))
            shade = np.where(
                is_water,
                np.clip(0.95 + (h - 62.0) * 0.008, 0.78, 1.05),
                np.clip(0.97 + slope_shade + elev_tint, 0.66, 1.22),
            )
            rgb = np.clip(rgb * shade[..., None], 0.0, 1.0)
            if shoreline_accent:
                # Subtle bright/dark coastal edge separating water from land
                water_f = is_water.astype(float)
                edge = (np.abs(sobel(water_f, axis=0)) + np.abs(sobel(water_f, axis=1))) > 0.5
                coast_land = edge & (~is_water)
                coast_water = edge & is_water
                rgb[coast_land] = np.clip(rgb[coast_land] * 0.84, 0.0, 1.0)
                rgb[coast_water] = np.clip(rgb[coast_water] * 1.14 + 0.04, 0.0, 1.0)
        elif dimension == 'nether':
            smooth_h = gaussian_filter(h, sigma=0.85)
            gx = sobel(smooth_h, axis=1) / 8.0
            gz = sobel(smooth_h, axis=0) / 8.0
            slope_shade = (-0.6 * gx + 0.6 * gz) * 0.028 * relief_strength
            elev_tint = np.clip((h - 58.0) / 65.0, -0.22, 0.22) * relief_strength
            shade = np.clip(0.96 + slope_shade + elev_tint, 0.64, 1.22)
            rgb = np.clip(rgb * shade[..., None], 0.0, 1.0)

    if lava is not None:
        lava_mask = np.asarray(lava, dtype=bool)
        if np.any(lava_mask):
            lava_core = np.asarray(to_rgb('#E96D1F'))
            lava_glow = np.asarray(to_rgb('#FFB840'))
            # Blend lava clearly with a warm bright coastline rim
            lava_f = lava_mask.astype(float)
            rim = (np.abs(sobel(lava_f, axis=0)) + np.abs(sobel(lava_f, axis=1))) > 0.5
            rgb[lava_mask] = 0.24 * rgb[lava_mask] + 0.76 * lava_core
            lava_edge = rim & lava_mask
            rgb[lava_edge] = 0.45 * rgb[lava_edge] + 0.55 * lava_glow

    rgba = np.ones((*rgb.shape[:2], 4), dtype=float)
    rgba[..., :3] = np.clip(rgb, 0.0, 1.0)
    return rgba


@lru_cache(maxsize=None)
def _texture(filename):
    pixels = np.asarray(Image.open(_TEXTURES / filename).convert('RGBA'), dtype=float) / 255.0
    return pixels[:16, :16]


def _texture_rgb(definition, block_x, block_z):
    texture = _texture(definition.texture)
    columns = np.mod(np.floor(block_x).astype(np.int64), 16)
    rows = np.mod(np.floor(block_z).astype(np.int64), 16)
    sampled = texture[rows, columns, :3]
    tint = _TEXTURE_TINT.get(definition.key)
    if tint is not None:
        luminance = np.mean(sampled, axis=-1, keepdims=True)
        sampled = np.clip((0.42 + 0.78 * luminance) * np.asarray(to_rgb(tint)), 0.0, 1.0)
    return sampled


def terrain_rgba_from_sample(
    biome_ids, heights, block_x, block_z, dimension='overworld', lava=None,
    flat=False, textured=False,
):
    """Turn exact generator samples into a clean cartographic or textured RGBA map."""
    if not textured:
        return cartographic_terrain_rgba(
            biome_ids, heights=heights, dimension=dimension, lava=lava, flat=flat,
        )

    families = _family_grid(biome_ids, dimension)
    definitions = OVERWORLD_BIOMES if dimension == 'overworld' else NETHER_BIOMES
    output = np.zeros((*families.shape, 4), dtype=float)
    for name, definition in definitions.items():
        selected = families == name
        if flat:
            output[selected, :3] = to_rgb(definition.base_color)
        else:
            texture = _texture_rgb(definition, block_x, block_z)
            output[selected, :3] = texture[selected]

    if not flat and heights is not None:
        gradient_z, gradient_x = np.gradient(np.asarray(heights, dtype=float))
        shade = np.clip(0.94 + 0.028 * gradient_x - 0.032 * gradient_z, 0.72, 1.10)
        output[..., :3] = np.clip(output[..., :3] * shade[..., None], 0.0, 1.0)

    if lava is not None:
        definition = NETHER_TERRAIN_CLASSES['lava']
        texture = _texture_rgb(definition, block_x, block_z)
        selected = np.asarray(lava, dtype=bool)
        output[selected, :3] = (
            0.52 * output[selected, :3] + 0.48 * texture[selected]
        )
    output[..., 3] = 1.0
    return output


def minecraft_terrain_rgba(
    seed, resolution=512, dimension='overworld',
    x_extent=(-4096.0, 4096.0), z_extent=None,
    coordinate_scale=1.0, showcase=False, relief_strength=1.0,
):
    """Return a clean cartographic hillshaded terrain raster."""
    if z_extent is None:
        z_extent = x_extent
    if dimension == 'overworld':
        biome_ids, heights = overworld_surface_sample(
            seed, resolution, x_extent, z_extent, coordinate_scale,
        )
        return cartographic_terrain_rgba(
            biome_ids, heights=heights, dimension='overworld',
            relief_strength=relief_strength,
        )
    if dimension == 'nether':
        biome_ids, heights, lava = nether_surface_sample(
            seed, resolution, x_extent, z_extent, coordinate_scale,
        )
        return cartographic_terrain_rgba(
            biome_ids, heights=heights, dimension='nether', lava=lava,
            relief_strength=relief_strength,
        )
    raise ValueError(f'Unsupported dimension: {dimension}')


def biome_texture_swatch(name, size=24, cartographic=True):
    definitions = {**OVERWORLD_BIOMES, **NETHER_TERRAIN_CLASSES}
    definition = definitions[name]
    output = np.zeros((int(size), int(size), 4), dtype=float)
    if cartographic:
        base = np.asarray(to_rgb(definition.base_color))
        accent = np.asarray(to_rgb(definition.accent_color))
        y = np.linspace(0.0, 1.0, int(size))[:, None]
        x = np.linspace(0.0, 1.0, int(size))[None, :]
        mix = 0.25 * (x + (1.0 - y))
        output[..., :3] = np.clip((1.0 - mix[..., None]) * base + mix[..., None] * accent, 0.0, 1.0)
    else:
        coordinates = np.arange(int(size), dtype=float)
        block_x, block_z = np.meshgrid(coordinates, coordinates)
        output[..., :3] = _texture_rgb(definition, block_x, block_z)
    output[..., 3] = 1.0
    return output


def draw_minecraft_terrain(
    ax, extent, seed, dimension='overworld', resolution=512,
    alpha=0.94, zorder=0, coordinate_scale=1.0, showcase=False,
    relief_strength=1.0,
):
    rgba = minecraft_terrain_rgba(
        seed, resolution=resolution, dimension=dimension,
        x_extent=(extent[0], extent[1]), z_extent=(extent[2], extent[3]),
        coordinate_scale=coordinate_scale, showcase=showcase,
        relief_strength=relief_strength,
    )
    rgba[..., 3] *= float(alpha)
    return ax.imshow(
        rgba, extent=extent, origin='lower', interpolation='bilinear',
        zorder=zorder, aspect='auto',
    )
