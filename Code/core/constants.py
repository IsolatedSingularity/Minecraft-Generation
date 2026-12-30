"""
Minecraft Generation Constants

Authentic values from Minecraft's world generation.
"""

# ============================================================================
# VISUAL STYLING
# ============================================================================

# Shared scientific dark theme
BACKGROUND_COLOR = '#090B12'
PANEL_COLOR = '#111622'
GRID_COLOR = '#273043'
TEXT_COLOR = '#F1F5F9'
MUTED_TEXT_COLOR = '#9AA8BC'
ACCENT_COLOR = '#65C7F7'

# Viridis-inspired palette for data visualization
PALETTE = {
    'purple': '#440154',
    'blue': '#31688E',
    'teal': '#35B779',
    'yellow': '#FDE725',
    'coral': '#FF6B6B',
    'cyan': '#4ECDC4',
    'gold': '#FFD700',
    'magenta': '#FF1493',
}

# ============================================================================
# WORLD GENERATION PARAMETERS
# ============================================================================

MINECRAFT_VERSION = 'Java 1.16.1'

CHUNK_SIZE = 16  # Blocks per chunk

# Village generation
VILLAGE_SPACING = 32  # Chunks between village region centers
VILLAGE_SEPARATION = 8  # Minimum chunks between villages
VILLAGE_SALT = 10387312

# Overworld structures sharing the 32 x 32 random-spread region grid.
DESERT_PYRAMID_SALT = 14357617
JUNGLE_PYRAMID_SALT = 14357619
SWAMP_HUT_SALT = 14357620
PILLAGER_OUTPOST_SALT = 165745296

# Additional Java 1.16.1 Overworld random-spread structures.
IGLOO_SPACING = 32
IGLOO_SEPARATION = 8
IGLOO_SALT = 14357618
MANSION_SPACING = 80
MANSION_SEPARATION = 20
MANSION_SALT = 10387319
SHIPWRECK_SPACING = 24
SHIPWRECK_SEPARATION = 4
SHIPWRECK_SALT = 165745295
OCEAN_RUIN_SPACING = 20
OCEAN_RUIN_SEPARATION = 8
OCEAN_RUIN_SALT = 14357621
OVERWORLD_RUINED_PORTAL_SPACING = 40
OVERWORLD_RUINED_PORTAL_SEPARATION = 15

# Nether Fortress generation  
FORTRESS_SPACING = 27
FORTRESS_SEPARATION = 4
FORTRESS_SALT = 30084232

# Ocean Monument generation
MONUMENT_SPACING = 32
MONUMENT_SEPARATION = 5
MONUMENT_SALT = 10387313

# End city random-spread grid. End cities additionally require a suitable
# outer-island biome and generation height.
END_CITY_SPACING = 20
END_CITY_SEPARATION = 11
END_CITY_SALT = 10387313

# ============================================================================
# STRONGHOLD RING DEFINITIONS
# ============================================================================

STRONGHOLD_RINGS = [
    # Java 1.16.1 candidate ranges. The final structure location is selected
    # by a biome search around the approximate candidate.
    {'count': 3, 'min_radius': 1408, 'max_radius': 2688, 'color': '#FF6B6B'},
    {'count': 6, 'min_radius': 4352, 'max_radius': 5888, 'color': '#4ECDC4'},
    {'count': 10, 'min_radius': 7424, 'max_radius': 8960, 'color': '#45B7D1'},
    {'count': 15, 'min_radius': 10496, 'max_radius': 12032, 'color': '#96CEB4'},
    {'count': 21, 'min_radius': 13568, 'max_radius': 15104, 'color': '#FFEAA7'},
    {'count': 28, 'min_radius': 16640, 'max_radius': 18176, 'color': '#DDA0DD'},
    {'count': 36, 'min_radius': 19712, 'max_radius': 21248, 'color': '#87CEEB'},
    {'count': 9, 'min_radius': 22784, 'max_radius': 24320, 'color': '#F0E68C'},
]

TOTAL_STRONGHOLDS = sum(ring['count'] for ring in STRONGHOLD_RINGS)  # 128

# ============================================================================
# ENDER DRAGON AI PARAMETERS
# ============================================================================

# Dragon behavioral states (all 11 Java 1.16.1 PhaseType phases)
DRAGON_STATES = [
    'HOLDING_PATTERN',     # Circling the outer ring
    'STRAFE_PLAYER',       # Attack runs with fireballs
    'LANDING_APPROACH',    # Navigating toward fountain entry node
    'LANDING',             # Descending to perch on fountain
    'TAKEOFF',             # Launching back into the air
    'SITTING_FLAMING',     # Dragon breath attack while perched
    'SITTING_SCANNING',    # Scanning for player while perched
    'SITTING_ATTACKING',   # Roaring before breathing flame
    'CHARGING_PLAYER',     # Direct charge attack at player
    'DYING',               # Flying toward fountain upon defeat
    'HOVER',               # Hovering in place (initial/fallback phase)
]

# Dragon arena dimensions
END_PILLAR_COUNT = 10
END_PILLAR_RADIUS = 42  # Java 1.16.1 spike-circle radius
END_FOUNTAIN_RADIUS = 8

# Java 1.16.1 path-node radii. These are horizontal path coordinates,
# while each node's Y coordinate is selected from the End heightmap.
DRAGON_OUTER_RING_RADIUS = 60
DRAGON_INNER_RING_RADIUS = 40
DRAGON_CENTER_RING_RADIUS = 20

# Node counts per ring
DRAGON_OUTER_NODE_COUNT = 12
DRAGON_INNER_NODE_COUNT = 8
DRAGON_CENTER_NODE_COUNT = 4

# Exact 24-node adjacency bitmasks from EnderDragonEntity.
DRAGON_NODE_CONNECTIONS = [
    6146, 8197, 8202, 16404, 32808, 32848,
    65696, 131392, 131712, 263424, 526848, 525313,
    1581057, 3166214, 2138120, 6373424, 4358208, 12910976,
    9044480, 9706496, 15216640, 13688832, 11763712, 8257536,
]

# AI parameters
DRAGON_BASE_PERCH_PROBABILITY = 1/3  # With 0 crystals
DRAGON_CRYSTAL_PERCH_MODIFIER = 1  # Added to denominator per crystal

# Java 1.16.1 Nether structure placement.
NETHER_STRUCTURE_SPACING = 27
NETHER_STRUCTURE_SEPARATION = 4
NETHER_STRUCTURE_SALT = 30084232
NETHER_RUINED_PORTAL_SPACING = 25
NETHER_RUINED_PORTAL_SEPARATION = 10
RUINED_PORTAL_SALT = 34222645

# ============================================================================
# BIOME CLASSIFICATION THRESHOLDS
# ============================================================================

BIOME_COLORS = {
    'Ocean': '#1E3A8A',
    'Plains': '#22C55E',
    'Desert': '#EAB308',
    'Forest': '#16A34A',
    'Taiga': '#0EA5E9',
    'Mountains': '#6B7280',
    'Swamp': '#84CC16',
    'Tundra': '#E0E0E0',
    'Savanna': '#BDB76B',
    'Jungle': '#228B22',
}
