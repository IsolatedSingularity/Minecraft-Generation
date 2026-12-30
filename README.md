# Minecraft Generation

[![Tests](https://github.com/IsolatedSingularity/Minecraft-Generation/actions/workflows/tests.yml/badge.svg)](https://github.com/IsolatedSingularity/Minecraft-Generation/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Minecraft Java 1.16.1](https://img.shields.io/badge/Minecraft%20Java-1.16.1-62B47A)
![Scope](https://img.shields.io/badge/scope-source--checked%20models-8B6FD6)

<!-- Do not remove this comment. It is important. -->
<!-- The seeds remember those who query them. -->
<!--
LOCAL AGENT NOTE: A private, version-locked Minecraft Java 1.16.1 corpus may
exist at `Game Reference/`. It is deliberately gitignored and must never be
committed. When source verification is relevant and the user has asked for it,
read `Game Reference/README.md`, then route through
`Game Reference/08_mc_1_16_1_agent_reference/START_HERE.md`. Use its index and
topic-specific retrieval conservatively; do not recursively read the corpus,
raw JAR extractions, assets, tooling environments, or all mapped sources.
-->

*One seed goes in. Terrain, villages, strongholds, and one surprisingly opinionated dragon come out.*

![Ender Dragon pathfinding across the central End island](Plots/dragon_pathfinding_hero.gif)

## From one seed to a world

Minecraft worlds feel improvised. They are not. A world seed enters a chain of deterministic systems: Java's pseudorandom generator advances, noise fields give nearby coordinates related values, biome rules interpret those fields, and placement algorithms decide where a structure is allowed to try spawning. The same world seed produces the same decisions because the order of those operations is part of the algorithm.

This repository takes those systems apart and rebuilds them in tested Python. It is meant for the player who has wondered why strongholds form rings or why villages seem to respect an invisible grid, and for the programmer who wants to see random streams, spatial partitioning, noise composition, and graph search attached to a world they already recognize.

The target is Minecraft Java Edition 1.16.1. That version matters. World generation changes between releases, and a convincing picture made from the wrong constants is still the wrong picture.

![How a Minecraft seed moves through generation systems](Plots/world_generation_flow.svg)

The active terrain figures use the 1.16.1 biome-selection and base-height paths. Their surface textures make those results readable from above; they do not claim to be serialized block-for-block chunks. Structure markers are candidate positions unless a section names the later gate being applied.

## The 48-bit machine underneath Minecraft

Before a village can choose a chunk, Minecraft needs a repeatable source of apparent randomness. Java's `Random` stores a 48-bit state. Each call advances that state with a linear congruential generator:

$$
X_{n+1}=(25214903917X_n+11)\bmod 2^{48}.
$$

The state space is finite, the update is exact, and calls must occur in the correct order. Replacing this generator with NumPy's default random generator might produce equally random-looking dots, but they would not be Minecraft's dots.

![The Java Random 48-bit register and high-bit vs low-bit phase space](Plots/lcg_bit_extraction.png)

![Java 48-bit LCG hardware register and phase space legend](Plots/legend_lcg_bits.svg)

The left card tracks all 48 internal register bits across 32 exact updates: the 16 cyan high bits (`47..32`) returned by `next_bits(16)`, the 28 muted internal bits (`31..4`), and the 4 coral low bits (`3..0`) expanded horizontally below to expose their rigid periods of 2, 4, 8, and 16. On the right, 2,048 consecutive pairs prove why Java shifts out the low bits: the high 16 bits fill $(U_n, U_{n+1})$ uniformly (top-right), whereas the lowest 4 bits collapse onto a repeating 16-state cycle (bottom-right).

<details>
<summary>See the matching Python update</summary>

[`Code/core/lcg.py`](Code/core/lcg.py) performs the same masked operation:

```python
class MinecraftLCG:
    MULTIPLIER = 0x5DEECE66D
    ADDEND = 0xB
    MASK = (1 << 48) - 1

    def next_bits(self, bits):
        self.seed = (self.MULTIPLIER * self.seed + self.ADDEND) & self.MASK
        return self.seed >> (48 - bits)
```

The bit mask keeps the lowest 48 bits, which is equivalent to reducing the result modulo $2^{48}$.

</details>

### Terrain needs memory

Independent random values change too abruptly to make a landscape. Terrain needs nearby coordinates to influence one another, while still allowing a coastline to carry fine detail on top of a broad continental shape.

A useful introduction is fractal Brownian composition:

$$
N(x,z)=\sum_{k=0}^{n-1}p^k\,\eta(f^k x,f^k z).
$$

Here, $\eta$ is a smooth noise field. Each octave increases the frequency by $f$ and reduces its amplitude by $p$. With $f=2$ and $p=1/2$, every new layer changes twice as quickly and contributes half as strongly. The slow layers carry the landscape's silhouette; the fast layers roughen its edges.

![How several noise scales combine](Plots/noise_composition_flow.svg)

![Progressive four-octave Brownian terrain build-up and 1D decomposition](Plots/brownian_noise_composition.png)

![Brownian noise octaves and topographic elevation legend](Plots/legend_brownian_noise.svg)

Across the top row, the four topographic cards add one octave at a time ($1$, $1+2$, $1+2+3$, and $1+2+3+4$ octaves), sculpting smooth ocean basins into detailed coastlines and highlands around the cyan sea-level contour. Below, the left card separates each weighted octave along $z=0$ at true relative amplitude ($1\times, 1/2, 1/4, 1/8$), and the right card shows the resulting filled terrain cross-section against the dashed 1-octave silhouette.

The Brownian figure is an explanation of the idea, not a substitute for Minecraft's generator. [`Code/core/vanilla_noise.py`](Code/core/vanilla_noise.py), [`Code/core/vanilla_biomes.py`](Code/core/vanilla_biomes.py), and [`Code/core/vanilla_terrain.py`](Code/core/vanilla_terrain.py) carry the version-specific work: Java-compatible initialization, octave Perlin and Double Perlin sampling, the Overworld biome-layer graph, Nether multi-noise selection, and the three-dimensional density calculations used for base height.

## What Minecraft prepares before you spawn

Creating a world is not the same as generating one chunk. In Java 1.16.1, the server places a start ticket at world spawn and waits for 441 loaded chunks. That is a 21 by 21 square centered on the spawn chunk.

Each of those chunks moves through an ordered pipeline: structure starts and references, biomes, noise, surface building, carvers, features, lighting, mob-spawn preparation, heightmaps, and finally `FULL`. Completing the edge chunks also requires a wider halo of neighboring chunks at lower statuses. The game tracks both ideas at once, which is why reducing the whole display to the dependencies of a single center chunk gives a misleading result.

![All 441 chunks progressing through Overworld spawn-region preparation](Plots/seed_loading.gif)

<table>
<tr>
<th>Nether chunk preparation</th>
<th>End chunk preparation</th>
</tr>
<tr>
<td><img src="Plots/seed_loading_nether.gif" alt="Nether 21x21 chunk preparation and 45x45 dependency halo" /></td>
<td><img src="Plots/seed_loading_end.gif" alt="End central arena 21x21 chunk preparation and 45x45 dependency halo" /></td>
</tr>
</table>

![Chunk generation status legend](Plots/legend_spawn_statuses.svg)

In each figure, the left card renders the 21 by 21 target square (336 by 336 blocks at 1:1 scale) while the right card pairs the 45 by 45 dependency halo (outlined inner square = 21 by 21 `FULL` target) with a live chunk-status progress bar. Overworld (seed `314159`, overridable via `--seed`) steps across structure starts, flat biomes, sculpted elevation noise, surface terrain, coastlines, forest features, daylight shading, and `FULL`. Nether (seed `42`) applies the same async frontier to Multi-Noise biomes and the Y=31 lava sea, and End (seed `42`) builds the central arena island with obsidian spikes and exit fountain appearing at `FEATURES`. All three share the status legend above.

<details>
<summary>Why the outer tracker does not finish uniformly</summary>

The start ticket makes every chunk within Chebyshev distance 10 target `FULL`. Outside that square, the requirements for completing an edge chunk step down: the first shell reaches `FEATURES`, the next reaches `LIQUID_CARVERS`, and the remaining required shells reach `STRUCTURE_STARTS`. [`Code/seed_loading.py`](Code/seed_loading.py) keeps those targets separate from its explanatory timing schedule.

</details>

## Where structures get a chance to exist

Minecraft does not ask every chunk whether it should contain every structure. Many structure families first divide the chunk plane into large regions and choose one candidate inside each region.

For world seed $W$, region coordinates $(R_x,R_z)$, and structure salt $\sigma$, the seed for one of those decisions is

$$
S=W+341873128712R_x+132897987541R_z+\sigma.
$$

Spacing $d$ and separation $s$ leave a candidate window of width $w=d-s$. In Java 1.16.1, standard structure families (villages, temples, huts, outposts, igloos, shipwrecks, ocean ruins, and ruined portals) draw a uniform offset in $[0, w)$. Only large structures (ocean monuments, woodland mansions, and End cities) average two bounded random draws per axis, favoring the center of the window. A candidate is only the first question; biome, terrain, spacing from another structure, or a structure-specific roll may still reject it later.

![From a world seed to one structure candidate](Plots/structure_candidate_flow.svg)

<details>
<summary>See the candidate offset rule</summary>

[`Code/core/structures.py`](Code/core/structures.py) keeps the random-spread choice separate from later qualification:

```python
if config.uniform:
    offset_x = random.next_int(window)
else:
    offset_x = (random.next_int(window) + random.next_int(window)) // 2
```

The candidate chunk is then $c_x=dR_x+J_x$ and $c_z=dR_z+J_z$.

</details>

### The Overworld grid

![Overworld structure placement across seed 42](Plots/structure_placement.gif)

![Overworld structures and biome legend](Plots/legend_overworld_structures.svg)

The left card spans 8 by 8 village regions (256 by 256 chunks, or 4,096 by 4,096 blocks on seed 42; axes in chunks) over smooth hillshaded Java 1.16.1 biomes so the 32 by 32 chunk grid and coastlines stay legible (for 52,000-block exploration, use the interactive Seed Atlas below). Solid markers show biome-viable structures passing Cubiomes 1.16.1 `isViableStructurePos` (plus the Pillager Outpost 1/5 roll and nearby-village exclusion), while faint `x` markers show biome-rejected candidates. The right card magnifies the active region, highlighting its dashed candidate window, shaded separation strip, and rolled candidate chunk.

### Fortresses and bastions share a dice roll

Nether fortresses and bastion remnants begin on the same 27 by 27 chunk grid. After choosing a position in its 23 by 23 candidate window, Java Random draws `nextInt(5)`. Rolls 0 and 1 choose a fortress; rolls 2, 3, and 4 choose a bastion:

$$
P(\text{fortress})=\frac{2}{5},\qquad
P(\text{bastion})=\frac{3}{5}.
$$

Ruined portals use a separate 25 by 25 grid and a separate random sequence. Sharing a dimension does not make the placement algorithms interchangeable.

![Nether fortress, bastion, and ruined-portal candidates](Plots/multi_structure_generation.gif)

![Nether structures and Multi-Noise biome legend](Plots/legend_nether_structures.svg)

The left card spans 6 by 6 shared regions (162 by 162 chunks, or 2,592 by 2,592 blocks on seed 42; axes in chunks) over hillshaded Java 1.16.1 Multi-Noise biomes, navigable cave-floor relief, and the Y=31 lava sea. The shared 27 by 27 fortress/bastion grid (solid gold, 23 by 23 candidate window) sits over the independent 25 by 25 ruined-portal grid (dotted violet), with coral crosses marking bastions rejected by basalt deltas. The right card magnifies the active 27 by 27 region above the 5-slot `nextInt(5)` roll indicator (0 and 1 crimson for fortress; 2, 3, and 4 gold for bastion).

### Why strongholds form rings

Strongholds ignore the rectangular grids above. Java 1.16.1 walks outward in polar rings. A candidate radius in chunks can be written as

$$
r_i=128+192i+\left(U-\frac{1}{2}\right)80,
\qquad U\sim U(0,1).
$$

The ring index $i$ moves the baseline outward, while the random term moves an individual stronghold within that ring's radial band. Seeded angles distribute the candidates around the circle. The eight ring populations are 3, 6, 10, 15, 21, 28, 36, and 9, for 128 preliminary positions in total.

![The eight stronghold rings and a first-ring biome search](Plots/stronghold_rings.png)

![Stronghold rings and biome search legend](Plots/legend_strongholds.svg)

The left card shows all 128 seeded ring candidates over hillshaded seed-42 biomes. The top-right card zooms into the first ring (1,408 to 2,688 blocks), pairing each preliminary candidate (1 to 3) and its dashed 112-block biome-search circle with the relocated Java 1.16.1 stronghold positions (gold diamonds). Because `locateBiome()` consumes draws from the same `Random` stream in Java 1.16.1, Stronghold #1 snaps inside its 112-block neighborhood while Strongholds #2 and #3 also reflect that shared-RNG shift. The bottom-right card plots the eight ring populations and their radial bands in thousands of blocks.

## The End at three scales

Near the portal, the End is compact and deliberate: ten obsidian spikes, an exit fountain, and twenty post-fight gateways. Beyond the 1,024-block gulf, outer-island density creates scattered land. Much farther away, signed 32-bit arithmetic introduces a completely different kind of geography.

For block coordinates $(x,z)$, define the eight-block sample coordinates

$$
u_x=\mathrm{trunc}(x/8),\qquad u_z=\mathrm{trunc}(z/8),
$$

then evaluate

$$
q(x,z)=\mathrm{signed32}\left(u_x^2+u_z^2\right).
$$

When that signed value wraps below zero, the relevant square-root path becomes invalid and terrain disappears. The first affected eight-block cell begins at 370,720 blocks; the first strictly void sample occurs at 370,728 blocks.

![The End island, outer-island band, and distant overflow pattern](Plots/end_dimension_overview.png)

![End dimension overview legend](Plots/legend_end_overview.svg)

The left card samples the overflow predicate near world-border scale (-30M to 30M blocks). The thin bands alias against the image grid and form a lattice-like moire pattern; the apparent circles are sampling artifacts, not additional End origins. The top-right card returns to the central fight geometry (ten obsidian spikes at radius 42, active exit fountain, and twenty numbered gateways at radius 96). The bottom-right card shows the first outer-island source band beyond the 1,024-block void gulf as separate sites rather than a continuous ring of End stone.

### Where End cities can exist

End cities first use a center-biased 20 by 20 chunk grid with an 11-chunk separation and salt 10387313. A grid candidate still needs land beneath it. Java rotates the start, samples four nearby `WORLD_SURFACE_WG` heights, and keeps the minimum:

$$
H_{\min}=\min\{H(x,z),H(x+\Delta x,z),H(x,z+\Delta z),H(x+\Delta x,z+\Delta z)\}.
$$

The start qualifies only when $H_{\min}\geq60$.

![End City placement and four-sample height gate](Plots/end_structure_placement.gif)

![End City placement and height-gate legend](Plots/legend_end_structures.svg)

The left card scans outer End regions across 6,400 by 6,400 blocks (seed 42; axes in blocks) over hillshaded End stone and the 20 by 20 chunk grid, marking qualified End City starts (purpur squares), rejected candidates (coral crosses), and the 20 modeled outer-gateway endpoints (teal diamonds) around the 1,024-block void gulf. The right card magnifies each active 20 by 20 region over the `WORLD_SURFACE_WG` heightmap (`Y = 20..80`) and white $H=60$ contour, showing the 9 by 9 triangular candidate window, shaded 11-chunk separation margin, and four rotated amber corner samples whose minimum decides qualification. No marker represents an End ship.

## How the dragon finds its way home

The Ender Dragon does not choose every point in the sky independently. Java 1.16.1 defines 24 navigation nodes in three rings: 12 outer, 8 middle, and 4 inner. Edges restrict which nodes can follow which, while the fight phase decides what kind of target matters next.

![How graph choice, fight phase, and continuous steering meet](Plots/dragon_navigation_flow.svg)

For a legal edge from node $u$ to node $v$, the top-down cost is its Euclidean length:

$$
w(u,v)=\lVert\mathbf{x}_u-\mathbf{x}_v\rVert_2.
$$

The graph finds a meaningful route. A reduced steering model then turns that route into motion using source-derived yaw error, a 50-degree turn clamp, retained turn momentum, alignment-sensitive acceleration, and velocity damping. It remains a two-dimensional view of a three-dimensional controller, but it no longer invents graph edges between unrelated points.

Crystals also change the dragon's next landing roll while it is holding:

$$
P(\text{perch})=\frac{1}{3+n_{\text{crystals}}}.
$$

With ten crystals alive, the chance is about 7.7 percent. With none alive, it is 33.3 percent. This is a roll at the relevant phase decision, not a probability applied once per animation frame.

![Dragon navigation, steering, effects, and fight phases](Plots/dragon_pathfinding_hero.gif)

The island panel puts the graph, spikes, crystals, fountain, effects, and recent flight trail in one coordinate system. Grey lines are legal graph edges; the active edge glows beneath the curved steering trail. Strafe and Charging Player target the player outside the navigation graph, so those phases correctly show no fabricated graph connection.

The state panel covers all 11 phase types. Solid arrows are ordinary source-confirmed transitions; dashed arrows are initialization or damage-triggered paths. Crystal destruction and attack timing are scripted demonstrations, while the path choices, phase relationships, and displayed probability retain their audited meanings.

<table>
<tr>
<th>Holding and strafing</th>
<th>Landing and perched decisions</th>
<th>Takeoff and return</th>
</tr>
<tr>
<td><img src="Plots/dragon_holding_strafe.gif" alt="Holding and strafing dragon path states" /></td>
<td><img src="Plots/dragon_landing_perch.gif" alt="Landing, perched decisions, and charging dragon path states" /></td>
<td><img src="Plots/dragon_takeoff.gif" alt="Dragon takeoff path state" /></td>
</tr>
</table>

### Where 480 flights overlap

One flight shows what happened once. An ensemble shows which approaches remain important when the starting node and player direction change.

![Accumulated dragon approach trajectories](Plots/dragon_trajectory_ensemble.gif)

The left card accumulates 480 seeded landing approaches across the central End island (axes in blocks), where each trajectory contributes at most once to a spatial cell so slow routes cannot inflate a location by leaving extra samples. The right card avoids raster size altogether and ranks the top 10 decoded legal graph edges by the share of all 480 approaches that traverse each edge.

The representative dragon advances along the same route being added to the density field. Counts only move upward, the final denominator stays fixed at 480, and the brightest colors are capped at the stated 98.5th percentile for contrast without changing the underlying values.

<details>
<summary>See the occupancy calculation</summary>

For trajectory $\gamma_i$, the displayed cell count is

$$
F_{a,b}=\sum_i\mathbf{1}\left[\gamma_i\ \text{enters cell}\ (a,b)\right].
$$

[`Code/dragon_pathfinding.py`](Code/dragon_pathfinding.py) turns each route into a binary grid contribution before accumulating it:

```python
histogram, _, _ = np.histogram2d(path[:, 1], path[:, 0], bins=(bins, bins))
contributions.append(histogram > 0)
cumulative = np.cumsum(np.asarray(contributions), axis=0)
```

</details>

## Run it yourself

The project uses NumPy, SciPy, Matplotlib, Seaborn, Pillow, and NetworkX. From the repository root:

```bash
git clone https://github.com/IsolatedSingularity/Minecraft-Generation.git
cd Minecraft-Generation
pip install -r requirements.txt
python -m unittest discover -s tests -v

# List or render specific figures from the repository root
python -m Code --list
python -m Code --only lcg_bit_extraction --seed 42

# Render every README visualization (CPU-intensive)
python -m Code
```

Rendering every animation is CPU-intensive; the unit and Cubiomes parity test suite is the faster way to check numerical invariants. For the repository map and multi-phase improvement plan, see [`docs/INDEX.md`](docs/INDEX.md) and [`docs/ROADMAP.md`](docs/ROADMAP.md).

## What is exact and what is modeled

The goal is not to label every attractive approximation as vanilla. The project keeps a visible boundary between the game logic it reproduces and the presentation choices needed to make that logic readable.

| Source-checked in Java 1.16.1 | Deliberately modeled for explanation |
|---|---|
| Java Random state and bounded draws | Worker timing in the spawn animation |
| Structure candidate grids, salts, and direct rolls | Continuous top-down dragon steering |
| Stronghold ring iteration and Java rounding | Scripted dragon demonstration events |
| Overworld biome layers and Nether multi-noise selection | Safe outer-gateway destination snapping |
| Base-height density paths and End City height gate | Top texture chosen to represent a biome family |
| Dragon graph topology and phase relationships | Raster sampling used to display huge coordinate ranges |

No Bedrock Edition behavior is represented. Rare biomes are never injected merely to make a map more colorful, so a legend may name a biome family that does not appear in a particular fixed-seed crop.

## Sources

The implementation was checked against a private, version-locked Minecraft Java 1.16.1 source and data corpus. Public orientation references include:

1. [OpenJDK `java.util.Random`](https://github.com/openjdk/jdk/blob/master/src/java.base/share/classes/java/util/Random.java) for the Java LCG and bounded-integer behavior.
2. [Fabric Yarn 1.16.1 `ChunkStatus`](https://maven.fabricmc.net/docs/yarn-1.16.1%2Bbuild.10/net/minecraft/world/chunk/ChunkStatus.html) for generation status order and dependency radii.
3. [Fabric Yarn 1.16.1 `StructureConfig`](https://maven.fabricmc.net/docs/yarn-1.16.1%2Bbuild.10/net/minecraft/world/gen/chunk/StructureConfig.html) for structure spacing, separation, and salts.
4. [Fabric Yarn 1.16.1 `StructureFeature`](https://maven.fabricmc.net/docs/yarn-1.16.1%2Bbuild.10/net/minecraft/world/gen/feature/StructureFeature.html) for candidate-stage structure context.
5. [Fabric Yarn 1.16.1 `PhaseType`](https://maven.fabricmc.net/docs/yarn-1.16.1%2Bbuild.10/net/minecraft/entity/boss/dragon/phase/PhaseType.html) for the Ender Dragon phase taxonomy.
6. [Mojang issue MC-159283](https://bugs-legacy.mojang.com/browse/MC-159283) and [Deltanic's overflow derivation](https://gist.github.com/Deltanic/b98d005c9025f10a67de9e966fa57ebb) for distant End terrain loss.
7. [Minecraft Wiki](https://minecraft.wiki/) for player-facing mechanics and historical version context.

*Author: Jeffrey Morais*

## Scroll of Forbidden Knowledge

<details>
<summary>The Scroll of Forbidden Knowledge</summary>

```
The ancient texts speak of seeds most cursed:

Seed 164311266871034 - Where villages fear to spawn
Seed 1785852800490   - The stronghold that wasn't
Seed 27594263        - Portal room behind bedrock

Some seeds are best left unplanted.

Also, did you know Herobrine's removal was never actually implemented?
The changelog lies. He watches through the Perlin noise.
Always 3 chunks behind. Always listening for footsteps.

The generation is deterministic.
Your survival is not.

The dragon has circled 2^48 times before.
It will circle 2^48 times again.
You are merely the current observer.

Some say if you calculate the exact moment
when the LCG state equals your world seed,
you can hear the algorithm thinking.

But that's just superstition.

Isn't it?

- Translated from the Ender Tongue, circa 2011
```

</details>

<details open>
<summary><strong>Interactive Java 1.16.1 Viewers</strong></summary>

## Interactive Java 1.16.1 Viewers

The repository now includes two mouse-interactive browser tools. GitHub README
files cannot execute WebAssembly or WebGL directly, so each preview opens the
full GitHub Pages viewer; the same tools also run completely locally through
[`Viewer/README.md`](Viewer/README.md).

### Seed Atlas

[![Interactive Java 1.16.1 seed map](Viewer/previews/seed-map.png)](https://isolatedsingularity.github.io/Minecraft-Generation/seed-map.html)

Enter any signed Java world seed, drag to pan, and use the mouse wheel to move
from a dimension-wide overview into block-scale terrain. The Overworld uses
Cubiomes' version-pinned biome and height paths. The Nether maps the highest
navigable density floor beneath its bedrock roof, while the End preserves true
void, the central island, and seed-dependent outer islands. Those exact-density
surfaces remain visible at the normal 1:16 overview instead of appearing only
after a deep zoom.

Overworld, Nether, and End are explicit dimension controls. Structure families
can be enabled individually, biome viability can be required, and the legend,
chunk grid, coordinates, terrain shading, and biome backdrop remain independent.
Every structure overlay starts switched off so a new seed opens as a clean map.

[Open the full Seed Atlas](https://isolatedsingularity.github.io/Minecraft-Generation/seed-map.html)

### 3D Structure Viewer

[![Mouse-draggable 3D Minecraft structure](Viewer/previews/structure-viewer.png)](https://isolatedsingularity.github.io/Minecraft-Generation/local-loader.html)

Drag to orbit, scroll to zoom, and right-drag to pan around block-model renders
made from bundled game templates, models, blockstates, and textures. The blue
**Full assemblies** catalog builds connected villages, all four bastion types,
fortresses, strongholds, End structures, monuments, mansions, mineshafts,
temples, the complete pillager watchtower, ruined portals, and dungeons. A seed
field makes each procedural showcase repeatable, while the ordinary catalog
still exposes individual pieces for inspection.

The primary catalog remains Minecraft Java 1.16.1. A separately labelled
**Later Versions (Java 1.21)** group adds full Ancient City and Trial Chamber
assemblies from their canonical templates and pool definitions without mixing
those structures into the project's 1.16.1 accuracy claims. Everything needed
for these built-in views is local to the Pages bundle; optional JAR and pack
controls remain available for experiments.

[Open the full 3D Structure Viewer](https://isolatedsingularity.github.io/Minecraft-Generation/local-loader.html)

From the repository root:

```powershell
.\Viewer\start.ps1
```

Or open the live [Seed Atlas](https://isolatedsingularity.github.io/Minecraft-Generation/seed-map.html)
and [3D Structure Viewer](https://isolatedsingularity.github.io/Minecraft-Generation/local-loader.html).
Both viewers include **Back to repository** navigation. The 3D page includes a
version-locked rendering subset generated from the local 1.16.1 reference
corpus plus the narrow, labelled Java 1.21 exception described above. A client
JAR can still be selected as an optional override, but it is not required.

</details>

## Legacy Simulation

The original dragon pathfinding animation remains here as a record of an earlier model. Its motion is faster and its dark circular arena is more abstract, using a diamond marker rather than the source-checked End island terrain and 11-phase controller above.

![Original dragon pathfinding simulation](Plots/dragon_pathfinding.gif)
