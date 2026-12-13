# World v2 spec: random Tracks, varied Looks, perception instead of privileged State

This is the buildable spec for **world v2**. It changes the simulator, expert, dataset and model-facing interfaces to move the project:

- from one fixed Track to a **Track family** of random Tracks that always keep a Fork;
- from per-episode colour jitter to a per-episode **Look** (colours, lighting, texture, car shape);
- from a model that reads the true State to one that sees an **Observation** (three Frames, a wheel-speed reading, the Instruction).

The spec also fixes the **interface contract** the follow-up model work (new Encoders and WAMs) relies on, and a **hand-off certificate** (§16) that must pass before that work starts.

Sources: every decision here was made in a ticket of [`MAP.md`](MAP.md), and each section links to its ticket. Vocabulary follows repo-root `CONTEXT.md`, which the tickets already updated: Track family, Track spec, Track seed, Held-out Track, Look, Look spec, Look seed, Held-out Look, Recoverable start, Observation, Speed reading, Pre-history, Track-relative labels, Displaced Frame, Outward offset, Privileged, Pace ratio, Encoder, Fork reference, Clip, Learned Driver.

This spec only adds to the earlier contracts: Step 1 (`.scratch/step1-simulator/SPEC.md`), Step 2 (`.scratch/step2-expert/SPEC.md`), Step 3 (`.scratch/step3-dataset/SPEC.md`), Steps 4–8 (`.scratch/step4-vae`, `.scratch/step5-8-model`) and Step 9 (`.scratch/step9-closed-loop/SPEC.md`). Where this spec doesn't mention something, the earlier spec stands. Measurements are in `research/` and `prototypes/*/RESULTS.md`. Prototype code in `prototypes/` is the **reference implementation** wherever this spec names it. §18 lists clarifications made while compiling.

**Scope:** simulator, expert, dataset and interfaces. **No model is trained on world v2 here.** That work belongs to the follow-up map.

---

## 1. Scope and layout

### 1.1 What changes, by ticket

| Area | Ticket | Sections |
|---|---|---|
| Track family, Track spec, generator | [A random Track family with a Fork](issues/03-random-track-family.md) (from [Research 02](issues/02-research-random-tracks-and-appearance.md)) | §2 |
| Look, renderer, Look Probes | [Car and scene appearance](issues/04-car-and-scene-appearance.md) | §3 |
| Expert, Recoverable starts | [The expert on random Tracks](issues/05-expert-on-random-tracks.md) | §4 |
| Observation, Pre-history, speed reading | [What the model observes](issues/06-what-the-model-observes.md) | §5 |
| Track-relative labels, readout gate | [Track-relative readout on the v1 encoders](issues/01-track-relative-readout-on-v1-encoders.md), [Track-relative labels and readout](issues/07-track-relative-labels-and-readout.md) | §6, §11 |
| Dataset v2 | [Dataset v2](issues/08-dataset-v2.md) | §7 |
| Model-facing contract, closed loop, v1 compatibility, certificate | [Interface contract](issues/09-interface-contract.md) | §8–§13, §16 |

### 1.2 Modules

| Module | Status | Change |
|---|---|---|
| `toycar.track` | changed | `TrackSpec`, `Track(spec)`, the generator `generate` / `draw_track`, named specs `V1_TRACK` and `WIDE_FORK`, track-relative labels (§2, §6) |
| `toycar.look` | **new** | `LookSpec`, `sample_look`, contrast rules, Look Probes, v1 colour Probes, `lift_render_params` (§3) |
| `toycar.render` | changed | `render(state, track, look)` with a uint8 sub-pixel background cache keyed on (Track spec, Look spec) (§3.4) |
| `toycar.env` | changed | `reset(seed, start, *, track_spec, look, accept)`; the Recoverable-start predicate comes from `toycar.expert` (§4) |
| `toycar.expert` | changed | profile cache keyed on the Track spec; `recoverable(track)` predicate; `fork_reference` (§4, §12.4). **The control law is unchanged.** |
| `toycar.observe` | **new** | `Observation`, `Observer`, `pre_history`, `speed_reading` (§5) |
| `toycar.dataset` | changed | `FORMAT_VERSION = 2`, recorder, reader API, v1 lift (§7) |
| `toycar.replay`, `toycar.drive` | changed | recordings store Track spec + Look spec; `--track-seed` / `--look-seed` (§7.11) |
| `wam.encoder` | **new** | `Encoder` protocol, `load` by `kind` (§8) |
| `wam.data` | **new** | `FrameSampler`, `ClipSampler`, `WindowSampler`, car masks (§9) |
| `wam.model`, `wam.flow`, `wam.train`, `wam.policy` | changed | 194-Token layout, Observation input, `LegacyPolicy` (§10) |
| `wam.readout` | **new** | `fit`, `Readout.predict`, `evaluate`, `THRESHOLDS`, CLI (§11) |
| `wam.drive`, `wam.closedloop`, `wam.evaluate` | changed | privileged Drivers, v2 sets, Pace ratio, counterfactual Fork references (§12) |
| `wam.carcheck`, `wam.compressor` | changed | lit-colour matching, Look Probes; the compressor becomes the `vae` Encoder kind (§8, §12.6) |

- `toycar` stays numpy-only with no torch, as in Step 3.
- **Fixed in world v2:**
  - physics and the physical car (4.4 × 2.5 m, kinematic bicycle at 15 Hz, V_MAX 10 m/s, lateral-accel clamp, Crash rule at 2.8 m);
  - the overhead camera over the whole 40 m × 40 m frame;
  - the Frame (64 × 64, 0.625 m/px, 4× supersampling);
  - road half-width 2.5 m and kerb 0.3 m;
  - a two-colour car;
  - the Expert's control law and constants.

---

## 2. Tracks: the random Track family

([A random Track family with a Fork](issues/03-random-track-family.md); generator from [research 02](research/02-random-tracks-and-appearance.md), Deliverable 1; reference code `prototypes/02-track-gen/forkfirst.py`, `polyfillet.py`, `prototypes/03-track-family/family.py`)

### 2.1 Track spec

A **Track spec** fully defines a Track. Readers build Tracks from specs and **never regenerate** from a seed.

```python
@dataclass(frozen=True)
class TrackSpec:                       # hashable: the key of every per-Track cache
    generator: str                     # "ff-1" for generated Tracks, "named" for V1_TRACK / WIDE_FORK
    seed: int | None                   # Track seed (provenance only); None for named specs
    name: str | None                   # "v1" / "wide_fork" for named specs, else None
    start: tuple[float, float, float]  # Fork pose (x, y, θ): Station 0, start of both Routes
    chord_m: float                     # Fork chord c
    bulge_m: float                     # Fork bulge b (apex offset of each Branch)
    tail: tuple[tuple, ...]            # primitives from the Merge back to the Fork: ("line", L) | ("arc", R, Δθ)
    def to_json(self) -> dict          # {"generator", "seed", "name", "start", "chord_m", "bulge_m", "tail": [[...], ...]}
    @classmethod
    def from_json(cls, d: dict) -> TrackSpec
```

- **The Fork is symmetric 3-arc, as in v1.** α = 2·atan(2b / c), ρ = c / (4·sin α).
  - Outer Route = `[("arc", ρ, −α), ("arc", ρ, 2α), ("arc", ρ, −α), *tail]`.
  - Inner Route = `[("arc", ρ, α), ("arc", ρ, −2α), ("arc", ρ, α), *tail]`.
  - Both start at `start`. Merge Station = 4ρα.
- `Route` keeps its Step 1 primitive semantics: Station = arc length from the Fork, increasing clockwise. Arcs with Δθ > 0 turn clockwise on screen, which is a right turn when travelling `cw`.
- **JSON round trip:** a spec survives `json.dumps` / `json.loads` and rebuilds both Routes identically (poses equal to 1e-9). The prototype measured ≈ 590 B per spec and 0.14 ms per build.

**Named specs:**

- `TrackParams` stays, as one way to build a spec. `TrackParams.spec() -> TrackSpec` runs the existing stadium validation, then emits:
  - `start` = (cx − straight/2, cy − end_radius, 0);
  - `chord_m` = `fork_length_m`, `bulge_m` = `bulge_m`;
  - `tail` = `[("arc", end_radius, π), ("line", straight), ("arc", end_radius, π)]`.
- `V1_TRACK = TrackParams().spec()` with `name="v1"`.
- `WIDE_FORK = TrackParams(bulge_m=7.0).spec()` with `name="wide_fork"`.
- `Track(V1_TRACK)` reproduces today's `Track.default()` exactly: same Routes, same lengths, same `merge_station_m`.

### 2.2 `Track`

```python
class Track:
    def __init__(self, spec: TrackSpec | TrackParams = V1_TRACK) -> None   # TrackParams → .spec()
    spec: TrackSpec
    outer: Route; inner: Route
    length_m: float; fork_station_m: float = 0.0; merge_station_m: float
    @classmethod
    def default(cls) -> Track                     # Track(V1_TRACK)
    # unchanged: route, locate, distance_to_centerline, distance_grid, car_corners, is_crash
```

- `track.params` is removed.
  - `is_crash` uses the module constants `ROAD_HALF_WIDTH_M = 2.5`, `KERB_M = 0.3` and `REACH_M = 2.8`.
  - Every cache keyed on `TrackParams` keys on `track.spec` instead: `render._layout`, `expert._PROFILES`, `dataset._track` and `drive.condition_track`.
- **Carried over unchanged** to every generated Track, because they use only `route()`, `locate`, `length_m`, `fork_station_m = 0` and `merge_station_m`:
  - the start rule, Station, laps, Passages, Direction and `last_branch`.
  - The generator keeps the infield right of clockwise travel, so "Station increasing clockwise" and "outer bulges outward" hold on every Track.

### 2.3 Generator `ff-1`

`generate(seed: int) -> TrackSpec` either returns a spec or raises `TrackReject(reason)`. It is a port of `forkfirst.generate` + `polyfillet.check` with `family.CFG`:

```python
GENERATOR_VERSION = "ff-1"
GEN = dict(K=(4, 8), b=(5.5, 7.0), c_extra=(0.0, 6.0), lead=(1.0, 3.0), fork_tangent=(3.0, 8.0),
           R=(4.5, 12.0), max_defl_deg=120.0, h=(10.0, 20.0), spread=(0.35, 1.0), L=(60.0, 140.0))
R_MIN_GEN = 4.5        # m, every arc (Fork arcs and fillets)
MARGIN_M = 0.7         # kerb edge to frame edge → centreline in [3.5, 36.5]²
D_SEP_M = 8.0          # clearance between road parts far apart along the Route
ISLAND_MIN_M = 5.4     # 2b − 2·REACH_M
KEEP_CONVEX = 0.2      # convex-only Tracks kept with this probability
```

The algorithm uses `rng = default_rng(seed)`, with draws in this order:

1. **Fork.**
   - Draw b ~ U(5.5, 7).
   - c_min(b) = the first c in `np.arange(10.0, 40.0, 0.05)` with ρ(c, b) ≥ 4.5.
   - Draw c ~ U(c_min, c_min + 6).
   - Draw the lead before and the lead after the Fork, U(1, 3) each (one call, 2 values).
   - Draw the fillet tangent budgets at the Fork edge's two ends, tA, tB ~ U(3, 8) (one call, 2 values).
   - The Fork edge length is E_f = tA + lead_b + c + lead_a + tB.
2. **Polygon.**
   - Draw K ~ `integers(4, 9)`, then the interior centre height h ~ U(10, 20). The Fork edge runs from A = (−E_f/2, 0) to B = (E_f/2, 0), and the interior is +y.
   - Place K − 2 more vertices at increasing angle from B round to A about C = (0, h):
     - angles: the sorted `(i + 0.5 + U(±0.35)) / (K−2)` fractions of the span;
     - radii: U(spread) per vertex × one common U(0.8·min(r_A, r_B), 1.2·max(r_A, r_B)).
   - Reject `turning` if the deflections don't sum to 2π. Reject `defl` if any |deflection| > 120°.
3. **Fillets.**
   - Each vertex gets the tangent budget min(half of each adjacent edge). At A and B, the Fork-edge side uses tA / tB instead.
   - R_max = budget / tan(|defl| / 2).
   - Draw R ~ U(4.5, 12) per vertex and cap it at R_max. Reject `fillet` if any R < 4.5.
4. **Rotate and place.**
   - Draw the rotation U(0, 2π).
   - Sample the outer Route every 0.5 m. Reject `too_big` if its extent exceeds the allowed box [3.5, 36.5].
   - Otherwise draw the offset U(0, 1)² inside the free space.
5. **Checks** on both Routes, sampled every 0.25 m. These are the decided Track checks.
   - Island 2b − 5.6 ≥ 5.4 m (`island`).
   - Route length in [60, 140] m (`length`).
   - Centreline in [3.5, 36.5]² (`bounds`).
   - Clearance ≥ 8 m between points more than π·8/2 ≈ 12.6 m apart along the Route, circular (`clearance`).
   - All radii ≥ 4.5 m already hold by construction.

**Expert drivability is not a generator check** ([05](issues/05-expert-on-random-tracks.md)); the dataset build certifies it (§4.2).

**Drawing a Track for a slot:**

```python
TRACK_STRIDE = 100_000
def draw_track(block: int, k: int) -> TrackSpec:
    """First accepted seed of block + k·TRACK_STRIDE + attempt, attempt = 0, 1, …"""
```

- A seed is accepted if `generate` succeeds and the Track isn't thinned.
- **Convex thinning:** a Track with no concave corner (no fillet deflection < 0) is kept only if `default_rng([seed, 99]).random() < KEEP_CONVEX`. This gives ≈ 25 % of Tracks with a concave corner.
- Reaching `TRACK_STRIDE` attempts raises `RuntimeError`. The prototype's maximum was 3,326 attempts.

**Measured** (prototype, keep 0.2, 854 Tracks):

| Quantity | Value |
|---|---|
| acceptance | 0.17 % |
| time per accepted Track | 89 ms (≈ 7 min of CPU for 4,800 Tracks) |
| Tracks with a concave corner | 24.5 % |
| K = 4 / 5 / 6 / 7 / 8 | 44 / 27 / 15 / 11 / 2.6 % |
| corner R p10 / p50 / p90 | 4.7 / 6.0 / 10.2 m |
| tightest corner p50 | 4.64 m |
| Route length p5–p95 | 90–106 m |

These are recorded facts, not targets. Contact sheet: `prototypes/03-track-family/sheet_keep0.2.png`.

**Golden test:** `generate(seed)` reproduces the geometry (`start`, `chord_m`, `bulge_m`, `tail`, to 1e-9) of the first 50 specs in `prototypes/03-track-family/out/specs_n1000_spread0.35_keep0.2.jsonl`. Copy these into `tests/golden/track_specs_ff.jsonl`. The prototype field `"generator": "ff-0.1"` becomes `"ff-1"`. Those seeds were drawn with thinning, so the test also checks that `draw_track`'s thinning keeps them.

---

## 3. Looks: car and scene appearance

([Car and scene appearance](issues/04-car-and-scene-appearance.md); reference code `prototypes/04-appearance/looks.py`; ranges and measurements in its [RESULTS.md](prototypes/04-appearance/RESULTS.md))

### 3.1 Look spec

A **Look** is everything about how a Frame looks, drawn once per episode and static over it. A **Look spec** stores every drawn value. Readers never resample.

```python
@dataclass(frozen=True)
class LookSpec:
    grass: RGBf; road: RGBf; kerb: RGBf; body: RGBf; nose: RGBf   # float RGB in [0, 255], full precision
    grass_tex: str = "flat"           # flat | noise | gradient | checker
    grass_tex_amp: float = 0.0        # levels (noise)
    grass_tex_scale_m: float = 4.0    # noise feature size / checker square
    grass2: RGBf | None = None        # second colour (gradient, checker)
    road_tex: str = "flat"            # flat | fine
    road_tex_amp: float = 0.0
    brightness: float = 1.0
    wb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    grad_levels: float = 0.0          # ± levels at the Frame edges
    grad_dir: float = 0.0             # rad
    car_len: float = 1.0              # drawn length / physical length
    car_wid: float = 1.0
    nose_frac: float = 0.35
    nose_shape: str = "rect"          # rect | wedge
    decor: tuple = ()                 # ((x, y, r, RGBf), ...)
    probe: str | None = None          # Look Probe name, None for a training Look
    seed: int = 0                     # Look seed; also seeds the texture noise
    sampler: str = "look-1"
    def to_json(self) -> dict; @classmethod def from_json(cls, d) -> LookSpec
```

- A Look seed + sampler version produce a Look spec. **Look seeds are independent of Track seeds**, so any Look can sit on any Track.
- `lift_render_params(rp: RenderParams) -> LookSpec` builds the **v1 Look**: the five colours as given, flat textures, identity lighting, default car shape (1.0, 1.0, 0.35, rect), no decor, `sampler="v1"`.

### 3.2 Sampler `look-1`: training ranges

`sample_look(seed) -> LookSpec` uses `default_rng([seed, 4])`, in the order of `looks.sample_look`. Colours are drawn in HSV (H in degrees, S and V in [0, 1]) and converted with `colorsys` to float RGB × 255.

| Knob | Training range |
|---|---|
| Grass colour | H ∈ [0, 360) minus the held-out wedge [270, 330]; S ∈ [0.15, 0.8]; V ∈ [0.2, 0.75] |
| Road colour | any H; S ∈ [0, 0.25]; V ∈ [0.12, 0.75] |
| Kerb colour | with p = 0.15 kerb = road (v1's `no_kerb`); else any H, S ∈ [0, 1], V ∈ [0.3, 1] |
| Car body | H ∈ [0, 360) minus the held-out wedge [165, 205]; S ∈ [0.5, 1]; V ∈ [0.45, 1] |
| Car nose | any H; S ∈ [0.3, 1]; V ∈ [0.3, 1] |
| Brightness | × U(0.8, 1.2), applied to the whole composed Frame |
| White balance | per channel × U(0.93, 1.07) |
| Gradient | linear across the Frame, ± U(0, 15) levels at the edges, direction U(0, 2π) |
| Grass texture | flat 50 % / value noise 35 % (feature size U(2, 6) m, amplitude U(4, 12) levels) / two-colour linear gradient 15 % (second colour H ± 30°, S ± 0.2 clipped to [0.1, 0.9], V ± 0.15 clipped to [0.15, 0.8]; direction from the texture stream) |
| Road texture | flat 70 % / fine noise 30 % (2 × 2 sub-pixel cells, amplitude U(2, 6) levels) |
| Car shape (visual only) | drawn length × U(0.9, 1.1), width × U(0.9, 1.1), nose fraction U(0.25, 0.45); rectangle body + rectangle nose, centred on the physical car |
| Per-Frame pixel noise | none |

The colours and the two lighting gains are drawn together. If the contrast rules (§3.3) fail, those draws are repeated, continuing the same stream. Textures, gradient and car shape are drawn after acceptance. This takes 1.5 draws per Look on average (p95 3), 0.23 ms.

**The car shape is visual only.** Physics, the Crash rule, the Expert and every pose label keep the 4.4 × 2.5 m physical car centred on (x, y).

### 3.3 Contrast rules

The rules use ΔE76 in CIELAB (sRGB, D65; `looks.lab`) on the **lit** colours: colour × brightness × white balance, clipped to [0, 255], with the gradient ignored.

| Pair | ΔE ≥ |
|---|---|
| grass–road | 20 |
| body–road, body–grass | 25 |
| nose–road, nose–grass | 25 |
| nose–body | 30 |

The kerb is unconstrained (0.3 m ≈ ½ px). Before the nose rule existed, ≈ 7 % of Looks had a nose merging with the background, which left the heading ambiguous by 180°.

### 3.4 Rendering

```python
def render(state: State, track: Track, look: LookSpec = V1_LOOK, resolution: int = 64) -> np.ndarray   # uint8 (64, 64, 3)
def background(track: Track, look: LookSpec) -> Background     # cached; holds sub (256, 256, 3) uint8 and the lit 64×64 base Frame
```

`V1_LOOK = lift_render_params(RenderParams())`. Render order:

1. **Classes** (grass / kerb / road) at sub-pixel level from `track.distance_grid`, as in Step 1. Cached per Track spec.
2. **Sub-pixel background**, 256 × 256 × 3:
   - grass colour, plus the grass texture (noise and gradient direction from `default_rng([look.seed, 5])`, in the order of `looks.background`);
   - kerb colour;
   - road colour, plus the road texture;
   - then decor discs on top.
   - **Round and clip to uint8.** The uint8 array *is* the definition, so a cache of it is exact.
3. **Car**, drawn at sub-pixel level over a copy of the background, inside the car's bounding box expanded to whole output pixels. This is the Step 1 rule with reach = ½·hypot(drawn length, drawn width) (§18 C23):
   - the body rectangle (drawn length × width);
   - then the nose: the rectangle's front `nose_frac`, or with `wedge` the triangle (full width at its back, a point at the front), where the body rectangle loses its two front corners.
4. **4 × 4 block mean** in float64.
5. **Lighting:**
   - out = mean × brightness × wb[channel] + g, where g = grad_levels · 2 · (u·cos(dir) + w·sin(dir));
   - u, w ∈ (−0.5, 0.5) are output-pixel centre coordinates (column, row);
   - then `round` (half to even, numpy), clip to [0, 255], uint8.

- **Resolution.** Textures, decor and the gradient are defined in world space (metres), so `resolution ≠ 64` works for viewers (`--hires`, `rerender`, keyboard mode):
  - fine road noise is a 128 × 128 grid of 0.3125 m cells;
  - the value-noise lattice and checker squares are in metres;
  - the sub-pixel grid is `resolution × 4`, sampling the same world-space texture (nearest cell).

  At 64 this equals the prototype's sub-pixel definition. Only 64 × 64 Frames are hashed, cached or used as data (§18 C24).
- **Bit-identity with v1.** For a v1 Look (flat, identity lighting, default car), `render` equals today's renderer **bit for bit**, because mean × 1.0 × 1.0 + 0.0 is exact. `data/step3-v1`'s `frames_sha256` checks this on open (§7.10).
- **Cache.** `background(track, look)` is an LRU over (Track spec, Look spec) in memory (size 64), replacing `render._layout`'s `lru_cache(16)` on `TrackParams`. A background build takes ≈ 29 ms. With a cached background, rendering runs at ≈ 15,000 Frames/s on one core (v1: ≈ 5,000).
- `CarEnv` renders with the Look given at `reset` (§4.1).

### 3.5 Held-out Look Probes

Eight **Look Probes**, never in training. Each changes one knob of the episode's own training Look:

| Probe | Change |
|---|---|
| `cyan_car` | body H ∈ [165, 205] (training S / V ranges) |
| `magenta_grass` | grass H ∈ [270, 330] (training S / V ranges), flat texture |
| `white_road` | road S ∈ [0, 0.1], V ∈ [0.82, 0.95] |
| `checker_grass` | two-colour checker, 2 m squares (second colour H + 20°, V + 0.2 capped at 0.8) |
| `dim` | brightness = 0.6 |
| `bright` | brightness = 1.4 |
| `wedge_nose` | triangular nose, nose fraction 0.45 |
| `decor` | 1–4 static off-road discs, 2–4 m across (r ~ U(1, 2)), ≥ 0.3 m clear of the kerb, centres in U(2, 38)², colour ≥ 25 ΔE from body and nose |

```python
LOOK_PROBES = ("cyan_car", "magenta_grass", "white_road", "checker_grass", "dim", "bright", "wedge_nose", "decor")
def probe_look(name: str, base: LookSpec, track: Track) -> LookSpec       # stream default_rng([base.seed, 77]), fresh per Probe
def look_set(look_seed: int, track: Track) -> dict                        # {"train": …, 8 Probes: …, "heldout": "<name>"}
```

- **Colour Probes** (`cyan_car`, `magenta_grass`, `white_road`) redraw their knob inside the held-out range until the contrast rules hold. After every 50 failures, the rest of the Look is redrawn (`sample_look(rng.integers(2**30))`, keeping `seed`). A colour Probe therefore never produces an unreadable Frame by accident.
- The other five Probes apply their change without a contrast check (§18 C9).
- **`heldout` pointer:** `LOOK_PROBES[default_rng([look_seed, 78]).integers(8)]`, uniform over the eight. The held-out-Look set is a training Look plus one Probe, chosen this way.
- `long_car` (research 02) is dropped: it sits 0.4 px past the training maximum.
- **Golden test:** `look_set` reproduces the Look specs that the prototype `record.look_specs` gives for 20 (Look seed, Track spec) pairs. Generate that file once from the prototype into `tests/golden/look_specs.jsonl`.

### 3.6 v1 colour Probes

`brown_grass`, `light_road`, `blue_car` and `no_kerb` keep their v1 definitions, as **read-time overrides on the `train` Look**:

- `brown_grass`: grass = (120, 100, 50);
- `light_road`: road = (140, 140, 145);
- `blue_car`: body = (40, 80, 220);
- `no_kerb`: kerb = road.

They and the v1 default Look lie inside the training ranges, so they are **in-distribution regression checks**, not held-out tests. `wide_fork` is now a named Track spec, a geometry Probe (§2.1).

---

## 4. The expert and Recoverable starts

([The expert on random Tracks](issues/05-expert-on-random-tracks.md); [RESULTS.md](prototypes/05-expert/RESULTS.md))

### 4.1 Recoverable starts

```python
# toycar.expert
def recoverable(track: Track) -> Callable[[State, Direction], bool]:
    """True iff the clean Expert's feasibility rollout (Expert._feasible: clean law, ROLLOUT_S = 3 s, no Crash,
    within WRONG_BRANCH_M = 2.5 m of the Route) succeeds on at least one Route. Independent of the Instruction."""

# toycar.env
class CarEnv:
    def __init__(self, track: Track | None = None, max_steps: int = ...) -> None
    def reset(self, seed: int, start: StartSpec | None = None, *, track_spec: TrackSpec | None = None,
              look: LookSpec | RenderParams | None = None,
              accept: Callable[[State, Direction], bool] | None = None) -> tuple[State, Info]
    start_redraws: int     # draws rejected by `accept` in the last reset (Crash redraws not counted)
```

- `track_spec` switches the env's Track for this and later episodes (built through the spec-keyed cache). `look` accepts a `RenderParams`, lifted with `lift_render_params`. `None` keeps the previous Track or Look.
  - (slice 4) The spec-keyed cache is `Track.of(spec)` (LRU of 64), so `recoverable(Track.of(spec))` and the env share one Track. `CarEnv(track, look, max_steps, resolution)`: the v1 `render_params` argument is renamed `look`; `env.look` returns it as given and `env.render_params` stays as its v1 alias.
- **Start draws.** The env draws a start from `default_rng(seed)` exactly as today. A draw that is a Crash, or that fails `accept`, is **redrawn from the same stream** (at most `MAX_RESET_ATTEMPTS` in total). Without `accept`, and on every v1 seed in 0–999 with it, the result is identical to v1.
- **Who uses it.** The dataset recorder and every v2 closed-loop set (§12.2) pass `accept=recoverable(track)`, so no model is scored on a start the Expert itself can't survive. The start sampler is a pure function of (Track spec, seed, StartSpec, accept).
- **Measured.**
  - On the family: 48 of 30,744 noisy episodes needed a redraw, all one start draw.
  - Afterwards: 0 crashes and 0 wrong-branch passages out of 103,186.
  - On v1 seeds 0–999: 0 redraws, 0 crashes, 0 wrong-branch passages.
  - The start box (±1 m, ±10°, 0–6 m/s) contains unrecoverable starts on tight arcs. v1 has them at the same rate on its Fork arcs.

### 4.2 Expert

- **No change to the control law, the speed profile or any constant.** The Step 2 Expert drove all 854 prototype Tracks with 0 crashes and 0 wrong-branch passages, clean and noisy.
- The profile cache key becomes `(track.spec, branch, d, a_lat_plan, v_cap)`.
- **Any Expert crash after the start while recording raises.** The dataset build therefore certifies each recorded Track as drivable, and there's no drivability filter in the generator.
  - There is no fallback: a crash stops the build and reopens [The expert on random Tracks](issues/05-expert-on-random-tracks.md), so a later Track attempt never silently replaces a slot.
  - The prototype saw 0 crashes in 30,744 noisy episodes on 854 Tracks.
- On the family: mean speed 5.9 m/s (5.3–6.4 per Track; v1 6.05); lap time p50 16.8 s (v1 14.6); ≈ 1.1 Fork Passages per 300-Tick episode (v1 1.3); 3.01 laps in 60 s clean (v1 4.00).

---

## 5. What the model observes

([What the model observes](issues/06-what-the-model-observes.md))

### 5.1 The Observation

The **Observation** at Tick t is three Frames, one speed reading and the Instruction. Nothing else.

| Field | Shape / dtype | Definition |
|---|---|---|
| `frames` | (3, 64, 64, 3) uint8 | Frames at t − 6, t − 3, t (oldest first). Ticks < 0 are the Pre-history (§5.2) |
| `speed` | () float32 | the speed reading at Tick t (§5.3) |
| `instruction` | () int64 | `INSTRUCTIONS` id (`outer` / `inner` / `any`); the model's Null Instruction stays a guidance device inside the model |

```python
OBS_OFFSETS = (-6, -3, 0)

@dataclass(frozen=True)
class Observation:                       # batched; numpy
    frames: np.ndarray                   # (B, 3, 64, 64, 3) uint8
    speed: np.ndarray                    # (B,) float32
    instruction: np.ndarray              # (B,) int64

class Observer:                          # one per episode
    def reset(self, track: Track, look: LookSpec, state: State, direction: Direction, instruction: Instruction,
              episode_seed: int) -> None # renders the Pre-history; Tick 0 = state
    def step(self, state: State) -> None # advance one Tick (7-deep ring buffer of Frames)
    def observation(self) -> Observation # B = 1
```

- (slice 5) `Observer(resolution=64)`. `reset` accepts a v1 `RenderParams` as the Look (rendered as its lifted Look, like `render`) and rejects an unknown Instruction. `Observation.stack(list)` concatenates along the batch axis. `HISTORY` = 7 is the ring-buffer depth. `pre_history` raises for k < 1. `speed_reading` returns an `np.float32` for scalar inputs, broadcasts `v` against `tick`, and raises for Ticks < 0.
- **No last Action and no yaw rate.** (x, y, θ, v) is the whole physical state; there's no actuator state. So yaw rate is redundant, and the last Action adds only the copycat shortcut. Either may return as a model-work ablation, not in the Observation.
- Speed comes from a wheel-speed sensor, not from Frames. Frame differencing at 0.625 m/px is too coarse: ≈ 4.7 / 1.2 / 0.6 m/s p95 error at a 1 / 4 / 8-Tick gap.

### 5.2 Pre-history

```python
def pre_history(s0: State, k: int) -> State:   # k ≥ 1 Ticks before Tick 0
    return State(s0.x - s0.v * DT * k * cos(s0.theta), s0.y - s0.v * DT * k * sin(s0.theta), s0.theta, s0.v)
```

For Ticks before 0, the car is rendered as if it had coasted straight: same θ and v, moved back along its heading. There's no Crash check; these States make Frames only. On a tight curve the ghost car is up to ≈ 2 m off the true path at −6. The same rule applies to dataset Windows (`frames(i, ticks)` with ticks < 0) and closed-loop resets, so every t ≥ 0 is a valid Window start.

### 5.3 Speed reading

```python
def speed_reading(v: float | np.ndarray, episode_seed: int, tick: int | np.ndarray) -> float | np.ndarray:
    b = default_rng([episode_seed, 7]).uniform(0.97, 1.03)          # per-episode bias
    eps = default_rng([episode_seed, tick, 8]).normal(0.0, 0.02)    # fresh every Tick
    return max(0.0, v * b * (1.0 + eps))                            # float32
```

- It is a pure function of (State, episode seed, Tick). It is never stored, and it is the same function in the dataset reader and in the `Observer`.
- In closed loop, `episode_seed` is the EpisodeSpec seed.

### 5.4 The privileged line

- **Model inputs are the Observation only.**
- **Privileged** (labels, readout and evaluation only, never a learned model's input):
  - State, the Track spec and Track seed, the Look spec;
  - the Track-relative labels, Station, Branch and Planned branch;
  - **Direction**, which the model infers from the history.
- The Expert and the Saboteurs stay privileged, as teacher and reference. Every **Learned Driver** gets the Observation only. This is enforced by construction (§12.1).

---

## 6. Track-relative labels

([Track-relative readout on the v1 encoders](issues/01-track-relative-readout-on-v1-encoders.md), [Track-relative labels and readout](issues/07-track-relative-labels-and-readout.md))

All labels are pure functions of (Track, State, Direction), so they are Privileged. They are computed on read, never stored (0.04 ms per pose).

```python
@dataclass(frozen=True)
class RelLabels:
    lateral_m: float        # + = right of travel
    rel_heading: float      # rad, wrapped to (−π, π]
    branch: int             # 0 outer, 1 inner, −1 shared
    curvature_ahead: float  # 1/m, + = turning right of travel
    station_m: float        # Station of the projection (bookkeeping, for EpisodeSet.labels)

def relative_labels(track: Track, x: float, y: float, theta: float, direction: Direction) -> RelLabels
def relative_labels_batch(track, states: np.ndarray, direction) -> dict[str, np.ndarray]   # (n, 4) → arrays
```

| Label | Unit | Definition | Use |
|---|---|---|---|
| lateral offset | m | signed distance from the **nearest Route** (`track.locate`'s choice, ties → outer), + = right of the episode's **Direction** of travel: `sgn · projection.lateral_m` with sgn = +1 cw, −1 ccw | readout **gate**; closed loop |
| relative heading | ° (stored in rad) | θ − tangent of the travel direction at the projection (Route tangent, + π for ccw), wrapped | readout **gate**; closed loop |
| branch | class | the nearest Route's Branch when its projection Station is in [fork, merge), else shared | readout, reported |
| curvature ahead | 1/m | `sgn ·` mean of `curvature_at` at the 11 Stations s + sgn·{0, 1, …, 10} m (mod L) of the nearest Route | readout, reported. Frames within 10 m before the fork section's entry in travel direction (the Fork for cw, the Merge for ccw) are excluded from its score |
| Station | m | unchanged | bookkeeping only, **not** a readout label |

- **Travel = the episode Direction**, not the car's nose. A turned-round car shows ≈ 180°. On readout Frames (displacement ≤ ±30°) the two coincide.
- **Nearest Route**, not the Planned Branch's: it is observable and Driver-independent, and |lateral| equals the Crash rule's and Step 9's `dist_m`.
- **Ties → outer within `TIE_M` = 1e-9 m** (`Track.nearest`, shared by `locate`). Off the Fork section both Routes are the same road and their distances differ only by rounding (≈ 1e-15 m); without the tolerance the choice, and so curvature ahead within 10 m of the fork section, would be a float coin flip.
- Speed is not a label: the speed reading is in the Observation.

---

## 7. Dataset v2

([Dataset v2](issues/08-dataset-v2.md); prototype `prototypes/08-dataset/record.py`, [RESULTS.md](prototypes/08-dataset/RESULTS.md))

### 7.1 Recorded set

```python
FORMAT_VERSION = 2
DEFAULT_DIR = Path("data/step3-v2")
SEED_BLOCKS = {"train": 1_000_000, "val": 2_000_000, "test": 3_000_000}            # episode seed, as v1
LOOK_BLOCKS = {"train": 11_000_000, "val": 12_000_000, "test": 13_000_000}          # Look seed
TRACK_BLOCKS = {"train": 1_000_000_000, "val": 2_000_000_000, "test": 3_000_000_000}
CLOSED_LOOP_TRACK_BLOCK = 9_000_000_000
LOOK_SEED_OFFSET = 10_000_000          # Look seed = episode seed + offset (dataset and closed loop alike)
TRACK_STRIDE = 100_000
EVAL_PICKS = 4096
EVAL_PICK_STREAMS = {"heldout_cells": 10, "train_cells": 11}
```

| | train | val | test |
|---|---|---|---|
| episodes | 4,800 | 600 | 600 |
| Tracks | 4,800 (one per episode) | 600 held-out | 600 held-out |
| Ticks per episode | 300 | 300 | 300 |

- **Episode k of a split:**
  - Track = `draw_track(TRACK_BLOCKS[split], k)`;
  - Look seed = `LOOK_BLOCKS[split] + k`;
  - episode seed = `SEED_BLOCKS[split] + k`, which drives the Expert, Bursts, the start (with Recoverable-start redraws) and the speed-sensor bias;
  - combination `COMBINATIONS[k mod 6]` (Instruction × Direction), as in v1.
- **One Track per episode, in every split.** val and test Tracks are held-out Tracks by construction (their seed blocks are disjoint from train's). Expect ≈ 5,300 train Fork Passages (v1 ≈ 6,200).
- **No v1-Track episodes.** The v1 Track and `wide_fork` are named specs for evaluation. `data/step3-v1` stays untouched.
- The Track-count knee (30 / 300 / 4,800 Tracks at a fixed episode count) is **not** part of Dataset v2. It is an optional separate recording for the follow-up map, which the format supports because `track_seed` is stored per episode.

### 7.2 Looks per episode and the Tracks × Looks table

Every episode stores its Look set: the `train` Look, the 8 Probe Looks derived from it, and the `heldout` pointer. **The reader chooses the Look.** Looks are render-only, so all cells come from the same recordings:

| | training Looks | held-out Looks |
|---|---|---|
| **train Tracks** | train split, `look="train"` | train picks, `look="heldout"` |
| **held-out Tracks** | val / test, `look="train"` (**gate cell**) | val / test, `look="heldout"` |

- A held-out-Look row differs from the gate cell only in the Probe's knob, because the Probe Looks derive from the episode's own `train` Look.
- **Training code only ever requests `look="train"`**, and a test asserts it (§16 check 7).

### 7.3 Displaced Frames

A **Displaced Frame** is the recorded State at (episode, Tick), moved off the line:

- `rng = default_rng([episode_seed, tick, 6])`;
- δ_lat = `rng.uniform(-2, 2)` m, then δ_θ = `rng.uniform(-30°, 30°)`;
- the car moves by δ_lat along the nearest Route's right-hand (cw) normal at the projection, and θ += δ_θ.

- Labels are computed at the displaced pose, with the episode's Direction.
- Displaced Frames are single Frames with no history, used for the readout only, both training and every eval cell. World-model and Encoder training see recorded Frames.
- A displaced pose may be a Crash; it is rendered anyway.
- Recorded off-line driving was rejected: its distribution is uncontrolled, it needs extra recordings, and the thresholds would lose their calibration.

### 7.4 Readout eval picks

```python
def eval_picks(self, n: int = EVAL_PICKS, stream: int = EVAL_PICK_STREAMS["heldout_cells"]) -> np.ndarray   # (n, 2) int32 (episode, tick)
```

- Pick j goes to episode ⌊j·E / n⌋, so the picks are spread evenly over episodes and combinations.
- Each episode's ticks are drawn without replacement from [0, T] with `default_rng([seed_i, stream])`, then sorted.
- **val / test:** one fixed set of 4,096 picks each (stream 10). Each pick is rendered under every Look:
  - `train` (the gate cell);
  - `heldout`;
  - each of the 8 Look Probes forced, giving 4,096 Frames per Probe row;
  - each of the 4 v1 colour Probes, applied on `train`.
- **train-Track cells:** 4,096 picks from the train split with stream 11, separate from readout training, rendered under `train` and `heldout`. A separate stream is the whole rule. About 4–5 % of the picks coincide with readout-training draws, which is acceptable for these report-only, in-distribution cells (§18 C25).
- About 15 cells × 4,096 Frames per Encoder evaluation. The streams are recorded in the manifest.

### 7.5 Files

```
data/step3-v2/
  manifest.json
  train.npz  val.npz  test.npz
  train_specs.jsonl  val_specs.jsonl  test_specs.jsonl
  cache/bg_{split}_{look}.npy        # optional, derived, not part of the dataset's identity (§7.8)
```

**`{split}.npz`** (uncompressed, no pickle):

- v1's per-Tick arrays, unchanged: `states`, `clean`, `executed`, `perturbed`, `planned_branch`, `station_m`, `branch`.
- Per-episode arrays:

| Array | dtype | Content |
|---|---|---|
| `k` | int32 | index in the split |
| `seed` | int64 | episode seed |
| `track_seed` | int64 | accepted Track seed |
| `look_seed` | int64 | Look seed |
| `instruction`, `direction`, `start_route` | int8 | as v1 |
| `length` | int32 | Ticks (= 300) |
| `start_redraws` | int16 | `env.start_redraws` |
| `frames_sha256` | `<U64` | SHA-256 of all T + 1 Frames under the `train` Look, in tick order |

`render_params` is dropped.

**`{split}_specs.jsonl`:** one line per episode, in split order:

```json
{"track": <TrackSpec.to_json()>, "looks": {"train": <LookSpec>, "cyan_car": <LookSpec>, …, "decor": <LookSpec>, "heldout": "<Probe name>"}}
```

**`manifest.json`:**

- **Provenance:** as v1. `source_sha256` covers `render.py`, `track.py`, `look.py`, `physics.py`, `env.py`, `expert.py`, `observe.py`.
- **Recipe:**
  - `format_version: 2`, `episode_ticks`, `episodes`;
  - `seed_blocks`, `track_blocks`, `look_blocks`, `track_stride`;
  - `generator_version`, `gen_config` (`GEN`, `KEEP_CONVEX`), `look_sampler_version`;
  - `combinations`, `start_rule` (`"start_spec(instruction, direction)"` with `"accept": "recoverable"`), `expert_params`;
  - `eval_pick_streams`, `displacement` (`{"lateral_m": 2.0, "heading_deg": 30.0, "stream": "[seed, tick, 6]"}`), `speed_sensor` (`{"noise": 0.02, "bias": [0.97, 1.03], "streams": ["[seed, 7]", "[seed, tick, 8]"]}`).
  - These replace v1's `track_params`, `render_defaults` and `colour_jitter`.
- **Summary:**
  - v1's fields;
  - per split: Track attempts (mean / max) and start redraws;
  - Route-length and K histograms;
  - concave share;
  - `heldout` Probe counts.

**Size:** 17.9 kB npz + 8.2 kB specs per episode, **≈ 150 MB** in total (v1: 96 MB).

**Computed on read, never stored:** Track-relative labels, the speed reading, the Pre-history and Displaced Frames.

### 7.6 Recording

`record(out, *, episodes=DEFAULT_EPISODES, length=EPISODE_TICKS, workers=None, force=False) -> Path`, with one episode per job. Each job:

1. Draws the Track.
2. Builds the Look set.
3. Runs the Expert (default `ExpertParams`) from `env.reset(seed, start_spec(i, d), track_spec=…, look=train_look, accept=recoverable(track))`.
4. Raises on any Crash.
5. Hashes the Frames.

**Cost:** ≈ 0.31 s of CPU per episode (Track generation 154 ms, Expert 78 ms, background 42 ms, Frame hash 31 ms). The full set is ≈ 0.5 CPU-h, **≈ 4 min wall on 8 workers**. Recording is deterministic: the same code and arguments give byte-identical npz and jsonl files (§14).

### 7.7 Reader API (`toycar.dataset`)

```python
def open_dataset(path, *, check: bool = True) -> Dataset            # format_version 1 or 2

class EpisodeSet:
    name: Split
    def __len__(self) -> int
    def episode(self, i: int) -> Episode                             # + track_seed, look_seed, start_redraws, track_spec
    def track(self, i: int) -> Track                                 # built from the spec, cached by spec
    def look(self, i: int, name: str = "train") -> LookSpec          # "train" | "heldout" | a Look Probe | a v1 colour Probe
    def frames(self, i: int, ticks: Sequence[int] | None = None, look: str = "train",
               displace: bool = False) -> np.ndarray                 # (n, 64, 64, 3); ticks < 0 → Pre-history
    def labels(self, i: int, ticks: Sequence[int] | None = None, displace: bool = False) -> dict[str, np.ndarray]
    def speed_reading(self, i: int, ticks: Sequence[int] | None = None) -> np.ndarray     # (n,) float32
    def windows(self, *, horizon: int = 16, future_frames: Sequence[int] | None = None,
                clean_future: bool = True, look: str = "train") -> Windows
    def eval_subset(self, n: int = 2048, **window_kwargs) -> Windows                     # unchanged rule
    def eval_picks(self, n: int = EVAL_PICKS, stream: int = 10) -> np.ndarray

def frame_dataset(es: EpisodeSet, look: str = "train", displace: bool = False) -> FrameItems
```

- `probe=` arguments are replaced by `look=`. The name `wide_fork` raises `ValueError`, because it is a Track, not a Look.
- (slice 6) `Episode` gains `look` (its `train` Look) in place of `render_params`. `EpisodeSet` also has `track_spec(i)`, `direction(i)`, `poses(i, ticks, displace)` ((n, 4) recorded / Pre-history / Displaced poses), `background(i, look)` (the per-process LRU) and `build_background_cache(look, workers)`; `background_cache(…, workers=None)`. `labels` and `speed_reading` take ticks ≥ 0 and raise `IndexError` otherwise, as `frames` does past T. `eval_picks` raises `ValueError` when an episode would need more picks than it has Ticks. Window `labels` are numpy scalars. `record(…, format_version=1)` (CLI `--format-version 1`) still records Step 3's v1 layout: the v1 models and their tests read it, and it is how the tests make v1 data. The disk cache's check episodes are `linspace(0, E − 1, 8)`, rounded; its json stores split, Look, `created`, shape, those episodes and their SHA-256. `render.Background(None, look, 64, 4, sub=row)` builds a background from a cache row and `render.draw(bg, state)` draws the car on it. Recording format 2 (`toycar.replay`) stores `format_version`, `look` and `track_spec`; `replay.observations(path)` yields (Frame, Observation) through an `Observer` (Instruction `any`, since recordings carry none). Until slices 7–10 the v1 model code reads v2-layout Windows through a legacy adapter: `wam.train.render_batch` takes `obs_frames[-1]` and the State features of `state_raw`, and `wam.carcheck.check` accepts one Track per Frame.
- `labels` returns `lateral_m`, `rel_heading`, `branch`, `curvature_ahead`, `station_m`, and the pose they were computed at: `x`, `y`, `theta`. With `displace=True` all of these are at the displaced pose. This pose is the absolute-pose label for the readout (§11.2).
- `frames(displace=True)` requires ticks ≥ 0.
- **Background builds.** `frames` and `windows` render through `background(track, look)`, keyed by (episode, Look name) in a per-process LRU of 64. A uniform random Frame without a cache costs one 29 ms background build, so random-access samplers use the disk cache (§7.8).

### 7.8 Background disk cache

- `cache/bg_{split}_{look}.npy` is `(E, 256, 256, 3)` uint8, the sub-pixel backgrounds in episode order, memory-mapped and shared by DataLoader workers. Train × `train` is 0.94 GB.
- `EpisodeSet.background_cache(look="train", build=True)` maps it. It builds it when missing (≈ 2.5 min on 8 workers for train).
- It is hash-checked: the manifest of the cache, `cache/bg_{split}_{look}.json`, stores the SHA-256 of 8 sampled episodes' arrays and the dataset manifest's `created`. On a mismatch it is rebuilt.
- Eval Looks render without the disk cache. Frames are not pre-rendered (≈ 22 GB).

### 7.9 Windows

The Window at t has the Step 3 fields with these changes:

| Field | v2 |
|---|---|
| `obs_frames` | (3, 64, 64, 3) uint8: Frames at t − 6, t − 3, t under `look` (replaces `obs_frame`) |
| `speed_reading` | () float32 at t |
| `state` | **removed** (State features are no longer a model input) |
| `state_raw` | (4,) float64, kept as a label |
| `labels` | dict of the Track-relative labels at t (`lateral_m`, `rel_heading`, `branch`, `curvature_ahead`) |
| `actions`, `executed`, `perturbed`, `future_frames`, `future_index`, `instruction`, `direction`, `episode`, `t`, `seed`, `approaches_section`, `in_section` | unchanged |

The index rule is unchanged: 0 ≤ t ≤ T − H with the clean-future filter. The Pre-history covers t < 6.

### 7.10 v1 data through the same code

- `open_dataset` accepts `format_version` 1 and 2.
- A v1 episode becomes:
  - Track spec = `V1_TRACK`;
  - `train` Look = `lift_render_params(render_params[i])`;
  - no Probe Looks and no `heldout`: `look="heldout"` or a Look Probe raises `ValueError`;
  - `track_seed` / `look_seed` = −1, `start_redraws` = 0.
- The v1 colour Probes stay read-time overrides on `train`.
- **The renderer is held bit-identical to v1** for v1 Looks. The v1 `frames_sha256` check on open enforces this.
- v1 Windows come out in the v2 layout. `wam-v1` evaluation uses the legacy adapter (§10.4).

### 7.11 Integrity checks, CLI and recordings

- **On open:** as v1. Four episodes per split are re-rendered under `train` against `frames_sha256`. Specs are parsed and `len(specs) == E` is checked. A code-hash difference warns.
- **`verify()`:**
  - re-renders every episode;
  - re-draws one episode's Track and Look set per split from its seeds, comparing the specs exactly;
  - re-simulates one episode per split.
- **CLI** (`python -m toycar.dataset`):
  - `record [--out data/step3-v2]`, `verify`, `stats` (adds Track and Look summaries), `plot … [--look NAME] [--displace]` (shows `obs_frames`, the three Frames);
  - **new:** `cache [DIR] --split S --look L`, which builds the disk cache.
- **`toycar.replay` / `toycar.drive` (keyboard):**
  - recordings store `track_spec` and `look` (Look spec) in place of `track_params` / `render_params`, with recording format version 2. Version-1 recordings load through `V1_TRACK` / `lift_render_params`.
  - Keyboard mode gains `--track-seed N` (`draw_track(CLOSED_LOOP_TRACK_BLOCK + 900_000_000, N)`) and `--look-seed N` (`sample_look(N)`). The default is the v1 Track and v1 Look.
  - `replay` drives an `Observer` and shows the three observed Frames.

---

## 8. Encoder protocol (`wam.encoder`)

([Interface contract](issues/09-interface-contract.md) decision 4)

```python
class Encoder(Protocol):
    name: str
    card: dict
    device: str
    kind: str                      # "vae" today; the follow-up map adds kinds
    grid: tuple[int, int, int]     # (C, 8, 8): spatial size fixed, C free
    can_decode: bool
    def encode(self, frames: np.ndarray | torch.Tensor) -> torch.Tensor   # uint8 (…, 64, 64, 3) → float32 (…, C, 8, 8)
    def decode(self, latents: torch.Tensor) -> torch.Tensor                # only if can_decode; → uint8-range (…, 64, 64, 3)

def load(name: str, *, device: str | None = None) -> Encoder    # dispatches on card["kind"]; a card without kind → "vae"
```

- `encode` returns latents **normalised per channel** with the statistics stored in the card.
  - A new Encoder computes them on 16,384 Frames from `FrameSampler(train, seed=0, stream=14)`, i.e. train Tracks × the training Look.
  - `vae-v1` keeps its Step 4 statistics as a frozen artifact.
- Encoders are **frozen** under the WAM.
- `wam.compressor` becomes the `vae` kind; its training and `eval` CLI are unchanged.
- **One Encoder** serves both the observation and the future target. A split `future_target` is the follow-up map's call.

---

## 9. Samplers (`wam.data`)

([Interface contract](issues/09-interface-contract.md) decision 5)

The samplers share one base:

- `__init__(es: EpisodeSet, *, seed: int, stream: int, look: str = "train")`, which **asserts `look == "train"`**;
- `get_state()` / `set_state(s)`;
- uniform sampling with replacement over valid (episode, t) of the split;
- renders through the disk background cache (§7.8).

```python
class FrameSampler(_Base):
    def __init__(self, es, *, seed, stream, displace: bool = False, look="train")
    def sample(self, n: int) -> dict   # frames (n, 64, 64, 3) uint8, car_mask (n, 64, 64) bool, episode, tick (n,) int64
                                       # displace=True adds labels (dict of (n,) arrays, as EpisodeSet.labels incl. x, y, theta) — readout training
class ClipSampler(_Base):
    def __init__(self, es, *, seed, stream, offsets: Sequence[int], actions: bool = True, look="train")
    def sample(self, n: int) -> dict   # frames (n, len(offsets), 64, 64, 3), car_mask (n, len(offsets), 64, 64),
                                       # executed (n, span, 2) for ticks [t + min(offsets), t + max(offsets)),
                                       # speed_reading (n, len(offsets)), episode, tick (n,)
def idm_target(executed: np.ndarray, stats: tuple[float, float]) -> np.ndarray   # (mean steer over the gap − μ) / σ, (n,)
def idm_stats(es, gap: int = 6) -> tuple[float, float]   # μ, σ of the gap-mean executed steer over all valid t of the split
class WindowSampler(_Base):                          # unchanged behaviour over v2 Windows (§7.9)
```

- **Valid t:** `FrameSampler` uses ticks 0…T. `ClipSampler` needs all `t + offset` in [0, T]. `WindowSampler` uses the Window index.
- **`ClipSampler`** replaces the prototype `PairSampler`: `offsets=(0, 6)` is the IDM pair.
- **IDM target:** the mean executed steer over ticks [t, t + gap), standardised with `idm_stats` over the train split. These are the prototype `PairSampler` statistics (`.scratch/step10a-jepa/prototypes/jepa_proto.py`). There is no Direction normalisation: the Frames show the Direction. An Encoder that uses it stores (μ, σ) in its card.
- **Car mask** = `carcheck.car_region(frame, base)`, where `base` is the **lit** 64 × 64 empty-Track base Frame from the same cache: the pixels that differ from it, grown by 1 pixel in all 8 directions ([04](issues/04-car-and-scene-appearance.md)'s rule).

---

## 10. The WAM on the Observation

([What the model observes](issues/06-what-the-model-observes.md) decisions 3–5, [Interface contract](issues/09-interface-contract.md) decision 3)

### 10.1 Token layout

194 Tokens: 48 observed-Frame + 1 sensor + 1 Instruction + 128 future-Frame + 16 action.

| Stream | Tokens | RoPE time | Input |
|---|---|---|---|
| past Frames | 16 each at −6 and −3 | −6, −3 | Encoder Latents through the shared `frame_in` |
| current Frame | 16 | 0 | as today |
| sensor | 1 | 0 | `speed / 10` through a new linear layer, replacing the State Token |
| Instruction | 1 | as today | as today |
| future Frames, actions | 128 + 16 | as today | as today |

- `ModelConfig.latent_channels = C` sets `PATCH_DIM = 4·C`. Only `frame_in` / `frame_out` widen.
- `STATE_DIM`, `state_in` and the `"state"` Stream are removed from the v2 model. They stay only inside `LegacyPolicy`'s loaded v1 model.
- The WAM predicts future Frames in its Encoder's Latent space.
- **Cost:** ≈ +20 % Tokens, ≈ +40 min on a `wam-v1`-sized run (3 h 04 min today).
- **Fallback if training time binds** (the follow-up map's call): stack the three Latents per cell (162 Tokens, wider obs input).

### 10.2 `wam.flow` / `wam.train`

- `loss`, `guided`, `euler` and `sample` take `obs_z (B, 3, C, 8, 8)` and `speed (B,)` instead of `state`.
- `train.render_batch` / `to_batch` encode 3 + K Frames per Window: `obs_frames` + `future_frames`.

### 10.3 `wam.policy`

```python
class Policy:
    def act(self, obs: Observation, *, n_samples: int, n_steps: int, cfg_action: float, cfg_video: float,
            seed: int | None = None, noise=None, return_latents: bool = False) -> ...
    def sample(self, obs_z, speed, instr, ...) -> ...      # obs_z (B, 3, C, 8, 8), speed (B,), instr (B,)
```

New Checkpoint cards carry `"observation": "v2"` and the Encoder's `name` + card hash.

### 10.4 `LegacyPolicy`

The marker `"observation": "v2"` lives in a Checkpoint's `card.json` and in a Run directory's `config.json`. `wam.train` writes it to both, and `policy.load` reads whichever it loaded. A Checkpoint or Run without the marker loads as `LegacyPolicy`:

- `act(obs, *, state_features, ...)` uses `obs.frames[:, -1]` and the State features (x/40, y/40, cos θ, sin θ, v/10) built from the true State.
- Its Driver is **privileged**, and every report labels it "privileged (legacy State input)".
- No new WAM is trained in the v1 shape.

---

## 11. Readout (`wam.readout`)

([Track-relative readout on the v1 encoders](issues/01-track-relative-readout-on-v1-encoders.md), [Track-relative labels and readout](issues/07-track-relative-labels-and-readout.md), [Interface contract](issues/09-interface-contract.md) decision 6; recipe from Step 10a ticket 01 and `prototypes/01-readout/readout_rel.py`)

> **Amended 2026-12-10: readout version 2.** The world v2 models map found that the flat MLP recipe below (now *readout version 1*) memorises on random Tracks: it sits at or below predict-0 on `vae-v1`, `vae-v2` and lossless pixels alike. Readout version 2 gates lateral and relative heading with one joint conv head over the grid that predicts decomposed targets, and derives the two labels from them. Decided in [Readout recipe on random Tracks](../world-v2-models/issues/02-readout-recipe-on-random-tracks.md), implemented in [Readout version 2 in the harness](../world-v2-models/issues/03-readout-version-2-in-the-harness.md). The version 1 flat MLPs stay as report-only rows. Thresholds version 2 (lateral p95 ≤ 0.4 m / p99 ≤ 0.8 m, relative heading p95 ≤ 13° / p99 ≤ 24°) and the 8,000-step head budget were set in [Readout threshold revision](../world-v2-models/issues/04-readout-threshold-revision.md); recipe and thresholds are now frozen.

### 11.1 API

```python
THRESHOLDS = {"version": 2, "lateral_p95_m": 0.4, "lateral_p99_m": 0.8, "rel_heading_p95_deg": 13.0, "rel_heading_p99_deg": 24.0}
RECIPE = {"version": 2, "gate_head": "decomposed joint conv", "n_train": 131_072, "head_steps": 8000,
          "targets": ["car_axis", "road_axis", "offset", "nose"], "flat_n_train": 65_536, "flat_steps": 4000}

def fit(encoder: Encoder, ds: Dataset, *, n_train: int = 131_072, seed: int = 0) -> Readout
def gate_targets(labels) -> np.ndarray                                              # (n, 8) decomposed targets
def derive(cols: np.ndarray) -> dict[str, np.ndarray]                               # (n, 8) → lateral_m, rel_heading + parts
class Readout:
    encoder_card_sha256: str
    def predict(self, latents: np.ndarray | torch.Tensor) -> dict[str, np.ndarray]   # (N, C, 8, 8) → per-label predictions: gate head, flat_…, ridge_…
    def save(self, path) -> None; @classmethod def load(cls, path, encoder: Encoder) -> Readout   # refuses another Encoder
def evaluate(encoder: Encoder, readout: Readout, ds: Dataset, split: str = "test") -> dict    # the §11.3 table + verdict
```

### 11.2 Recipe

- **Training Frames:** `n_train` = 131,072 Displaced Frames from `FrameSampler(train, seed=seed, stream=13, displace=True)`, drawn in 1,024-chunks, i.e. train Tracks × `look="train"`. The Encoder is frozen. (Version 1: 65,536, which are exactly the first 65,536 of this draw.)

#### Readout version 2: the gate head (lateral, relative heading)

- **Targets**, from the labels, in frame coordinates (θ = `theta`, τ = θ − `rel_heading`, lat = `lateral_m`), 8 columns:
  - car axis (cos 2θ, sin 2θ);
  - road axis (cos 2τ, sin 2τ);
  - offset (−lat · sin τ, lat · cos τ) in m, the centreline → car vector;
  - nose (cos θ, sin θ).
- **Derived predictions:**
  - relative heading = ½ atan2(car axis) − ½ atan2(road axis), wrapped to (−90°, 90°];
  - τ̂ = ½ atan2(road axis), or that + π, whichever lies within 90° of the predicted nose;
  - lateral = −offset_x · sin τ̂ + offset_y · cos τ̂. So lateral is gated with the predicted nose, as the label is defined.
- **Head** (one joint net for all 8 columns):
  - input: the (C, 8, 8) grid, standardised per channel on all `n_train` training Frames, plus 2 coordinate channels (linspace(−1, 1, 8) for x and y);
  - trunk: 3 × [Conv3×3 → 128, GELU];
  - attention pooling: 4 heads; logits Conv1×1(128 → 4), softmax over the 64 cells; values Conv1×1(128 → 128) split into 4 × 32 and pooled per head → 128;
  - MLP: Linear 128 → 256, GELU, Linear 256 → 8;
  - targets standardised per column, MSE over all columns;
  - AdamW at lr 1e-3, weight decay 1e-4, cosine schedule over 8,000 steps, batch 256, `torch.manual_seed(seed)`, batches from a seeded `torch.Generator`; trained on the Encoder's device.

#### Readout version 1: the flat MLPs and the ridge (reported)

On the first min(`n_train`, 65,536) training Frames, unchanged, so their rows reproduce the certificate:

- **Input:** the un-pooled (C, 8, 8) grid, flattened.
- **Label groups**, one MLP each:
  1. lateral (m);
  2. relative heading as (cos, sin);
  3. branch one-hot (outer / inner / shared), scored by argmax;
  4. curvature ahead;
  5. absolute (x, y, cos θ, sin θ), report-only.
- **MLP** (lateral and relative heading: the reported "readout version 1 (flat MLP)" row; branch, curvature ahead and absolute pose: the table's columns):
  - Linear(C·64, 512) → GELU → Linear(512, 512) → GELU → Linear(512, K);
  - inputs and targets standardised on the training Frames;
  - AdamW at lr 1e-3, weight decay 1e-4, cosine schedule over 4,000 steps, batch 256, `torch.manual_seed(seed)`.
- **Ridge** (reported):
  - one fit over all targets;
  - λ ∈ {1e-2, 1e-1, 1, 10, 100, 1e3, 1e4}, chosen on a 20 % episode hold-out of the training Frames by minimising lateral p95 / 0.25 + relative heading p95 / 8 (fixed scales, whatever the thresholds version);
  - then refit on all Frames.
- **Pure function.** `predict` depends only on the Latents, so it can score imagined future Latents from any Encoder. Saved with its Encoder's card hash.
- **Versioning.** `heads.pt` format 2 holds both readouts and the `RECIPE`; `Readout.load` refuses any other format. `RECIPE` is written to `config.json`, `metrics.json` and the verdict line.

### 11.3 Report and verdict

`evaluate` renders the §7.4 picks under every cell's Look and writes one table per Encoder:

| cell | Frames | lateral p50 / p95 / p99 (m) | rel. heading p50 / p95 / p99 (°) | branch acc. | curv. ahead p50 / p95 (1/m) | abs. pos p95 (m) | abs. heading p95 (°) |
|---|---|---|---|---|---|---|---|
| **held-out Tracks × training Looks (GATE)** | | | | | | | |
| train Tracks × training Looks | | | | | | | |
| train Tracks × held-out Looks | | | | | | | |
| held-out Tracks × held-out Looks | | | | | | | |
| per Look Probe × 8 (held-out Tracks) | | | | | | | |
| v1 colour Probes × 4 (regression) | | | | | | | |
| predict-0 / majority class (gate cell) | | | | | | | |

- **Errors** are |prediction − label|. Heading errors are wrapped. Absolute position error is the Euclidean distance in metres. Curvature-ahead rows exclude Frames within 10 m before the fork section's entry in travel direction.
- Lateral and relative heading come from the version 2 gate head; branch, curvature ahead and absolute pose from the version 1 flat MLPs.
- Plus, on the gate cell, a **readout version 1 (flat MLP) row** and a **ridge row** (reported only), and a **verdict line**: PASS / FAIL, the four gate numbers against their bars, `RECIPE["version"]` and `THRESHOLDS["version"]`.
- Plus a **gate-head parts table** (reported), one row per cell: nose accuracy (cos(θ̂ − θ) > 0); car-axis and road-axis errors mod 180° (p50 / p95); the |offset| error against |lateral| (p50 / p95); and lateral with the true travel direction in place of τ̂ (p50 / p95), which is what the Encoder reads without its nose.
- **Gate:** the version 2 head on the gate cell, with lateral p95 ≤ 0.4 m, p99 ≤ 0.8 m, relative heading p95 ≤ 13°, p99 ≤ 24° (thresholds version 2, set in [Readout threshold revision](../world-v2-models/issues/04-readout-threshold-revision.md)).
  - **What a pass means:** the Encoder keeps the pose that the Frames show, close to what is readable from raw pixels. It is a screen, not a promise about driving: closed loop has its own gates.
  - **Anchor:** the bars are ≈ 1.5× the pixel CNN positive control (decomposed joint targets on raw 64 × 64 Frames, 131,072 Frames, 32,000 steps), rounded: 0.246 / 0.538 m and 8.8 / 15.7° on the val gate cell, nose right 99.8 %. Version 1 sat on that anchor, and the control itself failed two of its four bars.
  - **Against closed loop:** 0.4 m ≈ 0.6 px, ¼ of the 1.55 m Crash margin; p99 0.8 m ≈ ½ of it. So the bars aren't stricter than driving needs.
  - **Against `vae-v2`** (val): it fails every bar, even with the true travel direction in place of its nose (lateral p95 0.62 m).
  - **The nose is report-only.** Lateral is gated with the predicted nose: a flip costs 2·|lateral|, and over half the gate Frames have |lateral| > 0.4 m, so passing lateral p99 needs the nose right on ≈ 98.5 % of Frames where it matters.
  - No Encoder kind is excluded by design: the version 1 note that IDM-only would fail heading (9–12°, measured on v1) is dropped.
  - Held-out Looks are reported, not gated.
  - Version 1 (0.25 / 0.5 m, 8 / 16°) was ≈ 2× `vae-v1`'s displaced-v1 reference (0.11 m / 3.9° p95) on one fixed Track.
- **The verdict is on `test`.** `val` is for development.
- **Readout revision:** the follow-up map revised the recipe and the bars **once, together**: readout version 2 (above) with `THRESHOLDS["version"] = 2`. Both are now frozen. The head budget stays at 8,000 steps: on `vae-v2` and `vae-v1`, 16,000 and 32,000 steps don't improve the gate cell, and 32,000 memorises (fitted heading p95 7.9° while gate p99 worsens 43 → 50°).
- **CLI:** `python -m wam.readout eval <encoder> [--split val|test] [--n-train N]` writes `runs/readout/<YYYYMMDD-HHMM>-<encoder>/` with `report.md`, `metrics.json`, `heads.pt` and `config.json`. Exit codes: 0 = PASS, 1 = FAIL, 2 = usage or load error. A `val` run prints "development split, no verdict" and exits 0.

---

## 12. Closed-loop evaluation

([Interface contract](issues/09-interface-contract.md) decisions 1–3, 8; [Track-relative labels and readout](issues/07-track-relative-labels-and-readout.md) decision 6)

### 12.1 Drivers and privilege

```python
class Driver(Protocol):
    name: str
    privileged: bool
    def reset(self, specs: list[EpisodeSpec], envs: list[CarEnv], states: list[State], infos: list[Info],
              observers: list[Observer]) -> None
    def act(self, rows: list[int], tick: int, obs: Observation, privileged: tuple[list[State], list[Info]] | None) -> np.ndarray
```

- `run_episodes` keeps one `Observer` per episode. It builds the batched `Observation` for the running rows each Tick (only when `needs_frames`), and passes `(states, infos)` **only to Drivers with `privileged = True`**: `ExpertDriver`, the Saboteurs, the shadow Expert and `LegacyPolicy`'s Driver. **Learned Drivers get `privileged=None`.**
- In `reset`, a learned Driver receives `envs = states = infos = None` and `specs` as `PublicSpec(seed, instruction)` only: no Direction, Track spec, Look or condition. `run_episodes` builds these with `spec.public()`.
- `PolicyDriver` reads `obs` only.
- `EpisodeSpec` gains `track_spec: TrackSpec` and `look: LookSpec`, filled by `episode_specs`.

### 12.2 Evaluation sets (v2)

Every set uses its own held-out Tracks from `CLOSED_LOOP_TRACK_BLOCK` (9e9), one sub-block per set, with the dataset's stride rule. Episode k plays `COMBINATIONS[k mod 6]`. The Look seed = episode seed + `LOOK_SEED_OFFSET`, and the Look = `sample_look(look_seed)`. Starts are drawn with `accept=recoverable(track)`.

| Set | Episode seed | Track | Episodes | Role |
|---|---|---|---|---|
| `gate` | `9_100_000 + k` | `draw_track(9e9 + 100_000_000, k)` | 120 | the four gates, verdict |
| `dev` | `9_010_000 + k` | `draw_track(9e9 + 0, k)` | ≤ 1,000 (sweeps 60 per point) | tuning |
| `robustness` | `9_200_000 + k` | `draw_track(9e9 + 200_000_000, k)`, shared by every condition | 60 per condition | report |

**Robustness conditions** run on the same 60 episodes, paired, each with a clean Expert reference row:

| Condition | Change |
|---|---|
| `none` | reference |
| `heldout_look` | Look = the episode's `heldout` Look: `look_set(look_seed, track)[pointer]` |
| `offset_start` | Step 9 offset draw; the offset pose must also pass `recoverable(track)`, or it is redrawn within the `OFFSET_TRIES` loop |
| `push`, `push_strong` | Step 9 Pushes |
| `train_tracks` | Track = train-split episode k's stored Track spec, Look = its stored `train` Look (the Track-generalisation gap) |
| `v1_track` | Track = `V1_TRACK` |
| `wide_fork` | Track = `WIDE_FORK` |

- That's 8 conditions by default, ≈ 3–3.5 h for one Policy.
- The v1 colour Probes (`brown_grass`, `light_road`, `blue_car`, `no_kerb`, overrides on the episode Look) leave the default list but stay selectable.
- **One Track per gate episode**, so the Wilson intervals hold. Clustering on fewer Tracks would understate them.
- Cost: a gate run ≈ 46 min + ~20 % for the extra Tokens.

`--sets v1` keeps the Step 9 sets, conditions and gates verbatim (§13), **without** `accept`. Its seeds were never checked for redraws, and one redraw would break the reproduction.

### 12.3 Gates

| Gate | Definition | Threshold |
|---|---|---|
| Crashes | `crash_rate` | ≤ 0.05 |
| **Pace ratio** | mean over episodes of driver `progress_m` / clean-Expert `progress_m` on the same EpisodeSpec | **≥ 0.85** |
| Instruction followed | `instruction_followed_rate` | ≥ 0.95 |
| `any` balance | `outer_fraction` | 0.30–0.70 |

- **Pace ratio replaces the laps gate** on the v2 sets.
  - `progress_m` = the last `Info.progress_m`. A crashed episode counts with the progress it made before the Crash.
  - The clean Expert reference row that `cmd_eval` already runs provides the denominator.
  - On v1 it is the same bar as before (3.5 / 4.12 laps). On generated Tracks the clean Expert does only 3.01 laps, so the old bar would fail the Expert itself.
  - Fractional laps stays in the report but no longer gates.
- **Verdict:** given for any Policy Driver (learned or legacy) at the default Scheme on the full `gate` set (120 episodes) with no condition. A legacy verdict carries the "privileged (legacy State input)" label. Other Drivers get the gate table with a reason, as in Step 9.
- **`slow` Saboteur on the v2 sets: `v_cap` = 4.5 m/s** (Pace ≈ 0.77). With `v_cap` 5 it would fail by only 0.006 (0.844, measured on 120 prototype Tracks; §18 C14). `--sets v1` keeps `v_cap` 5.

### 12.4 Counterfactual Fork references

```python
# toycar.expert
def fork_reference(track: Track, state: State, direction: Direction, horizon: int) -> np.ndarray   # (2, horizon)
```

From the true State, the clean Expert law (`Expert.control(state, branch, direction)` + `step_state`) is rolled out for `horizon` Ticks, once committed to each Branch (0 outer, 1 inner). The result is each rollout's steer, Direction-normalised (× +1 cw / −1 ccw), so it is comparable with `evaluate.classify`.

- **Offline** (`wam.evaluate`): each Fork Window's references come from its `state_raw` (§7.9). They replace the pooled `fork_references(ds)` table, which blurs across Fork geometries and would lower `commit` even for the Expert's own labels. ≈ 5 s for the 512 offline Fork Windows.
- **Closed loop** (`fork_flips`): each replan with 1 ≤ e ≤ min(`MAX_ENTRY`, H) Ticks before a Fork entry is classified against the references from that Tick's State. `EpisodeRecord.replans` gains the reference pair.
- `COMMIT_R = 0.3` and the 0.90 offline gates are unchanged. **Offline gates run on `val`** (held-out Tracks × training Looks). `wide_fork` and `v1_track` now get Fork flips too.

### 12.5 Metrics

`EpisodeRecord` gains:

- per Tick, at the projection, with the episode Direction: `lateral_m`, `rel_heading` and `curvature`;
- `progress_m`;
- `track_spec` and `look`.

`dist_*` metrics carry over unchanged (= |lateral|). New metrics, **report-only**:

- **Outward offset** on arcs: −lateral × sign κ (+ = outside of the curve), mean and p95 over Ticks whose projection lies on an arc. This is `wam-v1`'s failure as a number.
- Relative heading |·| p95.
- Signed lateral mean on straights.
- The Pace ratio (also a gate) and Fractional laps.

`episodes.jsonl` stores each episode's Track spec and Look spec, so `video` and `rerender` rebuild Frames without regenerating.

### 12.6 `wam.carcheck`

- The empty-Track background renders with the episode's full Look (texture, decor, lighting).
- The pose estimator classifies car pixels against the **lit** body and nose colours **per pixel**: colour × brightness × wb + the gradient at that pixel.
- The unreadable-share limit is 1 % on training Looks (measured 0.3 %) and 5 % on Look Probes.
- Position thresholds don't apply to `wedge_nose`, where the estimator's centroid bias is 0.59 m by shape. That row reports heading only.
- Rows are labelled as Look Probes or geometry Probes.
- Measured: readable on 99.7 % of training Frames and ≥ 98 % on every Probe, heading p95 ≤ 15°.

---

## 13. v1 compatibility

([Interface contract](issues/09-interface-contract.md) decision 7, [Dataset v2](issues/08-dataset-v2.md) decision 9)

v1 Checkpoints are **frozen reference artifacts**. They load, evaluate and reproduce their recorded numbers. Nothing new is trained in the v1 shape.

| Artifact | Must still work |
|---|---|
| `vae-v1` | loads as `Encoder(kind="vae")`; `wam.compressor eval vae-v1` on `data/step3-v1` reproduces the Step 4 carcheck numbers |
| `wam-v1` | loads as `LegacyPolicy`; `wam.evaluate` on `data/step3-v1` reproduces its offline Step 7 metrics (with v1's pooled Fork references under `--data data/step3-v1`) |
| tolerance | everything reruns on the device recorded in the original run's `config.json`. Offline Step 7 metrics match to 1e-3 absolute. Closed loop: the gate table matches the recorded `metrics.json` with crash / followed / `any` counts within ±1 episode and mean Fractional laps within 0.02, which allows for MPS non-determinism (§18 C27) |
| closed loop | `closedloop eval wam-v1 --sets v1` runs the Step 9 `gate` / `dev` / `robustness` specs on the v1 Track with v1 colour jitter, the **old laps ≥ 3.5 gate** (Pace ratio printed alongside) and `slow` at `v_cap` 5, reproducing `runs/drive/20261105-1324-wam-v1` |
| v2 runs | `wam-v1` also runs on the v2 sets as a privileged Driver; `wam.readout eval vae-v1` runs on v2 data |

- Tests that assert State inputs (`test_wam_policy`, `test_wam_drive`, `test_wam_model`, `test_wam_train`) are rewritten to the Observation, and each legacy path keeps one test.
- **Not kept:** training a WAM with a State Token, and the Step 10a prototype IDM checkpoints.

---

## 14. Determinism and performance targets

- **Deterministic:**
  - `generate`, `draw_track`, `sample_look`, `look_set`, `render`;
  - recording;
  - `frames` / `labels` / `speed_reading` / Displaced Frames;
  - `eval_picks`;
  - the samplers given (seed, stream, state);
  - closed-loop sets.
- All seeds are passed explicitly through `default_rng` keys. No global RNG.
- **Streams** in use per seed:

| Key | Use |
|---|---|
| `[seed, 1]`, `[seed, 2]` | Expert coin, Bursts |
| `[seed, 3]` | v1 jitter |
| `[seed, 4]` | eval subset; Push signs in closed loop |
| `[seed, 5]` | offset start |
| `[seed, tick, 6]` | displacement |
| `[seed, 7]`, `[seed, tick, 8]` | speed sensor |
| `[seed, 10]`, `[seed, 11]` | eval picks |
| `[look_seed, 4]`, `[look_seed, 5]` | Look sampler, texture |
| `[look_seed, 77]`, `[look_seed, 78]` | Probes, `heldout` pointer |
| `[track_seed, 99]` | convex thinning |

| Target | Value (prototype) |
|---|---|
| Track generation | ≤ 150 ms per accepted Track (89 ms) |
| Full recording | ≤ 10 min wall on 8 workers (≈ 4 min) |
| Frames with a cached background | ≥ 10,000 / s on one core (≈ 15,000) |
| Displaced Frames + labels | ≥ 4,000 / s (≈ 6,400) |
| Labels per pose | ≤ 0.1 ms (0.04 ms) |
| Background build | ≤ 50 ms (29 ms) |

---

## 15. Automated tests (pytest, CPU)

New or rewritten:

- **`test_track.py`:**
  - golden `ff-1` specs (§2.3);
  - spec JSON round trip;
  - `Track(V1_TRACK)` equals today's Track;
  - every check rejects a hand-made bad spec;
  - the thinning stream;
  - `draw_track` raises at the stride.
- **`test_look.py`** (new):
  - golden Look sets (§3.5);
  - contrast rules hold on 1,000 sampled Looks;
  - training samples never fall in a held-out wedge;
  - `heldout` uniform over 8 (χ² on 8,000 seeds);
  - `lift_render_params` round trip.
- **`test_render.py`:**
  - v1 Look bit-identity against `tests/golden/render_v1.npz`. **First implementation step, before touching the renderer:** write it with today's renderer, covering 64 States (seeded, including Fork, kerb and frame-edge poses) × the default `RenderParams`, the 4 v1 colour Probes and 3 jittered `sample_render_params` draws;
  - the cached and uncached paths are equal;
  - the uint8 background definition;
  - `wedge_nose` drops the front body corners.
- **`test_env.py`:**
  - `accept` redraws from the same stream;
  - 0 redraws and identical starts on v1 seeds 0–99;
  - `start_redraws` counts only `accept` failures.
- **`test_observe.py`** (new):
  - Pre-history geometry;
  - the speed reading's bias and noise statistics;
  - `Observer` parity with `EpisodeSet.windows()` on a recorded episode (bit for bit, including the Pre-history).
- **`test_dataset.py`:**
  - record a tiny v2 set (3 episodes per split, 40 Ticks) and check: byte determinism, the npz and jsonl schemas, reopen + hash check, Look selection, Displaced Frame labels at the displaced pose, the `eval_picks` spread, the Window layout, and that v1 opens with v2 Windows;
  - the background cache rebuilds on mismatch.
- **`test_labels.py`** (new):
  - sign conventions on a straight and on an arc for cw and ccw (lateral + right of travel, curvature + turning right);
  - |lateral| = `distance_to_centerline`;
  - branch inside and outside the section.
- **`test_wam_data.py`** (new):
  - every sampler asserts `look="train"`;
  - `get_state` / `set_state` reproduce draws;
  - `ClipSampler` shapes and `executed` alignment;
  - car mask on a lit Look.
- **`test_wam_readout.py`** (new):
  - `fit` / `predict` on a stub Encoder (a fixed random projection) with small n;
  - refuses another Encoder's card;
  - the table has every cell;
  - the verdict logic at the thresholds.
- **`test_wam_drive.py`:**
  - a learned Driver gets `privileged=None` and `None` in `reset`;
  - the Pace ratio on a crashed episode;
  - the v2 set seeds and sub-blocks.
- **`test_wam_closedloop.py`:**
  - Pace gate;
  - `--sets v1` keeps the laps gate;
  - counterfactual references for the clean Expert give `commit` = 1.
- **`test_wam_model.py`, `test_wam_flow.py`, `test_wam_policy.py`, `test_wam_train.py`:**
  - 194 Tokens and their RoPE times;
  - `latent_channels`;
  - one `LegacyPolicy` test each where they had State-input tests.

---

## 16. Hand-off certificate (acceptance)

([Interface contract](issues/09-interface-contract.md) decision 9)

These checks must pass on the implemented world v2 before the follow-up map relies on it:

1. **Clean Expert** on the v2 `gate` set: PASS on all four gates, 0 crashes.
2. **Saboteurs** on the v2 `gate` set each fail exactly their gate:

   | Saboteur | Its gate | Exact set of failed gates |
   |---|---|---|
   | `zero-steer` | crashes | {crashes, Pace, balance} |
   | `slow` (`v_cap` 4.5) | Pace ratio | {Pace} |
   | `wrong-branch` | followed | {followed} |
   | `always-outer` | balance | {balance} |
   | `averaged-fork` | crashes | {crashes, Pace, balance} |

   "Exactly" means set equality with the last column: Step 9's `SABOTEUR_FAILS` (`tests/test_wam_closedloop.py`) with laps → Pace. A driver that crashes early necessarily also loses pace and scores no `any` Passages (§18 C26).

3. **Observer parity:** replaying recorded val episodes through an `Observer` reproduces `windows()` Observations bit for bit, including the Pre-history and the speed reading.
4. **Fork-reference sanity:** clean labels give `commit` ≥ 0.99 and `follow` = 1.0 on val.
5. **v1 reproduction:** all of §13.
6. **Readout smoke run:** `wam.readout eval vae-v1 --split val` fills every cell of the §11.3 table.
7. **Privilege:** a learned Driver receives `privileged=None` in `act`, and `PublicSpec`s plus `None` envs / states / infos in `reset`. Every training sampler asserts `look="train"`.

Also, as recording facts:

- `record` completes the full Dataset v2 with 0 Expert crashes;
- `verify` passes;
- `data/step3-v1` opens with its hash check passing.

**What the follow-up map can assume:** the world v2 dataset, Observation, Encoder protocol, samplers, readout harness and closed-loop sets exist and pass checks 1–7. The follow-up map trains Encoders and WAMs against these interfaces **without changing them**. The only allowed changes are the one-time readout revision, recipe and thresholds together (version 2), and new Encoder `kind`s.

> **Amended 2026-12-10:** the one-time revision widened from "thresholds" to "recipe + thresholds, once, together", by the user in [Readout recipe on random Tracks](../world-v2-models/issues/02-readout-recipe-on-random-tracks.md). Check 6 runs readout version 2 and still fills every cell; the version 1 flat MLP numbers stay reproducible as a reported row.
>
> **Amended 2026-12-13:** thresholds version 2 set and frozen with readout version 2 (8,000 head steps; lateral p95 ≤ 0.4 m / p99 ≤ 0.8 m, relative heading p95 ≤ 13° / p99 ≤ 24°; nose report-only), in [Readout threshold revision](../world-v2-models/issues/04-readout-threshold-revision.md). The one-time revision is used up.

---

## 17. Hand-offs to the follow-up map

- **Models.** Which Encoders and WAMs to retrain on world v2: a `vae-v2`, the IDM encoder, an action-conditioned temporal JEPA with IDM as an anchor. Then compare with the fixed-Track results, using `vae-v1` / `wam-v1` as frozen references.
- **Readout bar.** The one-time readout threshold revision after `vae-v2`.
- **Track count.** The optional Track-count knee recording (30 / 300 / 4,800 Tracks at a fixed episode count).
- **Compute budget.** Data is cheap (≈ 4 min to record, ≈ 15 k Frames/s to render). Closed loop is ≈ 46 min + 20 % per gate run, ≈ 3–3.5 h for robustness. Training time on the M1 Pro is open: the 194-Token WAM costs ≈ +40 min over `wam-v1`'s 3 h, and the latent-stacking fallback exists (§10.1).
- **Encoder targets.** A split `future_target` Encoder, if wanted.
- **Ablation.** The last Action as an Observation ablation.

---

## 18. Clarifications made while compiling

These fill gaps between ticket decisions. Only C14 changes one: the user decided it while compiling. If any other looks wrong, reopen the relevant ticket.

1. **New module `toycar.look`.** It holds the Look spec, sampler, contrast rules and Probes, to keep `render.py` a renderer. The generator and the Track-relative labels go into `toycar.track`, which [09](issues/09-interface-contract.md)'s module table already lists for ticket 03.
2. **Generator version `ff-1`.** It is the decided prototype `ff-0.1` (`family.CFG`), pinned by a golden test against the prototype's committed spec file instead of re-describing every draw in prose. The draw order in §2.3 is a summary; the reference code wins on any discrepancy.
3. **`TrackSpec` carries `name`.** This lets named specs (`v1`, `wide_fork`) round-trip and appear in reports. Its `seed` is `None` for them.
4. **`track.params` is removed.** The road width is fixed ([03](issues/03-random-track-family.md) decision 4), so `is_crash` uses module constants, and every `TrackParams`-keyed cache keys on the spec. This includes `expert._PROFILES`, which [05](issues/05-expert-on-random-tracks.md)'s prototype keyed on a stand-in.
5. **Look colours stay floats** at full precision, as the prototype stored them. The uint8 rounding happens once, on the sub-pixel background ([08](issues/08-dataset-v2.md) decision 6). The car is drawn with float colours, and its block mean is rounded after lighting. v1 bit-identity holds because v1 colours are integers and v1 lighting is the identity.
6. **Lighting formula and rounding** (§3.4) are taken from the prototype. Round half to even, as numpy does, which is v1's rule.
7. **Probe stream.** [08](issues/08-dataset-v2.md) writes "from stream `[look_seed, P]`". The prototype that produced the recorded subset uses a fresh `[look_seed, 77]` per Probe. Each Probe still derives from the episode's own `train` Look with its own fresh generator, so the decision's intent holds. The spec keeps the prototype's stream so its output is golden data.
8. **`dim` / `bright` are absolute brightness values** (0.6 / 1.4), replacing the drawn brightness, as in the prototype. [04](issues/04-car-and-scene-appearance.md)'s "× 0.6" reads against the default of 1.0.
9. **Only colour Probes check contrast.** `dim`, `bright`, `checker_grass`, `wedge_nose` and `decor` apply their change without redrawing, as in the prototype: `dim` is meant to test the hard end ([04](issues/04-car-and-scene-appearance.md) decision 2), and `decor` has its own ΔE rule. The carcheck measurement (≥ 98 % readable on every Probe) supports "never unreadable by accident".
10. **Seed blocks.**
    - Look seed = episode seed + 10,000,000. This gives the prototype's `LOOK_BLOCKS` (11e6 / 12e6 / 13e6) and extends to closed loop (19,0xx,xxx), disjoint from everything else.
    - Closed-loop Track sub-blocks are 1e8 apart inside 9e9, which allows ≤ 1,000 episodes per set at stride 1e5. `dev`'s v1 capacity of 90,000 doesn't carry over; sweeps use 60.
    - Robustness conditions are paired on one sub-block. `train_tracks` uses train episodes 0–59.
    - Keyboard `--track-seed` uses 9e9 + 9e8.
11. **Speed-sensor streams** `[seed, 7]` (bias) and `[seed, tick, 8]` (noise). Per-tick keys make the reading a pure function of (seed, Tick) for random access and closed-loop parity. These keys were unused.
12. **`eval_picks` rule.** Pick j → episode ⌊j·E/n⌋. This gives "spread evenly over episodes" for both val (600 episodes) and train (4,800 > 4,096). Stream 10 is for held-out-Track cells and 11 for train-Track cells. Readout training uses sampler stream 13 and Encoder normalisation stream 14.
13. **Readout recipe details** (MLP width, optimiser, steps, ridge grid) are carried over verbatim from the Step 10a / ticket 01 prototype. The ridge λ rule is re-expressed on the v2 gate labels (lateral / 0.25 + heading / 8) in place of Step 10a's pos / 0.3 + head / 10.
14. **Decided while compiling (with the user): `slow` uses `v_cap` 4.5 on the v2 sets.**
    - [09](issues/09-interface-contract.md) named `v_cap` 5. Measured on 120 prototype Tracks (clean Expert reference, 900 Ticks): `v_cap` 5 gives a mean Pace ratio of 0.844 (p5 0.81, p95 0.88), failing the 0.85 bar by only 0.006. `v_cap` 4.5 gives 0.765.
    - The v1 sets keep `v_cap` 5.
    - Script: `prototypes/10-compile/pace_slow.py`.
15. **Verdict scope on v2.** Any Policy Driver at the default Scheme on the full gate set, not only `wam-v1`. On v1 sets, Step 9's rule stays (`GATED_POLICY = "wam-v1"`).
16. **Driver `reset` signature** gains `observers`. Learned Drivers get `None` for envs, states and infos, and `PublicSpec`s (C28), so privilege can't leak through `reset` either.
17. **`EpisodeSpec` carries the Track spec and Look**, so run directories are self-contained. `episodes.jsonl` stores both.
18. **Background disk-cache hash** covers 8 sampled episodes plus the dataset's `created` stamp. It is a cache check, not identity ([08](issues/08-dataset-v2.md): "isn't part of the dataset's identity").
19. **Encoder normalisation.** "Statistics over train Tracks × training-Look Frames" means 16,384 `FrameSampler` Frames (stream 14) for new Encoders. `vae-v1` keeps its stored Step 4 statistics, so that §13 reproduces.
20. **Recordings and keyboard mode** (`toycar.replay`, `toycar.drive`) store Track and Look specs. The tickets listed `replay` only; `drive` writes the same Recording type.
21. **Offline Fork references on v1 data.** `wam.evaluate --data data/step3-v1` keeps the pooled references so that `wam-v1`'s Step 7 numbers reproduce. v2 data uses counterfactual references.
22. **Performance targets** (§14) are derived from the prototype measurements, with headroom. They were not separately decided.

C23–C28 came from an implementer read of this spec by a fresh agent that hadn't seen the tickets:

23. **Car bounding box from the drawn size.** The box only limits where the patch is recomputed. A larger box leaves pixels outside the car unchanged, because the patch path and the base path apply the same mean → lighting → round. Using drawn dimensions avoids clipping a 1.1× car without changing any v1 Frame.
24. **World-space textures** make `resolution` well-defined for viewers. They are identical to the prototype at 64.
25. **Train-cell overlap with readout training** is allowed. [08](issues/08-dataset-v2.md) asked only for a separate stream, and those cells are report-only.
26. **"Fail exactly their gate"** ([09](issues/09-interface-contract.md) decision 9) is read as Step 9's established gate sets with laps → Pace. A crashing Saboteur can't keep pace or score `any` balance, and Step 9's test already encodes this.
27. **v1 reproduction tolerance.** The tickets say "reproduce". The spec makes that testable: the same device and small tolerances, because the closed loop runs a model on MPS.
28. **Privilege in `reset`:** learned Drivers see `PublicSpec(seed, instruction)` only, since Direction, Track spec and Look are Privileged (§5.4). The certificate's check 7 covers `reset` as well as `act`.

---

## 19. Out of scope

- Training any model on world v2 (follow-up map).
- An on-board (first-person) camera, perspective rendering, shadows.
- A real R/C car or real camera.
- Changing the physics model or the physical car (car shape is visual only).
- Multiple cars, obstacles, more than one Fork per Track; asymmetric Forks; varied road width (a possible future geometry Probe).
- The Track-count knee recording (optional, follow-up map).
