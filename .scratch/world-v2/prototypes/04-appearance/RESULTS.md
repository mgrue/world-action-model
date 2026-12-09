# Ticket 04 results: car and scene appearance (the Look)

Prototype: `looks.py` (Look sampler, renderer, held-out Look Probes, contact sheets), `contrast.py` (contrast of lit colours), `carcheck_lit.py` (`wam.carcheck`'s pose estimator on sampled Looks). It renders the Tracks of ticket 03.

    uv run python .scratch/world-v2/prototypes/04-appearance/looks.py          # out/sheet.png, out/probes.png, out/cars.png
    uv run python .scratch/world-v2/prototypes/04-appearance/contrast.py
    uv run python .scratch/world-v2/prototypes/04-appearance/carcheck_lit.py

## Decided ranges (one Look per episode, static over the episode)

Colours are sampled in HSV (H in degrees, S and V in [0, 1]), and contrast is checked as ΔE76 in CIELAB on the **lit** colours (after brightness × white balance, gradient ignored). A Look that fails a rule is redrawn whole.

| Knob | Training range |
|---|---|
| Grass colour | H ∈ [0, 360) minus the held-out wedge [270, 330]; S ∈ [0.15, 0.8]; V ∈ [0.2, 0.75] |
| Road colour | any H; S ∈ [0, 0.25]; V ∈ [0.12, 0.75] |
| Kerb colour | any H; S ∈ [0, 1]; V ∈ [0.3, 1]; with p = 0.15 kerb = road (v1's `no_kerb`) |
| Car body | H ∈ [0, 360) minus the held-out wedge [165, 205]; S ∈ [0.5, 1]; V ∈ [0.45, 1] |
| Car nose | any H; S ∈ [0.3, 1]; V ∈ [0.3, 1] |
| Brightness | × U(0.8, 1.2), applied to the whole composed Frame |
| White balance | per channel × U(0.93, 1.07) |
| Gradient | linear across the Frame, ± U(0, 15) levels at the edges, direction U(0, 2π) |
| Grass texture | flat 50 % / value noise 35 % (feature size U(2, 6) m, amplitude U(4, 12) levels) / two-colour linear gradient 15 % (second colour: H ± 30°, S ± 0.2, V ± 0.15, random direction) |
| Road texture | flat 70 % / fine noise 30 % (2 × 2 sub-pixel cells, amplitude U(2, 6) levels) |
| Car shape (visual only) | drawn length × U(0.9, 1.1), width × U(0.9, 1.1), nose fraction U(0.25, 0.45); rectangle body + rectangle nose, centred on the physical car |
| Per-Frame pixel noise | none |

**Contrast rules (lit colours):** grass–road ≥ 20; body–road, body–grass ≥ 25; nose–road, nose–grass ≥ 25; nose–body ≥ 30. The kerb is unconstrained (0.3 m ≈ ½ px).

**Fixed:** physics and the physical car (4.4 × 2.5 m, Crash rule, Expert), camera (overhead, whole 40 m × 40 m frame), Frame size (64 × 64, 0.625 m/px, 4× supersampling), road half-width 2.5 m and kerb 0.3 m, a two-colour car.

**Render order:** background per episode at sub-pixel level (classes from the Track, class colours, textures, decor), the car drawn on top at sub-pixel level, 4 × 4 block average, then lighting (brightness × white balance + gradient), round and clip to uint8.

## Held-out Look Probes (never in training)

Each Probe changes one knob of an otherwise normal sampled Look. If the Probed Look breaks a contrast rule, the Probe's knob is redrawn inside its held-out range, and after 50 failures the rest of the Look is redrawn too. A Probe never produces an unreadable Frame by accident.

| Probe | Change |
|---|---|
| `cyan_car` | body H ∈ [165, 205] (training S / V ranges) |
| `magenta_grass` | grass H ∈ [270, 330] (training S / V ranges), flat texture |
| `white_road` | road S ∈ [0, 0.1], V ∈ [0.82, 0.95] |
| `checker_grass` | two-colour checker, 2 m squares (second colour H + 20°, V + 0.2) |
| `dim` | brightness × 0.6 |
| `bright` | brightness × 1.4 |
| `wedge_nose` | triangular nose (full width at its back, a point at the front), nose fraction 0.45 |
| `decor` | 1–4 static off-road discs, 2–4 m across, ≥ 0.3 m clear of the kerb, colour ≥ 25 ΔE from body and nose |

`long_car` from research 02 was dropped: 5.0 m is 0.4 px past the 4.84 m training maximum.

**Held-out-Look set** (the "held-out Looks" column of the {train, held-out} Tracks × {train, held-out} Looks table): each episode draws a training Look, then one Probe uniformly from the eight above, chosen by the Look seed. The same episodes give the per-Probe rows.

**v1 colour Probes** `brown_grass`, `light_road`, `blue_car`, `no_kerb` and the v1 default Look all lie inside the training ranges and pass the contrast rules. They become in-distribution regression checks.

## Measured

- **Sampling:** 1.5 draws per Look on average (p95 3), 0.23 ms per Look. Texture mix over 2,000 Looks: flat 48 %, noise 37 %, gradient 15 %. Kerb = road 13 %.
- **Rendering (prototype, unoptimised):** 27 ms per episode for the sub-pixel background (Track classes + texture). 1.7 ms per Frame with a full-grid car mask (the real renderer's bounding-box car stays far below that).
- **Contrast of lit colours, 4,000 Looks:**

  | pair | before the nose rule: p1 / share < 25 | decided: p1 / share < 25 |
  |---|---|---|
  | body–road | 30.3 / 0.1 % | 31.4 / 0 % |
  | body–grass | 26.5 / 0.5 % | 27.2 / 0 % |
  | nose–body | 28.8 / 0.1 % | 31.0 / 0 % |
  | nose–road | **16.1 / 6.7 %** | 26.1 / 0 % |
  | nose–grass | **11.8 / 8.8 %** | 26.2 / 0 % |
  | grass–road | 18.9 / 12 % (< 20: 2.2 %) | 20.5 / 12 % (< 20: 0 %) |

  Research 02's rules checked colours before lighting and had no nose–background rule. About 7 % of Looks had a nose that merged with the road, leaving a body-only blob whose heading is ambiguous by 180°.

- **`wam.carcheck` pose estimator**, random Tracks × sampled Looks (1,500 training Frames; 400 per Probe), with the empty-Track background rendered with the full Look. "Readable" = heading on the original Frame within 20°:

  | Looks | raw colours (today's code): readable | lit colours: readable, heading p95, position p95 |
  |---|---|---|
  | training | 99.5 % | 99.7 %, 9.7°, 0.16 m |
  | `cyan_car` | 99.2 % | 99.0 %, 10.0°, 0.16 m |
  | `magenta_grass` | 99.8 % | 99.8 %, 9.0°, 0.15 m |
  | `white_road` | 98.2 % | 98.8 %, 11.8°, 0.14 m |
  | `checker_grass` | 99.8 % | 99.5 %, 11.8°, 0.17 m |
  | `dim` | **66.2 %** | 99.8 %, 8.8°, 0.23 m |
  | `bright` | 96.2 % | 99.5 %, 9.4°, 0.17 m |
  | `wedge_nose` | 98.8 % | 98.0 %, 14.5°, **0.59 m** |
  | `decor` | 99.2 % | 99.8 %, 9.2°, 0.16 m |

  The background mask removes decor and checker texture cleanly. Matching raw colours fails under `dim`. `wedge_nose` drops body pixels at the front corners and pulls the centroid back by design.

## Contact sheets

- `out/sheet.png`: 48 sampled Looks on 48 random Tracks.
- `out/probes.png`: the eight Probes, each applied to three base Looks with the same car pose.
- `out/cars.png`: 16 × 16 px car close-ups (ΔE in the titles is before lighting).
