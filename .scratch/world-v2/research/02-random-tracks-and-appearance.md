# Research 02: procedural Tracks with a Fork, appearance randomisation, generalisation

Findings for [ticket 02](../issues/02-research-random-tracks-and-appearance.md). Feeds tickets 03 (Track family), 04 (appearance), 05 (expert), 06 (observations) and 08 (dataset).

Marking: **[S]** = sourced (link given), **[P]** = my own proposal or estimate, **[M]** = measured here with a throwaway script ([`prototypes/02-track-gen/`](../prototypes/02-track-gen/)).

## Summary (recommendations first)

1. **Generator for ticket 03 [P, M]: "Fork-first tangent polygon with fillets".** Place the Fork's straight edge first, close a star-shaped polygon on its inner side, round every corner with a circular arc (the road-design "tangent + circular curve" construction), rotate and place it in the frame. Every Route is exactly lines + arcs. Closure is automatic, the minimum radius holds by construction, and the Fork is today's symmetric 3-arc bulge, so both Branches stay equally long and Station keeps its meaning. A throwaway prototype built on `toycar.track.Route` produced **1000 valid Tracks in 17 s (≈ 0.9 % acceptance, 17 ms per accepted Track including rejections)**, all passing the checks in Deliverable 1. No published generator gives min-radius, no-self-intersection and constant-width guarantees *together with* a fork-and-island. The closest are MetaDrive's block-plus-collision-check search and road alignment design, so this construction is my own.
2. **Appearance for ticket 04 [P, informed by S]:** sample colours wide, CarRacing-style, rather than jittering v1's colours. Hard contrast rules (road vs grass, car vs both, nose vs body) take the place of narrow ranges. Add static low-frequency texture and a per-episode lighting gradient: lighting and texture were the biggest domain-randomisation (DR) ablation effects in [Tremblay 2018]. Keep the car shape visual-only and small (±10 %). Hold out hue wedges, a luminance extreme, an unseen texture type and an unseen car shape. The four v1 colour Probes become in-distribution regression checks.
3. **Number of Tracks for ticket 08 [P, from S]:** Tracks cost almost nothing (ms to generate, Frames rendered on the fly), so **draw a fresh Track for every training episode** (≈ 4,800 with the v1 episode budget). That is the "unbounded levels" regime that generalised best in [Cobbe 2019]. Hold out ≈ 300 val and 300 test Tracks. My estimate of the knee for this low-dimensional family is a few hundred to ~1,000 Tracks; the RL literature needs 500–10,000. Measure it with a nested-subset run (30 / 300 / 4,800 Tracks at a fixed episode count). Report a CARLA-style 2 × 2 table: {train, held-out} Tracks × {train, held-out} looks.
4. **Observations for ticket 06 [S + P]:** a short Frame stack (3–4 Frames, spaced 2–3 Ticks) is the common choice for pixel world models (DQN, DIAMOND). Recurrence brings no systematic gain when a few Frames suffice [DRQN]. At 0.625 m/px the car moves only 0.5–1 px per Tick, so speed from Frame differences is coarse; add a noisy **wheel-speed** reading, as a Donkey Car with an encoder has. Feeding the **last Action** risks the copycat problem in imitation [Wen 2020; Codevilla 2019's inertia]. Include it only with a mitigation (dropout of the action input) and test for it.

## Q1: procedural closed-track generation

| Generator | How | Min radius | No self-intersection | Constant width | Primitives |
|---|---|---|---|---|---|
| Gym **CarRacing** [S1] | 12 checkpoints at jittered angles on a circle, radius U(R/3, R); heading-rate-limited walk (≤ 0.31 rad per step) toward each; cut one lap; retry until it closes | only implicit (turn-rate cap) | **not checked** | yes (`TRACK_WIDTH`) | polyline tiles |
| **TORCS** track format [S2] | hand-authored list of `str` (length) and `lft`/`rgt` (radius, arc, optional end radius) segments | by author | by author (closure error reported by trackgen) | global width | **lines + arcs** (+ linear-radius spirals) |
| Game-dev hull method [S3] | random points → convex hull → displace edge midpoints → push close points apart, limit angles → Catmull-Rom spline | no (cusps are a known issue) | mostly, no guarantee | yes | spline |
| Search-based PCG: Togelius 2007 [S4], Loiacono 2011 [S5] | evolve spline control points / segment encodings for diversity (curvature and speed entropy) | via fitness, not hard | via fitness | yes | spline / TORCS segments |
| **MetaDrive / PGDrive** [S6, S7] | attach parametric road blocks (Straight, Curve, Ramp, **Fork**, Roundabout, T, X) via "sockets"; reject a block whose edges cross the network, retry T times, backtrack | per block type | **yes, by rejection and backtracking** | per block | lanes from lines/arcs |
| Donkey `generated_track` [S8], DeepRacer, F1TENTH, RoboRacer Arena [S9] | Donkey: procedural, algorithm undocumented. DeepRacer / F1TENTH: fixed hand-made or real-circuit maps. RoboRacer Arena (2026): 130-track reference set from a "seeded coverage-guided constructor" (geometry details not in the abstract) | – | – | – | – |

Takeaways:
- **No common generator guarantees all three** (min radius, no self-intersection, constant width) analytically. The practical pattern is *construct, then validate, reject* (CarRacing retries on non-closure; MetaDrive rejects on crossings).
- **Lines + arcs is a standard track language** (TORCS) [S2]. A smooth spline loop can be converted to lines + arcs by biarc / arc-spline fitting (Bolton 1975; Meek & Walton 1995) [S10]. That fitting is an extra error-prone step, which is why I prefer generating arcs directly.
- **Road horizontal-alignment design** (a polygon of tangent lines whose corners are rounded with circular curves, tangent length T = R·tan(Δ/2) for deflection Δ) gives exact lines + arcs, closes automatically if the polygon closes, and enforces R ≥ R_min by construction. This is standard surveying practice, no specific source fetched. My generator builds on it (Deliverable 1).

## Q2: a Fork with an Island

- **No precedent in the ML-simulator literature I found [S].** MetaDrive's *Fork* block is a lane split in an open road network (ramp-like), not two Branches that rejoin around an Island [S6]. CarRacing, TORCS, DeepRacer and F1TENTH tracks are single loops. The engineering analogue is a railway *passing loop* (two tracks split at a turnout and rejoin), but I found nothing about generating these procedurally.
- **Construction [P]:** keep today's Fork (`track.py`). Each Branch is three arcs (ρ, ∓α), (ρ, ±2α), (ρ, ∓α) on a straight chord c with bulge b, where α = 2·atan(2b/c) and ρ = c / (4 sin α). Outer bulges outward and inner bulges into the infield. Both Branches are mirror images, so **they are always equally long**, and Station, `any` fairness and the existing expert code carry over. Asymmetric Branches would break "Station identical on both Routes outside the Branches". Leave them for later.
- **Geometry constraints [P, computed]:** ρ ≥ 4.5 m forces a long chord. A lateral S-shift of b with radius ≥ ρ needs about 2·2ρ·sin α of chord. With b = 5 m that is **c ≥ 16.2 m**; with b = 6 m, c ≥ 17.6 m (today: c = 18, b = 6, ρ = 4.875 m). The Island's off-road width at the apex is 2b − 2·2.8 m: b = 5 gives 4.4 m (7 px), b = 6 gives 6.4 m (10 px). In the 64 × 64 contact sheet, Islands at b ≈ 5 look like thin lenses, so I recommend **b ∈ [5.5, 7] m** (Island ≥ 5.4 m ≈ 9 px).
- **How to combine it with a loop generator [P]:** a random loop rarely has a free straight of ≥ 18–24 m in a 33 m usable box. My first prototype (Fork on the longest edge of a random star polygon) accepted **0 of 2,000** draws. So the Fork edge must be placed **first**, with its length set to c + leads + fillet budgets, and the rest of the polygon built around it (Deliverable 1).

## Q3: domain randomisation for perception

Sourced findings:
- **Tobin et al. 2017** [S11]: randomised textures (uniformly one of: random RGB, gradient between two random colours, checker of two random colours), 0–10 distractors, small camera jitter, lights, image noise. Ablations: distractors in training were critical under clutter (1.8 → 7.2 cm error without them); camera randomisation helped (1.3 → 2.0 cm without it); image **noise had negligible effect**. "Performance degrades significantly when fewer than 1,000 textures are used."
- **Tremblay et al. 2018** [S12]: largest ablation drops came from **fixed lighting (−6.1 AP)** and **no object textures (−4.7 AP)**. Halving the texture count cost −2.2 AP; flying distractors −1.1. Performance saturated at ~10k images with pretraining, ~50k without.
- **Gym CarRacing `domain_randomize`** [S1]: road and background colour channels each U(0, 210); grass = background + 20 on one random channel. In other words, *arbitrary* colours, not jitter around a default.
- **Tang, Nguyen, Ha 2020** [S13]: on CarRacing, a **World Models** agent (VAE + RNN) dropped from 901 to 655 ± 353 under a ±0.2 colour shift of lane/grass, and to 166 under black side bars. The VAE reconstructs colour, so it is brittle to unseen colours. This matches this project's v1 `blue_car` / `light_road` failures.
- **Distracting Control Suite** [S14]: colour difficulty is one scalar β_rgb = max per-channel distance from the original colour (0.1 easy, 0.2 medium). Backgrounds are held out by using disjoint video sets for train and test. Test performance on unseen backgrounds "increases and then levels off" with more training videos.

What this means here [P]:
- The project's encoder *is* a VAE, so colour must vary widely in training. Jitter around v1 colours (×0.85–1.15 ± 10) is too narrow; CarRacing-style wide sampling is the right order of magnitude.
- At 0.625 m/px, **texture can only be low-frequency** (≥ 2–3 px features), and the 0.3 m kerb is about half a pixel: kerb patterns (stripes) are invisible; kerb colour is just a tint on the road-edge pixel.
- Distractors (Tobin's strongest effect) mean static off-road objects. The map lists "obstacles" as out of scope, so I propose them only as a held-out Probe, not training variety, unless ticket 04 decides otherwise.
- A **single "look width" scalar** (like β_rgb) that interpolates from v1 jitter (0) to full ranges (1) is cheap to add and allows a look-variety ablation later.

## Q4: generalisation to unseen tracks/levels, and how it is reported

- **Cobbe et al. 2019, CoinRun** [S15]: 100 training levels gave ~99 % train vs ~67 % test success; "substantial overfitting occurs when there are less than 4,000 training levels". With an IMPALA-CNN the gap is small at 8k–16k levels (98.1 vs 97.3 %) and gone with **unbounded levels** (fresh level per episode), which performed best. L2, dropout, batch-norm and cutout-style augmentation all reduce the gap.
- **Procgen, Cobbe et al. 2020** [S16]: benchmark uses 200 (easy) / 500 (hard) training levels, "near the region where generalization begins". "To close the generalization gap, agents need access to as many as 10,000 levels." Reported as train and test curves side by side, with zero-shot test on unseen levels.
- **PGDrive / MetaDrive** (driving, procedurally generated maps) [S7, S6]: training on N = 1 … 1000 maps; N = 1 shows "a significant performance gap"; test success keeps rising with N, and "test performance can match the training performance when N is higher". The exact N is only in a figure, which I could not read; I believe it is in the hundreds, but this is **unverified**.
- **Codevilla et al. 2019, CARLA imitation** [S17]: trained on one town; reported in **four conditions**: Training, New Weather, New Town, New Town & Weather. One town with 10 h of data reached 97 % (train) and 90 % (New Town & Weather) on empty-road NoCrash. **10 h beat 50 h and 100 h** in most scenarios: more data from the same distribution does not buy generalisation.
- **Brunnbauer et al. 2022, Dreamer on F1TENTH** [S18]: a world-model agent trained on a single track completed laps on some unseen tracks. An agent trained on a track whose turns mostly go one way transferred poorly. Both turn directions must appear in training, which the v2 generator does through both Directions plus random left-hand corners.
- **World Models** [S19]: CarRacing tracks are random every episode, so training data and evaluation (mean over 100 random tracks) never repeat a track.

Reading for this project [P]: the v2 family is low-dimensional (≈ 15–25 continuous parameters, one kind of road element) and its local pieces (arcs of 4.5–10 m both ways, straights, one Fork) appear on *every* Track. That is closer to CARLA's "new town built from the same parts" than to Procgen's open-ended levels, so the knee should come earlier than Procgen's 10k. Training is dense imitation, not RL, which also helps.

## Q5: state from pixels, frame history vs recurrence, proprioception

- **Frame stacking is the default for pixel models.** DQN stacks 4 Frames. DIAMOND (diffusion world model, 64 × 64 Atari) conditions on the **last 4 Frames and 4 actions** and found stacking "more effective" than cross-attention over time in early experiments, but notes limited memory as its main failure [S20]. **DRQN** [S21]: an LSTM over single frames "confers no systematic benefit" over a 4-frame stack when 4 frames make the game observable; it degrades more gracefully when Frames go missing.
- **Temporal context matters in top-down driving**: in World Models' CarRacing, the controller on the VAE code alone scored 632 ± 251; adding the RNN state scored 906 ± 21 [S19]. CarRacing itself draws an indicator bar into the image with **true speed, 4 ABS sensors, steering position and gyroscope** [S1]. Even the canonical top-down benchmark hands the agent proprioception.
- **What real small cars measure [S]:** Donkey Car supports wheel/shaft **encoders for odometry (speed, distance)** and an **MPU6050/9250 IMU** (accelerometer + gyro → yaw rate) [S8]. AWS DeepRacer's policy sees camera(s) plus optional LiDAR only [S22]. CARLA imitation agents get **image + measured speed + command** [S17]. PGDrive's ego vector holds steering, heading, velocity and distances to the road edges [S7] (privileged by v2's rules).
- **Copycat / inertia risk [S]:** imitators given observation or action history learn to repeat the previous action [S23]. Codevilla's speed input caused an "inertia" failure fixed partly by an auxiliary speed-prediction head [S17].
- **Resolution arithmetic [P]:** at 15 Hz and 0.625 m/px the car moves v/9.4 px per Tick (0.5 px at 5 m/s, 1.1 px at 10 m/s). Assuming anti-aliased centroid precision of ~0.15 px, speed from a k-Tick difference has error ≈ 1.4/k m/s, so k ≈ 3 gives ~0.5 m/s. Recommendation for ticket 06: **3–4 Frames spaced 2–3 Ticks** (covers ≈ 0.4–0.8 s, enough for speed and yaw rate). Add **wheel speed** (noise ~2–5 %), **optionally yaw rate**, and the **last executed Action** with input dropout plus a copycat check (open-loop accuracy is not enough; run closed loop). The 3 s start-branch context also means the model needs history at the episode start: pad or warm up the first Frames.

## Deliverable 1: recommended generator for ticket 03 [P, M]

**Construction (all lengths in m, angles in rad; screen coordinates y-down, clockwise = Station increasing, as in `track.py`).**

1. Sample the Fork: b ~ U(5.5, 7). Take c_min(b) as the smallest c with ρ(c, b) ≥ 4.5, then c ~ U(c_min, c_min + 6). α = 2·atan(2b/c), ρ = c/(4 sin α).
2. Fork edge A→B along +x, length E_f = t_A + lead_before + c + lead_after + t_B, with leads ~ U(1, 3) and fillet budgets t_A, t_B ~ U(3, 8). The interior is on +y.
3. Interior centre C = (0, h), h ~ U(10, 20). K ~ {4..7} vertices in total: A, B and K − 2 more at sorted, jittered angles sweeping from B round to A about C, at distance U(0.35, 1)·U(0.8·min, 1.2·max)(|CA|, |CB|). The polygon is star-shaped about C, hence simple. Concave (left-hand) corners appear when a vertex sits low.
4. Reject if any corner deflection |Δ| > 120°. Fillet radius R_i = min(U(4.5, 10), T_max,i / tan(|Δ_i|/2)), where T_max,i is half of each adjacent edge (t_A / t_B on the Fork edge). Reject if any R_i < 4.5.
5. Build both Routes with `Route(name, start=Fork pose, spec)`: the 3 Fork arcs (outer: −α, +2α, −α; inner: mirrored), then lead_after, then (arc, line) for each corner round to lead_before. `Route` already asserts closure.
6. Random rotation U(0, 2π), then a uniform random translation within the allowed box.

**Validity checks** (all measured on centerline samples every 0.25–0.5 m):
- all arc radii ≥ 4.5 m (by construction; R_MIN = 3.86 m is the steering limit, and the expert plans v = √(5R) ≈ 4.7 m/s at R = 4.5);
- road and kerb inside the frame with ≥ 0.7 m to spare: centerline in [3.5, 36.5]²;
- **clearance:** any two points of the same Route more than π·D/2 ≈ 12.6 m apart along the Route must be ≥ D = 8 m apart in space. That leaves ≥ 2.4 m (≈ 4 px) of grass between non-adjacent road parts, about one car width, so the car can't sit across a gap with its corners on two roads. Today's Track has 9 m between the inner apex and the bottom straight;
- Island: 2b − 5.6 ≥ 5.4 m;
- Route length in [60, 140] m (measured: p5 89, median 98, p95 105 m);
- (ticket 05) expert drivability: reject or log Tracks the expert crashes on.

**Measured on 1,000 Tracks [M]** (b ∈ [5, 7] in this run): acceptance 0.9 % (rejections: fillet radius 52 %, deflection > 120° 32 %, too big for the frame 15 %, clearance and bounds < 0.1 %); **17 ms per accepted Track**; K = 4/5/6/7 for 54/28/12/6 %; 7 % of Tracks have a left-hand corner; the median of each Track's tightest corner is 4.7 m. The 60-Track contact sheet at 64 × 64 looked plausible: distinct shapes, visible Islands, no touching roads.

**Notes for ticket 03 [P]:**
- Variety is moderate ("rounded polygon + Fork"). To widen it, increase the concave share (lower the vertex-distance factor), allow K up to 8, or vary R_max.
- Many corners sit near the 4.5 m floor, so the expert will drive slowly through them (≈ 4.7 m/s planned). Ticket 05 should check the speed and lap-time distribution.
- Identify a Track by its **seed plus generator version**. Store the resolved primitive list (a list of (line L) / (arc R, Δ) plus start pose) too, so later generator changes can't silently alter stored Tracks.
- The background layout cache (`render._layout`, `lru_cache(16)`) assumes few Tracks. With thousands, precompute the per-Track class counts (64 × 64 × 3 uint8 = 12 KB) and sub-pixel labels (256 × 256 int8 = 64 KB): ≈ 0.4 GB for 5k Tracks, or recompute on demand.
- The prototype scripts are in [`prototypes/02-track-gen/`](../prototypes/02-track-gen/) (`forkfirst.py`, the generator; `polyfillet.py`, the failed Fork-on-longest-edge attempt; `sheet_ff2.png`, a contact sheet of 60 Tracks). They take < 150 lines on top of `toycar.track.Route` and write their output to the scratchpad paths in the code.

## Deliverable 2: appearance ranges and held-out looks for ticket 04 [P]

Sample in HSV, check contrast in CIELAB (ΔE76). Every colour is drawn per episode, static over the episode.

| Knob | Training range | Constraint |
|---|---|---|
| Grass colour | H ∈ [0°, 360°) except held-out wedge 270–330°; S ∈ [0.15, 0.8]; V ∈ [0.2, 0.75] | ΔE(grass, road) ≥ 20 |
| Road colour | any H; S ∈ [0, 0.25]; V ∈ [0.12, 0.75] | as above |
| Kerb colour | any H; S ∈ [0, 1]; V ∈ [0.3, 1]; p = 0.15 kerb = road (v1's `no_kerb`) | none (sub-pixel) |
| Car body | H any except held-out wedge 165–205°; S ∈ [0.5, 1]; V ∈ [0.45, 1] | ΔE(body, road), ΔE(body, grass) ≥ 25 |
| Car nose | any H, S ∈ [0.3, 1], V ∈ [0.3, 1] | ΔE(nose, body) ≥ 30, so heading stays readable |
| Global lighting | brightness × U(0.8, 1.2); per-channel white balance × U(0.93, 1.07); linear gradient across the frame ±U(0, 15) levels in a random direction | applied after composition |
| Grass texture | flat 50 % / low-frequency value noise (2–6 m features, amplitude ≤ 12 levels) 35 % / two-colour gradient 15 % | static per episode, seeded by the look seed |
| Road texture | flat 70 % / fine noise ≤ 6 levels 30 % | |
| Car shape (visual only) | drawn length × U(0.9, 1.1), width × U(0.9, 1.1), nose fraction U(0.25, 0.45) | physics, Crash rule and expert unchanged (4.4 × 2.5 m) |
| Per-Frame pixel noise | none | Tobin: negligible effect [S11] |

Rationale: wide, CarRacing-like colour [S1]; texture and lighting are the largest DR effects [S11, S12]; contrast rules keep the task well posed at 64 px. Visual-only shape keeps Step 1 physics. A ±10 % drawn-vs-physical mismatch is under 1 px and acceptable.

**Fixed:** camera, frame size (64 × 64, 0.625 m/px, 4× supersampling), road half-width 2.5 m, kerb 0.3 m, physics, the two-colour car.

**Held-out look Probes (never in training):**
1. `cyan_car`: body hue 165–205° (unseen car hue, interpolation test).
2. `magenta_grass`: grass hue 270–330°.
3. `white_road`: road V ∈ [0.82, 0.95] (beyond the training luminance range; successor of `light_road`).
4. `checker_grass`: two-colour checker, 2 m squares (Tobin's third texture type, unseen).
5. `dim` / `bright`: brightness × 0.6 / × 1.4 (outside the lighting range).
6. `long_car` (drawn length 5.0 m) and/or `wedge_nose` (triangular nose): unseen car shape. Note that `wam.carcheck`'s pose estimator assumes two colour blobs.
7. `decor`: 1–4 static off-road blobs, 1–2.5 m, colours ≥ 25 ΔE from body and nose (Tobin's distractors; also checks scope with the map).
- The v1 Probes `brown_grass`, `light_road`, `blue_car`, `no_kerb` become **in-distribution regression checks** (they should now pass).
- Geometry held-out (Track side, ticket 03/08): `wide_fork` (b = 7.5, beyond [5.5, 7]), `tight` (one corner at R 4.0, expert permitting), `K8` (8-vertex Tracks).

**carcheck:** the empty-Track mask still works given the episode's Track and look. The colour-matching pose estimator needs the nose/body contrast rule above and the absence of car-like colours in the grass texture; `decor` and `wedge_nose` may break it.

## Deliverable 3: number of training Tracks for ticket 08 [P, from S]

**Recommendation:**
- **Train: one fresh Track per training episode** (≈ 4,800 Tracks if the v1 budget of 4,800 train episodes × 301 Frames is kept). Cost: generation ≈ 17 ms per Track (≈ 80 s for 4,800), storage of seed + primitives is negligible, and Frames are re-rendered as in v1. The real per-Track costs are expert validation (ticket 05) and the background cache (Deliverable 1).
- **Held-out:** 300 val Tracks and 300 test Tracks from disjoint seed blocks, each with fresh looks. Add a held-out-look set on train Tracks and on held-out Tracks to fill the 2 × 2 table.
- **Measure the knee** instead of trusting the estimate: train the same model on nested subsets of **30, 300 and 4,800** Tracks at a **fixed episode count**, and report held-out vs train-Track closed-loop success. If 300 already matches 4,800, the family is narrower than hoped and can be widened (Deliverable 1 notes).

**Reasoning and evidence:**
- RL on rich procedural levels: overfitting below ~4k levels and a gap closing at 10k+ [S15, S16]. DR: ≥ 1,000 textures needed [S11]. These are **upper bounds** for this setting: their levels and textures vary in many more dimensions than a ~20-parameter rounded polygon with one Fork, and RL rewards are sparse while imitation labels are dense.
- Driving: PGDrive/MetaDrive close the gap within 1–1,000 maps [S7, S6]. Codevilla generalises from *one* town to another built from the same parts, and more same-distribution data did not help [S17]. Dreamer on F1TENTH transfers from one track when both turn directions appear [S18]. These point to **hundreds**, not thousands, for a family of shared parts.
- **My estimate:** the held-out gap is large below ~50 Tracks and small somewhere around **300–1,000 Tracks**. Since extra Tracks are free, using one per episode (≈ 5k) buys margin at no cost, matching Cobbe's best "unbounded" setting. *Uncertain:* the knee depends on the model (the WAM's 162-token transformer vs a CNN), and nothing in the literature measures this exact setting.
- **Report like the sources:** train-Track and held-out-Track numbers side by side (Cobbe/Procgen curves), and the CARLA four-condition table {train, held-out} Tracks × {train, held-out} looks [S17], plus geometry and look Probes as named robustness rows.

## Sources

- [S1] Gymnasium CarRacing source and docs: https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/car_racing.py, https://gymnasium.farama.org/environments/box2d/car_racing/
- [S2] TORCS track manual (segment types `str`/`lft`/`rgt`, radius, arc, end radius): https://torcs.sourceforge.net/api/track_manual.html
- [S3] "Generating procedural racetracks" (Game Developer): https://gamedeveloper.com/programming/generating-procedural-racetracks
- [S4] Togelius, De Nardi, Lucas 2007, "Towards automatic personalised content creation for racing games" (not read in full): https://web-archive.southampton.ac.uk/cogprints.org/5573/1/Togelius2007Towards.pdf
- [S5] Loiacono, Cardamone, Lanzi 2011, "Automatic track generation for high-end racing games using evolutionary computation", IEEE TCIAIG 3(3), doi:10.1109/TCIAIG.2011.2163692 (abstract only)
- [S6] Li et al. 2021, MetaDrive: https://arxiv.org/abs/2109.12674
- [S7] Li et al. 2020, PGDrive: https://arxiv.org/abs/2012.13681
- [S8] Donkey Car simulator, odometry and IMU docs: https://docs.donkeycar.com/guide/deep_learning/simulator/, https://docs.donkeycar.com/parts/odometry/, https://docs.donkeycar.com/parts/imu
- [S9] Clement, Poks, Bartocci 2026, RoboRacer Arena (abstract only): https://arxiv.org/abs/2608.23040
- [S10] Biarc / arc-spline fitting: Meek & Walton 1995, "Approximating smooth planar curves by arc splines", J. Comput. Appl. Math. 59(2); "A Note on Robust Biarc Computation": https://arxiv.org/abs/1711.00935
- [S11] Tobin et al. 2017, Domain Randomization: https://arxiv.org/abs/1703.06907
- [S12] Tremblay et al. 2018, Training Deep Networks with Synthetic Data: https://arxiv.org/abs/1804.06516
- [S13] Tang, Nguyen, Ha 2020, Neuroevolution of Self-Interpretable Agents: https://arxiv.org/abs/2003.08165
- [S14] Stone et al. 2021, Distracting Control Suite: https://arxiv.org/abs/2101.02722
- [S15] Cobbe et al. 2019, Quantifying Generalization in RL: https://arxiv.org/abs/1812.02341
- [S16] Cobbe et al. 2020, Procgen Benchmark: https://arxiv.org/abs/1912.01588
- [S17] Codevilla et al. 2019, Exploring the Limitations of Behavior Cloning for Autonomous Driving: https://arxiv.org/abs/1904.08980
- [S18] Brunnbauer et al. 2022, Latent Imagination Facilitates Zero-Shot Transfer in Autonomous Racing: https://arxiv.org/abs/2103.04909
- [S19] Ha & Schmidhuber 2018, World Models: https://worldmodels.github.io/
- [S20] Alonso et al. 2024, DIAMOND: https://arxiv.org/abs/2405.12399
- [S21] Hausknecht & Stone 2015, DRQN: https://arxiv.org/abs/1507.06527
- [S22] AWS DeepRacer sensors: https://docs.aws.amazon.com/deepracer/latest/developerguide/deepracer-choose-race-type.html
- [S23] Wen et al. 2020, Fighting Copycat Agents in Behavioral Cloning from Observation Histories: https://arxiv.org/abs/2010.14876
