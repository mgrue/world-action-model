# Ticket 08 results: Dataset v2 prototype subset

Prototype: `record.py` (raw numbers in `out/RESULTS.json`, the subset in `out/data/`).

    uv run python .scratch/world-v2/prototypes/08-dataset/record.py --per-split 60 --workers 8

It records 60 episodes per split (180 in total) in the decided format.

- **Track:** ticket 03's generator. The Track seed is the first accepted `TRACK_BLOCK[split] + k · 10_000 + attempt`, with the convex thinning applied.
- **Looks:** ticket 04's sampler and Probes. Each episode gets the `train` Look, 8 Probe Looks derived from it, and a `heldout` pointer.
- **Driving:** ticket 05's unchanged Expert with recoverable starts, 300 Ticks, combination `k mod 6`.
- **Frame hash:** taken under the `train` Look.
- **Files:** per-split `npz` (v1's per-Tick arrays plus per-episode ids) and `{split}_specs.jsonl` (Track spec + Looks).

Machine: M1 Pro, 8 workers.

## Recording

| per episode (one core) | mean | p95 |
|---|---|---|
| Track generation (incl. rejections) | 154 ms | 414 ms |
| 9 Look specs | 4 ms | 10 ms |
| Expert episode, 300 Ticks | 78 ms | 109 ms |
| background under `train` Look | 42 ms | 68 ms |
| Frame hash, 301 Frames | 31 ms | 46 ms |
| **total** | **≈ 0.31 s** | |

- Track attempts per episode: mean 649, p95 1757, max 3326. The 10,000 stride would be hit with probability ≈ e⁻¹⁵ per episode (≈ 1e-3 over 6,000), so the spec uses a stride of **100,000** instead: blocks 1e9 apart still hold 4,800 × 1e5.
- Start redraws: 0 in 180. No expert crash.
- **Full Dataset v2 (4,800 / 600 / 600):** ≈ 0.5 CPU-h, about **4 min wall on 8 workers**. Track generation dominates, at half the CPU time.

## Size

| per episode | bytes |
|---|---|
| npz (States float64, actions, flags, Station, Branch, ids, hash) | 17.9 k |
| specs jsonl (Track spec + 9 Look specs + pointer) | 8.2 k |
| **full 6,000 episodes** | **≈ 150 MB** (v1: 96 MB) |

The Look specs are larger than estimated: about 0.9 kB each, not 0.4 kB, because of floats at full precision. That doesn't matter at this size.

## Reading (one core)

| | |
|---|---|
| background build per (Track, Look) | 29 ms |
| Frames with a cached background (bounding-box car + lighting) | **≈ 15,000 / s** (v1: ≈ 5,000 / s) |
| Displaced Frame + labels at the true and displaced pose | ≈ 6,400 / s |
| track-relative labels, one pose | 0.04 ms |

- Labels on a recorded val episode: |lateral| p95 0.14 m, |relative heading| p95 2.6°, comparable to v1's 0.21 m / 3.5°. The Expert stays on the line, which is why displacement is needed.
- **Background cache for train × `train` Look:** 4,800 × 256 × 256 × 3 is 0.94 GB as uint8 and 3.8 GB as float32. The spec therefore **defines the sub-pixel background as uint8**, rounded after texture and before lighting, so that the cache is the definition rather than an approximation of it.
- Without the cache, a uniform random Frame costs a 29 ms background build, so cacheless Frame sampling would run at about 35 Frames/s. A Window (19 Frames of one episode) amortises the build to about 1.5 ms per Frame.

## Not measured here

- Bit-identity of a flat, unlit Look with the v1 renderer. This is a spec constraint, checked by `frames_sha256` when `data/step3-v1` is opened.
- The curvature-ahead sign convention. The prototype's sign isn't pinned; the spec defines it as + = turning right of travel.
