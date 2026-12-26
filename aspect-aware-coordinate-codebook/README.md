# Equal-budget aspect-aware coordinate grids: a two-benchmark audit
What if a normalized coordinate codebook has the same maximum number of coordinate pairs, but more horizontal than vertical points on a widescreen display? This geometry-only extension tests a fixed rule against a square grid on real ScreenSpot-Pro and OSWorld-G rectangles. **It is not model accuracy, a leaderboard result, or a claim of scientific novelty.**

## Method (frozen before evaluation)
For nominal S, the square baseline has (S+1)^2 points, including endpoints. The aspect rule allocates horizontal and vertical grid points from this same maximum budget using image width/height alone; see [PROTOCOL.md](PROTOCOL.md). The realized aspect grid may have fewer points because point counts must be integers. The primary endpoint is whether any grid point lies inside the visible target and tolerates arbitrary ±4-pixel errors on both axes. Tolerance 0 is ordinary reachability; 2 and 8 are additional sensitivity settings. Rectangle erosion gives the exact oracle ceiling, not an empirical success rate. No policy was selected using target annotations.

ScreenSpot-Pro: 1,581 unique source records, 1,580 in-bounds rectangles; one outside the image is excluded according to the previous study. OSWorld-G: 470 positive rectangles from 564 records; 40 polygon and 54 refusal examples excluded, and two fractionally out-of-image rectangles clipped to their visible area. OSWorld uses exact serialized decimals and visible geometry, not the official floating-point score. All results are corpus-specific descriptive counts.

## Primary endpoint: representability with ±4 px tolerance
| Corpus | Nominal grid S | Square | Aspect-aware | Gain / loss | Net change |
|---|---:|---:|---:|---:|---:|
| ScreenSpot-Pro (n=1,580) | 20 | 188 | 145 | 100 / 143 | −2.72 pp |
| ScreenSpot-Pro | 50 | 616 | 559 | 234 / 291 | −3.61 pp |
| ScreenSpot-Pro | 100 | 1,152 | 1,096 | 181 / 237 | −3.54 pp |
| ScreenSpot-Pro | 200 | 1,470 | 1,488 | 66 / 48 | +1.14 pp |
| OSWorld-G (n=470) | 20 | 109 | 106 | 54 / 57 | −0.64 pp |
| OSWorld-G | 50 | 281 | 264 | 47 / 64 | −3.62 pp |
| OSWorld-G | 100 | 394 | 380 | 15 / 29 | −2.98 pp |
| OSWorld-G | 200 | 424 | 425 | 8 / 7 | +0.21 pp |

Gain means the aspect policy allows a valid robust point where square does not; loss is the reverse. Net effects are negative at three of four scales in both corpora. The rule does not uniformly improve geometry and is not recommended as a general replacement.

At S=100, ScreenSpot-Pro icons improve **328/603 → 359/603** (+5.14 pp), while text targets worsen **824/977 → 737/977** (−8.90 pp). This subgroup contrast is descriptive, not causal. At S=200, icon results improve 523→546 and text falls 947→942, producing the small overall positive difference. For S=100 without pixel tolerance, ScreenSpot-Pro reachability is essentially unchanged (1432→1430) while OSWorld rectangles improve 441→450; nevertheless both decline on the primary robust endpoint. At S=200 and 8 px, effects even diverge across corpora (ScreenSpot-Pro −90; OSWorld-G +8).

The aspect grid uses on average 95.2–95.4% of allowed point pairs at S=20 (integer rounding), and 99.2–99.8% at finer scales. That small capacity difference is a confound: the comparison uses a shared **maximum**, not necessarily exactly equal realized grids. Neither equal pixel spacing nor aspect ratio alone establishes better target coverage. Different target dimensions, grid alignment and unallocated points affect results.

## Reproduce
Python standard library only, no screenshots, inference, GPU or paid services:
```sh
sha256sum -c FROZEN.sha256
python fetch.py /tmp/aspect-grid-inputs
python -m unittest -v
python study.py /tmp/aspect-grid-inputs /tmp/aspect-grid-results
diff -r results /tmp/aspect-grid-results
```
All source bytes are checked against pinned manifests. Six tests include 700 independently brute-forced synthetic grids, plus 65,600 real rectangle/policy/tolerance cases independently checked by enumerating each axis. Two runs produce identical aggregate CSV and JSON. No raw source annotations or screenshots are redistributed.

## Sources and limitations
- [ScreenSpot-Pro paper](https://arxiv.org/abs/2504.07981) and [official pinned data](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa); dataset card declares MIT; source rights remain with original authors.
- [OSWorld-G pinned annotations](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/benchmark/OSWorld-G.json).
- Earlier [ScreenSpot-Pro audit](../screenspot-pro-coordinate-resolution/) and [OSWorld-G audit](../osworld-g-coordinate-resolution/) use distinct robustness definitions (grid-neighbor points rather than fixed pixel uncertainty); do not pool them as model results.
- Existing repository code license applies to new analysis code; no new dataset licensing or redistribution. The maximum number of coordinate pairs is a mathematical codebook budget, not an actual tokenizer length/cost budget. No learned policy, predictive model, real clicks, uncertainty distribution, or driver rounding is measured. The geometry results are fixed-corpus observations, not generalization estimates.
