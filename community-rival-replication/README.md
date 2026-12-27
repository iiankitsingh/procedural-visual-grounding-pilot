# Community-feedback replication: why clean masks are not enough in one synthetic shape family

Thank you to Hugging Face Forum contributor **John6666**, whose [public technical reply of December 27, 2026](https://discuss.huggingface.co/t/feedback-requested-diagnosing-robustness-failures-in-synthetic-visual-pointing/194580/2) proposed detailed mask, ranking-margin and rival-swap experiments on this benchmark. This extension independently implements a focused replication of those tests, with exact archive/material checks, an integer-rational ranking and centroid oracle, complete color-stratified paired outcomes and a fixed descriptive resampling diagnostic. The reported reference observations were already public before this replication; this is not blind confirmation or a new algorithm. No coauthorship, affiliation or endorsement is implied.

## 1. Exact visible masks do not remove most selection misses

We re-rendered the 72 existing [oracle-decomposition](../oracle-decomposition/README.md) layouts under rotation, four appearance settings and both occlusion states (576 distinct archived images). The actual original bank's predictions, hit categories and all 1,338 candidate rows were checked against their frozen evidence. All RGB image, full-mask, visible-mask and geometry SHA-256 identities agreed. For each clean rotated-occluded layout we constructed the complete same-color object-mask set (including every rival, with the target still partly hidden). The exact component correspondence was one-to-one and the unchanged seven-template bank had a unique winning score. An independent exact rational overlap calculation reproduced the ordering; the point belonged to the set of exact centroid-distance minima. Only the clean case uses exact masks directly. The four appearance variants share exact archived geometry and full/visible mask identities and object records, allowing the same exact-mask ranking to be compared against all four original outputs.

| Original rotation+occlusion outcome (288 variants) | Count | Hit with exact masks | Miss with exact masks |
|---|---:|---:|---:|
| Hit | 217 | 217 | 0 |
| Selection/ranking miss | 67 | 1 | 66 |
| Available overlap but no viable point | 2 | 0 | 2 |
| Extraction miss | 2 | 2 | 0 |
| Total | 288 | 220 | 68 |

The unchanged ranker improves from 217/288 (75.35%) to 220/288 (76.39%) when the candidates are exact. The clean exact-mask result is 55/72 distinct layouts, repeated four times; it is not 288 independent exact-mask trials. An oracle choosing any correct representative point among the original components could reach 284/288; an overlap oracle could reach 286/288. Those change different parts of the pipeline and cannot be interpreted as achievable production gains. Of 67 selection misses, 66 persist with exact candidate masks. This confirms the community's diagnosis in the original narrow scene family.

A signed best-viable-minus-best-nonviable bank score exposes selection reversals. With matched appearance and rotation on, 67 strict positive-to-negative reversals occurred across 18 layouts; 60 across 17 layouts already had exactly matching target masks before and after the cut. In every one of the 67, the best viable score decreased while the best nonviable score was unchanged. Four pre- and four post-occlusion margins were undefined because one group was absent; no score ties. The 288 matched [margin records](results/archive_margins.csv) keep undefined values blank and preserve exact rational scores.

## 2. A fixed selected square family is sensitive to which rival competes

We independently reproduced the contributor's public seed 19458001 and first-20-per-color selection rule, choosing the layouts solely by object labels before scoring. The 120 conditioned layouts have a square target and one same-color circle. Swapping only that rival to a triangle preserves the exact target mask, target score and representative point, identical prompt, and all other object records. For all paired conditions (480 pairs), both candidate masks were exact, and no RGB pixel outside the union of old and new rival silhouettes changed. Only RGB and the original prompt are supplied to the original predictor; ground truth is used to validate the intervention and metrics, never to rank the ordinary prediction.

| Condition | Circle rival hits | Triangle rival hits | Both hit | Triangle only | Circle only | Neither |
|---|---:|---:|---:|---:|---:|---:|
| No rotation or cut | 120 | 120 | 120 | 0 | 0 | 0 |
| Rotation only | 120 | 120 | 120 | 0 | 0 | 0 |
| Cut only | 120 | 120 | 120 | 0 | 0 | 0 |
| Rotation + cut | 19 | 116 | 19 | 97 | 0 | 4 |

A pre-fixed extra color-stratified analysis found triangle-only successes in 17/20 red, 17/20 blue, 17/20 green, 15/20 yellow, 17/20 purple and 14/20 cyan layouts. All 97 switches favor the triangle rival in this selected sample. The average matched hit difference is 97/120 = +80.83 percentage points. The 2,000-draw color-stratified whole-layout bootstrap gives a descriptive range of +73.33 to +87.50 points. This conditions on the selected scene family and does not estimate performance for arbitrary shapes or populations. All color/condition counters are available in [summary.json](results/summary.json), and the 480 exact-rational [paired layout diagnostics](results/rival_pairs.csv) contain every selected case, not a success-only subset.

The area sensitivity reproduced the forum's observation: a smaller circle chosen to approximately match the triangle's area still yielded only 21/120 hits. The median relative mismatch was 13/290 ≈ 4.48%; maximum 28/249 ≈ 11.24%. These circles were selected by area before scoring, with smaller integer radius used to break area ties. Exact target, component, unchanged-object and RGB-difference controls still hold. The intervention does not isolate shape from all possible rasterization and orientation effects; the circle/triangle score differences arise under the original renderer and fixed template bank.

## Reproduction

[Protocol](PROTOCOL.md) and [checksum](PROTOCOL.sha256) were locked before this implementation's outcome calculation; the community findings themselves were already known. Original snapshots and historical manifests remain unchanged. The study verifies eight pinned source/archive SHA-256 values, uses only the existing fictional procedural renderer, and requires exact dependency versions. From this folder in the parent repository, using Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0:

```sh
python -m unittest -v
python study.py --out fresh-results
python audit.py --out fresh-results
diff -qr results fresh-results
```

The Linux x86_64 CPython 3.12.16 run used only the pinned public local artifact. The two complete runs were byte-identical, seven controls passed, and an independent read-only aggregate auditor checked all 288 archived pairs, 1,338 original candidate rows, 480 paired-condition rows, 120 area controls, and 2,000 resampling draws. The auditor reconstructs original signed margins from the published candidate records, validates exact-rational score order against the stored paired outcomes, and reconstructs all aggregate counts and the resampling interval independent of the study summary implementation. Use Python without `-O` for the audit assertions. Material image/mask/geometry identity is exact, not a tolerance; possible platform differences in floating angle metadata are separate and do not constitute new identical generator metadata. Only compact fictional diagnostic records and aggregates are retained, no raw raster images, masks, external data, learned model or real UI. See [SHA256SUMS](SHA256SUMS).

This is deliberately a narrow replication, not a general evaluation of computer vision or real-world grounding systems, a model novelty claim, or peer-reviewed research. It cannot establish general color/shape compositional transfer, performance on real objects, or whether a learned model would exhibit the same error mechanism. Existing repository MIT software scope and scoped CC BY 4.0 synthetic material attribution remain in force; no new license is granted for third-party material or derived results. Original benchmark attribution: Ankit Singh, [Visual grounding oracle decomposition](../oracle-decomposition/README.md). Public technical feedback separately credited above; no external code reused. Prepared with automated development assistance.
