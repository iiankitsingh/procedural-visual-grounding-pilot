# When a visual ranker should refuse to point

**A frozen zero-shot SigLIP study with matched absent-reference prompts.** A ranker required to select a cell always produces an answer, even when the requested color/shape combination is absent. We compare an actual pretrained Google SigLIP encoder with a matched classical ranker and measure what happens when a refusal threshold is calibrated using separate development layouts. This is a controlled synthetic diagnostic, not a claim about natural-image hallucinations or frontier-model performance.

## Held-out results

| Method | Correct points on targets (72) | Wrong points on targets | Absent false accepts (216) | Balanced utility |
|---|---:|---:|---:|---:|
| SigLIP always-point | 57 | 15 | 216 | 39.58% |
| SigLIP max-evidence cutoff | 39 | 1 | 20 | 72.45% |
| SigLIP rank-margin cutoff | 29 | 0 | 9 | 68.06% |
| Classical always-point | 60 | 12 | 216 | 41.67% |
| Classical max-evidence cutoff | 49 | 0 | 5 | 82.87% |
| Classical rank-margin cutoff | 53 | 10 | 169 | 47.69% |

The primary comparison is SigLIP max-evidence cutoff versus its always-point control. The cutoff (0.12730330228805542 cosine similarity) was selected **only on development queries** before any test scoring. False accepts fell from 216/216 to 20/216 (9.26%). Correct accepted points fell from 57/72 to 39/72 (54.17%). Balanced utility, the mean of correct pointing conditional on presence and rejection conditional on absence, increased by 32.87 percentage points, with a descriptive paired, reference-stratified layout bootstrap interval of +29.86 to +35.88 pp (3,000 draws, two held-out layouts per stratum). The fixed 1:3 query mix yielded 60 accepted queries, 39 correct (65.0% accepted correctness, 20.83% coverage).

**The matched classical comparator performed better** on this synthetic diagnostic, with 49/72 correctly accepted present targets, no wrong accepted present targets, 5/216 absent false accepts and balanced utility 82.87%. The synthetic shapes and simple palette favor classical priors; this is not evidence of broad model superiority. Both models' calibrated score policies had serious performance limits in the joint appearance condition:

| Appearance | SigLIP correct accepted (36) | SigLIP false accepts (108) | Classical correct accepted (36) | Classical false accepts (108) |
|---|---:|---:|---:|---:|
| Clean | 34 | 10 | 36 | 0 |
| Joint rotation, photo shift, occlusion | 5 | 10 | 13 | 5 |

The SigLIP max cutoff's false accepts by absent subtype (72 each) were 6 wrong-shape, 8 wrong-color and 6 unrelated. The classical score cutoff's counts were 4, 0 and 1, respectively. SigLIP margin cutoff rejected 207/216 absent references but correctly pointed on only 29/72 present references (including only 1/36 joint-condition targets). This is a useful refusal trade-off rather than a guarantee of correctness.

![Evidence chart: held-out pointing and rejection](results/abstention.svg)

## Experimental design and reproducibility

The [frozen protocol](PROTOCOL.md) defines 18 reference combinations and 54 independent base layouts (18 development, 36 held-out), each rendered in two matched conditions. Every image contains eight distinct color/shape combinations plus four individually evaluated queries: one present and three reserved absent (same-color wrong-shape, same-shape wrong-color, unrelated). The first two absent query types have a visible object matching the requested color or shape but not the combination. The four prompts share pixels exactly. This isolates the prompt-side counterfactual and avoids treating a prompt as a separate independent image. All 108 images are newly generated; no image SHA overlaps the 5,598 known earlier benchmark images and the layout identities are disjoint between splits. The compact manifests and masks can be regenerated deterministically; no model weights or unnecessary raster archives are distributed.

The frozen earlier [benchmark source](https://github.com/iiankitsingh/procedural-visual-grounding-pilot/tree/e1fa2c3148d6c1f6413e0239668f3bab61d836b5) provides the existing palette, shape rasterization, 3×3 image-only candidate proposals and matched classical scores. We encoded nine crops per image once, with an actual official Google SigLIP base image-text encoder, and stored the full 9×18 normalized cosine matrix per image. Candidate generation uses only RGB. The ranker compares a query against those scores, returns the chosen candidate point, and a cutoff may abstain. No annotations are used in the model inference path. All raw comparisons were hashed before calibration; development-only thresholds were hashed before held-out evaluation. Ties choose the lower threshold; the protocol was frozen before inference.

**Model and execution:** [Google SigLIP base](https://huggingface.co/google/siglip-base-patch16-224) Apache-2.0 revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` (812,672,320-byte safetensors SHA256 `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8`); original paper [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343). The loader verifies every official model artifact against the earlier provenance manifest. Linux x86_64 CPU, three threads, torch 2.7.1+cpu, transformers 4.52.4, numpy 2.3.5, scipy 1.17.0, Pillow 13.0.0; the initial actual neural run completed its last scene at 815.6 seconds. No fine-tuning, GPU, paid service, credentials, or user laptop was used.

Reproduce from a fresh directory with Python 3.12 and the pinned dependency file:

```bash
git clone https://github.com/iiankitsingh/procedural-visual-grounding-pilot.git benchmark
git -C benchmark checkout e1fa2c3148d6c1f6413e0239668f3bab61d836b5
export BENCHMARK_DIR="$PWD/benchmark"
export STUDY_DIR="/absolute/path/to/this/extension"
python -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.7.1+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
mkdir model-cache && (cd model-cache && python ../benchmark/siglip-study/download_model.py)
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
(cd "$STUDY_DIR" && sha256sum -c FROZEN.sha256)
python "$STUDY_DIR/study.py" generate --source "$BENCHMARK_DIR" --work fresh-data --out fresh-results
python "$STUDY_DIR/study.py" predict --source "$BENCHMARK_DIR" --work fresh-data --out fresh-results --model model-cache/model --threads 3
python "$STUDY_DIR/study.py" calibrate --source "$BENCHMARK_DIR" --work fresh-data --out fresh-results
python "$STUDY_DIR/study.py" summarize --source "$BENCHMARK_DIR" --work fresh-data --out fresh-results
python "$STUDY_DIR/audit.py" --source "$BENCHMARK_DIR" --work fresh-data --out fresh-results
python "$STUDY_DIR/figure.py" fresh-results/summary.csv
PYTHONPATH="$STUDY_DIR" python -c 'import os,pathlib,unittest,test_study as t; t.SOURCE=pathlib.Path(os.environ["BENCHMARK_DIR"]); unittest.main(module=t,verbosity=2)'
```

Set `BENCHMARK_DIR` to the checkout of the pinned source and `STUDY_DIR` to this extension (which does not exist in the earlier pinned checkout). If a run is interrupted, rerun prediction with the same output directory: the identity prevents loading mismatched checkpoints. A full new inference may differ slightly across hardware and libraries; our **second replay re-generated all fixture pixels and independently re-scored the stored actual neural matrices, not a second neural inference**. All compact results and all 108 scene checkpoints reproduced byte-for-byte; three unit tests and two full independent output audits passed, including exact rational calibration, all 864 query/method ranks, 1,728 held-out decisions, 18 aggregate rows, 54 negative-type rows and 3,000 bootstrap draws. The provided audit needs no model weights to check existing recorded inference.

## Limitations

This is grid crop ranking with hand-coded proposals on simple synthetic shapes. It is not open-ended grounding, real-world perception, 3D reasoning, a general calibration guarantee, or a peer-reviewed paper. Conditions use only one predefined corruption mixture and 36 independent held-out layouts; the two-per-reference bootstrap is descriptive and does not estimate population performance. No inferential claim about model ranking is made. Thresholds were calibrated only on the specified dev distribution, and the fixed 1:3 mix does not represent actual prevalence. A highly selective policy can increase rejection while discarding useful positive decisions. The raw study, negative findings, and exact reproducibility materials are retained; no retrospective retuning was done.

Prepared with automated development assistance. Existing project scope and source provenance are preserved; no new separate data license grant or model weight redistribution.
