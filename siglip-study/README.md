# Frozen vision-language region ranking under appearance shift and occlusion

**Completed zero-shot synthetic benchmark study (120 held-out scenes).** We evaluate an actual pretrained Google SigLIP base image-text encoder, with no fine-tuning, on the frozen procedural visual grounding pilot. The question is whether image-text similarities rank the intended color-and-shape target better than matched classical ranking, while separating candidate generation failures from ranking failures. This is a controlled pilot, not a frontier-model or real-world spatial reasoning benchmark, and not peer-reviewed.

## Results

The primary endpoint is a predicted point on the visible target mask, one prediction per method per scene. All seven methods use the same 120 images and the same 9 image-derived candidate points, except blind center uses its fixed point.

| Method | Hits / 120 | Hit rate | Wilson 95% interval |
|---|---:|---:|---:|
| SigLIP joint color+shape | 102 | 85.0% | 77.5–90.3% |
| Matched classical ranking | 95 | 79.2% | 71.1–85.5% |
| SigLIP color-only text | 47 | 39.2% | 30.9–48.1% |
| SigLIP shape-only text | 29 | 24.2% | 17.4–32.6% |
| Image-only ranking | 7 | 5.8% | 2.9–11.6% |
| Text-only ranking | 14 | 11.7% | 7.1–18.6% |
| Blind center | 12 | 10.0% | 5.8–16.7% |

| Condition (24 scenes each) | SigLIP joint hits | Matched classical hits | Any-candidate recall |
|---|---:|---:|---:|
| Clean sparse | 24 | 24 | 24 |
| Clean clutter | 24 | 24 | 24 |
| Appearance shift, clutter | 21 | 14 | 21 |
| Occlusion, clutter | 20 | 23 | 24 |
| Appearance shift + occlusion | 13 | 10 | 20 |

The joint pretrained ranker selected the correct target cell in 108/120 scenes (90.0%), vs 95/120 (79.2%) for the matched classical method. The shared point proposals recalled visible target pixels in 113/120 (94.2%); six correctly selected SigLIP cells still missed the visible target point. Correct binding selected 108 cells; 10 shape-only-correct and 2 color-only-correct cells were selected. For matched classical, 95 correct, 17 color-only-correct, 2 shape-only-correct, 4 neither, and 2 empty cells were selected. Appearance shifts favored joint ranking descriptively; the purely occluded condition favored classical ranking. No inferential significance, general superiority or causal claims are made. Wilson intervals are descriptive pointwise intervals, not paired comparison tests or estimates of real-world performance. See [all tables](RESULT_TABLES.md) and [plot](results/coverage.svg).

## Frozen and reproducible methodology

The benchmark is https://github.com/iiankitsingh/procedural-visual-grounding-pilot at original commit `ad00315c30374b00cf8252d1f24bff7e251e626f`. The 120-scene selection has all 18 color-shape combinations and balanced color/shape marginal counts in all five conditions. Selection used prompt-manifest IDs only. The original 180-scene attempt was stopped after 10 encoded scenes due to projected runtime. The predeclared amended 120-scene run then timed out after 900 seconds, around 100 encoded scenes, before writing predictions or scores. No held-out prediction results were viewed. The complete attempt uses an execution-only extension of up to 1,800 seconds, same selected scenes and all original methods, weights, prompts, scoring and thresholds. It completed in 929.85s after identity setup on Linux x86_64 with 3 CPU threads. Checkpoint persistence was added without changing the per-scene prediction body; all 120 checkpoints are preserved. The complete run was audited independently and the four raw result CSVs were reproduced byte-identically using checkpoint resume without invoking the encoder. No paid APIs, GPU, user laptop, or credentials were used.

Read [PROTOCOL.md](PROTOCOL.md), [EXECUTION_EXTENSION.md](EXECUTION_EXTENSION.md), and [FEASIBILITY_HISTORY.md](FEASIBILITY_HISTORY.md) for full chronology and frozen hashes. The last was the historical report before this run and is not the final outcome.

### Dependencies and checkpoint

Python 3.12.16, torch 2.7.1+cpu, Transformers 4.52.4, numpy 2.3.5, SciPy 1.17.0, Pillow 13.0.0, safetensors 0.5.3, SentencePiece 0.2.0 and protobuf 5.29.5. Official Apache-2.0 Google model: https://huggingface.co/google/siglip-base-patch16-224 at revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`; original paper https://arxiv.org/abs/2303.15343. Actual 812,672,320-byte safetensors verified SHA256 `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8`. All model files pinned in model_provenance.json. Model weights and venv not redistributed; download public, official pinned bytes via supplied downloader (several GB space required).

```bash
git clone https://github.com/iiankitsingh/procedural-visual-grounding-pilot.git benchmark
git -C benchmark checkout ad00315c30374b00cf8252d1f24bff7e251e626f
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.7.1+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python download_model.py
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
sha256sum -c FROZEN_EXTENSION.sha256
BENCHMARK_ROOT=benchmark python -m unittest -v
timeout 1800s python resume_experiment.py --benchmark benchmark --model-dir model --output fresh_run
python audit_results.py --benchmark benchmark --output fresh_run
python audit_checkpoints.py --benchmark benchmark --model-dir model --output fresh_run
```

Use a new output directory; on interruption repeat the same command with that directory. Fresh model runs can differ in floating-point details across hardware/library versions; the original run's stored checkpoint replay was exact. For the provided results, use both audit commands with `--output results`. The checkpoint identity binds exact source/protocol hashes, official model file hashes, frozen benchmark manifest, selected prompts, CPU cap and versions; audit_checkpoints additionally requires the recorded environment identity. The independent audit_results checks all saved ranks, selected points and metrics from raw comparisons and frozen visible masks without needing the 813 MB model. Eleven unit tests passed. No full second neural inference replay was performed.

## Scope and limitations

This is ranking 3×3 known grid crops, not object detection. All image-derived candidate points are computed by the same hand-coded palette-based algorithm; candidate recall constrains every ranker. Text-only ranking still uses image-based points. The synthetic vocabulary and templates are deliberately small, public annotations are not a secret test set, previous work studied the benchmark and the model's training data was not inspected. Results do not measure real-world grounding, language complexity, 3D reasoning, Molmo, ProcTHOR, Objaverse or any other model. The three condition-level comparisons have small sample sizes, and uncertainty is substantial. No claim of novelty, peer review, or superiority beyond observed descriptive results. Original frozen dataset, annotations, source and raw results remain unchanged.

Prepared with automated development assistance.
