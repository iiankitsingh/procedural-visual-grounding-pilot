# SigLIP frozen-region visual grounding: feasibility and reproducible adapter

**Status: incomplete held-out evaluation.** This project has an actual verified pretrained model and a successful end-to-end development smoke test, but **no completed test-set performance result**. The CPU budget expired before the full pre-specified holdout finished. It is a private research feasibility artifact; no comparison claim or publication-grade empirical conclusion is made.

## What was actually accomplished

- Downloaded the official public Google `google/siglip-base-patch16-224` model, revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`. The 812,672,320-byte safetensors file exactly matched publisher SHA256 `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8`. The model has 203,155,970 parameters. No PyTorch pickle or remote model code was loaded. Model source: https://huggingface.co/google/siglip-base-patch16-224 (Apache-2.0). Paper: https://arxiv.org/abs/2303.15343. Original research repository: https://github.com/google-research/big_vision.
- Implemented fixed nine-cell image proposals, shared deterministic image-only component pointing, SigLIP joint prompt cosine ranking and color-text/shape-text ablations, matched classical ranking, image-only and text-only ranking controls, and a blind-center pointer.
- Verified the existing frozen benchmark at commit `ad00315c30374b00cf8252d1f24bff7e251e626f` using its exact manifest and source hashes before loading local scoring functions. All nine unit tests passed.
- Ran a genuine official pretrained end-to-end smoke on **one development scene**, `dev-01-00-00`, with the pinned safe model and CPU-only PyTorch. It completed in 24.486 s wall time including model/text initialization; nine crop similarity records and seven method predictions were saved and independently audited.
- The single development smoke produced a true visible-point hit for joint SigLIP, color-text SigLIP, matched classical and blind center, and misses for the shape-text, image-only and text-only ranking controls. These are **one-scene software checks**, not estimates of accuracy, generalization, model superiority or test results. See `smoke2/` for original scores and prediction evidence.

## Bound, blocker and experimental integrity

The planned 180-scene holdout was balanced over all 18 prompt combinations and all five conditions. The initial run reached 10 encoded scenes after 83 s. At that pace the 180-scene run would exceed the 900 s hard CPU wall-time limit. It was stopped before any prediction or score files had been generated or inspected. An explicit runtime-only amendment then reduced the final holdout to 120 scenes: 24 per condition, with every prompt combination represented once plus six marginally balanced repeats, exactly four of each color and eight of each shape per condition. No thresholds, prompts, model weights or ranking methods were changed. The initial protocol and source hashes are preserved under `initial_attempt_source/`, and final amended protocol/hash in `PROTOCOL.md` and `FROZEN_BEFORE_HOLDOUT.sha256`.

The final run logged 100/120 encoded scenes at 837.8 s and hit the predetermined 900 s hard timeout (process exit 124). Wall 900.115 s; user CPU 2,165.769 s; system CPU 162.745 s, under three-thread cap. The implementation saves full predictions only after all selected scenes finish; therefore **there are no completed held-out predictions, similarity scores, or performance statistics**, and the progress counts must not be interpreted as evaluated test accuracy. The final partial run's raw metadata says "running" because it was interrupted; the external timeout outcome is recorded in `VALIDATION.txt` and the original progress logs. No favorable subset was selected or measured.

Weights were accessible (bounded 16 MiB throughput test and verified complete download); the practical blocker was the 224px base model's per-scene CPU inference throughput under the declared cap, not lack of a real checkpoint. No paid endpoints, GPUs, Mac resources or model fine-tuning were used.

## Reproduce the adapter

Requirements: Linux x86-64, Python 3.12, at least several GB free disk for the 813 MB checkpoint and CPU PyTorch environment. The tested environment had 9.7 GiB RAM and 19 GiB free workspace disk before setup. Exact key versions: Python 3.12.16, PyTorch 2.7.1+cpu, Transformers 4.52.4, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0, safetensors 0.5.3, sentencepiece 0.2.0, protobuf 5.29.5. The model weights and virtualenv are intentionally not in this archive; use the official pinned download helper and compare digests.

Clone the public benchmark and check out its original frozen revision in a sibling directory:

```bash
git clone https://github.com/iiankitsingh/procedural-visual-grounding-pilot.git benchmark
git -C benchmark checkout ad00315c30374b00cf8252d1f24bff7e251e626f
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.7.1+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python download_model.py
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
BENCHMARK_ROOT=benchmark python -m unittest -v
python experiment.py --benchmark benchmark --model-dir model --output new-smoke --smoke --threads 3
python audit_smoke.py --benchmark benchmark --smoke new-smoke
```

The official safetensors and tokenizer/config hashes are captured in `model_provenance.json`. The downloader writes `model/manifest.json`. The actual loader uses local files only, `use_safetensors=True`, and `trust_remote_code=False`; it also checks model and benchmark provenance. The successful smoke required installing protobuf for the slow official tokenizer after one failed setup attempt; this dependency is included in requirements. No code/algorithm changes were made as a result of the smoke.

The full final held-out run command (which timed out in this environment) is:

```bash
timeout 900 python experiment.py --benchmark benchmark --model-dir model --output results --threads 3
```

Only if the metadata status is **completed** and the saved prediction files contain all 120 scenes should you run:

```bash
python audit_results.py --benchmark benchmark --output results
python make_report.py
```

Neither full result audit nor result chart generation was run here because the held-out results do not exist.

## Future research design

The proposed experimental decomposition is specified in `PROTOCOL.md`: region-point proposal recall, selected target-cell accuracy, point hits conditional on correct cell, and color/shape binding error counts. The benchmark has public annotations and structured references, uses fixed grid proposals, and shares the same target-agnostic image-derived candidate points across rankers. A future complete experiment would evaluate only synthetic color/shape grounding using frozen SigLIP features, not the behavior of a frontier VLM, 3D scene reasoning or an external benchmark such as Molmo/ProcTHOR/Objaverse. A valid future run needs a separately declared larger CPU time budget or a provenance-verified smaller CPU-suitable checkpoint; use checkpointed per-scene serialization and an independently fixed fully balanced selection for robust resumability. No need to reinterpret a one-scene smoke as research evidence.

Prepared with automated development assistance. Feasibility artifact only; no peer-review, benchmark superiority, novelty or public publication claimed.
