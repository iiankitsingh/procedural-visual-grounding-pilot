# Contributing

This is a reproducible synthetic research pilot, not a hidden dataset, learned-model leaderboard or peer-reviewed result. Contributions that help other people independently run and test the benchmark are welcome. Please be explicit about automated coding assistance and do not claim an independent evaluation when reusing reference predictions or public annotations.

## Add an external baseline

Read [EVALUATION.md](EVALUATION.md) for the prediction-only CSV/JSONL schema and standalone scorer. Work from a separate branch/checkout, use the development split for exploratory changes, and document your procedure before evaluating test. Provide the complete prediction file, methods and version information, exact commands, per-condition/class results and limitations. Include negative results, coordinate handling, and disclosure of any annotation or existing result access during prediction.

The published dataset, original protocol, baseline source and original results are a frozen experiment. Do not overwrite or regenerate these files in a contribution. A materially changed protocol should use a separate, versioned dataset/results location. Store external runs in a new directory outside the original `dataset/` and `results/` paths.

## Review checklist

- Explain the concrete problem and preserve the benchmark's visible-mask scoring definitions.
- Add a focused regression test for new behavior or a previously failing case.
- Reproduce the original frozen reference with the standalone scorer (not a new benchmark claim).
- Run `python -m unittest -v`, `python audit.py`, `python verify_frozen_artifacts.py`, and `sha256sum -c FROZEN_BEFORE_TEST.sha256` (or `shasum -a 256 -c FROZEN_BEFORE_TEST.sha256` on macOS). The original `SHA256SUMS` is historical: its README entry refers to the exact initial commit, not today's living project index. The read-only verifier checks that original manifest and original README Git object, plus every other listed file in the current checkout. If the original object is missing in a shallow clone, fetch only it using `git fetch --depth=1 origin ad00315c30374b00cf8252d1f24bff7e251e626f` (do not regenerate the historical manifest).
- For focused confidence-calibration checks, run `cd confidence-calibration-audit` and `sha256sum -c SHA256SUMS`, `sha256sum -c ARCHIVE_ANGLE_REPLAY.sha256` (or the equivalent `shasum -a 256 -c`), and `python -m unittest -v`. These checks do not execute a full extension replay or model inference.
- Keep unrelated files unchanged and omit credentials, private prompts, cached environments and personal data.
- Disclose relevant automated assistance and which tests actually ran.

The original artifact and report are not altered by the external scorer. New test coverage should not require regenerating all benchmark imagery for routine changes.
