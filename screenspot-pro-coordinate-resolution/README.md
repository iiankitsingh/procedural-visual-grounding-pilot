# ScreenSpot-Pro: coordinate quantization and target reachability

Geometry-only reproducibility extension of the [OSWorld-G coordinate audit](../osworld-g-coordinate-resolution/), using a second real benchmark. This is **not** a measured model accuracy, a leaderboard result, or a claim of novelty.

## Question and fixed method

Can a normalized integer-coordinate output even represent the annotated click target? Does the target tolerate a one-coordinate error around its rounded center? The fixed pre-analysis protocol is in [PROTOCOL.md](PROTOCOL.md). We use every pinned ScreenSpot-Pro annotation JSON file, explicitly exclude malformed/out-of-image rectangles from the primary denominator, and do not download or redistribute screenshots or instruction text. An out-of-bounds record is examined separately by clipping to visible image boundaries.

Coordinates are integer pairs in the inclusive grid [0,S]²; a pixel rectangle is transformed by S/W and S/H. Exact rational bounds determine whether any integer grid point is inside. The center uses round-half-up. Robustness is the stronger condition that every offset in {-1,0,1}² about the rounded center remains inside both the rectangle and grid. Open rectangle bounds provide a sensitivity check; this does not assert that any particular benchmark implementation uses that convention.

## Results

26 source files, 1,581 unique annotations, 1,580 in-bounds rectangles. Counts below are divided by 1,580; the last column is *all nine* offsets valid, not average offset accuracy.

| Grid scale S | At least one point (inclusive) | Strict-interior reachability | Robust rounded center |
|---:|---:|---:|---:|
| 10 | 86 (5.44%) | 72 | 0 |
| 20 | 298 (18.86%) | 261 | 0 |
| 50 | 909 (57.53%) | 884 | 5 |
| 100 | 1,432 (90.63%) | 1,417 | 86 (5.44%) |
| 200 | 1,571 (99.43%) | 1,568 | 751 (47.53%) |
| 500 | 1,580 (100%) | 1,580 | 1,511 (95.63%) |
| 1,000 | 1,580 (100%) | 1,580 | 1,580 (100%) |

At S=100, 116 of 603 icon targets are unrepresentable (19.24%), versus 32 of 977 text targets (3.28%). At S=200, robust center coverage is 102/603 icons (16.92%) versus 649/977 text (66.43%). These are descriptive corpus contrasts; they do not establish that target category causes model errors. All rounded-center reachability counts equal the inclusive existence counts on this corpus; that need not hold for arbitrary nonrectangular regions.

One annotation (inventor_windows_60) extends one pixel above the image. Excluding it follows the frozen protocol. Including its visible clipped region changes the denominator to 1,581; it is unreachable at S=100 and reachable but not robust at S=500, and robust at S=1,000. See [audit.json](results/audit.json). All 11,060 valid rectangle/scale cases agreed with the separately implemented floating-point predicates across the five outcomes.

On the previous OSWorld-G audit, the S=1000 grid likewise represented every positive annotated target, while coarser grids missed some. OSWorld-G includes polygons and refusal examples; its prior neighbor-hit measure reports individual hits rather than the all-nine criterion used here. These different datasets and robustness definitions should not be pooled. Both audits support checking coordinate format before interpreting model error on small targets.

## Reproduce

Python 3.10+ standard library, no model, GPU or paid service.

    python3 audit.py --data /tmp/screenspot-pro-annotations --output /tmp/screenspot-pro-results --download
    python3 -m unittest -v
    diff -r results /tmp/screenspot-pro-results

The download option fetches and checks the 26 annotation files against [source-manifest.json](source-manifest.json). If already fetched, omit --download. Outputs are deterministic; source bytes are not redistributed. Six tests include 1,200 randomly generated valid rectangles checked against an independent integer cross-product enumeration oracle. Two executions produced byte-identical CSV and JSON.

## Source and limitations

- ScreenSpot-Pro: GUI Grounding for Professional High-Resolution Computer Use, Li et al., [paper](https://arxiv.org/abs/2504.07981), [project](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding).
- [Pinned official dataset](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa), dataset card declares MIT. Original dataset rights remain with its authors; this extension does not relicense it.
- This analysis covers representability under defined geometry conventions, not prompt adherence, perception, rounding in actual screen drivers, action success, real model accuracy, or statistical inference to an external population. High coordinate precision is necessary for some targets but not sufficient for grounding. Existing repository licensing applies to this extension; no new third-party license grant.
