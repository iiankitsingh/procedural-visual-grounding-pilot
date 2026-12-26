"""Procedural 2D visual pointing scenes and fixed image-only baselines."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw
import scipy
from scipy import ndimage

SEED = 20261226
SIZE = 128
COLORS = {
    "red": (220, 48, 48), "blue": (42, 91, 220), "green": (44, 172, 64),
    "yellow": (224, 194, 37), "purple": (153, 60, 197), "cyan": (35, 182, 193),
}
SHAPES = ("circle", "square", "triangle")
CONDITIONS = {
    "clean_sparse": (1, 3, False, False),
    "clean_clutter": (2, 7, False, False),
    "shifted_clutter": (3, 7, True, False),
    "occluded_clutter": (4, 7, False, True),
    "shifted_occluded_clutter": (5, 7, True, True),
}
SPLITS = {
    "dev": (1, 3, ("clean_sparse", "clean_clutter")),
    "test": (2, 5, tuple(CONDITIONS)),
}
METHODS = ("blind_center", "color_only", "color_shape")
COMBOS = tuple((color, shape) for color in COLORS for shape in SHAPES)
PROMPT_RE = re.compile(r"Point to the (" + "|".join(COLORS) + r") (" + "|".join(SHAPES) + r")\.")
BASELINE_CONFIG = {"chroma_threshold": 0.22, "color_distance_threshold": 0.18,
                   "minimum_component_pixels": 25, "template_size": 32,
                   "connectivity": 8}


def shape_mask(shape: str, x: float, y: float, radius: float, angle: float = 0,
               size: int = SIZE) -> np.ndarray:
    image = Image.new("1", (size, size))
    draw = ImageDraw.Draw(image)
    if shape == "circle":
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=1)
    elif shape in ("square", "triangle"):
        angles = np.arange(4) * math.pi/2 + math.pi/4 if shape == "square" else np.arange(3)*2*math.pi/3-math.pi/2
        # Equal circumradius; square's pristine outline is axis-aligned.
        angles += angle
        vertices = [(int(round(x+radius*math.cos(a))), int(round(y+radius*math.sin(a)))) for a in angles]
        draw.polygon(vertices, fill=1)
    else:
        raise ValueError("unknown shape")
    return np.array(image, dtype=bool)


def nearest_centroid(mask: np.ndarray) -> tuple[int, int]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("mask has no visible pixels")
    distances = (xs - xs.mean())**2 + (ys - ys.mean())**2
    i = int(np.argmin(distances))
    return int(xs[i]), int(ys[i])


def occlusion_mask(target: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ys, xs = np.where(target)
    left = bool(rng.integers(0, 2))
    desired = rng.uniform(.25, .40)
    candidates = []
    for threshold in range(int(xs.min()), int(xs.max()) + 1):
        covered = xs <= threshold if left else xs >= threshold
        fraction = float(covered.mean())
        if .21 <= fraction <= .44:
            candidates.append((abs(fraction - desired), threshold))
    if not candidates:
        raise ValueError("cannot partially occlude target")
    threshold = min(candidates)[1]
    occluder = np.zeros_like(target)
    xstart = max(0, int(xs.min()) - 2) if left else threshold
    xend = threshold + 1 if left else min(SIZE, int(xs.max()) + 3)
    occluder[max(0, int(ys.min())-2):min(SIZE, int(ys.max())+3), xstart:xend] = True
    return occluder


def make_scene(split: str, condition: str, combo_i: int, replicate: int,
               seed: int = SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    split_code, repetitions, conditions = SPLITS[split]
    if condition not in conditions or not 0 <= combo_i < len(COMBOS) or not 0 <= replicate < repetitions:
        raise ValueError("invalid split, condition, combination or replicate")
    cond_code, distractors, shifted, occluded = CONDITIONS[condition]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [seed, split_code, cond_code, combo_i, replicate])))
    color, shape = COMBOS[combo_i]
    hard_color = (color, str(rng.choice([s for s in SHAPES if s != shape])))
    hard_shape = (str(rng.choice([c for c in COLORS if c != color])), shape)
    selected = [(color, shape), hard_color, hard_shape]
    candidates = [c for c in COMBOS if c not in selected]
    for i in rng.choice(len(candidates), size=distractors - 2, replace=False):
        selected.append(candidates[int(i)])
    grid = [(x, y) for y in (22, 64, 106) for x in (22, 64, 106)]
    cells = rng.choice(len(grid), size=len(selected), replace=False)
    background = int(rng.integers(205, 241))
    image = np.full((SIZE, SIZE, 3), background, dtype=np.float64)
    previous = np.zeros((SIZE, SIZE), dtype=bool)
    target = None
    objects = []
    for i, ((c, s), cell) in enumerate(zip(selected, cells)):
        gx, gy = grid[int(cell)]
        x, y = gx + int(rng.integers(-4, 5)), gy + int(rng.integers(-4, 5))
        radius = int(rng.integers(11, 15))
        angle = float(rng.uniform(-math.pi/4, math.pi/4)) if shifted and s != "circle" else 0.
        mask = shape_mask(s, x, y, radius, angle)
        if np.any(mask & previous):
            raise RuntimeError("unexpected overlap")
        previous |= mask
        image[mask] = COLORS[c]
        if i == 0:
            target = mask.copy()
        objects.append({"color": c, "shape": s, "center": [x, y],
                        "radius": radius, "angle_rad": angle, "role": "target" if i == 0 else "distractor"})
    assert target is not None
    visible = target.copy()
    if occluded:
        occ = occlusion_mask(target, rng)
        # Never let the neutral occluder alter a distractor.
        if np.any(occ & (previous & ~target)):
            raise RuntimeError("occluder unexpectedly overlaps another object")
        visible &= ~occ
        image[occ] = 120
    if shifted:
        gains = rng.uniform(.70, 1.25, size=3)
        light = float(rng.uniform(.75, 1.10))
        wash = float(rng.uniform(.02, .14))
        image = light * ((1-wash)*image + wash*172) * gains
        image += rng.normal(0, 9.0, image.shape)
    image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    fraction = float(visible.sum()/target.sum())
    if occluded and not .56 <= fraction <= .79:
        raise RuntimeError("target fraction outside protocol")
    identifier = f"{split}-{cond_code:02d}-{combo_i:02d}-{replicate:02d}"
    prompt = {"scene_id": identifier, "image": f"images/{identifier}.png",
              "prompt": f"Point to the {color} {shape}."}
    label = {"scene_id": identifier, "split": split, "condition": condition,
             "target_color": color, "target_shape": shape, "distractors": distractors,
             "full_mask": f"full_masks/{identifier}.png",
             "visible_mask": f"visible_masks/{identifier}.png",
             "full_area": int(target.sum()), "visible_area": int(visible.sum()),
             "visible_fraction": fraction, "target_point_xy": list(nearest_centroid(visible)),
             "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
             "objects": objects}
    return image, target, visible, prompt, label


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def generate(output: Path, split: str) -> None:
    target_dir = output / split
    for directory in ("images", "full_masks", "visible_masks"):
        (target_dir / directory).mkdir(parents=True, exist_ok=True)
    _, reps, conditions = SPLITS[split]
    prompts, labels = [], []
    for condition in conditions:
        for combo_i in range(len(COMBOS)):
            for replicate in range(reps):
                image, full, visible, prompt, label = make_scene(split, condition, combo_i, replicate)
                Image.fromarray(image).save(target_dir / prompt["image"])
                Image.fromarray(full.astype(np.uint8)*255).save(target_dir / label["full_mask"])
                Image.fromarray(visible.astype(np.uint8)*255).save(target_dir / label["visible_mask"])
                prompts.append(prompt)
                labels.append(label)
    write_jsonl(target_dir / "prompts.jsonl", prompts)
    write_jsonl(target_dir / "annotations.jsonl", labels)


def normalized_mask(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask)
    cropped = mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
    dim = BASELINE_CONFIG["template_size"]
    return np.array(Image.fromarray(cropped.astype(np.uint8)*255).resize((dim, dim), Image.Resampling.NEAREST)) > 0


TEMPLATES = {s: normalized_mask(shape_mask(s, 64, 64, 13)) for s in SHAPES}


def intersection_over_union(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a & b)/np.sum(a | b))


def parse_prompt(prompt: str) -> tuple[str, str]:
    match = PROMPT_RE.fullmatch(prompt)
    if not match:
        raise ValueError("unsupported prompt")
    return match.group(1), match.group(2)


def color_components(image: np.ndarray, color: str) -> list[np.ndarray]:
    # Use chromaticity, not absolute brightness, for color classification.
    values = image.astype(np.float64)
    palette = np.array(list(COLORS.values()), dtype=np.float64)
    palette /= palette.sum(axis=1, keepdims=True)
    chroma = (values.max(axis=2) - values.min(axis=2)) / np.maximum(values.max(axis=2), 1)
    chromaticity = values / np.maximum(values.sum(axis=2, keepdims=True), 1)
    distances = np.linalg.norm(chromaticity[:, :, None, :] - palette[None, None, :, :], axis=3)
    i = tuple(COLORS).index(color)
    mask = ((distances.argmin(axis=2) == i)
            & (distances[:, :, i] < BASELINE_CONFIG["color_distance_threshold"])
            & (chroma > BASELINE_CONFIG["chroma_threshold"]))
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(labels.ravel())
    return [labels == index for index in range(1, count+1)
            if sizes[index] >= BASELINE_CONFIG["minimum_component_pixels"]]


def predict(image: np.ndarray, prompt: str, method: str) -> tuple[tuple[int, int], bool]:
    """Predict from RGB and prompt only; never accepts annotation or scene ID."""
    if image.shape != (SIZE, SIZE, 3):
        raise ValueError("unexpected image dimensions")
    color, shape = parse_prompt(prompt)
    center = ((SIZE-1)//2, (SIZE-1)//2)
    if method == "blind_center":
        return center, False
    if method not in ("color_only", "color_shape"):
        raise ValueError("unknown method")
    components = color_components(image, color)
    if not components:
        return center, True
    if method == "color_only":
        selected = max(components, key=lambda mask: int(mask.sum()))
    else:
        selected = max(components, key=lambda mask: (
            intersection_over_union(normalized_mask(mask), TEMPLATES[shape]), int(mask.sum())))
    return nearest_centroid(selected), False


def point_metrics(point: tuple[int, int], truth: tuple[int, int],
                  visible: np.ndarray) -> tuple[int, float, float]:
    x, y = point
    if not 0 <= x < SIZE or not 0 <= y < SIZE:
        raise ValueError("prediction outside image")
    distance = float(math.hypot(x-truth[0], y-truth[1]))
    return int(visible[y, x]), distance, distance / math.hypot(SIZE-1, SIZE-1)


def wilson(hits: int, total: int) -> tuple[float, float]:
    p = hits/total
    z = 1.959963984540054
    center = (p + z*z/(2*total))/(1 + z*z/total)
    half = z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))/(1+z*z/total)
    return max(0., center-half), min(1., center+half)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(dataset: Path, result_dir: Path, split: str) -> None:
    split_dir = dataset / split
    result_dir.mkdir(parents=True, exist_ok=True)
    prompts = read_jsonl(split_dir / "prompts.jsonl")
    # Complete all predictions before reading annotations.
    predictions = []
    for prompt in prompts:
        image = np.asarray(Image.open(split_dir / prompt["image"]).convert("RGB"))
        for method in METHODS:
            point, fallback = predict(image, prompt["prompt"], method)
            predictions.append({"scene_id": prompt["scene_id"], "method": method,
                                "pred_x": point[0], "pred_y": point[1], "fallback": int(fallback)})
    write_csv(result_dir / f"{split}_predictions.csv", predictions)
    annotations = {row["scene_id"]: row for row in read_jsonl(split_dir / "annotations.jsonl")}
    records = []
    mask_cache = {}
    for prediction in predictions:
        label = annotations[prediction["scene_id"]]
        if label["scene_id"] not in mask_cache:
            mask_cache[label["scene_id"]] = np.asarray(Image.open(split_dir / label["visible_mask"])) > 0
        hit, pixels, normalized = point_metrics((prediction["pred_x"], prediction["pred_y"]),
                                               tuple(label["target_point_xy"]), mask_cache[label["scene_id"]])
        records.append({**prediction, "split": split, "condition": label["condition"],
                        "target_color": label["target_color"], "target_shape": label["target_shape"],
                        "visible_fraction": label["visible_fraction"], "hit": hit,
                        "pixel_error": pixels, "normalized_error": normalized})
    write_csv(result_dir / f"{split}_scores.csv", records)
    summary = []
    for condition in ("overall", *SPLITS[split][2]):
        for method in METHODS:
            rows = [r for r in records if r["method"] == method and (condition == "overall" or r["condition"] == condition)]
            hits, total = sum(r["hit"] for r in rows), len(rows)
            low, high = wilson(hits, total)
            summary.append({"split": split, "condition": condition, "method": method,
                            "scenes": total, "hits": hits, "hit_rate": hits/total,
                            "wilson95_low": low, "wilson95_high": high,
                            "mean_normalized_error": float(np.mean([r["normalized_error"] for r in rows])),
                            "median_normalized_error": float(np.median([r["normalized_error"] for r in rows])),
                            "fallbacks": sum(r["fallback"] for r in rows),
                            "median_visible_fraction": float(np.median([r["visible_fraction"] for r in rows]))})
    write_csv(result_dir / f"{split}_summary.csv", summary)
    metadata = {"master_seed": SEED, "generator": "PCG64 SeedSequence([seed, split_id, condition_id, combo_id, replicate])",
                "size": SIZE, "colors": COLORS, "shapes": SHAPES, "conditions": CONDITIONS, "splits": SPLITS,
                "baselines": BASELINE_CONFIG, "methods": METHODS, "numpy": np.__version__,
                "scipy": scipy.__version__, "pillow": PIL.__version__, "python": platform.python_version(),
                "platform": platform.system(), "machine": platform.machine()}
    (result_dir / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "evaluate"))
    parser.add_argument("--split", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    for split in SPLITS if args.split == "all" else (args.split,):
        if args.action == "generate":
            generate(args.dataset, split)
        else:
            evaluate(args.dataset, args.results, split)


if __name__ == "__main__":
    main()
