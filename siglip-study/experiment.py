"""Zero-shot SigLIP crop ranking on a frozen, openly annotated synthetic benchmark."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
from PIL import Image
from scipy import ndimage

BENCHMARK_SHA = "ad00315c30374b00cf8252d1f24bff7e251e626f"
MANIFEST_SHA = "b72da3bbc3323cd43c0224329a12138c50a77e5771b6420659b1f5609f4af623"
GROUNDING_SHA = "05ec4ef01632cf95dd815ad30c84069898ca9851a0dc18b9bce61537bcdd0838"
MODEL_ID = "google/siglip-base-patch16-224"
MODEL_REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
MODEL_SHA = "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8"
SIZE = 128
BOUNDARIES = (0, 43, 85, 128)
METHODS = ("siglip_joint", "siglip_color_text", "siglip_shape_text", "classical_matched",
           "image_only_rank", "text_only_rank", "blind_center")
BINDINGS = ("correct", "color_only_correct", "shape_only_correct", "neither_correct", "empty")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024*1024):
            h.update(chunk)
    return h.hexdigest()


def load_benchmark(root: Path):
    """Verify exact frozen benchmark artifact before importing its local metrics."""
    if sha256(root/"SHA256SUMS") != MANIFEST_SHA:
        raise ValueError("benchmark v1 manifest digest mismatch")
    for line in (root/"SHA256SUMS").read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        path = (root/relative).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path) != digest:
            raise ValueError(f"benchmark integrity failure: {relative}")
    if sha256(root/"grounding.py") != GROUNDING_SHA:
        raise ValueError("benchmark source digest mismatch")
    spec = importlib.util.spec_from_file_location("frozen_grounding", root/"grounding.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def holdout(root: Path, smoke: bool = False) -> tuple[str, list[dict]]:
    split = "dev" if smoke else "test"
    rows = read_jsonl(root/"dataset"/split/"prompts.jsonl")
    if smoke:
        return split, rows[:1]
    extra = {c*3 + c%3 for c in range(6)}
    selected = [r for r in rows if r["scene_id"].split("-")[-1] == "00"
                or (r["scene_id"].split("-")[-1] == "01"
                    and int(r["scene_id"].split("-")[-2]) in extra)]
    if len(selected) != 120 or len({r["scene_id"] for r in selected}) != 120:
        raise ValueError("runtime-amended holdout should contain exactly 120 unique IDs")
    return split, selected


def prompt_texts(prompt: str, benchmark) -> tuple[str, str, str]:
    color, shape = benchmark.parse_prompt(prompt)
    return f"a {color} {shape}", f"a {color} shape", f"a {shape}"


def cell_bounds(index: int) -> tuple[int, int, int, int]:
    if not 0 <= index < 9:
        raise ValueError("invalid cell index")
    row, col = divmod(index, 3)
    return BOUNDARIES[col], BOUNDARIES[row], BOUNDARIES[col+1], BOUNDARIES[row+1]


def cell_of(x: int, y: int) -> int:
    if not 0 <= x < SIZE or not 0 <= y < SIZE:
        raise ValueError("coordinate outside image")
    return (int(np.searchsorted(BOUNDARIES, y, side="right"))-1)*3 + int(np.searchsorted(BOUNDARIES, x, side="right"))-1


def propose(image: np.ndarray, benchmark) -> tuple[list[Image.Image], list[dict]]:
    """Generate image-only crops and component points; no prompt or labels accepted."""
    if image.shape != (SIZE, SIZE, 3):
        raise ValueError("unexpected image shape")
    values = image.astype(np.float64)
    palette = np.array(list(benchmark.COLORS.values()), dtype=np.float64)
    palette /= palette.sum(axis=1, keepdims=True)
    chroma = (values.max(axis=2)-values.min(axis=2))/np.maximum(values.max(axis=2), 1)
    chromaticity = values/np.maximum(values.sum(axis=2, keepdims=True), 1)
    d = np.linalg.norm(chromaticity[:, :, None, :] - palette[None, None, :, :], axis=3)
    nearest = d.argmin(axis=2)
    foreground = ((d.min(axis=2) < benchmark.BASELINE_CONFIG["color_distance_threshold"])
                  & (chroma > benchmark.BASELINE_CONFIG["chroma_threshold"]))
    crops, candidates = [], []
    for i in range(9):
        x0, y0, x1, y1 = cell_bounds(i)
        crops.append(Image.fromarray(image[y0:y1, x0:x1]))
        best = None
        for c, color in enumerate(benchmark.COLORS):
            mask = ((nearest[y0:y1, x0:x1] == c) & foreground[y0:y1, x0:x1])
            cc, count = ndimage.label(mask, structure=np.ones((3,3), dtype=int))
            sizes = np.bincount(cc.ravel())
            for index in range(1, count+1):
                area = int(sizes[index])
                if area >= benchmark.BASELINE_CONFIG["minimum_component_pixels"] and (best is None or area > best[0]):
                    best = area, color, cc == index
        if best is None:
            point = ((x0+x1-1)//2, (y0+y1-1)//2)
            candidate = {"cell": i, "x": point[0], "y": point[1], "area": 0, "estimated_color": "",
                         **{f"iou_{shape}": 0.0 for shape in benchmark.SHAPES}}
        else:
            area, color, mask = best
            px, py = benchmark.nearest_centroid(mask)
            normalized = benchmark.normalized_mask(mask)
            candidate = {"cell": i, "x": x0+px, "y": y0+py, "area": area, "estimated_color": color,
                         **{f"iou_{shape}": benchmark.intersection_over_union(normalized, benchmark.TEMPLATES[shape])
                            for shape in benchmark.SHAPES}}
        candidates.append(candidate)
    return crops, candidates


def classical_scores(candidates: list[dict], color: str, shape: str) -> list[float]:
    return [-2. if c["area"] == 0 else float(c[f"iou_{shape}"]) + (0. if c["estimated_color"] == color else -1.)
            for c in candidates]


def ranking_controls(candidates: list[dict], prompt: str, benchmark) -> dict[str, int]:
    color, shape = benchmark.parse_prompt(prompt)
    return {"classical_matched": int(np.argmax(classical_scores(candidates, color, shape))),
            "image_only_rank": int(np.argmax([c["area"] for c in candidates])),
            "text_only_rank": int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:8], "big")%9}


class Encoder:
    def __init__(self, model_dir: Path, benchmark, threads: int):
        import torch
        from transformers import AutoProcessor, SiglipModel
        if sha256(model_dir/"model.safetensors") != MODEL_SHA:
            raise ValueError("official model SHA256 mismatch")
        provenance = json.loads((model_dir/"manifest.json").read_text())
        if provenance["model_id"] != MODEL_ID or provenance["revision"] != MODEL_REVISION:
            raise ValueError("model provenance mismatch")
        for name, record in provenance["files"].items():
            if sha256(model_dir/name) != record["sha256"]:
                raise ValueError(f"model file changed: {name}")
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        self.torch = torch
        self.model = SiglipModel.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False,
            use_safetensors=True).eval().to("cpu")
        self.processor = AutoProcessor.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False, use_fast=False)
        texts = [f"a {c} {s}" for c in benchmark.COLORS for s in benchmark.SHAPES]
        texts += [f"a {c} shape" for c in benchmark.COLORS] + [f"a {s}" for s in benchmark.SHAPES]
        inputs = self.processor(text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        with torch.inference_mode():
            features = self.model.get_text_features(**inputs)
            features = torch.nn.functional.normalize(features, dim=-1)
        self.text = dict(zip(texts, features))
        self.parameters = sum(p.numel() for p in self.model.parameters())

    def similarities(self, crops: list[Image.Image], prompts: tuple[str, str, str]) -> np.ndarray:
        t = self.torch
        inputs = self.processor(images=crops, return_tensors="pt")
        with t.inference_mode():
            feats = self.model.get_image_features(**inputs)
            feats = t.nn.functional.normalize(feats, dim=-1)
            text = t.stack([self.text[p] for p in prompts])
            scores = (feats @ text.T).cpu().numpy()
        if scores.shape != (9, 3) or not np.isfinite(scores).all():
            raise RuntimeError("invalid model similarity output")
        return scores


def binding(combo: tuple[str,str], selected_combo: tuple[str,str] | None) -> str:
    if selected_combo is None:
        return "empty"
    color, shape = combo
    c, s = selected_combo
    if (c,s) == combo:
        return "correct"
    if c == color:
        return "color_only_correct"
    if s == shape:
        return "shape_only_correct"
    return "neither_correct"


def score_saved(root: Path, split: str, predictions: list[dict], candidates: list[dict],
                benchmark, output: Path) -> None:
    """Ground-truth access starts here, after predictions are fully persisted."""
    directory = root/"dataset"/split
    labels = {r["scene_id"]: r for r in read_jsonl(directory/"annotations.jsonl")}
    candidate_groups = {}
    for row in candidates:
        candidate_groups.setdefault(row["scene_id"], []).append(row)
    masks = {}
    scores = []
    for p in predictions:
        a = labels[p["scene_id"]]
        if p["scene_id"] not in masks:
            with Image.open(directory/a["visible_mask"]) as mask:
                masks[p["scene_id"]] = np.asarray(mask) > 0
        visible = masks[p["scene_id"]]
        truth = tuple(a["target_point_xy"])
        hit, pixels, normalized = benchmark.point_metrics((p["x"], p["y"]), truth, visible)
        objects = {cell_of(*o["center"]): (o["color"], o["shape"]) for o in a["objects"]}
        combo = (a["target_color"], a["target_shape"])
        target_obj = next(o for o in a["objects"] if o["role"] == "target")
        target_cell = cell_of(*target_obj["center"])
        all_points = candidate_groups[p["scene_id"]]
        recall = int(any(visible[c["y"],c["x"]] for c in all_points))
        target_candidate = next(c for c in all_points if c["cell"] == target_cell)
        target_point_hit = int(visible[target_candidate["y"],target_candidate["x"]])
        chosen = p["cell"]
        scores.append({**p, "split":split,"condition":a["condition"],"target_color":combo[0],
                       "target_shape":combo[1],"visible_fraction":a["visible_fraction"],"hit":hit,
                       "pixel_error":pixels,"normalized_error":normalized,"proposal_recall":recall,
                       "target_cell":target_cell,"target_cell_point_hit":target_point_hit,
                       "correct_cell":int(chosen==target_cell) if chosen>=0 else "",
                       "binding":binding(combo, objects.get(chosen)) if chosen>=0 else "not_applicable"})
    write_csv(output/"scores.csv", scores)
    summary = []
    for condition in ("overall", *benchmark.SPLITS[split][2]):
        for method in METHODS:
            rows = [r for r in scores if r["method"]==method and (condition=="overall" or r["condition"]==condition)]
            if not rows:
                continue
            n, hits = len(rows), sum(r["hit"] for r in rows)
            lo, hi = benchmark.wilson(hits,n)
            ranked = method!="blind_center"
            proposal_n = sum(r["proposal_recall"] for r in rows)
            correct_n = sum(r["correct_cell"] for r in rows) if ranked else 0
            correct_recall_n = sum(r["correct_cell"] and r["proposal_recall"] for r in rows) if ranked else 0
            hit_correct_n = sum(r["hit"] and r["correct_cell"] for r in rows) if ranked else 0
            summary.append({"condition":condition,"method":method,"scenes":n,"hits":hits,"hit_rate":hits/n,
                            "wilson95_low":lo,"wilson95_high":hi,
                            "mean_normalized_error":float(np.mean([r["normalized_error"] for r in rows])),
                            "proposal_recalled":proposal_n,"proposal_recall":proposal_n/n,
                            "target_cell_candidate_hit":sum(r["target_cell_point_hit"] for r in rows),
                            "correct_cells":correct_n if ranked else "",
                            "target_cell_accuracy":correct_n/n if ranked else "",
                            "correct_cell_given_proposal_recall_n":correct_recall_n if ranked else "",
                            "correct_cell_given_proposal_recall":correct_recall_n/proposal_n if ranked and proposal_n else "",
                            "point_hit_given_correct_cell_n":hit_correct_n if ranked else "",
                            "point_hit_given_correct_cell":hit_correct_n/correct_n if ranked and correct_n else "",
                            **{f"binding_{key}":sum(r["binding"]==key for r in rows) if ranked else "" for key in BINDINGS}})
    write_csv(output/"summary.csv",summary)


def run(root: Path, model_dir: Path, output: Path, smoke: bool, threads: int) -> None:
    if not 1 <= threads <= 3:
        raise ValueError("CPU thread cap must be 1–3")
    if output.exists() or output.resolve().is_relative_to(root.resolve()):
        raise ValueError("choose a new output directory outside the frozen benchmark")
    benchmark = load_benchmark(root)
    split, prompts = holdout(root, smoke)
    output.mkdir(parents=True)
    metadata = {"status":"running","model_id":MODEL_ID,"model_revision":MODEL_REVISION,"model_safetensors_sha256":MODEL_SHA,
                "benchmark_original_commit":BENCHMARK_SHA,"benchmark_manifest_sha256":MANIFEST_SHA,
                "split":split,"scenes":len(prompts),"cpu_threads":threads,"platform":platform.system(),
                "machine":platform.machine(),"python":platform.python_version(),"numpy":np.__version__}
    (output/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    started = time.perf_counter()
    encoder = Encoder(model_dir,benchmark,threads)
    predictions,candidates = [],[]
    for count, prompt in enumerate(prompts,1):
        identifier = prompt["scene_id"]
        with Image.open(root/"dataset"/split/prompt["image"]) as f:
            image = np.asarray(f.convert("RGB"))
        crops, proposal = propose(image,benchmark)
        texts = prompt_texts(prompt["prompt"],benchmark)
        similarities = encoder.similarities(crops,texts)
        ranks = ranking_controls(proposal,prompt["prompt"],benchmark)
        ranks.update({"siglip_joint":int(np.argmax(similarities[:,0])),
                      "siglip_color_text":int(np.argmax(similarities[:,1])),
                      "siglip_shape_text":int(np.argmax(similarities[:,2]))})
        color,shape = benchmark.parse_prompt(prompt["prompt"])
        cls_scores = classical_scores(proposal,color,shape)
        for i,candidate in enumerate(proposal):
            candidates.append({"scene_id":identifier,**candidate,"siglip_joint_score":float(similarities[i,0]),
                               "siglip_color_text_score":float(similarities[i,1]),
                               "siglip_shape_text_score":float(similarities[i,2]),
                               "classical_score":cls_scores[i]})
        for method in METHODS:
            chosen = ranks.get(method,-1)
            point = (63,63) if chosen<0 else (proposal[chosen]["x"],proposal[chosen]["y"])
            predictions.append({"scene_id":identifier,"method":method,"cell":chosen,"x":point[0],"y":point[1]})
        if count==1 or count%10==0:
            print(f"encoded {count}/{len(prompts)} scenes, {time.perf_counter()-started:.1f}s",flush=True)
    write_csv(output/"predictions.csv",predictions)
    write_csv(output/"candidates.csv",candidates)
    score_saved(root,split,predictions,candidates,benchmark,output)
    import torch, transformers, scipy, PIL
    metadata.update(status="completed",model_parameters=encoder.parameters,torch=torch.__version__,
                    transformers=transformers.__version__,scipy=scipy.__version__,pillow=PIL.__version__,
                    elapsed_seconds=time.perf_counter()-started,
                    prompt_sha256=sha256(root/"dataset"/split/"prompts.jsonl"))
    (output/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print("completed",len(prompts),"scenes",flush=True)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",type=Path,required=True)
    parser.add_argument("--model-dir",type=Path,default=Path("model"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    run(args.benchmark,args.model_dir,args.output,args.smoke,args.threads)


if __name__=="__main__":
    main()
