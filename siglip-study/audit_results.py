"""Independently recompute every saved rank, binding, point metric and aggregate."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image
import numpy as np

from experiment import METHODS, BINDINGS, cell_of, holdout, load_benchmark, binding


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12),(a,b)


def audit(root: Path, output: Path):
    benchmark = load_benchmark(root)
    metadata=json.loads((output/"metadata.json").read_text())
    assert metadata["status"]=="completed" and metadata["scenes"]==120
    split,prompt_rows=holdout(root)
    prompts={r["scene_id"]:r["prompt"] for r in prompt_rows}
    annotations={r["scene_id"]:r for r in map(json.loads,(root/"dataset"/split/"annotations.jsonl").read_text().splitlines())}
    candidates=defaultdict(list)
    predictions=read_csv(output/"predictions.csv")
    for row in read_csv(output/"candidates.csv"):
        candidates[row["scene_id"]].append(row)
    assert set(candidates)==set(prompts) and len(predictions)==120*len(METHODS)
    saved={(r["scene_id"],r["method"]):r for r in predictions}
    scores={(r["scene_id"],r["method"]):r for r in read_csv(output/"scores.csv")}
    assert len(saved)==len(scores)==120*len(METHODS)
    aggregate=defaultdict(list)
    for identifier,prompt in prompts.items():
        c=sorted(candidates[identifier],key=lambda r:int(r["cell"]))
        assert [int(row["cell"]) for row in c]==list(range(9))
        for row in c:
            x,y=int(row["x"]),int(row["y"])
            assert cell_of(x,y)==int(row["cell"])
            for field in ("siglip_joint_score","siglip_color_text_score","siglip_shape_text_score"):
                assert math.isfinite(float(row[field])) and abs(float(row[field]))<=1.000001
        a=annotations[identifier]
        assert a["scene_id"]==identifier and a["split"]=="test"
        with Image.open(root/"dataset"/split/a["visible_mask"]) as f:
            mask=np.asarray(f)>0
        tx,ty=a["target_point_xy"]
        objects={cell_of(*o["center"]):(o["color"],o["shape"]) for o in a["objects"]}
        target_cell=cell_of(*next(o for o in a["objects"] if o["role"]=="target")["center"])
        any_recall=int(any(mask[int(row["y"]),int(row["x"])] for row in c))
        target_point_hit=int(mask[int(c[target_cell]["y"]),int(c[target_cell]["x"])])
        ranks={method:int(np.argmax([float(row[field]) for row in c])) for method,field in
               (("siglip_joint","siglip_joint_score"),("siglip_color_text","siglip_color_text_score"),
                ("siglip_shape_text","siglip_shape_text_score"),("classical_matched","classical_score"),
                ("image_only_rank","area"))}
        ranks["text_only_rank"]=int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:8],"big")%9
        ranks["blind_center"]=-1
        for method,index in ranks.items():
            p=saved[identifier,method]
            r=scores[identifier,method]
            assert int(p["cell"])==index
            x,y=(63,63) if index<0 else (int(c[index]["x"]),int(c[index]["y"]))
            assert (int(p["x"]),int(p["y"]))==(x,y)==(int(r["x"]),int(r["y"]))
            hit=int(mask[y,x]); pixel=math.hypot(x-tx,y-ty)
            assert int(r["hit"])==hit and int(r["proposal_recall"])==any_recall
            assert int(r["target_cell"])==target_cell and int(r["target_cell_point_hit"])==target_point_hit
            close(r["pixel_error"],pixel); close(r["normalized_error"],pixel/math.hypot(127,127))
            if index>=0:
                assert int(r["correct_cell"])==int(index==target_cell)
                expected=binding((a["target_color"],a["target_shape"]),objects.get(index))
                assert r["binding"]==expected
            else:
                assert r["correct_cell"]=="" and r["binding"]=="not_applicable"
            aggregate["overall",method].append(r)
            aggregate[a["condition"],method].append(r)
    summary=read_csv(output/"summary.csv")
    assert len(summary)==6*len(METHODS)
    for s in summary:
        rows=aggregate[s["condition"],s["method"]]
        n=len(rows); hits=sum(int(r["hit"]) for r in rows)
        assert n==int(s["scenes"]) and hits==int(s["hits"])
        close(s["hit_rate"],hits/n)
        lo,hi=benchmark.wilson(hits,n)
        close(s["wilson95_low"],lo);close(s["wilson95_high"],hi)
        close(s["mean_normalized_error"],np.mean([float(r["normalized_error"]) for r in rows]))
        recall=sum(int(r["proposal_recall"]) for r in rows)
        assert recall==int(s["proposal_recalled"]);close(s["proposal_recall"],recall/n)
        assert int(s["target_cell_candidate_hit"])==sum(int(r["target_cell_point_hit"]) for r in rows)
        if s["method"]!="blind_center":
            correct=sum(int(r["correct_cell"]) for r in rows)
            assert correct==int(s["correct_cells"])
            close(s["target_cell_accuracy"],correct/n)
            correct_recalled=sum(int(r["correct_cell"]) and int(r["proposal_recall"]) for r in rows)
            hit_correct=sum(int(r["hit"]) and int(r["correct_cell"]) for r in rows)
            assert int(s["correct_cell_given_proposal_recall_n"])==correct_recalled
            assert int(s["point_hit_given_correct_cell_n"])==hit_correct
            if recall:close(s["correct_cell_given_proposal_recall"],correct_recalled/recall)
            if correct:close(s["point_hit_given_correct_cell"],hit_correct/correct)
            counts=Counter(r["binding"] for r in rows)
            assert sum(counts.values())==n
            assert all(int(s[f"binding_{k}"])==counts[k] for k in BINDINGS)
    print(f"Audit passed: {len(candidates)} scenes × 9 crops, {len(predictions)} predictions, every point/binding and {len(summary)} summary rows.")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--benchmark",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("results"))
    a=p.parse_args()
    audit(a.benchmark,a.output)


if __name__=="__main__":
    main()
