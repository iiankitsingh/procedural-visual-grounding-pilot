"""Verify the one genuine development smoke without invoking the model again."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from PIL import Image
import numpy as np

from experiment import load_benchmark,cell_of


def read(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--benchmark",type=Path,required=True)
    p.add_argument("--smoke",type=Path,default=Path("smoke2"))
    a=p.parse_args()
    benchmark=load_benchmark(a.benchmark)
    metadata=json.loads((a.smoke/"metadata.json").read_text())
    assert metadata["status"]=="completed" and metadata["split"]=="dev" and metadata["scenes"]==1
    candidates=sorted(read(a.smoke/"candidates.csv"),key=lambda row:int(row["cell"]))
    predictions={r["method"]:r for r in read(a.smoke/"predictions.csv")}
    scores={r["method"]:r for r in read(a.smoke/"scores.csv")}
    assert len(candidates)==9 and set(predictions)==set(scores) and len(scores)==7
    identifier=candidates[0]["scene_id"]
    directory=a.benchmark/"dataset/dev"
    prompt=next(json.loads(line)["prompt"] for line in (directory/"prompts.jsonl").read_text().splitlines()
                if json.loads(line)["scene_id"]==identifier)
    label=next(json.loads(line) for line in (directory/"annotations.jsonl").read_text().splitlines()
               if json.loads(line)["scene_id"]==identifier)
    with Image.open(directory/label["visible_mask"]) as image:
        mask=np.asarray(image)>0
    ranks={method:int(np.argmax([float(r[field]) for r in candidates])) for method,field in
           (("siglip_joint","siglip_joint_score"),("siglip_color_text","siglip_color_text_score"),
            ("siglip_shape_text","siglip_shape_text_score"),("classical_matched","classical_score"),
            ("image_only_rank","area"))}
    ranks["text_only_rank"]=int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:8],"big")%9
    ranks["blind_center"]=-1
    for method,index in ranks.items():
        r=predictions[method]; s=scores[method]
        x,y=(63,63) if index<0 else (int(candidates[index]["x"]),int(candidates[index]["y"]))
        assert int(r["cell"])==index and (int(r["x"]),int(r["y"]))==(x,y)
        hit=int(mask[y,x])
        distance=math.hypot(x-label["target_point_xy"][0],y-label["target_point_xy"][1])
        assert int(s["hit"])==hit and math.isclose(float(s["pixel_error"]),distance)
    print("Smoke audit passed: 9 genuine model-scored crops, 7 saved rankings and visible-mask point metrics.")


if __name__=="__main__":
    main()
