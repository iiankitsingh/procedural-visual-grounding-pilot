"""Independent integrity and metric audit of the generated factorial artifacts."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
ORDER=("rotation","photometric","noise","occlusion")
def sha(data):return hashlib.sha256(data).hexdigest()
def jsonl(path):return [json.loads(x) for x in path.read_text().splitlines()]
def main():
    result_dir=ROOT/"results"
    v1=json.loads((ROOT/"v1/image_hashes.json").read_text())
    existing=set(v1["image_hashes"]);all_hashes=set();geos=set()
    n_total=0; n_scores=0
    for split,expected in [("dev",576),("test",1152)]:
        d=ROOT/"workdata"/split
        prompts=jsonl(result_dir/f"{split}_prompts.jsonl");labels=jsonl(result_dir/f"{split}_annotations.jsonl")
        assert len(prompts)==len(labels)==expected
        by_id={r["scene_id"]:r for r in labels}
        by_p={r["scene_id"]:r for r in prompts}
        assert set(by_id)==set(by_p) and len(by_id)==expected
        groups=defaultdict(list)
        for a in labels:
            scene=a["scene_id"];groups[a["base_id"]].append(a)
            rgb=np.asarray(Image.open(d/by_p[scene]["image"]).convert("RGB"))
            full=np.asarray(Image.open(d/a["full_mask"]))>0
            vis=np.asarray(Image.open(d/a["visible_mask"]))>0
            h=sha(rgb.tobytes())
            assert h==a["image_sha256"] and h not in existing and h not in all_hashes
            all_hashes.add(h)
            assert sha(full.astype(np.uint8).tobytes())==a["full_sha256"] and sha(vis.astype(np.uint8).tobytes())==a["visible_sha256"]
            assert np.any(vis) and not np.any(vis&~full)
            assert abs(float(vis.sum()/full.sum())-a["visible_fraction"])<1e-12
            assert (0.56<=a["visible_fraction"]<=0.79) if a["occlusion"] else a["visible_fraction"]==1
            x,y=a["target_point_xy"];assert vis[y,x]
            combos={(o["color"],o["shape"]) for o in a["objects"]}
            assert len(combos)==8 and len(a["objects"])==8
            c,s=a["target_color"],a["target_shape"]
            assert any(cc==c and ss!=s for cc,ss in combos) and any(cc!=c and ss==s for cc,ss in combos)
        for bid,group in groups.items():
            assert len(group)==16 and len({g["condition"] for g in group})==16
            assert len({g["geometry_sha256"] for g in group})==1
            geom=group[0]["geometry_sha256"];assert geom not in geos;geos.add(geom)
            for attr in ("background","noise_draw_sha256","rotation_draw_deg","photometric_draw"):
                assert all(g[attr]==group[0][attr] for g in group)
            geomkey=lambda g:[(o["color"],o["shape"],o["center"],o["radius"]) for o in g["objects"]]
            assert all(geomkey(g)==geomkey(group[0]) for g in group)
            for angle in (0,1):
                for occ in (0,1):
                    matched=[g for g in group if g["rotation"]==angle and g["occlusion"]==occ]
                    assert len({g["full_sha256"] for g in matched})==1
                    assert len({g["visible_sha256"] for g in matched})==1
        with (result_dir/f"{split}_scores.csv").open(newline="") as handle:rows=list(csv.DictReader(handle))
        with (result_dir/f"{split}_predictions.csv").open(newline="") as handle:preds=list(csv.DictReader(handle))
        assert len(rows)==len(preds)==expected*2
        pp={(p["scene_id"],p["method"]):p for p in preds};assert len(pp)==len(preds)
        for row in rows:
            key=(row["scene_id"],row["method"]);p=pp[key]
            assert all(row[k]==p[k] for k in ("x","y","fallback"))
            a=by_id[row["scene_id"]]; vis=np.asarray(Image.open(d/a["visible_mask"]))>0
            x,y=int(row["x"]),int(row["y"])
            assert 0<=x<128 and 0<=y<128
            assert int(vis[y,x])==int(row["hit"])
            err=math.dist((x,y),a["target_point_xy"])
            assert abs(err-float(row["pixel_error"]))<1e-12
            assert abs(err/math.sqrt(2*127**2)-float(row["normalized_error"]))<1e-12
            assert row["failure"]==("hit" if int(row["hit"]) else "no_components" if not int(row["component_count"]) else
                                   "available_candidate_not_selected" if int(row["oracle_candidate_point_hit"]) else "no_candidate_point_hit")
        n_total+=len(labels);n_scores+=len(rows)
    assert len(all_hashes)==1728 and len(geos)==108
    result={"scenes":n_total,"base_layouts":len(geos),"predictions":n_scores,"unique_images":len(all_hashes),
            "v1_image_hash_overlap":0,"exact_base_geometry_hash_overlap":0,
            "paired_geometry_and_rng_check":"PASS","independent_point_metric_check":"PASS"}
    (result_dir/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":main()
