"""Independent standard-library check of pairing counts and derived strata."""
import argparse, csv, hashlib, json, math
from collections import defaultdict, Counter
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument("--source",required=True);ap.add_argument("--results",required=True);a=ap.parse_args()
r=json.loads((Path(a.results)/"results.json").read_text())
groups=defaultdict(Counter); raw_layouts=defaultdict(lambda:defaultdict(Counter))
for seed,src in r["source_hashes"].items():
    p=Path(a.source)/src["path"]
    assert hashlib.sha256(p.read_bytes()).hexdigest()==src["sha256"]
    m=("classical_matched","siglip_joint") if seed=="siglip" else ("v1_color_shape","rotation_bank")
    by=defaultdict(dict)
    with p.open(newline='') as f:
        for row in csv.DictReader(f):
            if row["method"] in m:
                assert row["method"] not in by[row["scene_id"]]
                by[row["scene_id"]][row["method"]]=row
    for scene, data in by.items():
        assert set(data)==set(m)
        x,y=data[m[0]],data[m[1]]
        xh,yh=int(x["hit"]),int(y["hit"])
        groups[seed][(xh,yh)]+=1
        if seed!="siglip": 
            groups["pooled"][(xh,yh)]+=1
            assert x["base_id"]==y["base_id"]
            raw_layouts[seed][x["base_id"]][(xh,yh)]+=1
for seed in ("factorial","oracle","pooled"):
    c=groups[seed]; n=sum(c.values()); v=r["paired_effects"][seed]
    assert n==v["scenes"]
    assert c[(0,1)]==v["gain"] and c[(1,0)]==v["loss"]
    assert c[(1,1)]+c[(1,0)]==v["a_hits"]
    assert c[(1,1)]+c[(0,1)]==v["b_hits"]
    assert math.isclose((c[(0,1)]-c[(1,0)])/n,v["effect"],abs_tol=1e-14)
c=groups["siglip"]; v=r["siglip"]; assert c[(0,1)]==v["gain"] and c[(1,0)]==v["loss"]
assert c[(1,1)]==v["both_correct"] and c[(0,0)]==v["both_wrong"]
with (Path(a.results)/"layout_effects.csv").open(newline='') as f:
    rows=list(csv.DictReader(f));assert len(rows)==144
    for row in rows:
        c=raw_layouts[row["seed"]][row["base"]];assert sum(c.values())==16
        assert float(row["d"])==(c[(0,1)]-c[(1,0)])/16
for x in r["simulation"]:
    for k in ("iid_coverage","cluster_coverage"):
        assert math.isclose(x[k]*x["replicates"],round(x[k]*x["replicates"]),abs_tol=1e-8)
        assert 0<=x[k]<=1
    assert abs(x["mean_se_ratio"]-x["theoretical_se_ratio"])<.03
print("Independent audit: paired counts, 144 layout effects, source hashes, simulated count granularity and SE ratio verified.")
