"""Independent read-only scoring/summary integrity audit."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse,csv,json,hashlib
import numpy as np
from PIL import Image
def sha(x):return hashlib.sha256(x).hexdigest()
def read_csv(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))
def read_json(path):return [json.loads(line) for line in path.read_text().splitlines() if line]
def audit(path):
    out=Path(path);res=out/"results";w=out/"work"
    pred=read_csv(res/"predictions.csv");scores=read_csv(res/"scores.csv");anns=read_json(res/"annotations.jsonl")
    assert sha((res/"predictions.csv").read_bytes())==(res/"PREDICTIONS.sha256").read_text().split()[0]
    P={(r["scene_id"],r["method"]):r for r in pred};S={(r["scene_id"],r["method"]):r for r in scores}
    assert len(P)==len(S)==len(pred)==len(scores)==3456 and set(P)==set(S)
    assert len(anns)==1152 and len({a["image_sha256"] for a in anns})==1152
    bases=defaultdict(set);refs=defaultdict(set);cnt=defaultdict(Counter);pair=defaultdict(Counter)
    for a in anns:
        sc=a["scene_id"];bases[a["base_id"]].add(a["condition"]);refs[a["ref"]].add(a["base_id"])
        vis=np.asarray(Image.open(w/a["visible_mask"]))>0
        img=np.asarray(Image.open(w/"images"/(sc+".png")).convert("RGB"))
        assert sha(img.tobytes())==a["image_sha256"] and sha(vis.astype(np.uint8).tobytes())==a["visible_sha256"]
        cats=["overall"]
        ro=(a["rotation"],a["occlusion"])
        cats.append({(0,0):"no_rotation_no_occlusion",(1,0):"rotation_only",(0,1):"occlusion_only",(1,1):"combined_rotation_occlusion"}[ro])
        cats.append("shape_"+a["target_shape"])
        if ro==(1,1):cats.append("combined_"+a["target_shape"])
        observed={}
        for method in ("v1_color_shape","rotation_bank","partial_bank"):
            p=P[sc,method];s=S[sc,method]
            assert all(p[k]==s[k] for k in p)
            hit=int(vis[int(p["y"]),int(p["x"])]);assert hit==int(s["hit"])
            observed[method]=hit
            for cat in cats:cnt[cat][method]+=hit
        for cat in cats:
            pair[cat][observed["partial_bank"]-observed["rotation_bank"]]+=1
    assert len(bases)==72 and all(len(v)==16 for v in bases.values())
    assert len(refs)==18 and all(len(v)==4 for v in refs.values())
    for row in read_csv(res/"summary.csv"):
        cat=row["scope"];n=sum(pair[cat].values())
        assert n==int(row["scenes"])
        for m,value in cnt[cat].items():assert int(row[m])==value
        assert int(row["paired_gain"])==pair[cat][1] and int(row["paired_loss"])==pair[cat][-1]
        assert np.isclose(float(row["effect"]),(pair[cat][1]-pair[cat][-1])/n)
    print("Independent audit passed: 1,152 image/mask hashes, 3,456 immutable predictions/hits, 72 complete base layouts and all summary counts.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);a=p.parse_args();audit(a.output)
