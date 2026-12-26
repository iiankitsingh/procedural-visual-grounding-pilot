"""Fresh-seed partial silhouette study. Prediction never accesses annotation files."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
SEED=2026122705; BOOT=2026122706; PENALTY=.03
METHODS=("v1_color_shape","rotation_bank","partial_bank")
ANGLES=(-45,-30,-15,0,15,30,45)
FRACTIONS=(.25,.325,.40)
ORD=("rotation","photometric","noise","occlusion")
SOURCE_HASHES={"factorial.py":"b6897cc30cd5be543e34c03d268acfa656853164ddb2c18b21aad718c3ab1a88","config.json":"16bbc2cfd3694ee00bde1cb1d34dd56dd66ec7936c989d2d6e49ac43675f9635","v1/grounding.py":"05ec4ef01632cf95dd815ad30c84069898ca9851a0dc18b9bce61537bcdd0838"}

def sha(data):return hashlib.sha256(data).hexdigest()
def import_source(repo):
    base=Path(repo).resolve()/"factorial-extension"
    for p,h in SOURCE_HASHES.items():
        if sha((base/p).read_bytes())!=h:raise ValueError(f"source hash mismatch {p}")
    sys.path.insert(0,str(base))
    import factorial as f
    f.CONFIG["master_seed"]=SEED
    return f

def trim(mask,side,fraction):
    ys,xs=np.where(mask)
    thresholds=list(range(int(xs.min()),int(xs.max())+1))
    counts=[np.count_nonzero(xs<=t if side=="left" else xs>=t) for t in thresholds]
    t=thresholds[min(range(len(counts)),key=lambda i:abs(counts[i]/len(xs)-fraction))]
    clipped=mask.copy()
    if side=="left":clipped[:,:t+1]=False
    else:clipped[:,t:]=False
    if not clipped.any():raise ValueError("empty trimmed template")
    return clipped

def banks(f):
    partial={}
    for shape in f.v1.SHAPES:
        p=[]
        for deg in ANGLES:
            m=f.v1.shape_mask(shape,64,64,13,math.radians(deg))
            for side in ("left","right"):
                for fraction in FRACTIONS:p.append(f.v1.normalized_mask(trim(m,side,fraction)))
        partial[shape]=np.stack(p)
        assert len(p)==42
    return {s:np.stack(v) for s,v in f.BANK.items()},partial

def max_iou(mask,templates):
    axes=tuple(range(1,templates.ndim))
    return float(np.max((templates & mask).sum(axis=axes)/(templates | mask).sum(axis=axes)))

def partial_predict(f,image,prompt,whole,partial):
    color,shape=f.v1.parse_prompt(prompt); components=f.v1.color_components(image,color)
    if not components:return ((f.v1.SIZE-1)//2,)*2,True
    def score(mask):
        cropped=f.v1.normalized_mask(mask)
        return max(max_iou(cropped,whole[shape]),max_iou(cropped,partial[shape])-PENALTY),int(mask.sum())
    return f.v1.nearest_centroid(max(components,key=score)),False

def read_jsonl(path):
    with Path(path).open() as f:return [json.loads(x) for x in f if x.strip()]
def write_jsonl(path,rows):Path(path).write_text("".join(json.dumps(r,sort_keys=True,separators=(",",":"))+"\n" for r in rows))
def csvread(path):
    with Path(path).open(newline="") as f:return list(csv.DictReader(f))
def csvwrite(path,rows):
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)

def generate(f,repo,out):
    w=out/"work";w.mkdir(parents=True,exist_ok=True)
    for sub in ("images","full_masks","visible_masks"):(w/sub).mkdir(exist_ok=True)
    prior_images=set();prior_geometry=set()
    for p in ("dataset/dev/annotations.jsonl","dataset/test/annotations.jsonl","factorial-extension/results/dev_annotations.jsonl","factorial-extension/results/test_annotations.jsonl","oracle-decomposition/results/annotations.jsonl"):
        for a in read_jsonl(Path(repo)/p):
            prior_images.add(a["image_sha256"])
            if "geometry_sha256" in a:prior_geometry.add(a["geometry_sha256"])
    promos=[];annos=[]
    for combo in range(len(f.v1.COMBOS)):
        for rep in range(4):
            layout=f.base_layout("test",combo,rep)
            layout["base_id"]=f"partial-test-{combo:02d}-{rep:02d}"
            assert layout["geometry_sha256"] not in prior_geometry
            for bits in f.BITS:
                rgb,full,vis,p,a=f.render(layout,bits)
                assert a["image_sha256"] not in prior_images
                for file,arr in [(p["image"],rgb),(a["full_mask"],full.astype(np.uint8)*255),(a["visible_mask"],vis.astype(np.uint8)*255)]:Image.fromarray(arr).save(w/file,compress_level=1)
                promos.append(p);annos.append(a)
    assert len(promos)==1152 and len({a["image_sha256"] for a in annos})==1152
    write_jsonl(w/"prompts.jsonl",promos);write_jsonl(w/"annotations.jsonl",annos)
    print("Fresh generated scenes:",len(promos),flush=True)

def predict(f,out):
    w=out/"work";results=out/"results";results.mkdir(exist_ok=True)
    whole,partial=banks(f);rows=[]
    for p in read_jsonl(w/"prompts.jsonl"):
        img=np.asarray(Image.open(w/p["image"]).convert("RGB"))
        points=[f.v1.predict(img,p["prompt"],"color_shape"),f.bank_predict(img,p["prompt"]),partial_predict(f,img,p["prompt"],whole,partial)]
        for name,(pt,fb) in zip(METHODS,points,strict=True):
            rows.append(dict(scene_id=p["scene_id"],method=name,x=int(pt[0]),y=int(pt[1]),fallback=int(fb)))
    assert len(rows)==3456
    path=results/"predictions.csv";csvwrite(path,rows)
    (results/"PREDICTIONS.sha256").write_text(sha(path.read_bytes())+"  predictions.csv\n")
    print("Frozen predictions:",len(rows),flush=True)

def score(f,out):
    w=out/"work";results=out/"results"
    pf=results/"predictions.csv"
    assert sha(pf.read_bytes())==(results/"PREDICTIONS.sha256").read_text().split()[0]
    preds=defaultdict(dict)
    for p in csvread(pf):
        assert p["method"] not in preds[p["scene_id"]];preds[p["scene_id"]][p["method"]]=p
    ps={p["scene_id"]:p for p in read_jsonl(w/"prompts.jsonl")}
    annos=read_jsonl(w/"annotations.jsonl");rows=[]
    for a in annos:
        scene=a["scene_id"];p=ps[scene]
        full=np.asarray(Image.open(w/a["full_mask"]))>0
        vis=np.asarray(Image.open(w/a["visible_mask"]))>0
        img=np.asarray(Image.open(w/p["image"]).convert("RGB"))
        assert sha(img.tobytes())==a["image_sha256"]
        assert sha(full.astype(np.uint8).tobytes())==a["full_sha256"] and sha(vis.astype(np.uint8).tobytes())==a["visible_sha256"]
        assert set(preds[scene])==set(METHODS)
        diag=f.diagnostics(img,p["prompt"],vis)
        for method in METHODS:
            pred=preds[scene][method];x,y=int(pred["x"]),int(pred["y"])
            assert 0<=x<f.v1.SIZE and 0<=y<f.v1.SIZE
            hit,pixels,norm=f.v1.point_metrics((x,y),tuple(a["target_point_xy"]),vis)
            assert bool(hit)==bool(vis[y,x])
            assert not hit or diag["oracle_candidate_point_hit"] or int(pred["fallback"]) # fallback may hit without candidate
            rows.append({**pred,"base_id":a["base_id"],"ref":a["ref"],"condition":a["condition"],"target_shape":a["target_shape"],"target_color":a["target_color"],**{k:a[k] for k in ORD},"visible_fraction":a["visible_fraction"],"hit":int(hit),"normalized_error":float(norm),**diag})
    assert len(rows)==3456
    csvwrite(results/"scores.csv",rows)
    for name in ("prompts.jsonl","annotations.jsonl"):(results/name).write_bytes((w/name).read_bytes())
    print("Scored:",len(rows),flush=True)

def summarize(out):
    rs=csvread(out/"results/scores.csv");by=defaultdict(dict)
    for r in rs:
        assert r["method"] not in by[r["scene_id"]]
        by[r["scene_id"]][r["method"]]=r
    rng=np.random.default_rng(BOOT); summaries=[]
    selectors={"combined_rotation_occlusion":lambda r:r["rotation"]=="1" and r["occlusion"]=="1",
               "overall":lambda r:True,
               "no_rotation_no_occlusion":lambda r:r["rotation"]=="0" and r["occlusion"]=="0",
               "rotation_only":lambda r:r["rotation"]=="1" and r["occlusion"]=="0",
               "occlusion_only":lambda r:r["rotation"]=="0" and r["occlusion"]=="1"}
    for shape in ("circle","square","triangle"):
        selectors["shape_"+shape]=lambda r,s=shape:r["target_shape"]==s
        selectors["combined_"+shape]=lambda r,s=shape:r["target_shape"]==s and r["rotation"]=="1" and r["occlusion"]=="1"
    for label,sel in selectors.items():
        n=0;hits={m:0 for m in METHODS};gain=loss=0;d=defaultdict(list);ref={}
        oracle=0
        for pair in by.values():
            assert set(pair)==set(METHODS)
            r=pair[METHODS[0]]
            if not sel(r):continue
            n+=1
            for m in METHODS:hits[m]+=int(pair[m]["hit"])
            diff=int(pair["partial_bank"]["hit"])-int(pair["rotation_bank"]["hit"]);gain+=diff==1;loss+=diff==-1
            d[r["base_id"]].append(diff); ref[r["base_id"]]=r["ref"];oracle+=int(r["oracle_candidate_point_hit"])
        assert n>0
        strata=defaultdict(list)
        for key,vals in d.items():strata[ref[key]].append(np.mean(vals))
        boot=np.zeros(5000)
        for vals in strata.values():
            v=np.asarray(vals);boot+=v[rng.integers(len(v),size=(5000,len(v)))].sum(axis=1)
        boot/=len(d)
        ans=dict(scope=label,scenes=n,layouts=len(d),**hits,paired_gain=int(gain),paired_loss=int(loss),oracle_hits=oracle,effect=float((gain-loss)/n),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)))
        summaries.append(ans)
    csvwrite(out/"results/summary.csv",summaries)
    print(json.dumps(summaries[:5],indent=2),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["generate","predict","score","summarize"]);ap.add_argument("--source",required=True);ap.add_argument("--output",required=True);a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);f=import_source(a.source)
    if a.stage=="generate":generate(f,a.source,out)
    elif a.stage=="predict":predict(f,out)
    elif a.stage=="score":score(f,out)
    else:summarize(out)
