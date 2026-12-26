"""Frozen occluder generalization protocol; stage-separated deterministic evaluation."""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, platform
from collections import defaultdict
from pathlib import Path
import numpy as np
import PIL
from PIL import Image
import scipy
from scipy import ndimage

SEED=2026122709
BOOT=2026122710
GEOMETRIES=("none","vertical_edge","horizontal_edge","diagonal_plus","diagonal_minus","central_band","central_disk")
ALTERNATES=GEOMETRIES[2:]
APPEARANCES=("clean","stressed")
METHODS=("v1_color_shape","rotation_bank","partial_bank")
PARTIAL_SHA="2034aaaba188fc2589936e72b3b721bbd3444fcc1b2d58d788ff7ce232076f24"
PRIOR_PATHS=("dataset/dev/annotations.jsonl","dataset/test/annotations.jsonl","factorial-extension/results/dev_annotations.jsonl","factorial-extension/results/test_annotations.jsonl","oracle-decomposition/results/annotations.jsonl","partial-silhouette-study/results/annotations.jsonl")
def sha(b): return hashlib.sha256(b).hexdigest()
def jsonl(path,rows):
    Path(path).write_text("".join(json.dumps(r,sort_keys=True,separators=(",",":"))+"\n" for r in rows))
def readj(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
def readcsv(path):
    with Path(path).open(newline="") as f: return list(csv.DictReader(f))
def writecsv(path,rows):
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def load_source(source):
    filepath=Path(source).resolve()/"partial-silhouette-study"/"experiment.py"
    assert sha(filepath.read_bytes())==PARTIAL_SHA, "Frozen partial method mismatch"
    spec=importlib.util.spec_from_file_location("frozen_partial_experiment",filepath)
    partial=importlib.util.module_from_spec(spec);spec.loader.exec_module(partial)
    f=partial.import_source(source); f.CONFIG["master_seed"]=SEED
    return f,partial

def alternate_mask(target,rng,geometry):
    ys,xs=np.where(target); n=len(xs)
    side=bool(rng.integers(0,2)); desired=float(rng.uniform(.25,.40))
    yy,xx=np.indices(target.shape)
    box=(xx>=max(0,int(xs.min())-2))&(xx<=int(xs.max())+2)&(yy>=max(0,int(ys.min())-2))&(yy<=int(ys.max())+2)
    if geometry=="horizontal_edge": vals=yy.astype(float)
    elif geometry=="diagonal_plus": vals=(xx+yy).astype(float)
    elif geometry=="diagonal_minus": vals=(xx-yy).astype(float)
    elif geometry=="central_band": vals=np.abs(yy-float(ys.mean())); side=True
    elif geometry=="central_disk": vals=(xx-float(xs.mean()))**2+(yy-float(ys.mean()))**2; side=True
    else: raise ValueError(geometry)
    options=[]
    for t in np.unique(vals[target]):
        region=(vals<=t) if side else (vals>=t)
        frac=float((region&target).sum()/n)
        if .21<=frac<=.44: options.append((abs(frac-desired),float(t)))
    if not options: raise ValueError(f"no attainable occlusion: {geometry}")
    threshold=min(options)[1]
    occ=((vals<=threshold) if side else (vals>=threshold)) & box
    return occ,{"threshold":threshold,"side_le":side,"desired_fraction":desired,"covered_fraction":float((occ&target).sum()/n)}

def prior_index(source):
    images=set();geometry=set();counts={}
    for path in PRIOR_PATHS:
        records=readj(Path(source)/path)
        assert records and len({r["image_sha256"] for r in records})==len(records)
        counts[path]=len(records)
        images.update(r["image_sha256"] for r in records)
        geometry.update(r["geometry_sha256"] for r in records if "geometry_sha256" in r)
    return images,geometry,counts

def generate(f,source,out):
    work=out/"work"; results=out/"results"
    for d in (work/"images",work/"full_masks",work/"visible_masks",results):d.mkdir(parents=True,exist_ok=True)
    previous_images,previous_geom,counts=prior_index(source)
    original=f.v1.occlusion_mask
    prompts=[]; annos=[]; new_geo=set(); new_images=set()
    for combo in range(len(f.v1.COMBOS)):
        for rep in range(4):
            layout=f.base_layout("test",combo,rep);layout["base_id"]=f"ocgeom-{combo:02d}-{rep:02d}"
            assert layout["geometry_sha256"] not in previous_geom and layout["geometry_sha256"] not in new_geo
            new_geo.add(layout["geometry_sha256"])
            for appearance in APPEARANCES:
                for geometry in GEOMETRIES:
                    details={}
                    def wrapper(target,rng):
                        mask,attrs=alternate_mask(target,rng,geometry);details.update(attrs);return mask
                    f.v1.occlusion_mask=wrapper if geometry in ALTERNATES else original
                    try:
                        rgb,full,vis,p,a=f.render(layout,(1,int(appearance=="stressed"),int(appearance=="stressed"),int(geometry!="none")))
                    finally:f.v1.occlusion_mask=original
                    scene=f'{layout["base_id"]}-{appearance}-{geometry}'
                    p.update(scene_id=scene,image=f"images/{scene}.png")
                    a.update(scene_id=scene,full_mask=f"full_masks/{scene}.png",visible_mask=f"visible_masks/{scene}.png",appearance=appearance,geometry=geometry,occlusion_parameters=details,
                             target_visible_components=int(ndimage.label(vis,structure=np.ones((3,3),dtype=int))[1]))
                    assert a["image_sha256"] not in previous_images and a["image_sha256"] not in new_images
                    new_images.add(a["image_sha256"])
                    for filename,arr in ((p["image"],rgb),(a["full_mask"],full.astype(np.uint8)*255),(a["visible_mask"],vis.astype(np.uint8)*255)):
                        Image.fromarray(arr).save(work/filename,compress_level=1)
                    prompts.append(p);annos.append(a)
    assert len(prompts)==1008 and len(new_geo)==72
    jsonl(work/"prompts.jsonl",prompts);jsonl(work/"annotations.jsonl",annos)
    (results/"disjointness.json").write_text(json.dumps({"prior_counts":counts,"unique_prior_images":len(previous_images),"unique_prior_geometry":len(previous_geom),"new_images":len(new_images),"new_layouts":len(new_geo),"image_overlap":0,"geometry_overlap":0},sort_keys=True,indent=2)+"\n")
    print("Generated",len(prompts),"fresh images",flush=True)

def predict(f,partial,out):
    work=out/"work";results=out/"results";whole,parts=partial.banks(f)
    rows=[]
    for p in readj(work/"prompts.jsonl"):
        image=np.asarray(Image.open(work/p["image"]).convert("RGB"))
        outputs=(f.v1.predict(image,p["prompt"],"color_shape"),f.bank_predict(image,p["prompt"]),partial.partial_predict(f,image,p["prompt"],whole,parts))
        for name,(pt,fb) in zip(METHODS,outputs,strict=True):rows.append(dict(scene_id=p["scene_id"],method=name,x=int(pt[0]),y=int(pt[1]),fallback=int(fb)))
    assert len(rows)==3024
    path=results/"predictions.csv";writecsv(path,rows)
    (results/"PREDICTIONS.sha256").write_text(sha(path.read_bytes())+"  predictions.csv\n")
    print("Frozen",len(rows),"predictions",flush=True)

def score(f,out):
    work=out/"work";results=out/"results";path=results/"predictions.csv"
    assert sha(path.read_bytes())==(results/"PREDICTIONS.sha256").read_text().split()[0]
    predictions=defaultdict(dict)
    for p in readcsv(path):
        assert p["method"] not in predictions[p["scene_id"]];predictions[p["scene_id"]][p["method"]]=p
    prompts={p["scene_id"]:p for p in readj(work/"prompts.jsonl")}
    rows=[]
    for a in readj(work/"annotations.jsonl"):
        scene=a["scene_id"];p=prompts[scene]
        rgb=np.asarray(Image.open(work/p["image"]).convert("RGB"))
        full=np.asarray(Image.open(work/a["full_mask"]))>0;vis=np.asarray(Image.open(work/a["visible_mask"]))>0
        assert sha(rgb.tobytes())==a["image_sha256"] and sha(full.astype(np.uint8).tobytes())==a["full_sha256"] and sha(vis.astype(np.uint8).tobytes())==a["visible_sha256"]
        diag=f.diagnostics(rgb,p["prompt"],vis)
        for method in METHODS:
            pred=predictions[scene][method];x,y=int(pred["x"]),int(pred["y"])
            hit,px,norm=f.v1.point_metrics((x,y),tuple(a["target_point_xy"]),vis)
            rows.append({**pred,**{k:a[k] for k in ("base_id","ref","target_color","target_shape","appearance","geometry","visible_fraction","target_visible_components")},"hit":int(hit),"normalized_error":float(norm),**diag})
    assert len(rows)==3024
    writecsv(results/"scores.csv",rows)
    for p in ("prompts.jsonl","annotations.jsonl"):(results/p).write_bytes((work/p).read_bytes())
    print("Scored",len(rows),flush=True)
def summarize(out):
    results=out/"results"; pairs=defaultdict(dict)
    for r in readcsv(results/"scores.csv"):
        assert r["method"] not in pairs[r["scene_id"]];pairs[r["scene_id"]][r["method"]]=r
    rng=np.random.default_rng(BOOT)
    selectors={"alternate_primary":lambda r:r["geometry"] in ALTERNATES,"all":lambda r:True}
    for g in GEOMETRIES:
        selectors["geometry_"+g]=lambda r,g=g:r["geometry"]==g
        for a in APPEARANCES:selectors[f"{g}_{a}"]=lambda r,g=g,a=a:r["geometry"]==g and r["appearance"]==a
    for shape in ("circle","square","triangle"):
        selectors["alternate_"+shape]=lambda r,s=shape:r["geometry"] in ALTERNATES and r["target_shape"]==s
    for appearance in APPEARANCES:selectors["alternate_"+appearance]=lambda r,a=appearance:r["geometry"] in ALTERNATES and r["appearance"]==a
    summaries=[]
    for name,sel in selectors.items():
        ps=[p for p in pairs.values() if sel(p[METHODS[0]])]
        n=len(ps); hits={m:sum(int(p[m]["hit"]) for p in ps) for m in METHODS}
        strata=defaultdict(lambda:defaultdict(list)); gains=losses=0
        for p in ps:
            r=p[METHODS[0]]; d=int(p["partial_bank"]["hit"])-int(p["rotation_bank"]["hit"])
            strata[r["ref"]][r["base_id"]].append(d);gains+=d==1;losses+=d==-1
        nb=sum(len(x) for x in strata.values());boot=np.zeros(5000)
        for ref,items in sorted(strata.items()):
            v=np.array([np.mean(ds) for _,ds in sorted(items.items())]);boot+=v[rng.integers(len(v),size=(5000,len(v)))].sum(axis=1)
        boot/=nb
        rr=[p[METHODS[0]] for p in ps]
        summaries.append(dict(scope=name,scenes=n,layouts=nb,**hits,gains=gains,losses=losses,delta=(gains-losses)/n,lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)),
                              oracle_hits=sum(int(r["oracle_candidate_point_hit"]) for r in rr),visibility_mean=float(np.mean([float(r["visible_fraction"]) for r in rr])),
                              fragmented_targets=sum(int(r["target_visible_components"])>1 for r in rr)))
    writecsv(results/"summary.csv",summaries)
    (results/"metadata.json").write_text(json.dumps({"source_commit":"b68dbd320f0b577590a871d86865db0a059c2b00","master_seed":SEED,"bootstrap_seed":BOOT,"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"pillow":PIL.__version__,"system":platform.system(),"arch":platform.machine()},sort_keys=True,indent=2)+"\n")
    print(json.dumps(summaries[:2],indent=2),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("generate","predict","score","summarize"));ap.add_argument("--source",required=True);ap.add_argument("--output",required=True);args=ap.parse_args()
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    f,partial=load_source(args.source)
    if args.stage=="generate":generate(f,args.source,out)
    elif args.stage=="predict":predict(f,partial,out)
    elif args.stage=="score":score(f,out)
    else:summarize(out)
