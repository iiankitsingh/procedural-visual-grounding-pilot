"""Paired 2^4 factorial extension; frozen v1 is imported without modification."""
from __future__ import annotations
import argparse
import csv
import hashlib
import itertools
import json
import math
import pathlib
import platform
from collections import defaultdict

import numpy as np
from PIL import Image
import PIL
import scipy
from v1 import grounding as v1

ROOT=pathlib.Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/"config.json").read_text())
ORDER=tuple(CONFIG["factor_order"])
BITS=list(itertools.product((0,1),repeat=4))
METHODS=("v1_color_shape","rotation_bank")
BANK={shape:[v1.normalized_mask(v1.shape_mask(shape,64,64,13,math.radians(a)))
             for a in CONFIG["rotation_template_degrees"]] for shape in v1.SHAPES}

def digest(x):return hashlib.sha256(x).hexdigest()
def jsonline(x):return json.dumps(x,sort_keys=True,separators=(",",":"))
def stream(split,combo,rep,index):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([
        CONFIG["master_seed"],1 if split=="dev" else 2,combo,rep,index])))
def base_layout(split,combo,rep):
    rng=stream(split,combo,rep,0)
    color,shape=v1.COMBOS[combo]
    selected=[(color,shape),(color,str(rng.choice([s for s in v1.SHAPES if s!=shape]))),
              (str(rng.choice([c for c in v1.COLORS if c!=color])),shape)]
    remaining=[x for x in v1.COMBOS if x not in selected]
    selected += [remaining[int(i)] for i in rng.choice(len(remaining),size=5,replace=False)]
    grid=[(x,y) for y in (22,64,106) for x in (22,64,106)]
    cells=rng.choice(len(grid),size=8,replace=False)
    bg=int(rng.integers(205,241)); objects=[]
    for i,((c,s),cell) in enumerate(zip(selected,cells)):
        gx,gy=grid[int(cell)]
        objects.append({"color":c,"shape":s,"center":[gx+int(rng.integers(-4,5)),gy+int(rng.integers(-4,5))],
                        "radius":int(rng.integers(11,15)),"role":"target" if i==0 else "distractor"})
    return {"split":split,"ref":combo,"rep":rep,"base_id":f"f24-{split}-{combo:02d}-{rep:02d}",
            "background":bg,"objects":objects,"geometry_sha256":digest(jsonline({"background":bg,"objects":objects}).encode())}

def render(layout,bits):
    split,combo,rep=(layout[k] for k in ("split","ref","rep"))
    rotation,photometric,noise,occ=map(bool,bits)
    rngrot=stream(split,combo,rep,1)
    angles=rngrot.uniform(-math.pi/4,math.pi/4,size=8)
    rngphoto=stream(split,combo,rep,2)
    gains=rngphoto.uniform(.70,1.25,size=3);light=float(rngphoto.uniform(.75,1.10));wash=float(rngphoto.uniform(.02,.14))
    # Independent draws generated regardless of which factors are enabled.
    noisearr=stream(split,combo,rep,3).normal(0,9.0,(v1.SIZE,v1.SIZE,3))
    rgb=np.full((v1.SIZE,v1.SIZE,3),layout["background"],dtype=np.float64)
    allmask=np.zeros((v1.SIZE,v1.SIZE),bool);target=None; actual=[]
    for i,o in enumerate(layout["objects"]):
        angle=float(angles[i]) if rotation and o["shape"]!="circle" else 0.
        mask=v1.shape_mask(o["shape"],*o["center"],o["radius"],angle)
        if np.any(allmask&mask):raise ValueError("object overlap")
        allmask|=mask;rgb[mask]=v1.COLORS[o["color"]]
        if i==0:target=mask.copy()
        actual.append({**o,"angle_rad":angle})
    visible=target.copy()
    if occ:
        block=v1.occlusion_mask(target,stream(split,combo,rep,4))
        if np.any(block&(allmask&~target)):raise ValueError("occluder touches distractor")
        visible &= ~block;rgb[block]=120
    if photometric:rgb=light*((1-wash)*rgb+wash*172)*gains
    if noise:rgb+=noisearr
    rgb=np.clip(np.rint(rgb),0,255).astype(np.uint8)
    frac=float(visible.sum()/target.sum())
    if occ and not .56<=frac<=.79:raise ValueError("visibility outside protocol")
    scene=layout["base_id"]+"-"+"".join(map(str,bits))
    color,shape=v1.COMBOS[combo]
    prompt={"scene_id":scene,"image":f"images/{scene}.png","prompt":f"Point to the {color} {shape}."}
    anno={"scene_id":scene,"base_id":layout["base_id"],"split":split,"ref":combo,"rep":rep,
          "target_color":color,"target_shape":shape,"condition":"".join(map(str,bits)),
          **dict(zip(ORDER,bits)),"geometry_sha256":layout["geometry_sha256"],"background":layout["background"],
          "objects":actual,"image_sha256":digest(rgb.tobytes()),"full_mask":f"full_masks/{scene}.png",
          "visible_mask":f"visible_masks/{scene}.png","full_sha256":digest(target.astype(np.uint8).tobytes()),
          "visible_sha256":digest(visible.astype(np.uint8).tobytes()),"visible_fraction":frac,
          "target_point_xy":list(v1.nearest_centroid(visible)),
          "rotation_draw_deg":[float(math.degrees(a)) for a in angles],"photometric_draw":{"gains":gains.tolist(),"light":light,"wash":wash},
          "noise_draw_sha256":digest(noisearr.tobytes())}
    return rgb,target,visible,prompt,anno

def generate(split):
    directory=ROOT/"workdata"/split
    for sub in ("images","full_masks","visible_masks"):(directory/sub).mkdir(parents=True,exist_ok=True)
    prompts=[];annotations=[]
    reps=CONFIG[f"{split}_reps_per_reference"]
    for combo in range(len(v1.COMBOS)):
        for rep in range(reps):
            layout=base_layout(split,combo,rep)
            for bits in BITS:
                rgb,full,visible,prompt,anno=render(layout,bits)
                Image.fromarray(rgb).save(directory/prompt["image"],compress_level=1)
                Image.fromarray(full.astype(np.uint8)*255).save(directory/anno["full_mask"],compress_level=1)
                Image.fromarray(visible.astype(np.uint8)*255).save(directory/anno["visible_mask"],compress_level=1)
                prompts.append(prompt);annotations.append(anno)
    for name,rows in [("prompts.jsonl",prompts),("annotations.jsonl",annotations)]:
        (directory/name).write_text("".join(jsonline(r)+"\n" for r in rows))
    print(split,"generated",len(prompts))

def bank_predict(image,prompt):
    color,shape=v1.parse_prompt(prompt)
    components=v1.color_components(image,color)
    if not components:return ((v1.SIZE-1)//2,)*2,True
    def score(mask):
        cropped=v1.normalized_mask(mask)
        return max(v1.intersection_over_union(cropped,t) for t in BANK[shape]),int(mask.sum())
    return v1.nearest_centroid(max(components,key=score)),False

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)

def predict_split(split):
    """Prediction-only entrypoint. Never opens annotation/mask files."""
    directory=ROOT/"workdata"/split
    out=ROOT/"results";out.mkdir(exist_ok=True)
    prompts=v1.read_jsonl(directory/"prompts.jsonl");rows=[]
    for p in prompts:
        image=np.asarray(Image.open(directory/p["image"]).convert("RGB"))
        for name in METHODS:
            point,fallback=v1.predict(image,p["prompt"],"color_shape") if name==METHODS[0] else bank_predict(image,p["prompt"])
            rows.append({"scene_id":p["scene_id"],"method":name,"x":point[0],"y":point[1],"fallback":int(fallback)})
    write_csv(out/f"{split}_predictions.csv",rows)
    print(split,"prediction-only pass",len(rows))

def diagnostics(image,prompt,visible):
    color,_=v1.parse_prompt(prompt)
    components=v1.color_components(image,color)
    union=np.zeros_like(visible)
    candidate_hits=[]
    for comp in components:
        union|=comp
        x,y=v1.nearest_centroid(comp); candidate_hits.append(bool(visible[y,x]))
    return {"component_count":len(components),"target_component_coverage":float((union&visible).sum()/visible.sum()),
            "oracle_candidate_point_hit":int(any(candidate_hits))}

def score_split(split):
    directory=ROOT/"workdata"/split;out=ROOT/"results"
    # Prediction file must precede label reads; diagnostics only after saved predictions.
    pfile=out/f"{split}_predictions.csv"
    if not pfile.exists():raise ValueError("missing frozen predictions")
    with pfile.open(newline="") as f:pred=list(csv.DictReader(f))
    labels=v1.read_jsonl(directory/"annotations.jsonl")
    prompts=v1.read_jsonl(directory/"prompts.jsonl")
    by_p={r["scene_id"]:r for r in prompts}
    by_pred=defaultdict(list)
    for p in pred:by_pred[p["scene_id"]].append(p)
    rows=[]
    for a in labels:
        scene=a["scene_id"];p=by_p[scene]
        rgb=np.asarray(Image.open(directory/p["image"]).convert("RGB"))
        vis=np.asarray(Image.open(directory/a["visible_mask"]))>0
        diag=diagnostics(rgb,p["prompt"],vis)
        for r in by_pred[scene]:
            point=(int(r["x"]),int(r["y"]))
            hit,pixels,norm=v1.point_metrics(point,tuple(a["target_point_xy"]),vis)
            if hit:failure="hit"
            elif not diag["component_count"]:failure="no_components"
            elif diag["oracle_candidate_point_hit"]:failure="available_candidate_not_selected"
            else:failure="no_candidate_point_hit"
            rows.append({**r,"split":split,"base_id":a["base_id"],"ref":a["ref"],"condition":a["condition"],
                         "target_shape":a["target_shape"],"target_color":a["target_color"],
                         **{k:a[k] for k in ORDER},"visible_fraction":a["visible_fraction"],
                         "hit":hit,"pixel_error":pixels,"normalized_error":norm,**diag,"failure":failure})
    if len(rows)!=len(labels)*len(METHODS):raise ValueError("prediction count mismatch")
    write_csv(out/f"{split}_scores.csv",rows)
    # Retain compact exact regeneration manifests; bulk rasters regenerated via run.sh.
    for name in ("prompts.jsonl","annotations.jsonl"):
        (out/f"{split}_{name}").write_bytes((directory/name).read_bytes())
    print(split,"scored",len(rows))

def paired_stats():
    out=ROOT/"results"
    with (out/"test_scores.csv").open(newline="") as f:rows=list(csv.DictReader(f))
    grouped=defaultdict(dict)
    for r in rows:grouped[(r["method"],int(r["ref"]),r["base_id"])][r["condition"]]=int(r["hit"])
    boot_rng=np.random.default_rng(CONFIG["bootstrap_seed"])
    by_method={}
    effects=[]
    for name in METHODS:
        refs=[];ids=[];mat=[]
        for method,ref,bid in sorted(grouped):
            if method!=name:continue
            refs.append(ref);ids.append(bid);mat.append([grouped[(method,ref,bid)]["".join(map(str,b))] for b in BITS])
        by_method[name]={"ref":np.array(refs),"ids":ids,"mat":np.asarray(mat,dtype=float)}
    assert by_method[METHODS[0]]["ids"]==by_method[METHODS[1]]["ids"]
    bitarray=np.array(BITS)
    strata={"all":np.arange(len(by_method[METHODS[0]]["ids"]))}
    for shape in v1.SHAPES:
        strata[shape]=np.array([i for i,ref in enumerate(by_method[METHODS[0]]["ref"]) if v1.COMBOS[ref][1]==shape])
    def boot(values,indices,refarr):
        # Stratify by original reference, resampling whole correlated base layouts.
        n=CONFIG["bootstrap_replicates"]
        groups=[indices[refarr[indices]==r] for r in sorted(set(refarr[indices]))]
        resampled=np.concatenate([boot_rng.choice(g,size=(n,len(g)),replace=True) for g in groups],axis=1)
        interval=np.percentile(values[resampled].mean(axis=1),[2.5,97.5])
        return float(values[indices].mean()),float(interval[0]),float(interval[1])
    refvec=by_method[METHODS[0]]["ref"]
    for shape,indices in strata.items():
        for name in METHODS:
            mat=by_method[name]["mat"]
            for i,factor in enumerate(ORDER):
                values=mat[:,bitarray[:,i]==1].mean(1)-mat[:,bitarray[:,i]==0].mean(1)
                avg,lo,hi=boot(values,indices,refvec)
                effects.append({"method":name,"stratum":shape,"effect":factor,"type":"main","bases":len(indices),"difference":avg,"ci_low":lo,"ci_high":hi})
            for i,j in itertools.combinations(range(4),2):
                vals=[mat[:,(bitarray[:,i]==a)&(bitarray[:,j]==b)].mean(1) for a,b in ((1,1),(1,0),(0,1),(0,0))]
                avg,lo,hi=boot(vals[0]-vals[1]-vals[2]+vals[3],indices,refvec)
                effects.append({"method":name,"stratum":shape,"effect":ORDER[i]+"×"+ORDER[j],"type":"interaction","bases":len(indices),"difference":avg,"ci_low":lo,"ci_high":hi})
        delta=by_method[METHODS[1]]["mat"]-by_method[METHODS[0]]["mat"]
        avg,lo,hi=boot(delta.mean(1),indices,refvec)
        effects.append({"method":"bank_minus_v1","stratum":shape,"effect":"all_variants","type":"paired_method","bases":len(indices),"difference":avg,"ci_low":lo,"ci_high":hi})
        for i,factor in enumerate(ORDER):
            for bit in (0,1):
                avg,lo,hi=boot(delta[:,bitarray[:,i]==bit].mean(1),indices,refvec)
                effects.append({"method":"bank_minus_v1","stratum":shape,"effect":factor+"="+str(bit),"type":"paired_method","bases":len(indices),"difference":avg,"ci_low":lo,"ci_high":hi})
    write_csv(out/"paired_effects.csv",effects)
    summaries=[]
    for split in ("dev","test"):
        with (out/f"{split}_scores.csv").open(newline="") as f:series=list(csv.DictReader(f))
        for method in METHODS:
            for shape in ("all",*v1.SHAPES):
                for condition in ("all",*["".join(map(str,b)) for b in BITS]):
                    sub=[r for r in series if r["method"]==method and (shape=="all" or r["target_shape"]==shape) and (condition=="all" or r["condition"]==condition)]
                    failures={x:sum(r["failure"]==x for r in sub) for x in ("no_components","available_candidate_not_selected","no_candidate_point_hit")}
                    summaries.append({"split":split,"method":method,"shape":shape,"condition":condition,
                                      "n":len(sub),"hits":sum(int(r["hit"]) for r in sub),"hit_rate":sum(int(r["hit"]) for r in sub)/len(sub),
                                      "mean_norm_error":float(np.mean([float(r["normalized_error"]) for r in sub])),
                                      "median_norm_error":float(np.median([float(r["normalized_error"]) for r in sub])),
                                      "candidate_point_recall":float(np.mean([int(r["oracle_candidate_point_hit"]) for r in sub])),
                                      "mean_component_coverage":float(np.mean([float(r["target_component_coverage"]) for r in sub])),**failures})
    write_csv(out/"summary.csv",summaries)
    meta={"python":platform.python_version(),"system":platform.system(),"arch":platform.machine(),
          "numpy":np.__version__,"scipy":scipy.__version__,"pillow":PIL.__version__,"config":CONFIG}
    (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("Summary", [r for r in summaries if r["split"]=="test" and r["shape"]==r["condition"]=="all"])
    print("Paired main effects", [r for r in effects if r["stratum"]=="all" and r["type"]=="main"])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=("generate","predict","score","summarize"))
    parser.add_argument("--split",choices=("dev","test"))
    args=parser.parse_args()
    if args.step=="summarize":paired_stats()
    elif args.split:{"generate":generate,"predict":predict_split,"score":score_split}[args.step](args.split)
    else:parser.error("--split is required")
if __name__=="__main__":main()
