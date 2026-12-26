"""Deterministic geometry-only ScreenSpot-Pro audit; standard library only."""
import argparse, csv, hashlib, json, math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from urllib.request import urlopen

REV = "210e78d3844251110bff86c95835ebd37a6930fa"
BASE = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/" + REV + "/"
SCALES = (10, 20, 50, 100, 200, 500, 1000)
FIELDS = ("reachable", "center_hit", "robust_center", "strict_reachable", "strict_center_hit")

def intervals(box, size, scale):
    x1,y1,x2,y2 = box
    w,h = size
    return ((Fraction(x1*scale,w),Fraction(x2*scale,w)),
            (Fraction(y1*scale,h),Fraction(y2*scale,h)))

def outcomes(box, size, scale):
    axes=intervals(box,size,scale)
    center=tuple(math.floor((a+b)/2+Fraction(1,2)) for a,b in axes)
    def inside(c,a,b,strict=False):
        return 0<=c<=scale and (a<c<b if strict else a<=c<=b)
    return (
        all(max(0,math.ceil(a))<=min(scale,math.floor(b)) for a,b in axes),
        all(inside(c,a,b) for c,(a,b) in zip(center,axes)),
        all(inside(c+d,a,b) for c,(a,b) in zip(center,axes) for d in (-1,0,1)),
        all(max(0,math.floor(a)+1)<=min(scale,math.ceil(b)-1) for a,b in axes),
        all(inside(c,a,b,True) for c,(a,b) in zip(center,axes)),
    )

def float_outcomes(box,size,scale):
    x1,y1,x2,y2=box
    w,h=size
    axes=((x1*scale/w,x2*scale/w),(y1*scale/h,y2*scale/h))
    center=tuple(math.floor((a+b)/2+0.5) for a,b in axes)
    return (
        all(max(0,math.ceil(a))<=min(scale,math.floor(b)) for a,b in axes),
        all(0<=c<=scale and a<=c<=b for c,(a,b) in zip(center,axes)),
        all(0<=c+d<=scale and a<=c+d<=b for c,(a,b) in zip(center,axes) for d in (-1,0,1)),
        all(max(0,math.floor(a)+1)<=min(scale,math.ceil(b)-1) for a,b in axes),
        all(0<=c<=scale and a<c<b for c,(a,b) in zip(center,axes)),
    )

def valid(box,size):
    w,h=size;x1,y1,x2,y2=box
    return all(type(v)==int for v in box+size) and w>0 and h>0 and 0<=x1<x2<=w and 0<=y1<y2<=h

def run(data,out, manifest):
    out.mkdir(parents=True,exist_ok=True)
    totals=defaultdict(lambda:[0]*6); invalid=[]; disagreements=[]; ids=set()
    for item in manifest:
        file=data/item["path"]
        raw=file.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==item["sha256"], item["path"]
        rows=json.loads(raw)
        assert len(rows)==item["count"]
        for row in rows:
            ident=row["id"]
            assert ident not in ids
            ids.add(ident)
            box,size=row["bbox"],row["img_size"]
            if not valid(box,size):
                invalid.append({"id":ident,"bbox":box,"img_size":size,"reason":"not wholly in bounds or malformed"})
                continue
            for s in SCALES:
                x=outcomes(box,size,s); y=float_outcomes(box,size,s)
                if x!=y: disagreements.append({"id":ident,"scale":s,"exact":x,"float":y})
                for kind,group in (("all","all"),("file",item["path"]),("ui_type",row["ui_type"]),("group",row["group"])):
                    t=totals[(kind,group,s)]; t[0]+=1
                    for i,v in enumerate(x,1):t[i]+=int(v)
    assert len(ids)==sum(x["count"] for x in manifest)
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(("stratum","value","scale","n")+FIELDS)
        for key,vals in sorted(totals.items()):w.writerow((*key,*vals))
    # Sensitivity for the one invalid source rectangle: clip to visible image.
    clipped=[]
    for r in invalid:
        x1,y1,x2,y2=r["bbox"];w,h=r["img_size"]
        box=[max(0,x1),max(0,y1),min(w,x2),min(h,y2)]
        if valid(box,[w,h]):
            clipped.append({"id":r["id"],"outcomes":{str(s):dict(zip(FIELDS,outcomes(box,[w,h],s))) for s in SCALES}})
    report={"revision":REV,"raw_records":len(ids),"valid_records":len(ids)-len(invalid),"invalid":invalid,
            "clipping_sensitivity":clipped,"float_disagreement_count":len(disagreements),"float_disagreements":disagreements}
    (out/"audit.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--download",action="store_true")
    a=p.parse_args();m=json.loads(Path(__file__).with_name("source-manifest.json").read_text())
    if a.download:
        for item in m:
            path=a.data/item["path"];path.parent.mkdir(parents=True,exist_ok=True)
            raw=urlopen(BASE+item["path"],timeout=40).read()
            if hashlib.sha256(raw).hexdigest()!=item["sha256"]:raise ValueError("Source hash mismatch")
            path.write_bytes(raw)
    run(a.data,a.output,m)

if __name__=="__main__": main()
