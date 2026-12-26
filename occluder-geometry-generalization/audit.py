"""Independent retained artifact audit, direct mask membership and integer centroid oracle."""
import argparse,csv,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from experiment import load_source,prior_index,GEOMETRIES,ALTERNATES,APPEARANCES,METHODS
def sha(b):return hashlib.sha256(b).hexdigest()
def lines(path):return [json.loads(x) for x in path.read_text().splitlines()]
def table(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))
def nearest(mask):
    ys,xs=np.nonzero(mask); n=len(xs); sx=int(xs.sum());sy=int(ys.sum())
    return min(zip(ys.tolist(),xs.tolist()),key=lambda p:((p[1]*n-sx)**2+(p[0]*n-sy)**2,p[0],p[1]))[::-1]
def verify(source,out):
    f,_=load_source(source);out=Path(out);res=out/"results";work=out/"work"
    ann=lines(res/"annotations.jsonl");prompts={r["scene_id"]:r for r in lines(res/"prompts.jsonl")}
    assert len(ann)==len(prompts)==1008
    assert sha((res/"predictions.csv").read_bytes())==(res/"PREDICTIONS.sha256").read_text().split()[0]
    oldimg,oldgeo,counts=prior_index(source)
    assert len({a["image_sha256"] for a in ann})==1008
    assert not {a["image_sha256"] for a in ann}&oldimg
    assert len({a["geometry_sha256"] for a in ann})==72 and not {a["geometry_sha256"] for a in ann}&oldgeo
    pred={(r["scene_id"],r["method"]):r for r in table(res/"predictions.csv")}
    scored={(r["scene_id"],r["method"]):r for r in table(res/"scores.csv")}
    assert len(pred)==len(scored)==3024
    cells=defaultdict(list); pair=defaultdict(dict); refcounts=Counter()
    for a in ann:
        sid=a["scene_id"];p=prompts[sid];g=a["geometry"];app=a["appearance"]
        full=np.asarray(Image.open(work/a["full_mask"]))>0;vis=np.asarray(Image.open(work/a["visible_mask"]))>0
        rgb=np.asarray(Image.open(work/p["image"]).convert("RGB"))
        assert sha(rgb.tobytes())==a["image_sha256"]
        assert sha(full.astype("uint8").tobytes())==a["full_sha256"] and sha(vis.astype("uint8").tobytes())==a["visible_sha256"]
        assert vis.any() and not np.any(vis&~full)
        tar=a["objects"][0];exact=f.v1.shape_mask(tar["shape"],*tar["center"],tar["radius"],tar["angle_rad"])
        assert np.array_equal(full,exact)
        assert nearest(vis)==tuple(a["target_point_xy"])
        ys,xs=np.where(full);xf=float(xs.mean());yf=float(ys.mean())
        if g=="none":assert np.array_equal(vis,full)
        else:
            assert .56<=vis.sum()/full.sum()<=.79
            if g in ALTERNATES:
                d=a["occlusion_parameters"];expected=[]
                for y,x in zip(ys.tolist(),xs.tolist()):
                    val={"horizontal_edge":lambda:y,"diagonal_plus":lambda:x+y,"diagonal_minus":lambda:x-y,
                         "central_band":lambda:abs(y-yf),"central_disk":lambda:(x-xf)**2+(y-yf)**2}[g]()
                    covered=val<=d["threshold"] if d["side_le"] else val>=d["threshold"]
                    expected.append(not covered)
                assert np.array_equal(vis[ys,xs],expected)
            else:
                covered=full&~vis
                xcov=np.where(covered)[1];xvis=np.where(vis)[1]
                assert xcov.max()<xvis.min() or xcov.min()>xvis.max()
        for o in a["objects"][1:]:
            dm=f.v1.shape_mask(o["shape"],*o["center"],o["radius"],o["angle_rad"])
            assert not np.any(full&dm)
            base=p["image"].replace(f"{app}-{g}",f"{app}-none")
            baseline=np.asarray(Image.open(work/base).convert("RGB"))
            assert np.array_equal(rgb[dm],baseline[dm])
        assert int(vis.sum())/int(full.sum())==a["visible_fraction"]
        assert len({(o["color"],o["shape"]) for o in a["objects"]})==8
        assert any(o["color"]==tar["color"] and o["shape"]!=tar["shape"] for o in a["objects"][1:])
        assert any(o["shape"]==tar["shape"] and o["color"]!=tar["color"] for o in a["objects"][1:])
        refcounts[(a["ref"],g,app)]+=1
        row={}
        for m in METHODS:
            r=pred[sid,m];s=scored[sid,m];x,y=int(r["x"]),int(r["y"])
            assert 0<=x<128 and 0<=y<128
            hit=int(vis[y,x]);assert int(s["hit"])==hit
            assert math.isclose(float(s["normalized_error"]),math.hypot(x-a["target_point_xy"][0],y-a["target_point_xy"][1])/math.hypot(127,127),rel_tol=1e-12,abs_tol=1e-12)
            row[m]=hit
        pair[sid]=row;cells[g].append(row)
    assert len(refcounts)==18*7*2 and set(refcounts.values())=={4}
    summaries={r["scope"]:r for r in table(res/"summary.csv")}
    # Independent selectors based on annotation labels, not score-table metadata.
    groups={"all":ann,"alternate_primary":[a for a in ann if a["geometry"] in ALTERNATES]}
    for g in GEOMETRIES:
        groups["geometry_"+g]=[a for a in ann if a["geometry"]==g]
        for app in APPEARANCES:groups[f"{g}_{app}"]=[a for a in ann if a["geometry"]==g and a["appearance"]==app]
    for sh in ("circle","square","triangle"):groups["alternate_"+sh]=[a for a in ann if a["geometry"] in ALTERNATES and a["target_shape"]==sh]
    for app in APPEARANCES:groups["alternate_"+app]=[a for a in ann if a["geometry"] in ALTERNATES and a["appearance"]==app]
    assert set(groups)==set(summaries)
    for scope,aa in groups.items():
        rows=[pair[a["scene_id"]] for a in aa];s=summaries[scope]
        assert len(rows)==int(s["scenes"])
        for m in METHODS:assert sum(r[m] for r in rows)==int(s[m])
        gains=sum(r["partial_bank"]==1 and r["rotation_bank"]==0 for r in rows);losses=sum(r["partial_bank"]==0 and r["rotation_bank"]==1 for r in rows)
        assert (gains,losses)==(int(s["gains"]),int(s["losses"]))
        assert (gains-losses)/len(rows)==float(s["delta"])
    print("Audit PASS: 1008 image/full/visible hashes, 72 fresh geometry digests, balanced references, exact target reconstruction and direct geometry membership, unchanged distractors, integer centroid reference, 3024 point hits/errors, 28 paired summary strata.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",required=True);p.add_argument("--output",required=True);a=p.parse_args();verify(a.source,a.output)
