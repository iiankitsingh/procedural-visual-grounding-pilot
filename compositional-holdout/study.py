"""Strict image-level composition holdout with matched familiar controls."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import grounding as g

COLORS=tuple(g.COLORS)
SHAPES=tuple(g.SHAPES)
PAIRS=tuple((c,s) for c in range(6) for s in range(3))
METHODS=("marginal","additive","observed_joint","classical")
SEED=2026122721

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def permitted(fold):
    return tuple(p for p in PAIRS if p[1] != (p[0]+fold)%3)

def rng(split,fold,pair,rep,stream=0):
    return np.random.default_rng(np.random.SeedSequence([SEED,split,fold,*pair,rep,stream]))

def choose(r,seq):
    return seq[int(r.integers(len(seq)))]

def train_pairs(fold,pair,rep):
    r=rng(1,fold,pair,rep)
    allowed=permitted(fold)
    c,s=pair
    other=choose(r,[p for p in allowed if p[0]==c and p[1]!=s])
    third=choose(r,[p for p in allowed if p[1]==s and p[0]!=c])
    filler=choose(r,[p for p in allowed if p not in (pair,other,third)])
    return (pair,other,third,filler)

def test_pairs(fold,pair,rep):
    r=rng(2,fold,pair,rep)
    allowed=permitted(fold)
    c,s=pair
    familiar=((c+1)%6,s)
    assert familiar in allowed and pair not in allowed
    rshape=choose(r,[j for j in range(3) if (c,j) in allowed and (familiar[0],j) in allowed])
    rival=(c,rshape); rival_f=(familiar[0],rshape)
    third=choose(r,[p for p in allowed if p[1]==s and p[0] not in (c,familiar[0])])
    filler=choose(r,[p for p in allowed if p not in (pair,familiar,rival,rival_f,third)])
    return (pair,rival,third,filler),(familiar,rival_f,third,filler)

def render(split,fold,base,rep,pairs,shift):
    r=rng(split,fold,base,rep,1)
    cells=np.array([[32,32],[96,32],[32,96],[96,96]])[r.permutation(4)]
    centers=cells+r.integers(-6,7,size=(4,2))
    radii=r.integers(11,18,size=4)
    angles=r.uniform(-np.pi/4,np.pi/4,size=4)
    rgb=np.full((g.SIZE,g.SIZE,3),int(r.integers(205,241)),dtype=np.float64)
    masks=[]
    for i,(c,s) in enumerate(pairs):
        m=g.shape_mask(SHAPES[s],*centers[i],int(radii[i]),float(angles[i]) if shift else 0.)
        assert not any(np.any(m&old) for old in masks)
        rgb[m]=g.COLORS[COLORS[c]]
        masks.append(m)
    if shift:
        rgb=rgb*r.uniform(.92,1.08,size=3)+r.normal(0,2,rgb.shape)
    return np.clip(np.rint(rgb),0,255).astype(np.uint8), masks

def candidates(rgb):
    x=rgb.astype(np.float64)
    chroma=(x.max(axis=2)-x.min(axis=2))/np.maximum(x.max(axis=2),1)
    labels,n=ndimage.label(chroma>.22,structure=np.ones((3,3),int))
    out=[]
    for k in range(1,n+1):
        m=labels==k
        if m.sum()<25: continue
        colors=x[m]/np.maximum(x[m].sum(axis=1,keepdims=True),1)
        feat=np.concatenate([colors.mean(axis=0),g.normalized_mask(m).ravel()/32.])
        out.append((g.nearest_centroid(m),feat))
    return out

def design(pair):
    c,s=pair
    row=np.zeros(9)
    row[c]=1.;row[6+s]=1.
    return row

def fit(xs,labels):
    x=np.asarray(xs)
    y=np.asarray(labels)
    color=np.stack([x[y[:,0]==c,:3].mean(axis=0) for c in range(6)])
    shape=np.stack([x[y[:,1]==s,3:].mean(axis=0) for s in range(3)])
    matrix=np.stack([design(p) for p in labels])
    coef=np.linalg.lstsq(matrix,x,rcond=None)[0]
    joint={p:x[(y==p).all(axis=1)].mean(axis=0) for p in set(labels)}
    return color,shape,coef,joint

def predict(rgb,pair,model):
    color,shape,coef,joint=model
    c,s=pair
    cs=candidates(rgb)
    result={}
    for method,proxy in (("marginal",np.concatenate([color[c],shape[s]])),
                         ("additive",design(pair)@coef),
                         ("observed_joint",joint.get(pair))):
        if proxy is None or not cs:
            result[method]=None
        else:
            point,_=min(cs,key=lambda z:float(np.sum((z[1]-proxy)**2)))
            result[method]=point
    result["classical"]=g.predict(rgb,f"Point to the {COLORS[c]} {SHAPES[s]}.","color_shape")[0]
    return result,tuple(p for p,_ in cs)

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)

def summary(rows):
    out=[]
    for method in METHODS:
        for condition in ("clean","shifted"):
            subset=[r for r in rows if r["method"]==method and r["condition"]==condition]
            known={r["layout"]:int(r["hit"]) for r in subset if r["variant"]=="familiar"}
            held={r["layout"]:int(r["hit"]) for r in subset if r["variant"]=="heldout"}
            assert known.keys()==held.keys()
            k=np.array([known[key] for key in sorted(known)])
            h=np.array([held[key] for key in sorted(held)])
            dif=h-k
            # IDs sorted by fold and heldout pair; 12 paired layouts per stratum.
            assert len(dif)==216
            d=dif.reshape(18,12)
            gen=np.random.default_rng(2026122722)
            draws=gen.integers(0,12,size=(2000,18,12))
            samples=np.take_along_axis(d[None,:,:],draws,axis=2).mean(axis=(1,2))
            low,high=np.percentile(samples,[2.5,97.5])
            out.append(dict(method=method,condition=condition,n=len(k),familiar_hits=int(k.sum()),
                            heldout_hits=int(h.sum()),heldout_minus_familiar_pp=round(100*float(dif.mean()),6),
                            paired_low_pp=round(100*float(low),6),paired_high_pp=round(100*float(high),6),
                            heldout_only=int(((h==1)&(k==0)).sum()),familiar_only=int(((k==1)&(h==0)).sum()),
                            heldout_abstentions=sum(r["abstain"] for r in subset if r["variant"]=="heldout"),
                            familiar_abstentions=sum(r["abstain"] for r in subset if r["variant"]=="familiar")))
    return out

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    predictions=[];truths={};oracle={};inventory=[];train_hash=set();test_hash=set()
    train_count=0
    for fold in range(3):
        xs=[];labels=[];train_pairs_seen=set()
        for pair in permitted(fold):
            for rep in range(12):
                pairs=train_pairs(fold,pair,rep)
                assert set(pairs)<=set(permitted(fold))
                train_pairs_seen.update(pairs)
                for shift in (False,True):
                    rgb,masks=render(1,fold,pair,rep,pairs,shift)
                    sha=digest(rgb);assert sha not in train_hash;train_hash.add(sha)
                    cs=candidates(rgb);matched=[]
                    for (px,py),feat in cs:
                        hits=[i for i,mask in enumerate(masks) if mask[py,px]]
                        assert len(hits)==1
                        matched.extend(hits);xs.append(feat);labels.append(pairs[hits[0]])
                    assert sorted(matched)==list(range(4))
                    train_count+=1
                    inventory.append(dict(split="train",fold=fold,base=f"{pair[0]}{pair[1]}-{rep:02}",variant="train",
                                          condition="shifted" if shift else "clean",pairs=json.dumps(pairs,separators=(",",":")),image_sha256=sha))
        assert train_pairs_seen==set(permitted(fold))
        model=fit(xs,labels)
        for pair in sorted(set(PAIRS)-set(permitted(fold))):
            for rep in range(12):
                held,known=test_pairs(fold,pair,rep)
                layout=f"{fold}-{pair[0]}{pair[1]}-{rep:02}"
                for shift in (False,True):
                    condition="shifted" if shift else "clean"
                    a,am=render(2,fold,pair,rep,held,shift)
                    b,bm=render(2,fold,pair,rep,known,shift)
                    assert all(np.array_equal(i,j) for i,j in zip(am,bm))
                    assert np.array_equal(a[~(am[0]|am[1])],b[~(am[0]|am[1])])
                    for variant,rgb,masks,pairs in (("heldout",a,am,held),("familiar",b,bm,known)):
                        sha=digest(rgb)
                        assert sha not in train_hash and sha not in test_hash
                        test_hash.add(sha)
                        key=(layout,condition,variant)
                        truths[key]=masks[0]
                        pred,cs=predict(rgb,pairs[0],model)
                        oracle[key]=int(any(masks[0][y,x] for x,y in cs))
                        inventory.append(dict(split="test",fold=fold,base=layout,variant=variant,condition=condition,
                                              pairs=json.dumps(pairs,separators=(",",":")),image_sha256=sha))
                        for method,pt in pred.items():
                            predictions.append(dict(layout=layout,fold=fold,condition=condition,variant=variant,method=method,
                                                    color=COLORS[pairs[0][0]],shape=SHAPES[pairs[0][1]],
                                                    x=-1 if pt is None else pt[0],y=-1 if pt is None else pt[1]))
    assert not train_hash.intersection(test_hash)
    write_csv(out/"inventory.csv",inventory)
    write_csv(out/"predictions.csv",predictions)
    # Evaluation pass uses recorded predictions and original target masks, never the model.
    with (out/"predictions.csv").open() as f: saved=list(csv.DictReader(f))
    rows=[]
    for r in saved:
        key=(r["layout"],r["condition"],r["variant"])
        x,y=int(r["x"]),int(r["y"])
        hit=int(x>=0 and y>=0 and truths[key][y,x])
        rows.append({**r,"hit":hit,"abstain":int(x<0),"candidate_oracle":oracle[key]})
    assert len(rows)==864*len(METHODS) and train_count==864
    write_csv(out/"scores.csv",rows);write_csv(out/"summary.csv",summary(rows))
    print(train_count,len(truths),len(rows))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
