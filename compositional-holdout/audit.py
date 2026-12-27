"""Independently score archived predictions and check heldout image inventory."""
import argparse
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import study as s

def read(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))

def audit(out):
    inv=read(out/"inventory.csv")
    pred=read(out/"predictions.csv")
    scores=read(out/"scores.csv")
    summaries=read(out/"summary.csv")
    assert len(inv)==1728 and len(pred)==len(scores)==3456 and len(summaries)==8
    imgs={"train":set(),"test":set()}; labels={};groups=defaultdict(list)
    train_seen=defaultdict(set); pair_matches=defaultdict(dict)
    for row in inv:
        fold=int(row["fold"]);condition=row["condition"];shift=condition=="shifted"
        assert condition in ("clean","shifted")
        pairs=tuple(map(tuple,json.loads(row["pairs"])))
        allowed={(c,k) for c in range(6) for k in range(3) if k!=(c+fold)%3}
        assert len(pairs)==len(set(pairs))==4
        split=row["split"]; variant=row["variant"]
        if split=="train":
            raw,rep=row["base"].split("-")
            pair=(int(raw[0]),int(raw[1]))
            assert variant=="train" and pairs[0]==pair and set(pairs)<=allowed
            train_seen[fold].update(pairs)
            rgb,masks=s.render(1,fold,pair,int(rep),pairs,shift)
        else:
            rawfold,raw,rep=row["base"].split("-")
            pair=(int(raw[0]),int(raw[1]))
            assert fold==int(rawfold) and pair not in allowed
            assert set(pairs[1:])<=allowed
            assert (pairs[0] not in allowed)==(variant=="heldout")
            assert pairs[0][1]==pair[1] and pairs[1][0]==pairs[0][0]
            assert pairs[2][1]==pairs[0][1] and pairs[2][0]!=pairs[0][0]
            rgb,masks=s.render(2,fold,pair,int(rep),pairs,shift)
            key=(row["base"],condition,variant)
            assert key not in labels
            labels[key]=(pairs[0],masks[0],int(any(masks[0][y,x] for (x,y),_ in s.candidates(rgb))))
            pair_matches[(row["base"],condition)][variant]=(rgb,masks)
        assert s.digest(rgb)==row["image_sha256"] and row["image_sha256"] not in imgs[split]
        imgs[split].add(row["image_sha256"])
    assert len(imgs["train"])==len(imgs["test"])==864 and not imgs["train"]&imgs["test"]
    assert all(len(v)==12 for v in train_seen.values()) and len(train_seen)==3
    assert len(pair_matches)==432
    for pair in pair_matches.values():
        assert set(pair)=={"heldout","familiar"}
        (a,am),(b,bm)=pair["heldout"],pair["familiar"]
        assert all(np.array_equal(i,j) for i,j in zip(am,bm))
        assert np.array_equal(a[~(am[0]|am[1])],b[~(am[0]|am[1])])
    expected={(*key,method) for key in labels for method in s.METHODS}
    index={}
    for p,r in zip(pred,scores,strict=True):
        assert all(r[k]==v for k,v in p.items())
        key=(p["layout"],p["condition"],p["variant"])
        method=p["method"]; fullkey=(*key,method)
        assert fullkey in expected and fullkey not in index
        (c,sh),mask,oracle=labels[key]
        assert p["color"]==s.COLORS[c] and p["shape"]==s.SHAPES[sh] and int(p["fold"])==int(key[0][0])
        x,y=int(p["x"]),int(p["y"])
        abstain=(x,y)==(-1,-1)
        assert abstain or (0<=x<s.g.SIZE and 0<=y<s.g.SIZE)
        hit=int(not abstain and bool(mask[y,x]))
        assert int(r["hit"])==hit and int(r["abstain"])==int(abstain) and int(r["candidate_oracle"])==oracle
        assert abstain==(method=="observed_joint" and key[-1]=="heldout")
        index[fullkey]=hit
        groups[(method,key[1])].append(r)
    assert set(index)==expected
    summary_keys=set()
    for row in summaries:
        method,condition=row["method"],row["condition"]
        assert (method,condition) not in summary_keys;summary_keys.add((method,condition))
        data=groups[method,condition];lookup=defaultdict(dict)
        for r in data:lookup[r["layout"]][r["variant"]]=int(r["hit"])
        assert len(lookup)==216 and all(set(v)=={"heldout","familiar"} for v in lookup.values())
        values=Counter((v["familiar"],v["heldout"]) for v in lookup.values())
        assert int(row["n"])==216
        assert int(row["familiar_hits"])==values[1,1]+values[1,0]
        assert int(row["heldout_hits"])==values[1,1]+values[0,1]
        assert int(row["heldout_only"])==values[0,1] and int(row["familiar_only"])==values[1,0]
        assert abs(float(row["heldout_minus_familiar_pp"])-100*(values[0,1]-values[1,0])/216)<1e-6
        for v in ("heldout","familiar"):
            assert int(row[v+"_abstentions"])==sum(int(r["abstain"]) for r in data if r["variant"]==v)
        # Recompute each draw with whole-pair differences by fixed sorted stratum.
        ids=sorted(lookup)
        delta=[[lookup[k]["heldout"]-lookup[k]["familiar"] for k in ids[i:i+12]] for i in range(0,216,12)]
        draws=np.random.default_rng(2026122722).integers(0,12,size=(2000,18,12))
        sampled=[sum(delta[i][j] for i,idx in enumerate(draw) for j in idx)/216 for draw in draws]
        lo,hi=np.percentile(sampled,[2.5,97.5])*100
        assert abs(lo-float(row["paired_low_pp"]))<1e-6 and abs(hi-float(row["paired_high_pp"]))<1e-6
    print("1728 unique regenerated RGB hashes; 432 paired scenes; 3456 scored predictions; eight independently aggregated summaries")
    print("Target-available oracle:",Counter((k[1],k[2],v[2]) for k,v in labels.items()))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);audit(p.parse_args().out)
