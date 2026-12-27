"""Controlled augmentation direction study; exact synthetic silhouettes only."""
from pathlib import Path
import csv
import json
import math
import platform
import sys
import warnings
from collections import Counter
import numpy as np
import scipy, PIL, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"silhouette-learning"))
from study import SHAPES, shape_mask, normalized_mask, digest, cut, generate as prior_generate
DIRECTIONS=((1,0),(0,1),(1,1),(1,-1),(2,1),(1,2),(2,-1),(1,-2))
CONDITIONS=("clean","vertical","horizontal","diag_pos","diag_neg","oblique_21_pos","oblique_12_pos","oblique_21_neg","oblique_12_neg")
MODELS=("clean_only","vertical_only","diverse")
def generate(seed,count,used):
    rng=np.random.default_rng(seed)
    result=[]
    for shape in SHAPES:
        for i in range(count):
            while True:
                x,y=(int(z) for z in rng.integers(27,101,size=2))
                radius=int(rng.integers(9,23))
                angle=float(rng.uniform(0,2*math.pi))
                full=shape_mask(shape,x,y,radius,angle)
                key=digest(full)
                if key not in used: break
            used.add(key)
            sign=int(rng.choice([-1,1]));desired=float(rng.uniform(.25,.40))
            masks=[full]+[cut(full,d,sign,desired) for d in DIRECTIONS]
            assert all(m.any() and np.all(m<=full) for m in masks)
            result.append((shape,i,key,[(normalized_mask(m),float(m.sum()/full.sum())) for m in masks]))
    return result
def training_indices(n=240):
    rng=np.random.default_rng(872413)
    return np.concatenate([rng.permutation(np.repeat(np.arange(1,5),n//4)) for _ in SHAPES])
def train(data, indices):
    features=[]; labels=[]
    for (shape,_,_,v),j in zip(data,indices):
        features.extend((v[0][0].ravel(),v[int(j)][0].ravel()))
        labels.extend((shape,shape))
    X=np.asarray(features)
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        model=LogisticRegression(C=1,solver="lbfgs",tol=1e-6,max_iter=3000).fit(X,labels)
    return model,{digest(v.reshape(32,32)) for v in X}
def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n"); w.writeheader(); w.writerows(rows)
def summarize(rows):
    rng=np.random.default_rng(872412)
    summary=[]
    for label,conditions in [("heldout_oblique",CONDITIONS[5:]),("trained_directions",CONDITIONS[1:5])]+[(c,(c,)) for c in CONDITIONS]:
        r=[x for x in rows if x["condition"] in conditions]
        good={model:sum(x[model]==x["shape"] for x in r) for model in MODELS}
        paired=np.asarray([int(x["diverse"]==x["shape"])-int(x["vertical_only"]==x["shape"]) for x in r]).reshape(3,120,len(conditions)).mean(axis=2)
        boot=np.stack([paired[i,rng.integers(0,120,size=(2000,120))].mean(axis=1) for i in range(3)]).mean(axis=0)
        low,high=np.quantile(boot,[.025,.975])
        summary.append(dict(condition=label,n=len(r),clean_correct=good["clean_only"],vertical_correct=good["vertical_only"],
                  diverse_correct=good["diverse"],delta_pp=round(100*paired.mean(),6),low_pp=round(100*low,6),high_pp=round(100*high,6),
                  normalized_seen=sum(x["normalized_seen"] for x in r),gains=sum(x["diverse"]==x["shape"]!=x["vertical_only"] for x in r),
                  losses=sum(x["vertical_only"]==x["shape"]!=x["diverse"] for x in r)))
    return summary
def run(out):
    out.mkdir(parents=True,exist_ok=False)
    used=set();prior_generate(872310,200,used);prior_generate(872311,120,used)
    prior=set(used);training=generate(872410,240,used)
    train_ids={r[2] for r in training}
    choices=training_indices()
    assert len(train_ids)==720 and len(prior)==960 and not train_ids&prior
    with threadpool_limits(limits=1):
        models=[];seen=set()
        for ix in (np.zeros(720,dtype=int),np.ones(720,dtype=int),choices):
            m,h=train(training,ix);models.append(m);seen.update(h)
        test=generate(872411,120,used)
        test_ids={r[2] for r in test}
        assert len(test_ids)==360 and not test_ids&(prior|train_ids)
        X=np.asarray([m.ravel() for _,_,_,v in test for m,_ in v])
        guesses=[m.predict(X) for m in models]
    rows=[]
    for i,(shape,j,key,v) in enumerate(test):
        for k,(mask,frac) in enumerate(v):
            row=dict(shape=shape,layout=j,full_mask_sha256=key,condition=CONDITIONS[k],visible_fraction=round(frac,8),normalized_seen=int(digest(mask) in seen))
            row.update({model:str(g[i*len(CONDITIONS)+k]) for model,g in zip(MODELS,guesses)})
            rows.append(row)
    summary=summarize(rows)
    classes=[]
    for c in CONDITIONS:
        for s in SHAPES:
            rs=[r for r in rows if r["condition"]==c and r["shape"]==s]
            classes.append(dict(condition=c,shape=s,n=len(rs),**{m:sum(r[m]==s for r in rs) for m in MODELS}))
    write_csv(out/"predictions.csv",rows);write_csv(out/"summary.csv",summary);write_csv(out/"class_breakdown.csv",classes)
    counts={s:dict(sorted(Counter(map(int,choices[i*240:(i+1)*240])).items())) for i,s in enumerate(SHAPES)}
    meta=dict(prior_bases=len(prior),training_bases=len(train_ids),test_bases=len(test_ids),train_records_per_model=1440,
              test_records=len(rows),full_mask_overlap=0,training_direction_counts=counts,iterations=[int(m.n_iter_[0]) for m in models],
              python=platform.python_version(),architecture=platform.machine(),numpy=np.__version__,scipy=scipy.__version__,pillow=PIL.__version__,sklearn=sklearn.__version__)
    (out/"metadata.json").write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__": run(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"results")
