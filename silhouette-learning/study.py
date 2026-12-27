"""Train-only shape classification on synthetic exact visible masks."""
from pathlib import Path
import csv
import hashlib
import json
import math
import platform
import sys
import warnings
import numpy as np
import PIL
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from grounding import SHAPES, TEMPLATES, intersection_over_union, normalized_mask, shape_mask

CONDITIONS = ("clean", "vertical", "horizontal", "diagonal")
VECTORS = ((1,0), (0,1), (1,1))
def digest(mask):
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()

def cut(mask, direction, sign, desired):
    ys, xs = np.where(mask)
    dx, dy = direction
    proj = sign*(dx*xs+dy*ys)
    options = [(abs(np.mean(proj<=t)-desired), int(t)) for t in np.unique(proj)[:-1]]
    threshold = min(options)[1]
    visible = mask.copy()
    removed = proj <= threshold
    visible[ys[removed],xs[removed]]=False
    return visible

def generate(seed, count, used):
    rng=np.random.default_rng(seed)
    out=[]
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
            masks=[full]+[cut(full,direction, int(rng.choice([-1,1])),float(rng.uniform(.25,.40))) for direction in VECTORS]
            assert all(m.any() and np.all(m<=full) for m in masks)
            out.append((shape,i,key,[(normalized_mask(m),float(m.sum()/full.sum())) for m in masks]))
    return out

def train(data, augment):
    X,y=[],[]
    for label,_,_,variants in data:
        for index in (0,1 if augment else 0):
            X.append(variants[index][0].ravel())
            y.append(label)
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        model = LogisticRegression(C=1,solver="lbfgs",tol=1e-6,max_iter=3000).fit(np.asarray(X),y)
    return model

def template(mask):
    return max(SHAPES,key=lambda s:intersection_over_union(mask,TEMPLATES[s]))

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
def run(output):
    output.mkdir(parents=True,exist_ok=False)
    used=set()
    training=generate(872310,200,used)
    train_ids=set(used)
    with threadpool_limits(limits=1):
        clean=train(training,False)
        augmented=train(training,True)
        test=generate(872311,120,used)
        test_ids={r[2] for r in test}
        assert len(train_ids)==600 and len(test_ids)==360 and not train_ids&test_ids
        masks=np.asarray([m.ravel() for _,_,_,v in test for m,_ in v])
        p_clean=clean.predict(masks)
        p_aug=augmented.predict(masks)
    train_features={digest(v[j][0]) for _,_,_,v in training for j in (0,1)}
    rows=[]
    for idx,(label,i,key,v) in enumerate(test):
        for j,(mask,frac) in enumerate(v):
            t=idx*4+j
            rows.append(dict(shape=label,layout=i,full_mask_sha256=key,condition=CONDITIONS[j],
                             visible_fraction=round(frac,8),normalized_seen=int(digest(mask) in train_features),
                             canonical=template(mask),clean_only=str(p_clean[t]),vertical_augmented=str(p_aug[t])))
    write_csv(output/"predictions.csv",rows)
    summary=[];confusions=[]
    rng=np.random.default_rng(872312)
    for condition in CONDITIONS:
        rr=[r for r in rows if r["condition"]==condition]
        differences=np.array([(r["vertical_augmented"]==r["shape"])-(r["clean_only"]==r["shape"]) for r in rr]).reshape(3,120)
        bs=np.stack([differences[i,rng.integers(0,120,size=(2000,120))].mean(axis=1) for i in range(3)]).mean(axis=0)
        lo,hi=np.quantile(bs,[.025,.975])
        summary.append(dict(condition=condition,n=len(rr),canonical_correct=sum(r["canonical"]==r["shape"] for r in rr),
            clean_correct=sum(r["clean_only"]==r["shape"] for r in rr),augmented_correct=sum(r["vertical_augmented"]==r["shape"] for r in rr),
            gains=int((differences==1).sum()),losses=int((differences==-1).sum()),delta_pp=round(100*differences.mean(),6),
            low_pp=round(100*lo,6),high_pp=round(100*hi,6),normalized_seen=sum(r["normalized_seen"] for r in rr),
            visible_min=min(r["visible_fraction"] for r in rr),visible_max=max(r["visible_fraction"] for r in rr)))
        for model in ("canonical","clean_only","vertical_augmented"):
            for truth in SHAPES:
                for pred in SHAPES:
                    confusions.append(dict(condition=condition,model=model,truth=truth,prediction=pred,
                        n=sum(r["shape"]==truth and r[model]==pred for r in rr)))
    write_csv(output/"summary.csv",summary);write_csv(output/"confusion.csv",confusions)
    meta=dict(training_bases=len(training),test_bases=len(test),train_records_per_model=1200,test_records=len(rows),
            full_mask_cross_split_overlap=len(train_ids&test_ids),python=platform.python_version(),numpy=np.__version__,
            scipy=scipy.__version__,pillow=PIL.__version__,sklearn=sklearn.__version__,architecture=platform.machine(),
            model_iterations=[int(clean.n_iter_[0]),int(augmented.n_iter_[0])])
    (output/"metadata.json").write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"results")
