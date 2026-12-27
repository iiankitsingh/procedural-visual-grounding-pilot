"""Retrospective empirical confidence calibration for the frozen fictional benchmark."""
import argparse
import csv
from collections import defaultdict
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import scipy
import PIL

ROOT=Path(__file__).resolve().parents[1]
CONDS=('clean','rotate','shift','joint')
VARIANTS=('present','removed','wrong_shape','wrong_color')
ESTIMATORS=('constant','iou','margin')
TRAIN=('mixed','clean')
EDGES={'iou':tuple(map(F,('0','.5','.6','.7','.8','.9','1'))),'margin':tuple(map(F,('-1','-.5','-.25','0','.25','.5','1')))}
PREVALENCES=(F(1,4),F(1,2),F(3,4))
BOOT=202612272301


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_sources(root):
    source=root/'absent-object-abstention'
    fingerprints={'FROZEN.sha256':'0cb87120ad3fd55b6346cd9aafe5b2367868b29898be33407bf5f9787fac9216','ARTIFACTS.sha256':'67423be579dc39e524e335142e47dac04ad2146cc2d36e4eec60b907384bce56'}
    for name,digest in fingerprints.items():
        p=source/name
        if sha(p)!=digest:raise ValueError(f'Changed source manifest {name}')
        for line in p.read_text().splitlines():
            expected,relative=line.split(maxsplit=1)
            if sha(source/relative)!=expected:raise ValueError(f'Changed archived artifact: {relative}')
    if (np.__version__,scipy.__version__,PIL.__version__)!=('2.3.5','1.17.0','13.0.0'):raise ValueError('Expected pinned source renderer dependencies')
    spec=importlib.util.spec_from_file_location('abstention_frozen',source/'experiment.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.load_source(root)
    return source/'results',module


def read_csv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def read_jsonl(path):return [json.loads(x) for x in path.read_text().splitlines()]

def collect(result,exp,split):
    annotations=read_jsonl(result/f'{split}_annotations.jsonl')
    predictions=read_csv(result/f'{split}_raw_predictions.csv')
    prompts=read_jsonl(result/f'{split}_prompts.jsonl')
    pred={r['scene_id']:r for r in predictions}; labels={r['scene_id']:r for r in annotations}; prompt_by={r['scene_id']:r for r in prompts}
    n=576 if split=='dev' else 1152
    if len(predictions)!=n or len(annotations)!=n or len(prompts)!=n or len(pred)!=n or set(pred)!=set(labels) or set(pred)!=set(prompt_by):raise ValueError('Missing/duplicate archive rows')
    rows=[];layouts=set();digests=set();expected_reps=2 if split=='dev' else 4
    for ref in range(18):
        for rep in range(expected_reps):
            base=exp.layout(split,ref,rep)
            for condition in CONDS:
                for variant in VARIANTS:
                    _,mask,p,a=exp.render(base,condition,variant)
                    sid=a['scene_id']; original=labels[sid]; evidence=pred[sid]
                    if a!=original or p!=prompt_by[sid]:raise ValueError(f'Archive scene hash/label discrepancy: {sid}')
                    x,y=int(evidence['x']),int(evidence['y']);components=int(evidence['components'])
                    if not (0<=x<128 and 0<=y<128):raise ValueError('Invalid point')
                    row={'scene_id':sid,'layout_id':a['layout_id'],'reference':ref,'condition':condition,'variant':variant,'present':int(a['present']),'hit':int(mask[y,x]),'components':components,'iou':F(evidence['iou']),'margin':F(evidence['margin']),'x':x,'y':y}
                    rows.append(row);layouts.add(a['layout_sha256']);digests.add(a['image_sha256'])
    if len(layouts)!=18*expected_reps or len(digests)!=n:raise ValueError('Duplicate layouts or scene hashes')
    if split=='test':
        old=read_csv(result/'test_decisions.csv');always={r['scene_id']:r for r in old if r['rule']=='always'}
        if len(always)!=n:raise ValueError('Missing old always decisions')
        for row in rows:
            o=always[row['scene_id']]
            for key,value in row.items():
                comparable=F(o[key]) if key in ('iou','margin') else int(o[key]) if isinstance(value,int) else o[key]
                if value!=comparable:raise ValueError(f'Original decision mismatch {key}')
    return rows,layouts,digests


def bucket(row,kind):
    if kind=='constant':return 'constant'
    if row['components']==0:return 'no_component'
    value=row[kind];edges=EDGES[kind]
    if not edges[0]<=value<=edges[-1]:raise ValueError('Score outside fixed bin domain')
    for i in range(len(edges)-1):
        if value<edges[i+1] or i==len(edges)-2:return str(i)
    raise AssertionError('No bin')


def bins(kind):return ['constant'] if kind=='constant' else ['no_component',*map(str,range(len(EDGES[kind])-1))]

def fit(dev):
    lookup={}
    for train in TRAIN:
        rows=dev if train=='mixed' else [r for r in dev if r['condition']=='clean']
        prior=F(sum(r['hit'] for r in rows)+1,len(rows)+2)
        for kind in ESTIMATORS:
            for b in bins(kind):
                members=[r for r in rows if bucket(r,kind)==b];n=len(members);h=sum(r['hit'] for r in members)
                lookup[train,kind,b]=(n,h,F(h+1,n+2) if n else prior)
    return lookup


def probability(lookup,row,train,kind):return lookup[train,kind,bucket(row,kind)][2]

def weight(row,q):return q/F(1,4) if row['present'] else (1-q)/F(3,4)

def pbin(p):return min(9,int(p*10))

def compute_metrics(rows,lookup,train,kind,q):
    weighted=[];fallback=0;no_component=0
    for r in rows:
        n,_,p=lookup[train,kind,bucket(r,kind)];w=weight(r,q);y=r['hit']
        fallback+=n==0;no_component+=r['components']==0
        weighted.append((p,y,w))
    W=sum(w for _,_,w in weighted)
    brier=sum(w*(p-y)**2 for p,y,w in weighted)/W
    mean_p=sum(w*p for p,y,w in weighted)/W;rate=sum(w*y for p,y,w in weighted)/W
    reliability=[];ece=F(0)
    for b in range(10):
        group=[(p,y,w) for p,y,w in weighted if pbin(p)==b]
        bw=sum((w for p,y,w in group),F(0))
        if bw:
            bp=sum(w*p for p,y,w in group)/bw;by=sum(w*y for p,y,w in group)/bw;ece+=bw*abs(bp-by)/W
            reliability.append([b,len(group),str(bw),str(bp),str(by),str(bp-by)])
        else:reliability.append([b,0,'0','','',''])
    return [len(rows),sum(r['present'] for r in rows),sum(r['hit'] for r in rows),str(W),str(mean_p),str(rate),str(mean_p-rate),str(brier),str(ece),fallback,no_component,sum(r[1]>0 for r in reliability)],reliability


def write_csv(path,header,rows):
    with path.open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(header);writer.writerows(rows)


def boot(test,lookup):
    deltas=defaultdict(list)
    for r in test:
        y=r['hit'];a=probability(lookup,r,'mixed','margin');b=probability(lookup,r,'mixed','constant')
        deltas[r['reference'],r['layout_id']].append((a-y)**2-(b-y)**2)
    by_ref=[]
    for ref in range(18):
        vals=[sum(deltas[k])/16 for k in sorted(deltas) if k[0]==ref];assert len(vals)==4 and all(len(deltas[k])==16 for k in deltas if k[0]==ref);by_ref.append(vals)
    point=sum(sum(row) for row in by_ref)/72
    arr=np.asarray(by_ref,dtype=float);rng=np.random.default_rng(BOOT);draws=rng.integers(0,4,size=(3000,18,4));values=arr[np.arange(18)[None,:,None],draws].mean(axis=(1,2));lo,hi=np.quantile(values,[.025,.975])
    return {'draws':3000,'seed':BOOT,'layout_clusters':72,'point_exact':str(point),'point':float(point),'lo95':float(lo),'hi95':float(hi)}


def build(root,out):
    result,exp=verify_sources(root);out.mkdir(parents=True,exist_ok=True)
    dev,dev_layouts,dev_digests=collect(result,exp,'dev');lookup=fit(dev)
    write_csv(out/'lookup.csv',['training','estimator','score_bin','development_n','development_hits','probability_exact'],[[a,b,c,n,h,str(p)] for (a,b,c),(n,h,p) in lookup.items()])
    before=sha(out/'lookup.csv');(out/'LOOKUP.sha256').write_text(f'{before}  lookup.csv\n')
    test,test_layouts,test_digests=collect(result,exp,'test')
    if before!=sha(out/'lookup.csv') or dev_layouts&test_layouts or dev_digests&test_digests:raise ValueError('Lookup changed or split overlap')
    metrics=[];reliability=[]
    for train in TRAIN:
        for kind in ESTIMATORS:
            for q in PREVALENCES:
                for cond in ('all',*CONDS):
                    rows=test if cond=='all' else [r for r in test if r['condition']==cond]
                    values,bins_=compute_metrics(rows,lookup,train,kind,q)
                    key=[train,kind,str(q),'empirical' if q==F(1,4) else 'constructed_weighted',cond]
                    metrics.append([*key,*values]);reliability.extend([*key,*b] for b in bins_)
    key=['training','estimator','presence_mix','scenario','condition']
    write_csv(out/'metrics.csv',[*key,'n','present_n','hit_n','weight_sum','mean_probability_exact','weighted_hit_rate_exact','calibration_gap_exact','brier_exact','ece_exact','empty_training_bin_n','no_component_n','reliability_bins_populated'],metrics)
    write_csv(out/'reliability.csv',[*key,'probability_bin','n','weight_sum','mean_probability_exact','weighted_hit_rate_exact','calibration_gap_exact'],reliability)
    (out/'primary_bootstrap.json').write_text(json.dumps(boot(test,lookup),sort_keys=True,indent=2)+'\n')
    (out/'coverage.json').write_text(json.dumps({'dev_queries':len(dev),'test_queries':len(test),'dev_layouts':len(dev_layouts),'test_layouts':len(test_layouts),'source_scene_hashes_verified':len(dev_digests)+len(test_digests),'source_mask_hashes_verified':len(dev)+len(test),'predictions_per_estimator':len(test),'probability_prediction_coverage':1.0,'lookup_sha256':before},sort_keys=True,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.source,a.out)
