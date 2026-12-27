"""Independent exact aggregation oracle for archived synthetic calibration inputs."""
import argparse
from bisect import bisect_right
from collections import Counter,defaultdict
import csv
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def read_csv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def checked_sources(root):
    src=root/'absent-object-abstention'
    assert digest(src/'FROZEN.sha256')=='0cb87120ad3fd55b6346cd9aafe5b2367868b29898be33407bf5f9787fac9216'
    assert digest(src/'ARTIFACTS.sha256')=='67423be579dc39e524e335142e47dac04ad2146cc2d36e4eec60b907384bce56'
    for manifest in ('FROZEN.sha256','ARTIFACTS.sha256'):
        for line in (src/manifest).read_text().splitlines():
            expected,path=line.split(maxsplit=1);assert digest(src/path)==expected
    spec=importlib.util.spec_from_file_location('independent_archived_renderer',src/'experiment.py');renderer=importlib.util.module_from_spec(spec);spec.loader.exec_module(renderer);renderer.load_source(root)
    return src/'results',renderer

def restore(source,renderer,split):
    # Iterate original annotation order, independently recover point-label relationship from original renderer.
    raw=read_csv(source/f'{split}_raw_predictions.csv');pred={x['scene_id']:x for x in raw}
    labels=[json.loads(line) for line in (source/f'{split}_annotations.jsonl').read_text().splitlines()]
    assert len(raw)==len(pred)==len(labels)
    out=[];groups=defaultdict(set);images=set();layouts=set()
    for a in labels:
        sid=a['scene_id']; b=pred.pop(sid);base=renderer.layout(split,int(a['reference']),int(a['replicate']))
        rgb,mask,_,r=renderer.render(base,a['condition'],a['variant'])
        assert hashlib.sha256(rgb.tobytes()).hexdigest()==a['image_sha256']
        assert hashlib.sha256(mask.astype('uint8').tobytes()).hexdigest()==a['visible_sha256']
        assert r['layout_sha256']==a['layout_sha256'] and int(mask.sum())==a['visible_area']
        x,y=int(b['x']),int(b['y']);correct=int(mask[y,x]);present=int(a['present']);assert present in (0,1) and (present or not correct)
        groups[a['layout_id']].add((a['condition'],a['variant']));images.add(a['image_sha256']);layouts.add(a['layout_sha256'])
        out.append({'sid':sid,'reference':int(a['reference']),'layout':a['layout_id'],'condition':a['condition'],'present':present,'y':correct,'components':int(b['components']),'iou':Fraction(b['iou']),'margin':Fraction(b['margin']),'x':x,'yy':y})
    assert not pred
    assert all(g=={(c,v) for c in ('clean','rotate','shift','joint') for v in ('present','removed','wrong_shape','wrong_color')} for g in groups.values())
    expected=576 if split=='dev' else 1152
    assert len(out)==len(images)==expected and len(groups)==len(layouts)==expected//16
    if split=='test':
        original={r['scene_id']:r for r in read_csv(source/'test_decisions.csv') if r['rule']=='always'}
        for r in out:
            o=original[r['sid']];assert all(r[k]==int(o[v]) for k,v in [('present','present'),('y','hit'),('components','components'),('x','x'),('yy','y'),('reference','reference')]);assert o['condition']==r['condition'] and o['layout_id']==r['layout'];assert all(Fraction(o[k])==r[k] for k in ('iou','margin'))
        assert len(original)==len(out)
    return out,images,layouts

def category(r,kind):
    if kind=='constant':return 'constant'
    if not r['components']:return 'no_component'
    edges={'iou':[Fraction(0),Fraction(1,2),Fraction(3,5),Fraction(7,10),Fraction(4,5),Fraction(9,10),Fraction(1)],'margin':[Fraction(-1),Fraction(-1,2),Fraction(-1,4),Fraction(0),Fraction(1,4),Fraction(1,2),Fraction(1)]}[kind]
    return str(min(5,bisect_right(edges,r[kind])-1))

def audit(root,out):
    source,renderer=checked_sources(root);dev,di,dl=restore(source,renderer,'dev');test,ti,tl=restore(source,renderer,'test');assert not di&ti and not dl&tl
    lookup_rows=read_csv(out/'lookup.csv');lookup={};assert len(lookup_rows)==30
    for r in lookup_rows:
        t,k,b=r['training'],r['estimator'],r['score_bin'];assert (t,k,b) not in lookup
        chosen=dev if t=='mixed' else [d for d in dev if d['condition']=='clean']
        own=[d for d in chosen if category(d,k)==b];n=len(own);h=sum(d['y'] for d in own)
        probabil=Fraction(h+1,n+2) if n else Fraction(sum(d['y'] for d in chosen)+1,len(chosen)+2)
        assert n==int(r['development_n']) and h==int(r['development_hits']) and probabil==Fraction(r['probability_exact'])
        lookup[t,k,b]=(probabil,n)
    assert set(lookup)=={(t,k,b) for t in ('mixed','clean') for k in ('constant','iou','margin') for b in (('constant',) if k=='constant' else ('no_component','0','1','2','3','4','5'))}
    assert (out/'LOOKUP.sha256').read_text()==f'{digest(out/"lookup.csv")}  lookup.csv\n'
    metrics=read_csv(out/'metrics.csv');rel=read_csv(out/'reliability.csv');seen=set();expected_keys={(t,k,q,c) for t in ('mixed','clean') for k in ('constant','iou','margin') for q in ('1/4','1/2','3/4') for c in ('all','clean','rotate','shift','joint')};rel_index={(r['training'],r['estimator'],r['presence_mix'],r['condition'],int(r['probability_bin'])):r for r in rel};assert len(rel_index)==len(rel)==900
    for r in metrics:
        t,k,q,c=r['training'],r['estimator'],r['presence_mix'],r['condition'];key=t,k,q,c;assert key in expected_keys and key not in seen;seen.add(key)
        chosen=[x for x in test if c=='all' or x['condition']==c];target_mix=Fraction(q)
        # Normalize relative weights within each class explicitly rather than multiplying by original prevalence fractions.
        present_total=sum(x['present'] for x in chosen);absent_total=len(chosen)-present_total
        assert present_total*4==len(chosen)
        rows=[];empty=0
        for x in chosen:
            prob,n=lookup[t,k,category(x,k)];mass=(target_mix/present_total if x['present'] else (1-target_mix)/absent_total)
            rows.append((prob,x['y'],mass));empty+=not n
        assert sum(w for p,y,w in rows)==1
        pmean=sum(p*w for p,y,w in rows);observed=sum(y*w for p,y,w in rows);brier=sum((p*p-2*p*y+y)*w for p,y,w in rows)
        counts=defaultdict(list)
        for p,y,w in rows:counts[min(9,(10*p.numerator)//p.denominator)].append((p,y,w))
        ece=Fraction(0)
        for b in range(10):
            a=counts[b];saved=rel_index[(*key,b)];assert int(saved['n'])==len(a);mass=sum((w for p,y,w in a),Fraction(0));assert Fraction(saved['weight_sum'])==mass*len(chosen)
            assert saved['scenario']==r['scenario']
            if mass:
                prob=sum(w*p for p,y,w in a);truth=sum(w*y for p,y,w in a);ece+=abs(prob-truth)
                assert Fraction(saved['mean_probability_exact'])==prob/mass;assert Fraction(saved['weighted_hit_rate_exact'])==truth/mass;assert Fraction(saved['calibration_gap_exact'])==(prob-truth)/mass
            else:assert not any(saved[k] for k in ('mean_probability_exact','weighted_hit_rate_exact','calibration_gap_exact'))
        assert r['scenario']==('empirical' if q=='1/4' else 'constructed_weighted')
        exact={'weight_sum':len(chosen),'mean_probability_exact':pmean,'weighted_hit_rate_exact':observed,'calibration_gap_exact':pmean-observed,'brier_exact':brier,'ece_exact':ece}
        for a,v in exact.items():assert Fraction(r[a])==v,(key,a)
        ints={'n':len(chosen),'present_n':present_total,'hit_n':sum(x['y'] for x in chosen),'empty_training_bin_n':empty,'no_component_n':sum(not x['components'] for x in chosen),'reliability_bins_populated':sum(bool(a) for a in counts.values())}
        for a,v in ints.items():assert int(r[a])==v,(key,a)
    assert seen==expected_keys and len(metrics)==90
    # Independent bootstrap: list each exact layout mean, draw same frozen stratified index stream, compute mean manually.
    grouped=defaultdict(list)
    for r in test:
        a=lookup['mixed','margin',category(r,'margin')][0];b=lookup['mixed','constant','constant'][0];y=r['y']
        grouped[r['reference'],r['layout']].append(a*a-b*b-2*y*(a-b))
    refs=[[sum(v)/len(v) for (ref,layout),v in sorted(grouped.items()) if ref==i] for i in range(18)]
    assert len(grouped)==72 and all(len(v)==16 for v in grouped.values());assert all(len(v)==4 for v in refs)
    point=sum(sum(v) for v in refs)/72
    rng=np.random.default_rng(202612272301);draws=rng.integers(0,4,size=(3000,18,4));sample=[]
    # Reuse exact layout means converted to floats, explicit scalar sum independently of vectorized implementation.
    for draw in draws:
        sample.append(sum(float(refs[i][int(j)]) for i in range(18) for j in draw[i])/72)
    sample.sort();bounds=[]
    for q in (.025,.975):
        x=q*(len(sample)-1);lower=int(x);f=x-lower;bounds.append(sample[lower]*(1-f)+sample[lower+1]*f)
    b=json.loads((out/'primary_bootstrap.json').read_text());assert b['draws']==3000 and b['seed']==202612272301 and b['layout_clusters']==72
    assert Fraction(b['point_exact'])==point and abs(float(point)-b['point'])<1e-15 and max(abs(a-c) for a,c in zip(bounds,[b['lo95'],b['hi95']]))<1e-15
    coverage=json.loads((out/'coverage.json').read_text());assert coverage=={'dev_queries':576,'test_queries':1152,'dev_layouts':36,'test_layouts':72,'source_scene_hashes_verified':1728,'source_mask_hashes_verified':1728,'predictions_per_estimator':1152,'probability_prediction_coverage':1.0,'lookup_sha256':digest(out/'lookup.csv')}
    print('PASS: 1,728 original scene/mask digests, 1,152 archived point outcomes, 30 lookup rows, 90 exact group/scenario summaries, 900 reliability bins, 3,000 independent cluster-bootstrap draws')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.source,a.out)
