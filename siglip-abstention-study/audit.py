"""Independent output audit: pure Python ranking, exact-rational calibration and counts."""
import argparse,csv,hashlib,json,math,pathlib
from collections import defaultdict
from fractions import Fraction
from PIL import Image
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def jload(p):return json.loads(p.read_text())
def jl(p):return [json.loads(x) for x in p.read_text().splitlines()]
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def verify(p):
    for l in p.read_text().splitlines():
        h,name=l.split(maxsplit=1);assert sha(p.parent/name)==h

def utility(r,accept):
    a=[x for x in r if x['present']];b=[x for x in r if not x['present']];return (Fraction(sum(accept(x) and x['hit'] for x in a),len(a))+Fraction(sum(not accept(x) for x in b),len(b)))/2

def main(work,out,source):
    verify(out/'PREDICTIONS.sha256');verify(out/'THRESHOLDS.sha256');identity=jload(out/'identity.json');assert identity['model']==jload(source/'siglip-study/model_provenance.json');assert identity['source']=='e1fa2c3148d6c1f6413e0239668f3bab61d836b5'
    # Load the frozen vocabulary rather than predictor functions.
    import importlib.util
    spec=importlib.util.spec_from_file_location('source_grounding', source/'grounding.py');vocab=importlib.util.module_from_spec(spec);spec.loader.exec_module(vocab)
    combos=list(vocab.COMBOS);all_records={};images=set();layoutsets={}
    for split,n in [('dev',36),('test',72)]:
        annotations=jl(work/split/'annotations.jsonl');prompts=jl(work/split/'prompts.jsonl');raws=jl(out/f'{split}_raw.jsonl');assert len(annotations)==len(prompts)==len(raws)==n
        verify_prompts=out/f'{split}_prompts.jsonl';assert sha(work/split/'prompts.jsonl')==sha(verify_prompts)==identity['prompts'][split];assert sha(work/split/'annotations.jsonl')==sha(out/f'{split}_annotations.jsonl')
        table={};layoutsets[split]=set()
        for a,p,r in zip(annotations,prompts,raws):
            scene=a['scene_id'];assert scene==p['scene_id']==r['scene_id'];image=Image.open(work/split/p['image']).convert('RGB');rgbhash=hashlib.sha256(image.tobytes()).hexdigest();assert rgbhash==a['image_sha256'] and rgbhash not in images;images.add(rgbhash);layoutsets[split].add(a['layout_sha256']);assert r['image_file_sha256']==sha(work/split/p['image']);assert r==jload(out/'checkpoints'/f'{scene}.json')
            mask=np.asarray(Image.open(work/split/a['mask']))>0;assert hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()==a['visible_sha256'] and mask.any()
            present={(x['color'],x['shape']) for x in a['objects']};assert len(present)==8;assert len(r['candidates'])==9 and len(r['similarities'])==9 and all(len(x)==18 and all(math.isfinite(z) and -1.001<=z<=1.001 for z in x) for x in r['similarities'])
            for q in a['queries']:
                combo=(q['color'],q['shape']);exists=int(q['kind']=='present');assert (combo in present)==bool(exists)
                if q['kind']=='wrong_shape':assert any(x[0]==q['color'] for x in present)
                if q['kind']=='wrong_color':assert any(x[1]==q['shape'] for x in present)
                for method in ('siglip','classical'):
                    if method=='siglip':scores=[s[combos.index(combo)] for s in r['similarities']]
                    else:scores=[-2.0 if c['area']==0 else c['iou_'+q['shape']]-(c['estimated_color']!=q['color']) for c in r['candidates']]
                    # Sorting with the index as a stable tie-breaker is independent of argmax.
                    ranked=sorted(range(9), key=lambda i:(-scores[i],i));w=ranked[0];c=r['candidates'][w];x,y=c['x'],c['y'];assert 0<=x<128 and 0<=y<128
                    key=(scene,q['kind'],method);table[key]={'present':exists,'hit':exists*int(mask[y,x]),'cell':w,'x':x,'y':y,'score':scores[w],'margin':scores[w]-scores[ranked[1]],'condition':a['condition'],'layout_id':a['layout_id'],'ref':a['ref'],'kind':q['kind'],'method':method}
        exported=rows(out/f'{split}_queries.csv');assert len(exported)==len(table)==n*8
        for e in exported:
            t=table[(e['scene_id'],e['kind'],e['method'])]
            for k in ('present','hit','cell','x','y','ref'):assert int(e[k])==t[k]
            for k in ('score','margin'):assert float(e[k])==t[k]
            for k in ('condition','layout_id'):assert e[k]==t[k]
        all_records[split]=table
    assert len(images)==108 and len(layoutsets['dev'])==18 and len(layoutsets['test'])==36 and not layoutsets['dev']&layoutsets['test']
    threshold=jload(out/'thresholds.json');assert threshold['dev_raw_sha256']==sha(out/'dev_raw.jsonl');cuts=threshold['cuts'];test=list(all_records['test'].values());dev=list(all_records['dev'].values())
    for method in ('siglip','classical'):
        d=[r for r in dev if r['method']==method]
        for k in ('score','margin'):
            candidates=sorted({-1e6,1e6,*[r[k] for r in d]});vals=[utility(d,lambda r,v=v:r[k]>=v) for v in candidates];cut=candidates[vals.index(max(vals))];assert cuts[f'{method}_{k}']==cut;assert abs(float(max(vals))-threshold['dev_details'][f'{method}_{k}']['dev_utility'])<1e-15
    decisions=rows(out/'test_decisions.csv');assert len(decisions)==72*4*2*3
    groups=defaultdict(list);negative_groups=defaultdict(list);primary=defaultdict(dict)
    for e in decisions:
        t=all_records['test'][(e['scene_id'],e['kind'],e['method'])];mode=e['rule'].split('_')[-1];expected=mode=='always' or t[mode]>=cuts[e['rule']];assert int(e['accept'])==expected
        for cond in ('all',t['condition']):
            groups[(e['rule'],cond)].append((t,expected))
            if not t['present']:negative_groups[(e['rule'],cond,t['kind'])].append(expected)
        if e['rule'] in ('siglip_score','siglip_always'):primary[(t['ref'],t['layout_id'])].setdefault(e['rule'],[]).append((t,expected))
    summary=rows(out/'summary.csv');assert len(summary)==18
    for e in summary:
        rr=groups[(e['rule'],e['condition'])];p=[(r,a) for r,a in rr if r['present']];n=[(r,a) for r,a in rr if not r['present']];hit=sum(a and r['hit'] for r,a in p);wrong=sum(a and not r['hit'] for r,a in p);fa=sum(a for r,a in n);ac=hit+wrong+fa
        M={'present':len(p),'absent':len(n),'correct_point':hit,'wrong_point':wrong,'present_abstain':len(p)-hit-wrong,'false_accept':fa,'absent_reject':len(n)-fa}
        for k,v in M.items():assert int(e[k])==v
        assert abs(float(e['utility'])-float((Fraction(hit,len(p))+Fraction(len(n)-fa,len(n)))/2))<1e-15
        assert abs(float(e['coverage'])-ac/len(rr))<1e-15
        if ac:assert abs(float(e['accepted_correctness'])-hit/ac)<1e-15
        else:assert e['accepted_correctness']==''
    negatives=rows(out/'negative_types.csv');assert len(negatives)==54
    for e in negatives:
        d=negative_groups[(e['rule'],e['condition'],e['kind'])];assert len(d)==int(e['n']) and sum(d)==int(e['false_accept'])
    deltas=defaultdict(list)
    for (ref,layout),p in sorted(primary.items()):
        def util(a):
            pos=[(r,x) for r,x in a if r['present']];neg=[(r,x) for r,x in a if not r['present']];return (Fraction(sum(r['hit'] and x for r,x in pos),len(pos))+Fraction(sum(not x for _,x in neg),len(neg)))/2
        diff=util(p['siglip_score'])-util(p['siglip_always']);deltas[ref].append(diff)
    matrix=np.array([[float(x) for x in deltas[i]] for i in sorted(deltas)]);b=jload(out/'bootstrap.json');assert matrix.shape==(18,2);rng=np.random.default_rng(b['seed']);indices=rng.integers(0,2,size=(b['draws'],18,2));draw=[sum(matrix[i,j] for i,rr in enumerate(row) for j in rr)/36 for row in indices];assert np.allclose(np.quantile(draw,[.025,.975]),b['interval95'],atol=1e-15,rtol=0);assert abs(matrix.mean()-b['difference'])<1e-15
    print('PASS: 108 images, masks and checkpoints; 864 query/method ranks; 1728 held-out decisions; four exact dev cutoffs; 18 summaries; 54 negative strata; 3000 bootstrap draws.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--source',type=pathlib.Path,required=True);a=p.parse_args();main(a.work,a.out,a.source)
