"""Independent validation of frozen annotations, raw predictions, calibration and held-out summaries."""
import argparse,csv,hashlib,json,math,pathlib,sys
from collections import defaultdict
from fractions import Fraction
import numpy as np
from PIL import Image
def digest(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]
def csvrows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def check(source,work,out):
    sys.path.insert(0,str(source));import grounding
    prior=set()
    for p in source.rglob('*.jsonl'):
        if 'annotations' in p.name:
            for a in lines(p):
                if a.get('image_sha256'):prior.add(a['image_sha256'])
    all_digests=set();records={}
    for sp,expected in [('dev',576),('test',1152)]:
        annotations=lines(out/f'{sp}_annotations.jsonl'); prompts={p['scene_id']:p for p in lines(out/f'{sp}_prompts.jsonl')}; pred={p['scene_id']:p for p in csvrows(out/f'{sp}_raw_predictions.csv')}
        assert len(annotations)==len(prompts)==len(pred)==expected
        rs=[];pairs=defaultdict(list)
        for a in annotations:
            sid=a['scene_id'];p=prompts[sid];r=pred[sid]
            rgb=np.asarray(Image.open(work/sp/p['image']).convert('RGB'));vis=np.asarray(Image.open(work/sp/a['visible_mask']))>0
            h=digest(rgb);assert h==a['image_sha256'] and h not in prior and h not in all_digests;all_digests.add(h)
            assert digest(vis.astype(np.uint8))==a['visible_sha256'] and int(vis.sum())==a['visible_area']
            present=sum((o['color'],o['shape'])==(a['color'],a['shape']) for o in a['objects'])
            assert present==a['present']==int(bool(vis.any()))
            assert p['prompt']==f"Point to the {a['color']} {a['shape']}."
            x,y=int(r['x']),int(r['y']);assert 0<=x<128 and 0<=y<128
            if present:
                target=next(o for o in a['objects'] if o['index']==0)
                full=grounding.shape_mask(target['shape'],*target['center'],target['radius'],target['angle_rad'])
                assert not (vis&~full).any()
                if a['condition']!='joint':assert np.array_equal(vis,full)
                else:assert .56<=vis.sum()/full.sum()<=.79
            pairs[(a['layout_id'],a['condition'])].append((a,rgb))
            rs.append({**a,'x':x,'y':y,'hit':int(vis[y,x]),'components':int(r['components']),'iou':float(r['iou']),'margin':float(r['margin'])})
        for key,ps in pairs.items():
            assert len(ps)==4
            base,img=next(a for a in ps if a[0]['present'])
            tgt=next(o for o in base['objects'] if o['index']==0)
            mx,my=tgt['center'];yy,xx=np.mgrid[:128,:128]
            allow=(abs(xx-mx)<=tgt['radius']+2)&(abs(yy-my)<=tgt['radius']+2)
            for a,rgb in ps:
                assert a['reference']==base['reference'] and a['layout_sha256']==base['layout_sha256']
                assert [o for o in a['objects'] if o['index']] == [o for o in base['objects'] if o['index']]
                assert np.array_equal(rgb[~allow],img[~allow])
        records[sp]=rs
    assert len(all_digests)==1728
    assert not {a['layout_sha256'] for a in records['dev']}&{a['layout_sha256'] for a in records['test']}
    t=json.loads((out/'thresholds.json').read_text())['cuts']
    def decision(row,rule,threshold):
        if rule=='always':return True
        if row['components']==0:return False
        if rule=='component':return True
        return row[rule.split('_')[0]]>=threshold
    def utility(rows,rule,threshold):
        pos=[a for a in rows if a['present']];neg=[a for a in rows if not a['present']]
        return (Fraction(sum(decision(a,rule,threshold) and a['hit'] for a in pos),len(pos))+Fraction(sum(not decision(a,rule,threshold) for a in neg),len(neg)))/2
    for rule,v in t.items():
        key,mode=rule.split('_');rows=[a for a in records['dev'] if mode=='mixed' or a['condition']=='clean']
        candidates=sorted({-2.,2.,*[a[key] for a in rows if a['components']>0]})
        # Implementation chose max floating balanced utility; check exact optimum within rounding tolerance.
        exact=max(utility(rows,rule,c) for c in candidates)
        assert utility(rows,rule,v)==exact
    rows=csvrows(out/'test_decisions.csv');assert len(rows)==1152*6
    by_id={r['scene_id']:r for r in records['test']};seen=set()
    for r in rows:
        a=by_id[r['scene_id']];rule=r['rule']
        assert (r['scene_id'],rule) not in seen;seen.add((r['scene_id'],rule))
        assert int(r['accept'])==decision(a,rule,t.get(rule)) and int(r['hit'])==a['hit']
    for summary in csvrows(out/'summary.csv'):
        rule=summary['rule'];cond=summary['condition']
        a=[r for r in records['test'] if cond=='all' or r['condition']==cond]
        assert abs(float(summary['utility'])-float(utility(a,rule,t.get(rule))))<1e-14
        accepted=[r for r in a if decision(r,rule,t.get(rule))]
        ph=sum(r['present'] and r['hit'] for r in accepted);pw=sum(r['present'] and not r['hit'] for r in accepted);nf=sum(not r['present'] for r in accepted)
        assert (ph,pw,nf)==tuple(int(summary[k]) for k in ('present_hit_accept','present_wrong_accept','absent_false_accept'))
    for s in csvrows(out/'negative_types.csv'):
        a=[r for r in records['test'] if r['variant']==s['variant'] and (s['condition']=='all' or r['condition']==s['condition'])]
        assert len(a)==int(s['n']) and sum(decision(r,s['rule'],t.get(s['rule'])) for r in a)==int(s['false_accept'])
    # Independent exact layout utility and bootstrap using same draws and scalar Fraction-based differences.
    groups=defaultdict(list)
    for a in records['test']:groups[(a['reference'],a['layout_id'])].append(a)
    byref=defaultdict(list)
    for (ref,_),a in sorted(groups.items()):
        assert len(a)==16 and sum(r['present'] for r in a)==4
        byref[ref].append(utility(a,'iou_mixed',t['iou_mixed'])-utility(a,'component',None))
    matrix=[byref[k] for k in sorted(byref)];b=json.loads((out/'primary_bootstrap.json').read_text())
    assert abs(float(sum(sum(a) for a in matrix)/72)-b['mean_layout_difference'])<1e-14
    ix=np.random.default_rng(2026122719).integers(0,4,(3000,18,4));vals=[]
    for draw in ix:vals.append(math.fsum(float(matrix[i][int(j)]) for i,row in enumerate(draw) for j in row)/72)
    assert np.allclose(np.quantile(vals,[.025,.975]),b['interval95'],rtol=0,atol=1e-14)
    print('Validated 1,728 scenes, masks, prior disjointness, matched counterfactual regions, 6 calibration/decision rules, 6,912 decisions, 30 summaries, 90 negative-type counts, 3,000 independent bootstrap draws.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=pathlib.Path,required=True);p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();check(a.source,a.work,a.out)
