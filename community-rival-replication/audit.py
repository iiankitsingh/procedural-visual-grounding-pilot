"""Independent read-only index, margin, rank and paired aggregate checks."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
import argparse,csv,itertools,json,math,random

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'oracle-decomposition/results'
COLORS=('red','blue','green','yellow','purple','cyan')
FLAGS=('0000','1000','0001','1001')
APPS=('00','01','10','11')

def read(path):
    with path.open(newline='',encoding='utf8') as h:return list(csv.DictReader(h))
def maybe(value):return F(value) if value!='' else None
def same_float(x,y):
    if x is None or y is None:return x is y
    return float(x)==float(y)
def q(ordered,prob):
    i=prob*(len(ordered)-1);a=i.numerator//i.denominator;b=math.ceil(i)
    return (b-i)*ordered[a]+(i-a)*ordered[b] if a!=b else ordered[a]

def audit(out):
    out=Path(out);rows=read(out/'archive_margins.csv');rivals=read(out/'rival_pairs.csv');summary=json.loads((out/'summary.json').read_text())
    # Explicit complete keys and archive source cross-check, independent of generator.
    expected={(f'oracle-fresh-{ref:02d}-{rep:02d}',app) for ref,rep,app in itertools.product(range(18),range(4),APPS)}
    index={(r['base_id'],r['appearance']):r for r in rows};assert len(rows)==len(index)==288 and set(index)==expected
    candidates=defaultdict(list)
    for item in read(ARCHIVE/'candidates.csv'):candidates[item['scene_id']].append(item)
    scores={item['scene_id']:item for item in read(ARCHIVE/'scores.csv') if item['method']=='rotation_bank'}
    nc=0; rev_keys=set();exact_keys=set();hits=point=overlap=exact_hits=0;cnt=Counter();falls=unchanged=0;undefined=Counter();ties=Counter();clean={}
    for key,row in index.items():
        base,app=key
        def original(flag):
            sid=base+'-1'+app+flag; cs=candidates[sid];nonlocal nc;nc+=len(cs)
            yes=[x for x in cs if x['point_hit']=='1']; no=[x for x in cs if x['point_hit']=='0']
            # Archive bank rank gives the stable tie order; exact fractions are checked against all score values in study.py.
            a=min(yes,key=lambda r:int(r['bank_rank'])) if yes else None
            b=min(no,key=lambda r:int(r['bank_rank'])) if no else None
            return scores[sid], a, b
        pre,pa,pb=original('0');post,aa,ab=original('1')
        for side,a,b in (('before',pa,pb),('after',aa,ab)):
            target=maybe(row[side+'_best_viable']);rival=maybe(row[side+'_best_nonviable']);iou=maybe(row[side+'_best_viable_iou']);margin=maybe(row[side+'_margin'])
            assert same_float(target,F(a['bank_iou']) if a else None) and same_float(rival,F(b['bank_iou']) if b else None)
            assert same_float(iou,F(a['target_iou']) if a else None)
            assert margin==(target-rival if target is not None and rival is not None else None)
            undefined[side]+=margin is None;ties[side]+=margin==0
        assert all(row[k]==post[k] for k in ('point_oracle','overlap_oracle','failure','target_color','target_shape'))
        assert row['before_hit']==pre['hit'] and row['after_hit']==post['hit']
        exact=int(row['exact_mask_hit']); old_clean=int(scores[base+'-1001']['hit']);assert exact==old_clean
        previous=clean.setdefault(base,exact);assert exact==previous
        before=maybe(row['before_margin']);after=maybe(row['after_margin']);rev=before is not None and after is not None and before>0>after
        ex=rev and maybe(row['before_best_viable_iou'])==maybe(row['after_best_viable_iou'])==1
        assert int(row['reversal'])==rev and int(row['exact_both_reversal'])==ex
        if rev:
            rev_keys.add(key);falls+=maybe(row['after_best_viable'])<maybe(row['before_best_viable']);unchanged+=maybe(row['after_best_nonviable'])==maybe(row['before_best_nonviable'])
        if ex:exact_keys.add(key)
        hits+=int(post['hit']);point+=int(post['point_oracle']);overlap+=int(post['overlap_oracle']);exact_hits+=exact;cnt[post['failure'],exact]+=1
    assert rev_keys=={k for k,r in index.items() if r['before_hit']=='1' and r['failure']=='ranking'}
    want=dict(layouts=72,paired_appearance_rows=288,regenerated_unique_images=576,candidate_rows=nc,original_hits=hits,point_oracle=point,overlap_oracle=overlap,exact_mask_layout_hits=sum(clean.values()),exact_mask_hits=exact_hits,failure_by_exact_hit={k:dict(hit=cnt[k,1],miss=cnt[k,0]) for k in ('hit','ranking','point','extraction')},strict_reversals=len(rev_keys),reversal_layouts=len(set(k[0] for k in rev_keys)),exact_both_reversals=len(exact_keys),exact_both_layouts=len(set(k[0] for k in exact_keys)),viable_score_falls=falls,nonviable_score_unchanged=unchanged,undefined_margins_before=undefined['before'],undefined_margins_after=undefined['after'],ties_before=ties['before'],ties_after=ties['after'])
    assert want==summary['archive']
    # Four exact conditions per selected layout, fixed six color strata.
    pairs={(r['color'],int(r['rep']),r['condition']):r for r in rivals};assert len(pairs)==len(rivals)==480
    ids={(r['color'],int(r['rep'])) for r in rivals};assert len(ids)==120
    for c in COLORS: assert sum(x[0]==c for x in ids)==20
    assert set(pairs)=={(c,rep,flag) for c,rep in ids for flag in FLAGS}
    geoms={pairs[c,rep,'1001']['geometry_sha256'] for c,rep in ids};assert len(geoms)==120
    summary_rows={};strata=defaultdict(list);mismatch=[];sized_hits=0
    for flag in FLAGS:
        counts=defaultdict(Counter)
        for (color,rep),_ in sorted((x,None) for x in ids):
            r=pairs[color,rep,flag];t=F(r['target_score']);circle=F(r['circle_score']);triangle=F(r['triangle_score'])
            assert t!=circle and t!=triangle
            a=int(r['circle_hit']);b=int(r['triangle_hit']);assert (a,b)==(int(t>circle),int(t>triangle))
            assert r['geometry_sha256']==pairs[color,rep,'1001']['geometry_sha256']
            counts[color][a,b]+=1;counts['all'][a,b]+=1
            if flag=='1001':
                ac=int(r['area_circle_area']);ta=int(r['triangle_area']);m=F(abs(ac-ta),ta)
                assert F(r['relative_area_mismatch'])==m and 5<=int(r['area_circle_radius'])<=14
                ah=int(r['area_circle_hit']);assert ah==int(t>F(r['area_circle_score']))
                mismatch.append(m);sized_hits+=ah;strata[color].append((rep,b-a))
            else:assert all(r[k]=='' for k in ('area_circle_radius','area_circle_area','area_circle_hit','area_circle_score','relative_area_mismatch'))
        summary_rows[flag]={c:dict(n=sum(q.values()),both=q[1,1],triangle_only=q[0,1],circle_only=q[1,0],neither=q[0,0],circle_hits=q[1,1]+q[1,0],triangle_hits=q[1,1]+q[0,1]) for c,q in counts.items()}
    assert summary_rows==summary['rivals']
    assert summary['area_matched']==dict(n=120,circle_hits=sized_hits,median_relative_mismatch=str(q(sorted(mismatch),F(1,2))),max_relative_mismatch=str(max(mismatch)))
    # Independent integer sampling table, same protocol RNG and color order.
    groups=[[d for _,d in sorted(strata[c])] for c in COLORS];rng=random.Random(19458007)
    draws=[]
    for _ in range(2000):
        draws.append(F(sum(groups[c][rng.randrange(20)] for c in range(6) for _ in range(20)),120))
    effect=F(sum(sum(g) for g in groups),120);ordered=sorted(draws)
    assert summary['paired_bootstrap']==dict(draws=2000,effect=str(effect),lo=str(q(ordered,F(25,1000))),hi=str(q(ordered,F(975,1000))),strata=6,layouts=120)
    print(f'PASS: 288 archived pairs and {nc} original candidate rows; 480 selected-condition pairs, 120 area controls, all summaries and 2,000 paired bootstrap draws.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
