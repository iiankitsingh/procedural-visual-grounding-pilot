"""Independent fictional benchmark replication of community mask/rival feedback."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
import argparse,csv,hashlib,itertools,json,math,random,sys
from copy import deepcopy
import numpy as np
import PIL,scipy

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'oracle-decomposition/source'; RESULTS=ROOT/'oracle-decomposition/results'
PINS={
'oracle-decomposition/source/factorial.py':'b6897cc30cd5be543e34c03d268acfa656853164ddb2c18b21aad718c3ab1a88',
'oracle-decomposition/source/config.json':'16bbc2cfd3694ee00bde1cb1d34dd56dd66ec7936c989d2d6e49ac43675f9635',
'oracle-decomposition/source/v1/grounding.py':'05ec4ef01632cf95dd815ad30c84069898ca9851a0dc18b9bce61537bcdd0838',
'oracle-decomposition/results/annotations.jsonl':'cf58de2602d6ceca842e3b8278f7285b6be11175555852f356613f625885b4c1',
'oracle-decomposition/results/prompts.jsonl':'64d3a28f501abb291e6026dfbed0b09e40ccdfe462380e6064ecb7e128c17cb1',
'oracle-decomposition/results/predictions.csv':'b7462b6b6f91e99ab6a447f121b65045b7dba5b68e498c3df219fff28c336092',
'oracle-decomposition/results/candidates.csv':'fc45bf89b1abc4e37849fc9ee2501f2617194901652f15c620a4407bdd8b9341',
'oracle-decomposition/results/scores.csv':'61b4e4c4539e57f957d176f39bfc8abea59caff37ff3bcb23dfa031f49e9480b',
}
APPS=('00','01','10','11'); CONDITIONS=('0000','1000','0001','1001')

def require(ok,detail):
    if not ok: raise ValueError(detail)

def sha(b):return hashlib.sha256(b).hexdigest()
def masksha(m):return sha(m.astype(np.uint8).tobytes())
def readcsv(p):
    with p.open(newline='',encoding='utf8') as h:return list(csv.DictReader(h))
def jsonl(p):return [json.loads(r) for r in p.read_text(encoding='utf8').splitlines()]
def bits(s):return tuple(map(int,s))
def nonangles(objects):return [{k:v for k,v in o.items() if k!='angle_rad'} for o in objects]
def pin():
    for name,want in PINS.items():require(sha((ROOT/name).read_bytes())==want,'Input hash mismatch: '+name)
    require((np.__version__,scipy.__version__,PIL.__version__)==('2.3.5','1.17.0','13.0.0'),'Pinned versions required')

pin()
sys.path.insert(0,str(SOURCE))
import factorial as f
from v1 import grounding as v


def exact_iou(a,b):
    return F(int(np.count_nonzero(a&b)),int(np.count_nonzero(a|b)))

def score(mask,shape):
    # Independent exact rational arithmetic; existing normalized raster/template bank.
    z=v.normalized_mask(mask)
    return max(exact_iou(z,t) for t in f.BANK[shape])

def centroid_ok(mask,point):
    ys,xs=np.nonzero(mask);n=len(xs);sx,sy=int(xs.sum()),int(ys.sum())
    # Distance in exact integer scaled coordinates, including ties.
    q=(n*xs-sx)**2+(n*ys-sy)**2
    x,y=point
    return bool(mask[y,x]) and (n*x-sx)**2+(n*y-sy)**2==int(q.min())

def true_mask(o):return v.shape_mask(o['shape'],*o['center'],o['radius'],o['angle_rad'])
def bijection(masks,components):
    return len(masks)==len(components) and all(sum(np.array_equal(m,c) for c in components)==1 for m in masks) and all(sum(np.array_equal(m,c) for m in masks)==1 for c in components)

def choose(masks,shape):
    scored=[score(m,shape) for m in masks]
    if not masks:return None,scored
    winner=max(range(len(masks)),key=lambda i:(scored[i],int(masks[i].sum()),-i))
    return winner,scored

def exact_case(rgb,vis,prompt,objects):
    color,shape=v.parse_prompt(prompt)
    # True target marked only for evaluation, all masks ranked by score/area.
    masks=[vis]+[true_mask(o) for o in objects[1:] if o['color']==color]
    components=v.color_components(rgb,color)
    require(bijection(masks,components),'Exact same-color mask/component bijection failed')
    winner,scored=choose(masks,shape)
    require(scored.count(max(scored))==1,'Exact mask winner is not unique')
    point=v.nearest_centroid(masks[winner]);actual,fallback=f.bank_predict(rgb,prompt)
    require(centroid_ok(masks[winner],point) and point==actual and not fallback,'Exact winner/centroid disagrees')
    target_point=v.nearest_centroid(vis)
    require(centroid_ok(vis,target_point),'Target point is not exact minimum')
    return {'hit':int(vis[point[1],point[0]]),'target_score':scored[0],'rival_score':max(scored[1:]),'target_point':target_point,'point':point,'component_count':len(masks)}


def archived_case(rgb,vis,prompt,candidates,pred,score_row):
    color,shape=v.parse_prompt(prompt); parts=v.color_components(rgb,color)
    winner,rankscore=choose(parts,shape)
    require(len(parts)==len(candidates)==int(score_row['component_count']),'Archived candidate count mismatch')
    good=[];bad=[];overlaps=[]
    for i,c in enumerate(parts):
        old=candidates[i];point=v.nearest_centroid(c);require(centroid_ok(c,point),'Component centroid not exact minimum')
        overlap=int(np.count_nonzero(c&vis));iou=exact_iou(c,vis)
        hit=int(vis[point[1],point[0]])
        require(int(old['candidate'])==i and point==(int(old['x']),int(old['y'])) and int(old['pixels'])==int(c.sum()) and int(old['overlap_pixels'])==overlap and int(old['point_hit'])==hit and float(old['target_iou'])==float(iou) and float(old['bank_iou'])==float(rankscore[i]),'Archived candidate value mismatch')
        (good if hit else bad).append((rankscore[i],int(c.sum()),-i,iou));overlaps.append(overlap)
    actual,fallback=f.bank_predict(rgb,prompt)
    predicted=(int(pred['x']),int(pred['y']));require(actual==predicted and int(fallback)==int(pred['fallback']),'Original prediction mismatch')
    if winner is not None:require(v.nearest_centroid(parts[winner])==actual and not fallback,'Rational winner mismatch')
    hit=int(vis[actual[1],actual[0]]);point_oracle=int(bool(good) or (fallback and hit));overlap_oracle=int(any(overlaps) or (fallback and hit))
    failure='hit' if hit else 'ranking' if point_oracle else 'point' if overlap_oracle else 'extraction'
    require((hit,point_oracle,overlap_oracle,failure)==(int(score_row['hit']),int(score_row['point_oracle']),int(score_row['overlap_oracle']),score_row['failure']),'Archived hierarchy mismatch')
    a=max(good) if good else None;b=max(bad) if bad else None
    return {'hit':hit,'point_oracle':point_oracle,'overlap_oracle':overlap_oracle,'failure':failure,'best_viable':a[0] if a else None,'best_nonviable':b[0] if b else None,'best_viable_iou':a[3] if a else None,'margin':a[0]-b[0] if a and b else None,'n':len(parts)}


def index(rows,fields):
    out={tuple(r[k] for k in fields):r for r in rows};require(len(out)==len(rows),'Duplicate row identity')
    return out

def render_archived(layout,flag,a,p):
    rgb,full,vis,pnew,an=f.render(layout,bits(flag))
    require((sha(rgb.tobytes()),masksha(full),masksha(vis),an['geometry_sha256'])==tuple(a[k] for k in ('image_sha256','full_sha256','visible_sha256','geometry_sha256')),'Material archive digest mismatch '+a['scene_id'])
    require(nonangles(an['objects'])==nonangles(a['objects']) and pnew['prompt']==p['prompt'],'Archived objects/prompt mismatch')
    return rgb,full,vis,pnew['prompt']

def archive_study():
    annotations=index(jsonl(RESULTS/'annotations.jsonl'),('scene_id',));prompts=index(jsonl(RESULTS/'prompts.jsonl'),('scene_id',))
    preds=index([r for r in readcsv(RESULTS/'predictions.csv') if r['method']=='rotation_bank'],('scene_id',))
    scores=index([r for r in readcsv(RESULTS/'scores.csv') if r['method']=='rotation_bank'],('scene_id',)); candidates=defaultdict(list)
    for r in readcsv(RESULTS/'candidates.csv'):candidates[r['scene_id']].append(r)
    f.CONFIG={**f.CONFIG,'master_seed':2026122703}
    out=[];total_candidates=0;exact_bases=0
    for ref,rep in itertools.product(range(18),range(4)):
        layout=f.base_layout('test',ref,rep);base=f'oracle-fresh-{ref:02d}-{rep:02d}';layout['base_id']=base
        clean=annotations[(base+'-1001',)]
        # Exact sameness of original archived geometry and masks across appearance draws.
        for app in APPS:
            r=annotations[(base+'-1'+app+'1',)]
            require(all(r[k]==clean[k] for k in ('objects','geometry_sha256','full_sha256','visible_sha256')),'Appearance archive changes material mask geometry')
        rgb,_,vis,p=render_archived(layout,'1001',clean,prompts[(base+'-1001',)])
        ex=exact_case(rgb,vis,p,clean['objects']);exact_bases+=ex['hit']
        for app in APPS:
            pair=[]
            for oc in '01':
                flag='1'+app+oc;sid=base+'-'+flag;a=annotations[(sid,)]
                rgb,_,vis,p=render_archived(layout,flag,a,prompts[(sid,)])
                r=archived_case(rgb,vis,p,candidates[sid],preds[(sid,)],scores[(sid,)])
                pair.append(r);total_candidates+=r['n']
            pre,post=pair
            rev=pre['margin'] is not None and post['margin'] is not None and pre['margin']>0>post['margin']
            exact=rev and pre['best_viable_iou']==post['best_viable_iou']==1
            row={'base_id':base,'appearance':app,'target_color':clean['target_color'],'target_shape':clean['target_shape'],'before_hit':pre['hit'],'after_hit':post['hit'],'point_oracle':post['point_oracle'],'overlap_oracle':post['overlap_oracle'],'failure':post['failure'],'exact_mask_hit':ex['hit'],'reversal':int(rev),'exact_both_reversal':int(exact)}
            for name,r in (('before',pre),('after',post)):
                row.update({name+'_'+key:r[key] for key in ('best_viable','best_nonviable','best_viable_iou','margin')})
            out.append(row)
    return out,total_candidates,exact_bases,{a['geometry_sha256'] for a in annotations.values()}


def stale_identity_safe_pair(base,flag,shape,radius=None):
    # Edited layout retains original ID/geometry_sha fields only as RNG keys; do not
    # use those stale metadata fields for edited geometry identity.
    edited=deepcopy(base);edited['objects'][1]['shape']=shape
    if radius is not None:edited['objects'][1]['radius']=radius
    rgb,full,vis,p,a=f.render(edited,bits(flag))
    res=exact_case(rgb,vis,p['prompt'],a['objects'])
    return rgb,full,vis,p['prompt'],a['objects'],res,true_mask(a['objects'][1])

def pair_control(a,b):
    x,full,vis,p,objects,r,mask=a;y,full2,vis2,p2,objects2,s,mask2=b
    require(np.array_equal(full,full2) and np.array_equal(vis,vis2) and p==p2,'Rival edit changes target or prompt')
    require(objects[:1]+objects[2:]==objects2[:1]+objects2[2:],'Rival edit changes another object')
    require(not np.any(np.any(x!=y,axis=2)&~(mask|mask2)),'RGB change outside rival silhouette')
    require(r['target_score']==s['target_score'] and r['target_point']==s['target_point'],'Rival edit changes target score or point')
    require(r['component_count']==s['component_count']==2,'Unexpected same-color candidate count')

def area_radius(base,triangle):
    o=base['objects'][1];area=int(triangle.sum())
    radii=range(5,o['radius']+1)
    return min(radii,key=lambda r:(abs(int(v.shape_mask('circle',*o['center'],r).sum())-area),r))

def rival_study(old):
    f.CONFIG={**f.CONFIG,'master_seed':19458001};seen=set();out=[]
    for ref,(color,shape) in enumerate(v.COMBOS):
        if shape!='square':continue
        selected=[]
        # Eligibility depends only on layout labels, before scoring.
        for rep in itertools.count():
            base=f.base_layout('test',ref,rep)
            slots=[o for o in base['objects'][1:] if o['color']==color]
            if len(slots)==1 and slots[0]['shape']=='circle':
                require(slots[0] is base['objects'][1],'Forced rival slot mismatch')
                require(base['geometry_sha256'] not in seen|old,'Geometry reused')
                seen.add(base['geometry_sha256']);selected.append(base)
            if len(selected)==20:break
        for base in selected:
            for flag in CONDITIONS:
                circle=stale_identity_safe_pair(base,flag,'circle');triangle=stale_identity_safe_pair(base,flag,'triangle')
                pair_control(circle,triangle);a,b=circle[5],triangle[5]
                row={'color':color,'ref':ref,'rep':base['rep'],'condition':flag,'geometry_sha256':base['geometry_sha256'],'target_visible_sha256':masksha(circle[2]),'circle_hit':a['hit'],'triangle_hit':b['hit'],'target_score':a['target_score'],'circle_score':a['rival_score'],'triangle_score':b['rival_score'],'circle_area':int(circle[6].sum()),'triangle_area':int(triangle[6].sum()),'area_circle_radius':None,'area_circle_area':None,'area_circle_hit':None,'area_circle_score':None,'relative_area_mismatch':None}
                if flag=='1001':
                    radius=area_radius(base,triangle[6]);sized=stale_identity_safe_pair(base,flag,'circle',radius);pair_control(circle,sized);pair_control(triangle,sized)
                    area=int(sized[6].sum());row.update(area_circle_radius=radius,area_circle_area=area,area_circle_hit=sized[5]['hit'],area_circle_score=sized[5]['rival_score'],relative_area_mismatch=F(abs(area-row['triangle_area']),row['triangle_area']))
                out.append(row)
    require(len(seen)==120,'Wrong conditioned layout count')
    return out

def render_value(vv):
    return '' if vv is None else str(vv) if isinstance(vv,F) else vv

def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows({k:render_value(vv) for k,vv in r.items()} for r in rows)

def percentile(values,q):
    ordered=sorted(values);idx=F(q)*(len(ordered)-1);lo=idx.numerator//idx.denominator;hi=math.ceil(idx)
    return ordered[lo]+(idx-lo)*(ordered[hi]-ordered[lo])

def summaries(archive,rivals,nc,basehits):
    table=Counter((r['failure'],r['exact_mask_hit']) for r in archive)
    flips=[r for r in archive if r['reversal']];exact=[r for r in flips if r['exact_both_reversal']]
    require(set((r['base_id'],r['appearance']) for r in flips)==set((r['base_id'],r['appearance']) for r in archive if r['failure']=='ranking' and r['before_hit']),'Reversal/rank-miss identity differs')
    info={'archive':{'layouts':72,'paired_appearance_rows':len(archive),'regenerated_unique_images':576,'candidate_rows':nc,'original_hits':sum(r['after_hit'] for r in archive),'point_oracle':sum(r['point_oracle'] for r in archive),'overlap_oracle':sum(r['overlap_oracle'] for r in archive),'exact_mask_layout_hits':basehits,'exact_mask_hits':sum(r['exact_mask_hit'] for r in archive),'failure_by_exact_hit':{k:{'hit':table[k,1],'miss':table[k,0]} for k in ('hit','ranking','point','extraction')},'strict_reversals':len(flips),'reversal_layouts':len(set(r['base_id'] for r in flips)),'exact_both_reversals':len(exact),'exact_both_layouts':len(set(r['base_id'] for r in exact)),'viable_score_falls':sum(r['after_best_viable']<r['before_best_viable'] for r in flips),'nonviable_score_unchanged':sum(r['after_best_nonviable']==r['before_best_nonviable'] for r in flips),'undefined_margins_before':sum(r['before_margin'] is None for r in archive),'undefined_margins_after':sum(r['after_margin'] is None for r in archive),'ties_before':sum(r['before_margin']==0 for r in archive),'ties_after':sum(r['after_margin']==0 for r in archive)},'rivals':{}}
    for flag in CONDITIONS:
        section={}
        for color in ('all',*v.COLORS):
            rows=[r for r in rivals if r['condition']==flag and (color=='all' or r['color']==color)]
            ct=Counter((r['circle_hit'],r['triangle_hit']) for r in rows)
            section[color]={'n':len(rows),'both':ct[1,1],'triangle_only':ct[0,1],'circle_only':ct[1,0],'neither':ct[0,0],'circle_hits':ct[1,1]+ct[1,0],'triangle_hits':ct[1,1]+ct[0,1]}
        info['rivals'][flag]=section
    base=[r for r in rivals if r['condition']=='1001'];areas=[r['relative_area_mismatch'] for r in base]
    strata=[[r['triangle_hit']-r['circle_hit'] for r in base if r['color']==c] for c in v.COLORS]
    rng=random.Random(19458007);dist=[F(sum(g[rng.randrange(len(g))] for g in strata for _ in g),len(base)) for _ in range(2000)]
    info['area_matched']={'n':len(base),'circle_hits':sum(r['area_circle_hit'] for r in base),'median_relative_mismatch':str(percentile(areas,F(1,2))),'max_relative_mismatch':str(max(areas))}
    info['paired_bootstrap']={'draws':2000,'effect':str(F(sum(sum(g) for g in strata),len(base))),'lo':str(percentile(dist,F(25,1000))),'hi':str(percentile(dist,F(975,1000))),'strata':6,'layouts':120}
    return info

def run(out):
    pin();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    archive,nc,basehits,old=archive_study();rivals=rival_study(old)
    write(out/'archive_margins.csv',archive);write(out/'rival_pairs.csv',rivals)
    info=summaries(archive,rivals,nc,basehits)
    (out/'summary.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n',encoding='utf8')
    print(json.dumps(info,sort_keys=True))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.out)
