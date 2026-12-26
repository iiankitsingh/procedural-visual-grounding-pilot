"""Fresh paired factorial target-candidate diagnostic. No learned model."""
import argparse,csv,hashlib,itertools,json
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import PIL,scipy

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
import factorial as f
from v1 import grounding as v
W=ROOT/'work'; R=ROOT/'results'
METHODS=f.METHODS
SEED=2026122703
BS=2026122704
N=2000
CATS=('hit','ranking','point','extraction')
def rows(path):
    with path.open(newline='') as h:return list(csv.DictReader(h))
def jrows(path):return [json.loads(x) for x in path.read_text().splitlines()]
def write(path,rs):
    f.write_csv(path,rs)
def js(path,obj):path.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def img(path):return np.asarray(Image.open(path).convert('RGB'))
def hierarchy(hit,viable,overlap,fallback=False,center_hit=False):
    o0=int(hit); o1=int(viable or (fallback and center_hit));o2=int(overlap or (fallback and center_hit))
    if not 0<=o0<=o1<=o2<=1:raise ValueError('oracle hierarchy violated')
    cat='hit' if o0 else 'ranking' if o1 else 'point' if o2 else 'extraction'
    return o0,o1,o2,cat
def ranked(candidates,method):
    key='canonical_iou' if method==METHODS[0] else 'bank_iou'
    return sorted(range(len(candidates)),key=lambda i:(candidates[i][key],candidates[i]['pixels']),reverse=True)
def classify_rank(candidates,method,order):
    key='canonical_iou' if method==METHODS[0] else 'bank_iou'
    viable=[i for i in order if candidates[i]['point_hit']]
    if not viable:return dict(best_viable_rank='',selected_score='',best_viable_score='',score_gap='',rank_loss='')
    a,b=candidates[order[0]],candidates[viable[0]]
    gap=a[key]-b[key]
    loss='hit' if viable[0]==order[0] else 'shape_score' if gap>0 else 'size_tie' if a['pixels']>b['pixels'] else 'stable_order_tie'
    return dict(best_viable_rank=order.index(viable[0])+1,selected_score=a[key],best_viable_score=b[key],score_gap=gap,rank_loss=loss)
def generate():
    f.CONFIG={**f.CONFIG,'master_seed':SEED}
    for sub in ('images','masks'): (W/sub).mkdir(parents=True,exist_ok=True)
    R.mkdir(exist_ok=True)
    prompts=[]; labels=[]
    for combo in range(len(v.COMBOS)):
        for rep in range(4):
            layout=f.base_layout('test',combo,rep)
            layout['base_id']=layout['base_id'].replace('f24-test','oracle-fresh')
            for bits in f.BITS:
                rgb,full,vis,p,a=f.render(layout,bits)
                scene=a['scene_id']; p['image']=f'images/{scene}.png'; a['visible_mask']=f'masks/{scene}.png';a.pop('full_mask')
                Image.fromarray(rgb).save(W/p['image'],compress_level=1);Image.fromarray(vis.astype(np.uint8)*255).save(W/a['visible_mask'],compress_level=1)
                prompts.append(p);labels.append(a)
    for name,rr in [('prompts',prompts),('annotations',labels)]:
        (W/f'{name}.jsonl').write_text(''.join(f.jsonline(r)+'\n' for r in rr))
        (R/f'{name}.jsonl').write_bytes((W/f'{name}.jsonl').read_bytes())
    print('Generated',len(prompts),flush=True)
def predict():
    # This function never opens the annotations or mask files.
    pred=[]
    for p in jrows(W/'prompts.jsonl'):
        image=img(W/p['image'])
        for m in METHODS:
            point,fb=v.predict(image,p['prompt'],'color_shape') if m==METHODS[0] else f.bank_predict(image,p['prompt'])
            pred.append(dict(scene_id=p['scene_id'],method=m,x=point[0],y=point[1],fallback=int(fb)))
    write(R/'predictions.csv',pred)
    (R/'PREDICTIONS.sha256').write_text(f'{hashlib.sha256((R/"predictions.csv").read_bytes()).hexdigest()}  predictions.csv\n')
    print('Predictions',len(pred),flush=True)
def score():
    # Consume predictions and verify their freeze before first label read.
    pred=rows(R/'predictions.csv')
    if hashlib.sha256((R/'predictions.csv').read_bytes()).hexdigest()!=(R/'PREDICTIONS.sha256').read_text().split()[0]:raise ValueError('prediction freeze')
    pp={(p['scene_id'],p['method']):p for p in pred}
    allc=[];allr=[];prompts={p['scene_id']:p for p in jrows(W/'prompts.jsonl')}
    for a in jrows(W/'annotations.jsonl'):
        scene=a['scene_id'];p=prompts[scene]
        im=img(W/p['image']); vis=np.asarray(Image.open(W/a['visible_mask']))>0
        assert f.digest(im.tobytes())==a['image_sha256']
        assert f.digest(vis.astype(np.uint8).tobytes())==a['visible_sha256']
        color,shape=v.parse_prompt(p['prompt']);comps=v.color_components(im,color)
        cc=[];union=np.zeros_like(vis)
        for i,c in enumerate(comps):
            n=int(c.sum());over=int((c&vis).sum());x,y=v.nearest_centroid(c);norm=v.normalized_mask(c);union|=c
            cc.append(dict(scene_id=scene,candidate=i,x=x,y=y,pixels=n,overlap_pixels=over,target_iou=over/int((c|vis).sum()),point_hit=int(vis[y,x]),canonical_iou=v.intersection_over_union(norm,v.TEMPLATES[shape]),bank_iou=max(v.intersection_over_union(norm,t) for t in f.BANK[shape])))
        orders={m:ranked(cc,m) for m in METHODS}
        for i,c in enumerate(cc):
            allc.append({**c,'canonical_rank':orders[METHODS[0]].index(i)+1,'bank_rank':orders[METHODS[1]].index(i)+1})
        viable=any(c['point_hit'] for c in cc);overlap=any(c['overlap_pixels']>0 for c in cc)
        for m in METHODS:
            pr=pp[scene,m];x,y=int(pr['x']),int(pr['y']);fb=int(pr['fallback']);order=orders[m]
            assert (x,y)==((cc[order[0]]['x'],cc[order[0]]['y']) if cc else ((v.SIZE-1)//2,)*2) and fb==int(not cc)
            o0,o1,o2,cat=hierarchy(vis[y,x],viable,overlap,fb,vis[(v.SIZE-1)//2,(v.SIZE-1)//2])
            allr.append({**pr,**{k:a[k] for k in ('base_id','ref','condition','target_color','target_shape','rotation','photometric','noise','occlusion','visible_fraction')},
            'component_count':len(cc),'coverage':float((union&vis).sum()/vis.sum()),'max_target_iou':max((c['target_iou'] for c in cc),default=0),
            'hit':o0,'point_oracle':o1,'overlap_oracle':o2,'failure':cat,'extraction_type':('no_components' if not cc else 'no_overlap') if cat=='extraction' else '',
            **classify_rank(cc,m,order)})
    assert len(pp)==len(allr)==2304
    write(R/'candidates.csv',allc);write(R/'scores.csv',allr)
    print('Scored',len(allr),'candidates',len(allc),flush=True)
def summary():
    sr=rows(R/'scores.csv')
    groups=defaultdict(list)
    for r in sr:
        for label in ('all','condition:'+r['condition'],'RO:'+r['rotation']+r['occlusion'],'shape:'+r['target_shape']):
            groups[r['method'],label].append(r)
    out=[]
    for (m,g),rr in sorted(groups.items()):
        counts={c:sum(x['failure']==c for x in rr) for c in CATS}; n=len(rr);p=sum(int(x['point_oracle']) for x in rr);ov=sum(int(x['overlap_oracle']) for x in rr)
        out.append(dict(method=m,group=g,n=n,**counts,point_oracle=p,overlap_oracle=ov,conditional_hit=counts['hit']/p if p else '',no_components=sum(x['extraction_type']=='no_components' for x in rr),no_overlap=sum(x['extraction_type']=='no_overlap' for x in rr),rank_shape=sum(x['rank_loss']=='shape_score' for x in rr),rank_size_tie=sum(x['rank_loss']=='size_tie' for x in rr),rank_order_tie=sum(x['rank_loss']=='stable_order_tie' for x in rr),mean_coverage=np.mean([float(x['coverage']) for x in rr])))
    write(R/'summary.csv',out)
    base=sorted({r['base_id'] for r in sr})
    assert len(base)==72
    # base order has four reps nested within each of 18 references.
    rr={(r['base_id'],r['method'],r['condition']):r for r in sr}
    assert len(rr)==2304
    rng=np.random.Generator(np.random.PCG64(BS)); indices=(np.arange(18)[None,:,None]*4+rng.integers(0,4,(N,18,4))).reshape(N,72)
    effects=[]
    for metric in CATS:
        arrays={}
        for m in METHODS:
            arr=np.array([[int(rr[b,m,''.join(map(str,bits))]['failure']==metric) for bits in f.BITS] for b in base]).reshape(72,2,2,2,2)
            arrays[m]=arr
        def emit(method,kind,vv):
            q=np.quantile(vv[indices].mean(axis=1),[.025,.975]);effects.append(dict(method=method,metric=metric,effect=kind,difference=float(vv.mean()),low=float(q[0]),high=float(q[1])))
        for m,arr in arrays.items():
            ro=arr.mean(axis=(2,3));emit(m,'rotation_x_occlusion',ro[:,1,1]-ro[:,1,0]-ro[:,0,1]+ro[:,0,0])
            emit(m,'rotation',arr[:,1].mean(axis=(1,2,3))-arr[:,0].mean(axis=(1,2,3)))
            emit(m,'occlusion',arr[:,:,:,:,1].mean(axis=(1,2,3))-arr[:,:,:,:,0].mean(axis=(1,2,3)))
        d=arrays[METHODS[1]]-arrays[METHODS[0]]
        emit('bank_minus_v1','paired_difference',d.mean(axis=(1,2,3,4)))
        ro=d.mean(axis=(2,3));emit('bank_minus_v1','rotation_x_occlusion',ro[:,1,1]-ro[:,1,0]-ro[:,0,1]+ro[:,0,0])
    write(R/'paired_effects.csv',effects)
    print([r for r in out if r['group']=='all'],flush=True)
def audit():
    aa=jrows(R/'annotations.jsonl');pred=rows(R/'predictions.csv');scores=rows(R/'scores.csv');cand=defaultdict(list)
    for c in rows(R/'candidates.csv'):cand[c['scene_id']].append(c)
    old=json.loads((ROOT/'source/prior_factorial_hashes.json').read_text())
    v1h=json.loads((ROOT/'source/v1/image_hashes.json').read_text())
    # v1 manifest is a flat digest list.
    oldv1=set(v1h if isinstance(v1h,list) else v1h.values())
    image={a['image_sha256'] for a in aa}; geom={a['geometry_sha256'] for a in aa}
    assert len(image)==1152 and len(geom)==72 and not image&set(old['images']) and not image&oldv1 and not geom&set(old['geometry'])
    pp={(p['scene_id'],p['method']):p for p in pred}; got=set()
    for r in scores:
        k=(r['scene_id'],r['method']);assert k not in got;got.add(k)
        p=pp[k];cs=cand[k[0]];assert all(r[z]==p[z] for z in ('x','y','fallback'))
        a=next(a for a in aa if a['scene_id']==k[0]);mask=np.asarray(Image.open(W/a['visible_mask']))>0
        h=int(mask[int(p['y']),int(p['x'])]);fallback=int(p['fallback'])
        o1=int(any(int(c['point_hit']) for c in cs) or (fallback and h));o2=int(any(int(c['overlap_pixels'])>0 for c in cs) or (fallback and h))
        assert [h,o1,o2]==[int(r[z]) for z in ('hit','point_oracle','overlap_oracle')]
        cat=CATS[[h,o1,o2,1].index(1)];assert cat==r['failure']
        if cs:
            rk='canonical_rank' if k[1]==METHODS[0] else 'bank_rank';first=[c for c in cs if c[rk]=='1'];assert len(first)==1 and (first[0]['x'],first[0]['y'])==(p['x'],p['y'])
    assert got==set(pp)
    for r in rows(R/'summary.csv'):
        n=int(r['n']);h,ra,po,ex=(int(r[c]) for c in CATS)
        assert h+ra+po+ex==n and h+ra==int(r['point_oracle']) and h+ra+po==int(r['overlap_oracle'])
    js(R/'audit.json',dict(scenes=len(aa),unique_images=len(image),base_layouts=len(geom),predictions=len(pred),old_image_overlap=0,old_factorial_geometry_overlap=0,hierarchy='PASS',candidate_rank_and_actual_prediction='PASS',summary_telescoping='PASS',python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,pillow=PIL.__version__))
    print('Independent checks PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['generate','predict','score','summary','audit']);globals()[p.parse_args().stage]()
