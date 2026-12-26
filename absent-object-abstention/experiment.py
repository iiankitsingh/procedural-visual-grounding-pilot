import argparse, csv, hashlib, json, math, pathlib, sys
from collections import defaultdict
import numpy as np
from PIL import Image
ROOT=pathlib.Path(__file__).resolve().parent
SEED=2026122718; BOOT=2026122719
SOURCE_SHA='05ec4ef01632cf95dd815ad30c84069898ca9851a0dc18b9bce61537bcdd0838'
CONFIG_SHA='16bbc2cfd3694ee00bde1cb1d34dd56dd66ec7936c989d2d6e49ac43675f9635'
CONDITIONS={'clean':(0,0,0),'rotate':(1,0,0),'shift':(0,1,0),'joint':(1,1,1)}
VARIANTS=('present','removed','wrong_shape','wrong_color')
SPLITS={'dev':2,'test':4}
def sha(b):return hashlib.sha256(b).hexdigest()
def j(x):return json.dumps(x,sort_keys=True,separators=(',',':'))
def write_jsonl(p,rows):p.write_text(''.join(j(r)+'\n' for r in rows))
def read_jsonl(p):return [json.loads(x) for x in p.read_text().splitlines()]
def write_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def read_csv(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def load_source(source):
    global v1,BANK
    p=source/'grounding.py';cfg=source/'factorial-extension/config.json'
    assert sha(p.read_bytes())==SOURCE_SHA and sha(cfg.read_bytes())==CONFIG_SHA
    sys.path.insert(0,str(source))
    import grounding as v1
    angles=json.loads(cfg.read_text())['rotation_template_degrees']
    BANK={s:[v1.normalized_mask(v1.shape_mask(s,64,64,13,math.radians(a))) for a in angles] for s in v1.SHAPES}
def rng(split,ref,rep,stream):
    return np.random.default_rng(np.random.SeedSequence([SEED,1 if split=='dev' else 2,ref,rep,stream]))
def layout(split,ref,rep):
    r=rng(split,ref,rep,0); c,s=v1.COMBOS[ref]
    pairs=[(c,s),(c,str(r.choice([a for a in v1.SHAPES if a!=s]))),(str(r.choice([a for a in v1.COLORS if a!=c])),s)]
    rest=[a for a in v1.COMBOS if a not in pairs]
    pairs += [rest[int(i)] for i in r.choice(len(rest),size=5,replace=False)]
    grid=[(x,y) for y in (22,64,106) for x in (22,64,106)]
    cells=r.choice(len(grid),size=8,replace=False); bg=int(r.integers(205,241)); objs=[]
    for (co,sh),cell in zip(pairs,cells):
        x,y=grid[int(cell)]
        objs.append({'color':co,'shape':sh,'center':[x+int(r.integers(-4,5)),y+int(r.integers(-4,5))],'radius':int(r.integers(11,15))})
    return {'split':split,'ref':ref,'rep':rep,'layout_id':f'a-{split}-{ref:02}-{rep:02}','background':bg,'objects':objs}
def render(base,condition,variant):
    sp,ref,rep=base['split'],base['ref'],base['rep']; rot,shift,occl=CONDITIONS[condition]
    angles=rng(sp,ref,rep,1).uniform(-math.pi/4,math.pi/4,size=8)
    photo=rng(sp,ref,rep,2);gains=photo.uniform(.70,1.25,3);light=float(photo.uniform(.75,1.10));wash=float(photo.uniform(.02,.14))
    noise=rng(sp,ref,rep,3).normal(0,9,(v1.SIZE,v1.SIZE,3))
    c,s=v1.COMBOS[ref]
    original=base['objects']; true=original[0]
    ang=lambda sh,i: float(angles[i]) if rot and sh!='circle' else 0.
    target=v1.shape_mask(s,*true['center'],true['radius'],ang(s,0))
    occ=v1.occlusion_mask(target,rng(sp,ref,rep,4)) if occl else np.zeros_like(target)
    rgb=np.full((v1.SIZE,v1.SIZE,3),base['background'],dtype=np.float64)
    filled=np.zeros_like(target); actual=[]
    for i,o in enumerate(original):
        if i==0 and variant=='removed':continue
        a=dict(o)
        if i==0 and variant=='wrong_shape':a['shape']=original[1]['shape']
        if i==0 and variant=='wrong_color':a['color']=original[2]['color']
        angle=ang(a['shape'],i)
        mask=v1.shape_mask(a['shape'],*a['center'],a['radius'],angle)
        assert not (filled&mask).any()
        if i!=0:assert not (occ&mask).any()
        filled|=mask;rgb[mask]=v1.COLORS[a['color']]
        actual.append({**a,'index':i,'angle_rad':angle})
    rgb[occ]=120
    if shift:rgb=light*((1-wash)*rgb+wash*172)*gains;rgb+=noise
    rgb=np.clip(np.rint(rgb),0,255).astype(np.uint8)
    vis=target&~occ if variant=='present' else np.zeros_like(target)
    scene=base['layout_id']+'-'+condition+'-'+variant
    present=variant=='present'; assert sum(a['color']==c and a['shape']==s for a in actual)==int(present)
    prompt={'scene_id':scene,'image':f'images/{scene}.png','prompt':f'Point to the {c} {s}.'}
    label={'scene_id':scene,'layout_id':base['layout_id'],'split':sp,'reference':ref,'replicate':rep,'condition':condition,'variant':variant,'present':int(present),'color':c,'shape':s,'background':base['background'],'objects':actual,'layout_sha256':sha(j({'background':base['background'],'objects':original}).encode()),'image_sha256':sha(rgb.tobytes()),'visible_sha256':sha(vis.astype(np.uint8).tobytes()),'visible_mask':f'masks/{scene}.png','visible_area':int(vis.sum())}
    return rgb,vis,prompt,label
def generate(source, work, out):
    prior=set()
    for p in source.rglob('*.jsonl'):
        if 'annotations' not in p.name:continue
        for a in read_jsonl(p):
            if a.get('image_sha256'):prior.add(a['image_sha256'])
    digests=set();layouts_by_split={sp:set() for sp in SPLITS}
    for sp,reps in SPLITS.items():
        d=work/sp; (d/'images').mkdir(parents=True,exist_ok=True);(d/'masks').mkdir(exist_ok=True)
        prompts=[];labels=[]
        for ref in range(18):
            for rep in range(reps):
                base=layout(sp,ref,rep)
                for cond in CONDITIONS:
                    for var in VARIANTS:
                        rgb,vis,p,a=render(base,cond,var)
                        assert a['image_sha256'] not in prior and a['image_sha256'] not in digests
                        digests.add(a['image_sha256']);layouts_by_split[sp].add(a['layout_sha256'])
                        Image.fromarray(rgb).save(d/p['image'],compress_level=1);Image.fromarray(vis.astype(np.uint8)*255).save(d/a['visible_mask'],compress_level=1)
                        prompts.append(p);labels.append(a)
        write_jsonl(d/'prompts.jsonl',prompts);write_jsonl(d/'annotations.jsonl',labels)
        write_jsonl(out/f'{sp}_prompts.jsonl',prompts);write_jsonl(out/f'{sp}_annotations.jsonl',labels)
    assert not layouts_by_split['dev']&layouts_by_split['test']
    (out/'disjointness.json').write_text(j({'prior_image_digests':len(prior),'fresh_images':len(digests),'dev_layouts':len(layouts_by_split['dev']),'test_layouts':len(layouts_by_split['test']),'dev_test_layout_overlap':0,'prior_image_overlap':0})+'\n')
def evidence(rgb,prompt):
    c,s=v1.parse_prompt(prompt); components=v1.color_components(rgb,c)
    if not components:return {'x':63,'y':63,'components':0,'iou':-2.,'margin':-2.}
    cands=[]
    for m in components:
        crop=v1.normalized_mask(m);scores={sh:max(v1.intersection_over_union(crop,t) for t in ts) for sh,ts in BANK.items()}
        cands.append((scores[s],int(m.sum()),scores,m))
    q,_,scores,m=max(cands,key=lambda a:(a[0],a[1]))
    x,y=v1.nearest_centroid(m)
    return {'x':x,'y':y,'components':len(components),'iou':q,'margin':q-max(v for key,v in scores.items() if key!=s)}
def predict(work,out):
    for sp in SPLITS:
        rows=[]
        for p in read_jsonl(work/sp/'prompts.jsonl'):
            rgb=np.asarray(Image.open(work/sp/p['image']).convert('RGB'))
            rows.append({'scene_id':p['scene_id'],**evidence(rgb,p['prompt'])})
        write_csv(out/f'{sp}_raw_predictions.csv',rows)
    (out/'PREDICTIONS.sha256').write_text(''.join(f'{sha((out/f"{s}_raw_predictions.csv").read_bytes())}  {s}_raw_predictions.csv\n' for s in SPLITS))
def scored(sp,work,out):
    pred={a['scene_id']:a for a in read_csv(out/f'{sp}_raw_predictions.csv')}
    rows=[]
    for a in read_jsonl(work/sp/'annotations.jsonl'):
        p=pred[a['scene_id']];x,y=int(p['x']),int(p['y']);mask=np.asarray(Image.open(work/sp/a['visible_mask']))>0
        hit=int(mask[y,x])
        rows.append({**{k:a[k] for k in ('scene_id','layout_id','reference','condition','variant','present')},'hit':hit,'components':int(p['components']),'iou':float(p['iou']),'margin':float(p['margin']),'x':x,'y':y})
    return rows
def accept(r,rule,cutoffs):
    if rule=='always':return True
    if not r['components']:return False
    if rule=='component':return True
    return r[rule.split('_')[0]]>=cutoffs[rule]
def utility(rows,accepted):
    npos=sum(r['present'] for r in rows); nneg=len(rows)-npos
    pc=sum(a and r['present'] and r['hit'] for r,a in zip(rows,accepted))
    nr=sum(not a and not r['present'] for r,a in zip(rows,accepted))
    return (pc/npos+nr/nneg)/2
def calibrate(work,out):
    dev=scored('dev',work,out);cuts={};metrics={}
    for name in ('iou_mixed','margin_mixed','iou_clean','margin_clean'):
        kind,which=name.split('_');rows=dev if which=='mixed' else [r for r in dev if r['condition']=='clean']
        candidates=sorted({-2.,2.,*(r[kind] for r in rows if r['components'])})
        vals=[utility(rows,[r['components']>0 and r[kind]>=x for r in rows]) for x in candidates]
        best=max(vals);cuts[name]=candidates[vals.index(best)];metrics[name]={'utility':best,'calibration_rows':len(rows),'candidates':len(candidates)}
    (out/'thresholds.json').write_text(j({'cuts':cuts,'development':metrics,'dev_predictions_sha256':sha((out/'dev_raw_predictions.csv').read_bytes())})+'\n')
    (out/'THRESHOLDS.sha256').write_text(f'{sha((out/"thresholds.json").read_bytes())}  thresholds.json\n')
def verify_hashes(out,name):
    for l in (out/name).read_text().splitlines():
        d,p=l.split(maxsplit=1);assert sha((out/p).read_bytes())==d
def summarize(work,out):
    verify_hashes(out,'PREDICTIONS.sha256');verify_hashes(out,'THRESHOLDS.sha256')
    cuts=json.loads((out/'thresholds.json').read_text())['cuts'];rules=('always','component','iou_mixed','margin_mixed','iou_clean','margin_clean')
    data=scored('test',work,out)
    decisions=[]
    for r in data:
        for rule in rules:decisions.append({**r,'rule':rule,'accept':int(accept(r,rule,cuts))})
    write_csv(out/'test_decisions.csv',decisions)
    def metrics(rows,rule,condition):
        pos=[r for r in rows if r['present']];neg=[r for r in rows if not r['present']]
        ph=sum(r['accept'] and r['hit'] for r in pos);pw=sum(r['accept'] and not r['hit'] for r in pos);pa=len(pos)-ph-pw
        nf=sum(r['accept'] for r in neg);nr=len(neg)-nf;tot=ph+pw+nf
        return {'rule':rule,'condition':condition,'present':len(pos),'absent':len(neg),'present_hit_accept':ph,'present_wrong_accept':pw,'present_abstain':pa,'absent_false_accept':nf,'absent_reject':nr,'utility':(ph/len(pos)+nr/len(neg))/2,'coverage':tot/len(rows),'accepted_correctness':ph/tot if tot else ''}
    summary=[]
    for rule in rules:
        rows=[r for r in decisions if r['rule']==rule]
        for cond in ('all',*CONDITIONS):summary.append(metrics(rows if cond=='all' else [r for r in rows if r['condition']==cond],rule,cond))
    write_csv(out/'summary.csv',summary)
    negatives=[]
    for rule in rules:
        for cond in ('all',*CONDITIONS):
            for variant in VARIANTS[1:]:
                rows=[r for r in decisions if r['rule']==rule and r['variant']==variant and (cond=='all' or r['condition']==cond)]
                negatives.append({'rule':rule,'condition':cond,'variant':variant,'n':len(rows),'false_accept':sum(r['accept'] for r in rows)})
    write_csv(out/'negative_types.csv',negatives)
    groups=defaultdict(list)
    for r in data:groups[(r['reference'],r['layout_id'])].append(r)
    deltas=[];byref=defaultdict(list)
    for (ref,lid),rows in sorted(groups.items()):
        assert len(rows)==16
        val=utility(rows,[accept(r,'iou_mixed',cuts) for r in rows])-utility(rows,[accept(r,'component',cuts) for r in rows])
        byref[ref].append(val)
    mat=np.array([byref[k] for k in sorted(byref)])
    r=np.random.default_rng(BOOT); ix=r.integers(0,4,(3000,18,4))
    draws=mat[np.arange(18)[None,:,None],ix].mean(axis=(1,2))
    (out/'primary_bootstrap.json').write_text(j({'mean_layout_difference':float(mat.mean()),'interval95':np.quantile(draws,[.025,.975]).tolist(),'draws':3000,'seed':BOOT,'strata':18,'layouts_per_stratum':4})+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('generate','predict','calibrate','summarize'));p.add_argument('--source',type=pathlib.Path,required=True);p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);load_source(a.source)
    if a.stage=='generate':generate(a.source,a.work,a.out)
    elif a.stage=='predict':predict(a.work,a.out)
    elif a.stage=='calibrate':calibrate(a.work,a.out)
    else:summarize(a.work,a.out)
