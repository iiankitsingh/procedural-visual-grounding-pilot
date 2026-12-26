from __future__ import annotations
import argparse,csv,hashlib,importlib.util,json,math,os,pathlib,sys,time
from collections import defaultdict
import numpy as np
from PIL import Image
ROOT=pathlib.Path(__file__).resolve().parent
SEED=2026122727;BOOT=2026122728
SPLITS={'dev':1,'test':2};CONDS=('clean','joint')
SOURCE='e1fa2c3148d6c1f6413e0239668f3bab61d836b5'
SIGLIP_SHA='7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed'
def dh(b):return hashlib.sha256(b).hexdigest()
def fh(p):return dh(p.read_bytes())
def jj(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def dump(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(jj(x)+'\n');tmp.replace(p)
def jlines(p,x):p.write_text(''.join(jj(r)+'\n' for r in x))
def readj(p):return json.loads(p.read_text())
def readjl(p):return [json.loads(l) for l in p.read_text().splitlines()]
def csvout(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def csvin(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def load(source):
    global ground,old
    path=source/'siglip-study/experiment.py'
    assert fh(source/'grounding.py')=='05ec4ef01632cf95dd815ad30c84069898ca9851a0dc18b9bce61537bcdd0838'
    assert fh(path)==(ROOT/'SOURCE_SIGLIP.sha256').read_text().strip(' \n')
    spec=importlib.util.spec_from_file_location('frozen_siglip',path);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    ground=old.load_benchmark(source)
def rng(split,ref,rep,stream):return np.random.default_rng(np.random.SeedSequence([SEED,1 if split=='dev' else 2,ref,rep,stream]))
def choose(r,seq):return seq[int(r.integers(len(seq)))]
def layout(split,ref,rep):
    r=rng(split,ref,rep,0); c,s=ground.COMBOS[ref]; combos=list(ground.COMBOS)
    n1=(c,choose(r,[sh for sh in ground.SHAPES if sh!=s]));n2=(choose(r,[co for co in ground.COLORS if co!=c]),s);n3=choose(r,[p for p in combos if p[0]!=c and p[1]!=s])
    reserved=[n1,n2,n3]
    used=[(c,s),choose(r,[p for p in combos if p[0]==c and p[1]!=s and p not in reserved]),choose(r,[p for p in combos if p[0]!=c and p[1]==s and p not in reserved])]
    rest=[p for p in combos if p not in used+reserved];used.extend([rest[int(i)] for i in r.choice(len(rest),5,replace=False)])
    grid=[(x,y) for y in (22,64,106) for x in (22,64,106)];cells=r.choice(9,8,replace=False);objs=[]
    for (co,sh),cell in zip(used,cells):
        x,y=grid[int(cell)];objs.append({'color':co,'shape':sh,'center':[x+int(r.integers(-4,5)),y+int(r.integers(-4,5))],'radius':int(r.integers(11,15))})
    return {'layout_id':f'n-{split}-{ref:02}-{rep:02}','split':split,'ref':ref,'rep':rep,'bg':int(r.integers(205,241)),'objects':objs,'queries':[{'kind':k,'color':co,'shape':sh} for k,(co,sh) in zip(('present','wrong_shape','wrong_color','unrelated'),[(c,s),*reserved])]}
def render(base,cond):
    sp,ref,rep=base['split'],base['ref'],base['rep'];joint=cond=='joint';angles=rng(sp,ref,rep,1).uniform(-math.pi/4,math.pi/4,8)
    im=np.full((128,128,3),base['bg'],dtype=np.float64);occupied=np.zeros((128,128),bool);actual=[];masks=[]
    for i,o in enumerate(base['objects']):
        angle=float(angles[i]) if joint and o['shape']!='circle' else 0.;mask=ground.shape_mask(o['shape'],*o['center'],o['radius'],angle);assert not (occupied&mask).any();occupied|=mask;masks.append(mask);im[mask]=ground.COLORS[o['color']];actual.append({**o,'angle_rad':angle})
    occlusion=ground.occlusion_mask(masks[0],rng(sp,ref,rep,4)) if joint else np.zeros_like(masks[0]);assert not any((m&occlusion).any() for m in masks[1:]);im[occlusion]=120
    if joint:
        photo=rng(sp,ref,rep,2);gains=photo.uniform(.70,1.25,3);light=float(photo.uniform(.75,1.10));wash=float(photo.uniform(.02,.14));im=light*((1-wash)*im+wash*172)*gains;im+=rng(sp,ref,rep,3).normal(0,9,(128,128,3))
    im=np.clip(np.rint(im),0,255).astype(np.uint8);visible=masks[0]&~occlusion;return im,visible,actual

def generate(source,work,out):
    prior=set();seen=set();layouts={s:set() for s in SPLITS}
    for p in source.rglob('*.jsonl'):
        if 'annotations' not in p.name:continue
        for r in readjl(p):
            if r.get('image_sha256'):prior.add(r['image_sha256'])
    for sp,nrep in SPLITS.items():
        d=work/sp;(d/'images').mkdir(parents=True,exist_ok=True);(d/'masks').mkdir(exist_ok=True);prompts=[];labels=[]
        for ref in range(18):
            for rep in range(nrep):
                base=layout(sp,ref,rep);layout_hash=dh(jj({'bg':base['bg'],'objects':base['objects']}).encode());layouts[sp].add(layout_hash)
                for cond in CONDS:
                    im,vis,actual=render(base,cond);scene=base['layout_id']+'-'+cond;h=dh(im.tobytes());assert h not in seen|prior;seen.add(h)
                    for q in base['queries']:
                        assert sum(o['color']==q['color'] and o['shape']==q['shape'] for o in actual)==int(q['kind']=='present')
                    Image.fromarray(im).save(d/'images'/f'{scene}.png',compress_level=1);Image.fromarray(vis.astype(np.uint8)*255).save(d/'masks'/f'{scene}.png',compress_level=1)
                    prompts.append({'scene_id':scene,'image':f'images/{scene}.png'})
                    labels.append({**base,'condition':cond,'scene_id':scene,'layout_sha256':layout_hash,'objects':actual,'image_sha256':h,'visible_sha256':dh(vis.astype(np.uint8).tobytes()),'mask':f'masks/{scene}.png'})
        jlines(d/'prompts.jsonl',prompts);jlines(d/'annotations.jsonl',labels);jlines(out/f'{sp}_prompts.jsonl',prompts);jlines(out/f'{sp}_annotations.jsonl',labels)
    assert not layouts['dev']&layouts['test'];dump(out/'disjointness.json',{'prior_image_digests':len(prior),'prior_overlap':0,'unique_images':len(seen),'dev_layouts':len(layouts['dev']),'test_layouts':len(layouts['test']),'split_overlap':0})
def verify_manifest(path):
    for l in path.read_text().splitlines():
        h,p=l.split(maxsplit=1);assert fh(path.parent/p)==h,(path,p)
def predict(source,work,out,model,threads):
    verify_manifest(ROOT/'FROZEN.sha256');prov=readj(model/'manifest.json');assert prov==readj(source/'siglip-study/model_provenance.json')
    identity={'frozen':fh(ROOT/'FROZEN.sha256'),'source':SOURCE,'model':prov,'threads':threads,'numpy':np.__version__,'prompts':{sp:fh(work/sp/'prompts.jsonl') for sp in SPLITS}}
    import torch,transformers
    identity.update(torch=torch.__version__,transformers=transformers.__version__)
    ip=out/'identity.json'
    if ip.exists():assert readj(ip)==identity
    else:dump(ip,identity)
    store=out/'checkpoints';store.mkdir(exist_ok=True);encoder=None;start=time.monotonic()
    texts=[f'a {c} {s}' for c,s in ground.COMBOS]
    for sp in SPLITS:
        rows=[]
        for p in readjl(work/sp/'prompts.jsonl'):
            image=work/sp/p['image'];ident=p['scene_id'];cp=store/f'{ident}.json';image_hash=fh(image)
            if cp.exists():
                saved=readj(cp);assert saved['image_file_sha256']==image_hash and saved['scene_id']==ident
            else:
                if encoder is None:encoder=old.Encoder(model,ground,threads)
                im=np.asarray(Image.open(image).convert('RGB'));crops,candidates=old.propose(im,ground)
                t=encoder.torch;inp=encoder.processor(images=crops,return_tensors='pt')
                with t.inference_mode():
                    feats=t.nn.functional.normalize(encoder.model.get_image_features(**inp),dim=-1);text=t.stack([encoder.text[x] for x in texts]);scores=(feats@text.T).cpu().numpy()
                assert scores.shape==(9,18) and np.isfinite(scores).all()
                saved={'scene_id':ident,'image_file_sha256':image_hash,'candidates':candidates,'similarities':scores.tolist()};dump(cp,saved)
                print(ident,round(time.monotonic()-start,1),flush=True)
            rows.append(saved)
        jlines(out/f'{sp}_raw.jsonl',rows)
    (out/'PREDICTIONS.sha256').write_text(''.join(f'{fh(out/f"{sp}_raw.jsonl")}  {sp}_raw.jsonl\n' for sp in SPLITS))
def query_records(sp,work,out):
    raw={r['scene_id']:r for r in readjl(out/f'{sp}_raw.jsonl')};rows=[]
    for a in readjl(work/sp/'annotations.jsonl'):
        r=raw[a['scene_id']];scores=np.asarray(r['similarities']);cands=r['candidates'];mask=np.asarray(Image.open(work/sp/a['mask']))>0
        for q in a['queries']:
            ix=list(ground.COMBOS).index((q['color'],q['shape']));present=int(q['kind']=='present')
            for method,v in [('siglip',scores[:,ix]),('classical',old.classical_scores(cands,q['color'],q['shape']))]:
                winner=int(np.argmax(v));rank=sorted(v,reverse=True);point=cands[winner];x,y=point['x'],point['y'];hit=present*int(mask[y,x])
                rows.append({'scene_id':a['scene_id'],'layout_id':a['layout_id'],'ref':a['ref'],'condition':a['condition'],'kind':q['kind'],'query_color':q['color'],'query_shape':q['shape'],'present':present,'method':method,'cell':winner,'x':x,'y':y,'hit':hit,'score':float(rank[0]),'margin':float(rank[0]-rank[1])})
    return rows
def utility(rows,accept):
    pos=sum(r['present'] for r in rows);neg=len(rows)-pos;return (sum(a and r['hit'] for a,r in zip(accept,rows))/pos+sum(not a and not r['present'] for a,r in zip(accept,rows))/neg)/2
def calibration(work,out):
    verify_manifest(out/'PREDICTIONS.sha256');rows=query_records('dev',work,out);cuts={};details={};csvout(out/'dev_queries.csv',rows)
    for m in ('siglip','classical'):
        rr=[r for r in rows if r['method']==m]
        for evidence in ('score','margin'):
            key=m+'_'+evidence;values=sorted({-1e6,1e6,*[r[evidence] for r in rr]});metric=[utility(rr,[r[evidence]>=v for r in rr]) for v in values];best=max(metric);cuts[key]=values[metric.index(best)];details[key]={'dev_utility':best,'cutoffs':len(values)}
    dump(out/'thresholds.json',{'cuts':cuts,'dev_details':details,'dev_raw_sha256':fh(out/'dev_raw.jsonl')});(out/'THRESHOLDS.sha256').write_text(f'{fh(out/"thresholds.json")}  thresholds.json\n')
def summarize(work,out):
    verify_manifest(out/'PREDICTIONS.sha256');verify_manifest(out/'THRESHOLDS.sha256');cuts=readj(out/'thresholds.json')['cuts'];rows=query_records('test',work,out);csvout(out/'test_queries.csv',rows);dec=[]
    for r in rows:
        for mode in ('always','score','margin'):
            accept=mode=='always' or r[mode]>=cuts[r['method']+'_'+mode];dec.append({**r,'rule':r['method']+'_'+mode,'accept':int(accept)})
    csvout(out/'test_decisions.csv',dec);summary=[];negative=[]
    for rule in sorted({r['rule'] for r in dec}):
        for c in ('all',*CONDS):
            rr=[r for r in dec if r['rule']==rule and (c=='all' or r['condition']==c)];pos=[r for r in rr if r['present']];neg=[r for r in rr if not r['present']];hit=sum(r['accept'] and r['hit'] for r in pos);wrong=sum(r['accept'] and not r['hit'] for r in pos);fa=sum(r['accept'] for r in neg);ac=hit+wrong+fa
            summary.append({'rule':rule,'condition':c,'present':len(pos),'absent':len(neg),'correct_point':hit,'wrong_point':wrong,'present_abstain':len(pos)-hit-wrong,'false_accept':fa,'absent_reject':len(neg)-fa,'utility':(hit/len(pos)+(len(neg)-fa)/len(neg))/2,'coverage':ac/len(rr),'accepted_correctness':hit/ac if ac else ''})
            for k in ('wrong_shape','wrong_color','unrelated'):
                nn=[r for r in neg if r['kind']==k];negative.append({'rule':rule,'condition':c,'kind':k,'n':len(nn),'false_accept':sum(r['accept'] for r in nn)})
    csvout(out/'summary.csv',summary);csvout(out/'negative_types.csv',negative)
    g=defaultdict(list)
    for r in dec:
        if r['rule'] in ('siglip_always','siglip_score'):g[(r['ref'],r['layout_id'])].append(r)
    values=defaultdict(list)
    for (ref,lid),rr in sorted(g.items()):
        assert len(rr)==16;a=[r for r in rr if r['rule']=='siglip_always'];b=[r for r in rr if r['rule']=='siglip_score'];values[ref].append(utility(b,[r['accept'] for r in b])-utility(a,[True]*len(a)))
    mat=np.array([values[k] for k in sorted(values)]);assert mat.shape==(18,2);ix=np.random.default_rng(BOOT).integers(0,2,(3000,18,2));draw=mat[np.arange(18)[None,:,None],ix].mean(axis=(1,2));dump(out/'bootstrap.json',{'difference':float(mat.mean()),'interval95':np.quantile(draw,[.025,.975]).tolist(),'seed':BOOT,'draws':len(draw),'layout_strata':18,'layouts_per_stratum':2})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('generate','predict','calibrate','summarize'));p.add_argument('--source',type=pathlib.Path,required=True);p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--model',type=pathlib.Path);p.add_argument('--threads',type=int,default=3);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);load(a.source)
    if a.stage=='generate':generate(a.source,a.work,a.out)
    elif a.stage=='predict':predict(a.source,a.work,a.out,a.model,a.threads)
    elif a.stage=='calibrate':calibration(a.work,a.out)
    else:summarize(a.work,a.out)
