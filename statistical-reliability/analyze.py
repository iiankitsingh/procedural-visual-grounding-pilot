"""Retrospective, paired bootstrap audit and independent synthetic coverage study."""
from __future__ import annotations
import argparse, csv, hashlib, json, math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

COMMIT="940ec86a87d6d62644cc9a039166da8266ad8687"
SOURCES={
    "factorial": ("factorial-extension/results/test_scores.csv","dfbafa889957780141d3d65def034b603a21a4bce5b8453afcee1dca2d334486"),
    "oracle": ("oracle-decomposition/results/scores.csv","61b4e4c4539e57f957d176f39bfc8abea59caff37ff3bcb23dfa031f49e9480b"),
    "siglip": ("siglip-study/results/scores.csv","4bd4639db9f462e028fa521e50282b69f51f5bea5f32dbafdd7bac15c93438f8"),
}
NBOOT=10000
SIM_N=2000
Z=1.95996398454

def load_verified(root, key):
    path, digest=SOURCES[key]
    file=Path(root)/path
    if hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"Source SHA mismatch: {path}")
    with file.open(newline="") as f: return list(csv.DictReader(f))

def paired(rows, base_method, new_method, fields):
    by={}
    for row in rows:
        if row["method"] not in (base_method,new_method): continue
        key=(row["scene_id"],row["method"])
        if key in by: raise ValueError(f"Duplicate {key}")
        if row["hit"] not in ("0","1"): raise ValueError("Non-binary hit")
        by[key]=row
    pairs=[]
    for scene in sorted({scene for scene,_ in by}):
        a,b=by.get((scene,base_method)),by.get((scene,new_method))
        if a is None or b is None: raise ValueError(f"Unpaired {scene}")
        if any(a[f]!=b[f] for f in fields): raise ValueError(f"Metadata mismatch {scene}")
        pairs.append({"scene_id":scene,**{f:a[f] for f in fields},"a":int(a["hit"]),"b":int(b["hit"]),"d":int(b["hit"])-int(a["hit"])})
    if not pairs: raise ValueError("No paired scenes")
    return pairs

def design(pairs, seed):
    if len(pairs)!=1152: raise ValueError("Expected 1152 paired scenes")
    bases=defaultdict(list)
    for row in pairs: bases[row["base_id"]].append(row)
    if len(bases)!=72: raise ValueError("Expected 72 layouts")
    out=[]
    for base,rows in sorted(bases.items()):
        if len(rows)!=16 or {r["condition"] for r in rows}!={format(i,"04b") for i in range(16)}: raise ValueError(f"Unbalanced {base}")
        ref={(r["ref"],r["target_color"],r["target_shape"]) for r in rows}
        if len(ref)!=1: raise ValueError(f"Mixed reference {base}")
        ref,color,shape=ref.pop()
        for r in rows:
            if r["condition"]!="".join(r[f] for f in ("rotation","photometric","noise","occlusion")): raise ValueError("Condition mismatch")
        out.append({"seed":seed,"base":base,"ref":ref,"shape":shape,"color":color,"d":sum(r["d"] for r in rows)/16})
    refs=Counter(r["ref"] for r in out)
    if len(refs)!=18 or set(refs.values())!={4}: raise ValueError("Expected 18 refs x4")
    return out

def interval(draws):
    return [float(v) for v in np.quantile(draws,[.025,.975])]
def iid_draws(d, rng, draws=NBOOT):
    d=np.asarray(d); probs=np.array([np.count_nonzero(d==v) for v in (-1,0,1)])/len(d)
    c=rng.multinomial(len(d),probs,size=draws)
    return (c[:,2]-c[:,0])/len(d)
def strat_draws(groups,rng,draws=NBOOT):
    total=np.zeros(draws); n=0
    for x in groups.values():
        v=np.asarray(x,dtype=float); n+=len(v)
        total+=v[rng.integers(len(v),size=(draws,len(v)))].sum(axis=1)
    return total/n

def groups(rows):
    out=defaultdict(list)
    for r in rows: out[(r["seed"],r["ref"])].append(r["d"])
    return out
def estimate(pairs, layouts, iid_rng, cluster_rng):
    d=np.array([r["d"] for r in pairs]); ld=np.array([r["d"] for r in layouts])
    iid=iid_draws(d,iid_rng); cluster=strat_draws(groups(layouts),cluster_rng)
    ci,cc=interval(iid),interval(cluster)
    counts=Counter(int(v) for v in d)
    loo=(len(ld)*ld.mean()-ld)/(len(ld)-1)
    return {"scenes":len(d),"layouts":len(ld),"a_hits":sum(r["a"] for r in pairs),"b_hits":sum(r["b"] for r in pairs),
            "gain":counts[1],"loss":counts[-1],"tie":counts[0],"effect":float(d.mean()),
            "iid_ci":ci,"cluster_ci":cc,"cluster_to_iid_width":(cc[1]-cc[0])/(ci[1]-ci[0]) if ci[1]>ci[0] else None,
            "iid_bootstrap_se":float(iid.std(ddof=1)),"cluster_bootstrap_se":float(cluster.std(ddof=1)),
            "positive_layouts":int((ld>0).sum()),"negative_layouts":int((ld<0).sum()),"zero_layouts":int((ld==0).sum()),
            "leave_one_layout_out":[float(loo.min()),float(loo.max())]},cluster

def siglip(rows,rng):
    p=paired(rows,"classical_matched","siglip_joint",["condition","target_color","target_shape"])
    cnt=Counter(r["condition"] for r in p)
    if len(cnt)!=5 or set(cnt.values())!={24}: raise ValueError("Bad SigLIP design")
    g=defaultdict(list)
    for r in p: g[r["condition"]].append(r["d"])
    outcome=Counter((r["a"],r["b"]) for r in p)
    return {"scenes":len(p),"both_correct":outcome[(1,1)],"both_wrong":outcome[(0,0)],"gain":outcome[(0,1)],"loss":outcome[(1,0)],
            "a_hits":sum(r["a"] for r in p),"b_hits":sum(r["b"] for r in p),
            "effect":sum(r["d"] for r in p)/len(p),"paired_condition_stratified_ci":interval(strat_draws(g,rng)),
            "by_condition":{k:{"n":len(v),"effect":float(np.mean(v)),"gain":v.count(1),"loss":v.count(-1)} for k,v in sorted(g.items())}}

def simulate(rng, replicates=SIM_N, clusters=144, size=16):
    p=np.array([.05,.75,.20]); true=float(p[2]-p[0])
    out=[]
    for conc in (None,50,10,2):
        sums=np.zeros(6); covered=np.zeros(2,dtype=int); done=0
        for begin in range(0,replicates,100):
            batch=min(100,replicates-begin)
            probs=np.broadcast_to(p,(batch,clusters,3)) if conc is None else rng.dirichlet(p*conc,size=(batch,clusters))
            c=rng.multinomial(size,probs); d=c[:,:,2]-c[:,:,0]; d2=c[:,:,2]+c[:,:,0]
            mu=d.sum(axis=1)/(clusters*size)
            se_iid=np.sqrt((d2.sum(axis=1)-clusters*size*mu**2)/(clusters*size-1)/(clusters*size))
            se_cluster=(d/size).std(axis=1,ddof=1)/np.sqrt(clusters)
            covered+=np.array([np.count_nonzero(abs(mu-true)<=Z*se_iid),np.count_nonzero(abs(mu-true)<=Z*se_cluster)])
            sums+=np.array([se_iid.sum(),se_cluster.sum(),(2*Z*se_iid).sum(),(2*Z*se_cluster).sum(),mu.sum(),np.square(mu-true).sum()])
            done+=batch
        cover=covered/done
        out.append({"concentration":conc,"replicates":done,"clusters":clusters,"rows_per_cluster":size,"true_effect":true,
                    "iid_coverage":float(cover[0]),"cluster_coverage":float(cover[1]),
                    "iid_coverage_mcse":float(np.sqrt(cover[0]*(1-cover[0])/done)),
                    "cluster_coverage_mcse":float(np.sqrt(cover[1]*(1-cover[1])/done)),
                    "iid_mean_width":float(sums[2]/done),"cluster_mean_width":float(sums[3]/done),
                    "mean_se_ratio":float(sums[1]/sums[0]),
                    "theoretical_se_ratio":float(np.sqrt(1 if conc is None else 1+(size-1)/(conc+1))),
                    "mean_effect":float(sums[4]/done),"rmse_effect":float(np.sqrt(sums[5]/done))})
    return out

def main(root, output):
    fields=["base_id","ref","condition","target_color","target_shape","rotation","photometric","noise","occlusion"]
    by={s:paired(load_verified(root,s),"v1_color_shape","rotation_bank",fields) for s in ("factorial","oracle")}
    layout={s:design(p,s) for s,p in by.items()}
    if set(r["scene_id"] for r in by["factorial"]) & set(r["scene_id"] for r in by["oracle"]): raise ValueError("Overlapping scene IDs")
    if set(r["base"] for r in layout["factorial"]) & set(r["base"] for r in layout["oracle"]): raise ValueError("Overlapping layout IDs")
    assert [(sum(r["a"] for r in by[s]),sum(r["b"] for r in by[s])) for s in by]==[(889,1053),(870,1065)]
    ir=np.random.default_rng(2026122607); cr=np.random.default_rng(2026122608)
    res={}; draws={}
    for s,p in by.items(): res[s],draws[s]=estimate(p,layout[s],ir,cr)
    all_p=by["factorial"]+by["oracle"]; all_l=layout["factorial"]+layout["oracle"]
    res["pooled"],_=estimate(all_p,all_l,ir,cr)
    contrasts={"oracle_minus_factorial":res["oracle"]["effect"]-res["factorial"]["effect"],"cluster_ci":interval(draws["oracle"]-draws["factorial"])}
    shape={}
    for sh in sorted({r["shape"] for r in all_l}):
        p=[r for r in all_p if r["target_shape"]==sh]; l=[r for r in all_l if r["shape"]==sh]
        shape[sh],_=estimate(p,l,ir,cr)
    sg=siglip(load_verified(root,"siglip"),cr)
    assert (sg["a_hits"],sg["b_hits"])==(95,102)
    result={"source_commit":COMMIT,"source_hashes":{k:dict(path=v[0],sha256=v[1]) for k,v in SOURCES.items()},
            "numpy":np.__version__,"bootstrap_draws":NBOOT,"paired_effects":res,"seed_contrast":contrasts,"pooled_by_shape":shape,"siglip":sg,"simulation":simulate(np.random.default_rng(2026122609))}
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    (output/"results.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    with (output/"layout_effects.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["seed","base","ref","shape","color","d"]);w.writeheader();w.writerows(all_l)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--source",required=True);ap.add_argument("--output",required=True);a=ap.parse_args();main(a.source,a.output)
