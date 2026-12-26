"""Fixed-corpus geometry only. No model, interface, or real pointer interaction."""
import argparse, csv, json
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from prior_loader import load, fits

SCALES=(20,50,100,200)
RADII=(2,4,8)
KINDS=("uniform","triangular")

def cdf(x,r,kind):
    if x<=-r: return F(0)
    if x>=r: return F(1)
    if kind=="uniform": return (x+r)/(2*r)
    if x<=0: return (x+r)**2/(2*r*r)
    return 1-(r-x)**2/(2*r*r)

def nearest(a,b,d,s):
    q=(a+b)*s/(2*d)
    lo=q.numerator//q.denominator
    i=lo+int(q-lo>F(1,2))
    return F(i*d,s)

def axis_prob(a,b,p,r,kind):
    return cdf(b-p,r,kind)-cdf(a-p,r,kind)

def probability(box,size,s,r,kind):
    a,b,c,d=map(F,box)
    w,h=size
    return axis_prob(a,c,nearest(a,c,w,s),r,kind)*axis_prob(b,d,nearest(b,d,h,s),r,kind)

def independent_axis(a,b,dim,s,r,kind):
    # Enumerate every grid point and calculate overlaps through direct integration,
    # not CDF inversion or center rounding.
    p=np.arange(s+1,dtype=float)*float(dim)/s
    x=np.maximum(float(a)-p,-r)
    y=np.minimum(float(b)-p,r)
    if kind=="uniform":
        return float(np.max(np.maximum(0,y-x)/(2*r)))
    xn=np.minimum(x,0); yn=np.minimum(y,0)
    xp=np.maximum(x,0); yp=np.maximum(y,0)
    negative=np.where(yn>xn,(yn-xn)*(2*r+xn+yn)/(2*r*r),0)
    positive=np.where(yp>xp,(yp-xp)*(2*r-xp-yp)/(2*r*r),0)
    return float(np.max(negative+positive))

def independent(box,size,s,r,kind):
    a,b,c,d=box;w,h=size
    return independent_axis(a,c,w,s,r,kind)*independent_axis(b,d,h,s,r,kind)

def decimal(x): return f"{float(x):.10f}"

def run(data,out):
    rows,audit=load(data);out.mkdir(parents=True,exist_ok=True)
    groups={}
    maxdelta=0.
    for corpus,g,box,size in rows:
        for s in SCALES:
            for r in RADII:
                u,t=(probability(box,size,s,r,k) for k in KINDS)
                for k,v in zip(KINDS,(u,t)):
                    delta=abs(float(v)-independent(box,size,s,r,k))
                    maxdelta=max(maxdelta,delta);assert delta<1e-10
                    audit["independent_probability_checks"]+=1
                robust=fits(box,size,(s+1,s+1),r)
                assert robust==(u==1)==(t==1)
                assert (u==0)==(t==0)
                audit["worstcase_equivalence_checks"]+=1
                for stratum in ("all",g) if corpus=="screenspot" else ("all",):
                    key=corpus,stratum,s,r
                    groups.setdefault(key,[]).append((u,t))
    summary=[]
    for (c,g,s,r),vs in sorted(groups.items()):
        n=len(vs); zero=sum(u==0 for u,t in vs); full=sum(u==1 for u,t in vs)
        assert zero+full<=n
        lesser=[(u,t) for u,t in vs if u<1]
        gain=sum(t>u for u,t in vs);loss=sum(t<u for u,t in vs)
        summary.append(dict(corpus=c,stratum=g,scale=s,radius=r,n=n,worstcase_full=full,
            zero_probability=zero,intermediate=n-zero-full,mean_uniform=decimal(sum(u for u,t in vs)/n),
            mean_triangular=decimal(sum(t for u,t in vs)/n),
            mean_uniform_nonrobust=decimal(sum(u for u,t in lesser)/len(lesser)) if lesser else "",
            mean_triangular_nonrobust=decimal(sum(t for u,t in lesser)/len(lesser)) if lesser else "",
            triangular_gain=gain,triangular_loss=loss,triangular_tie=n-gain-loss))
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator="\n");w.writeheader();w.writerows(summary)
    report=dict(audit);report["max_abs_independent_delta"]=f"{maxdelta:.12g}"
    (out/"audit.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.data,a.out)
