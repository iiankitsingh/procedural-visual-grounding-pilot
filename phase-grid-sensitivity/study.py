import argparse,bisect,csv,json,math,random
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from previous_loader import load
SCALES=(20,50,100,200); RADII=(0,2,4,8)
FULL=((F(0),F(1)),)
def bounds(box,size,r):
    a,b,c,d=map(F,box);w,h=size
    return ((a+r,c-r,w),(b+r,d-r,h))
def mod_intervals(axis,n):
    lo,hi,d=axis
    if hi<=lo:return ()
    a,b=lo*n/d,hi*n/d
    if b-a>=1:return FULL
    fa,fb=a-math.floor(a),b-math.floor(b)
    if math.floor(a)==math.floor(b):return ((fa,fb),)
    return tuple((l,h) for l,h in ((fa,F(1)),(F(0),fb)) if h>l)
def length(intervals):
    return sum((h-l for l,h in intervals),F(0))
def direct_axis(axis,n,mode,phase=F(1,2)):
    lo,hi,d=axis
    if hi<lo:return False
    if mode=="end":den=n-1; shift=0; mul=1
    else:den=n*phase.denominator; shift=phase.numerator; mul=phase.denominator
    # Direct integer pixel containment for every displayed grid point.
    return any(lo.numerator*den<=(i*mul+shift)*d*lo.denominator and (i*mul+shift)*d*hi.denominator<=hi.numerator*den for i in range(n))
def axis_ok(axis,n,mode,phase=F(1,2)):
    lo,hi,d=axis
    if hi<lo:return False
    if mode=="end": a,b=lo*(n-1)/d,hi*(n-1)/d
    else:a,b=lo*n/d-phase,hi*n/d-phase
    return max(0,math.ceil(a))<=min(n-1,math.floor(b))
def point_ok(ax,n,mode,phases=(F(1,2),F(1,2))):
    return all(axis_ok(a,n,mode,p) for a,p in zip(ax,phases))
def direct_point(ax,n,mode,phases=(F(1,2),F(1,2))):
    return all(direct_axis(a,n,mode,p) for a,p in zip(ax,phases))
def phase_info(ax,n):
    xs,ys=(mod_intervals(a,n) for a in ax)
    return xs,ys,length(xs)*length(ys)
def distribution(infos,probes=()):
    # Integrate exact partition of phase space using a 2D rectangle sweep.
    # Breakpoints remain rational. Only cell area and histogram weights use float64.
    xb=sorted({F(0),F(1)}|{v for x,y,p in infos for i in x for v in i})
    yb=sorted({F(0),F(1)}|{v for x,y,p in infos for i in y for v in i})
    xi={x:i for i,x in enumerate(xb)};yi={y:i for i,y in enumerate(yb)}
    events=defaultdict(list)
    for xs,ys,p in infos:
        for a,b in xs:
            for c,d in ys:
                events[xi[a]].append((yi[c],yi[d],1)); events[xi[b]].append((yi[c],yi[d],-1))
    active=np.zeros(len(yb),dtype=np.int32);hist=np.zeros(len(infos)+1,dtype=np.float64)
    wy=np.array([float(b-a) for a,b in zip(yb,yb[1:])])
    requests=defaultdict(list);skipped=0
    for k,(u,v) in enumerate(probes):
        if u in xi or v in yi:skipped+=1;continue
        requests[bisect.bisect_right(xb,u)-1].append((bisect.bisect_right(yb,v)-1,k))
    actual={}
    for i,(a,b) in enumerate(zip(xb,xb[1:])):
        for l,h,sign in events[i]:active[l]+=sign;active[h]-=sign
        counts=np.cumsum(active[:-1],dtype=np.int32)
        assert counts.min()>=0 and counts.max()<=len(infos)
        hist+=float(b-a)*np.bincount(counts,weights=wy,minlength=len(hist))
        for j,k in requests[i]:actual[k]=int(counts[j])
    total=float(hist.sum())
    expected=float(sum((p for x,y,p in infos),F(0)))
    grid=np.arange(len(hist));mean=float(np.dot(hist,grid))
    assert abs(total-1)<1e-10 and abs(mean-expected)<1e-8,(total,mean,expected)
    return hist,actual,skipped,len(xb)-1,len(yb)-1,expected
def stats(hist,infos,expected):
    support=np.flatnonzero(hist>0);cdf=np.cumsum(hist)
    quant=lambda q:int(np.searchsorted(cdf,q))
    variance=float(np.dot(hist,(np.arange(len(hist))-expected)**2))
    other=float(sum((p*(1-p) for x,y,p in infos),F(0)))
    return dict(shared_sd=f"{math.sqrt(variance):.8f}",independent_sd=f"{math.sqrt(other):.8f}",phase_min=int(support[0]),phase_q05=quant(.05),phase_median=quant(.5),phase_q95=quant(.95),phase_max=int(support[-1]))
def run(data,out):
    rows,audit=load(data);out.mkdir(parents=True,exist_ok=True)
    result=[];hrows=[]
    rng=random.Random(25361)
    probes=[(F(rng.randrange(1,1009),1009),F(rng.randrange(1,1013),1013)) for _ in range(12)]
    for corpus in ("screenspot","osworld"):
        for s in SCALES:
            n=s+1
            for r in RADII:
                selected=[(typ,bounds(box,size,r)) for c,typ,box,size in rows if c==corpus]
                values=[]
                for typ,ax in selected:
                    end=point_ok(ax,n,"end");mid=point_ok(ax,n,"mid")
                    assert end==direct_point(ax,n,"end") and mid==direct_point(ax,n,"mid")
                    audit["real_direct_checks"]+=2
                    values.append((typ,end,mid,phase_info(ax,n)))
                infos=[x[3] for x in values]
                hist,actual,skip,nx,ny,expected=distribution(infos,probes)
                for k,v in actual.items():
                    independent=sum(point_ok(ax,n,"phase",probes[k]) for typ,ax in selected)
                    assert v==independent,(corpus,s,r,k,v,independent)
                audit["global_probe_checks"]+=len(actual);audit["boundary_probes_skipped"]+=skip
                for stratum in ("all","icon","text") if corpus=="screenspot" else ("all",):
                    subset=[v for v in values if stratum=="all" or v[0]==stratum]
                    e=sum(v[1] for v in subset);m=sum(v[2] for v in subset)
                    gain=sum(v[2] and not v[1] for v in subset);loss=sum(v[1] and not v[2] for v in subset)
                    assert m-e==gain-loss
                    ex=float(sum((v[3][2] for v in subset),F(0)))
                    row=dict(corpus=corpus,stratum=stratum,scale=s,tolerance_px=r,n=len(subset),pairs=n*n,end=e,mid=m,gain=gain,loss=loss,phase_expected=f"{ex:.9f}",phase_min="",phase_q05="",phase_median="",phase_q95="",phase_max="",shared_sd="",independent_sd="",x_cells="",y_cells="")
                    if stratum=="all":
                        assert abs(ex-expected)<1e-9
                        row.update(stats(hist,infos,expected),x_cells=nx,y_cells=ny)
                        for k,v in enumerate(hist):
                            if v>0:hrows.append(dict(corpus=corpus,scale=s,tolerance_px=r,represented=k,probability=f"{v:.12g}"))
                    result.append(row)
                print(corpus,s,r,flush=True)
    for name,data in [("summary.csv",result),("phase_histogram.csv",hrows)]:
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n");w.writeheader();w.writerows(data)
    (out/"audit.json").write_text(json.dumps(audit,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.data,a.out)
