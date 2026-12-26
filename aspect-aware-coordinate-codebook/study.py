import argparse, csv, hashlib, json, math, statistics
from collections import Counter
from fractions import Fraction
from pathlib import Path
from fetch import OS_SHA

SCALES=(20,50,100,200)
RADII=(0,2,4,8)
def points(size,s,mode):
    w,h=size; budget=(s+1)**2
    if mode=="square":return s+1,s+1
    nx=max(2,min(math.isqrt(budget*w//h),budget//2))
    return nx,budget//nx

def axis_ok(lo,hi,dimension,n,radius):
    if hi-lo<2*radius:return False
    l=(lo+radius)*(n-1)/dimension
    r=(hi-radius)*(n-1)/dimension
    return max(0,math.ceil(l))<=min(n-1,math.floor(r))

def fits(box,size,grid,radius):
    a,b,c,d=map(Fraction,box);w,h=size;nx,ny=grid
    return axis_ok(a,c,w,nx,radius) and axis_ok(b,d,h,ny,radius)

def independent(box,size,grid,radius):
    # Direct pixel containment, no rounding of interval endpoints.
    def axis(a,b,d,n):
        return any(a+radius<=Fraction(i*d,n-1)<=b-radius for i in range(n))
    a,b,c,d=map(Fraction,box);w,h=size;nx,ny=grid
    return axis(a,c,w,nx) and axis(b,d,h,ny)

def load(data):
    rows=[]; audit=Counter();ids=set()
    m=json.loads(Path(__file__).with_name("screenspot-source-manifest.json").read_text())
    for item in m:
        raw=(data/"screenspot"/item["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==item["sha256"]
        records=json.loads(raw); assert len(records)==item["count"]
        for r in records:
            audit["screenspot_raw"]+=1
            key=("screenspot",r["id"]);assert key not in ids;ids.add(key)
            w,h=r["img_size"];a,b,c,d=r["bbox"]
            if not (0<=a<c<=w and 0<=b<d<=h):
                audit["screenspot_excluded"]+=1;continue
            rows.append(("screenspot",r["ui_type"],[a,b,c,d],(w,h)))
    raw=(data/"osworld.json").read_bytes();assert hashlib.sha256(raw).hexdigest()==OS_SHA
    for r in json.loads(raw,parse_float=Fraction):
        kind=r["box_type"];audit["osworld_"+kind]+=1
        if kind!="bbox":continue
        w,h=r["image_size"];a,b,dx,dy=map(Fraction,r["box_coordinates"]);c=a+dx;d=b+dy
        box=[max(0,a),max(0,b),min(w,c),min(h,d)]
        audit["osworld_clipped"]+=int(box!=[a,b,c,d])
        assert box[0]<box[2] and box[1]<box[3]
        rows.append(("osworld","bbox",box,(w,h)))
    assert audit["screenspot_raw"]==1581 and audit["screenspot_excluded"]==1
    assert audit["osworld_bbox"]==470 and audit["osworld_polygon"]==40 and audit["osworld_refusal"]==54
    return rows,audit

def run(data,out):
    rows,audit=load(data);out.mkdir(parents=True,exist_ok=True);summary=[]
    for corpus in ("screenspot","osworld"):
        strata=("all","icon","text") if corpus=="screenspot" else ("all",)
        for stratum in strata:
            subset=[(b,s) for c,g,b,s in rows if c==corpus and (stratum=="all" or g==stratum)]
            for s in SCALES:
                for r in RADII:
                    sq=asp=gain=loss=0;budgets=[]
                    for box,size in subset:
                        g0=points(size,s,"square");g1=points(size,s,"aspect")
                        v0=fits(box,size,g0,r);v1=fits(box,size,g1,r)
                        # independent full axis scan for all primary all-stratum cases
                        if stratum=="all":
                            assert v0==independent(box,size,g0,r) and v1==independent(box,size,g1,r)
                            audit["real_oracle_checks"]+=2
                        sq+=v0;asp+=v1;gain+=v1 and not v0;loss+=v0 and not v1
                        budgets.append(g1[0]*g1[1]/((s+1)**2))
                    assert asp-sq==gain-loss
                    summary.append(dict(corpus=corpus,stratum=stratum,scale=s,tolerance_px=r,n=len(subset),square=sq,aspect=asp,gain=gain,loss=loss,
                        net_pp=f"{100*(asp-sq)/len(subset):.6f}",avg_budget_use=f"{statistics.mean(budgets):.8f}"))
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator="\n");w.writeheader();w.writerows(summary)
    (out/"audit.json").write_text(json.dumps(audit,sort_keys=True,indent=2)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.data,a.out)
if __name__=="__main__":main()
