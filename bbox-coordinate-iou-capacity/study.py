from __future__ import annotations
import argparse,csv,json,math
from collections import defaultdict
from fractions import Fraction as F
from itertools import product,combinations
from pathlib import Path
import numpy as np
from previous_loader import load
SCALES=(20,50,100,200)
METHODS=('nearest','outward','oracle')

def normalized(box,size):
    w,h=size
    return tuple(F(v)/d for v,d in zip(box,(w,h,w,h)))

def bracket(x,s):
    z=x*s
    return tuple(sorted(set((math.floor(z),math.ceil(z)))))

def nearest(x,s):
    return math.floor(x*s+F(1,2))

def valid(q): return q[0]<q[2] and q[1]<q[3]

def metrics(b,q,s):
    if not valid(q):return F(0),F(0),None
    p=tuple(F(x,s) for x in q)
    area=(b[2]-b[0])*(b[3]-b[1]); pa=(p[2]-p[0])*(p[3]-p[1])
    ix=max(F(0),min(b[2],p[2])-max(b[0],p[0])); iy=max(F(0),min(b[3],p[3])-max(b[1],p[1])); inter=ix*iy
    return inter/(area+pa-inter),inter/area,pa/area

def make(b,s,method):
    if method=='nearest': return tuple(nearest(x,s) for x in b)
    if method=='outward': return (math.floor(b[0]*s),math.floor(b[1]*s),math.ceil(b[2]*s),math.ceil(b[3]*s))
    if method!='oracle':raise ValueError(method)
    candidates=(q for q in product(*(bracket(x,s) for x in b)) if valid(q))
    return min(candidates,key=lambda q:(-metrics(b,q,s)[0],q))

def exhaustive(b,s):
    best=F(-1)
    for x0,x1 in combinations(range(s+1),2):
      for y0,y1 in combinations(range(s+1),2):
        best=max(best,metrics(b,(x0,y0,x1,y1),s)[0])
    return best

def float_oracle(b,q,s):
    """Independent vector area formula; intersection via clipped interval differences."""
    true=np.array(b,dtype=float); pred=np.array(q,dtype=float)/s
    if not (pred[2]>pred[0] and pred[3]>pred[1]):return 0.,0.,None
    t=float(np.prod(true[2:]-true[:2])); p=float(np.prod(pred[2:]-pred[:2])); i=float(np.prod(np.clip(np.minimum(true[2:],pred[2:])-np.maximum(true[:2],pred[:2]),0,None)))
    return i/(t+p-i),i/t,p/t

def median_decimal(vals):
    return round(sum(map(float,vals))/len(vals),6) if vals else None

def aggregate(records):
    rows=[]; pair=[]
    for (group,s), cases in sorted(records.items()):
      for m in METHODS:
        values=[c[m] for c in cases]; ious=[a[0] for a in values]; cov=[a[1] for a in values]; ratio=[a[2] for a in values if a[2] is not None]
        rows.append(dict(group=group,scale=s,method=m,n=len(values),valid=len(ratio),invalid=len(values)-len(ratio),iou50=sum(v>=F(1,2) for v in ious),iou75=sum(v>=F(3,4) for v in ious),mean_iou=median_decimal(ious),mean_target_coverage=median_decimal(cov),mean_pred_area_ratio_valid=median_decimal(ratio)))
      for m in ('outward','oracle'):
        for thresh in (F(1,2),F(3,4)):
          gains=sum(c['nearest'][0]<thresh<=c[m][0] for c in cases);losses=sum(c[m][0]<thresh<=c['nearest'][0] for c in cases)
          pair.append(dict(group=group,scale=s,comparison=m+'-vs-nearest',iou_threshold=float(thresh),n=len(cases),gains=gains,losses=losses,net_pp=round(100*(gains-losses)/len(cases),6)))
    return rows,pair

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)

def run(data,out):
    data_rows,audit=load(data); records=defaultdict(list); float_checks=0; oracle_dom=0
    for corpus,kind,box,size in data_rows:
        b=normalized(box,size);groups=[corpus]
        if corpus=='screenspot':groups.append(corpus+'-'+kind)
        for s in SCALES:
            values={}
            for m in METHODS:
                q=make(b,s,m); assert all(0<=v<=s for v in q)
                a=metrics(b,q,s); o=float_oracle(b,q,s)
                for x,y in zip(a,o):
                    if x is None: assert y is None
                    else: assert abs(float(x)-y)<=1e-10*max(1,abs(float(x)))
                float_checks+=1; values[m]=a
            assert values['outward'][1]==1 and values['oracle'][0]>=values['nearest'][0] and values['oracle'][0]>=values['outward'][0];oracle_dom+=1
            for g in groups:records[g,s].append(values)
    rows,pair=aggregate(records);out.mkdir(parents=True,exist_ok=True);write_csv(out/'metrics.csv',rows);write_csv(out/'paired.csv',pair)
    (out/'audit.json').write_text(json.dumps({'source_audit':dict(audit),'float_oracle_checks':float_checks,'oracle_dominance_checks':oracle_dom,'visible_annotations':len(data_rows),'numpy_version':np.__version__},indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();run(args.data,args.out)
