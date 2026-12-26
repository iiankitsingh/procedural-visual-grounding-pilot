"""Quantization geometry audit. Input: pinned public OSWorld-G annotations, not bundled."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np

SHA = "8d8f210461a16702b99410658b605708f963b70aa5fc03fca897b4bafd9e3962"
SCALES = (10, 20, 50, 100, 200, 500, 1000)

def box_bounds(kind, coords):
    if kind == "bbox":
        x, y, w, h = coords
        return x, y, x+w, y+h
    return min(coords[::2]), min(coords[1::2]), max(coords[::2]), max(coords[1::2])

def inside(kind, coords, x, y):
    if kind == "bbox":
        l,t,r,b = box_bounds(kind, coords)
        return l <= x <= r and t <= y <= b
    result = False
    for i in range(0, len(coords), 2):
        ax, ay = coords[i:i+2]
        bx, by = coords[i-2], coords[i-1]
        if (ay > y) != (by > y) and x < (bx-ax)*(y-ay)/(by-ay)+ax:
            result = not result
    return result

def exact_grid_count(kind, coords, width, height, scale):
    l,t,r,b = box_bounds(kind,coords)
    lo_y=max(0,math.ceil(t*scale/height)); hi_y=min(scale,math.floor(b*scale/height))
    if hi_y<lo_y:
        return 0
    if kind=="bbox":
        lo=max(0,math.ceil(l*scale/width)); hi=min(scale,math.floor(r*scale/width))
        return max(0,hi-lo+1)*(hi_y-lo_y+1)
    total=0
    for iy in range(lo_y,hi_y+1):
        y=Fraction(iy*height,scale)
        crossing=[]
        for i in range(0,len(coords),2):
            ax,ay=coords[i:i+2]; bx,by=coords[i-2],coords[i-1]
            if (ay>y)!=(by>y):
                crossing.append((bx-ax)*(y-ay)/(by-ay)+ax)
        crossing.sort()
        assert len(crossing)%2==0
        for lo,hi in zip(crossing[::2],crossing[1::2]):
            left=max(0,math.ceil(lo*scale/width))
            right=min(scale,math.ceil(hi*scale/width)-1)
            total+=max(0,right-left+1)
    return total

def float_grid_count(kind, coords, width, height, scale):
    l,t,r,b=box_bounds(kind,coords)
    # Expand the bounding integer range by one to include any rounding discrepancy.
    xs=np.arange(max(0,math.floor(l*scale/width)-1),min(scale,math.ceil(r*scale/width)+1)+1,dtype=float)/scale*width
    ys=np.arange(max(0,math.floor(t*scale/height)-1),min(scale,math.ceil(b*scale/height)+1)+1,dtype=float)/scale*height
    if kind=="bbox":
        return int(((l<=xs)&(xs<=r)).sum()*((t<=ys)&(ys<=b)).sum())
    total=0
    for y in ys:
        hits=np.zeros(xs.size,dtype=bool)
        for i in range(0,len(coords),2):
            ax,ay=coords[i:i+2]; bx,by=coords[i-2],coords[i-1]
            if (ay>y)!=(by>y):
                hits ^= xs < (bx-ax)*(y-ay)/(by-ay)+ax
        total+=int(hits.sum())
    return total

def load(path):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError("Unexpected source revision")
    return json.loads(raw,parse_float=Fraction)

def evaluate(items):
    rows=[]
    for item in items:
        kind=item["box_type"]
        if kind=="refusal":
            continue
        w,h=item["image_size"]
        coords=[Fraction(v) for v in item["box_coordinates"]]
        assert kind in ("bbox","polygon") and w>0 and h>0
        fcoords=list(map(float,coords))
        l,t,r,b=box_bounds(kind,coords)
        cx,cy=(l+r)/2,(t+b)/2
        assert l<=r and t<=b and r>=0 and b>=0 and l<=w and t<=h
        for s in SCALES:
            exact=exact_grid_count(kind,coords,w,h,s)
            fv=float_grid_count(kind,fcoords,w,h,s)
            ix,iy=round(cx*s/w),round(cy*s/h)
            def hit(i,j):
                return bool(0<=i<=s and 0<=j<=s and inside(kind,fcoords,i/s*w,j/s*h))
            rows.append(dict(kind=kind,scale=s,exact_points=exact,float_points=fv,
                center_hit=int(hit(ix,iy)),
                center_exact_hit=int(inside(kind,coords,cx,cy)),
                neighbor_hits=sum(hit(ix+dx,iy+dy) for dx in (-1,0,1) for dy in (-1,0,1))))
    return rows

def summarize(rows):
    for scale in SCALES:
        for kind in ("all","bbox","polygon"):
            r=[x for x in rows if x["scale"]==scale and (kind=="all" or x["kind"]==kind)]
            yield dict(scale=scale,target_type=kind,n=len(r),representable=sum(x["float_points"]>0 for x in r),
                exact_representable=sum(x["exact_points"]>0 for x in r),
                count_disagreements=sum(x["exact_points"]!=x["float_points"] for x in r),
                representability_disagreements=sum((x["exact_points"]>0)!=(x["float_points"]>0) for x in r),
                float_points_total=sum(x["float_points"] for x in r),
                exact_points_total=sum(x["exact_points"] for x in r),
                center_hits=sum(x["center_hit"] for x in r),
                continuous_center_hits=sum(x["center_exact_hit"] for x in r),
                neighbor_hits=sum(x["neighbor_hits"] for x in r),
                neighbor_trials=9*len(r),
                median_grid_points=statistics.median(x["float_points"] for x in r),
                unique_gridpoint_targets=sum(x["float_points"]==1 for x in r))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("annotations")
    p.add_argument("output")
    a=p.parse_args()
    items=load(a.annotations)
    rows=evaluate(items)
    counts=Counter(x["box_type"] for x in items)
    assert counts=={"bbox":470,"polygon":40,"refusal":54}
    output=list(summarize(rows))
    with open(a.output,"w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)

if __name__=="__main__":
    main()
