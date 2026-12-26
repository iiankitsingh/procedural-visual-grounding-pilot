"""Post-primary independent check: search the entire box codebook by interval length.

For fixed horizontal and vertical grid lengths, predicted area is fixed; max IoU
therefore comes from independently maximizing the horizontal/vertical overlap over
all possible starts. This enumerates every axis interval, not only bracket choices.
"""
import argparse,json
from pathlib import Path
import numpy as np
from previous_loader import load
from study import normalized,make,metrics,SCALES

def maxima(lo,hi,s):
    starts,ends=np.triu_indices(s+1,k=1)
    length=ends-starts
    overlap=np.clip(np.minimum(hi,ends/s)-np.maximum(lo,starts/s),0,None)
    best=np.zeros(s+1)
    np.maximum.at(best,length,overlap)
    return best[1:]

def exhaustive_by_length(b,s):
    a=np.asarray(b,dtype=float);dx=maxima(a[0],a[2],s);dy=maxima(a[1],a[3],s)
    lengths=np.arange(1,s+1)/s; intersection=dx[:,None]*dy[None,:]; area=np.outer(lengths,lengths); truth=np.prod(a[2:]-a[:2])
    return np.max(intersection/(truth+area-intersection))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);a=parser.parse_args(); rows,_=load(a.data);max_delta=0.;checks=0
    for _,_,box,size in rows:
        b=normalized(box,size)
        for s in SCALES:
            ref=exhaustive_by_length(b,s); result=float(metrics(b,make(b,s,'oracle'),s)[0]);delta=abs(ref-result);max_delta=max(max_delta,delta);assert delta<=1e-10,(b,s,result,ref);checks+=1
    a.out.write_text(json.dumps({'checks':checks,'max_absolute_iou_delta':max_delta,'numpy':np.__version__,'full_box_codebook_search_by_interval_length':True},indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
