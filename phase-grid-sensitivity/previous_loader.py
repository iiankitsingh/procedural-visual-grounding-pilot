import hashlib,json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from fetch import OS_SHA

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
