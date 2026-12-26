"""Independently check actual pinned predicates; no external source is vendored."""
import ast
import json
import hashlib
import re
import sys
from pathlib import Path
from typing import List, Any
from collections.abc import Sequence
from study import SCALES, SHA, box_bounds, inside, load, exact_grid_count, float_grid_count

HASHES={
 "official_eval.py":"b85f5685ce6c200ea648471666177859693d7f40cf50c12d08765ae68580de4a",
 "olmo_scoring.py":"ca760c3e2d0594a56cadc5a5a0f5c707119031e37dda8c4fb7cefabdb43392d6",
 "count_parsing.py":"30ea1f450e7f0fb388b73ca8a9cec021ba65d9fbd3841a3345090513806048b7",
}

def pinned(root,name):
    raw=(root/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==HASHES[name]
    return ast.parse(raw)

def compile_nodes(nodes, name, env):
    tree=ast.Module(body=nodes,type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree),name,"exec"),env)

def main(root):
    root=Path(root)
    env={"List":List,"Any":Any,"Sequence":Sequence,"re":re}
    official=pinned(root,"official_eval.py")
    evaluator=next(n for n in ast.walk(official) if isinstance(n,ast.FunctionDef) and n.name=="_eval")
    compile_nodes([evaluator],"official_eval.py",env)
    olmo=pinned(root,"olmo_scoring.py")
    names={"point_in_rect","point_in_polygon","rect_from_xywh","_click_correct"}
    compile_nodes([n for n in olmo.body if isinstance(n,ast.FunctionDef) and n.name in names],"olmo_scoring.py",env)
    parser=pinned(root,"count_parsing.py")
    names={"_extract_points_unified","_extract_points_v1","extract_image_points"}
    regex={"_COORD_REGEX","_FRAME_REGEX","_POINTS_REGEX"}
    compile_nodes([n for n in parser.body if
      (isinstance(n,ast.FunctionDef) and n.name in names) or
      (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in regex for t in n.targets))],
      "count_parsing.py",env)
    exact_source=load(root/"annotations.json")
    float_source=json.loads((root/"annotations.json").read_bytes())
    comparisons=parser_comparisons=disagreements=0
    for exact,row in zip(exact_source,float_source,strict=True):
        k=row["box_type"]
        if k=="refusal":continue
        w,h=row["image_size"]
        coords=row["box_coordinates"]
        l,t,r,b=box_bounds(k,exact["box_coordinates"])
        target=env["rect_from_xywh"](coords) if k=="bbox" else {"type":"polygon","coords":coords}
        for s in SCALES:
            i,j=round((l+r)*s/(2*w)),round((t+b)*s/(2*h))
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    ix,iy=i+dx,j+dy
                    if not 0<=ix<=s or not 0<=iy<=s:continue
                    nx,ny=ix/s,iy/s
                    px,py=nx*w,ny*h
                    expected=inside(k,coords,px,py)
                    official=env["_eval"](None,[nx,ny,nx,ny],k,coords[2:4],coords,[w,h])
                    olmo=env["_click_correct"](target,[(px,py)])
                    comparisons+=1
                    if bool(official)!=expected or bool(olmo)!=expected:disagreements+=1
                    if s==1000:
                        text=f'<points coords="1 1 {ix:03d} {iy:03d}">x</points>'
                        points=env["extract_image_points"](text,w,h)
                        assert points==[(px,py)],(ix,iy,points,px,py)
                        assert env["_click_correct"](target,points)==expected
                        parser_comparisons+=1
    assert disagreements==0
    print(json.dumps(dict(geometry_comparisons=comparisons,scorer_disagreements=disagreements,actual_parser_comparisons=parser_comparisons),sort_keys=True))
if __name__=="__main__":
    main(sys.argv[1])
