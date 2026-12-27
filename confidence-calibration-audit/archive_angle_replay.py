"""Opt-in reconstruction of archived angles, preserving exact full label/image/mask identity.

This mode is not a fresh generator replication. Original study and audit defaults
remain unchanged; this wrapper supplies exactly the immutable archived used
non-circle angles for historical rotation stream 1 and no other inputs.
"""
import argparse
from collections import defaultdict
import hashlib
from decimal import Decimal
import json
import math
from pathlib import Path
import platform
import numpy as np
import study
import audit

ROOT=Path(__file__).resolve().parents[1]
FROZEN_RESULTS=Path(__file__).resolve().parent/'results'


def archived_angles(annotation_path,split):
    """Read only the current split, extract consistent used rotation slots."""
    by_layout=defaultdict(dict)
    for line in annotation_path.read_text().splitlines():
        a=json.loads(line)
        if a['split']!=split:raise ValueError('Wrong archived split')
        if a['condition'] not in ('rotate','joint'):continue
        key=(int(a['reference']),int(a['replicate']))
        slots=by_layout[key]
        seen=set()
        for obj in a['objects']:
            i=int(obj['index']);angle=float(obj['angle_rad'])
            if i in seen or not 0<=i<8:raise ValueError('Invalid archived object index')
            seen.add(i)
            if not math.isfinite(angle) or not -math.pi/4<=angle<=math.pi/4:raise ValueError('Invalid archived angle')
            if obj['shape']=='circle':
                if angle!=0:raise ValueError('Unexpected circle angle')
                continue
            if i in slots and slots[i]!=angle:raise ValueError('Conflicting exact archived rotation angles')
            slots[i]=angle
    expected=2 if split=='dev' else 4
    if set(by_layout)!={(ref,rep) for ref in range(18) for rep in range(expected)}:raise ValueError('Missing archived rotation layouts')
    return dict(by_layout)


def independently_archived_angles(annotation_path,split):
    """Independent exact-decimal grouping of every used rotation slot."""
    grouped=defaultdict(set);keys=set()
    for line in annotation_path.read_text().splitlines():
        a=json.loads(line,parse_float=Decimal)
        if a['split']!=split:raise ValueError('Wrong independent archived split')
        if a['condition'] not in ('rotate','joint'):continue
        ref,rep=int(a['reference']),int(a['replicate']);keys.add((ref,rep));indices=[]
        for o in a['objects']:
            i=int(o['index']); raw=Decimal(o['angle_rad']);indices.append(i)
            if i<0 or i>=8 or not raw.is_finite() or abs(raw)>Decimal(str(math.pi/4)):raise ValueError('Invalid independent archived angle')
            if o['shape']=='circle':
                if raw!=0:raise ValueError('Invalid independent circle angle')
            else:grouped[ref,rep,i].add(raw)
        if len(indices)!=len(set(indices)):raise ValueError('Duplicate independent archived index')
    expected=2 if split=='dev' else 4
    if keys!={(r,i) for r in range(18) for i in range(expected)}:raise ValueError('Missing independent archived layouts')
    angles={key:{} for key in keys}
    for (ref,rep,i),values in grouped.items():
        if len(values)!=1:raise ValueError('Conflicting independent exact archived angles')
        angles[ref,rep][i]=float(next(iter(values)))
    return angles


class ArchivedRotationDraw:
    """Only the precisely expected frozen stream-1 call is authorized."""
    def __init__(self,slots):self.slots=slots;self.calls=0
    def uniform(self,low,high,size):
        if self.calls or low!=-math.pi/4 or high!=math.pi/4 or size!=8:raise ValueError('Unexpected original rotation draw')
        self.calls+=1
        # Unused indices occur only as circles, whose angle is always zero.
        return np.asarray([self.slots.get(i,0.0) for i in range(8)],dtype=np.float64)


def install_archive_angle_replay(renderer,result_dir,stats,angle_reader=None):
    original_render=renderer.render;original_rng=renderer.rng
    if angle_reader is None:angle_reader=archived_angles
    cache={};seen=set()
    def render(base,condition,variant):
        if condition not in ('rotate','joint'):
            return original_render(base,condition,variant)
        split=base['split'];ref=int(base['ref']);rep=int(base['rep']);key=(split,ref,rep)
        if split not in cache:
            # This is lazy: study.collect('test') is called only after the original
            # training lookup is written and hash-sealed. No early test data read.
            cache[split]=angle_reader(result_dir/f'{split}_annotations.jsonl',split)
        slots=cache[split][ref,rep]
        if key not in seen:
            observed=original_rng(split,ref,rep,1).uniform(-math.pi/4,math.pi/4,size=8)
            stats['layouts']+=1;stats['used_archived_angle_slots']+=len(slots)
            stats['fresh_draw_difference_slots']+=sum(float(observed[i])!=angle for i,angle in slots.items())
            stats['max_abs_fresh_draw_difference']=max([stats['max_abs_fresh_draw_difference'],*[abs(float(observed[i])-angle) for i,angle in slots.items()]])
            seen.add(key)
        replacement=ArchivedRotationDraw(slots)
        def rng(sp,re,rr,stream):
            if stream==1:
                if (sp,re,rr)!=(split,ref,rep):raise ValueError('Unexpected rotation replay layout')
                return replacement
            return original_rng(sp,re,rr,stream)
        renderer.rng=rng
        try:
            result=original_render(base,condition,variant)
            if replacement.calls!=1:raise ValueError('Archived rotation draw was not used exactly once')
            # Original full-label and prompt comparison plus digest verification
            # remains the responsibility of the unmodified study/audit routines.
            stats['rotation_scene_reconstructions']+=1
            return result
        finally:
            renderer.rng=original_rng
    renderer.render=render
    return renderer


def blank_stats():return {'layouts':0,'used_archived_angle_slots':0,'fresh_draw_difference_slots':0,'max_abs_fresh_draw_difference':0.0,'rotation_scene_reconstructions':0}


def run(root,out):
    if out.exists():raise ValueError('Use a new output directory, never overwrite a previous result')
    if out.resolve()==FROZEN_RESULTS.resolve():raise ValueError('Frozen results are immutable')
    original_study=study.verify_sources;original_audit=audit.checked_sources
    ss=blank_stats();aas=blank_stats()
    def study_source(source):
        result,renderer=original_study(source)
        return result,install_archive_angle_replay(renderer,result,ss)
    def audit_source(source):
        result,renderer=original_audit(source)
        return result,install_archive_angle_replay(renderer,result,aas,independently_archived_angles)
    study.verify_sources=study_source;audit.checked_sources=audit_source
    try:
        study.build(root,out)
        audit.audit(root,out)
    finally:
        study.verify_sources=original_study;audit.checked_sources=original_audit
    assert ss==aas and ss['layouts']==108 and ss['used_archived_angle_slots']==588 and ss['rotation_scene_reconstructions']==864
    if {p.name for p in out.iterdir()}!={p.name for p in FROZEN_RESULTS.iterdir()}:raise ValueError('Aggregate output inventory differs from frozen results')
    hashes={}
    for p in sorted(out.iterdir()):
        data=p.read_bytes();original=(FROZEN_RESULTS/p.name).read_bytes()
        if data!=original:raise ValueError(f'Aggregate result differs from strict original replay: {p.name}')
        hashes[p.name]=hashlib.sha256(data).hexdigest()
    return {'mode':'archive_angle_reconstruction_not_fresh_generator_replication','platform':platform.platform(),'python':platform.python_version(),'strict_material_identity':True,'strict_complete_study_labels':True,'original_aggregate_files_byte_identical':hashes,'study_stats':ss,'independent_audit_stats':aas}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT);p.add_argument('--out',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.source,a.out),indent=2,sort_keys=True))
