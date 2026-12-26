"""Generate descriptive tables and a result chart from the completed frozen experiment."""
import csv
from pathlib import Path

ROOT=Path(__file__).parent
RESULTS=ROOT/"results"
with (RESULTS/"summary.csv").open(newline="",encoding="utf-8") as f:
    rows=list(csv.DictReader(f))
conditions=("clean_sparse","clean_clutter","shifted_clutter","occluded_clutter","shifted_occluded_clutter")
condition_names=("Clean sparse","Clean clutter","Appearance shift","Occlusion","Shift + occlusion")
methods={"siglip_joint":"SigLIP joint", "classical_matched":"Classical matched",
         "siglip_color_text":"SigLIP color query","siglip_shape_text":"SigLIP shape query",
         "image_only_rank":"Image-only rank","text_only_rank":"Text-only rank","blind_center":"Blind center"}


def lookup(condition, method):
    return next(r for r in rows if r["condition"]==condition and r["method"]==method)


def percent(value):
    return f"{float(value):.1%}" if value!="" else "—"


table=["## Complete pointing and rank results",
       "",
       "| Condition | Method | Hits / N | Hit rate (Wilson 95%) | Mean norm. error | Target-cell accuracy | Correct cell given proposal recall | Hit given correct cell |",
       "|---|---|---:|---:|---:|---:|---:|---:|"]
for condition in ("overall",*conditions):
    for method in methods:
        r=lookup(condition,method)
        uncertainty=f"{percent(r['hit_rate'])} ({percent(r['wilson95_low'])}–{percent(r['wilson95_high'])})"
        table.append(f"| {condition.replace('_',' ')} | {methods[method]} | {r['hits']}/{r['scenes']} | {uncertainty} | {float(r['mean_normalized_error']):.4f} | {percent(r['target_cell_accuracy'])} | {percent(r['correct_cell_given_proposal_recall'])} | {percent(r['point_hit_given_correct_cell'])} |")
table.extend(["","## Binding diagnostics","",
              "Each row counts selected cells. A correct object cell may still miss its visible pixels; an empty cell has no annotated object center. Blind center is excluded.",
              "", "| Condition | Method | Correct | Color correct only | Shape correct only | Neither | Empty |",
              "|---|---|---:|---:|---:|---:|---:|"])
for condition in ("overall",*conditions):
    for method in methods:
        if method=="blind_center":
            continue
        r=lookup(condition,method)
        table.append(f"| {condition.replace('_',' ')} | {methods[method]} | {r['binding_correct']} | {r['binding_color_only_correct']} | {r['binding_shape_only_correct']} | {r['binding_neither_correct']} | {r['binding_empty']} |")
table.extend(["","## Shared proposal recall","",
              "| Condition | Any candidate point on visible target | Target-cell candidate point on visible target |",
              "|---|---:|---:|"])
for condition in ("overall",*conditions):
    r=lookup(condition,"siglip_joint")
    table.append(f"| {condition.replace('_',' ')} | {r['proposal_recalled']}/{r['scenes']} | {r['target_cell_candidate_hit']}/{r['scenes']} |")
(ROOT/"RESULT_TABLES.md").write_text("\n".join(table)+"\n",encoding="utf-8")

colors={"siglip_joint":"#006DAD","classical_matched":"#DC8C24","blind_center":"#82919B"}
w,h=1080,550
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
     '<rect width="100%" height="100%" fill="white"/>',
     '<style>text{font-family:Arial,sans-serif;fill:#1c3140}.title{font-size:24px;font-weight:bold}.sub{font-size:14px}.tick{font-size:12px}.value{font-size:11px;font-weight:bold}</style>',
     '<text x="42" y="37" class="title">Frozen SigLIP region ranking vs matched classical control</text>',
     '<text x="42" y="64" class="sub">120 held-out synthetic scenes; 24 scenes per condition; visible-target point hit rate</text>']
top,bottom,left,right=105,415,82,1050
def y(v):return bottom-v*(bottom-top)
for v in (0,.25,.5,.75,1):
    svg.append(f'<line x1="{left}" y1="{y(v)}" x2="{right}" y2="{y(v)}" stroke="#dce5eb"/>')
    svg.append(f'<text x="{left-10}" y="{y(v)+4}" text-anchor="end" class="tick">{v:.0%}</text>')
for i, (condition,label) in enumerate(zip(conditions,condition_names)):
    cx=left+(i+.5)*(right-left)/5
    for j, method in enumerate(colors):
        r=lookup(condition,method)
        p,lo,hi=map(float,(r["hit_rate"],r["wilson95_low"],r["wilson95_high"]))
        x=cx+(j-1)*42
        svg.append(f'<rect x="{x-15}" y="{y(p):.2f}" width="30" height="{bottom-y(p):.2f}" rx="2" fill="{colors[method]}"/>')
        svg.append(f'<path d="M {x} {y(hi):.2f} V {y(lo):.2f} M {x-5} {y(hi):.2f} H {x+5} M {x-5} {y(lo):.2f} H {x+5}" stroke="#213845" fill="none" stroke-width="1.4"/>')
        svg.append(f'<text x="{x}" y="{max(top-6,y(hi)-7):.2f}" text-anchor="middle" class="value">{p:.0%}</text>')
    svg.append(f'<text x="{cx}" y="{bottom+25}" text-anchor="middle" class="tick">{label}</text>')
for x, method in zip((150,390,660),colors):
    svg.append(f'<rect x="{x}" y="474" width="17" height="17" rx="2" fill="{colors[method]}"/>')
    svg.append(f'<text x="{x+25}" y="488" class="sub">{methods[method]}</text>')
svg.append('<text x="82" y="527" class="tick">Whiskers: pointwise 95% Wilson intervals. All methods and binding diagnostics are reported in RESULT_TABLES.md.</text></svg>')
(RESULTS/"coverage.svg").write_text("\n".join(svg)+"\n",encoding="utf-8")
