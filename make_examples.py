"""Create an annotated contact sheet and coverage chart from held-out results."""
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np

ROOT = Path(__file__).parent
with (ROOT/"results/test_scores.csv").open(newline="", encoding="utf-8") as f:
    scores = list(csv.DictReader(f))
with (ROOT/"results/test_summary.csv").open(newline="", encoding="utf-8") as f:
    summary = list(csv.DictReader(f))
dataset = ROOT/"dataset/test"
labels = {a["scene_id"]: a for a in (json.loads(line) for line in (dataset/"annotations.jsonl").read_text().splitlines())}
prompts = {p["scene_id"]: p for p in (json.loads(line) for line in (dataset/"prompts.jsonl").read_text().splitlines())}
conditions = ("clean_sparse", "clean_clutter", "shifted_clutter", "occluded_clutter", "shifted_occluded_clutter")
short = ("Clean / sparse", "Clean / clutter", "Appearance shift", "Occlusion", "Shift + occlusion")
colors = {"blind_center": "#8394A0", "color_only": "#DA8B29", "color_shape": "#0072B5"}
font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
try:
    titlefont = ImageFont.truetype(font_path, 24)
    bodyfont = ImageFont.truetype(font_path, 13)
    smallfont = ImageFont.truetype(font_path, 11)
except OSError:
    titlefont, bodyfont, smallfont = ImageFont.load_default(24), ImageFont.load_default(13), ImageFont.load_default(11)

canvas = Image.new("RGB", (1120, 610), "#F7FAFC")
draw = ImageDraw.Draw(canvas)
draw.text((26, 19), "Visual grounding: held-out scene examples", font=titlefont, fill="#172b3a")
draw.text((26, 56), "Green ring = reference point. Magenta cross = color+shape prediction. Examples selected deterministically by scene ID.", font=bodyfont, fill="#43576A")
for i, (condition, title) in enumerate(zip(conditions, short)):
    subset = sorted([r for r in scores if r["method"]=="color_shape" and r["condition"]==condition], key=lambda r:r["scene_id"])
    first_hit = next((r for r in subset if r["hit"]=="1"), None)
    first_miss = next((r for r in subset if r["hit"]=="0"), None)
    chosen = [first_hit or subset[0], first_miss or subset[-1]]
    x0 = 26 + i*218
    draw.text((x0, 88), title, font=bodyfont, fill="#172B3A")
    for j, row in enumerate(chosen):
        scene_id = row["scene_id"]
        a, p = labels[scene_id], prompts[scene_id]
        image = Image.open(dataset / p["image"]).convert("RGB").resize((192, 192), Image.Resampling.NEAREST)
        overlay = ImageDraw.Draw(image)
        tx, ty = [int(round(v*1.5)) for v in a["target_point_xy"]]
        px, py = int(round(int(row["pred_x"])*1.5)), int(round(int(row["pred_y"])*1.5))
        overlay.ellipse((tx-7, ty-7, tx+7, ty+7), outline="#00B050", width=3)
        overlay.line((px-5, py, px+5, py), fill="#F000B8", width=3)
        overlay.line((px, py-5, px, py+5), fill="#F000B8", width=3)
        y0 = 112 + j*238
        canvas.paste(image, (x0, y0))
        draw.rectangle((x0, y0, x0+191, y0+191), outline="#B5C3CE")
        draw.text((x0, y0+196), f"{a['target_color']} {a['target_shape']} · {'HIT' if row['hit']=='1' else 'MISS'}",
                  font=bodyfont, fill="#172B3A")
        draw.text((x0, y0+215), f"{scene_id} | visible {a['visible_fraction']:.0%}", font=smallfont, fill="#43576A")
canvas.save(ROOT/"results/examples.png")

# Grouped hit-rate chart with pointwise Wilson intervals and direct labels.
w, h = 1040, 550
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
       '<rect width="100%" height="100%" fill="#ffffff"/>',
       '<style>text{font-family:Arial,sans-serif;fill:#172b3a}.title{font-size:25px;font-weight:700}.sub{font-size:14px}.tick{font-size:12px}.value{font-size:11px;font-weight:700}</style>',
       '<text x="44" y="37" class="title">Pointing success across held-out scene conditions</text>',
       '<text x="44" y="64" class="sub">90 balanced scenes per condition; hit = predicted point on the visible target mask</text>']
top, bottom, left, right = 100, 420, 75, 1010
def y(v): return bottom-v*(bottom-top)
for v in (0, .25, .5, .75, 1):
    yt=y(v)
    svg.append(f'<line x1="{left}" y1="{yt}" x2="{right}" y2="{yt}" stroke="#DCE4EA"/>')
    svg.append(f'<text x="{left-10}" y="{yt+4}" text-anchor="end" class="tick">{v:.0%}</text>')
for i, (condition, title) in enumerate(zip(conditions, short)):
    cx = left+(i+.5)*(right-left)/5
    for j, method in enumerate(colors):
        row=next(r for r in summary if r["condition"]==condition and r["method"]==method)
        p, lo, hi=map(float,(row["hit_rate"],row["wilson95_low"],row["wilson95_high"]))
        x=cx+(j-1)*40
        svg.append(f'<rect x="{x-15}" y="{y(p):.2f}" width="30" height="{bottom-y(p):.2f}" rx="2" fill="{colors[method]}"/>')
        svg.append(f'<path d="M {x} {y(hi):.2f} V {y(lo):.2f} M {x-5} {y(hi):.2f} H {x+5} M {x-5} {y(lo):.2f} H {x+5}" stroke="#213845" fill="none" stroke-width="1.4"/>')
        svg.append(f'<text x="{x}" y="{max(top-8,y(hi)-7):.2f}" text-anchor="middle" class="value">{p:.0%}</text>')
    svg.append(f'<text x="{cx}" y="{bottom+24}" text-anchor="middle" class="tick">{title.replace("+","&amp;")}</text>')
for x, method, label in [(150,"blind_center","Blind center"),(360,"color_only","Color only"),(560,"color_shape","Color + shape")]:
    svg.append(f'<rect x="{x}" y="470" width="16" height="16" rx="2" fill="{colors[method]}"/>')
    svg.append(f'<text x="{x+24}" y="483" class="sub">{label}</text>')
svg.append('<text x="74" y="527" class="tick">Error bars: pointwise 95% Wilson intervals. This synthetic pilot is not a test of real images or a learned model.</text></svg>')
(ROOT/"results/coverage.svg").write_text("\n".join(svg)+"\n", encoding="utf-8")
