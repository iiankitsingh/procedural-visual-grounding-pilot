"""Generate a deterministic SVG chart from retained paired summary rows."""
import csv,html,sys
from pathlib import Path
def generate(root):
    root=Path(root)
    with (root/"summary.csv").open() as f:rows={r["scope"]:r for r in csv.DictReader(f)}
    labels=[("None","geometry_none"),("Vertical edge","geometry_vertical_edge"),("Horizontal edge","geometry_horizontal_edge"),("Diagonal x+y","geometry_diagonal_plus"),("Diagonal x−y","geometry_diagonal_minus"),("Central band","geometry_central_band"),("Centered disk","geometry_central_disk"),("All alternate","alternate_primary")]
    def x(v):return 550+v*900
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="480" viewBox="0 0 960 480">','<rect width="960" height="480" fill="#fff"/>','<text x="26" y="32" font-family="sans-serif" font-size="20" font-weight="bold" fill="#13263c">Frozen partial bank minus rotation bank</text>','<text x="26" y="57" font-family="sans-serif" font-size="14" fill="#52677c">Paired hit-rate difference, with descriptive 95% layout-cluster intervals</text>']
    for t in (-.4,-.3,-.2,-.1,0,.1,.2,.3):
        xp=x(t);svg.append(f'<line x1="{xp}" y1="80" x2="{xp}" y2="410" stroke="{("#26445d" if t==0 else "#dfe6eb")}" stroke-width="{(2 if t==0 else 1)}"/>')
        svg.append(f'<text x="{xp}" y="434" font-size="12" text-anchor="middle" font-family="sans-serif" fill="#52677c">{t*100:+.0f}</text>')
    for i,(label,scope) in enumerate(labels):
        y=104+i*41; r=rows[scope];d,lo,hi=map(float,(r["delta"],r["lo"],r["hi"]));color="#157f62" if d>0 else "#bb4251"
        svg.append(f'<text x="25" y="{y+4}" font-size="14" font-family="sans-serif" fill="#13263c">{html.escape(label)}</text>')
        svg.append(f'<line x1="{x(lo):.3f}" y1="{y}" x2="{x(hi):.3f}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        for xx in (lo,hi):svg.append(f'<line x1="{x(xx):.3f}" y1="{y-6}" x2="{x(xx):.3f}" y2="{y+6}" stroke="{color}" stroke-width="2"/>')
        svg.append(f'<circle cx="{x(d):.3f}" cy="{y}" r="5.8" fill="{color}"/>')
        svg.append(f'<text x="925" y="{y+4}" text-anchor="end" font-size="13" font-family="sans-serif" fill="{color}">{d*100:+.2f} pp</text>')
    svg.append('<text x="550" y="459" font-size="13" font-family="sans-serif" text-anchor="middle" fill="#52677c">Percentage points; zero denotes no difference</text></svg>')
    (root/"paired_effects.svg").write_text("\n".join(svg)+"\n")
if __name__=="__main__":generate(sys.argv[1])
