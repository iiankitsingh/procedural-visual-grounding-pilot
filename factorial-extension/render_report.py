"""Post-evaluation figure: no influence on predictions or metrics."""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/"results"/name).open(newline="") as f:return list(csv.DictReader(f))
def main():
    effect=[r for r in read("paired_effects.csv") if r["type"]=="main" and r["stratum"]=="all"]
    summary=[r for r in read("summary.csv") if r["split"]=="test" and r["condition"]=="all"]
    names={"v1_color_shape":"Frozen v1","rotation_bank":"Rotation bank"}
    colors={"v1_color_shape":"#12679b","rotation_bank":"#b64f32"}
    w,h=1280,770
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',
         '<title id="title">Paired factorial visual grounding: factor effects and accuracy by shape</title>',
         '<desc id="desc">Left shows marginal paired hit-rate differences and stratified base-bootstrap intervals; right displays held-out hit rates by shape. Classical synthetic reference methods only.</desc>',
         '<rect width="1280" height="770" fill="#fff"/>','<g font-family="system-ui,sans-serif" fill="#162b3a">',
         '<text x="45" y="44" font-size="28" font-weight="700">What breaks classical visual pointing?</text>',
         '<text x="45" y="72" font-size="15" fill="#465966">Held-out factorial study · 72 base layouts × 16 matched variants · 1,152 synthetic images · two fixed methods</text>',
         '<text x="45" y="121" font-size="20" font-weight="700">Paired marginal factor effects</text>',
         '<text x="45" y="147" font-size="13" fill="#465966">Change in hit rate when factor is enabled, averaging other factors</text>',
         '<text x="690" y="121" font-size="20" font-weight="700">Hit rate across all factors</text>',
         '<text x="690" y="147" font-size="13" fill="#465966">Shape strata; 384 variants each, 1,152 overall</text>']
    # Symmetric axes for main effects, data-informed extent rounded to 10 pp.
    extent=max(20,10*int((max(abs(float(r[k])) for r in effect for k in ("ci_low","ci_high"))*100+9.999)//10))
    x0,x1=168,620
    def xx(p):return x0+(p+extent)/(2*extent)*(x1-x0)
    for t in range(-extent,extent+1,10):
        x=xx(t);svg.append(f'<line x1="{x}" x2="{x}" y1="183" y2="541" stroke="{"#8496a3" if t==0 else "#e0e6ea"}" stroke-width="{2 if t==0 else 1}"/>')
        svg.append(f'<text x="{x}" y="568" text-anchor="middle" font-size="12" fill="#465966">{t:+d}</text>')
    for j,factor in enumerate(("rotation","photometric","noise","occlusion")):
        y=230+j*94
        svg.append(f'<text x="45" y="{y}" font-size="14" font-weight="600">{factor.title()}</text>')
        for k,name in enumerate(names):
            r=next(r for r in effect if r["method"]==name and r["effect"]==factor)
            yy=y-12+k*25;avg,lo,hi=[100*float(r[z]) for z in ("difference","ci_low","ci_high")]
            color=colors[name]
            svg.append(f'<line x1="{xx(lo)}" x2="{xx(hi)}" y1="{yy}" y2="{yy}" stroke="{color}" stroke-width="3"/>')
            for ax in (xx(lo),xx(hi)):svg.append(f'<line x1="{ax}" x2="{ax}" y1="{yy-5}" y2="{yy+5}" stroke="{color}" stroke-width="2"/>')
            svg.append(f'<circle cx="{xx(avg)}" cy="{yy}" r="5" fill="{color}"/>')
    svg.append('<text x="390" y="598" text-anchor="middle" font-size="13">Hit-rate change (percentage points) · 95% descriptive intervals</text>')
    rx0,rx1=803,1205
    for t in range(0,101,20):
        x=rx0+(rx1-rx0)*t/100
        svg.append(f'<line x1="{x}" x2="{x}" y1="183" y2="541" stroke="#e0e6ea"/>')
        svg.append(f'<text x="{x}" y="568" text-anchor="middle" font-size="12" fill="#465966">{t}%</text>')
    for j,shape in enumerate(("all","circle","square","triangle")):
        y=213+j*93
        svg.append(f'<text x="690" y="{y+17}" font-size="14" font-weight="600">{shape.title()}</text>')
        for k,name in enumerate(names):
            r=next(r for r in summary if r["method"]==name and r["shape"]==shape)
            value=100*float(r["hit_rate"]);bar=(rx1-rx0)*value/100;yy=y+k*24
            svg.append(f'<rect x="{rx0}" y="{yy}" width="{bar}" height="17" rx="2" fill="{colors[name]}"/>')
            label_x=min(rx1-3,rx0+bar+6);anchor="end" if rx0+bar+42>rx1 else "start"
            svg.append(f'<text x="{label_x if anchor=="start" else rx0+bar-4}" y="{yy+13}" font-size="12" text-anchor="{anchor}" fill="{"#fff" if anchor=="end" else "#162b3a"}">{value:.1f}%</text>')
    svg.append('<text x="1004" y="598" text-anchor="middle" font-size="13">Visible target hit rate</text>')
    for j,name in enumerate(names):
        x=45+j*160;svg.append(f'<rect x="{x}" y="644" width="15" height="15" rx="2" fill="{colors[name]}"/><text x="{x+22}" y="657" font-size="14">{escape(names[name])}</text>')
    svg.append('<text x="45" y="696" font-size="13" fill="#465966">Intervals resample entire layouts within each reference, not correlated scene variants; descriptive, not corrected for multiple comparisons.</text>')
    svg.append('<text x="45" y="721" font-size="13" fill="#465966">Known palette and geometric templates; no vision-language model, no real-image or causal generalization claim.</text></g></svg>')
    (ROOT/"results"/"factorial_findings.svg").write_text("\n".join(svg)+"\n")
if __name__=="__main__":main()
