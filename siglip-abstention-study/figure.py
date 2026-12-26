"""Render evidence-only SVG from final summary CSV; no external images or metadata."""
import csv,sys
from pathlib import Path
s=Path(sys.argv[1]);rows={r['rule']:r for r in csv.DictReader(s.open()) if r['condition']=='all'}
series=['siglip_always','siglip_score','siglip_margin','classical_always','classical_score','classical_margin']
labels=['SigLIP always','SigLIP max cutoff','SigLIP margin cutoff','Classical always','Classical max cutoff','Classical margin cutoff']
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 530" role="img" aria-labelledby="ttl desc"><title id="ttl">Correct pointing and absent-query rejection</title><desc id="desc">Held-out 72 present and 216 absent queries, two matched scene conditions. Thresholds calibrated on development only.</desc><rect width="1000" height="530" fill="#fff"/>','<g font-family="Arial, sans-serif" fill="#14283b">','<text x="35" y="42" font-size="26" font-weight="bold">Can a ranker abstain when the target is absent?</text>','<text x="35" y="72" font-size="15">72 present · 216 absent queries · thresholds selected only on development</text>']
for i in range(6):
 x=270+6*i*20;svg.append(f'<line x1="{x}" y1="100" x2="{x}" y2="437" stroke="#e0e5eb"/><text x="{x}" y="458" font-size="12" text-anchor="middle">{i*20}%</text>')
for i,(rule,label) in enumerate(zip(series,labels)):
 r=rows[rule];p=int(r['correct_point'])/int(r['present']);n=int(r['absent_reject'])/int(r['absent']);y=112+i*54
 svg.append(f'<text x="35" y="{y+19}" font-size="15">{label}</text>')
 for value,dy,color in [(p,0,'#1c73b6'),(n,19,'#e58a35')]:
  svg.append(f'<rect x="270" y="{y+dy}" width="{600*value:.3f}" height="15" rx="2" fill="{color}"/><text x="{min(920,276+600*value):.3f}" y="{y+dy+12}" font-size="12">{100*value:.1f}%</text>')
svg.append('<rect x="270" y="483" width="16" height="13" fill="#1c73b6"/><text x="292" y="494" font-size="14">Correct present pointing</text><rect x="530" y="483" width="16" height="13" fill="#e58a35"/><text x="552" y="494" font-size="14">Absent rejection</text>')
svg.append('</g></svg>');s.with_name('abstention.svg').write_text('\n'.join(svg)+'\n')
