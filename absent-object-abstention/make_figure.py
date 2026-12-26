import csv,pathlib,sys
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'results')
rows=list(csv.DictReader((p/'summary.csv').open()))
rules=['always','component','iou_mixed','margin_mixed','iou_clean','margin_clean']
names=['Always point','Component only','IoU all-dev','Margin all-dev','IoU clean-dev','Margin clean-dev']
o=['<svg xmlns="http://www.w3.org/2000/svg" width="930" height="434" viewBox="0 0 930 434" role="img" aria-label="Held-out correct pointing and absent false acceptance for six abstention methods">','<rect width="930" height="434" fill="white"/>','<g font-family="Arial, sans-serif" fill="#152b45">','<text x="26" y="36" font-size="23" font-weight="bold">Abstention trade-off in 1,152 held-out synthetic scenes</text>','<text x="26" y="58" font-size="13">Correct pointing when present (higher is better), false acceptance when absent (lower is better)</text>']
x0=244; scale=590
for k in (0,25,50,75,100):
    x=x0+k/100*scale;o.append(f'<line x1="{x}" x2="{x}" y1="82" y2="382" stroke="#dce5ed"/>');o.append(f'<text x="{x}" y="400" text-anchor="middle" font-size="12">{k}%</text>')
for i,(rule,label) in enumerate(zip(rules,names)):
    r=next(a for a in rows if a['condition']=='all' and a['rule']==rule);y=87+i*48
    o.append(f'<text x="26" y="{y+20}" font-size="15">{label}</text>')
    for dy,rate,color in ((0,int(r['present_hit_accept'])/int(r['present']),'#0072B5'),(16,int(r['absent_false_accept'])/int(r['absent']),'#E60012')):
        w=rate*scale
        o.append(f'<rect x="{x0}" y="{y+dy}" width="{w}" height="13" fill="{color}"/>')
        o.append(f'<text x="{x0+w+4}" y="{y+dy+11}" font-size="11">{rate:.1%}</text>')
o.extend(['<rect x="25" y="415" width="12" height="12" fill="#0072B5"/><text x="42" y="425" font-size="12">Correct pointing, target present</text>','<rect x="333" y="415" width="12" height="12" fill="#E60012"/><text x="350" y="425" font-size="12">False acceptance, target absent</text>','</g></svg>'])
(p/'tradeoff.svg').write_text('\n'.join(o)+'\n')
