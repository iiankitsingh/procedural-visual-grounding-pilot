from pathlib import Path
import csv
p=Path(__file__).resolve().parent/'results'
rr={(r['method'],r['group']):r for r in csv.DictReader((p/'summary.csv').open())}
M=['v1_color_shape','rotation_bank']; cols=['#1e6477','#e58638','#b7a1d4','#a2a9b2']
s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 640" role="img" aria-labelledby="t d">','<title id="t">Fresh-seed oracle failure decomposition</title><desc id="d">Success and ranking failure counts for two fixed methods. Bank improves mostly rotation-only, but rotation plus occlusion leaves ranking misses.</desc>','<rect width="1100" height="640" fill="#ffffff"/>']
def txt(x,y,v,size=20,fill='#203040',weight='normal'):
 s.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-weight="{weight}" font-size="{size}" fill="{fill}">{v}</text>')
def rect(x,y,w,h,c):s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="2"/>')
txt(42,40,'Where visual pointing fails',30,weight='bold');txt(42,70,'Fresh replication • 1,152 matched synthetic scenes • fixed classical methods',18)
txt(42,117,'A. Complete outcome decomposition',22,weight='bold')
for j,m in enumerate(M):
 r=rr[m,'all'];y=145+j*61;txt(42,y+23,['Canonical','Rotation bank'][j],18)
 x=210
 for i,k in enumerate(['hit','ranking','point','extraction']):
  w=int(r[k])/1152*770;rect(x,y,w,34,cols[i]);x+=w
 txt(995,y+22,f'{int(r["hit"])/1152:.1%}',17,weight='bold')
for i,(label,c) in enumerate(zip(['Hit','Ranking','Point representation','Extraction'],cols)):
 x=[42,180,350,600][i];rect(x,282,21,21,c);txt(x+30,299,label,17)
txt(42,340,'B. Rotation-bank hit and ranking misses by condition',22,weight='bold')
for j,g in enumerate(['RO:00','RO:01','RO:10','RO:11']):
 r=rr[M[1],g];y=363+j*50;txt(42,y+22,['Neither','Occlusion only','Rotation only','Both'][j],17)
 x=210
 for i,k in enumerate(['hit','ranking','point','extraction']):
  w=int(r[k])/288*670;rect(x,y,w,32,cols[i]);x+=w
 txt(900,y+22,f'{r["hit"]}/288 hits',17)
txt(42,594,'All 4 cells: 284/288 have a viable candidate point. Combined rotation and occlusion: 67 ranking misses.',17,weight='bold')
txt(42,621,'Oracle labels are privileged diagnostics, not achievable model scores or real-world performance.',15)
s.append('</svg>');(p/'oracle_diagnostics.svg').write_text('\n'.join(s)+'\n')
