from pathlib import Path
import csv
from cup_project.common import read_json
p=Path('runs/eval'); rows=[]
for f in sorted(p.glob('*.json')):
    r=read_json(f)
    for scene,v in r['per_scene'].items():rows.append([f.stem,scene,v['successes'],v['episodes'],v['success_rate'],r['checkpoint_sha256']])
with (p/'summary.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['run','scene','successes','episodes','success_rate','sha256']);w.writerows(rows)
for row in rows:print(*row[:5],sep=' | ')
