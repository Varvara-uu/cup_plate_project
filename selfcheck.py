import json, subprocess, sys
from pathlib import Path
from cup_project.common import sha256

def main():
    d=json.loads(Path('submission.json').read_text());assert len(d['models'])==1
    m=d['models'][0];assert (m['robot'],m['task'])==('ur5e','cup_plate')
    for line in Path('checksums.sha256').read_text().splitlines():
        digest,p=line.split('  ',1);assert sha256(p)==digest,p
    for name in ('rl','baseline','proprio','augmented'):
        p=Path(m[name]);assert not p.is_absolute() and '..' not in p.parts
        md=json.loads(p.with_suffix('.json').read_text());assert md['sha256']==sha256(p)
        subprocess.run([sys.executable,'-m','cup_project.cli','evaluate','--kind','rl' if name=='rl' else 'bc','--checkpoint',str(p),'--episodes','1','--seed','99000','--out',f'smoke/{name}.json'],check=True)
    print('Four independent model smoke tests passed (not quality assessment).')
if __name__=='__main__':main()
