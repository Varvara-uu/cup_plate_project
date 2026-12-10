"""Package real outputs only; schema is local, not the Practicum schema."""
import argparse, json, shutil
from pathlib import Path
from cup_project.common import sha256,write_json,read_json,empty_dir

def main():
    p=argparse.ArgumentParser();p.add_argument('expert',choices=['base','low_lr']);p.add_argument('--out',default='submission');a=p.parse_args()
    expert=Path('runs')/('ppo_'+a.expert)/'last.zip';digest=sha256(expert)
    paths={'rl':expert,'baseline':Path('runs/baseline/best.ts'),'proprio':Path('runs/proprio_100/best.ts'),'augmented':Path('runs/augmented/best.ts')}
    gate=read_json(f'runs/eval/ppo_{a.expert}.json');assert gate['checkpoint_sha256']==digest and gate['per_scene']['base']['episodes']==50 and gate['per_scene']['base']['successes']>=40
    for name,p in paths.items():
        meta=read_json(p.with_suffix('.json'));assert meta['sha256']==sha256(p) and meta['robot']=='ur5e' and meta['task']=='cup_plate'
        if name!='rl':
            assert meta['proprio']==(name!='baseline') and meta['train_episodes']==100
    for name,n in [('train',100),('val',20),('aug_train',100)]:
        root=Path('data')/name;summary=read_json(root/'meta/collection_summary.json');assert summary['complete'] and summary['episodes']==n and summary['expert_sha256']==digest
        rows=[json.loads(x) for x in (root/'meta/provenance.jsonl').read_text().splitlines()];assert len(rows)==summary['attempts'] and all(x['expert_sha256']==digest for x in rows) and sum(x['success'] for x in rows)==n
        assert all((root/f).is_dir() for f in ['data','videos','meta'])
    for phase in ['selection','test']:
        for name in ['baseline','proprio_25','proprio_50','proprio_100','augmented','rl']:
            r=read_json(f'runs/eval/{phase}_{name}.json');src=expert if name=='rl' else Path('runs')/name/'best.ts';assert r['checkpoint_sha256']==sha256(src) and all(x['episodes']==50 for x in r['per_scene'].values())
    out=empty_dir(a.out);rec={'robot':'ur5e','task':'cup_plate'}
    for name,p in paths.items():
        dest=out/'models'/name/p.name;dest.parent.mkdir(parents=True);shutil.copy2(p,dest);shutil.copy2(p.with_suffix('.json'),dest.with_suffix('.json'));rec[name]=dest.relative_to(out).as_posix()
    write_json(out/'submission.json',{'models':[rec],'schema':'independent-v1'})
    for folder in ['data','configs','logs','cup_project','runs/eval','runs/videos','vendor/mujoco_menagerie/universal_robots_ur5e']:
        shutil.copytree(folder,out/folder)
    for name in ['README.md','REPORT.md','EXPERIMENTS.md','setup.sh','run.sh','requirements.txt','package_submission.py','selfcheck.py','summarize.py']:
        shutil.copy2(name,out/name)
    for src in [*Path('runs').glob('*/loss.csv'),*Path('runs').glob('*/recipe.json'),*Path('runs').glob('*/stage*.monitor.csv'),*Path('runs').glob('*/best.json'),*Path('runs').glob('*/last.json')]:
        dest=out/src;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
    (out/'checksums.sha256').write_text(''.join(f'{sha256(p)}  {p.relative_to(out).as_posix()}\n' for p in sorted(out.rglob('*')) if p.is_file()))
    print('Independent package ready. Run selfcheck from submission directory.')
if __name__=='__main__':main()
