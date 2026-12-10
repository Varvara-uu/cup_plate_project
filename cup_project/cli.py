import argparse, csv, json, os, random, sys
from pathlib import Path
import numpy as np
from .common import sha256,write_json,read_json,empty_dir

def env(a,stage='full',scene=None):
    from .env import CupEnv
    return CupEnv(a.robot_xml,stage,scene)

def train_rl(a):
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    cfg=read_json(a.recipe);out=empty_dir(a.out);write_json(out/'recipe.json',cfg)
    m=None
    for i,stage in enumerate(cfg['stages']):
        e=Monitor(env(a,stage['start']),filename=str(out/f'stage{i}.monitor.csv'))
        e.reset(seed=a.seed+i)
        if m is None:m=PPO('MlpPolicy',e,seed=a.seed,verbose=1,device='cpu',**cfg['ppo'])
        else:m.set_env(e)
        m.learn(total_timesteps=stage['steps'],reset_num_timesteps=(i==0));m.save(out/f'stage{i}.zip');e.close()
    m.save(out/'last.zip');write_json(out/'last.json',{'robot':'ur5e','task':'cup_plate','kind':'rl','sha256':sha256(out/'last.zip'),'seed':a.seed,'recipe':cfg,'robot_xml_sha256':sha256(a.robot_xml),'implementation':'independent'})

def rollout(e,predict,seed,record=False):
    obs,_=e.reset(seed=seed);frames=[];props=[];actions=[];success=False;length=0
    while True:
        rgb=e.render() if record else None;prop=e.proprio();action=np.asarray(predict(obs,rgb,prop),dtype=np.float32)
        if record:frames.append(rgb);props.append(prop);actions.append(action.copy())
        obs,_,term,trunc,info=e.step(action);length+=1
        if term or trunc:success=info['is_success'];break
    return success,length,(np.asarray(frames),np.asarray(props),np.asarray(actions))

def policy(kind,path):
    if kind=='rl':
        from stable_baselines3 import PPO
        m=PPO.load(path,device='cpu');return lambda obs,rgb,prop:m.predict(obs,deterministic=True)[0]
    import torch
    m=torch.jit.load(str(path),map_location='cpu').eval()
    def predict(obs,rgb,prop):
        with torch.no_grad():return m(torch.from_numpy(rgb).permute(2,0,1).unsqueeze(0),torch.from_numpy(prop).unsqueeze(0))[0].numpy()
    return predict

def evaluate(a):
    if a.episodes<1:raise ValueError('episodes must be positive')
    pred=policy(a.kind,a.checkpoint);bank=read_json(a.scene_bank) if a.scene_bank else {'base':{}}
    out=Path(a.out)
    if out.exists():raise FileExistsError(out)
    rows=[];per={}
    for name,scene in bank.items():
        e=env(a,scene=scene);s=0
        for i in range(a.episodes):
            ok,n,(rgb,_,_)=rollout(e,pred,a.seed+i,record=a.kind=='bc' or bool(a.video_dir));s+=ok
            rows.append({'scene':name,'seed':a.seed+i,'success':ok,'steps':n})
            if a.video_dir and (i==0 or (not ok and not any(Path(a.video_dir).glob(f'{name}_failure_*.mp4')))):
                import imageio.v2 as imageio
                p=Path(a.video_dir);p.mkdir(parents=True,exist_ok=True);imageio.mimwrite(p/f'{name}_{"success" if ok else "failure"}_{i}.mp4',rgb,fps=20,macro_block_size=1)
        e.close();per[name]={'successes':int(s),'episodes':a.episodes,'success_rate':s/a.episodes}
    write_json(out,{'robot':'ur5e','task':'cup_plate','checkpoint_sha256':sha256(a.checkpoint),'kind':a.kind,'per_scene':per,'episodes':rows})
    print(json.dumps(per,indent=2))

def collect(a):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from .env import SIZE,PROPRIO
    gate=read_json(a.gate);base=gate['per_scene']['base'];digest=sha256(a.checkpoint)
    if gate['checkpoint_sha256']!=digest or gate['kind']!='rl' or base['episodes']!=50 or base['successes']<40:raise ValueError('RL gate failed or wrong checkpoint')
    if a.episodes<1 or a.max_attempts<a.episodes:raise ValueError('Invalid attempt budget')
    root=Path(a.out)
    if root.exists():raise FileExistsError(root)
    bank=read_json(a.scene_bank) if a.scene_bank else {'base':{}}
    if a.scene_bank and a.episodes%len(bank):raise ValueError('Episode count must divide evenly among scenes')
    names=list(bank); quota={n:a.episodes//len(names) for n in names};counts={n:0 for n in names}
    ds=LeRobotDataset.create(repo_id='local/'+root.name,root=root,fps=20,robot_type='ur5e',use_videos=True,features={'observation.images.overview':{'dtype':'video','shape':(SIZE,SIZE,3),'names':['height','width','channels']},'observation.state':{'dtype':'float32','shape':(PROPRIO,),'names':['state']},'action':{'dtype':'float32','shape':(4,),'names':['action']}})
    cache=root/'bc_cache';cache.mkdir();pred=policy('rl',a.checkpoint);n=frames=attempts=0
    provenance=root/'meta/provenance.jsonl';provenance.parent.mkdir(exist_ok=True)
    scenes={k:env(a,scene=v) for k,v in bank.items()}
    try:
        with provenance.open('w') as log:
            for i in range(a.max_attempts):
                name=next((names[(i+j)%len(names)] for j in range(len(names)) if counts[names[(i+j)%len(names)]]<quota[names[(i+j)%len(names)]]),None)
                if name is None:break
                ok,length,(rgb,prop,act)=rollout(scenes[name],pred,a.seed+i,record=True);attempts+=1
                entry={'seed':a.seed+i,'success':ok,'scene':name,'expert_sha256':digest,'frames':length,'episode_index':n if ok else None}
                if ok:
                    for r,p,x in zip(rgb,prop,act):ds.add_frame({'observation.images.overview':r,'observation.state':p,'action':x,'task':'Place cup upright on plate'})
                    ds.save_episode();np.savez_compressed(cache/f'{n:05d}.npz',rgb=rgb,proprio=prop,action=act);n+=1;frames+=length;counts[name]+=1
                log.write(json.dumps(entry)+'\n');log.flush()
                print(f'attempts={attempts} accepted={n}/{a.episodes}',flush=True)
                if n==a.episodes:break
    finally:
        ds.finalize()
        for e in scenes.values():e.close()
    write_json(root/'meta/collection_summary.json',{'episodes':n,'frames':frames,'attempts':attempts,'expert_sha256':digest,'scene_counts':counts,'complete':n==a.episodes})
    if n!=a.episodes:raise RuntimeError('Collection incomplete; do not use as final dataset')

def train_bc(a):
    import torch
    from .bc import BC,Episodes
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True);torch.set_num_threads(min(4,os.cpu_count() or 1))
    tr=Episodes(a.train,a.limit);va=Episodes(a.val);out=empty_dir(a.out)
    model=BC(a.proprio);opt=torch.optim.AdamW(model.parameters(),lr=a.lr);lossfn=torch.nn.MSELoss()
    generator=torch.Generator().manual_seed(a.seed)
    train=torch.utils.data.DataLoader(tr,batch_size=64,shuffle=True,generator=generator);val=torch.utils.data.DataLoader(va,batch_size=64)
    best=float('inf');best_epoch=0
    with (out/'loss.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['epoch','train_mse','val_mse'])
        for epoch in range(1,a.epochs+1):
            model.train();total=0
            for rgb,p,x in train:
                opt.zero_grad();loss=lossfn(model(rgb,p),x);loss.backward();opt.step();total+=loss.item()*len(x)
            model.eval();v=0
            with torch.no_grad():
                for rgb,p,x in val:v+=lossfn(model(rgb,p),x).item()*len(x)
            v/=len(va);w.writerow([epoch,total/len(tr),v]);f.flush()
            if v<best:
                best=v;best_epoch=epoch;torch.jit.script(model).save(str(out/'best.ts'))
    write_json(out/'best.json',{'robot':'ur5e','task':'cup_plate','kind':'bc','proprio':a.proprio,'rgb':'uint8[B,3,96,96]','proprio_input':'float32[B,13]','output':'float32[B,4]','best_epoch':best_epoch,'val_mse':best,'sha256':sha256(out/'best.ts'),'seed':a.seed,'train':str(a.train),'val':str(a.val),'train_frames':len(tr),'train_episodes':a.limit,'epochs':a.epochs,'lr':a.lr,'implementation':'independent'})

def preflight(a):
    import torch
    from .bc import BC
    e=env(a);obs,_=e.reset(seed=1);assert e.observation_space.contains(obs);print('1: physics reset OK')
    obs,_,_,_,_=e.step(np.zeros(4,dtype=np.float32));assert np.isfinite(obs).all();rgb=e.render();assert rgb.shape==(96,96,3);print('2: headless RGB and physics step OK');e.close()
    from stable_baselines3 import PPO
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    m=torch.jit.script(BC());assert m(torch.zeros(1,3,96,96,dtype=torch.uint8),torch.zeros(1,13)).shape==(1,4);print('3: RL/data imports and BC contract OK')

def main():
    p=argparse.ArgumentParser();p.add_argument('--robot-xml',default='vendor/mujoco_menagerie/universal_robots_ur5e/ur5e.xml');sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('preflight');q.set_defaults(fn=preflight)
    q=sub.add_parser('train-rl');q.add_argument('--recipe',required=True);q.add_argument('--out',required=True);q.add_argument('--seed',type=int,default=101);q.set_defaults(fn=train_rl)
    q=sub.add_parser('evaluate');q.add_argument('--kind',choices=['rl','bc'],required=True);q.add_argument('--checkpoint',required=True);q.add_argument('--episodes',type=int,default=50);q.add_argument('--seed',type=int,required=True);q.add_argument('--out',required=True);q.add_argument('--scene-bank');q.add_argument('--video-dir');q.set_defaults(fn=evaluate)
    q=sub.add_parser('collect');q.add_argument('--checkpoint',required=True);q.add_argument('--gate',required=True);q.add_argument('--out',required=True);q.add_argument('--episodes',type=int,required=True);q.add_argument('--seed',type=int,required=True);q.add_argument('--max-attempts',type=int,required=True);q.add_argument('--scene-bank');q.set_defaults(fn=collect)
    q=sub.add_parser('train-bc');q.add_argument('--train',required=True);q.add_argument('--val',required=True);q.add_argument('--out',required=True);q.add_argument('--proprio',action=argparse.BooleanOptionalAction,default=True);q.add_argument('--limit',type=int);q.add_argument('--seed',type=int,default=101);q.add_argument('--epochs',type=int,default=30);q.add_argument('--lr',type=float,default=.0003);q.set_defaults(fn=train_bc)
    a=p.parse_args();a.fn(a)
if __name__=='__main__':main()
