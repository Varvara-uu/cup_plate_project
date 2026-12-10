import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import xml.etree.ElementTree as ET
import gymnasium as gym
import mujoco as mj
import numpy as np

SIZE=96
PROPRIO=13
HOME=np.array([-np.pi/2,-np.pi/2,np.pi/2,-np.pi/2,-np.pi/2,0.])

def build_model(path):
    path=Path(path).resolve(); root=ET.parse(path).getroot()
    root.find('compiler').set('meshdir',str(path.parent/'assets'))
    root.find('option').set('timestep','0.002')
    key=root.find('keyframe')
    if key is not None: root.remove(key)
    world=root.find('worldbody')
    ET.SubElement(world,'geom',name='table_top',type='box',pos='0 0.32 -0.025',size='0.75 0.65 0.025',rgba='0.7 0.7 0.7 1',friction='1 0.005 0.0001')
    ET.SubElement(world,'light',name='key_light',pos='0 0.3 2',dir='0 0 -1',diffuse='0.9 0.9 0.9')
    ET.SubElement(world,'camera',name='overview',pos='1.05 1.2 1.05',xyaxes='-0.67 0.74 0 -0.42 -0.38 0.82',fovy='45')
    cup=ET.SubElement(world,'body',name='cup',pos='-0.16 0.43 0.046')
    ET.SubElement(cup,'freejoint',name='cup_free')
    # A cup-shaped proxy: cylinder and visual rim. No fluid simulation.
    ET.SubElement(cup,'geom',name='cup_shell',type='cylinder',size='0.032 0.045',mass='0.10',rgba='0.85 0.15 0.10 1',friction='1 0.01 0.001')
    plate=ET.SubElement(world,'body',name='plate',pos='0.16 0.48 0.009')
    ET.SubElement(plate,'geom',name='plate_top',type='cylinder',size='0.095 0.009',rgba='0.10 0.35 0.9 1',friction='1 0.01 0.001')
    wrist=next(x for x in world.iter('body') if x.get('name')=='wrist_3_link')
    ET.SubElement(wrist,'geom',name='suction_tip',type='sphere',pos='0 0.13 0',size='0.013',mass='0.015',rgba='0.1 0.8 0.2 1',contype='0',conaffinity='0')
    ET.SubElement(wrist,'site',name='tip',pos='0 0.13 0',size='0.005')
    eq=ET.SubElement(root,'equality')
    ET.SubElement(eq,'weld',name='grasp',body1='wrist_3_link',body2='cup',active='false',solref='0.015 1')
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))

class CupEnv(gym.Env):
    metadata={'render_modes':['rgb_array'],'render_fps':20}
    def __init__(self,model_path,stage='full',scene=None,horizon=200):
        self.model=build_model(model_path); self.data=mj.MjData(self.model)
        self.stage=stage;self.horizon=horizon;self.renderer=None
        self.action_space=gym.spaces.Box(-1,1,(4,),np.float32)
        # RL may use simulator state; BC never receives this observation.
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(24,),np.float32)
        self.tip=self.model.site('tip').id;self.cup=self.model.body('cup').id;self.plate=self.model.body('plate').id
        self.wrist=self.model.body('wrist_3_link').id;self.eq=self.model.equality('grasp').id
        self.free=self.model.jnt_qposadr[self.model.joint('cup_free').id]
        self.plate_base=self.model.body_pos[self.plate].copy()
        self.apply_scene(scene or {})
    def apply_scene(self,scene):
        allowed={'geom':{'rgba','friction'},'light':{'diffuse'},'camera':{'fovy'}}
        for kind,objects in scene.items():
            if kind not in allowed: raise ValueError(kind)
            for name,attrs in objects.items():
                idx=getattr(self.model,kind)(name).id
                for field,value in attrs.items():
                    if field not in allowed[kind]: raise ValueError(field)
                    arr=getattr(self.model,('cam' if kind=='camera' else kind)+'_'+field)
                    v=np.asarray(value,dtype=float)
                    if v.size!=np.asarray(arr[idx]).size or not np.isfinite(v).all():raise ValueError(value)
                    arr[idx]=v.reshape(np.asarray(arr[idx]).shape)
    def xyz(self): return self.data.site_xpos[self.tip].copy()
    def cup_xyz(self): return self.data.xpos[self.cup].copy()
    def plate_xyz(self): return self.data.xpos[self.plate].copy()
    def proprio(self):
        return np.r_[self.data.qpos[:6],np.clip(self.data.qvel[:6],-10,10),self.grip].astype(np.float32)
    def obs(self):
        return np.r_[self.proprio(),self.xyz(),self.cup_xyz(),self.plate_xyz(),float(self.held),float(self.lifted)].astype(np.float32)
    def _ik_delta(self,delta):
        jac=np.zeros((3,self.model.nv));rot=np.zeros_like(jac)
        mj.mj_jacSite(self.model,self.data,jac,rot,self.tip)
        J=jac[:,:6];dq=J.T@np.linalg.solve(J@J.T+0.003*np.eye(3),delta)
        return np.clip(self.data.qpos[:6]+np.clip(dq,-0.12,0.12),self.model.actuator_ctrlrange[:,0],self.model.actuator_ctrlrange[:,1])
    def _ik_reset(self,target):
        for _ in range(150):
            delta=target-self.xyz()
            if np.linalg.norm(delta)<0.006:return
            self.data.qpos[:6]=self._ik_delta(delta);mj.mj_forward(self.model,self.data)
        if np.linalg.norm(target-self.xyz())>0.035: raise RuntimeError('Unreachable curriculum reset')
    def _attach(self):
        # Suction abstraction: policy controls activation; proximity is physical eligibility.
        # Preserve the relative body pose at contact (no teleportation at grasp).
        R=self.data.xmat[self.wrist].reshape(3,3);p=R.T@(self.cup_xyz()-self.data.xpos[self.wrist])
        inv=np.empty(4);q=np.empty(4)
        mj.mju_negQuat(inv,self.data.xquat[self.wrist]);mj.mju_mulQuat(q,inv,self.data.xquat[self.cup])
        self.model.eq_data[self.eq,3:6]=p;self.model.eq_data[self.eq,6:10]=q
        self.data.eq_active[self.eq]=1;self.held=True
    def reset(self,seed=None,options=None):
        super().reset(seed=seed);mj.mj_resetData(self.model,self.data)
        self.data.eq_active[self.eq]=0; self.data.qpos[:6]=HOME
        self.model.body_pos[self.plate]=self.plate_base+np.r_[self.np_random.uniform(-.035,.035,2),0]
        self.data.qpos[self.free:self.free+7]=np.r_[[-.16,.43]+self.np_random.uniform(-.045,.045,2),.046,1,0,0,0]
        self.grip=-1.;self.held=False;self.lifted=False;self.t=0;self.stable=0
        mj.mj_forward(self.model,self.data)
        if self.stage=='final':
            target=self.plate_xyz()+np.array([-.07,0,.20]);self._ik_reset(target)
            self.data.qpos[self.free:self.free+3]=self.xyz()-[0,0,.045]
            mj.mj_forward(self.model,self.data);self._attach();self.grip=1.;self.lifted=True
        self.data.ctrl[:]=self.data.qpos[:6];mj.mj_forward(self.model,self.data)
        return self.obs(),{}
    def potential(self):
        cup=self.cup_xyz();goal=self.plate_xyz()+[0,0,.054]
        if not self.held and not self.lifted: return -4*np.linalg.norm(self.xyz()-(cup+[0,0,.045]))
        if self.held: return 2-5*np.linalg.norm(cup-goal)+min(cup[2],.20)
        return 2-5*np.linalg.norm(cup-goal)
    def step(self,action):
        a=np.clip(np.asarray(action,dtype=float),-1,1);before=self.potential();was=self.held
        self.grip=float(a[3]);self.t+=1
        if self.held and self.grip<-.2:self.data.eq_active[self.eq]=0;self.held=False
        elif not self.held and self.grip>.2 and np.linalg.norm(self.xyz()-(self.cup_xyz()+[0,0,.045]))<.038:self._attach()
        self.data.ctrl[:]=self._ik_delta(a[:3]*.035)
        for _ in range(25):mj.mj_step(self.model,self.data)
        cup=self.cup_xyz();goal=self.plate_xyz()+[0,0,.054]
        if self.held and cup[2]>.12:self.lifted=True
        upright=self.data.xmat[self.cup].reshape(3,3)[2,2]>.90
        good=self.lifted and not self.held and np.linalg.norm(cup[:2]-goal[:2])<.045 and abs(cup[2]-goal[2])<.025 and upright and np.linalg.norm(self.data.qvel[-6:][:3])<.12
        self.stable=self.stable+1 if good else 0
        success=self.stable>=5
        fail=not np.isfinite(self.data.qpos).all() or cup[2]<-.10 or np.linalg.norm(cup[:2])>1.0
        reward=self.potential()-before-.015+(.5 if self.held and not was else 0)+(12 if success else 0)-(5 if fail else 0)
        return self.obs(),float(reward),bool(success or fail),self.t>=self.horizon,{'is_success':bool(success)}
    def render(self):
        if self.renderer is None:self.renderer=mj.Renderer(self.model,height=SIZE,width=SIZE)
        self.model.geom_rgba[self.model.geom('suction_tip').id]=[.9,.7,.1,1] if self.held else [.1,.8,.2,1]
        self.renderer.update_scene(self.data,camera='overview');return self.renderer.render().copy()
    def close(self):
        if self.renderer is not None:self.renderer.close();self.renderer=None
