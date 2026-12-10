import torch
from torch import nn
import numpy as np
from pathlib import Path

class BC(nn.Module):
    def __init__(self,proprio=True):
        super().__init__();self.use_proprio=proprio
        self.vision=nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU(),nn.Conv2d(32,48,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((6,6)),nn.Flatten(),nn.Linear(48*36,128),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(128+(13 if proprio else 0),128),nn.ReLU(),nn.Linear(128,4),nn.Tanh())
    def forward(self,rgb:torch.Tensor,proprio:torch.Tensor)->torch.Tensor:
        # Input contract of THIS independent implementation: BCHW uint8, Bx13 float32.
        x=self.vision(rgb.float()/255.)
        if self.use_proprio:x=torch.cat((x,proprio.float()),dim=1)
        return self.head(x)

class Episodes(torch.utils.data.Dataset):
    def __init__(self,root,n=None,seed=123):
        files=sorted((Path(root)/'bc_cache').glob('*.npz'))
        if n is not None:
            if len(files)<n:raise ValueError('Not enough episodes')
            ids=np.random.default_rng(seed).permutation(len(files))[:n];files=[files[i] for i in ids]
        if not files:raise ValueError('Empty dataset')
        self.rgb=[];self.prop=[];self.action=[]
        for f in files:
            with np.load(f,allow_pickle=False) as z:
                self.rgb.append(z['rgb']);self.prop.append(z['proprio']);self.action.append(z['action'])
        self.rgb=np.concatenate(self.rgb);self.prop=np.concatenate(self.prop);self.action=np.concatenate(self.action)
    def __len__(self):return len(self.action)
    def __getitem__(self,i):return torch.from_numpy(self.rgb[i]).permute(2,0,1),torch.from_numpy(self.prop[i]),torch.from_numpy(self.action[i])
