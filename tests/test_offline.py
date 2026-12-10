import unittest, tempfile, pathlib, json
import numpy as np
import torch
from cup_project.bc import BC,Episodes
from cup_project.common import sha256,write_json,read_json

class Tests(unittest.TestCase):
    def test_torchscript_contract(self):
        torch.manual_seed(12);rgb=torch.zeros(2,3,96,96,dtype=torch.uint8);p=torch.zeros(2,13)
        for use in [False,True]:
            with tempfile.TemporaryDirectory() as d:
                f=pathlib.Path(d)/'m.ts';torch.jit.script(BC(use).eval()).save(str(f));m=torch.jit.load(str(f));y=m(rgb,p)
                self.assertEqual(tuple(y.shape),(2,4));self.assertTrue(torch.isfinite(y).all());self.assertTrue((y.abs()<=1).all())
                if not use:torch.testing.assert_close(y,m(rgb,p+10))
    def test_nested_episode_subset(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'bc_cache';p.mkdir()
            for i in range(6):np.savez(p/f'{i}.npz',rgb=np.zeros((2,96,96,3),np.uint8),proprio=np.zeros((2,13),np.float32),action=np.full((2,4),i,np.float32))
            a=Episodes(d,2);b=Episodes(d,4);self.assertTrue(set(a.action[:,0])<=set(b.action[:,0]));self.assertEqual(len(a),4)
    def test_recipe_single_factor(self):
        a=read_json('configs/ppo_base.json');b=read_json('configs/ppo_low_lr.json');self.assertNotEqual(a['ppo'].pop('learning_rate'),b['ppo'].pop('learning_rate'));self.assertEqual(a,b)
    def test_scene_and_seed_splits(self):
        banks=[read_json('configs/scenes_'+s+'.json') for s in ['train','selection','test']]
        for k in ['color','friction','light','camera']:
            self.assertEqual(len({json.dumps(b[k],sort_keys=True) for b in banks}),3)
            self.assertTrue(all(len(b[k])==1 for b in banks))
        s=read_json('configs/splits.json');ranges=[set(range(v[0],v[1]+1)) for v in s.values() if isinstance(v,list)];self.assertEqual(sum(map(len,ranges)),len(set.union(*ranges)))
    def test_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'x';p.write_bytes(b'a');h=sha256(p);p.write_bytes(b'b');self.assertNotEqual(h,sha256(p))
if __name__=='__main__':unittest.main()
