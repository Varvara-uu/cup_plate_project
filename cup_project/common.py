import hashlib, json
from pathlib import Path

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def write_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def empty_dir(path):
    p=Path(path)
    if p.exists(): raise FileExistsError(f'Will not overwrite: {p}')
    p.mkdir(parents=True); return p

SPLITS={'ppo_train':[101,102,103,104], 'train':1000,'aug_train':3000,'val':10000,'selection':50000,'test':90000}
