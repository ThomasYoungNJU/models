import json
from access_pair import call
code=r'''
import hashlib,json,pathlib,torch
A=pathlib.Path('/public-mixed/yanglei/Ai4s');tag='h10041_short_20261030_v1';S=A/'deploy/submissions'/tag
assert json.loads((S/'completion.json').read_text())['exit']==0
files=[p for p in (A/'results/train').rglob('*.pth') if tag in str(p)]
assert len(files)==1 and files[0].name=='checkpoint_latest.pth',str(files)
p=files[0];before=p.stat();c=torch.load(p,map_location='cpu',weights_only=False);assert c['epoch']==3
count=0
def walk(x):
 global count
 if torch.is_tensor(x):
  assert torch.isfinite(x).all();count+=1
 elif isinstance(x,dict):
  for v in x.values():walk(v)
 elif isinstance(x,(list,tuple)):
  for v in x:walk(v)
walk(c)
steps=[]
for op in c['optimizer'].values():
 for v in op['state'].values():
  if 'step' in v:steps.append(float(v['step']))
assert steps and set(steps)=={18.0},set(steps)
h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
after=p.stat();assert (before.st_ino,before.st_mtime_ns,before.st_size)==(after.st_ino,after.st_mtime_ns,after.st_size)
out=dict(tag=tag,path=str(p),size=before.st_size,sha256=h.hexdigest(),epoch=3,finite_tensors=count,optimizer_steps=sorted(set(steps)),only_final_checkpoint=True,lr_scheduler=c['lr_scheduler'])
(S/'checkpoint_validation.json').write_text(json.dumps(out,indent=2,default=str)+'\n');print(json.dumps(out,default=str))
'''
source='CODE='+repr(code)+'\n'+r'''
import json,pathlib,subprocess
A=pathlib.Path('/public-mixed/yanglei/Ai4s');p=A/'deploy/nodes/h10041/check_short_checkpoint.py';p.write_text(CODE)
q=subprocess.run(['docker','exec','-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=4','yl-fengwu-h100-ai4s','python3','-B',str(p)],capture_output=True,text=True,timeout=180)
assert q.returncode==0,q.stderr[-4000:]
print('RESULT_JSON:'+json.dumps(json.loads(q.stdout)))
'''
r=call('h10041',source,'short_checkpoint_validation',220);print(json.dumps(r,ensure_ascii=False))
