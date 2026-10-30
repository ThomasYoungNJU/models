import ast,json,pathlib,sys
from access_pair import call,H
stage=sys.argv[1];attempt=sys.argv[2] if len(sys.argv)>2 else 'v1'
tree=ast.parse(pathlib.Path('D:/CodeXworkspace/Tools/fengwu_forecast_compare/diagnose_fengwu.py').read_text('utf8'))
fields=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ORIG_VARS' for t in n.targets))
code='TAG='+repr('h10041_'+stage+'_20261030_'+attempt)+'\nFIELDS='+repr([r[0] for r in fields])+'\n'+r'''
import datetime,hashlib,json,pathlib,sys
A=pathlib.Path('/public-mixed/yanglei/Ai4s');D=A/'deploy';S=D/'submissions'/TAG
assert json.loads((S/'completion.json').read_text())['exit']==0
sys.path.insert(0,str(A/'fengwu/FengWu/vendor'))
import numpy as np,xarray as xr
root=A/'results/infer'/TAG;files=sorted(root.rglob('*.nc'));assert len(files)==40
rows=[]
for lead,p in zip(range(6,241,6),files):
 assert p.name=='Fengwu_V1_GLB_0P25_HOUR_2023010200_'+f'{lead:03d}.nc'
 before=p.stat()
 with xr.open_dataset(p) as ds:
  assert set(ds.data_vars)==set(FIELDS)
  assert np.array_equal(ds.lat.values,np.arange(90,-90.25,-.25))
  assert np.array_equal(ds.lon.values,np.arange(0,360,.25))
  assert ds.time.values.shape==(1,) and ds.time.values[0]==np.datetime64('2023-01-02T00:00')+np.timedelta64(lead,'h')
  for name in FIELDS:
   v=ds[name].transpose('time','lat','lon').values
   assert v.shape==(1,721,1440) and np.isfinite(v).all(),(p.name,name)
 after=p.stat();assert (before.st_ino,before.st_mtime_ns,before.st_size)==(after.st_ino,after.st_mtime_ns,after.st_size)
 rows.append(dict(path=str(p),size=before.st_size,inode=before.st_ino,mtime_ns=before.st_mtime_ns,lead_hours=lead,fields=34,finite=True))
p=files[-1];before=p.stat();h=hashlib.sha256();chunks=[]
with p.open('rb') as f:
 for b in iter(lambda:f.read(1024*1024),b''):h.update(b);chunks.append(hashlib.sha256(b).hexdigest())
after=p.stat();assert (before.st_ino,before.st_mtime_ns,before.st_size)==(after.st_ino,after.st_mtime_ns,after.st_size)
out=dict(node='h10041',tag=TAG,validated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),count=40,grid=[721,1440],field_count=34,all_finite=True,all_time_coordinates_correct=True,files=rows,last=dict(path=str(p),inode=before.st_ino,mtime_ns=before.st_mtime_ns,size=before.st_size,sha256=h.hexdigest(),chunks=chunks))
(S/'NC_validation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
'''
source='CODE='+repr(code)+'\n'+r'''
import json,pathlib,subprocess
A=pathlib.Path('/public-mixed/yanglei/Ai4s');N=A/'deploy/nodes/h10041';p=N/'validate_outputs.py';p.write_text(CODE)
q=subprocess.run(['docker','exec','-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONPATH='+str(A/'deploy/python_deps'),'yl-fengwu-h100-ai4s','python3','-B',str(p)],capture_output=True,text=True,timeout=240)
assert q.returncode==0,q.stderr[-5000:]
print('RESULT_JSON:'+json.dumps(json.loads(q.stdout)))
'''
r=call('h10041',source,'NC_'+stage+'_'+attempt,280)
print(json.dumps({k:v for k,v in r.items() if k not in ('files','last')},ensure_ascii=False))
