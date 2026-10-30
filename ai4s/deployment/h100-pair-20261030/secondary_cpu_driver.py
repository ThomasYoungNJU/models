import datetime,hashlib,json,pathlib,socket,subprocess,time
A=pathlib.Path('/public-mixed/yanglei/Ai4s');R=A/'fengwu';D=A/'deploy';N=D/'nodes/h10041';C='yl-fengwu-h100-ai4s';start=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while block:=f.read(8*1024*1024):h.update(block)
 return h.hexdigest()
state={'state':'running','hostname':socket.gethostname(),'cpu_and_assets_ready':False,'gpu_qualified':False}
def save():
 p=N/'cpu_state.partial';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(N/'cpu_state.json')
env={'CUDA_VISIBLE_DEVICES':'','FENGWU_PLATFORM':'cpu','FENGWU_FLAGGEMS':'off','PYTHONPATH':str(D/'python_deps'),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1','TMPDIR':'/root/yanglei_fengwu_h100_cache/tmp'}
base=['docker','exec',*[s for k,v in env.items() for s in ('-e',f'{k}={v}')]]
def run(args,name,timeout=180):
 p=N/name
 with p.open('xb') as f:q=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
 assert q.returncode==0,(name,p.read_text()[-4000:])
 return {'exit':q.returncode,'log':str(p),'sha256':sha(p),'text':p.read_text()[-2000:]}
try:
 save()
 manifest=json.loads((R/'release.json').read_text());assert len(manifest['files'])==378
 for name,h in manifest['files'].items():assert sha(R/name)==h,name
 assets=json.loads((D/'asset_manifest.json').read_text())
 for row in assets['files']:
  p=A/'assets'/row['relative'];assert p.stat().st_size==row['size'] and sha(p)==row['sha256'],row['relative']
 state.update(source_verified_files=378,asset_verified_files=556,asset_verified_bytes=assets['total_bytes'],manifest_sha256=sha(R/'release.json'));save()
 code=r"""
import json,sys,torch,triton,timm,xarray,netCDF4,h5py,numpy,pandas,threading,pathlib
from torch._inductor import codecache
assert str(torch.__version__)=='2.10.0a0+b558c986e8.nv25.11'
t=threading.Thread(target=lambda:None);t.start();t.join()
from LGUnet_all import LGUnet_all
model=LGUnet_all().eval();checkpoint=torch.load('/public-mixed/yanglei/Ai4s/assets/model/fengwu_v1_converted.pth',map_location='cpu')
match=model.load_state_dict(checkpoint['model']['lgunet_all'],strict=True)
assert not match.missing_keys and not match.unexpected_keys
assert not torch.cuda.is_initialized() and 'flag_gems' not in sys.modules
print(json.dumps({'Torch':str(torch.__version__),'Triton':triton.__version__,'timm':timm.__version__,'xarray':xarray.__version__,'strict_model_weight_load':True,'parameters':sum(p.numel() for p in model.parameters()),'cuda_initialized':False,'FlagGems_imported':False}))
"""
 state['model_CPU_preflight']=run([*base,'-w',str(R/'FengWu/networks'),C,'python3','-B','-c',code],'model_CPU.log');save()
 state['tests']=run([*base,'-w',str(R),C,'python3','-B','-m','unittest','discover','-s','tests','-v'],'cpu_tests.log');save()
 state['training_import']=run([*base,'-w',str(R/'FengWu_train'),C,'python3','-B','-c',"import train,torch,sys;assert not torch.cuda.is_initialized() and 'flag_gems' not in sys.modules;print('Training entry CPU import passed')"],'training_import.log');save()
 probe=N/'host_bind_probe.txt';body='h10041 CPU-only container bind probe\n'
 run([*base,C,'python3','-B','-c','import pathlib;pathlib.Path('+repr(str(probe))+').write_text('+repr(body)+')'],'bind_probe.log')
 assert probe.read_text()==body
 output=subprocess.check_output([*base,C,'python3','-B','-c','import pathlib,json;s=pathlib.Path('+repr(str(probe))+').stat();print(json.dumps([s.st_dev,s.st_ino]))'],text=True)
 assert json.loads(output)==[probe.stat().st_dev,probe.stat().st_ino]
 info=json.loads(subprocess.check_output(['docker','inspect',C],text=True))[0]
 state.update(state='complete',cpu_and_assets_ready=True,container_id=info['Id'],image_id=info['Image'],host_bind_verified=True,gpu_qualified=False,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_s=time.monotonic()-start);save()
 (N/'deployment_ready.json').write_text(json.dumps(state,indent=2)+'\n')
 print(json.dumps(state),flush=True)
except BaseException as e:state.update(state='failed',error=str(e),elapsed_s=time.monotonic()-start);save();raise
