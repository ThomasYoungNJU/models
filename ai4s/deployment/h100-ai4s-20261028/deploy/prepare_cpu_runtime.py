from pathlib import Path
import datetime,hashlib,json,subprocess,time
A=Path('/public-mixed/yanglei/Ai4s');D=A/'deploy';R=A/'fengwu';C='yl-fengwu-h100-ai4s';started=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()
out={'state':'preparing','gpu_qualified':False}
def save():
 tmp=D/'cpu_deployment_status.partial';tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(D/'cpu_deployment_status.json')
def run(args,log,timeout=300):
 with (D/log).open('xb') as f:p=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
 assert p.returncode==0,(log,(D/log).read_text()[-2500:]);return dict(exit=0,log=str(D/log),sha256=sha(D/log))
env={'CUDA_VISIBLE_DEVICES':'','FENGWU_PLATFORM':'cpu','FENGWU_FLAGGEMS':'off','PYTHONPATH':str(D/'python_deps'),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','TMPDIR':'/root/yanglei_fengwu_h100_cache/tmp','TRITON_CACHE_DIR':'/root/yanglei_fengwu_h100_cache/triton','TORCHINDUCTOR_CACHE_DIR':'/root/yanglei_fengwu_h100_cache/inductor','PYTHONDONTWRITEBYTECODE':'1'}
base=['docker','exec',*[s for k,v in env.items() for s in ('-e',f'{k}={v}')]]
try:
 save();wheels=json.loads((D/'wheel_manifest.json').read_text())
 for row in wheels:assert sha(A/'sources/wheelhouse'/row['filename'])==row['sha256']
 assert not (D/'python_deps').exists()
 out['dependencies']=run([*base,C,'python3','-B','-m','pip','install','--disable-pip-version-check','--no-index','--no-deps','--no-cache-dir','--target',str(D/'python_deps'),*[str(A/'sources/wheelhouse'/x['filename']) for x in wheels]],'dependency_install.log')
 metadata=r"""
import importlib.metadata as m,json,sys,torch,triton,timm,xarray,netCDF4,h5py,numpy,pandas
from torch._inductor import codecache
from timm.scheduler import create_scheduler
assert torch.__version__=='2.10.0a0+b558c986e8.nv25.11'
assert not torch.cuda.is_initialized() and 'flag_gems' not in sys.modules
print(json.dumps(dict(torch=str(torch.__version__),triton=triton.__version__,timm=timm.__version__,numpy=numpy.__version__,pandas=pandas.__version__,xarray=xarray.__version__,netCDF4=netCDF4.__version__,h5py=h5py.__version__,cuda_initialized=torch.cuda.is_initialized(),FlagGems_imported='flag_gems' in sys.modules,inductor_imported=True)))
"""
 out['imports']=run([*base,C,'python3','-B','-c',metadata],'dependency_imports.log');save()
 out['cpu_tests']=run([*base,'-w',str(R),C,'python3','-B','-m','unittest','discover','-s','tests','-v'],'cpu_tests.log',300);save()
 # Re-read every completed asset, independently of the extraction receipt.
 manifest=json.loads((D/'asset_manifest.json').read_text())
 for x in manifest['files']:
  p=A/'assets'/x['relative'];assert p.stat().st_size==x['size'] and sha(p)==x['sha256'],x['relative']
 link=R/'FengWu_train/fengwu_era5';assert link.is_symlink() and link.resolve()==A/'assets/era5'
 archive=A/'sources/fengwu-assets-qualified-20261028.tar.gz';expected=json.loads((D/'asset_archive_expected.json').read_text())
 assert archive.stat().st_size==expected['bytes']
 asset=dict(state='complete',verified_files=len(manifest['files']),verified_bytes=manifest['total_bytes'],all_full_SHA256_verified=True,source_manifest_sha256=sha(D/'asset_manifest.json'),archive_sha256=expected['sha256'],archive_bytes=archive.stat().st_size,independently_rechecked=True)
 (D/'asset_validation.json').write_text(json.dumps(asset,indent=2)+'\n');out['assets']=asset;save()
 # Full finite-value inspection uses CPU only; source/weights remain untouched.
 data_probe=r"""
import json,pathlib,sys,numpy as np,torch
A=pathlib.Path('/public-mixed/yanglei/Ai4s');manifest=json.loads((A/'deploy/asset_manifest.json').read_text());counts={}
for x in manifest['files']:
 if not x['relative'].endswith('.npy'):continue
 a=np.load(A/'assets'/x['relative'],mmap_mode='r');assert np.isfinite(a).all(),x['relative'];counts[str(a.dtype)]=counts.get(str(a.dtype),0)+1
 if x['relative'].startswith('era5/'):assert a.shape==(721,1440) and a.dtype==np.float32
 elif x['relative'].endswith('fengwu_inpt.npy'):assert a.shape==(1,138,721,1440) and a.dtype==np.float32
checkpoint=torch.load(A/'assets/model/fengwu_v1_converted.pth',map_location='cpu',weights_only=False,mmap=True)
state=checkpoint['model']['lgunet_all'];tensors=[v for v in state.values() if isinstance(v,torch.Tensor)]
assert tensors and all(v.device.type=='cpu' and bool(torch.isfinite(v).all()) for v in tensors)
assert not torch.cuda.is_initialized() and 'flag_gems' not in sys.modules
print(json.dumps(dict(npy_files=sum(counts.values()),npy_dtype_counts=counts,inference_weight_tensors=len(tensors),all_finite=True,CPU_only=True,cuda_initialized=False,FlagGems_imported=False)))
"""
 out['data_cpu_check']=run([*base,C,'python3','-B','-c',data_probe],'data_cpu_check.log',300);save()
 manifest=json.loads((R/'release.json').read_text());assert len(manifest['files'])==378
 for n,h in manifest['files'].items():assert sha(R/n)==h,n
 out['source_verified_files']=378;out['manifest_sha256']=sha(R/'release.json')
 dry=[]
 for site in ['infer','train','tests/train-short']:
  env_host=dict(__import__('os').environ,FENGWU_DRY_RUN='1');q=subprocess.run(['./applepen.sh','0'],cwd=A/site,env=env_host,capture_output=True,text=True,timeout=40)
  assert q.returncode==0,(site,q.stderr[-2000:]);value=json.loads(q.stdout);assert value['controls']['FENGWU_FLAGGEMS']=='off' and value['dry_run']
  (D/(site.replace('/','_')+'_dry_run.json')).write_text(json.dumps(value,indent=2)+'\n');dry.append(dict(site=site,exit=0))
 out['manual_entry_dry_runs']=dry
 probe=A/'results/deployment_bind_probe.txt';body='FengWu H100 host output bind verification\n'
 q=subprocess.run([*base,C,'python3','-B','-c','import pathlib;pathlib.Path('+repr(str(probe))+').write_text('+repr(body)+')'],capture_output=True,text=True,timeout=20);assert q.returncode==0
 assert probe.read_text()==body
 host_stat=probe.stat();q=subprocess.check_output([*base,C,'python3','-B','-c','import json,pathlib; s=pathlib.Path('+repr(str(probe))+').stat();print(json.dumps([s.st_dev,s.st_ino]))'],text=True)
 assert json.loads(q)==[host_stat.st_dev,host_stat.st_ino]
 out['host_output_bind_verified']=True
 out.update(state='complete',cpu_and_assets_ready=True,gpu_qualified=False,gpu_validation_status='not_run_all8_H100s_occupied_by_existing_vllm',elapsed_s=time.monotonic()-started,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
 (D/'deployment_ready.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out),flush=True)
except BaseException as e:out.update(state='failed',error=str(e),elapsed_s=time.monotonic()-started);save();raise
