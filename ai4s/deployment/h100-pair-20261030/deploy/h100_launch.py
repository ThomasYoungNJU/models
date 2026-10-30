"""Personal H100 host entry for the unchanged unified model source package."""
import time
START_NS=time.time_ns()
import argparse,json,os,pathlib,shlex,subprocess,sys,socket
ROOT=pathlib.Path(__file__).resolve().parents[1];RELEASE=ROOT/'fengwu';CONTAINER='yl-fengwu-h100-ai4s'
sys.path.insert(0,str(RELEASE))
from scripts.verify_release import verify
from scripts.launch_defaults import apply_defaults

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('site');parser.add_argument('card',type=int)
 args,extra=parser.parse_known_args();site=json.loads(pathlib.Path(args.site).read_text())
 assert args.card>=0
 integrity=verify();assert integrity['version']=='1.0.10'
 if os.environ.get('FENGWU_FLAGGEMS','off').lower() not in ('off','0','false','no'):raise RuntimeError('This H100 deployment requires FlagGems off')
 info=json.loads(subprocess.check_output(['docker','inspect',CONTAINER],text=True))[0]
 assert info['State']['Running'] and info['Config']['Labels'].get('fengwu.owner')=='yanglei'
 assert any(m['Source']==str(ROOT) and m['Destination']==str(ROOT) and m['Type']=='bind' for m in info['Mounts'])
 g=subprocess.check_output(['nvidia-smi',f'--id={args.card}','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
 assert len(g)==5 and 'H100' in g[2] and int(g[0])==args.card
 workload=site['workload'];workdir=RELEASE/('FengWu_train' if workload=='train' else 'FengWu/networks')
 env={k:v for k,v in os.environ.items() if k.startswith('FENGWU_') and k not in ('FENGWU_SOURCE_SHA256','FENGWU_SOURCE_FILES','FENGWU_PROFILE_STEP')}
 for k,v in site['defaults'].items():env.setdefault(k,str(v))
 env=apply_defaults('h100',workload,env,ROOT,ROOT)
 env.update(FENGWU_PLATFORM='nvidia',FENGWU_DEVICE='0',FENGWU_FLAGGEMS='off',CUDA_VISIBLE_DEVICES=g[1],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='2',MAX_JOBS='2',PYTHONPATH=str(ROOT/'deploy/python_deps'))
 if workload=='train':env['FENGWU_TRAIN_START_NS']=str(START_NS)
 tag=env['FENGWU_DESC' if workload=='train' else 'FENGWU_RUN_TAG']
 if workload=='train':env['FENGWU_OUTDIR']=str(ROOT/'results/train')
 else:env['FENGWU_OUTPUT_DIR']=str(ROOT/'results/infer'/tag)
 env['FENGWU_LOG']=str(ROOT/'logs'/(tag+'.log'));env['FENGWU_IDENTITY_FILE']=str(ROOT/'results/identities'/(tag+'.json'))
 inner=['bash','./run_train.sh',*extra] if workload=='train' else ['python3','-B','-u','run_fengwu.py',*extra]
 command=['docker','exec','-w',str(workdir),*[s for k,v in sorted(env.items()) for s in ('-e',f'{k}={v}')],CONTAINER,*inner]
 record=dict(hostname=socket.gethostname(),container_id=info['Id'],tag=tag,workload=workload,site=site,command=command,manual_command=['./applepen.sh',str(args.card),*extra],host_log=env['FENGWU_LOG'],physical_device=args.card,uuid=g[1],visible_logical_device=0,controls=env,start_ns=START_NS,source_manifest_sha256='92c347649b98ad370d7cc21b2dcdc2c63d01c7fd40c057a4a92d23dc7c2b0ec8')
 if env.get('FENGWU_DRY_RUN')=='1':
  print(json.dumps(dict(tag=tag,physical_device=args.card,uuid=g[1],command=shlex.join(command),controls=env,dry_run=True,source_verified=integrity),ensure_ascii=False));return
 registry=json.loads((ROOT/'deploy/node_registry.json').read_text())
 node=registry['hosts'].get(socket.gethostname());assert node,'This host is not registered for this deployment'
 assert info['Id']==node['container_id'],'Container differs from this node CPU qualification'
 qualified=pathlib.Path(node['ready_file']);assert qualified.is_file(),'Complete this node CPU preparation first'
 ready=json.loads(qualified.read_text());assert ready['cpu_and_assets_ready'] and ready['hostname']==socket.gethostname(),'This host has not completed CPU and asset preparation'
 processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True).splitlines()
 occupied=[p for p in processes if p.split(',')[0].strip()==g[1]]
 if occupied or int(g[3])>512 or int(g[4])>0:raise RuntimeError(f'Selected H100 {args.card} is occupied: memory={g[3]}MiB utilization={g[4]}%; '+repr(occupied))
 intent=ROOT/'deploy/submissions'/tag;intent.mkdir(parents=True,exist_ok=False)
 (intent/'intent.json').write_text(json.dumps(record,indent=2)+'\n')
 print('[Ai4sIntent] '+json.dumps(dict(tag=tag,physical_device=args.card,uuid=g[1],host_log=env['FENGWU_LOG'],intent=str(intent))),flush=True)
 if env.get('FENGWU_BACKGROUND','1')=='0':raise SystemExit(subprocess.call([sys.executable,'-B',str(ROOT/'deploy/run_driver.py'),str(intent/'intent.json')]))
 with pathlib.Path(env['FENGWU_LOG']).open('xb') as output:p=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'deploy/run_driver.py'),str(intent/'intent.json')],stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
 print(f'Started host PID={p.pid}; log={env["FENGWU_LOG"]}',flush=True)
if __name__=='__main__':main()
