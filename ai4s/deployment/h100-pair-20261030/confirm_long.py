import json
from access_pair import call
source=r'''
import datetime,hashlib,json,math,pathlib,re,subprocess
A=pathlib.Path('/public-mixed/yanglei/Ai4s');D=A/'deploy';tag='h10041_long_20261030_v1';S=D/'submissions'/tag
intent=json.loads((S/'intent.json').read_text());assert not (S/'completion.json').exists(),'Long run already exited; inspect completion'
controls=intent['controls'];assert controls['FENGWU_DATA_REFRESH_EPOCHS']=='200' and controls['FENGWU_CHECKPOINT_OUTPUT']=='last' and controls['FENGWU_FLAGGEMS']=='off'
log=pathlib.Path(intent['host_log']).read_text(errors='replace')
assert not any(s in log for s in ['Traceback (most recent call last)','CUDA out of memory','No accelerator available'])
files=[p for p in (A/'results/train').rglob('training_loss.jsonl') if tag in str(p)];assert len(files)==1
rows=list(map(json.loads,files[0].read_text().splitlines()));assert len(rows)>=2,'Need at least two epochs of real train/validation'
assert [r['step'] for r in rows]==list(range(1,len(rows)+1))
assert all(math.isfinite(r[f]) for r in rows for f in ['train_loss','val_loss'])
refresh=[json.loads(x.split('[ResidentData] refresh ',1)[1]) for x in log.splitlines() if '[ResidentData] refresh ' in x];assert [r['epoch'] for r in refresh]==[1]
assert re.search(r'Epoch \[\d+/400\]',log) and 'Epoch [2](val stats)' in log
assert not list(files[0].parent.glob('*.pth')),'Unexpected pre-final checkpoint'
gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True).splitlines()
ours=[r for r in apps if r.split(',')[0].strip()==intent['uuid']];assert len(ours)==1
pid=int(ours[0].split(',')[1].strip());cmd=pathlib.Path('/proc')/str(pid)/'cmdline';argv=cmd.read_bytes().replace(b'\0',b' ').decode();assert 'train.py' in argv and tag in argv
top=subprocess.check_output(['docker','top','yl-fengwu-h100-ai4s','-eo','pid,ppid,etime,args'],text=True);assert str(pid) in top
manifest=json.loads((A/'fengwu/release.json').read_text());assert len(manifest['files'])==378
for name,h in manifest['files'].items():assert hashlib.sha256((A/'fengwu'/name).read_bytes()).hexdigest()==h
out=dict(tag=tag,node='h10041',checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),state='confirmed_running',host_log=intent['host_log'],run_dir=str(files[0].parent),loss_path=str(files[0]),completed_epochs_observed=len(rows),loss=rows,physical_card=intent['physical_device'],GPU_uuid=intent['uuid'],compute_PID=pid,process_command=argv,container_processes=top,gpus=gpus,compute_apps=apps,refresh_events=refresh,configured_epochs=400,scheduler_epochs=400,data_refresh_epochs=200,checkpoint_policy='last',pre_final_checkpoint_count=0,model_files_verified=378,source_manifest_sha256=hashlib.sha256((A/'fengwu/release.json').read_bytes()).hexdigest(),final_time_s=None,final_MFU_percent=None,full400_result=None)
(S/'running_confirmation.json').write_text(json.dumps(out,indent=2)+'\n');print('RESULT_JSON:'+json.dumps(out))
'''
r=call('h10041',source,'long_running_confirmation',90)
print(json.dumps({k:v for k,v in r.items() if k not in ['container_processes','compute_apps','gpus','process_command']},ensure_ascii=False))
