import datetime,json,pathlib,subprocess,sys,time
p=pathlib.Path(sys.argv[1]);record=json.loads(p.read_text());start=time.time_ns()
q=subprocess.run(record['command'])
out=dict(exit=q.returncode,tag=record['tag'],workload=record['workload'],host_driver_start_ns=start,finished_ns=time.time_ns(),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(p.parent/'completion.json').write_text(json.dumps(out,indent=2)+'\n')
raise SystemExit(q.returncode)
