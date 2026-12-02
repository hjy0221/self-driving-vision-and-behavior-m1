"""Run supplementary checks with raw logs and their exact scope preserved."""
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
checks=[('syntax',['-m','compileall','-q','m1','scripts']),
        ('legacy_models',['scripts/check_legacy_models.py']),
        ('generated_bag_fixture',['scripts/check_bag_reader.py']),
        ('outputs',['scripts/verify_outputs.py']),
        ('dependency_consistency',['.tools/bin/uv','pip','check','--python','.venv/bin/python','--cache-dir','.cache/uv'])]
database=ROOT/'reports/support_results.json'
history=json.loads(database.read_text()) if database.exists() else []
results=[]
stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
for name,args in checks:
    command=[str(ROOT/'.venv/bin/python'),*args] if name!='dependency_consistency' else args
    logfile=ROOT/f'reports/support_{name}_{stamp}.log'
    begin=time.monotonic()
    with logfile.open('w') as log:
        log.write(f'UTC {dt.datetime.now(dt.timezone.utc).isoformat()}\nCOMMAND {command!r}\n');log.flush()
        result=subprocess.run(command,cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,timeout=300)
    row={'check':name,'command':command,'exit_code':result.returncode,'status':'PASS' if result.returncode==0 else 'FAIL',
         'seconds':round(time.monotonic()-begin,2),'log':str(logfile.relative_to(ROOT))}
    row['run_id']=stamp
    row['artifact_root']=os.environ.get('M1_ARTIFACTS',str(ROOT/'artifacts'))
    results.append(row);history.append(row)
    database.write_text(json.dumps(history,indent=2)+'\n')
    print(row,flush=True)
raise SystemExit(1 if any(r['exit_code'] for r in results) else 0)
