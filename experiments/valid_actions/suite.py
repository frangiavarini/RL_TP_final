"""18 trabajos finitos, tests de velocidad, controles aleatorios y estado persistente."""
import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path

from experiments.matched_memory.run import write_json
from .run import MODES


def plan(root):
    return [dict(mode=mode,mask=mask,seed=seed,steps=1_000_000,out=str(root/'models'/f'{mask}_{mode}_s{seed}'))
            for seed in range(3) for mode in MODES for mask in ('all','legal')]


def execute(job,root,episodes=200):
    name=Path(job['out']).name
    cmd=[sys.executable,'-m','experiments.valid_actions.run']
    for key,value in job.items(): cmd.extend([f'--{key}',str(value)])
    cmd.extend(['--episodes',str(episodes)])
    with (root/f'{name}.log').open('w',encoding='utf-8') as log:
        p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    record=dict(name=name,command=cmd,ok=p.returncode==0,returncode=p.returncode)
    write_json(root/f'{name}.done.json',record)
    return record


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    if not 1<=args.workers<=4: ap.error('workers entre 1 y 4')
    args.out.mkdir(parents=True,exist_ok=False)
    jobs=plan(args.out); started=time.monotonic()
    write_json(args.out/'plan.json',dict(jobs=jobs,requested_steps=18_000_000,eval_episodes=7200,random_episodes=400))
    write_json(args.out/'status.json',dict(state='smoke',results=[]))
    benchmarks=[]
    for mask in ('all','legal'):
        job=dict(mode='learned',mask=mask,seed=99,steps=16384,out=str(args.out/'smoke'/mask))
        result=execute(job,args.out,episodes=5)
        if not result['ok']:
            write_json(args.out/'status.json',dict(state='smoke_failed',results=[result])); raise SystemExit(1)
        benchmarks.append(json.loads((Path(job['out'])/'train_time.json').read_text()))
    estimate=sum(9_000_000/b['fps'] for b in benchmarks)/args.workers*1.5+900
    write_json(args.out/'estimate.json',dict(estimated_seconds=estimate,benchmarks=benchmarks))
    if estimate>5400:
        write_json(args.out/'status.json',dict(state='budget_guard_stopped',estimated_seconds=estimate)); raise SystemExit(2)
    for mask in ('all','legal'):
        subprocess.run([sys.executable,'-m','experiments.valid_actions.run','--mode','none','--mask',mask,'--random','--out',str(args.out/'random'/mask)],check=True)
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(execute,job,args.out) for job in jobs]
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result())
            write_json(args.out/'status.json',dict(state='running',results=results,seconds=time.monotonic()-started))
            print(json.dumps(results[-1]),flush=True)
    ok=all(r['ok'] for r in results) and len(results)==18
    write_json(args.out/'status.json',dict(state='complete' if ok else 'failed',results=results,seconds=time.monotonic()-started))
    if not ok: raise SystemExit(1)


if __name__=='__main__':
    main()
