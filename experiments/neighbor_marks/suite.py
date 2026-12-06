"""Nueve modelos finitos y controles; agrega resultados automáticamente al finalizar."""
import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path

from experiments.matched_memory.run import write_json
from .env import READOUTS


def plan(root):
    return [dict(readout=r,seed=s,steps=1_000_000,out=str(root/'models'/f'{r}_s{s}')) for s in range(3) for r in READOUTS]


def execute(job,root,episodes=200):
    name=Path(job['out']).name; cmd=[sys.executable,'-m','experiments.neighbor_marks.run']
    for key,value in job.items(): cmd.extend([f'--{key}',str(value)])
    cmd.extend(['--episodes',str(episodes)])
    with (root/f'{name}.log').open('w',encoding='utf-8') as log:
        p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    result=dict(name=name,command=cmd,ok=p.returncode==0,returncode=p.returncode)
    write_json(root/f'{name}.done.json',result)
    return result


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    if not 1<=args.workers<=4: ap.error('workers entre 1 y 4')
    args.out.mkdir(parents=True,exist_ok=False); started=time.monotonic(); jobs=plan(args.out)
    write_json(args.out/'plan.json',dict(jobs=jobs,requested_steps=9_000_000,evaluation_episodes=3600,baseline_episodes=400))
    write_json(args.out/'status.json',dict(state='smoke',results=[]))
    bench=[]
    for readout in ('current','neighbors'):
        job=dict(readout=readout,seed=99,steps=16384,out=str(args.out/'smoke'/readout))
        result=execute(job,args.out,episodes=5)
        if not result['ok']:
            write_json(args.out/'status.json',dict(state='smoke_failed',results=[result])); raise SystemExit(1)
        bench.append(json.loads((Path(job['out'])/'train_time.json').read_text()))
    estimate=9_000_000/min(b['fps'] for b in bench)/args.workers*1.5+600
    write_json(args.out/'estimate.json',dict(estimated_seconds=estimate,benchmarks=bench))
    if estimate>2700:
        write_json(args.out/'status.json',dict(state='budget_guard_stopped')); raise SystemExit(2)
    for baseline in ('random','unvisited_first'):
        subprocess.run([sys.executable,'-m','experiments.neighbor_marks.run','--readout','neighbors','--baseline',baseline,'--out',str(args.out/'baselines'/baseline)],check=True)
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in concurrent.futures.as_completed([pool.submit(execute,j,args.out) for j in jobs]):
            results.append(f.result())
            write_json(args.out/'status.json',dict(state='running',results=results,seconds=time.monotonic()-started))
            print(json.dumps(results[-1]),flush=True)
    ok=len(results)==9 and all(r['ok'] for r in results)
    write_json(args.out/'status.json',dict(state='complete' if ok else 'failed',results=results,seconds=time.monotonic()-started))
    if not ok: raise SystemExit(1)
    subprocess.run([sys.executable,'-m','experiments.neighbor_marks.analyze',str(args.out),'--out',str(args.out/'analysis')],check=True)


if __name__=='__main__':
    main()
