"""Auditoría finita del lote y agregación entre semillas."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .run import ENV_SEED,ACTION_SEED,views_for
from .env import MODES
from experiments.valid_actions.analyze import METRICS


def read(p): return json.loads(p.read_text(encoding='utf-8'))


def check_eval(folder,view):
    with (folder/f'{view}.csv').open(newline='',encoding='utf-8') as f: es=list(csv.DictReader(f))
    summary=read(folder/f'{view}.json')
    assert len(es)==summary['episodes']==200
    assert [(int(r['maze_seed']),int(r['action_seed'])) for r in es]==[(ENV_SEED+i,ACTION_SEED+i) for i in range(200)]
    for r in es:
        assert float(r['blocked_fraction'])==0 and 1<=int(r['steps'])<=300
        assert int(r['success'])==int(r['terminated']=='True')
        assert r['terminated']=='True' or (r['truncated']=='True' and int(r['steps'])==300)
    for k in METRICS: assert abs(statistics.mean(float(r[k]) for r in es)-summary[k])<1e-10
    return es,summary


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('batch',type=Path); ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(); status=read(args.batch/'status.json')
    expected={f'{r}_s{s}' for r in MODES for s in range(3)}
    assert status['state']=='complete' and len(status['results'])==9
    assert {r['name'] for r in status['results']}==expected and all(r['ok'] and r['returncode']==0 for r in status['results'])
    rows=[]; groups=defaultdict(list); episodes={}; hashes={}; reference=None
    for name in sorted(expected):
        p=args.batch/'models'/name; meta=read(p/'manifest.json'); res=read(p/'result.json'); timing=read(p/'train_time.json')
        assert res['ok'] and timing['actual_steps']==res['actual_steps']==1_000_448 and timing['requested_steps']==1_000_000
        assert meta['obs_size']==11 and meta['horizon']==300 and meta['n_envs']==4
        assert name==f"{meta['mode']}_s{meta['seed']}" and res['views']==views_for(meta['mode'])
        assert meta['eval_env_seed']==ENV_SEED and meta['eval_action_seed']==ACTION_SEED
        common={k:meta[k] for k in ('ppo','reward','source_commit','source_sha256','versions')}
        if reference is None: reference=common
        assert common==reference
        hashes[name]=hashlib.sha256((p/'model.zip').read_bytes()).hexdigest(); assert hashes[name]==res['model_sha256']
        for view in res['views']:
            es,summary=check_eval(p,view); r=dict(mode=meta['mode'],seed=meta['seed'],view=view,**summary)
            rows.append(r); groups[(meta['mode'],view)].append(r); episodes[(meta['mode'],meta['seed'],view)]=es
    assert len(rows)==24
    for seed in range(3):
        a=episodes[('learned',seed,'hidden')]; b=episodes[('learned',seed,'no_write')]
        assert all(all(x[k]==y[k] for k in ('success','steps','entries','revisit_frac','blocked_fraction')) for x,y in zip(a,b))
    distances=[r['initial_distance'] for r in next(iter(episodes.values()))]
    assert all([r['initial_distance'] for r in es]==distances for es in episodes.values())
    aggregates=[]
    for (mode,view),rs in sorted(groups.items()):
        rs.sort(key=lambda r:r['seed']); assert [r['seed'] for r in rs]==[0,1,2]
        a=dict(mode=mode,view=view,seeds=3,success_by_seed=[r['success'] for r in rs])
        for k in METRICS:
            a[k+'_mean']=statistics.mean(r[k] for r in rs); a[k+'_sd']=statistics.stdev(r[k] for r in rs)
        aggregates.append(a)
    baselines={}
    for kind in ('random','unvisited_first'):
        es,summary=check_eval(args.batch/'baselines'/kind,'normal')
        assert [r['initial_distance'] for r in es]==distances
        baselines[kind]=summary
    contrasts=[]
    for left,right in [(('none','normal'),('automatic','normal')),(('automatic','normal'),('learned','normal')),
                       (('none','normal'),('learned','normal')),(('automatic','normal'),('automatic','hidden')),
                       (('learned','normal'),('learned','hidden')),(('learned','normal'),('learned','hide_neighbors')),
                       (('learned','normal'),('learned','no_write'))]:
        ds=[]
        for s in range(3):
            a=episodes[(left[0],s,left[1])]; b=episodes[(right[0],s,right[1])]
            ds.append(100*statistics.mean(int(y['success'])-int(x['success']) for x,y in zip(a,b)))
        contrasts.append(dict(left='/'.join(left),right='/'.join(right),delta_pp_by_seed=ds,delta_pp_mean=statistics.mean(ds)))
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('by_seed',rows),('aggregates',aggregates),('contrasts',contrasts)]:
        (args.out/f'{name}.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
        with (args.out/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (args.out/'baselines.json').write_text(json.dumps(baselines,indent=2),encoding='utf-8')
    (args.out/'integrity.json').write_text(json.dumps(dict(models=9,training_steps=9_004_032,evaluation_episodes=4800,baseline_episodes=400,
        model_sha256=hashes,source_commit=reference['source_commit'],all_summaries_match=True,blocked_fraction_zero=True,common_initial_distances=True),indent=2),encoding='utf-8')
    print('Auditoría completa: 9 modelos, 4.800 episodios, 400 episodios de controles.')
    print(json.dumps(aggregates)); print(json.dumps(baselines))


if __name__=='__main__': main()
