"""Audita los artefactos completos y compara semillas de entrenamiento, no episodios como réplicas."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

METRICS=('success','steps','revisit_frac','cells_visited','entries','initial_distance',
         'blocked_fraction','turn_fraction','write_rate','observed_one_rate','marked_cells')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit_eval(folder,view):
    with (folder/f'{view}.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    summary=read(folder/f'{view}.json')
    assert len(rows)==summary['episodes']==200
    assert [(int(r['maze_seed']),int(r['action_seed'])) for r in rows]==[(12_000_000+i,13_000_000+i) for i in range(200)]
    assert all(1<=int(r['steps'])<=300 and int(r['success'])==int(r['terminated']=='True') for r in rows)
    assert all(r['terminated']=='True' or (r['truncated']=='True' and int(r['steps'])==300) for r in rows)
    for k in METRICS:
        assert abs(statistics.mean(float(r[k]) for r in rows)-summary[k])<1e-10
    if rows[0]['mask']=='legal': assert all(float(r['blocked_fraction'])==0 for r in rows)
    return rows,summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('download',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(); root=args.download/'runs/batch'
    status=read(root/'status.json')
    assert read(args.download/'exit.json')['exit_code']==0 and status['state']=='complete'
    expected={f'{mask}_{mode}_s{s}' for mask in ('all','legal') for mode in ('none','learned','auto_before') for s in range(3)}
    assert len(status['results'])==18 and {r['name'] for r in status['results']}==expected
    assert all(r['ok'] and r['returncode']==0 for r in status['results'])
    rows=[]; grouped=defaultdict(list); episodes={}; hashes={}; total_steps=0
    for name in sorted(expected):
        p=root/'models'/name; meta=read(p/'manifest.json'); result=read(p/'result.json'); timing=read(p/'train_time.json')
        assert result['ok'] and result['actual_steps']==timing['actual_steps']==1_000_448
        assert timing['requested_steps']==1_000_000 and meta['source_commit'].startswith('a887f73')
        mask,mode,seed=meta['mask'],meta['mode'],meta['seed']
        assert name==f'{mask}_{mode}_s{seed}'
        assert meta['horizon']==300 and meta['n_envs']==4 and meta['episodes']==200
        assert meta['eval_env_seed']==12_000_000 and meta['eval_action_seed']==13_000_000
        assert meta['reward']=='1 on success; 0 otherwise; no shaping'
        hashes[name]=hashlib.sha256((p/'model.zip').read_bytes()).hexdigest()
        assert hashes[name]==result['model_sha256']
        total_steps+=timing['actual_steps']
        views=['normal']+(['hidden'] if mode!='none' else [])+(['no_write'] if mode=='learned' else [])
        assert result['views']==views
        for view in views:
            es,summary=audit_eval(p,view)
            record=dict(mask=mask,mode=mode,seed=seed,view=view,**summary)
            rows.append(record); grouped[(mask,mode,view)].append(record); episodes[(mask,mode,seed,view)]=es
        if mode=='learned':
            hidden=episodes[(mask,mode,seed,'hidden')]; nowrite=episodes[(mask,mode,seed,'no_write')]
            for a,b in zip(hidden,nowrite):
                assert all(a[k]==b[k] for k in ('success','steps','entries','revisit_frac','blocked_fraction','initial_distance'))
    assert len(rows)==36
    distances=[r['initial_distance'] for r in next(iter(episodes.values()))]
    assert all([r['initial_distance'] for r in es]==distances for es in episodes.values())
    aggregates=[]
    for (mask,mode,view),rs in sorted(grouped.items()):
        rs.sort(key=lambda r:r['seed']); assert [r['seed'] for r in rs]==[0,1,2]
        a=dict(mask=mask,mode=mode,view=view,seeds=3,episodes_per_seed=200,success_by_seed=[r['success'] for r in rs])
        for k in METRICS:
            a[k+'_mean']=statistics.mean(r[k] for r in rs); a[k+'_sd']=statistics.stdev(r[k] for r in rs)
        aggregates.append(a)
    random={}
    for mask in ('all','legal'):
        es,summary=audit_eval(root/'random'/mask,'normal')
        assert [r['initial_distance'] for r in es]==distances
        random[mask]=summary
    contrasts=[]
    pairs=[(('all',m,'normal'),('legal',m,'normal')) for m in ('none','learned','auto_before')]
    for mask in ('all','legal'):
        pairs += [((mask,'none','normal'),(mask,m,'normal')) for m in ('learned','auto_before')]
        pairs += [((mask,m,'normal'),(mask,m,'hidden')) for m in ('learned','auto_before')]
    for left,right in pairs:
        ds=[]
        for seed in range(3):
            a=episodes[(left[0],left[1],seed,left[2])]; b=episodes[(right[0],right[1],seed,right[2])]
            ds.append(statistics.mean(int(y['success'])-int(x['success']) for x,y in zip(a,b))*100)
        contrasts.append(dict(left='/'.join(left),right='/'.join(right),delta_pp_by_seed=ds,delta_pp_mean=statistics.mean(ds)))
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('by_seed',rows),('aggregates',aggregates),('contrasts',contrasts)]:
        (args.out/f'{name}.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
        with (args.out/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (args.out/'random_baselines.json').write_text(json.dumps(random,indent=2),encoding='utf-8')
    integrity=dict(models=18,train_steps=total_steps,evaluations=36,evaluation_episodes=7200,random_episodes=400,
                   model_sha256=hashes,summaries_and_seeds_verified=True,legal_blocked_fraction_zero=True,
                   hidden_no_write_task_outcomes_equal=True,common_initial_distances=True)
    (args.out/'integrity.json').write_text(json.dumps(integrity,indent=2),encoding='utf-8')
    print(json.dumps([a for a in aggregates if a['view']=='normal'],indent=2))
    print('RANDOM',json.dumps(random)); print('CONTRASTS',json.dumps(contrasts))


if __name__=='__main__':
    main()
