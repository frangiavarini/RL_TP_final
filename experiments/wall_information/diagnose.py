"""Curvas de todas las semillas y recorridos prefijados: sin elegir episodios favorables."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from experiments.matched_memory.envs import make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('batch', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    tags = ['rollout/ep_rew_mean', 'train/entropy_loss', 'train/explained_variance', 'train/approx_kl']
    curves, endpoints = [], []
    colors = dict(none='tab:blue', learned='tab:orange', auto_before='tab:green', auto_after='tab:red')
    for folder in sorted((args.batch/'models').iterdir()):
        meta = json.loads((folder/'manifest.json').read_text())
        event = EventAccumulator(str(next((folder/'tb').glob('*'))), size_guidance={'scalars': 0}).Reload()
        for ax, tag in zip(axes.flat, tags):
            values = event.Scalars(tag)
            curves.extend(dict(run=folder.name, tag=tag, step=v.step, value=v.value) for v in values)
            endpoints.append(dict(run=folder.name, tag=tag, first20=float(np.mean([v.value for v in values[:20]])), last20=float(np.mean([v.value for v in values[-20:]]))))
            if meta['walls']=='local':
                ax.plot([v.step for v in values], [v.value for v in values], color=colors[meta['mode']], alpha=.4, label=meta['mode'] if meta['seed']==0 else None)
            ax.set_title(tag); ax.set_xlabel('Transiciones'); ax.grid(alpha=.2)
    axes[0,0].legend(); fig.suptitle('Paredes locales: tres semillas por condición; recompensa de entrenamiento')
    fig.tight_layout(); fig.savefig(args.out/'curves.png', dpi=150); plt.close(fig)
    with gzip.open(args.out/'curves.csv.gz','wt', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=list(curves[0])); w.writeheader(); w.writerows(curves)
    (args.out/'curve_endpoints.json').write_text(json.dumps(endpoints, indent=2))
    # Semilla de entrenamiento 0 y primeros diez episodios del test ya usado.
    # La figura muestra siempre el primero, tenga éxito o no.
    traces, summaries = [], []
    fig, axes = plt.subplots(2,2,figsize=(9,9))
    for ax, (walls, mode) in zip(axes.flat, [(w,m) for w in ('blind','local') for m in ('none','learned')]):
        model=PPO.load(args.batch/'models'/f'{walls}_{mode}_s0'/'model.zip', device='cpu')
        env=make_env('grid',mode,walls=walls)
        for ep in range(10):
            set_random_seed(11_000_000+ep)
            obs,_=env.reset(seed=10_000_000+ep)
            u=env.unwrapped; positions=[u.cell]; previous=None; reversals=moves=0; invalid_probs=[]
            if ep==0:
                for r in range(u.size):
                    for c in range(u.size):
                        for dr,dc,di in ((0,1,1),(1,0,2)):
                            if u.paths[r,c,di]: ax.plot([c,c+dc],[r,r+dr],color='lightgray',lw=5,zorder=0)
                ax.scatter(u.goal[1],u.goal[0],marker='*',s=180,c='green',label='Objetivo')
            while True:
                old=u.cell
                with torch.no_grad():
                    ob,_=model.policy.obs_to_tensor(obs)
                    probs=model.policy.get_distribution(ob).distribution[0].probs[0].cpu().numpy()
                invalid_probs.append(float(probs[~u.paths[u.cell]].sum()))
                action,_=model.predict(obs,deterministic=False)
                obs,_,term,trunc,info=env.step(action)
                if u.cell!=old:
                    moves+=1; reversals+=int(u.cell==previous); previous=old
                positions.append(u.cell)
                traces.append(dict(walls=walls,mode=mode,episode=ep,step=len(positions)-1,row=u.cell[0],col=u.cell[1],move=int(action[0]),write=int(action[1]),invalid_probability=invalid_probs[-1]))
                if term or trunc: break
            summaries.append(dict(walls=walls,mode=mode,episode=ep,backtrack_fraction=reversals/max(moves,1),invalid_probability=float(np.mean(invalid_probs)),**info['metrics']))
            if ep==0:
                path=np.array(positions); ax.plot(path[:,1],path[:,0],alpha=.65,lw=1.2); ax.scatter(path[0,1],path[0,0],c='black',marker='s')
                ax.set_title(f'{walls}/{mode}: éxito={term}, pasos={len(path)-1}'); ax.invert_yaxis(); ax.set_aspect('equal')
        env.close()
    fig.suptitle('Recorridos prefijados: train seed 0, maze seed 10000000'); fig.tight_layout(); fig.savefig(args.out/'trajectories.png',dpi=150); plt.close(fig)
    (args.out/'trajectory_metrics.json').write_text(json.dumps(summaries,indent=2))
    with (args.out/'trajectories.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(traces[0])); w.writeheader(); w.writerows(traces)
    print('Curvas de 24 modelos y 40 recorridos guardados; estos recorridos son diagnóstico, no un nuevo test.')


if __name__=='__main__':
    main()
