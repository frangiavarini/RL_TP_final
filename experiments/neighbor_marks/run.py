"""Una corrida con marcado automático e intervención de lectura en evaluación."""
import argparse
import hashlib
import importlib.metadata
import os
import time
from pathlib import Path

import torch
import yaml
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed

from experiments.matched_memory.run import Progress, save_model, save_eval, write_json
from .env import READOUTS, NeighborMarks, baseline_action

ENV_SEED=14_000_000
ACTION_SEED=15_000_000


def views_for(readout):
    return ['normal']+(['hidden'] if readout!='none' else [])+(['hide_neighbors'] if readout=='neighbors' else [])


def evaluate(model,readout,view,episodes,baseline=None):
    env=NeighborMarks(readout,view); rows=[]
    try:
        for ep in range(episodes):
            set_random_seed(ACTION_SEED+ep)
            obs,_=env.reset(seed=ENV_SEED+ep); env.action_space.seed(ACTION_SEED+ep)
            while True:
                mask=env.action_masks()
                if baseline:
                    action=baseline_action(obs,env.action_space.np_random,baseline)
                else:
                    action,_=model.predict(obs,deterministic=False,action_masks=mask)
                assert mask[action[0]]
                obs,_,term,trunc,info=env.step(action)
                if term or trunc:
                    assert info['metrics']['blocked_fraction']==0
                    rows.append(dict(readout=readout,view=view,maze_seed=ENV_SEED+ep,action_seed=ACTION_SEED+ep,**info['metrics']))
                    break
    finally:
        env.close()
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--readout',choices=READOUTS,required=True)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--steps',type=int,default=1_000_000)
    ap.add_argument('--episodes',type=int,default=200)
    ap.add_argument('--baseline',choices=('random','unvisited_first'))
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if min(args.steps,args.episodes)<1: ap.error('Presupuestos positivos')
    if args.baseline and args.readout!='neighbors': ap.error('Controles con la misma observación vecina')
    torch.set_num_threads(1); args.out.mkdir(parents=True,exist_ok=False)
    config=yaml.safe_load(Path('configs/base.yaml').read_text(encoding='utf-8'))['ppo']
    sources=list(Path('experiments/neighbor_marks').glob('*.py'))+list(Path('experiments/matched_memory').glob('*.py'))+[Path('experiments/valid_actions/run.py'),Path('experiments/grid_memory.py'),Path('configs/base.yaml')]
    write_json(args.out/'manifest.json',dict(**{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        source_commit=os.environ.get('RL_SOURCE_COMMIT','local'),ppo=config,n_envs=4,obs_size=11,
        reward='1 on success; 0 otherwise; no shaping',horizon=300,eval_env_seed=ENV_SEED,eval_action_seed=ACTION_SEED,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        versions={p:importlib.metadata.version(p) for p in ('torch','gymnasium','stable-baselines3','sb3-contrib')}))
    if args.baseline:
        save_eval(args.out,'normal',evaluate(None,'neighbors','normal',args.episodes,args.baseline))
        write_json(args.out/'result.json',dict(ok=True,baseline=args.baseline)); return
    env=make_vec_env(lambda:NeighborMarks(args.readout),n_envs=4,seed=args.seed*1000)
    try:
        model=MaskablePPO('MlpPolicy',env,seed=args.seed,device='cpu',verbose=0,tensorboard_log=str(args.out/'tb'),**config)
        env.seed(args.seed*1000); started=time.monotonic()
        model.learn(args.steps,callback=Progress(args.out)); elapsed=time.monotonic()-started
        save_model(model,args.out/'model.zip')
        write_json(args.out/'train_time.json',dict(seconds=elapsed,requested_steps=args.steps,actual_steps=model.num_timesteps,fps=model.num_timesteps/elapsed))
    finally:
        env.close()
    model=MaskablePPO.load(args.out/'model.zip',device='cpu')
    views=views_for(args.readout)
    for view in views: save_eval(args.out,view,evaluate(model,args.readout,view,args.episodes))
    write_json(args.out/'result.json',dict(ok=True,actual_steps=model.num_timesteps,views=views,model_sha256=hashlib.sha256((args.out/'model.zip').read_bytes()).hexdigest()))


if __name__=='__main__':
    main()
