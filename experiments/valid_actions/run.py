"""Mismo MaskablePPO en ambos brazos: máscara real o máscara toda verdadera."""
import argparse
import hashlib
import importlib.metadata
import os
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed

from experiments.matched_memory.envs import make_env as grid_env
from experiments.matched_memory.run import Progress, save_model, save_eval, write_json

MODES=('none','learned','auto_before')
ENV_SEED=12_000_000
ACTION_SEED=13_000_000


class ValidActions(gym.Wrapper):
    def __init__(self, mode, mask, view='normal'):
        super().__init__(grid_env('grid',mode,view,walls='local'))
        self.mask=mask

    def action_masks(self):
        moves=self.unwrapped.paths[self.unwrapped.cell] if self.mask=='legal' else np.ones(4,dtype=bool)
        # MultiDiscrete([4,2]): concatenación, NO producto cartesiano.
        return np.concatenate([moves,np.ones(2,dtype=bool)])


def evaluate(model, mode, mask, view, episodes, random=False):
    env=ValidActions(mode,mask,view)
    rows=[]
    try:
        for ep in range(episodes):
            set_random_seed(ACTION_SEED+ep)
            obs,_=env.reset(seed=ENV_SEED+ep)
            env.action_space.seed(ACTION_SEED+ep)
            while True:
                masks=env.action_masks()
                if random:
                    action=np.array([env.action_space.np_random.choice(np.flatnonzero(masks[:4])),0])
                else:
                    action,_=model.predict(obs,deterministic=False,action_masks=masks)
                if mask=='legal':
                    assert masks[action[0]]
                obs,_,term,trunc,info=env.step(action)
                if term or trunc:
                    metrics=info['metrics']
                    if mask=='legal': assert metrics['blocked_fraction']==0
                    rows.append(dict(env='grid',mode=mode,mask=mask,view=view,maze_seed=ENV_SEED+ep,action_seed=ACTION_SEED+ep,**metrics))
                    break
    finally:
        env.close()
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=MODES,required=True)
    ap.add_argument('--mask',choices=('all','legal'),required=True)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--steps',type=int,default=1_000_000)
    ap.add_argument('--episodes',type=int,default=200)
    ap.add_argument('--random',action='store_true')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if min(args.steps,args.episodes)<1: ap.error('Presupuestos positivos')
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    config=yaml.safe_load(Path('configs/base.yaml').read_text(encoding='utf-8'))['ppo']
    sources=list(Path('experiments/valid_actions').glob('*.py'))+list(Path('experiments/matched_memory').glob('*.py'))+[Path('experiments/grid_memory.py'),Path('configs/base.yaml')]
    write_json(args.out/'manifest.json',dict(**{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        source_commit=os.environ.get('RL_SOURCE_COMMIT','local'),ppo=config,n_envs=4,obs='row,col,mark,4 local paths',
        reward='1 on success; 0 otherwise; no shaping',horizon=300,eval_env_seed=ENV_SEED,eval_action_seed=ACTION_SEED,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        versions={p:importlib.metadata.version(p) for p in ('torch','gymnasium','stable-baselines3','sb3-contrib')}))
    if args.random:
        save_eval(args.out,'normal',evaluate(None,'none',args.mask,'normal',args.episodes,random=True))
        write_json(args.out/'result.json',dict(ok=True,random=True)); return
    env=make_vec_env(lambda:ValidActions(args.mode,args.mask),n_envs=4,seed=args.seed*1000)
    try:
        model=MaskablePPO('MlpPolicy',env,seed=args.seed,device='cpu',verbose=0,tensorboard_log=str(args.out/'tb'),**config)
        env.seed(args.seed*1000)
        started=time.monotonic()
        model.learn(args.steps,callback=Progress(args.out))
        elapsed=time.monotonic()-started
        save_model(model,args.out/'model.zip')
        write_json(args.out/'train_time.json',dict(seconds=elapsed,requested_steps=args.steps,actual_steps=model.num_timesteps,fps=model.num_timesteps/elapsed))
    finally:
        env.close()
    model=MaskablePPO.load(args.out/'model.zip',device='cpu')
    views=['normal']+(['hidden'] if args.mode!='none' else [])+(['no_write'] if args.mode=='learned' else [])
    for view in views: save_eval(args.out,view,evaluate(model,args.mode,args.mask,view,args.episodes))
    write_json(args.out/'result.json',dict(ok=True,actual_steps=model.num_timesteps,views=views,model_sha256=hashlib.sha256((args.out/'model.zip').read_bytes()).hexdigest()))


if __name__=='__main__':
    main()
