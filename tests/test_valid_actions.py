import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from experiments.valid_actions.run import ValidActions, evaluate
from experiments.valid_actions.suite import plan


@pytest.mark.parametrize('mode',['none','learned','auto_before'])
def test_masks_preserve_writing_and_block_only_walls(mode):
    a,b=ValidActions(mode,'all'),ValidActions(mode,'legal')
    try:
        oa,_=a.reset(seed=7); ob,_=b.reset(seed=7)
        for _ in range(100):
            np.testing.assert_array_equal(oa,ob)
            assert a.action_masks().all()
            mask=b.action_masks(); assert mask.shape==(6,) and mask[4:].all()
            np.testing.assert_array_equal(mask[:4],ob[3:].astype(bool))
            move=int(np.flatnonzero(mask[:4])[0])
            ra=a.step([move,1]); rb=b.step([move,1])
            assert ra[1:4]==rb[1:4]
            oa,ob=ra[0],rb[0]
            if ra[2] or ra[3]: break
    finally:
        a.close(); b.close()


def test_masked_policy_reload_and_all_evaluation_views_never_hit_walls(tmp_path):
    torch.set_num_threads(1)
    env=ValidActions('learned','legal')
    try:
        model=MaskablePPO('MlpPolicy',env,n_steps=16,batch_size=16,n_epochs=1,seed=0)
        model.learn(32); model.save(tmp_path/'model')
        model=MaskablePPO.load(tmp_path/'model',device='cpu')
        hidden=evaluate(model,'learned','legal','hidden',2)
        no_write=evaluate(model,'learned','legal','no_write',2)
        normal=evaluate(model,'learned','legal','normal',2)
        assert all(r['blocked_fraction']==0 for r in hidden+no_write+normal)
        assert [(r['success'],r['steps']) for r in hidden]==[(r['success'],r['steps']) for r in no_write]
        assert all(r['marked_cells']==0 for r in no_write)
    finally:
        env.close()


def test_all_true_mask_has_same_initial_probabilities_as_ppo():
    torch.set_num_threads(1)
    env=ValidActions('none','all')
    try:
        ordinary=PPO('MlpPolicy',env,n_steps=2,batch_size=2,seed=0)
        masked=MaskablePPO('MlpPolicy',env,n_steps=2,batch_size=2,seed=0)
        masked.policy.load_state_dict(ordinary.policy.state_dict())
        obs,_=env.reset(seed=5); tensor,_=ordinary.policy.obs_to_tensor(obs)
        with torch.no_grad():
            p=ordinary.policy.get_distribution(tensor)
            q=masked.policy.get_distribution(tensor,action_masks=env.action_masks())
        for left,right in zip(p.distribution,q.distributions):
            torch.testing.assert_close(left.probs,right.probs)
        torch.testing.assert_close(p.entropy(),q.entropy())
    finally:
        env.close()


class OneStep(gym.Env):
    observation_space=spaces.Box(-10,10,(1,),dtype=np.float32)
    action_space=spaces.Discrete(2)
    def __init__(self,term,trunc): self.term,self.trunc=term,trunc
    def action_masks(self): return np.ones(2,dtype=bool)
    def reset(self,*,seed=None,options=None): return np.array([-3],dtype=np.float32),{}
    def step(self,action): return np.array([7],dtype=np.float32),1.,self.term,self.trunc,{}


class Capture(BaseCallback):
    def _on_step(self): return True
    def _on_rollout_end(self): self.rewards=self.model.rollout_buffer.rewards.copy()


@pytest.mark.parametrize('term,trunc,expected',[(False,True,7.3),(True,False,1.),(True,True,1.)])
def test_maskable_ppo_bootstraps_timeouts_only(term,trunc,expected):
    torch.set_num_threads(1)
    env=DummyVecEnv([lambda:OneStep(term,trunc)])
    try:
        model=MaskablePPO('MlpPolicy',env,n_steps=2,batch_size=2,n_epochs=1,gamma=.9,seed=0)
        model.policy.predict_values=lambda obs,*a,**kw:obs[:,:1]
        cb=Capture(); model.learn(2,callback=cb)
        np.testing.assert_allclose(cb.rewards,expected,atol=1e-6)
    finally:
        env.close()


def test_plan_is_balanced_and_bounded(tmp_path):
    jobs=plan(tmp_path)
    assert len(jobs)==18 and sum(j['steps'] for j in jobs)==18_000_000
    assert len({j['out'] for j in jobs})==18
    for mask in ('all','legal'):
        for mode in ('none','learned','auto_before'):
            assert {j['seed'] for j in jobs if j['mask']==mask and j['mode']==mode}=={0,1,2}
