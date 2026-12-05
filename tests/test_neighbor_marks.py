import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from experiments.grid_memory import DIRECTIONS
from experiments.neighbor_marks.env import NeighborMarks,baseline_action,READOUTS
from experiments.neighbor_marks.run import evaluate,views_for
from experiments.neighbor_marks.suite import plan


def test_observations_have_equal_size_and_actions_do_not_change_dynamics():
    envs=[NeighborMarks(r) for r in READOUTS]
    try:
        obs=[e.reset(seed=5)[0] for e in envs]
        for _ in range(100):
            assert all(o.shape==(11,) and e.observation_space.contains(o) for e,o in zip(envs,obs))
            np.testing.assert_array_equal(obs[0][7:],0)
            np.testing.assert_array_equal(obs[1][7:],0)
            for o in obs[1:]: np.testing.assert_array_equal(o[[0,1,3,4,5,6]],obs[0][[0,1,3,4,5,6]])
            for e in envs[1:]: np.testing.assert_array_equal(e.action_masks(),envs[0].action_masks())
            move=int(np.flatnonzero(obs[0][3:7])[0]); results=[e.step([move,0]) for e in envs]
            assert all(r[1:4]==results[0][1:4] for r in results)
            obs=[r[0] for r in results]
            if results[0][2] or results[0][3]: break
    finally:
        for e in envs:e.close()


def test_neighbors_read_only_reachable_marks_not_goal_and_reset_clears_memory():
    e=NeighborMarks('neighbors')
    try:
        obs,_=e.reset(seed=8); u=e.unwrapped
        assert obs[2]==0 and not obs[7:].any() and u.marks.sum()==1
        u.marks[:]=True
        a=e.observation(obs[:7]); np.testing.assert_array_equal(a[7:],u.paths[u.cell])
        u.goal=(0,0) if u.cell!=(0,0) else (8,8)
        np.testing.assert_array_equal(a,e.observation(obs[:7]))
        obs,_=e.reset(seed=8); assert not obs[7:].any() and u.marks.sum()==1
        direction=int(np.flatnonzero(e.action_masks()[:4])[0])
        obs,_,term,trunc,_=e.step([direction,0])
        assert obs[2]==0 and obs[7+(direction+2)%4]==1
        assert not (term or trunc)
        obs,_,_,_,_=e.step([(direction+2)%4,0]); assert obs[2]==1
    finally:e.close()


@pytest.mark.parametrize('view',['hidden','hide_neighbors'])
def test_interventions_hide_only_requested_channels_and_keep_marks(view):
    a,b=NeighborMarks('neighbors'),NeighborMarks('neighbors',view)
    try:
        a.reset(seed=8); b.reset(seed=8)
        for _ in range(20):
            move=int(np.flatnonzero(a.action_masks()[:4])[0])
            oa,ra,ta,xa,_=a.step([move,0]); ob,rb,tb,xb,_=b.step([move,0])
            np.testing.assert_array_equal(a.unwrapped.marks,b.unwrapped.marks)
            np.testing.assert_array_equal(oa[[0,1,3,4,5,6]],ob[[0,1,3,4,5,6]])
            assert not ob[7:].any() and ob[2]==(0 if view=='hidden' else oa[2])
            assert (ra,ta,xa)==(rb,tb,xb)
            if ta or xa:break
    finally:a.close();b.close()


def test_rule_prefers_unvisited_valid_neighbors_and_can_return_when_all_visited():
    rng=np.random.default_rng(3)
    obs=np.zeros(11); obs[3:7]=[1,1,0,1]; obs[7:]=[1,0,0,1]
    assert all(baseline_action(obs,rng,'unvisited_first')[0]==1 for _ in range(20))
    obs[7:]=1
    assert all(baseline_action(obs,rng,'unvisited_first')[0] in [0,1,3] for _ in range(20))


def test_saved_model_uses_masks_in_every_view(tmp_path):
    torch.set_num_threads(1); env=NeighborMarks('neighbors')
    try:
        model=MaskablePPO('MlpPolicy',env,n_steps=16,batch_size=16,n_epochs=1,seed=0)
        model.learn(32); model.save(tmp_path/'model'); model=MaskablePPO.load(tmp_path/'model',device='cpu')
        for view in views_for('neighbors'):
            rows=evaluate(model,'neighbors',view,2)
            assert all(r['blocked_fraction']==0 for r in rows)
            assert [r['maze_seed'] for r in rows]==[14000000,14000001]
    finally:env.close()


def test_plan_budget_and_evaluation_count(tmp_path):
    jobs=plan(tmp_path)
    assert len(jobs)==len({j['out'] for j in jobs})==9
    assert sum(j['steps'] for j in jobs)==9_000_000
    assert sum(len(views_for(j['readout']))*200 for j in jobs)==3600
    for r in READOUTS: assert {j['seed'] for j in jobs if j['readout']==r}=={0,1,2}
