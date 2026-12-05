import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from experiments.neighbor_marks.env import NeighborMarks
from experiments.neighbor_writing.env import NeighborWriting
from experiments.neighbor_writing.run import evaluate,views_for
from experiments.neighbor_writing.suite import plan


@pytest.mark.parametrize('seed',[0,5,8])
def test_automatic_and_always_writing_are_identical_and_preserve_previous_readout(seed):
    envs=[NeighborWriting('automatic'),NeighborWriting('learned'),NeighborMarks('neighbors')]
    try:
        obs=[e.reset(seed=seed)[0] for e in envs]
        rng=np.random.default_rng(seed)
        for _ in range(300):
            for o in obs[1:]: np.testing.assert_array_equal(o,obs[0])
            for e in envs[1:]: np.testing.assert_array_equal(e.action_masks(),envs[0].action_masks())
            move=int(rng.choice(np.flatnonzero(envs[0].action_masks()[:4])))
            results=[e.step([move,1]) for e in envs]
            assert all(r[1:4]==results[0][1:4] for r in results)
            np.testing.assert_array_equal(envs[0].unwrapped.marks,envs[1].unwrapped.marks)
            obs=[r[0] for r in results]
            if results[0][2] or results[0][3]:
                for o in obs[1:]: np.testing.assert_array_equal(o,obs[0])
                break
    finally:
        for e in envs:e.close()


def test_learned_zero_bit_leaves_no_marks_and_matches_no_memory_observation():
    a,b=NeighborWriting('learned'),NeighborWriting('none')
    try:
        oa,_=a.reset(seed=8); ob,_=b.reset(seed=8)
        for _ in range(30):
            np.testing.assert_array_equal(oa,ob)
            move=int(np.flatnonzero(a.action_masks()[:4])[0])
            oa,ra,ta,xa,_=a.step([move,0]); ob,rb,tb,xb,_=b.step([move,1])
            assert not a.unwrapped.marks.any() and (ra,ta,xa)==(rb,tb,xb)
            if ta or xa:break
    finally:a.close();b.close()


def test_learning_evaluation_views_and_reload(tmp_path):
    torch.set_num_threads(1); e=NeighborWriting('learned')
    try:
        m=MaskablePPO('MlpPolicy',e,n_steps=16,batch_size=16,n_epochs=1,seed=0)
        m.learn(32);m.save(tmp_path/'model');m=MaskablePPO.load(tmp_path/'model',device='cpu')
        results={v:evaluate(m,'learned',v,2) for v in views_for('learned')}
        for rs in results.values(): assert all(r['blocked_fraction']==0 for r in rs)
        assert all(r['marked_cells']==0 and r['write_rate']==0 for r in results['no_write'])
        for a,b in zip(results['hidden'],results['no_write']):
            assert all(a[k]==b[k] for k in ('success','steps','entries','revisit_frac'))
    finally:e.close()


def test_final_plan_is_bounded_and_balanced(tmp_path):
    jobs=plan(tmp_path)
    assert len(jobs)==len({j['out'] for j in jobs})==9
    assert sum(j['steps'] for j in jobs)==9_000_000
    assert sum(len(views_for(j['mode']))*200 for j in jobs)==4800
    for m in ('none','automatic','learned'):
        assert {j['seed'] for j in jobs if j['mode']==m}=={0,1,2}
