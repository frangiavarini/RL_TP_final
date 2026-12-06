import gymnasium as gym
import numpy as np
from gymnasium import spaces

from experiments.grid_memory import DIRECTIONS
from experiments.valid_actions.run import ValidActions

MODES=('none','automatic','learned')


class NeighborWriting(gym.ObservationWrapper):
    """Escribir en la celda de salida, moverse, leer llegada y vecinos: mismo orden."""
    def __init__(self,mode,view='normal'):
        if mode not in MODES or view not in ('normal','hidden','hide_neighbors','no_write'):
            raise ValueError('Contrato desconocido')
        if view=='no_write' and mode!='learned': raise ValueError('no_write solo para learned')
        base_mode='none' if mode=='none' else 'learned'
        base_view=view if view in ('hidden','no_write') else 'normal'
        super().__init__(ValidActions(base_mode,'legal',base_view))
        self.mode,self.view=mode,view
        self.observation_space=spaces.Box(-1.,1.,(11,),dtype=np.float32)

    def action_masks(self): return self.env.action_masks()

    def observation(self,obs):
        adjacent=np.zeros(4,dtype=np.float32)
        if self.mode!='none' and self.view not in ('hidden','hide_neighbors'):
            u=self.unwrapped
            for i,(dr,dc) in enumerate(DIRECTIONS):
                if u.paths[*u.cell,i]: adjacent[i]=u.marks[u.cell[0]+dr,u.cell[1]+dc]
        return np.concatenate([obs,adjacent]).astype(np.float32)

    def step(self,action):
        action=np.array(action,copy=True)
        if self.mode=='automatic': action[1]=1
        return super().step(action)
