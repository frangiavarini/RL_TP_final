import gymnasium as gym
import numpy as np
from gymnasium import spaces

from experiments.grid_memory import DIRECTIONS
from experiments.valid_actions.run import ValidActions

READOUTS=('none','current','neighbors')


class NeighborMarks(gym.ObservationWrapper):
    """Once canales en todos los brazos; vecinos accesibles, nunca objetivo ni mapa global."""
    def __init__(self,readout,view='normal'):
        if readout not in READOUTS or view not in ('normal','hidden','hide_neighbors'):
            raise ValueError('Contrato de observación desconocido')
        super().__init__(ValidActions('none' if readout=='none' else 'auto_before','legal',
                                     'hidden' if view=='hidden' else 'normal'))
        self.readout,self.view=readout,view
        self.observation_space=spaces.Box(-1.,1.,(11,),dtype=np.float32)

    def action_masks(self):
        return self.env.action_masks()

    def observation(self,obs):
        adjacent=np.zeros(4,dtype=np.float32)
        if self.readout=='neighbors' and self.view=='normal':
            u=self.unwrapped
            for direction,(dr,dc) in enumerate(DIRECTIONS):
                if u.paths[*u.cell,direction]:
                    adjacent[direction]=u.marks[u.cell[0]+dr,u.cell[1]+dc]
        return np.concatenate([obs,adjacent]).astype(np.float32)


def baseline_action(obs,rng,kind):
    legal=np.flatnonzero(obs[3:7])
    if kind=='unvisited_first':
        unvisited=legal[obs[7:11][legal]==0]
        if len(unvisited): legal=unvisited
    elif kind!='random':
        raise ValueError('Control desconocido')
    return np.array([rng.choice(legal),0])
