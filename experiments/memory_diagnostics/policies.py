"""Intervención aislada en exploración del bit, sin copiar el algoritmo PPO."""
import torch
from stable_baselines3.common.distributions import MultiCategoricalDistribution
from stable_baselines3.common.policies import MultiInputActorCriticPolicy


class WeightedEntropy(MultiCategoricalDistribution):
    def __init__(self, action_dims, bit_entropy_weight=1.0):
        super().__init__(action_dims)
        self.bit_entropy_weight = bit_entropy_weight

    def entropy(self):
        # ent_coef de PPO sigue pesando el movimiento igual que en el baseline.
        weights = [1.0, self.bit_entropy_weight]
        return torch.stack([w * d.entropy() for w, d in zip(weights, self.distribution)], dim=1).sum(dim=1)


class BitEntropyPolicy(MultiInputActorCriticPolicy):
    def __init__(self, *args, bit_entropy_weight=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        if len(self.action_space.nvec) != 2 or bit_entropy_weight < 0:
            raise ValueError("Se requieren dos cabezas y peso de entropía no negativo")
        self.bit_entropy_weight = bit_entropy_weight
        self.action_dist = WeightedEntropy(list(self.action_space.nvec), bit_entropy_weight)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data["bit_entropy_weight"] = self.bit_entropy_weight
        return data
