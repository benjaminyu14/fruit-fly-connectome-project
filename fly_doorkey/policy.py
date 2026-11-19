"""Recurrent cores using SB3's sequence, reset, and timeout handling."""


import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from torch import nn


class Encoder(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=64):
        super().__init__(observation_space, features_dim)
        self.layers = nn.Sequential(nn.Linear(observation_space.shape[0], features_dim), nn.Tanh())

    def forward(self, observations):
        return self.layers(observations)


class GRUCore(nn.GRU):
    def forward(self, inputs, state):
        output, hidden = super().forward(inputs, state[0])
        return output, (hidden, state[1])


class MaskedCore(nn.Module):
    num_layers = 1

    def __init__(self, input_size, hidden_size, edges):
        super().__init__()
        self.input_size = input_size
        sources, targets = torch.tensor(edges, dtype=torch.long).T
        self.register_buffer("sources", sources)
        self.register_buffer("targets", targets)
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.edge_weights = nn.Parameter(torch.empty(len(edges)))
        degree = torch.bincount(targets, minlength=hidden_size).clamp_min(1)
        with torch.no_grad():
            self.edge_weights.uniform_(-1, 1).div_(degree[targets].sqrt())
        self.hidden_size = hidden_size

    def forward(self, inputs, state):
        projected = self.input_projection(inputs)
        # Row = postsynaptic target, column = presynaptic source.
        recurrent = self.edge_weights.new_zeros(self.hidden_size, self.hidden_size)
        recurrent = recurrent.index_put((self.targets, self.sources), self.edge_weights)
        hidden = state[0][0]
        outputs = []
        for item in projected.unbind():
            hidden = torch.tanh(item + nn.functional.linear(hidden, recurrent))
            outputs.append(hidden)
        return torch.stack(outputs), (hidden.unsqueeze(0), state[1])


class Policy(RecurrentActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, edges=None, **kwargs):
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)
        # SB3 packs hidden and cell states together. The replacement cores use
        # the hidden state and pass the unused cell slot through.
        if edges is None:
            self.lstm_actor = GRUCore(self.features_dim, self.lstm_output_dim)
            self.lstm_critic = GRUCore(self.features_dim, self.lstm_output_dim)
        else:
            self.lstm_actor = MaskedCore(self.features_dim, self.lstm_output_dim, edges)
            self.lstm_critic = MaskedCore(self.features_dim, self.lstm_output_dim, edges)
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )
