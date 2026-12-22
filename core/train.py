"""Optional PyTorch training code for the two-action residual Double DQN."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from core.policy import PairQ


class Network(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * features, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state):
        both = torch.cat((state, state.flip(1)), dim=-1)
        return state[:, :, 0] + self.net(both).squeeze(-1)

    def export(self, *, copy=True):
        def array(t):
            value = t.detach().numpy()
            return value.copy() if copy else value

        return PairQ(tuple((array(m.weight), array(m.bias)) for m in self.net[::2]))


class DoubleDQN:
    def __init__(self, features: int, seed: int, capacity=32768):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.online = Network(features)
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=0.00065)
        # numpy views of the CPU tensors reflect optimizer steps without a second forward pass.
        self.policy = self.online.export(copy=False)
        self.states = np.empty((capacity, 2, features), np.float32)
        self.next_states = np.empty_like(self.states)
        self.rewards = np.empty(capacity, np.float32)
        self.actions = np.empty(capacity, np.int64)
        self.continue_ = np.empty(capacity, np.float32)
        self.steps = 0
        self.updates = 0

    def choose(self, state, epsilon):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(2))
        return self.policy(state)

    def observe(self, state, action, reward, next_state, terminal):
        size = len(self.states)
        i = self.steps % size
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.continue_[i] = 0 if terminal else 0.90
        self.steps += 1
        if self.steps >= 1024 and self.steps % 4 == 0:
            self.update(self.rng.integers(min(self.steps, size), size=96))

    def update(self, indices):
        x = torch.from_numpy(self.states[indices])
        next_x = torch.from_numpy(self.next_states[indices])
        actions = torch.from_numpy(self.actions[indices, None])
        with torch.no_grad():
            best = self.online(next_x).argmax(dim=1, keepdim=True)
            future = self.target(next_x).gather(1, best).squeeze(1)
            expected = torch.from_numpy(self.rewards[indices]) + (
                torch.from_numpy(self.continue_[indices]) * future
            )
        q = self.online(x).gather(1, actions).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q, expected)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % 250 == 0:
            self.target.load_state_dict(self.online.state_dict())
