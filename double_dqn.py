"""
Double DQN — subclasses SB3's DQN and overrides only the Bellman target computation.

Standard DQN:
    next_a* = argmax_a  Q_target(s', a)   <- target net selects AND evaluates
Double DQN (van Hasselt et al., 2016):
    next_a* = argmax_a  Q_online(s', a)   <- online net selects
    Q_target(s', next_a*)                 <- target net evaluates
This decoupling removes the maximisation bias that causes Q-values to diverge/collapse.
"""

import numpy as np
import torch as th
from torch.nn import functional as F

from stable_baselines3 import DQN


class DoubleDQN(DQN):
    """Double DQN: identical to SB3 DQN except for the Bellman target."""

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            with th.no_grad():
                # Double DQN: online network picks the greedy action ...
                best_actions = self.q_net(replay_data.next_observations).argmax(dim=1, keepdim=True)
                # ... target network evaluates it (breaks maximisation bias)
                next_q_values = (
                    self.q_net_target(replay_data.next_observations)
                    .gather(1, best_actions)
                    .squeeze(1)
                    .reshape(-1, 1)
                )
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())

            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))
