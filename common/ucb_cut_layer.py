"""
ucb_cut_layer.py — UCB-based Dynamic Cut Layer Selection for HA-SplitFed

Algorithm: Upper Confidence Bound (UCB1)
Each cut layer is treated as an "arm" in a multi-armed bandit.
The reward is defined as:   reward = accuracy_gain / round_time
UCB selects the cut layer that maximizes: Q(a) + C * sqrt(ln(N) / n(a))

Where:
  Q(a)  = average reward for cut layer a
  N     = total rounds so far
  n(a)  = number of times cut layer a was selected
  C     = exploration constant (UCB_EXPLORATION_C in config)

Why UCB?
- Automatically balances exploration (try all cut layers) vs
  exploitation (use the best one found so far)
- No need to manually tune cut layers per client
- Adapts dynamically as network conditions change

Per-client: each client has its own UCB instance since their
compute profiles are different.
"""

import math
import numpy as np
from common.config import UCB_EXPLORATION_C, PROFILE_ROUNDS, MAX_CUT_LAYERS


class UCBCutLayerSelector:
    """
    UCB1 bandit for selecting the optimal cut layer for one client.

    Arms = possible cut layers (e.g. [1, 2, 3] for ResNet)
    Reward = accuracy_contribution / latency  (higher = better)
    """

    def __init__(self, arch: str, client_id: int,
                 exploration_c: float = UCB_EXPLORATION_C):
        self.arch          = arch
        self.client_id     = client_id
        self.C             = exploration_c
        self.n_arms        = MAX_CUT_LAYERS[arch]
        self.arms          = list(range(1, self.n_arms + 1))  # [1, 2, ...N]

        # UCB state
        self.counts        = {a: 0   for a in self.arms}  # times arm selected
        self.rewards       = {a: 0.0 for a in self.arms}  # cumulative reward
        self.avg_reward    = {a: 0.0 for a in self.arms}  # average reward
        self.total_rounds  = 0

        # History for logging
        self.history       = []   # [(round, cut_layer, reward)]

    def select(self) -> int:
        """
        Select the cut layer for this round using UCB1.

        Phase 1 (profiling): Try each arm at least PROFILE_ROUNDS times
                             in round-robin order.
        Phase 2 (UCB):       Use UCB1 formula to select arm.
        """
        self.total_rounds += 1

        # Phase 1: ensure every arm has been tried at least once
        for arm in self.arms:
            if self.counts[arm] < PROFILE_ROUNDS:
                return arm

        # Phase 2: UCB1 selection
        ln_N = math.log(self.total_rounds)
        ucb_scores = {}
        for arm in self.arms:
            exploitation = self.avg_reward[arm]
            exploration  = self.C * math.sqrt(ln_N / self.counts[arm])
            ucb_scores[arm] = exploitation + exploration

        selected = max(ucb_scores, key=ucb_scores.get)
        return selected

    def update(self, cut_layer: int, round_time: float,
               loss: float, accuracy: float = 0.0):
        """
        Update UCB statistics after a round completes.

        Reward design:
          - Higher accuracy contribution → higher reward
          - Lower round time (faster) → higher reward
          - Balance: reward = (1 - loss_normalized) / (1 + round_time)

        Args:
            cut_layer:   which arm was pulled
            round_time:  seconds this client took to complete the round
            loss:        training loss this round (lower = better)
            accuracy:    optional validation accuracy contribution
        """
        # Reward: penalize high loss and high latency
        loss_score = max(0.0, 1.0 - min(loss, 2.0) / 2.0)  # normalize to [0,1]
        time_penalty = 1.0 + round_time
        reward = loss_score / time_penalty

        self.counts[cut_layer]  += 1
        self.rewards[cut_layer] += reward
        self.avg_reward[cut_layer] = (
            self.rewards[cut_layer] / self.counts[cut_layer]
        )
        self.history.append({
            "round":      self.total_rounds,
            "cut_layer":  cut_layer,
            "reward":     reward,
            "loss":       loss,
            "round_time": round_time
        })

    def best_cut_layer(self) -> int:
        """Return the cut layer with highest average reward so far."""
        if all(c == 0 for c in self.counts.values()):
            return self.arms[len(self.arms) // 2]  # default: middle arm
        return max(self.avg_reward, key=self.avg_reward.get)

    def summary(self) -> dict:
        return {
            "client_id":   self.client_id,
            "arch":        self.arch,
            "counts":      self.counts,
            "avg_rewards": {k: round(v, 4) for k, v in self.avg_reward.items()},
            "best_arm":    self.best_cut_layer(),
            "total_rounds": self.total_rounds
        }

    def __repr__(self):
        s = self.summary()
        return (f"UCB[client={self.client_id} arch={self.arch}] "
                f"best_cut={s['best_arm']} "
                f"rewards={s['avg_rewards']}")


class UCBRegistry:
    """
    Registry of UCB selectors — one per client.
    Server maintains this to track all clients' cut layer decisions.
    """
    def __init__(self):
        self._selectors = {}

    def register(self, client_id: int, arch: str):
        if client_id not in self._selectors:
            self._selectors[client_id] = UCBCutLayerSelector(arch, client_id)

    def select(self, client_id: int) -> int:
        return self._selectors[client_id].select()

    def update(self, client_id: int, cut_layer: int,
               round_time: float, loss: float, accuracy: float = 0.0):
        self._selectors[client_id].update(cut_layer, round_time, loss, accuracy)

    def summary(self) -> list:
        return [s.summary() for s in self._selectors.values()]

    def __getitem__(self, client_id):
        return self._selectors[client_id]
