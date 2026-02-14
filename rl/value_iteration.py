"""
Value Iteration: model-based algorithm that assumes full knowledge of
transitions and rewards. Computes the optimal value function and policy.
"""

import numpy as np
from typing import Dict, Tuple, List
from game.maze_env import MazeEnv
from game.maze_env import ACTIONS


class ValueIteration:
    """
    Iterates V(s) until convergence using the Bellman optimality equation.
    Produces optimal V and deterministic policy.
    """

    def __init__(self, env: MazeEnv, gamma: float = 0.99, theta: float = 1e-6):
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.states = env.get_all_states()
        self.actions = env.get_actions()

        self.V: Dict[Tuple[int, int], float] = {s: 0.0 for s in self.states}
        self.policy: Dict[Tuple[int, int], int] = {}

    def run(self, max_iterations: int = 1000) -> Tuple[Dict, Dict]:
        """Run value iteration until convergence. Returns (V, policy)."""
        for _ in range(max_iterations):
            delta = 0.0
            V_new = {}
            for s in self.states:
                if self.env.is_terminal(s):
                    V_new[s] = 0.0
                    continue
                best_v = -np.inf
                best_a = self.actions[0]
                for a in self.actions:
                    total = 0.0
                    for next_s, prob, reward in self.env.get_transitions(s, a):
                        total += prob * (reward + self.gamma * self.V[next_s])
                    if total > best_v:
                        best_v = total
                        best_a = a
                V_new[s] = best_v
                delta = max(delta, abs(V_new[s] - self.V[s]))
            self.V = V_new
            if delta < self.theta:
                break

        # Extract greedy policy
        for s in self.states:
            if self.env.is_terminal(s):
                self.policy[s] = 0
                continue
            best_a = self.actions[0]
            best_v = -np.inf
            for a in self.actions:
                total = 0.0
                for next_s, prob, reward in self.env.get_transitions(s, a):
                    total += prob * (reward + self.gamma * self.V[next_s])
                if total > best_v:
                    best_v = total
                    best_a = a
            self.policy[s] = best_a

        return self.V, self.policy

    def get_V_grid(self, shape: Tuple[int, int]) -> np.ndarray:
        """Return 2D array of V values (walls = np.nan)."""
        grid = np.full(shape, np.nan)
        for (r, c), v in self.V.items():
            grid[r, c] = v
        return grid
