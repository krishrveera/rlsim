"""
Q-learning: model-free, off-policy algorithm. Learns Q(s,a) from experience
by bootstrapping from the maximum over next actions (optimal next step).
"""

import numpy as np
from typing import Dict, Tuple, List
from game.maze_env import MazeEnv
from game.maze_env import ACTIONS


class QLearning:
    """
    Tabular Q-learning with epsilon-greedy exploration.
    Update: Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))
    """

    def __init__(
        self,
        env: MazeEnv,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 0.1,
    ):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.states = env.get_all_states()
        self.actions = env.get_actions()
        self.Q: Dict[Tuple[Tuple[int, int], int], float] = {}
        for s in self.states:
            for a in self.actions:
                self.Q[(s, a)] = 0.0

    def _choose_action(self, state: Tuple[int, int], greedy: bool = False) -> int:
        if greedy or np.random.random() >= self.epsilon:
            best = self.actions[0]
            best_q = self.Q[(state, best)]
            for a in self.actions:
                if self.Q[(state, a)] > best_q:
                    best_q = self.Q[(state, a)]
                    best = a
            return best
        return int(np.random.choice(self.actions))

    def run_episode(self) -> Tuple[List[Tuple[int, int]], List[int], float]:
        """
        Run one episode. Returns (states, actions, total_reward).
        """
        state = self.env.reset()
        states = [state]
        actions = []
        total_reward = 0.0
        while True:
            action = self._choose_action(state)
            next_state, reward, done, _ = self.env.step(action)
            actions.append(action)
            total_reward += reward

            # Q-learning update (off-policy: use max over next actions)
            best_next_q = max(self.Q[(next_state, a)] for a in self.actions)
            self.Q[(state, action)] += self.alpha * (
                reward + self.gamma * best_next_q - self.Q[(state, action)]
            )
            if done:
                break
            state = next_state
            states.append(state)
        return states, actions, total_reward

    def get_policy(self) -> Dict[Tuple[int, int], int]:
        """Greedy policy from current Q."""
        policy = {}
        for s in self.states:
            policy[s] = self._choose_action(s, greedy=True)
        return policy

    def get_V(self) -> Dict[Tuple[int, int], float]:
        """V(s) = max_a Q(s,a)."""
        V = {}
        for s in self.states:
            V[s] = max(self.Q[(s, a)] for a in self.actions)
        return V

    def get_V_grid(self, shape: Tuple[int, int]) -> np.ndarray:
        grid = np.full(shape, np.nan)
        for s, v in self.get_V().items():
            grid[s[0], s[1]] = v
        return grid
