"""
Maze environment for reinforcement learning.

Grid layout: 0=empty, 1=wall, 2=start, 3=goal, 4=pit
States are (row, col). Actions: UP=0, RIGHT=1, DOWN=2, LEFT=3.
"""

import numpy as np
from typing import Tuple, List, Optional

# Cell types
EMPTY = 0
WALL = 1
START = 2
GOAL = 3
PIT = 4

# Actions: up, right, down, left
ACTIONS = [0, 1, 2, 3]
ACTION_NAMES = ["UP", "RIGHT", "DOWN", "LEFT"]
# Row/col deltas for each action
ACTION_DELTAS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}


class MazeEnv:
    """
    Deterministic grid maze. Agent moves between cells; rewards at goal and pit.
    """

    def __init__(
        self,
        grid: Optional[np.ndarray] = None,
        step_reward: float = -1.0,
        goal_reward: float = 10.0,
        pit_reward: float = -5.0,
    ):
        if grid is not None:
            self.grid = np.asarray(grid, dtype=int)
        else:
            # Default 6x6 maze with walls, start, goal, one pit
            self.grid = np.array([
                [1, 1, 1, 1, 1, 1, 1],
                [1, 2, 0, 0, 0, 0, 1],
                [1, 0, 1, 1, 0, 1, 1],
                [1, 0, 0, 0, 0, 0, 1],
                [1, 0, 1, 0, 4, 0, 1],
                [1, 0, 0, 0, 0, 3, 1],
                [1, 1, 1, 1, 1, 1, 1],
            ])
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.pit_reward = pit_reward
        self.n_rows, self.n_cols = self.grid.shape
        self._start = self._find_cell(START)
        self._goal = self._find_cell(GOAL)
        self._state: Tuple[int, int] = self._start

    def _find_cell(self, value: int) -> Tuple[int, int]:
        pos = np.argwhere(self.grid == value)
        if len(pos) == 0:
            raise ValueError(f"No cell with value {value} in grid")
        return (int(pos[0][0]), int(pos[0][1]))

    def reset(self) -> Tuple[int, int]:
        """Reset to start; return initial state."""
        self._state = self._start
        return self._state

    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool, dict]:
        """
        Execute one step. Returns (next_state, reward, done, info).
        Invalid moves (into wall or off grid) leave state unchanged and give step_reward.
        """
        r, c = self._state
        dr, dc = ACTION_DELTAS[action]
        nr, nc = r + dr, c + dc

        if nr < 0 or nr >= self.n_rows or nc < 0 or nc >= self.n_cols:
            nr, nc = r, c
        elif self.grid[nr, nc] == WALL:
            nr, nc = r, c

        self._state = (nr, nc)
        cell = self.grid[nr, nc]
        done = False
        reward = self.step_reward

        if cell == GOAL:
            reward = self.goal_reward
            done = True
        elif cell == PIT:
            reward = self.pit_reward
            done = True

        return self._state, reward, done, {}

    @property
    def state(self) -> Tuple[int, int]:
        return self._state

    def get_all_states(self) -> List[Tuple[int, int]]:
        """All non-wall cells that can be occupied."""
        states = []
        for r in range(self.n_rows):
            for c in range(self.n_cols):
                if self.grid[r, c] != WALL:
                    states.append((r, c))
        return states

    def get_actions(self, state: Optional[Tuple[int, int]] = None) -> List[int]:
        """Available actions (all four; invalid moves stay in place)."""
        return list(ACTIONS)

    def get_transitions(self, state: Tuple[int, int], action: int) -> List[Tuple[Tuple[int, int], float, float]]:
        """
        For model-based algorithms (Value Iteration).
        Returns list of (next_state, probability, reward). Deterministic => one element with prob 1.0.
        """
        r, c = state
        dr, dc = ACTION_DELTAS[action]
        nr, nc = r + dr, c + dc
        if nr < 0 or nr >= self.n_rows or nc < 0 or nc >= self.n_cols or self.grid[nr, nc] == WALL:
            nr, nc = r, c
        next_state = (nr, nc)
        cell = self.grid[nr, nc]
        reward = self.step_reward
        if cell == GOAL:
            reward = self.goal_reward
        elif cell == PIT:
            reward = self.pit_reward
        return [(next_state, 1.0, reward)]

    def is_terminal(self, state: Tuple[int, int]) -> bool:
        r, c = state
        return self.grid[r, c] in (GOAL, PIT)

    @property
    def start(self) -> Tuple[int, int]:
        return self._start

    @property
    def goal(self) -> Tuple[int, int]:
        return self._goal
