"""
Five maze variants for the simulation. Each is a 2D grid:
0=empty, 1=wall, 2=start, 3=goal, 4=pit
"""

import numpy as np
from typing import List

# Use list of lists so we don't require numpy at import if needed
def get_maze_variants() -> List[np.ndarray]:
    """Return 5 maze grids as numpy arrays."""
    return [
        # Maze 1: default 7x7, one pit
        np.array([
            [1, 1, 1, 1, 1, 1, 1],
            [1, 2, 0, 0, 0, 0, 1],
            [1, 0, 1, 1, 0, 1, 1],
            [1, 0, 0, 0, 0, 0, 1],
            [1, 0, 1, 0, 4, 0, 1],
            [1, 0, 0, 0, 0, 3, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ]),
        # Maze 2: simpler, no pit
        np.array([
            [1, 1, 1, 1, 1],
            [1, 2, 0, 0, 1],
            [1, 1, 0, 0, 1],
            [1, 0, 0, 3, 1],
            [1, 1, 1, 1, 1],
        ]),
        # Maze 3: longer path, one pit near goal
        np.array([
            [1, 1, 1, 1, 1, 1, 1],
            [1, 2, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 0, 0, 1],
            [1, 0, 0, 0, 0, 4, 1],
            [1, 0, 1, 1, 1, 0, 1],
            [1, 0, 0, 0, 0, 3, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ]),
        # Maze 4: narrow corridor
        np.array([
            [1, 1, 1, 1, 1, 1],
            [1, 2, 0, 0, 0, 1],
            [1, 1, 1, 1, 0, 1],
            [1, 0, 0, 0, 0, 1],
            [1, 0, 4, 1, 0, 1],
            [1, 0, 0, 0, 3, 1],
            [1, 1, 1, 1, 1, 1],
        ]),
        # Maze 5: open with two pits
        np.array([
            [1, 1, 1, 1, 1, 1, 1],
            [1, 2, 0, 0, 4, 0, 1],
            [1, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 1],
            [1, 0, 4, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 3, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ]),
    ]

MAZE_NAMES = ["Classic (pit)", "Simple", "Long path", "Narrow", "Two pits"]
