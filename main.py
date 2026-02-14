"""
Launch the interactive RL maze simulation: intro, maze selector,
Start button, Learn more pop-ups, "You play" panel, and three algorithms.
"""

from game.maze_presets import get_maze_variants, MAZE_NAMES
from dashboard.visualizer import Dashboard


def main():
    variants = get_maze_variants()
    dashboard = Dashboard(maze_variants=variants, maze_names=MAZE_NAMES)
    dashboard.show()


if __name__ == "__main__":
    main()
