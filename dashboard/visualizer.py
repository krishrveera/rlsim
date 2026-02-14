"""
Interactive RL simulation dashboard: intro, maze selector, Start/Pause,
Learn more pop-ups, "You play" maze, and three algorithm panels.
"""

import math
import tkinter as tk
from typing import Dict, Tuple, List, Optional, Callable
from game.maze_env import MazeEnv, WALL, START, GOAL, PIT, ACTION_DELTAS

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# Layout
CELL_SIZE = 38
MAX_ROWS, MAX_COLS = 8, 8
ARROW_LEN = 0.32
CURVE_HEIGHT = 150
PANEL_PAD = 14
MAZE_PANEL_GAP = 10
BATCH_SIZE = 8
BATCH_DELAY_MS = 140

# Palette — dark grey background; panels and buttons stand out
BG_WINDOW = "#1a1a1e"
BG_PANEL = "#25252a"
BG_HEADER = "#16161a"
BG_CURVE = "#1e1e22"
BORDER_PANEL = "#3d3d42"
WALL_COLOR = "#2d2d32"
START_COLOR = "#22c55e"
GOAL_COLOR = "#3b82f6"
PIT_COLOR = "#ef4444"
TEXT_TITLE = "#e4e4e7"
TEXT_MUTED = "#a1a1aa"
TEXT_HEADER = "#fafafa"
ARROW_COLOR = "#d4d4d8"
GRID_LINE = "#3f3f46"
QL_COLOR = "#60a5fa"
SARSA_COLOR = "#fbbf24"
BTN_START = "#22c55e"
BTN_PAUSE = "#f59e0b"
BTN_RESET = "#71717a"
BTN_LEARN = "#38bdf8"
DROPDOWN_BG = "#3d3d42"
DROPDOWN_FG = "#ffffff"
BTN_TEXT = "#ffffff"

# Learn more content
LEARN_ENV = """
The environment

This is a maze: a grid of cells. Some cells are walls (you can't move into them). One cell is the start (green), one is the goal (blue), and some may be pits (red).

The agent (or you, in "You play") can choose one of four actions each step: up, right, down, or left. Moving into a wall does nothing (you stay put). You get:
  • A small negative reward for each step (e.g. -1), so the agent is encouraged to reach the goal quickly.
  • A large positive reward at the goal (e.g. +10).
  • A negative reward if you step in a pit (e.g. -5).

The task is to learn a policy: which action to take in each cell so that over time you get as much total reward as possible. That usually means: reach the goal in as few steps as possible and avoid pits.
"""

LEARN_VI = """
Value Iteration (model-based)

Value Iteration assumes we know the full environment: we know where every wall, the goal, and the pit are, and what reward we get for each move. It doesn't play the game; it does math on this model.

It repeatedly updates the "value" of each cell (how good it is to be there) using the Bellman equation until the values stop changing. Then it reads off the best action from each cell. That gives the optimal policy.

So Value Iteration gives us the ideal answer—the best possible policy—against which we compare the other two algorithms. It's the benchmark.
"""

LEARN_QL = """
Q-learning (model-free, off-policy)

Q-learning does not know the maze in advance. It learns by playing the game many times. After each step, it updates a table Q(state, action) using the reward it got and the maximum value of the next state (the best it could do from there).

Because it uses "the best next action" in its update (even if it didn't take that action), it is "off-policy": it learns the value of the optimal policy while actually behaving with exploration (e.g. sometimes random moves). Over time it usually converges to the same optimal policy as Value Iteration.
"""

LEARN_SARSA = """
SARSA (model-free, on-policy)

SARSA also learns by playing the game. The difference is in the update: it uses the actual next action it took (including if that was a random exploration move), not the best possible next action.

So it is "on-policy": it learns the value of the policy it is actually following. When we use random exploration (e.g. ε-greedy), that policy is risky near pits—so SARSA learns that being near a pit is bad and often finds a safer path that stays away from the pit. You may see a different (sometimes longer but safer) path than Q-learning.
"""

LEARN_ARROWS = """
What the arrows mean

On the Value Iteration, Q-learning, and SARSA mazes, each cell may show an arrow pointing up, down, left, or right.

These arrows are the learned policy: they show which action that algorithm would choose if the agent were in that cell. In other words:
  • Arrow up    = the algorithm would move up from this cell
  • Arrow right = move right
  • Arrow down  = move down
  • Arrow left  = move left

So you can "read" the path the agent would take: start at the green cell and follow the arrows. They should lead toward the goal (blue). Cells without arrows are walls, the goal, or the pit—there the agent doesn't need to choose a move (the episode ends at the goal or pit).

The color of empty cells (the gradient from blue-ish to yellow/amber) shows the learned value of that cell: how good the algorithm thinks it is to be there. Brighter/warmer = higher value (closer to the goal in terms of expected reward).
"""


def _value_to_hex(v: float, vmin: float, vmax: float) -> str:
    if vmin >= vmax:
        return "#3f3f46"
    t = max(0.0, min(1.0, (v - vmin) / (vmax - vmin)))
    # Dark-theme gradient: slate -> blue -> amber
    r = int(51 + (251 - 51) * t)
    g = int(65 + (191 - 65) * t)
    b = int(85 + (36 - 85) * t)
    return "#%02x%02x%02x" % (r, g, b)


def _get_cell(grid, r: int, c: int):
    return grid[r][c] if isinstance(grid, list) else grid[r, c]


def _draw_maze_canvas(
    canvas,
    grid,
    policy: Optional[Dict[Tuple[int, int], int]],
    value_grid,
    n_rows: int,
    n_cols: int,
    agent_pos: Optional[Tuple[int, int]] = None,
    draw_arrows: bool = True,
) -> None:
    """Draw maze: cells (value-colored or static), optional policy arrows, optional agent."""
    canvas.delete("all")
    w = n_cols * CELL_SIZE
    h = n_rows * CELL_SIZE

    vmin, vmax = 0, 1
    if value_grid is not None and (policy or not draw_arrows):
        vals = []
        for r in range(n_rows):
            for c in range(n_cols):
                v = _get_cell(value_grid, r, c)
                if not math.isnan(v):
                    vals.append(v)
        if vals:
            vmin, vmax = min(vals), max(vals)

    for r in range(n_rows):
        for c in range(n_cols):
            x0, y0 = c * CELL_SIZE, r * CELL_SIZE
            cell = _get_cell(grid, r, c)
            if cell == WALL:
                color = WALL_COLOR
            elif cell == START:
                color = START_COLOR
            elif cell == GOAL:
                color = GOAL_COLOR
            elif cell == PIT:
                color = PIT_COLOR
            else:
                if value_grid is not None:
                    v = _get_cell(value_grid, r, c)
                    color = _value_to_hex(v, vmin, vmax) if not math.isnan(v) else "#36363b"
                else:
                    color = "#36363b"
            canvas.create_rectangle(
                x0, y0, x0 + CELL_SIZE, y0 + CELL_SIZE,
                fill=color, outline=BORDER_PANEL, width=1
            )
            if agent_pos == (r, c):
                margin = 4
                canvas.create_oval(x0 + margin, y0 + margin, x0 + CELL_SIZE - margin, y0 + CELL_SIZE - margin,
                                  outline="#fafafa", width=2, fill="")

    if draw_arrows and policy:
        for (r, c), a in policy.items():
            if _get_cell(grid, r, c) in (WALL, GOAL, PIT):
                continue
            dr, dc = ACTION_DELTAS[a]
            cx = c * CELL_SIZE + CELL_SIZE / 2
            cy = r * CELL_SIZE + CELL_SIZE / 2
            dx = dc * CELL_SIZE * ARROW_LEN
            dy = dr * CELL_SIZE * ARROW_LEN
            ex, ey = cx + dx, cy + dy
            canvas.create_line(cx, cy, ex, ey, fill=ARROW_COLOR, width=2, arrow="last", arrowshape=(6, 9, 3))


def _draw_curve_with_ticks(
    canvas,
    y_values_ql: List[float],
    y_values_sarsa: List[float],
    width: int,
    height: int,
    y_label: str,
    x_label: str,
    title: str,
) -> None:
    """Draw one graph with numeric axis ticks. X = episode index, Y = given values."""
    canvas.delete("all")
    n = max(len(y_values_ql), len(y_values_sarsa), 1)
    if n == 0:
        return
    all_y = y_values_ql + y_values_sarsa
    if not all_y:
        canvas.create_text(width // 2, height // 2 - 10, text="Run Start to see data", font=("Helvetica", 11), fill=TEXT_MUTED)
        canvas.create_text(width // 2, height // 2 + 14, text=title, font=("Helvetica", 11, "bold"), fill=TEXT_TITLE)
        return
    ymin = min(all_y)
    ymax = max(all_y)
    if ymax <= ymin:
        ymax = ymin + 1
    pad_left = 72
    pad_right = 32
    pad_top = 40
    pad_bottom = 36
    w = width - pad_left - pad_right
    h = height - pad_top - pad_bottom

    def x(i):
        return pad_left + (i / max(n - 1, 1)) * w
    def y(val):
        return pad_top + (1 - (val - ymin) / (ymax - ymin)) * h

    # Grid (5 horizontal, 6 vertical)
    for i in range(5):
        yy = pad_top + (i / 4) * h
        canvas.create_line(pad_left, yy, width - pad_right, yy, fill=GRID_LINE, width=1)
    for i in range(6):
        xx = pad_left + (i / 5) * w
        canvas.create_line(xx, pad_top, xx, height - pad_bottom, fill=GRID_LINE, width=1)

    # Y-axis: 3 tick labels (min, mid, max) to avoid overlap; plenty of left margin
    y_tick_indices = [0, 2, 4]
    for i in y_tick_indices:
        val = ymin + (ymax - ymin) * (i / 4)
        yy = pad_top + (1 - i / 4) * h
        label = str(int(val)) if abs(val) >= 10 or val == int(val) else str(round(val, 1))
        canvas.create_text(pad_left - 14, yy, text=label, font=("Helvetica", 11), fill=TEXT_MUTED, anchor="e")
    canvas.create_text(14, pad_top + h / 2, text=y_label, font=("Helvetica", 12), fill=TEXT_MUTED, angle=90)
    # X-axis tick labels
    for i in range(5):
        ep = int((n - 1) * (i / 4)) if n > 1 else 0
        xx = pad_left + (i / 4) * w
        canvas.create_text(xx, height - 14, text=str(ep), font=("Helvetica", 11), fill=TEXT_MUTED, anchor="n")
    canvas.create_text(pad_left + w / 2, height - 8, text=x_label, font=("Helvetica", 12), fill=TEXT_MUTED)
    canvas.create_text(pad_left + w / 2, 18, text=title, font=("Helvetica", 12, "bold"), fill=TEXT_TITLE)

    pts_ql = [(x(i), y(v)) for i, v in enumerate(y_values_ql)]
    pts_sarsa = [(x(i), y(v)) for i, v in enumerate(y_values_sarsa)]
    for i in range(len(pts_ql) - 1):
        canvas.create_line(pts_ql[i][0], pts_ql[i][1], pts_ql[i + 1][0], pts_ql[i + 1][1], fill=QL_COLOR, width=2)
    for i in range(len(pts_sarsa) - 1):
        canvas.create_line(pts_sarsa[i][0], pts_sarsa[i][1], pts_sarsa[i + 1][0], pts_sarsa[i + 1][1], fill=SARSA_COLOR, width=2)
    leg_x = width - pad_right - 128
    leg_y = pad_top - 24
    canvas.create_rectangle(leg_x, leg_y, leg_x + 14, leg_y + 10, fill=QL_COLOR, outline="")
    canvas.create_text(leg_x + 22, leg_y + 5, text="Q-learning", font=("Helvetica", 11), fill=TEXT_TITLE, anchor="w")
    canvas.create_rectangle(leg_x + 90, leg_y, leg_x + 104, leg_y + 10, fill=SARSA_COLOR, outline="")
    canvas.create_text(leg_x + 112, leg_y + 5, text="SARSA", font=("Helvetica", 11), fill=TEXT_TITLE, anchor="w")


def _show_popup(parent, title: str, body: str) -> None:
    win = tk.Toplevel(parent)
    win.title(title)
    win.configure(bg=BG_PANEL)
    win.geometry("420x320")
    win.resizable(True, True)
    f = tk.Frame(win, bg=BG_PANEL, padx=12, pady=12)
    f.pack(fill=tk.BOTH, expand=True)
    tk.Label(f, text=title, font=("Helvetica", 12, "bold"), fg=TEXT_TITLE, bg=BG_PANEL).pack(anchor="w")
    text = tk.Text(f, wrap=tk.WORD, font=("Helvetica", 10), fg=TEXT_TITLE, bg=BG_PANEL, padx=4, pady=4,
                   height=14, relief=tk.FLAT, insertbackground=TEXT_TITLE)
    text.pack(fill=tk.BOTH, expand=True)
    text.insert(tk.END, body.strip())
    text.config(state=tk.DISABLED)
    tk.Button(f, text="Close", command=win.destroy, font=("Helvetica", 10), bg=BORDER_PANEL, fg=TEXT_TITLE).pack(pady=(8, 0))


class Dashboard:
    """
    Full simulation UI: intro, maze selector, Start/Pause, Learn more,
    You play panel, three algorithm panels, learning curve.
    """

    def __init__(self, maze_variants: list, maze_names: List[str]):
        self.maze_variants = maze_variants
        self.maze_names = maze_names
        self._maze_index = 0
        self._env: Optional[MazeEnv] = None
        self._env_human: Optional[MazeEnv] = None
        self._n_rows = self._n_cols = 0
        self.rewards_ql: List[float] = []
        self.rewards_sarsa: List[float] = []
        self.steps_ql: List[int] = []
        self.steps_sarsa: List[int] = []
        self._vi_V: Dict = {}
        self._vi_policy: Dict = {}
        self._ql_V: Dict = {}
        self._ql_policy: Dict = {}
        self._sarsa_V: Dict = {}
        self._sarsa_policy: Dict = {}
        self._started = False
        self._paused = False
        self._episode_count = 0
        self._total_episodes = 500
        self._root = None
        self._canvases: List = []
        self._human_canvas = None
        self._reward_canvas = None
        self._steps_canvas = None
        self._score_label = None
        self._status_label = None
        self._built = False

    def _current_grid(self):
        return self.maze_variants[self._maze_index]

    def _make_env(self, grid=None):
        if grid is None:
            grid = self._current_grid()
        return MazeEnv(grid=grid)

    def _sync_env(self):
        grid = self._current_grid()
        self._env = self._make_env(grid)
        self._env_human = self._make_env(grid)
        self._n_rows, self._n_cols = self._env.n_rows, self._env.n_cols
        self._env_human.reset()
        self._env_human._human_total = 0
        if self._built and self._score_label:
            self._score_label.config(text="Score: 0")
            self._status_label.config(text="Reach the goal!")

    def _clear_algo_state(self):
        """Clear all algorithm results and re-enable Start."""
        self._vi_V = {}
        self._vi_policy = {}
        self._ql_V = {}
        self._ql_policy = {}
        self._sarsa_V = {}
        self._sarsa_policy = {}
        self.rewards_ql = []
        self.rewards_sarsa = []
        self.steps_ql = []
        self.steps_sarsa = []
        self._started = False
        self._paused = False
        self._episode_count = 0
        self._start_btn.config(state=tk.NORMAL)
        self._pause_btn.config(state=tk.DISABLED, text="Pause")

    def _resize_canvases(self):
        """Size maze canvases to current maze dimensions."""
        if not self._built:
            return
        w = self._n_cols * CELL_SIZE + 2
        h = self._n_rows * CELL_SIZE + 4
        self._human_canvas.config(width=w, height=h)
        for c in self._canvases:
            c.config(width=w, height=h)

    def _build(self):
        self._root = tk.Tk()
        self._root.title("Reinforcement Learning — Maze Simulation")
        self._root.configure(bg=BG_WINDOW)
        self._root.minsize(760, 640)
        for col in range(4):
            self._root.columnconfigure(col, weight=1, uniform="maze")

        self._sync_env()
        grid_w = self._n_cols * CELL_SIZE + 2
        grid_h = self._n_rows * CELL_SIZE + 4

        # ----- Top bar: header strip + intro + controls -----
        header = tk.Frame(self._root, bg=BG_HEADER)
        header.grid(row=0, column=0, columnspan=4, sticky="ew", padx=0, pady=0)
        tk.Label(header, text="  Maze RL Simulation", font=("Helvetica", 12, "bold"), fg=TEXT_HEADER, bg=BG_HEADER).pack(side=tk.LEFT, pady=8)

        top = tk.Frame(self._root, bg=BG_WINDOW)
        top.grid(row=1, column=0, columnspan=4, sticky="ew", padx=PANEL_PAD, pady=(PANEL_PAD, 6))

        intro = tk.Label(
            top, text="Reach the goal (blue), avoid pits (red). Try \"You play\" with arrow keys, then Start to run the algorithms.",
            font=("Helvetica", 10), fg=TEXT_MUTED, bg=BG_WINDOW, wraplength=400
        )
        intro.pack(side=tk.LEFT, anchor="w")

        right = tk.Frame(top, bg=BG_WINDOW)
        right.pack(side=tk.RIGHT)
        tk.Label(right, text="Maze:", font=("Helvetica", 10), fg=TEXT_TITLE, bg=BG_WINDOW).pack(side=tk.LEFT, padx=(0, 6))
        self._maze_var = tk.StringVar(value=self.maze_names[0])
        maze_menu = tk.OptionMenu(right, self._maze_var, *self.maze_names, command=self._on_maze_change)
        maze_menu.config(font=("Helvetica", 10), bg=DROPDOWN_BG, fg=BTN_TEXT, activebackground=DROPDOWN_BG,
                        activeforeground=BTN_TEXT, highlightthickness=0)
        maze_menu["menu"].config(bg=DROPDOWN_BG, fg=BTN_TEXT, selectcolor=BORDER_PANEL)
        maze_menu.pack(side=tk.LEFT, padx=(0, 10))
        self._start_btn = tk.Button(right, text="Start", command=self._on_start, font=("Helvetica", 10, "bold"),
                                    bg=BTN_START, fg=BTN_TEXT, activeforeground=BTN_TEXT, activebackground=BTN_START,
                                    relief=tk.FLAT, padx=14, pady=5, cursor="hand2")
        self._start_btn.pack(side=tk.LEFT, padx=3)
        self._pause_btn = tk.Button(right, text="Pause", command=self._on_pause, font=("Helvetica", 10),
                                    state=tk.DISABLED, bg=BTN_PAUSE, fg=BTN_TEXT, activeforeground=BTN_TEXT, activebackground=BTN_PAUSE,
                                    relief=tk.FLAT, padx=12, pady=5, cursor="hand2")
        self._pause_btn.pack(side=tk.LEFT, padx=3)
        tk.Button(right, text="Reset algorithms", command=self._on_reset_algos, font=("Helvetica", 10),
                  bg=BTN_RESET, fg=BTN_TEXT, activeforeground=BTN_TEXT, activebackground=BTN_RESET,
                  relief=tk.FLAT, padx=12, pady=5, cursor="hand2").pack(side=tk.LEFT)

        # ----- Learn more row -----
        learn_row = tk.Frame(self._root, bg=BG_WINDOW)
        learn_row.grid(row=2, column=0, columnspan=4, pady=(0, 10))
        tk.Label(learn_row, text="Learn more:", font=("Helvetica", 10), fg=TEXT_MUTED, bg=BG_WINDOW).pack(side=tk.LEFT, padx=(0, 8))
        for label, title, body in [
            ("The environment", "About the environment", LEARN_ENV),
            ("What do the arrows mean?", "What the arrows mean", LEARN_ARROWS),
            ("Value Iteration", "Value Iteration", LEARN_VI),
            ("Q-learning", "Q-learning", LEARN_QL),
            ("SARSA", "SARSA", LEARN_SARSA),
        ]:
            b = tk.Button(learn_row, text=label, font=("Helvetica", 10), fg=BTN_LEARN, bg=BG_WINDOW, relief=tk.FLAT,
                          cursor="hand2", command=lambda t=title, x=body: _show_popup(self._root, t, x))
            b.pack(side=tk.LEFT, padx=6)

        # ----- Four panels: You play, VI, Q-learning, SARSA — equal spacing -----
        self._canvases = []
        titles = ("You play (use arrow keys)", "Value Iteration", "Q-learning", "SARSA")
        for col in range(4):
            frame = tk.Frame(self._root, bg=BG_PANEL, highlightbackground=BORDER_PANEL, highlightthickness=1)
            frame.grid(row=3, column=col, padx=MAZE_PANEL_GAP, pady=(0, 8), sticky="nsew")
            tk.Label(frame, text=titles[col], font=("Helvetica", 10, "bold"), fg=TEXT_TITLE, bg=BG_PANEL).pack(pady=(10, 6))
            if col == 0:
                self._score_label = tk.Label(frame, text="Score: 0", font=("Helvetica", 9), fg=TEXT_MUTED, bg=BG_PANEL)
                self._score_label.pack()
                self._status_label = tk.Label(frame, text="Reach the goal!", font=("Helvetica", 9), fg=TEXT_TITLE, bg=BG_PANEL)
                self._status_label.pack()
            canv = tk.Canvas(frame, width=grid_w, height=grid_h, bg=BG_PANEL, highlightthickness=0)
            canv.pack(padx=1, pady=(0, 8))
            if col == 0:
                self._human_canvas = canv
                self._root.bind("<Up>", lambda e: self._human_step(0))
                self._root.bind("<Down>", lambda e: self._human_step(2))
                self._root.bind("<Left>", lambda e: self._human_step(3))
                self._root.bind("<Right>", lambda e: self._human_step(1))
                tk.Button(frame, text="Reset", command=self._human_reset, font=("Helvetica", 10), bg=BORDER_PANEL, fg=TEXT_TITLE).pack(pady=(0, 8))
            else:
                self._canvases.append(canv)

        # ----- Two graphs: Reward per episode + Steps per episode -----
        graph_w = 4 * grid_w + 3 * MAZE_PANEL_GAP + 2 * PANEL_PAD
        graph_w_half = max(graph_w // 2, 380)
        curve_frame = tk.Frame(self._root, bg=BG_PANEL, highlightbackground=BORDER_PANEL, highlightthickness=1)
        curve_frame.grid(row=4, column=0, columnspan=4, padx=PANEL_PAD, pady=(0, PANEL_PAD))
        self._reward_canvas = tk.Canvas(curve_frame, width=graph_w_half, height=CURVE_HEIGHT, bg=BG_CURVE, highlightthickness=0)
        self._reward_canvas.pack(side=tk.LEFT, padx=(2, 4), pady=2)
        self._steps_canvas = tk.Canvas(curve_frame, width=graph_w_half, height=CURVE_HEIGHT, bg=BG_CURVE, highlightthickness=0)
        self._steps_canvas.pack(side=tk.LEFT, padx=(4, 2), pady=2)
        self._built = True
        self._redraw_all()

    def _on_maze_change(self, name: str):
        idx = self.maze_names.index(name)
        if idx == self._maze_index:
            return
        self._maze_index = idx
        self._clear_algo_state()
        self._sync_env()
        self._resize_canvases()
        self._redraw_all()

    def _on_reset_algos(self):
        """Reset algorithm panels and graphs; re-enable Start."""
        self._clear_algo_state()
        self._redraw_all()

    def _human_step(self, action: int):
        if self._env_human is None:
            return
        state, reward, done, _ = self._env_human.step(action)
        # Update score display (we'd need to track total; for simplicity show last reward)
        total = getattr(self._env_human, "_human_total", 0) + reward
        self._env_human._human_total = total
        self._score_label.config(text="Score: %d" % int(total))
        if done:
            self._status_label.config(text="Goal!" if self._env_human.grid[state[0], state[1]] == GOAL else "Fell in pit!")
        self._redraw_human()

    def _human_reset(self):
        if self._env_human:
            self._env_human.reset()
            self._env_human._human_total = 0
            self._score_label.config(text="Score: 0")
            self._status_label.config(text="Reach the goal!")
            self._redraw_human()

    def _redraw_human(self):
        if not self._built or self._human_canvas is None or self._env_human is None:
            return
        grid = self._env_human.grid
        if not HAS_NUMPY:
            grid = [list(row) for row in grid]
        _draw_maze_canvas(
            self._human_canvas, grid, None, None,
            self._env_human.n_rows, self._env_human.n_cols,
            agent_pos=self._env_human.state, draw_arrows=False
        )

    def _redraw_all(self):
        if not self._built:
            return
        grid = self._env.grid
        if not HAS_NUMPY:
            grid = [list(row) for row in grid]
        n_rows, n_cols = self._n_rows, self._n_cols

        def to_2d(V):
            if HAS_NUMPY:
                g = np.full((n_rows, n_cols), np.nan)
            else:
                g = [[float("nan")] * n_cols for _ in range(n_rows)]
            for (r, c), v in V.items():
                if r < n_rows and c < n_cols:
                    g[r][c] = v
            return g

        # You play
        self._redraw_human()

        # Algo panels: show empty policy/value if not started
        vi_g = to_2d(self._vi_V) if self._vi_V else None
        ql_g = to_2d(self._ql_V) if self._ql_V else None
        sarsa_g = to_2d(self._sarsa_V) if self._sarsa_V else None
        _draw_maze_canvas(self._canvases[0], grid, self._vi_policy or None, vi_g, n_rows, n_cols)
        _draw_maze_canvas(self._canvases[1], grid, self._ql_policy or None, ql_g, n_rows, n_cols)
        _draw_maze_canvas(self._canvases[2], grid, self._sarsa_policy or None, sarsa_g, n_rows, n_cols)

        graph_w_half = max((4 * (self._n_cols * CELL_SIZE + 2) + 3 * MAZE_PANEL_GAP + 2 * PANEL_PAD) // 2, 380)
        _draw_curve_with_ticks(
            self._reward_canvas, self.rewards_ql, self.rewards_sarsa,
            graph_w_half, CURVE_HEIGHT, "Reward", "Episode", "Reward per episode"
        )
        _draw_curve_with_ticks(
            self._steps_canvas,
            [float(s) for s in self.steps_ql],
            [float(s) for s in self.steps_sarsa],
            graph_w_half, CURVE_HEIGHT, "Steps", "Episode", "Steps per episode (lower = better)"
        )
        self._root.update_idletasks()
        self._root.update()

    def _on_start(self):
        if self._started:
            return
        self._started = True
        self._paused = False
        self._start_btn.config(state=tk.DISABLED)
        self._pause_btn.config(state=tk.NORMAL)
        self._episode_count = 0
        self.rewards_ql = []
        self.rewards_sarsa = []
        self.steps_ql = []
        self.steps_sarsa = []
        # Run VI once
        from rl.value_iteration import ValueIteration
        vi = ValueIteration(self._env, gamma=0.99, theta=1e-6)
        vi.run()
        self._vi_V, self._vi_policy = vi.V, vi.policy
        from rl.q_learning import QLearning
        from rl.sarsa import SARSA
        self._ql = QLearning(self._env, alpha=0.1, gamma=0.99, epsilon=0.1)
        self._sarsa = SARSA(self._env, alpha=0.1, gamma=0.99, epsilon=0.1)
        self._redraw_all()
        self._run_batch()

    def _on_pause(self):
        self._paused = not self._paused
        self._pause_btn.config(text="Resume" if self._paused else "Pause")

    def _run_batch(self):
        if not self._started or self._paused or self._episode_count >= self._total_episodes:
            if self._episode_count >= self._total_episodes:
                self._pause_btn.config(state=tk.DISABLED)
            return
        batch = BATCH_SIZE
        for _ in range(batch):
            if self._episode_count >= self._total_episodes:
                break
            _, actions_ql, rq = self._ql.run_episode()
            _, actions_sarsa, rs = self._sarsa.run_episode()
            self.rewards_ql.append(rq)
            self.rewards_sarsa.append(rs)
            self.steps_ql.append(len(actions_ql))
            self.steps_sarsa.append(len(actions_sarsa))
            self._episode_count += 1
        self._ql_V = self._ql.get_V()
        self._ql_policy = self._ql.get_policy()
        self._sarsa_V = self._sarsa.get_V()
        self._sarsa_policy = self._sarsa.get_policy()
        self._redraw_all()
        self._root.after(BATCH_DELAY_MS, self._run_batch)

    def update(
        self,
        vi_V: Dict,
        vi_policy: Dict,
        ql_V: Dict,
        ql_policy: Dict,
        sarsa_V: Dict,
        sarsa_policy: Dict,
    ):
        self._vi_V, self._vi_policy = vi_V, vi_policy
        self._ql_V, self._ql_policy = ql_V, ql_policy
        self._sarsa_V, self._sarsa_policy = sarsa_V, sarsa_policy
        self._redraw_all()

    def set_reward_history(self, rewards_ql: List[float], rewards_sarsa: List[float]):
        self.rewards_ql = list(rewards_ql)
        self.rewards_sarsa = list(rewards_sarsa)

    def show(self):
        if not self._built:
            self._build()
        if self._root is not None:
            self._root.mainloop()

    def close(self):
        if self._root is not None:
            try:
                self._root.quit()
                self._root.destroy()
            except Exception:
                pass
