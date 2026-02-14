# Maze Reinforcement Learning

A small maze game with a **dashboard** that compares three classic RL algorithms so you can see how they behave differently.

## Structure

- **`game/`** – Maze environment (grid, walls, start, goal, pit). Defines states, actions, rewards, and `step`/`reset` for the agent.
- **`rl/`** – Algorithms:
  - **Value Iteration** – Model-based; assumes full knowledge of the maze; computes optimal value function and policy.
  - **Q-learning** – Model-free, off-policy; learns from experience using the *best* next action.
  - **SARSA** – Model-free, on-policy; learns from the *actual* next action (e.g. with ε-greedy), often more cautious near the pit.
- **`dashboard/`** – Tkinter UI (Python stdlib, no extra install): maze with policy arrows, value-colored cells, and learning curves (reward per episode for Q-learning and SARSA).

## Setup

Only **numpy** is required (no matplotlib). Tkinter is part of Python.

```bash
cd /path/to/reinforcementlearning
pip install -r requirements.txt
```

If you see `SSL: CERTIFICATE_VERIFY_FAILED` when installing, Python may not see your system certificates. On macOS, run **Install Certificates.command** from your Python 3 folder, or install the `certifi` package and point `SSL_CERT_FILE` to it.

## Run

```bash
python main.py
```

- Value Iteration runs once at startup.
- Q-learning and SARSA each run 500 episodes; the dashboard updates every 10 episodes.
- Compare the three columns: policy arrows and value heatmaps. Bottom row shows how Q-learning and SARSA improve over time.

## Concepts you’ll see

- **Value function** – How good each cell is (heatmap).
- **Policy** – Which way the agent would go from each cell (arrows).
- **Q-learning vs SARSA** – Same maze, same ε-greedy; Q-learning tends toward the optimal (short) path; SARSA can learn a safer path that avoids the pit because it values the exploratory behavior.
