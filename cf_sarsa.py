"""Counterfactual SARSA(lambda) experiment (as a reusable module)

This is a faithful port of the code in counterfactual_project.ipynb. It uses
the same maze, rewards, algorithms and random-number order, so
`run_experiment(cf_mode="none")` and `run_experiment(cf_mode="second_best")`
with seed 2382397 reproduce the notebook's results exactly. The only
differences are speed (numpy arrays instead of nested dicts) and extra
metrics recorded for the robustness study in run_robustness.py.

Three ways of handling the counterfactual trace (`cf_mode`):
  "none"         standard SARSA(lambda)
  "second_best"  the project's method: add `cf_weight` to the trace of the
                 action with the second-highest Q-value in the current state
  "random"       control: add `cf_weight` to the trace of a uniformly random
                 action instead. It adds the same amount of extra trace, but
                 the choice ignores what the agent has learned.
"""

import random

import numpy as np

from gridworld import GridWorld

ACTIONS = ["up", "right", "down", "left"]  # same order as the notebook's dicts

GRIDMAP = [
    ['o', 'x', 'o', 'o', 'o', 'o', 'o', 'x', 'o'],
    ['o', 'x', 'g', 'o', 'o', 'x', 'o', 'x', 'o'],
    ['o', 'x', 'x', 'o', 'x', 'x', 'o', 'x', 'o'],
    ['o', 'o', 'o', 'o', 'o', 'x', 'o', 'o', 'o'],
    ['o', 'x', 'x', 'o', 'o', 'x', 'x', 'o', 'o'],
    ['o', 'o', 'o', 'o', 'o', 'o', 'o', 'o', 'x'],
    ['o', 'o', 'o', 'o', 'o', 'o', 'o', 'x', 'o'],
    ['x', 'x', 'o', 'o', 'x', 'x', 'x', 'x', 'g'],
    ['o', 'x', 'o', 'o', 'o', 'x', 'o', 'x', 'o'],
    ['o', 'x', 'o', 'x', 'x', 'x', 'o', 'o', 'o'],
    ['o', 'o', 'o', 'o', 'o', 'x', 'x', 'o', 'o'],
    ['o', 'o', 'o', 'o', 's', 'o', 'o', 'o', 'x'],
]
GOAL_STATES = [11, 71]  # 11 = big goal (+50), 71 = small goal (+10)

DEFAULTS = dict(alpha=0.3, gamma=0.95, epsilon=0.2, lam=0.7, cf_weight=0.8,
                episodes=10000, max_depth=100)


class Env:
    """Maze, rewards, transition table and the exact optimal Q* for one gamma."""

    def __init__(self, gamma=DEFAULTS["gamma"]):
        g = GridWorld(GRIDMAP)
        self.g = g
        self.nrows, self.ncols = g.nrows, g.ncols
        self.valid_states = list(g.valid_states.keys())

        # Rewards, identical to the notebook's setup cell.
        rewards = {}
        for s in g.transitions:
            for a, s2 in g.transitions[s].items():
                rewards[(s, a, s2)] = 0.0
        rewards[(62, 'down', 71)] = 10
        rewards[(80, 'up', 71)] = 10
        rewards[(12, 'left', 11)] = 50
        rewards[(2, 'down', 11)] = 50
        start = g.start_state_idx  # 103: walking off the edge sends you here
        for i in [0, 2, 3, 4, 5, 6, 8]:
            rewards[(i, 'up', start)] = -1
        for i in [0, 9, 18, 27, 36, 45, 54, 72, 81, 90, 99]:
            rewards[(i, 'left', start)] = -1
        for i in [99, 100, 101, 102, 103, 104, 105, 106]:
            rewards[(i, 'down', start)] = -1
        for i in [8, 17, 26, 35, 44, 62, 80, 89, 98]:
            rewards[(i, 'right', start)] = -1
        self.rewards = rewards

        # next_state[s][a_idx] and reward[s][a_idx], using GridWorld's move functions
        movers = [g.up, g.right, g.down, g.left]
        n = g.nrows * g.ncols
        self.next_state = [[movers[k](s) for k in range(4)] for s in range(n)]
        self.reward = [[rewards.get((s, ACTIONS[k], self.next_state[s][k]), 0.0)
                        for k in range(4)] for s in range(n)]
        self.coord = [g.index_to_coord(s) for s in range(n)]

        self.gamma = gamma
        self.Q_star = self._value_iteration(gamma)
        # (row, col) of every valid non-goal state: where Q-error is measured
        self.eval_cells = [self.coord[s] for s in self.valid_states
                           if GRIDMAP[self.coord[s][0]][self.coord[s][1]] != 'g']
        rows, cols = zip(*self.eval_cells)
        self.eval_rows, self.eval_cols = np.array(rows), np.array(cols)
        self.Q_star_eval = self.Q_star[self.eval_rows, self.eval_cols]  # (n_eval, 4)
        # optimal action set per evaluated state, for policy agreement
        qs = self.Q_star_eval
        self.optimal_mask = np.isclose(qs, qs.max(axis=1, keepdims=True))

    def _value_iteration(self, gamma, theta=1e-12):
        g = self.g
        V = {s: 0.0 for s in self.valid_states}
        while True:
            delta = 0.0
            for s in self.valid_states:
                i, j = self.coord[s]
                if GRIDMAP[i][j] == 'g' or not g.transitions.get(s):
                    continue
                best = max(self.reward[s][k] + gamma * V.get(self.next_state[s][k], 0.0)
                           for k in range(4))
                delta = max(delta, abs(best - V[s]))
                V[s] = best
            if delta < theta:
                break
        Q = np.zeros((self.nrows, self.ncols, 4))
        for s in self.valid_states:
            i, j = self.coord[s]
            if GRIDMAP[i][j] == 'g' or not g.transitions.get(s):
                continue
            for k in range(4):
                Q[i, j, k] = self.reward[s][k] + gamma * V.get(self.next_state[s][k], 0.0)
        return Q


def epsilon_greedy(q_row, epsilon):
    """Same random draws as the notebook's epsilon_greedy; returns an action index."""
    if random.random() < epsilon:
        return random.choice(range(4))
    m = max(q_row)
    return random.choice([k for k in range(4) if q_row[k] == m])


def second_best(q_row):
    """Second-highest action; ties broken as Python's stable sort did in the notebook."""
    order = sorted(range(4), key=lambda k: q_row[k], reverse=True)
    return order[1]


def run_episode(env, Q, E, s, a, epsilon, alpha, gamma, lam, cf_mode, cf_weight,
                ctrl_rng, max_depth):
    """One episode of SARSA(lambda), updating Q in place.

    Returns (steps, total_reward, goal_reached or None).
    """
    steps, total = 0, 0.0
    decay = gamma * lam
    while s not in GOAL_STATES and steps < max_depth:
        i, j = env.coord[s]
        s2 = env.next_state[s][a]
        E[i, j, a] += 1.0
        if cf_mode == "second_best":
            E[i, j, second_best(Q[i, j].tolist())] += cf_weight
        elif cf_mode == "random":
            E[i, j, ctrl_rng.integers(4)] += cf_weight
        r = env.reward[s][a]
        i2, j2 = env.coord[s2]
        a2 = epsilon_greedy(Q[i2, j2].tolist(), epsilon)
        # The notebook compares an int to a list here, so the check is always
        # True. Q at goal cells is never updated (stays 0), so either way gives
        # the same number.
        q_next = 0.0 if s2 in GOAL_STATES else Q[i2, j2, a2]
        delta = r + gamma * q_next - Q[i, j, a]
        Q += (alpha * delta) * E
        E *= decay
        total += r
        steps += 1
        s, a = s2, a2
    return steps, total, (s if s in GOAL_STATES else None)


def run_experiment(env, seed, cf_mode="none", alpha=DEFAULTS["alpha"],
                   epsilon=DEFAULTS["epsilon"], lam=DEFAULTS["lam"],
                   cf_weight=DEFAULTS["cf_weight"], episodes=DEFAULTS["episodes"],
                   max_depth=DEFAULTS["max_depth"], stability_threshold=100):
    """One full training run. Mirrors run_experiment() in the notebook."""
    gamma = env.gamma
    random.seed(seed)
    ctrl_rng = np.random.default_rng(seed)  # only used by the "random" control
    Q = np.zeros((env.nrows, env.ncols, 4))
    # the notebook builds a random initial policy table; this consumes random
    # draws, so we make the same calls to keep the random stream identical
    for _ in range(env.nrows * env.ncols):
        random.choice(ACTIONS)

    steps_h = np.zeros(episodes, dtype=np.int16)
    reward_h = np.zeros(episodes, dtype=np.float32)
    goal_h = np.zeros(episodes, dtype=np.int8)  # 0 timeout, 1 small goal, 2 big goal
    rmse_h = np.zeros(episodes, dtype=np.float32)

    eps = epsilon
    prev_policy, stable_run, stable_at = None, 0, None
    for ep in range(episodes):
        E = np.zeros_like(Q)
        s = random.choice(env.valid_states)
        i, j = env.coord[s]
        a = epsilon_greedy(Q[i, j].tolist(), eps)
        n, tot, goal = run_episode(env, Q, E, s, a, eps, alpha, gamma, lam,
                                   cf_mode, cf_weight, ctrl_rng, max_depth)
        eps = max(eps * 0.995, 1e-4)

        # greedy policy (first max, like the notebook's max(..., key=...))
        policy = Q.argmax(axis=2)
        if prev_policy is not None:
            if np.array_equal(policy, prev_policy):
                stable_run += 1
                if stable_run >= stability_threshold and stable_at is None:
                    stable_at = ep - stability_threshold
            else:
                stable_run, stable_at = 0, None
        prev_policy = policy

        steps_h[ep] = n
        reward_h[ep] = tot
        goal_h[ep] = 0 if goal is None else (2 if goal == 11 else 1)
        err = Q[env.eval_rows, env.eval_cols] - env.Q_star_eval
        rmse_h[ep] = np.sqrt(np.mean(err ** 2))

    final_err = np.abs(Q[env.eval_rows, env.eval_cols] - env.Q_star_eval)
    greedy = Q[env.eval_rows, env.eval_cols].argmax(axis=1)
    policy_agreement = env.optimal_mask[np.arange(len(greedy)), greedy].mean()

    return {
        "steps": steps_h, "reward": reward_h, "goal": goal_h, "rmse": rmse_h,
        "final_mean_abs_err": float(final_err.mean()),
        "final_rmse": float(rmse_h[-1]),
        "policy_stable_at": stable_at,
        "policy_agreement": float(policy_agreement),
        "Q": Q,
    }
