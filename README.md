# Counterfactual Credit Assignment in Reinforcement Learning

**TL;DR:** I changed a standard reinforcement-learning algorithm, SARSA(λ), so that it also learns from the action it *almost* took, not just the one it took. The idea comes from counterfactual thinking, a well-studied topic in human psychology. I tested the implementation over 50 random seeds in a 108-cell maze with two goals. The "counterfactual" version learned value estimates **~19% closer to the true optimum** (RMSE 19.7 vs. 24.3, better in 92% of seeds). It also reached the higher-reward goal more often (88% vs. 77% of episodes). It held up across 24 of 27 hyperparameter settings. It also has a clear failure mode: it becomes unstable when the counterfactual weight is pushed past 1 (tested at 1.5 and 2), or when the learning rate and trace decay are both high.

Final project for *Computational Cognitive Modeling* (NYU DS-GA 1016).

---
## The Problem

In reinforcement learning, an agent learns by trial and error. It tries an action, sees what happens, and updates how good it thinks that action was. This is slow: the agent only learns about actions it actually tries, so a large environment needs many episodes before every option has been explored.

People don't learn only from what they did. They also think "what if I'd done the other thing?" This project tests whether a simple version of that counterfactual reasoning speeds up learning in an artificial agent.

## Approach

**SARSA(λ)** is a well-known RL algorithm. Each step, it computes a *TD error*: how much better or worse things went than expected. It uses an *eligibility trace* to spread that update back over recently taken actions, so a reward at the goal also credits the moves that led there.

**Proposed update:** on every step, the agent also places a smaller trace (weight `CF_WEIGHT = 0.8`, vs. 1.0 for the real action) on its **second-best action** in that state. That runner-up action then shares in the update as if it had partly been taken. In effect, each step also updates the option the agent nearly picked.

It's a small change to the algorithm (see `SARSA_CF_traces` in [`counterfactual_project.ipynb`](counterfactual_project.ipynb)):

```python
second_best = sorted(q_values.items(), key=lambda kv: kv[1], reverse=True)[1][0]
trace_table[state][second_best] += cf_weight
```

## The environment

A 12×9 grid maze, built in [`gridworld.py`](gridworld.py):

- **Walls** block movement.
- **Two goals**: a large reward (+50) tucked behind walls, and a smaller one (+10) that's closer to the start cell (8 steps vs. 14). This makes it a test of whether the agent finds the *better* goal, not just *a* goal.
- **Walking off the edge** costs −1 and sends the agent back to the start.
- Each episode starts in a random cell and ends at a goal or after 100 steps.

## How I measured it

To measure how much each agent had really learned, and not just how lucky it got, I solved the maze exactly with **value iteration**. That gives the true optimal values, Q\*. I then tracked how far each agent's learned values were from Q\* (RMSE) after every episode.

### First experiment: one seed

I first ran both versions with **one random seed and the same hyperparameters** (α=0.3, γ=0.95, λ=0.7, ε=0.2 decaying, 10,000 episodes). They differ only in the counterfactual trace.

| Metric | Standard SARSA(λ) | Counterfactual SARSA(λ) |
|---|---|---|
| Mean steps per episode (last 500) ↓ | 77.0 | **11.8** |
| Episode where the policy stopped changing ↓ | 9,646 | **5,755** |
| Final mean \|Q − Q\*\| ↓ | 28.6 | **14.6** |
| Final RMSE vs. Q\* ↓ | 30.2 | **19.2** |

![Learning curves: max change in Q per episode (left) and RMSE vs. optimal Q* (right)](images/cf_vs_no_cf.png)

*Right panel:* the counterfactual agent's error drops sharply within the first ~1,000 episodes. The standard agent's error stays almost flat. 

*Left panel:* the counterfactual agent's value updates settle down sooner.

### Robustness study: 1,710 runs

I moved the experiment into a script ([`cf_sarsa.py`](cf_sarsa.py)), checked that it reproduces the notebook's numbers above exactly, and asked three questions:

1. **Does the gain hold across seeds?** 50 seeds per algorithm, compared seed by seed.
2. **Is it the *second-best* action that matters, or just the extra update?** I added a **control** that gives the same extra trace to a *random* action instead.
3. **Does it depend on one lucky hyperparameter setting?** I swept `CF_WEIGHT` from 0 to 2, and ran a 3×3×3 grid over α, λ and ε (20 seeds each).

**Result 1: the gain is real but smaller than the single run suggested.** Over 50 seeds the counterfactual agent ends with lower error than standard SARSA(λ) in 92% of seeds (p < 0.001), and reaches the +50 goal more often. The single-seed run had overstated the effect, mainly on episode length: across seeds, the difference in steps per episode is not statistically significant.

| 50 seeds, mean [95% CI] | Standard | Counterfactual | Random control |
|---|---|---|---|
| Final RMSE vs. Q\* ↓ | 24.3 [23.6, 25.0] | **19.7** [18.9, 20.7] | 21.0 [20.1, 22.1] |
| Episodes reaching the +50 goal ↑ | 77% [70, 84] | **88%** [81, 94] | 79% [71, 86] |
| Reward per episode ↑ | 38.6 [35.0, 41.9] | **43.5** [40.1, 46.2] | 39.4 [35.6, 42.8] |
| Steps per episode ↓ | 21.7 [16.6, 27.3] | 17.3 [12.9, 22.8] | 21.8 [16.6, 27.6] |

*All metrics are averaged over the last 500 episodes, except final RMSE. Full tables, including paired tests, are in [`results/summary.md`](results/summary.md).*

![RMSE vs Q* over training, mean of 50 seeds with 95% confidence bands](images/robust_rmse_curves.png)

![Final RMSE and steps per episode for every seed](images/robust_per_seed.png)

The per-seed plot shows why one seed can mislead. Every algorithm has a few runs that get stuck (the high cluster of dots). The counterfactual version mainly reduces how often that happens.

**Result 2: about 70% of the gain comes from the extra update itself; the second-best choice adds the rest.** The random-action control closes most of the gap (RMSE 21.0). The second-best rule is still better than random: mean |Q − Q\*| is 2.3 lower (95% CI [0.7, 3.9]), and it is better in 86% of seeds. It is also the only variant that clearly raises how often the agent reaches the better goal. So "think about what you almost did" does help beyond adding noise, but the effect is modest.

**Result 3: it holds across hyperparameters, with a clear failure mode.** The counterfactual version lowered error in **24 of 27** settings (95% CI excludes zero in 23). It **broke down** in all three settings that combine a high learning rate (α=0.5) with a long trace (λ=0.9), and at `CF_WEIGHT` of 1.5 and 2. In those runs the learned values are pushed far below anything achievable: as low as −31, when every true value in this maze is at least +10. The agent then wanders until it times out. Giving the untaken action as much credit as the real one or more, on top of already-large updates, makes learning unstable.

![RMSE reduction from the counterfactual trace across 27 hyperparameter settings](images/robust_grid.png)

![Effect of CF_WEIGHT on error and episode length](images/robust_cf_weight.png)

One more honest caveat: the counterfactual agent's values are closer to Q\* on average, but its greedy action matches the optimal one in slightly *fewer* states (65% vs. 68%). It improves the values that matter for reaching the big goal, not every state's ranking.

## Limitations and next steps

- **It's a heuristic, and it can be unstable.** The runner-up action gets the same TD error as the action actually taken, even though its real outcome was never observed. Keeping `CF_WEIGHT` at 1 or below and avoiding a high α with a high λ keeps it stable here. A principled version would scale the counterfactual update by how confident the agent is that the two actions are similar.
- **One environment.** Neighbouring actions in a maze tend to have similar values, which is likely why borrowing credit works. Next steps: test on other mazes and tasks where that isn't true, and compare against other ways of speeding up learning, such as Dyna-style planning.
- **No agent gets close to Q\*.** Exploration (ε) decays to almost zero within ~1,000 episodes, so rarely visited states never get accurate values. All comparisons are relative; a slower decay would be a fairer test of final accuracy.

## What this project shows

- Implementing RL algorithms from scratch (SARSA, SARSA(λ) with eligibility traces, value iteration). No RL libraries.
- Designing a fair controlled comparison and an evaluation metric based on the exact optimum rather than only on reward.
- Stress-testing my own result: multi-seed paired statistics, an ablation control and hyperparameter sweeps. These corrected an overstated first finding and found where the method breaks.
- Turning a cognitive-science idea (counterfactual reasoning) into a concrete, testable change to an algorithm.

## Repo Guide

| File | What it is |
|---|---|
| [`counterfactual_project.ipynb`](counterfactual_project.ipynb) | **Main notebook.** Environment setup, both algorithms, the Q\* baseline, the experiment and the results. |
| [`gridworld.py`](gridworld.py) | Gridworld environment: states, walls, transitions and display helpers. Adapted from course materials. |
| [`cf_sarsa.py`](cf_sarsa.py) | Fast, faithful port of the notebook's experiment (reproduces its numbers exactly), plus the random-action control. |
| [`run_robustness.py`](run_robustness.py) | Runs the robustness study (1,710 training runs) and saves `results/runs.csv`. |
| [`analyze_robustness.py`](analyze_robustness.py) | Statistics (bootstrap CIs, Wilcoxon tests) and figures; writes [`results/summary.md`](results/summary.md). |
| `results/` | Raw per-run results and the summary tables. |
| `images/` | Figures used in this README. |

## Running it

```bash
pip install numpy pandas matplotlib scipy tabulate ipython jupyter
```

```bash
jupyter notebook counterfactual_project.ipynb
```

Run all cells. The main experiment runs 10,000 episodes for each algorithm.

To reproduce the robustness study (uses all CPU cores; each run takes about a second):

```bash
python run_robustness.py
```

```bash
python analyze_robustness.py
```
