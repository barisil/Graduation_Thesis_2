"""
Direct evidence for the overestimation-driven collapse mechanism.

For each value-based algorithm (DQN, DDQN) and seed, every 100k-step checkpoint
is loaded and its mean estimated state value  V_est(s) = max_a Q(s, a)  is
computed over a *fixed* held-out reference set of states.  The reference set is
shared across all checkpoints, seeds and algorithms, so the resulting curve is a
pure function of the learned Q-network.

The script produces a two-panel figure:
  (top)    mean estimated max-Q over training time (mean +/- std across seeds)
  (bottom) actual evaluation return over training time (from evaluations.npz)

The divergence between the two panels -- estimated value inflating while real
return collapses -- is the direct signature of overestimation-bias accumulation.

Usage:
    python src/plot_qvalue_collapse.py
"""

import os
import sys
import glob
import warnings

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gymnasium as gym

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stable_baselines3 import DQN
from src.double_dqn import DoubleDQN

warnings.filterwarnings("ignore")

PLOT_DIR = os.path.join(ROOT, "results", "plots")
TABLE_DIR = os.path.join(ROOT, "results", "tables")
SEEDS = [0, 1, 2, 3, 4]
CHECKPOINTS = list(range(100_000, 1_000_001, 100_000))
ALGOS = {"dqn": DQN, "ddqn": DoubleDQN}
ALGO_COLORS = {"dqn": "#1f77b4", "ddqn": "#2ca02c"}
ALGO_LABELS = {"dqn": "DQN", "ddqn": "DDQN"}
N_REF_STATES = 5000          # size of the fixed reference state set
ENV_ID = "LunarLander-v3"
DEVICE = "cpu"


def build_reference_states(n_states: int = N_REF_STATES) -> np.ndarray:
    """Collect a fixed, shared set of realistic states.

    States are gathered by rolling out competent (best_model) DQN policies across
    all seeds, mixed with a fraction of random-action transitions so that the set
    also covers off-policy / recovery regions of the state space.  The same set is
    reused for every checkpoint of every algorithm, making the estimated value a
    pure function of the network weights.
    """
    rng = np.random.default_rng(0)
    states = []
    env = gym.make(ENV_ID)
    env.action_space.seed(0)   # reproducible random-action branch

    for seed in SEEDS:
        path = os.path.join(ROOT, "models", "dqn", f"seed_{seed}", "best_model.zip")
        if not os.path.exists(path):
            continue
        model = DQN.load(path, device=DEVICE)
        for ep in range(6):
            obs, _ = env.reset(seed=1000 * seed + ep)
            done = False
            steps = 0
            while not done and steps < 1000:
                states.append(obs.astype(np.float32))
                # 85% greedy (on-policy good states), 15% random (broader coverage)
                if rng.random() < 0.15:
                    action = env.action_space.sample()
                else:
                    action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(int(action))
                done = terminated or truncated
                steps += 1
    env.close()

    states = np.asarray(states, dtype=np.float32)
    if len(states) > n_states:
        idx = rng.choice(len(states), size=n_states, replace=False)
        states = states[idx]
    return states


def mean_max_q(model, states_t: torch.Tensor) -> float:
    """Mean over reference states of  max_a Q(s, a)  for a value-based model."""
    with torch.no_grad():
        q = model.q_net(states_t)          # (N, n_actions)
        v = q.max(dim=1).values            # (N,)
    return float(v.mean().item())


def collect_q_curves(states: np.ndarray) -> dict:
    """Returns {algo: (n_seeds, n_checkpoints) array of mean estimated max-Q}."""
    states_t = torch.as_tensor(states, dtype=torch.float32, device=DEVICE)
    out = {}
    for algo, cls in ALGOS.items():
        grid = np.full((len(SEEDS), len(CHECKPOINTS)), np.nan)
        for i, seed in enumerate(SEEDS):
            for j, step in enumerate(CHECKPOINTS):
                path = os.path.join(
                    ROOT, "models", algo, f"seed_{seed}",
                    f"checkpoint_{step}_steps.zip",
                )
                if not os.path.exists(path):
                    continue
                model = cls.load(path, device=DEVICE)
                grid[i, j] = mean_max_q(model, states_t)
            print(f"  {algo} seed_{seed}: "
                  + " ".join(f"{v:7.1f}" for v in grid[i]))
        out[algo] = grid
    return out


def collect_eval_returns() -> dict:
    """Actual evaluation return at each checkpoint timestep, from evaluations.npz."""
    out = {}
    for algo in ALGOS:
        grid = np.full((len(SEEDS), len(CHECKPOINTS)), np.nan)
        for i, seed in enumerate(SEEDS):
            npz = os.path.join(ROOT, "logs", algo, f"seed_{seed}", "evaluations.npz")
            if not os.path.exists(npz):
                continue
            d = np.load(npz)
            ts = d["timesteps"]
            rew = d["results"].mean(axis=1)   # mean over eval episodes
            for j, step in enumerate(CHECKPOINTS):
                k = int(np.argmin(np.abs(ts - step)))
                if abs(int(ts[k]) - step) <= 10_000:
                    grid[i, j] = rew[k]
        out[algo] = grid
    return out


def plot(q_curves: dict, eval_curves: dict):
    x = np.array(CHECKPOINTS) / 1e6
    fig, (ax_q, ax_r) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    for algo in ALGOS:
        c = ALGO_COLORS[algo]
        lab = ALGO_LABELS[algo]

        q = q_curves[algo]
        qm, qs = np.nanmean(q, axis=0), np.nanstd(q, axis=0)
        ax_q.plot(x, qm, color=c, lw=2, marker="o", ms=4, label=lab)
        # clip lower band to a small positive floor so the log axis stays valid
        ax_q.fill_between(x, np.maximum(qm - qs, 1.0), qm + qs, color=c, alpha=0.18)

        r = eval_curves[algo]
        rm, rs = np.nanmean(r, axis=0), np.nanstd(r, axis=0)
        ax_r.plot(x, rm, color=c, lw=2, marker="o", ms=4, label=lab)
        ax_r.fill_between(x, rm - rs, rm + rs, color=c, alpha=0.18)

    ax_q.set_yscale("log")
    ax_q.set_ylabel(r"Mean estimated value  $\frac{1}{|S|}\sum_{s}\max_a Q(s,a)$")
    ax_q.set_title("Estimated state value over training "
                   f"(fixed reference set, |S| = {N_REF_STATES}, log scale)")
    ax_q.legend(frameon=False)
    ax_q.grid(alpha=0.25, which="both")

    ax_r.axhline(200, color="grey", lw=0.8, ls="--", label="solve threshold")
    ax_r.set_ylabel("Actual evaluation return")
    ax_r.set_xlabel("Training timesteps (millions)")
    ax_r.set_title("Actual evaluation return over training")
    ax_r.legend(frameon=False)
    ax_r.grid(alpha=0.25)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(PLOT_DIR, f"qvalue_collapse.{ext}"),
                    dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_table(q_curves: dict, eval_curves: dict):
    os.makedirs(TABLE_DIR, exist_ok=True)
    path = os.path.join(TABLE_DIR, "qvalue_collapse.csv")
    with open(path, "w") as f:
        f.write("algo,timestep,mean_max_q,std_max_q,mean_return,std_return\n")
        for algo in ALGOS:
            q, r = q_curves[algo], eval_curves[algo]
            qm, qs = np.nanmean(q, axis=0), np.nanstd(q, axis=0)
            rm, rs = np.nanmean(r, axis=0), np.nanstd(r, axis=0)
            for j, step in enumerate(CHECKPOINTS):
                f.write(f"{algo},{step},{qm[j]:.3f},{qs[j]:.3f},"
                        f"{rm[j]:.3f},{rs[j]:.3f}\n")
    print(f"\nSaved table -> {path}")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    print(f"Building fixed reference state set (target {N_REF_STATES} states)...")
    states = build_reference_states()
    print(f"  collected {len(states)} reference states\n")

    print("Computing mean estimated max-Q per checkpoint:")
    q_curves = collect_q_curves(states)
    eval_curves = collect_eval_returns()

    plot(q_curves, eval_curves)
    save_table(q_curves, eval_curves)

    print("\nSummary (mean over seeds):")
    for algo in ALGOS:
        qm = np.nanmean(q_curves[algo], axis=0)
        rm = np.nanmean(eval_curves[algo], axis=0)
        print(f"  {ALGO_LABELS[algo]:5s}  maxQ@100k={qm[0]:6.1f}  "
              f"maxQ@1M={qm[-1]:7.1f}  return@1M={rm[-1]:7.1f}")
    print(f"\nSaved figure -> {os.path.join(PLOT_DIR, 'qvalue_collapse.png')}")


if __name__ == "__main__":
    main()
