"""
Counterfactual early-stopping analysis for the value-based methods (DQN, DDQN).

Premise
-------
Section 5.4 shows that policy collapse is heralded by an inflation of the network's
own value estimate  V_est(s) = max_a Q(s, a)  over a fixed reference state set, and
that this signal is available *online* during training without any evaluation rollout.
This script turns that descriptive observation into a prescriptive rule:

    EARLY-STOP RULE:  deploy the last 100k checkpoint *before* the mean estimated
                      value first exceeds a fixed threshold tau; if the threshold is
                      never crossed, deploy the final model unchanged.

Because tau is fixed a-priori from the value signal alone (not tuned on test return),
the rule cannot leak information from the held-out evaluation episodes.  We sweep
tau in {150, 200, 300, 500} to show the conclusion is not an artefact of one choice.

For every (algo, seed) the rule selects one checkpoint, which is then evaluated with
the SAME 100-deterministic-episode protocol used everywhere else in the thesis
(env reset seed = 42 + episode_index, deterministic policy).  The early-stopped
return is compared against:
    * naive-final  : the final model deployed as-is   (results/tables/final_model_performance.csv)
    * best-ckpt    : EvalCallback best model (oracle-ish, needs eval-based selection)
                                                       (results/tables/final_performance.csv)

A key output is the SPECIFICITY check: seeds that never collapse (their value
estimate stays bounded) must NOT be triggered, so the rule deploys their final model
and leaves their score untouched.

Usage:
    python src/early_stopping_analysis.py
    python src/early_stopping_analysis.py --n_episodes 100 --thresholds 150 200 300 500
"""

import argparse
import csv
import os
import sys

import numpy as np
import gymnasium as gym

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stable_baselines3 import DQN
from src.double_dqn import DoubleDQN
from src.plot_qvalue_collapse import (
    build_reference_states,
    collect_q_curves,
    SEEDS,
    CHECKPOINTS,
)

ALGOS = {"dqn": DQN, "ddqn": DoubleDQN}
TABLE_DIR = os.path.join(ROOT, "results", "tables")
# the thesis baseline tables (best-checkpoint and naive-final) live in the
# project-root results/tables, one level above the rl_comparison package
BASELINE_DIR = os.path.join(os.path.dirname(ROOT), "results", "tables")
ENV_ID = "LunarLander-v3"
DEVICE = "cpu"


# ── evaluation (mirrors src/evaluate.py exactly) ──────────────────────────────
def evaluate_model(model, n_episodes: int, base_seed: int = 42):
    env = gym.make(ENV_ID)
    rewards = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=base_seed + ep)
        done = False
        ep_reward = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
    env.close()
    rewards = np.array(rewards)
    return float(rewards.mean()), float(rewards.std()), float((rewards >= 200).mean() * 100)


# ── checkpoint selection by the early-stop rule ───────────────────────────────
def deployed_index(q_row: np.ndarray, tau: float) -> int:
    """Index into CHECKPOINTS of the checkpoint the rule would deploy.

    Returns the last checkpoint *before* the first crossing of tau.  If tau is never
    crossed, returns the final checkpoint (deploy final model unchanged).
    """
    crossings = np.where(q_row > tau)[0]
    if len(crossings) == 0:
        return len(CHECKPOINTS) - 1            # never triggers -> keep final model
    first = int(crossings[0])
    return max(first - 1, 0)                    # last healthy checkpoint


# ── small CSV readers for the comparison baselines ────────────────────────────
def read_per_seed_csv(path: str) -> dict:
    """{(algo, seed_int): mean_reward} from a *_performance.csv file."""
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            seed_int = int(row["seed"].split("_")[-1])
            out[(row["algo"], seed_int)] = float(row["mean_reward"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_episodes", type=int, default=100)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[150, 200, 300, 500])
    ap.add_argument("--primary_tau", type=float, default=200.0)
    args = ap.parse_args()

    best = read_per_seed_csv(os.path.join(BASELINE_DIR, "final_performance.csv"))
    naive = read_per_seed_csv(os.path.join(BASELINE_DIR, "final_model_performance.csv"))

    print("Building fixed reference state set ...")
    states = build_reference_states()
    print(f"  {len(states)} reference states\n")
    print("Computing per-seed estimated max-Q per checkpoint:")
    q_curves = collect_q_curves(states)         # {algo: (n_seeds, n_checkpoints)}

    # cache 100-episode evaluations by (algo, seed, step) so a checkpoint reused
    # across thresholds is only evaluated once
    eval_cache = {}

    def eval_checkpoint(algo, seed, step):
        key = (algo, seed, step)
        if key not in eval_cache:
            path = os.path.join(ROOT, "models", algo, f"seed_{seed}",
                                f"checkpoint_{step}_steps.zip")
            model = ALGOS[algo].load(path, device=DEVICE)
            eval_cache[key] = evaluate_model(model, args.n_episodes)
        return eval_cache[key]

    sweep_rows = []      # aggregate per (algo, tau)
    perseed_rows = []    # per (algo, seed) at primary tau

    for algo in ALGOS:
        q = q_curves[algo]
        for tau in args.thresholds:
            es_means = []
            triggered = 0
            collapsed_after = 0
            for i, seed in enumerate(SEEDS):
                j = deployed_index(q[i], tau)
                step = CHECKPOINTS[j]
                fired = (q[i] > tau).any()
                mean_r, std_r, succ = eval_checkpoint(algo, seed, step)
                es_means.append(mean_r)
                triggered += int(fired)
                collapsed_after += int(mean_r < 0)

                if tau == args.primary_tau:
                    perseed_rows.append({
                        "algo": algo, "seed": seed,
                        "triggered": int(fired),
                        "deploy_step": step,
                        "es_mean": round(mean_r, 2), "es_std": round(std_r, 2),
                        "es_success": round(succ, 1),
                        "naive_final": round(naive[(algo, seed)], 2),
                        "best_ckpt": round(best[(algo, seed)], 2),
                    })

            es_arr = np.array(es_means)
            naive_arr = np.array([naive[(algo, s)] for s in SEEDS])
            best_arr = np.array([best[(algo, s)] for s in SEEDS])
            sweep_rows.append({
                "algo": algo, "tau": tau,
                "es_mean": round(es_arr.mean(), 2), "es_std": round(es_arr.std(), 2),
                "naive_mean": round(naive_arr.mean(), 2),
                "best_mean": round(best_arr.mean(), 2),
                "triggered_seeds": triggered,
                "collapsed_naive": int((naive_arr < 0).sum()),
                "collapsed_after_es": collapsed_after,
            })

    # ── write tables ──────────────────────────────────────────────────────────
    os.makedirs(TABLE_DIR, exist_ok=True)
    sweep_path = os.path.join(TABLE_DIR, "early_stopping_sweep.csv")
    with open(sweep_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader(); w.writerows(sweep_rows)

    perseed_path = os.path.join(TABLE_DIR, "early_stopping_per_seed.csv")
    with open(perseed_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(perseed_rows[0].keys()))
        w.writeheader(); w.writerows(perseed_rows)

    # ── console summary ───────────────────────────────────────────────────────
    print("\n=== Threshold sweep (mean reward over 5 seeds) ===")
    print(f"{'algo':5s} {'tau':>5s} {'naive':>9s} {'early-stop':>12s} "
          f"{'best':>9s} {'trig':>5s} {'collapse n->es':>15s}")
    for r in sweep_rows:
        print(f"{r['algo']:5s} {r['tau']:5.0f} {r['naive_mean']:9.1f} "
              f"{r['es_mean']:8.1f}±{r['es_std']:<3.0f} {r['best_mean']:9.1f} "
              f"{r['triggered_seeds']:5d} {r['collapsed_naive']:6d} -> {r['collapsed_after_es']:<3d}")

    print(f"\n=== Per-seed detail at tau = {args.primary_tau:.0f} ===")
    print(f"{'algo':5s} {'seed':>4s} {'trig':>4s} {'deploy':>9s} "
          f"{'es_mean':>8s} {'naive':>9s} {'best':>9s}")
    for r in perseed_rows:
        print(f"{r['algo']:5s} {r['seed']:4d} {r['triggered']:4d} {r['deploy_step']:9d} "
              f"{r['es_mean']:8.1f} {r['naive_final']:9.1f} {r['best_ckpt']:9.1f}")

    print(f"\nSaved -> {sweep_path}")
    print(f"Saved -> {perseed_path}")


if __name__ == "__main__":
    main()
