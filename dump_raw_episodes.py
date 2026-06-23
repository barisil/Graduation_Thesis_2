"""
Regenerate and persist the raw per-episode evaluation rewards.

The original evaluation pipeline (src/evaluate.py) discarded the individual
100-episode rewards and stored only their mean/std.  Episode-level uncertainty
quantification (stratified bootstrap, rliable) requires the raw scores.  Because
evaluation is fully deterministic --- each episode uses a fixed environment seed
(``env.reset(seed=42 + ep)``) and a deterministic policy --- the original raw
rewards are reproduced exactly here and saved to a single NPZ.

Output: results/tables/raw_episode_scores.npz
        keys: "{algo}_{model}"  (e.g. "dqn_final") -> array of shape (n_seeds, n_episodes)
              "seeds", "n_episodes"

Usage:
    python src/dump_raw_episodes.py
"""

import os
import sys

import numpy as np
import gymnasium as gym

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stable_baselines3 import DQN, PPO
from src.double_dqn import DoubleDQN

ALGOS = {"dqn": DQN, "ddqn": DoubleDQN, "ppo": PPO}
MODELS = {"best": "best_model.zip", "final": "final_model.zip"}
SEEDS = [0, 1, 2, 3, 4]
N_EPISODES = 100
EVAL_SEED = 42          # matches src/evaluate.py default
ENV_ID = "LunarLander-v3"


def eval_model(model, env) -> np.ndarray:
    rewards = np.empty(N_EPISODES)
    for ep in range(N_EPISODES):
        obs, _ = env.reset(seed=EVAL_SEED + ep)
        done = False
        total = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, _ = env.step(action)
            total += r
            done = terminated or truncated
        rewards[ep] = total
    return rewards


def main():
    env = gym.make(ENV_ID)
    out = {"seeds": np.array(SEEDS), "n_episodes": N_EPISODES}
    for algo, cls in ALGOS.items():
        for mkey, fname in MODELS.items():
            grid = np.full((len(SEEDS), N_EPISODES), np.nan)
            for i, seed in enumerate(SEEDS):
                path = os.path.join(ROOT, "models", algo, f"seed_{seed}", fname)
                if not os.path.exists(path):
                    print(f"  missing: {path}")
                    continue
                model = cls.load(path, device="cpu")
                grid[i] = eval_model(model, env)
            out[f"{algo}_{mkey}"] = grid
            print(f"{algo}_{mkey}: per-seed mean = "
                  + " ".join(f"{m:8.2f}" for m in np.nanmean(grid, axis=1)))
    env.close()

    out_path = os.path.join(ROOT, "results", "tables", "raw_episode_scores.npz")
    np.savez_compressed(out_path, **out)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
