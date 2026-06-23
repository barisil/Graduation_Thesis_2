"""
Train a single algo/seed combination.

Usage:
    python src/train.py --algo dqn --seed 0 --config configs/dqn_config.yaml
    python src/train.py --algo ppo --seed 0 --config configs/ppo_config.yaml --total_timesteps 50000
"""

import argparse
import os
import sys
import time
import yaml
import csv

import gymnasium as gym
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

# Resolve project root regardless of cwd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils import set_seed, get_run_dirs
from src.double_dqn import DoubleDQN


ALGOS = {"dqn": DQN, "ddqn": DoubleDQN, "ppo": PPO}


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(algo_cls, config: dict, env, log_dir: str):
    exclude = {"algo", "total_timesteps", "policy", "eval_freq", "n_eval_episodes"}
    kwargs = {k: v for k, v in config.items() if k not in exclude}
    return algo_cls("MlpPolicy", env, verbose=1, tensorboard_log=log_dir, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", required=True, choices=["dqn", "ddqn", "ppo"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", required=True)
    parser.add_argument("--total_timesteps", type=int, default=None,
                        help="Override total_timesteps from config (e.g. for smoke test)")
    args = parser.parse_args()

    config = load_config(args.config)
    total_timesteps = args.total_timesteps or config["total_timesteps"]

    set_seed(args.seed)
    dirs = get_run_dirs(ROOT, args.algo, args.seed)
    log_dir = dirs["log_dir"]
    model_dir = dirs["model_dir"]

    # Training env
    def make_train_env():
        env = gym.make("LunarLander-v3")
        env = Monitor(env, filename=os.path.join(log_dir, "monitor"))
        env.reset(seed=args.seed)
        return env

    # Eval env (separate, no monitor file — EvalCallback uses its own)
    def make_eval_env():
        env = gym.make("LunarLander-v3")
        env = Monitor(env)
        env.reset(seed=args.seed + 1000)
        return env

    train_env = DummyVecEnv([make_train_env])
    eval_env = DummyVecEnv([make_eval_env])

    algo_cls = ALGOS[args.algo]
    model = build_model(algo_cls, config, train_env, log_dir)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=model_dir,
        log_path=log_dir,
        eval_freq=config.get("eval_freq", 10000),
        n_eval_episodes=config.get("n_eval_episodes", 10),
        deterministic=True,
        render=False,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path=model_dir,
        name_prefix="checkpoint",
    )

    print(f"\n{'='*50}")
    print(f"Training {args.algo.upper()} | seed={args.seed} | timesteps={total_timesteps:,}")
    print(f"Log dir : {log_dir}")
    print(f"Model dir: {model_dir}")
    print(f"{'='*50}\n")

    t0 = time.time()
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        reset_num_timesteps=True,
        tb_log_name=f"seed_{args.seed}",
    )
    wall_clock = time.time() - t0

    final_path = os.path.join(model_dir, "final_model")
    model.save(final_path)
    print(f"\nFinal model saved → {final_path}.zip")
    print(f"Wall-clock time: {wall_clock:.1f}s ({wall_clock/60:.1f} min)")

    # Append timing to a summary CSV
    summary_path = os.path.join(ROOT, "results", "tables", "training_times.csv")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    write_header = not os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["algo", "seed", "total_timesteps", "wall_clock_s"])
        writer.writerow([args.algo, args.seed, total_timesteps, f"{wall_clock:.1f}"])

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
