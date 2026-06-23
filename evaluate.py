"""
Evaluate a trained model over n deterministic episodes.

Usage:
    python src/evaluate.py --algo dqn --model_path models/dqn/seed_0/best_model.zip --n_episodes 100
    python src/evaluate.py --algo ppo --model_path models/ppo/seed_0/best_model.zip --n_episodes 100 --record_video
"""

import argparse
import os
import sys
import csv
import numpy as np

import gymnasium as gym
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.double_dqn import DoubleDQN

ALGOS = {"dqn": DQN, "ddqn": DoubleDQN, "ppo": PPO}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", required=True, choices=["dqn", "ddqn", "ppo"])
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--n_episodes", type=int, default=100)
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_csv", default=None,
                        help="Override output CSV path (default: results/tables/final_performance.csv)")
    args = parser.parse_args()

    algo_cls = ALGOS[args.algo]
    model = algo_cls.load(args.model_path)

    video_dir = os.path.join(ROOT, "results", "videos")
    os.makedirs(video_dir, exist_ok=True)

    if args.record_video:
        env = gym.make("LunarLander-v3", render_mode="rgb_array")
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=video_dir,
            name_prefix=f"{args.algo}_eval",
            episode_trigger=lambda _: True,
        )
    else:
        env = gym.make("LunarLander-v3")

    env = Monitor(env)

    rewards = []
    for ep in range(args.n_episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        ep_reward = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
        if (ep + 1) % 10 == 0:
            print(f"  Episode {ep+1}/{args.n_episodes} | reward={ep_reward:.1f}")

    env.close()

    rewards = np.array(rewards)
    mean_r = rewards.mean()
    std_r = rewards.std()
    success = (rewards >= 200).mean() * 100

    print(f"\n{'='*40}")
    print(f"Algorithm : {args.algo.upper()}")
    print(f"Model     : {args.model_path}")
    print(f"Episodes  : {args.n_episodes}")
    print(f"Mean ± Std: {mean_r:.1f} ± {std_r:.1f}")
    print(f"Success   : {success:.1f}% (reward ≥ 200)")
    print(f"{'='*40}\n")

    # Save results
    out_path = args.output_csv or os.path.join(ROOT, "results", "tables", "final_performance.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    write_header = not os.path.exists(out_path)
    seed_str = os.path.basename(os.path.dirname(args.model_path))  # e.g. seed_0
    with open(out_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["algo", "seed", "mean_reward", "std_reward", "success_rate_pct"])
        writer.writerow([args.algo, seed_str, f"{mean_r:.2f}", f"{std_r:.2f}", f"{success:.1f}"])

    print(f"Results appended → {out_path}")


if __name__ == "__main__":
    main()
