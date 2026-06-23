"""
Run all seed combinations sequentially (2 algos × 5 seeds = 10 runs).

Usage:
    python src/train_all.py
    python src/train_all.py --total_timesteps 50000   # smoke test all seeds
"""

import argparse
import shutil
import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [0, 1, 2, 3, 4]
ALGOS = {
    "dqn": "configs/dqn_config.yaml",
    "ddqn": "configs/ddqn_config.yaml",
    "ppo": "configs/ppo_config.yaml",
}

# Use PATH-resolved python so conda-activated env is picked up correctly.
# sys.executable can point to the macOS framework Python on some setups.
PYTHON = shutil.which("python") or sys.executable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total_timesteps", type=int, default=None)
    parser.add_argument("--algos", nargs="+", default=list(ALGOS.keys()),
                        choices=list(ALGOS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    runs = [(algo, seed) for algo in args.algos for seed in args.seeds]
    print(f"Queued {len(runs)} runs: {runs}\n")
    print(f"Using Python: {PYTHON}\n")

    for i, (algo, seed) in enumerate(runs, 1):
        config = os.path.join(ROOT, ALGOS[algo])
        cmd = [
            PYTHON, os.path.join(ROOT, "src", "train.py"),
            "--algo", algo,
            "--seed", str(seed),
            "--config", config,
        ]
        if args.total_timesteps:
            cmd += ["--total_timesteps", str(args.total_timesteps)]

        print(f"\n[{i}/{len(runs)}] {' '.join(cmd)}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"ERROR: run {algo}/seed_{seed} failed (exit {result.returncode})")
            sys.exit(result.returncode)

    print("\nAll runs complete.")


if __name__ == "__main__":
    main()
