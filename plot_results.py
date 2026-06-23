"""
Generate all comparison plots from training logs.

Usage:
    python src/plot_results.py
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOT_DIR = os.path.join(ROOT, "results", "plots")
SEEDS = [0, 1, 2, 3, 4]
ALGO_COLORS = {"dqn": "#1f77b4", "ddqn": "#2ca02c", "ppo": "#ff7f0e"}
SEED_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
SOLVE_THRESHOLD = 200


def smooth(x: np.ndarray, window: int = 100) -> np.ndarray:
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def load_monitor_data(algo: str) -> list[tuple[int, pd.DataFrame]]:
    """Returns list of (seed, df) tuples."""
    result = []
    for seed in SEEDS:
        pattern = os.path.join(ROOT, "logs", algo, f"seed_{seed}", "monitor.monitor.csv")
        files = glob.glob(pattern)
        if not files:
            continue
        df = pd.read_csv(files[0], comment="#")
        df.columns = [c.strip() for c in df.columns]
        df["cumstep"] = df["l"].cumsum()
        result.append((seed, df))
    return result


# ── Plot 1: Mean ± std learning curves ────────────────────────────────────────

def plot_learning_curves(ax: plt.Axes) -> None:
    for algo, color in ALGO_COLORS.items():
        pairs = load_monitor_data(algo)
        if not pairs:
            print(f"  No monitor data found for {algo}, skipping.")
            continue
        dfs = [df for _, df in pairs]
        # Use min endpoint so no seed produces all-NaN slices at the tail
        max_step = max(df["cumstep"].iloc[-1] for df in dfs)
        grid = np.linspace(0, max_step, 1000)
        interp_rewards = []
        for df in dfs:
            smoothed = smooth(df["r"].values, window=50)
            steps_smoothed = df["cumstep"].values[len(df) - len(smoothed):]
            interp = np.interp(grid, steps_smoothed, smoothed, left=np.nan, right=np.nan)
            interp_rewards.append(interp)
        mat = np.array(interp_rewards)
        with np.errstate(all="ignore"):
            mean = np.nanmean(mat, axis=0)
            std = np.nanstd(mat, axis=0)
        ax.plot(grid, mean, label=algo.upper(), color=color, linewidth=2)
        ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.2)

    ax.axhline(SOLVE_THRESHOLD, color="green", linestyle="--", linewidth=1.2, label="Solved (200)")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Episode Reward")
    ax.set_title("Learning Curves (mean ± 1 std, 5 seeds)")
    ax.legend()
    ax.grid(True, alpha=0.3)


# ── Plot 2: Sample efficiency ──────────────────────────────────────────────────

def plot_sample_efficiency(ax: plt.Axes) -> None:
    results = {}
    for algo in ALGO_COLORS:
        pairs = load_monitor_data(algo)
        first_solve_steps = []
        for _, df in pairs:
            above = df[df["r"] >= SOLVE_THRESHOLD]
            if not above.empty:
                first_solve_steps.append(above["cumstep"].iloc[0])
        if first_solve_steps:
            results[algo] = first_solve_steps

    if not results:
        ax.text(0.5, 0.5, "No data yet", ha="center", va="center", transform=ax.transAxes)
        return

    algos = list(results.keys())
    means = [np.mean(results[a]) for a in algos]
    stds = [np.std(results[a]) for a in algos]
    colors = [ALGO_COLORS[a] for a in algos]
    ax.bar(algos, means, yerr=stds, color=colors, capsize=6, alpha=0.85)
    ax.set_ylabel("Timesteps to first solve (reward ≥ 200)")
    ax.set_title("Sample Efficiency")
    ax.grid(True, axis="y", alpha=0.3)


# ── Plot 3: Final evaluation box plot ─────────────────────────────────────────

def plot_final_performance(ax: plt.Axes) -> None:
    csv_path = os.path.join(ROOT, "results", "tables", "final_performance.csv")
    if not os.path.exists(csv_path):
        ax.text(0.5, 0.5, "Run evaluate.py first", ha="center", va="center", transform=ax.transAxes)
        return
    df = pd.read_csv(csv_path)
    sns.boxplot(data=df, x="algo", y="mean_reward", hue="algo", palette=ALGO_COLORS, legend=False, ax=ax)
    ax.axhline(SOLVE_THRESHOLD, color="green", linestyle="--", linewidth=1.2, label="Solved (200)")
    ax.set_title("Final Evaluation Performance (100 episodes, all seeds)")
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Mean Reward")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)


# ── Plot 4: Per-seed learning curves (DQN) ────────────────────────────────────

def plot_per_seed(ax: plt.Axes, algo: str) -> None:
    pairs = load_monitor_data(algo)
    if not pairs:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return

    for i, (seed, df) in enumerate(pairs):
        smoothed = smooth(df["r"].values, window=50)
        steps = df["cumstep"].values[len(df) - len(smoothed):]
        ax.plot(steps, smoothed, label=f"seed {seed}",
                color=SEED_COLORS[i % len(SEED_COLORS)], linewidth=1.4, alpha=0.85)

    ax.axhline(SOLVE_THRESHOLD, color="green", linestyle="--", linewidth=1.2, label="Solved (200)")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Episode Reward (smoothed)")
    ax.set_title(f"{algo.upper()} — Per-seed Learning Curves")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)


# ── Plot 5: Per-seed final eval scatter ───────────────────────────────────────

def plot_per_seed_eval(ax: plt.Axes) -> None:
    csv_path = os.path.join(ROOT, "results", "tables", "final_performance.csv")
    if not os.path.exists(csv_path):
        ax.text(0.5, 0.5, "Run evaluate.py first", ha="center", va="center", transform=ax.transAxes)
        return
    df = pd.read_csv(csv_path)
    algos = [a for a in ALGO_COLORS if a in df["algo"].unique()]
    for i, algo in enumerate(algos):
        sub = df[df["algo"] == algo].reset_index(drop=True)
        x = [i + (j - len(sub) / 2) * 0.08 for j in range(len(sub))]
        ax.scatter(x, sub["mean_reward"], color=ALGO_COLORS[algo],
                   s=60, zorder=3, label=algo.upper())
        for j, row in sub.iterrows():
            seed_label = str(row["seed"]).replace("seed_", "")
            ax.annotate(f"s{seed_label}", (x[j], row["mean_reward"]),
                        textcoords="offset points", xytext=(4, 2), fontsize=7)

    ax.set_xticks(range(len(algos)))
    ax.set_xticklabels([a.upper() for a in algos])
    ax.axhline(SOLVE_THRESHOLD, color="green", linestyle="--", linewidth=1.2, label="Solved (200)")
    ax.set_ylabel("Mean Reward (100 eval episodes)")
    ax.set_title("Per-seed Final Evaluation")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)


# ── Plot 6: Best model vs Final model — DQN vs DDQN collapse karşılaştırması ──

def plot_best_vs_final(ax: plt.Axes) -> None:
    best_path = os.path.join(ROOT, "results", "tables", "final_performance.csv")
    final_path = os.path.join(ROOT, "results", "tables", "final_model_performance.csv")
    if not os.path.exists(best_path) or not os.path.exists(final_path):
        ax.text(0.5, 0.5, "Run evaluate.py for both model types first",
                ha="center", va="center", transform=ax.transAxes)
        return

    best_df = pd.read_csv(best_path)
    final_df = pd.read_csv(final_path)

    bar_width = 0.2
    algo_pairs = [("dqn", "#1f77b4", "#6baed6"), ("ddqn", "#2ca02c", "#74c476")]
    offset_map = {"dqn": -bar_width, "ddqn": bar_width}

    all_seeds = sorted(best_df["seed"].unique())
    x = np.arange(len(all_seeds))

    for algo, color_best, color_final in algo_pairs:
        sub_best = best_df[best_df["algo"] == algo].sort_values("seed").reset_index(drop=True)
        sub_final = final_df[final_df["algo"] == algo].sort_values("seed").reset_index(drop=True)
        if sub_best.empty:
            continue
        off = offset_map[algo]
        ax.bar(x + off - bar_width / 2, sub_best["mean_reward"], bar_width,
               label=f"{algo.upper()} best", color=color_best, alpha=0.9,
               yerr=sub_best["std_reward"], capsize=3)
        ax.bar(x + off + bar_width / 2, sub_final["mean_reward"], bar_width,
               label=f"{algo.upper()} final", color=color_final, alpha=0.9,
               yerr=sub_final["std_reward"], capsize=3)

    seed_labels = [str(s).replace("seed_", "") for s in all_seeds]
    ax.axhline(SOLVE_THRESHOLD, color="green", linestyle="--", linewidth=1.2, label="Solved (200)")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Seed {s}" for s in seed_labels])
    ax.set_ylabel("Mean Reward (100 episodes)")
    ax.set_title("DQN vs DDQN: Best Checkpoint vs Final Model\n(Collapse Analysis)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, axis="y", alpha=0.3)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    os.makedirs(PLOT_DIR, exist_ok=True)

    # Figure 1: Karşılaştırma (3 panel)
    fig1, axes1 = plt.subplots(1, 3, figsize=(18, 5))
    fig1.suptitle("DQN vs DDQN vs PPO on LunarLander-v3", fontsize=14, fontweight="bold")
    plot_learning_curves(axes1[0])
    plot_sample_efficiency(axes1[1])
    plot_final_performance(axes1[2])
    plt.tight_layout()
    for ext in ("png", "pdf"):
        out = os.path.join(PLOT_DIR, f"comparison.{ext}")
        fig1.savefig(out, dpi=150)
        print(f"Saved → {out}")
    plt.close(fig1)

    # Figure 2: Seed bazında (4 panel: dqn, ddqn, ppo per-seed + scatter)
    fig2, axes2 = plt.subplots(1, 4, figsize=(24, 5))
    fig2.suptitle("Per-seed Analysis — LunarLander-v3", fontsize=14, fontweight="bold")
    plot_per_seed(axes2[0], "dqn")
    plot_per_seed(axes2[1], "ddqn")
    plot_per_seed(axes2[2], "ppo")
    plot_per_seed_eval(axes2[3])
    plt.tight_layout()
    for ext in ("png", "pdf"):
        out = os.path.join(PLOT_DIR, f"per_seed.{ext}")
        fig2.savefig(out, dpi=150)
        print(f"Saved → {out}")
    plt.close(fig2)

    # Figure 3: DQN vs DDQN collapse analysis
    fig3, ax3 = plt.subplots(figsize=(12, 6))
    fig3.suptitle("DQN vs DDQN: Best Checkpoint vs Final Model (Collapse Analysis)",
                  fontsize=13, fontweight="bold")
    plot_best_vs_final(ax3)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        out = os.path.join(PLOT_DIR, f"collapse_paradox.{ext}")
        fig3.savefig(out, dpi=150)
        print(f"Saved → {out}")
    plt.close(fig3)


if __name__ == "__main__":
    main()
