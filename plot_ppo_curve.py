"""
PPO checkpoint learning curve — 100-episode evaluation at each checkpoint.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV  = os.path.join(ROOT, "results", "tables", "ppo_checkpoint_curve.csv")
OUT  = os.path.join(ROOT, "results", "plots")
os.makedirs(OUT, exist_ok=True)

STEPS   = [100_000, 200_000, 300_000, 400_000, 500_000,
           600_000, 700_000, 800_000, 900_000, 1_000_000]
SEEDS   = ["seed_0", "seed_1", "seed_2", "seed_3", "seed_4"]
COLORS  = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

df = pd.read_csv(CSV)

# Her seed için 10 satır (sıralı checkpoint)
rewards = {}
for seed in SEEDS:
    sub = df[df["seed"] == seed]["mean_reward"].values
    rewards[seed] = sub  # zaten 100k→1M sırasında kaydedildi

# ── Figure ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("PPO: Checkpoint Learning Curve (100-episode evaluation per checkpoint)",
             fontsize=13, fontweight="bold")

# Sol: per-seed çizgiler
ax = axes[0]
for i, seed in enumerate(SEEDS):
    ax.plot(STEPS, rewards[seed], marker="o", markersize=4,
            color=COLORS[i], linewidth=1.6, label=f"seed {i}", alpha=0.85)

ax.axhline(200, color="green", linestyle="--", linewidth=1.2, label="Solved (200)")
ax.set_xlabel("Training Timesteps")
ax.set_ylabel("Mean Reward (100 episodes)")
ax.set_title("Per-seed Checkpoint Curves")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_xticks(STEPS)
ax.set_xticklabels([f"{s//1000}k" for s in STEPS], rotation=45)

# Sağ: mean ± std
mat  = np.array([rewards[s] for s in SEEDS])
mean = mat.mean(axis=0)
std  = mat.std(axis=0)

ax2 = axes[1]
ax2.plot(STEPS, mean, color="#1f77b4", linewidth=2, marker="o",
         markersize=5, label="Mean (5 seeds)")
ax2.fill_between(STEPS, mean - std, mean + std,
                 color="#1f77b4", alpha=0.2, label="±1 std")
ax2.axhline(200, color="green", linestyle="--", linewidth=1.2, label="Solved (200)")
ax2.set_xlabel("Training Timesteps")
ax2.set_ylabel("Mean Reward (100 episodes)")
ax2.set_title("Mean ± Std across 5 Seeds")
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)
ax2.set_xticks(STEPS)
ax2.set_xticklabels([f"{s//1000}k" for s in STEPS], rotation=45)

plt.tight_layout()
for ext in ("png", "pdf"):
    path = os.path.join(OUT, f"ppo_checkpoint_curve.{ext}")
    fig.savefig(path, dpi=150)
    print(f"Saved → {path}")
plt.close(fig)

# ── Özet tablo ──────────────────────────────────────────────────────────────
print("\nMean reward per checkpoint (averaged over 5 seeds):")
print(f"{'Steps':>10}  {'Mean':>8}  {'Std':>8}")
for i, s in enumerate(STEPS):
    print(f"{s:>10,}  {mean[i]:>8.2f}  {std[i]:>8.2f}")
