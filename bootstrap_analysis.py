"""
Episode-level stratified bootstrap and probability-of-improvement analysis,
following the protocol of Agarwal et al. (2021, ``rliable'').

Because only five seeds are available, point estimates of aggregate performance
carry substantial uncertainty.  This script quantifies that uncertainty with a
two-level (stratified) bootstrap that resamples *both* sources of variance:

    1. resample the 5 seeds with replacement (between-seed variance);
    2. within each resampled seed, resample its 100 evaluation episodes with
       replacement (within-seed / episode-level variance).

The pooled resample is used to recompute three aggregate metrics --- the mean,
the median, and the interquartile mean (IQM, the mean of the central 50 % of
scores, robust to the heavy negative tail produced by collapse).  95 % confidence
intervals are the 2.5/97.5 percentiles over the bootstrap replicates.

The script also computes the probability of improvement
P(X > Y) = (1/N_x N_y) sum_{i,j} 1[ X_i > Y_j ] over seed-level mean scores ---
the normalised form of the Mann--Whitney U statistic --- with a matching
stratified-bootstrap CI.

Operates on the FINAL-model raw episode scores, the regime in which the central
statistical claims of this study reside and which the raw dump reproduces exactly.

Usage:
    python src/bootstrap_analysis.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE_DIR = os.path.join(ROOT, "results", "tables")
PLOT_DIR = os.path.join(ROOT, "results", "plots")
REPS = 50_000
CHUNK = 10_000
SEED = 0
ALGOS = ["dqn", "ddqn", "ppo"]
ALGO_LABEL = {"dqn": "DQN", "ddqn": "DDQN", "ppo": "PPO"}
ALGO_COLOR = {"dqn": "#1f77b4", "ddqn": "#2ca02c", "ppo": "#ff7f0e"}


# ── aggregate metrics (operate on last axis) ─────────────────────────────────
def m_mean(x, axis=-1):
    return np.mean(x, axis=axis)

def m_median(x, axis=-1):
    return np.median(x, axis=axis)

def m_iqm(x, axis=-1):
    x = np.sort(x, axis=axis)
    n = x.shape[axis]
    lo, hi = int(0.25 * n), int(0.75 * n)
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(lo, hi)
    return np.mean(x[tuple(sl)], axis=axis)

METRICS = {"Mean": m_mean, "Median": m_median, "IQM": m_iqm}


def two_level_bootstrap(mat, metric, reps, rng):
    """mat: (n_seeds, n_ep).  Returns (reps,) bootstrap metric replicates."""
    ns, ne = mat.shape
    out = np.empty(reps)
    done = 0
    while done < reps:
        r = min(CHUNK, reps - done)
        seed_idx = rng.integers(0, ns, size=(r, ns))           # (r, ns)
        ep_idx = rng.integers(0, ne, size=(r, ns, ne))         # (r, ns, ne)
        pooled = mat[seed_idx[:, :, None], ep_idx].reshape(r, ns * ne)
        out[done:done + r] = metric(pooled, axis=1)
        done += r
    return out


def boot_prob_improvement(matx, maty, reps, rng):
    """Stratified-bootstrap replicates of P(X > Y) over seed-level mean scores."""
    nsx, nex = matx.shape
    nsy, ney = maty.shape
    out = np.empty(reps)
    done = 0
    while done < reps:
        r = min(CHUNK, reps - done)
        sx = rng.integers(0, nsx, size=(r, nsx))
        ex = rng.integers(0, nex, size=(r, nsx, nex))
        msx = matx[sx[:, :, None], ex].mean(axis=2)            # (r, nsx)
        sy = rng.integers(0, nsy, size=(r, nsy))
        ey = rng.integers(0, ney, size=(r, nsy, ney))
        msy = maty[sy[:, :, None], ey].mean(axis=2)            # (r, nsy)
        out[done:done + r] = (msx[:, :, None] > msy[:, None, :]).mean(axis=(1, 2))
        done += r
    return out


def point_prob_improvement(matx, maty):
    mx, my = matx.mean(1), maty.mean(1)
    return np.mean(mx[:, None] > my[None, :])


def main():
    npz = np.load(os.path.join(TABLE_DIR, "raw_episode_scores.npz"))
    data = {a: npz[f"{a}_final"] for a in ALGOS}   # each (5, 100)
    rng = np.random.default_rng(SEED)

    # ── aggregate metric estimates + CIs ─────────────────────────────────────
    print(f"Two-level stratified bootstrap, {REPS} reps (final models)\n")
    rows = {}
    for a in ALGOS:
        mat = data[a]
        rows[a] = {}
        for mname, mfn in METRICS.items():
            point = float(mfn(mat.reshape(-1)))
            boot = two_level_bootstrap(mat, mfn, REPS, rng)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows[a][mname] = (point, lo, hi)
        s = "  ".join(f"{m}={rows[a][m][0]:8.1f} [{rows[a][m][1]:8.1f},{rows[a][m][2]:8.1f}]"
                      for m in METRICS)
        print(f"  {ALGO_LABEL[a]:5s} {s}")

    # ── probability of improvement ───────────────────────────────────────────
    print("\nProbability of improvement P(X > Y) [95% CI]:")
    pairs = [("ppo", "dqn"), ("ppo", "ddqn"), ("ddqn", "dqn")]
    poi = {}
    for x, y in pairs:
        p = point_prob_improvement(data[x], data[y])
        boot = boot_prob_improvement(data[x], data[y], REPS, rng)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        poi[(x, y)] = (p, lo, hi)
        print(f"  P({ALGO_LABEL[x]} > {ALGO_LABEL[y]}) = {p:.3f}  [{lo:.3f}, {hi:.3f}]")

    write_table(rows, poi, pairs)
    plot_forest(rows)


def write_table(rows, poi, pairs):
    path = os.path.join(TABLE_DIR, "bootstrap_final.csv")
    with open(path, "w") as f:
        f.write("algo,metric,point,ci_low,ci_high\n")
        for a in ALGOS:
            for m in METRICS:
                p, lo, hi = rows[a][m]
                f.write(f"{a},{m},{p:.3f},{lo:.3f},{hi:.3f}\n")
        f.write("comparison,prob_improvement,point,ci_low,ci_high\n")
        for x, y in pairs:
            p, lo, hi = poi[(x, y)]
            f.write(f"{ALGO_LABEL[x]}>{ALGO_LABEL[y]},P,{p:.3f},{lo:.3f},{hi:.3f}\n")
    print(f"\nSaved table -> {path}")


def plot_forest(rows):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, mname in zip(axes, METRICS):
        for k, a in enumerate(ALGOS):
            p, lo, hi = rows[a][mname]
            ax.errorbar(p, k, xerr=[[p - lo], [hi - p]], fmt="o", color=ALGO_COLOR[a],
                        capsize=4, ms=7, lw=2)
        ax.axvline(200, color="grey", ls="--", lw=0.8)
        ax.axvline(0, color="grey", ls=":", lw=0.8)
        ax.set_yticks(range(len(ALGOS)))
        ax.set_yticklabels([ALGO_LABEL[a] for a in ALGOS])
        ax.set_title(mname)
        ax.grid(axis="x", alpha=0.25)
        ax.set_xlabel("Final-model reward")
    axes[0].set_ylim(-0.5, len(ALGOS) - 0.5)
    fig.suptitle("Aggregate final-model performance with 95% stratified-bootstrap CIs "
                 "(5 seeds, 100 episodes each)", y=1.04)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(PLOT_DIR, f"bootstrap_final.{ext}"),
                    dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {os.path.join(PLOT_DIR, 'bootstrap_final.png')}")


if __name__ == "__main__":
    main()
