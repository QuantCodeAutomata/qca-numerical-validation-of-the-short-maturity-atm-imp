"""
Experiment 2: Numerical validation of the short-maturity skew stickiness ratio
(SSR) limit under local volatility.

Theorem (paper): lim_{h↓0} R_h = X_h / Y_h = 2

Grid: same as Experiment 1 — models M0-M3, t in {0, 0.25, 0.5},
      s in {exp(-0.25), 1, exp(0.25)}, h in {2^-4, …, 2^-10}.
"""

from __future__ import annotations

import sys
from pathlib import Path
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import ALL_MODELS
from src.pde_solver import PDEConfig
from src.diagnostics import (
    analytic_targets, compute_diagnostics_row, extrapolate_intercept,
    exp2_success_check, PHI0,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------ #
# Experiment grid (identical to Exp 1)                                 #
# ------------------------------------------------------------------ #

T_0 = 1.0
TIMES = [0.0, 0.25, 0.50]
SPOTS = [np.exp(-0.25), 1.0, np.exp(0.25)]
H_GRID = np.array([2.0 ** (-k) for k in range(4, 11)])

PDE_CONFIG = PDEConfig()   # n_x=6000 digital grid, n_x_put=64, n_tau_put=1


# ------------------------------------------------------------------ #
# Full experiment run                                                  #
# ------------------------------------------------------------------ #

def run_experiment2() -> pd.DataFrame:
    """
    Run the full Experiment 2 grid.

    Returns
    -------
    DataFrame with one row per (model, t, s, h).
    """
    all_dfs = []
    combos = list(itertools.product(ALL_MODELS, TIMES, SPOTS))
    n_total = len(combos)

    print(f"\n{'='*70}")
    print("Experiment 2: Short-Maturity SSR Limit Validation")
    print(f"{'='*70}")
    print(f"Models: {[m.name for m in ALL_MODELS]}")
    print(f"Times:  {TIMES}")
    print(f"Spots:  {[f'{s:.4f}' for s in SPOTS]}")
    print(f"H-grid: {list(H_GRID)}")
    print(f"Total (model,t,s) combinations: {n_total}\n")

    for idx, (model, t, s) in enumerate(combos):
        targets = analytic_targets(model, s, t)
        print(
            f"[{idx+1:3d}/{n_total}] model={model.name}, t={t:.2f}, "
            f"s={s:.4f}, skew_target={targets['skew_target']:.6f}"
        )
        df_row = compute_diagnostics_row(model, t, s, H_GRID, PDE_CONFIG)
        all_dfs.append(df_row)

    df_full = pd.concat(all_dfs, ignore_index=True)
    return df_full


# ------------------------------------------------------------------ #
# Success summary                                                      #
# ------------------------------------------------------------------ #

def summarise_exp2(df: pd.DataFrame) -> pd.DataFrame:
    """Compute pointwise SSR success metrics."""
    records = []
    for (model_name, t, s), group in df.groupby(["model", "t", "s"], sort=False):
        result = exp2_success_check(group)
        records.append(result)
    return pd.DataFrame(records)


# ------------------------------------------------------------------ #
# Plotting                                                             #
# ------------------------------------------------------------------ #

def plot_ssr_convergence(df: pd.DataFrame) -> None:
    """Plot R_h vs √h for each (model, t, s), with target=2 reference line."""
    models = df["model"].unique()
    spots = sorted(df["s"].unique())
    times = sorted(df["t"].unique())

    for model_name in models:
        fig, axes = plt.subplots(
            len(times), len(spots), figsize=(4 * len(spots), 3.5 * len(times)),
            sharex=True, sharey=False
        )
        if len(times) == 1:
            axes = axes[np.newaxis, :]
        if len(spots) == 1:
            axes = axes[:, np.newaxis]

        sub = df[df["model"] == model_name]

        for row_i, t in enumerate(times):
            for col_j, s in enumerate(spots):
                ax = axes[row_i, col_j]
                grp = sub[(sub["t"] == t) & (np.isclose(sub["s"], s))]
                if grp.empty:
                    continue

                h_vals = grp["h"].values
                R_vals = grp["R_h"].values

                valid = np.isfinite(R_vals)
                if valid.any():
                    ax.plot(np.sqrt(h_vals[valid]), R_vals[valid], "o-",
                            label="$R_h$", markersize=4)
                ax.axhline(2.0, color="red", linestyle="--", linewidth=1.5,
                           label="target=2")
                ax.set_title(f"t={t:.2f}, s={s:.3f}", fontsize=9)
                ax.set_xlabel("$\\sqrt{h}$", fontsize=8)
                ax.set_ylabel("$R_h = X_h/Y_h$", fontsize=8)
                ax.legend(fontsize=7)
                ax.grid(True, alpha=0.3)

        fig.suptitle(f"Model {model_name}: SSR $R_h = X_h/Y_h$ vs $\\sqrt{{h}}$", fontsize=12)
        plt.tight_layout()
        fname = RESULTS_DIR / f"exp2_ssr_conv_{model_name}.png"
        fig.savefig(fname, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {fname.name}")


def plot_xy_asymptotics(df: pd.DataFrame) -> None:
    """Plot X_h/√h and Y_h/√h with targets for one representative point per model."""
    for model_name in df["model"].unique():
        sub = df[(df["model"] == model_name) & (np.isclose(df["s"], 1.0)) & (df["t"] == 0.0)]
        if sub.empty:
            continue

        h_vals = sub["h"].values
        sqrt_h = np.sqrt(h_vals)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        Y_norm = sub["Y_norm"].values
        X_norm = sub["X_norm"].values
        Y_target = sub["Y_norm_target"].iloc[0]
        X_target = sub["X_norm_target"].iloc[0]

        axes[0].plot(sqrt_h, Y_norm, "o-", markersize=4, label="$Y_h/\\sqrt{h}$")
        axes[0].axhline(Y_target, color="red", linestyle="--",
                        label=f"target={Y_target:.4f}")
        axes[0].set_xlabel("$\\sqrt{h}$")
        axes[0].set_title("$Y_h / \\sqrt{h}$")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(sqrt_h, X_norm, "s-", markersize=4, color="green",
                     label="$X_h/\\sqrt{h}$")
        axes[1].axhline(X_target, color="red", linestyle="--",
                        label=f"target={X_target:.4f}")
        axes[1].set_xlabel("$\\sqrt{h}$")
        axes[1].set_title("$X_h / \\sqrt{h}$")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.3)

        fig.suptitle(f"Model {model_name}: X/Y Asymptotics (s=1, t=0)", fontsize=12)
        plt.tight_layout()
        fname = RESULTS_DIR / f"exp2_xy_asymptotics_{model_name}.png"
        fig.savefig(fname, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {fname.name}")


# ------------------------------------------------------------------ #
# Save tables                                                          #
# ------------------------------------------------------------------ #

def save_tables(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    df.to_csv(RESULTS_DIR / "exp2_full_results.csv", index=False, float_format="%.8e")
    summary.to_csv(RESULTS_DIR / "exp2_summary.csv", index=False, float_format="%.8e")
    print(f"  Saved: exp2_full_results.csv, exp2_summary.csv")


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #

def main() -> None:
    df = run_experiment2()

    print("\n--- Computing SSR success summary ---")
    summary = summarise_exp2(df)

    print("\n--- Plotting SSR convergence ---")
    plot_ssr_convergence(df)
    plot_xy_asymptotics(df)

    print("\n--- Saving tables ---")
    save_tables(df, summary)

    print("\n=== Experiment 2 SSR Success Summary ===")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(summary[["model", "t", "s", "ssr_target", "intercept",
                   "intercept_error", "n_valid", "success"]].to_string(index=False))

    n_ok = summary["success"].sum()
    n_total = len(summary)
    print(f"\nOverall: {n_ok}/{n_total} points PASSED")

    return df, summary


if __name__ == "__main__":
    main()
