"""
Experiment 1: Numerical validation of the short-maturity ATM implied-volatility
skew limit under local volatility.

Theorem (paper): lim_{h↓0} S_h = (1/2) s v_s(s, t)

Grid:
  - times t ∈ {0, 0.25, 0.50}
  - spots s ∈ {exp(-0.25), 1, exp(0.25)}
  - maturity gaps h ∈ {2^-4, …, 2^-10}
  - models M0, M1, M2, M3
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Allow running as a script from any directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import ALL_MODELS, LocalVolModel
from src.pde_solver import PDEConfig, compute_raw_quantities
from src.bs_utils import compute_X, compute_Y, compute_skew, compute_ssr, phi
from src.diagnostics import (
    analytic_targets, compute_diagnostics_row, extrapolate_intercept,
    exp1_success_check, PHI0,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------ #
# Experiment grid                                                      #
# ------------------------------------------------------------------ #

T_0 = 1.0
TIMES = [0.0, 0.25, 0.50]
SPOTS = [np.exp(-0.25), 1.0, np.exp(0.25)]
H_GRID = np.array([2.0 ** (-k) for k in range(4, 11)])  # 2^-4 … 2^-10

PDE_CONFIG = PDEConfig()   # n_x=6000 digital grid, n_x_put=64, n_tau_put=1


# ------------------------------------------------------------------ #
# Full experiment run                                                  #
# ------------------------------------------------------------------ #

def run_experiment1() -> pd.DataFrame:
    """
    Run the full Experiment 1 grid.

    Returns
    -------
    DataFrame with one row per (model, t, s, h), containing raw quantities,
    transformed quantities, normalised asymptotics, and analytic targets.
    """
    all_dfs = []
    combos = list(itertools.product(ALL_MODELS, TIMES, SPOTS))
    n_total = len(combos)

    print(f"\n{'='*70}")
    print("Experiment 1: ATM Short-Maturity Skew Limit Validation")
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

def summarise_exp1(df: pd.DataFrame) -> pd.DataFrame:
    """Compute pointwise success metrics for Experiment 1."""
    records = []
    for (model_name, t, s), group in df.groupby(["model", "t", "s"], sort=False):
        result = exp1_success_check(group)
        records.append(result)
    return pd.DataFrame(records)


# ------------------------------------------------------------------ #
# Plotting                                                             #
# ------------------------------------------------------------------ #

def plot_skew_convergence(df: pd.DataFrame) -> None:
    """Plot S_h vs. √h for each (model, t, s), with analytic target."""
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
                S_vals = grp["S_h"].values
                target = grp["skew_target"].iloc[0]

                ax.plot(np.sqrt(h_vals), S_vals, "o-", label="$S_h$", markersize=4)
                ax.axhline(target, color="red", linestyle="--", linewidth=1.5,
                           label=f"target={target:.4f}")
                ax.set_title(f"t={t:.2f}, s={s:.3f}", fontsize=9)
                ax.set_xlabel("$\\sqrt{h}$", fontsize=8)
                ax.set_ylabel("$S_h$", fontsize=8)
                ax.legend(fontsize=7)
                ax.grid(True, alpha=0.3)

        fig.suptitle(f"Model {model_name}: ATM Skew $S_h$ vs $\\sqrt{{h}}$", fontsize=12)
        plt.tight_layout()
        fname = RESULTS_DIR / f"exp1_skew_conv_{model_name}.png"
        fig.savefig(fname, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {fname.name}")


def plot_intermediate_asymptotics(df: pd.DataFrame) -> None:
    """Plot normalised asymptotic ratios vs √h for each model, one representative point."""
    for model_name in df["model"].unique():
        sub = df[(df["model"] == model_name) & (np.isclose(df["s"], 1.0)) & (df["t"] == 0.0)]
        if sub.empty:
            continue

        h_vals = sub["h"].values
        sqrt_h = np.sqrt(h_vals)

        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        axes = axes.flatten()

        metrics = [
            ("d_norm", "d_norm_target", "$(d_h - \\frac{1}{2})/\\sqrt{h}$"),
            ("d_tilde_norm", "d_tilde_norm_target", "$(\\tilde{d}_h - \\frac{1}{2})/\\sqrt{h}$"),
            ("p_norm", "p_norm_target", "$p_h/(\\varphi(0)\\sqrt{h})$"),
            ("w_sqrt_norm", "w_sqrt_norm_target", "$\\sqrt{w_h}/\\sqrt{h}$"),
            ("Y_norm", "Y_norm_target", "$Y_h/\\sqrt{h}$"),
            ("X_norm", "X_norm_target", "$X_h/\\sqrt{h}$"),
        ]

        for ax, (col, tgt_col, label) in zip(axes, metrics):
            vals = sub[col].values
            tgt = sub[tgt_col].iloc[0]
            ax.plot(sqrt_h, vals, "o-", markersize=4, label="computed")
            ax.axhline(tgt, color="red", linestyle="--", linewidth=1.5,
                       label=f"target={tgt:.4f}")
            ax.set_xlabel("$\\sqrt{h}$", fontsize=9)
            ax.set_title(label, fontsize=9)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

        fig.suptitle(f"Model {model_name}: Intermediate Asymptotics (s=1, t=0)", fontsize=12)
        plt.tight_layout()
        fname = RESULTS_DIR / f"exp1_asymptotics_{model_name}.png"
        fig.savefig(fname, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {fname.name}")


# ------------------------------------------------------------------ #
# Save tables                                                          #
# ------------------------------------------------------------------ #

def save_tables(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Save full results and summary tables as CSV."""
    df.to_csv(RESULTS_DIR / "exp1_full_results.csv", index=False, float_format="%.8e")
    summary.to_csv(RESULTS_DIR / "exp1_summary.csv", index=False, float_format="%.8e")
    print(f"  Saved: exp1_full_results.csv, exp1_summary.csv")


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #

def main() -> None:
    df = run_experiment1()

    print("\n--- Computing success summary ---")
    summary = summarise_exp1(df)

    print("\n--- Plotting convergence ---")
    plot_skew_convergence(df)
    plot_intermediate_asymptotics(df)

    print("\n--- Saving tables ---")
    save_tables(df, summary)

    # Print summary table
    print("\n=== Experiment 1 Success Summary ===")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(summary[["model", "t", "s", "skew_target", "intercept",
                   "intercept_error", "resolution_err", "success"]].to_string(index=False))

    n_ok = summary["success"].sum()
    n_total = len(summary)
    print(f"\nOverall: {n_ok}/{n_total} points PASSED")

    return df, summary


if __name__ == "__main__":
    main()
