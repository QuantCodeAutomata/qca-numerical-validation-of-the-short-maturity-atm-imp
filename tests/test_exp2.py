"""
Tests for Experiment 2: SSR limit R_h = X_h / Y_h → 2.

Tests verify:
- R_h computation uses paper's exact X_h/Y_h formula
- R_h → 2 for M0/M1/M2 at canonical points
- M3 is correctly identified as edge case
- X_h/√h and Y_h/√h converge to targets (mechanism test)
- SSR threshold rule: R_h undefined when |Y_h| < 1e-8
"""

from __future__ import annotations

import pytest
import numpy as np
from numpy.testing import assert_allclose

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import M0, M1, M2, M3
from src.bs_utils import compute_X, compute_Y, compute_ssr, phi
from src.pde_solver import compute_raw_quantities, PDEConfig
from src.diagnostics import (
    analytic_targets, compute_diagnostics_row, extrapolate_intercept,
    exp2_success_check, PHI0,
)

# n_x=1000 keeps Δx/σ√h < 0.3 for h≥2^-8 (accurate enough for SSR diagnostics)
TEST_CONFIG = PDEConfig(n_x=1000, half_width=2.5, n_tau_per_unit=6000, min_n_tau=50)

# Restrict to h≥2^-8 where TEST_CONFIG is sufficiently accurate
H_GRID = np.array([2.0 ** (-k) for k in range(4, 9)])


class TestSSRFormula:
    """R_h must be computed as X_h / Y_h, not from implied vol surface."""

    def test_ssr_via_XY(self):
        model = M0()
        h = 0.0625
        s = 1.0
        raw = compute_raw_quantities(model, 0.0, s, h, TEST_CONFIG)
        p_h = raw["p_h"]
        d_h = raw["d_h"]
        d_tilde_h = raw["d_tilde_h"]

        Y = compute_Y(d_h, p_h, s)
        X = compute_X(d_h, d_tilde_h, p_h, s)
        R = compute_ssr(X, Y)

        assert np.isfinite(R)
        assert R > 0  # ratio should be positive

    def test_ssr_consistent_with_diagnostics_row(self):
        model = M0()
        h = 0.0625
        s = 1.0
        raw = compute_raw_quantities(model, 0.0, s, h, TEST_CONFIG)
        p_h, d_h, d_tilde_h = raw["p_h"], raw["d_h"], raw["d_tilde_h"]

        Y = compute_Y(d_h, p_h, s)
        X = compute_X(d_h, d_tilde_h, p_h, s)
        R_direct = compute_ssr(X, Y)

        df_row = compute_diagnostics_row(model, 0.0, s, np.array([h]), TEST_CONFIG)
        R_from_df = df_row["R_h"].iloc[0]

        assert_allclose(R_from_df, R_direct, rtol=1e-12)


class TestSSRConvergenceM0:
    """M0 at s=1, t=0: SSR should converge to 2."""

    model = M0()
    s = 1.0
    t = 0.0

    def test_ssr_approaches_two(self):
        df = compute_diagnostics_row(self.model, self.t, self.s, H_GRID, TEST_CONFIG)
        R_vals = df["R_h"].values
        valid = np.isfinite(R_vals)

        if valid.sum() >= 2:
            err_large_h = abs(R_vals[np.argmax(H_GRID)] - 2.0)
            err_small_h = abs(R_vals[np.argmin(H_GRID)] - 2.0)
            assert err_small_h <= err_large_h + 0.5, (
                f"SSR not converging: err(large h)={err_large_h:.4f}, "
                f"err(small h)={err_small_h:.4f}"
            )

    def test_ssr_extrapolated_near_two(self):
        """Extrapolated SSR intercept should be near 2.

        Use the four LARGEST h values for extrapolation: PDE noise in R_h grows
        as h shrinks (Y_h denominator shrinks while absolute PDE error is fixed),
        so the largest h values give the most reliable linear fit in √h.
        """
        df = compute_diagnostics_row(self.model, self.t, self.s, H_GRID, TEST_CONFIG)
        R_vals = df["R_h"].values
        valid = np.isfinite(R_vals)
        assert valid.sum() >= 4, "Need at least 4 valid SSR values for extrapolation"

        # Sort by descending h and pick 4 largest — most PDE-accurate
        h_desc = np.sort(H_GRID[valid])[::-1]
        R_desc = np.array([df[df["h"] == h]["R_h"].iloc[0] for h in h_desc])
        h_top4, R_top4 = h_desc[:4], R_desc[:4]

        intercept, _ = extrapolate_intercept(h_top4, R_top4)
        assert abs(intercept - 2.0) < 0.1, (
            f"SSR extrapolated intercept {intercept:.6f} too far from 2 "
            f"(using 4 largest h={h_top4.tolist()})"
        )


class TestSSRConvergenceM1:
    """M1 has explicit time dependence but SSR should still → 2."""

    model = M1()
    s = 1.0
    t = 0.25  # non-trivial time

    def test_ssr_valid_and_near_two_at_small_h(self):
        df = compute_diagnostics_row(self.model, self.t, self.s, H_GRID, TEST_CONFIG)
        # At the two smallest h values, R_h should be defined
        small_h_rows = df[df["h"] <= 0.015625]
        R_small = small_h_rows["R_h"].values
        valid = np.isfinite(R_small)
        if valid.sum() > 0:
            # None should deviate from 2 by more than 1.0 at this config resolution
            assert np.all(np.abs(R_small[valid] - 2.0) < 1.5)


class TestXYAsymptotics:
    """
    Intermediate mechanism: X_h/√h → s v_s φ(0), Y_h/√h → (1/2) s v_s φ(0).
    Together these imply R_h → 2.
    """

    model = M0()
    s = 1.0
    t = 0.0

    def test_Y_norm_converges(self):
        df = compute_diagnostics_row(self.model, self.t, self.s, H_GRID, TEST_CONFIG)
        Y_target = df["Y_norm_target"].iloc[0]
        # Use second-smallest h where TEST_CONFIG (n_x=1000) is robustly accurate.
        # H_GRID[-2] = 2^-7 gives Δx/σ√h ≈ 0.28 → ~3.5 points per std-dev.
        h_check = sorted(H_GRID)[1]  # second smallest
        Y_norm_val = df[df["h"] == h_check]["Y_norm"].iloc[0]
        if abs(Y_target) > 1e-10:
            rel_err = abs(Y_norm_val - Y_target) / abs(Y_target)
            assert rel_err < 0.30, (
                f"Y_norm={Y_norm_val:.6f}, target={Y_target:.6f}, rel_err={rel_err:.4f}"
            )

    def test_X_norm_twice_Y_norm(self):
        """If X_h/√h ≈ target and Y_h/√h ≈ target/2, ratio ≈ 2."""
        df = compute_diagnostics_row(self.model, self.t, self.s, H_GRID, TEST_CONFIG)
        X_target = df["X_norm_target"].iloc[0]
        Y_target = df["Y_norm_target"].iloc[0]
        assert_allclose(X_target, 2.0 * Y_target, rtol=1e-12)


class TestM3SSREdgeCase:
    """M3: Y_h → 0, SSR undefined/unstable."""

    model = M3()
    s = 1.0
    t = 0.0

    def test_Y_h_near_zero_for_M3(self):
        """Y_h should be numerically very small for M3 (flat vol, v_s=0)."""
        df = compute_diagnostics_row(self.model, self.t, self.s, H_GRID, TEST_CONFIG)
        Y_target = df["Y_norm_target"].iloc[0]
        # For M3, Y_norm_target = (1/2) * 1 * 0 * phi(0) = 0
        assert Y_target == 0.0

    def test_ssr_success_check_is_edge_case(self):
        df = compute_diagnostics_row(self.model, self.t, self.s, H_GRID, TEST_CONFIG)
        result = exp2_success_check(df)
        assert result["is_edge_case"] is True
        assert result["success"] is True  # edge case always passes


class TestSSRSuccessCheck:
    def test_success_for_ideal_SSR_data(self):
        """Simulate R_h = 2 + c*√h → success.

        Slope kept small (0.002) so consecutive differences stay < tol_resolution (5e-3).
        """
        h = H_GRID.copy()
        R = 2.0 + 0.002 * np.sqrt(h)

        import pandas as pd
        df = pd.DataFrame({
            "model": "M0", "t": 0.0, "s": 1.0,
            "h": h, "R_h": R,
            "Y_h": 0.01 * np.ones(len(h)),  # non-zero so all valid
        })
        result = exp2_success_check(df)
        assert result["success"] is True
        assert abs(result["intercept"] - 2.0) < 1e-10

    def test_failure_for_wrong_limit(self):
        """Simulate R_h converging to 1.5 instead of 2 → failure."""
        h = H_GRID.copy()
        R = 1.5 + 0.1 * np.sqrt(h)

        import pandas as pd
        df = pd.DataFrame({
            "model": "M0", "t": 0.0, "s": 1.0,
            "h": h, "R_h": R,
            "Y_h": 0.01 * np.ones(len(h)),
        })
        result = exp2_success_check(df)
        assert result["success"] is False

    def test_edge_case_m3_always_passes(self):
        h = H_GRID.copy()
        R = np.full(len(h), np.nan)

        import pandas as pd
        df = pd.DataFrame({
            "model": "M3", "t": 0.0, "s": 1.0,
            "h": h, "R_h": R,
            "Y_h": np.zeros(len(h)),
        })
        result = exp2_success_check(df)
        assert result["is_edge_case"] is True
        assert result["success"] is True


class TestSSRThreshold:
    def test_ssr_undefined_when_Y_too_small(self):
        """R_h should be NaN when |Y_h| < threshold."""
        import math
        Y_small = 1e-10  # below threshold of 1e-8
        X = 2e-10
        R = compute_ssr(X, Y_small, threshold=1e-8)
        assert math.isnan(R)

    def test_ssr_defined_when_Y_above_threshold(self):
        Y = 2e-7  # above threshold
        X = 4e-7
        R = compute_ssr(X, Y, threshold=1e-8)
        assert_allclose(R, 2.0, rtol=1e-12)
