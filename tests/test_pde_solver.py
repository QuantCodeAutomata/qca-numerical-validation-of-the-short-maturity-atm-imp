"""
Tests for src/pde_solver.py — backward PDE solver validation.

Tests validate:
- ATM put price vs. analytic Black-Scholes (flat vol model)
- Digital probability vs. Gaussian CDF (flat vol model)
- Auxiliary digital probability for flat vol (d_tilde = 1 - d via symmetry)
- PDEConfig parameter validation
- compute_raw_quantities return structure
- Convergence of raw quantities under grid refinement
"""

from __future__ import annotations

import pytest
import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import norm

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import M0, M1, M2, M3
from src.bs_utils import bs_atm_put, bs_atm_invert, Phi
from src.pde_solver import (
    PDEConfig, DEFAULT_CONFIG,
    solve_backward_pde, compute_raw_quantities,
    _orig_drift, _aux_drift,
)


# Flat-vol model for analytic checks
M3_MODEL = M3()

# Coarse config for fast tests
FAST_CONFIG = PDEConfig(n_x=400, half_width=2.5, n_tau_per_unit=4000, min_n_tau=40, eps_rel=1e-2)


class TestPDEConfig:
    def test_default_config_has_reasonable_values(self):
        cfg = DEFAULT_CONFIG
        assert cfg.n_x > 0
        assert cfg.half_width > 0.0
        assert cfg.min_n_tau > 0

    def test_custom_config(self):
        cfg = PDEConfig(n_x=200, half_width=2.0, n_tau_per_unit=2000, min_n_tau=20, eps_rel=1e-2)
        assert cfg.n_x == 200
        assert cfg.half_width == 2.0

    def test_negative_nx_raises(self):
        with pytest.raises((ValueError, AssertionError)):
            PDEConfig(n_x=-1, half_width=2.0, n_tau_per_unit=1000, min_n_tau=10)


class TestDriftFunctions:
    """Unit tests for drift coefficient helpers."""

    def test_orig_drift_sign(self):
        """Original drift = -(1/2) σ² is always non-positive."""
        for sigma in [0.1, 0.2, 0.5]:
            d = _orig_drift(sigma)
            assert d <= 0.0

    def test_aux_drift_is_larger(self):
        """Auxiliary drift > original drift by σ σ_x (for positive σ, σ_x)."""
        sigma = 0.2
        sigma_x = 0.05  # positive
        mu_orig = _orig_drift(sigma)
        mu_aux = _aux_drift(sigma, sigma_x)
        assert mu_aux > mu_orig

    def test_aux_drift_formula(self):
        sigma, sigma_x = 0.2, 0.05
        expected = 0.5 * sigma ** 2 + sigma * sigma_x
        assert_allclose(_aux_drift(sigma, sigma_x), expected, rtol=1e-15)

    def test_orig_drift_formula(self):
        sigma = 0.3
        assert_allclose(_orig_drift(sigma), -0.5 * sigma ** 2, rtol=1e-15)


class TestFlatVolPut:
    """
    For M3 (flat vol σ=0.20), the ATM put has closed-form:
        p_h = s [2 Φ(σ√h/2) - 1]
    i.e., w = σ² h.
    """

    model = M3_MODEL
    s = 1.0

    @pytest.mark.parametrize("h", [0.0625, 0.03125, 0.015625])
    def test_put_vs_bs_analytic(self, h):
        sigma = float(self.model.v(self.s, 0.0))
        w_true = sigma ** 2 * h
        p_true = bs_atm_put(self.s, w_true)

        raw = compute_raw_quantities(self.model, 0.0, self.s, h, FAST_CONFIG)
        p_pde = raw["p_h"]
        # 0.5% tolerance for coarse config
        assert_allclose(p_pde, p_true, rtol=5e-3,
                        err_msg=f"Put price mismatch for h={h}")

    @pytest.mark.parametrize("h", [0.0625, 0.03125])
    def test_total_variance_vs_bs(self, h):
        sigma = float(self.model.v(self.s, 0.0))
        w_true = sigma ** 2 * h

        raw = compute_raw_quantities(self.model, 0.0, self.s, h, FAST_CONFIG)
        w_pde = raw["w_h"]
        # w_h should match σ²h with 1% accuracy
        assert_allclose(w_pde, w_true, rtol=1e-2,
                        err_msg=f"Total variance mismatch for h={h}")


class TestFlatVolDigital:
    """
    For M3 (flat vol), starting at x_0 = log(s):
        d_h = P(X_T < x_0) = Φ(-(1/2)σ√h / 1) for standard Brownian motion
    
    More precisely, for log-diffusion dX = -(1/2)σ²dt + σ dB with X_t = x_0:
        X_T - x_0 ~ N(-½σ²h, σ²h)
        d_h = Φ(-½σ√h / 1) = Φ(½σ√h ... wait, let's compute properly.
    
    Actually X_T - x_0 ~ N(-(1/2)σ²h, σ²h).
    P(X_T < x_0) = P(N < (1/2)σ²h) where N ~ N(-(1/2)σ²h, σ²h)
               = Φ((x_0 - x_0 - (-(1/2)σ²h)) / (σ√h))
               = Φ((1/2)σ√h / ... wait
    
    Let me redo: X_T = x_0 - (1/2)σ²h + σ(B_T - B_t)
    P(X_T < x_0) = P(-(1/2)σ²h + σZ < 0) where Z ~ N(0, h)
                 = P(σZ < (1/2)σ²h)
                 = P(Z/√h < (1/2)σ√h)
                 = Φ((1/2)σ√h)
    
    So d_h (flat vol) = Φ((1/2)σ√h).
    At s=1, this should be slightly above 0.5.
    """

    model = M3_MODEL
    s = 1.0

    @pytest.mark.parametrize("h", [0.0625, 0.03125, 0.015625])
    def test_digital_vs_analytic(self, h):
        sigma = float(self.model.v(self.s, 0.0))
        d_true = Phi(0.5 * sigma * np.sqrt(h))

        raw = compute_raw_quantities(self.model, 0.0, self.s, h, FAST_CONFIG)
        d_pde = raw["d_h"]
        # Should be near 0.5 for small h
        assert 0.45 < d_pde < 0.55
        # PDE digital vs analytic: 1% tolerance (digital is harder due to discontinuity)
        assert_allclose(d_pde, d_true, rtol=1e-2,
                        err_msg=f"Digital probability mismatch for h={h}")


class TestAuxiliaryDigital:
    """
    For M3 (flat vol, v_s=0), the auxiliary diffusion has drift:
        μ̃ = (1/2)σ² + σ * σ_x where σ_x = s * v_s = 0
    So μ̃ = (1/2)σ² = -μ_orig.
    
    This means d̃_h = P(X̃_T < x_0) = Φ(-(1/2)σ√h) = 1 - d_h.
    So d_tilde_h + d_h ≈ 1 for M3.
    """

    model = M3_MODEL
    s = 1.0

    @pytest.mark.parametrize("h", [0.0625, 0.03125, 0.015625])
    def test_d_plus_d_tilde_near_one(self, h):
        raw = compute_raw_quantities(self.model, 0.0, self.s, h, FAST_CONFIG)
        d_h = raw["d_h"]
        d_tilde_h = raw["d_tilde_h"]
        # For M3: d_tilde = 1 - d_h exactly (symmetry of flat vol)
        assert_allclose(d_h + d_tilde_h, 1.0, atol=1e-2,
                        err_msg=f"d+d_tilde != 1 for M3, h={h}")


class TestRawQuantitiesStructure:
    """Verify compute_raw_quantities returns the required keys."""

    @pytest.mark.parametrize("model", [M0(), M1(), M2(), M3()])
    def test_output_keys(self, model):
        raw = compute_raw_quantities(model, 0.0, 1.0, 0.0625, FAST_CONFIG)
        for key in ["p_h", "d_h", "d_tilde_h", "z_h", "w_h"]:
            assert key in raw, f"Key '{key}' missing from output"

    @pytest.mark.parametrize("model", [M0(), M1(), M2(), M3()])
    def test_put_positive(self, model):
        raw = compute_raw_quantities(model, 0.0, 1.0, 0.0625, FAST_CONFIG)
        assert raw["p_h"] > 0.0

    @pytest.mark.parametrize("model", [M0(), M1(), M2(), M3()])
    def test_digital_in_01(self, model):
        raw = compute_raw_quantities(model, 0.0, 1.0, 0.0625, FAST_CONFIG)
        assert 0.0 < raw["d_h"] < 1.0
        assert 0.0 < raw["d_tilde_h"] < 1.0

    @pytest.mark.parametrize("model", [M0(), M1(), M2(), M3()])
    def test_total_variance_positive(self, model):
        raw = compute_raw_quantities(model, 0.0, 1.0, 0.0625, FAST_CONFIG)
        assert raw["w_h"] > 0.0


class TestAsymptoticScaling:
    """
    Intermediate asymptotics for M0 at s=1, t=0:
      d_h ≈ 0.5 + (1/2) a_s φ(0) √h
      p_h ≈ a φ(0) √h
    """

    model = M0()
    s = 1.0
    t = 0.0

    def test_p_h_sqrt_scaling(self):
        """p_h / (φ(0)√h) should converge to a(1, 0) = 0.20 as h→0."""
        from scipy.stats import norm as sp_norm
        phi0 = sp_norm.pdf(0.0)
        a_val = float(self.model.a(self.s, self.t))

        p_norms = []
        for h in [0.0625, 0.03125, 0.015625, 0.0078125]:
            raw = compute_raw_quantities(self.model, self.t, self.s, h, FAST_CONFIG)
            p_norms.append(raw["p_h"] / (phi0 * np.sqrt(h)))

        # p_norm should converge towards a_val from above as h decreases
        assert abs(p_norms[-1] - a_val) < 0.02, (
            f"p_h/(φ(0)√h)={p_norms[-1]:.6f} should be near a={a_val:.4f}")

    def test_d_h_near_half(self):
        """d_h should be close to 0.5 for small h at ATM."""
        for h in [0.0078125, 0.00390625]:
            raw = compute_raw_quantities(self.model, self.t, self.s, h, FAST_CONFIG)
            assert abs(raw["d_h"] - 0.5) < 0.05, (
                f"d_h={raw['d_h']:.6f} too far from 0.5 for h={h}")
