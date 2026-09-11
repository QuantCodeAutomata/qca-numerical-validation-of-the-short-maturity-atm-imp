"""
Tests for src/bs_utils.py — Black-Scholes utilities.

Tests verify:
- ATM BS put formula: p = s [2Φ(√w/2) - 1]
- Exact ATM inversion round-trip
- X and Y formula identities
- Skew and SSR computation
- Edge cases (w=0, p→0, Y→0)
"""

from __future__ import annotations

import pytest
import numpy as np
from numpy.testing import assert_allclose

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.bs_utils import (
    Phi, phi, Phi_inv,
    bs_atm_put, bs_atm_invert, bs_atm_invert_validate,
    compute_X, compute_Y, compute_skew, compute_ssr,
)


class TestNormalFunctions:
    def test_Phi_at_zero(self):
        assert_allclose(Phi(0.0), 0.5, rtol=1e-15)

    def test_Phi_symmetry(self):
        for x in [0.5, 1.0, 2.0]:
            assert_allclose(Phi(-x), 1.0 - Phi(x), rtol=1e-15)

    def test_phi_at_zero(self):
        expected = 1.0 / np.sqrt(2 * np.pi)
        assert_allclose(phi(0.0), expected, rtol=1e-15)

    def test_phi_symmetry(self):
        for x in [0.3, 1.0, 2.5]:
            assert_allclose(phi(-x), phi(x), rtol=1e-15)

    def test_Phi_inv_roundtrip(self):
        for p in [0.1, 0.5, 0.9, 0.99]:
            assert_allclose(Phi(Phi_inv(p)), p, rtol=1e-12)


class TestBSATMPut:
    def test_zero_variance(self):
        # w=0 → Φ(0) = 0.5 → p = s*(2*0.5-1) = 0
        assert_allclose(bs_atm_put(1.0, 0.0), 0.0, atol=1e-15)

    def test_small_variance(self):
        # For small w: p ≈ s * φ(0) * √w  (first order)
        s = 1.0
        w = 1e-4
        p = bs_atm_put(s, w)
        p_approx = s * phi(0) * np.sqrt(w)
        assert_allclose(p, p_approx, rtol=0.01)  # 1% accuracy for small w

    def test_symmetry_spot_scaling(self):
        # p should scale linearly with s for ATM
        s1, s2 = 1.0, 2.0
        w = 0.04
        assert_allclose(bs_atm_put(s2, w) / bs_atm_put(s1, w), s2 / s1, rtol=1e-12)

    def test_negative_variance_raises(self):
        with pytest.raises(ValueError):
            bs_atm_put(1.0, -0.01)

    def test_positive_put(self):
        for s in [0.5, 1.0, 2.0]:
            for w in [0.01, 0.04, 0.16]:
                assert bs_atm_put(s, w) > 0.0


class TestBSATMInvert:
    def test_roundtrip_exact(self):
        """Inversion must reproduce the original put price to 1e-12."""
        for s in [0.8, 1.0, 1.3]:
            for w in [0.001, 0.04, 0.25]:
                p = bs_atm_put(s, w)
                z, w_out = bs_atm_invert(s, p)
                assert_allclose(w_out, w, rtol=1e-10,
                                err_msg=f"Round-trip failed for s={s}, w={w}")

    def test_reconstruct_put(self):
        """bs_atm_invert_validate must not raise for consistent inputs."""
        for s in [0.8, 1.0, 1.3]:
            for w in [0.001, 0.04, 0.25]:
                p = bs_atm_put(s, w)
                bs_atm_invert_validate(s, p, tol=1e-10)  # should not raise

    def test_z_h_positive(self):
        """z_h should be positive for any valid put price."""
        p = bs_atm_put(1.0, 0.04)
        z, _ = bs_atm_invert(1.0, p)
        assert z > 0.0

    def test_w_h_non_negative(self):
        for s in [0.8, 1.0, 1.3]:
            p = bs_atm_put(s, 0.05)
            _, w = bs_atm_invert(s, p)
            assert w >= 0.0

    def test_invalid_spot_raises(self):
        with pytest.raises(ValueError):
            bs_atm_invert(0.0, 0.01)

    def test_invalid_put_raises(self):
        with pytest.raises(ValueError):
            bs_atm_invert(1.0, -0.01)


class TestXYFormulas:
    """
    Test the paper's X/Y identity relationships.
    """

    def _setup(self):
        """Create synthetic (d_h, d_tilde_h, p_h, s) values."""
        s = 1.0
        w = 0.01
        p_h = bs_atm_put(s, w)
        z_h, _ = bs_atm_invert(s, p_h)
        # Synthetic values close to expected asymptotics
        d_h = 0.505      # slightly above 0.5
        d_tilde_h = 0.495  # slightly below 0.5
        return s, p_h, d_h, d_tilde_h, z_h

    def test_Y_formula(self):
        s, p_h, d_h, d_tilde_h, z_h = self._setup()
        Y = compute_Y(d_h, p_h, s)
        # Y = d_h - (p_h/s + 1)/2
        expected = d_h - (p_h / s + 1.0) / 2.0
        assert_allclose(Y, expected, rtol=1e-15)

    def test_X_formula(self):
        s, p_h, d_h, d_tilde_h, z_h = self._setup()
        X = compute_X(d_h, d_tilde_h, p_h, s)
        # X = d_h - d_tilde_h - p_h/s
        expected = d_h - d_tilde_h - p_h / s
        assert_allclose(X, expected, rtol=1e-15)

    def test_Y_near_half(self):
        """Y_h should be small for small h."""
        s = 1.0
        p_h = bs_atm_put(s, 0.001)  # very small variance
        d_h = 0.5001
        Y = compute_Y(d_h, p_h, s)
        # Y should be of order sqrt(h) ~ 0.03 at most
        assert abs(Y) < 0.1

    def test_X_alternative_form(self):
        """X_h = Y_h + Phi(-z_h) - d_tilde_h (equivalent form)."""
        s, p_h, d_h, d_tilde_h, z_h = self._setup()
        X_direct = compute_X(d_h, d_tilde_h, p_h, s)
        Y = compute_Y(d_h, p_h, s)
        X_alt = Y + Phi(-z_h) - d_tilde_h
        assert_allclose(X_direct, X_alt, atol=1e-12)


class TestSkewSSR:
    def test_skew_formula(self):
        """S_h = Y_h / (sqrt(h) * phi(z_h))."""
        z_h = 0.1
        Y_h = 0.005
        h = 0.01
        S = compute_skew(Y_h, h, z_h)
        expected = Y_h / (np.sqrt(h) * phi(z_h))
        assert_allclose(S, expected, rtol=1e-12)

    def test_skew_nan_on_zero_denom(self):
        """When h=0 or phi(z_h)=0, skew should be nan (not raise)."""
        # phi(z_h) is never 0 for finite z_h, but sqrt(h)=0 for h=0
        import math
        S = compute_skew(0.005, 0.0, 0.1)
        assert math.isnan(S)

    def test_ssr_formula(self):
        X_h = 0.02
        Y_h = 0.01
        R = compute_ssr(X_h, Y_h)
        assert_allclose(R, 2.0, rtol=1e-14)

    def test_ssr_nan_when_Y_small(self):
        import math
        R = compute_ssr(0.001, 1e-10)
        assert math.isnan(R)

    def test_ssr_threshold(self):
        """SSR should be defined when |Y_h| >= 1e-8."""
        Y = 2e-8  # just above threshold
        X = 4e-8
        R = compute_ssr(X, Y, threshold=1e-8)
        assert R == pytest.approx(2.0, rel=1e-10)

    def test_ssr_range_reasonable(self):
        """For consistent X_h ≈ 2 Y_h, SSR ≈ 2."""
        for Y in [0.001, 0.005, 0.01]:
            X = 2.0 * Y * (1.0 + 1e-5)  # near-exact ratio
            R = compute_ssr(X, Y)
            assert abs(R - 2.0) < 0.001
