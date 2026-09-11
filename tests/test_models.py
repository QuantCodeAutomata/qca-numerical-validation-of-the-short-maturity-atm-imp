"""
Tests for src/models.py — local volatility model definitions.

Tests verify:
- Positivity of v on the experiment grid
- Analytic v_s via finite-difference check
- Scalar and array inputs
- Edge-case model M3 (flat)
- Skew target formula: (1/2) s v_s(s, t)
- a and a_s derived quantities
"""

from __future__ import annotations

import pytest
import numpy as np
from numpy.testing import assert_allclose

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import M0, M1, M2, M3, ALL_MODELS, LocalVolModel


# Experiment grid for parametrised tests
SPOTS = [np.exp(-0.25), 1.0, np.exp(0.25)]
TIMES = [0.0, 0.25, 0.5]


class TestModelPositivity:
    """All models must produce strictly positive v on the experiment grid."""

    @pytest.mark.parametrize("model", ALL_MODELS)
    @pytest.mark.parametrize("s", SPOTS)
    @pytest.mark.parametrize("t", TIMES)
    def test_v_positive(self, model, s, t):
        v = model.v(s, t)
        assert float(v) > 0.0, f"{model.name}: v({s:.4f},{t}) = {v} is not positive"

    @pytest.mark.parametrize("model", ALL_MODELS)
    def test_v_array_input(self, model):
        s_arr = np.array(SPOTS)
        v_arr = model.v(s_arr, 0.0)
        assert v_arr.shape == (3,)
        assert np.all(v_arr > 0)


class TestM0:
    """M0: v(s,t) = 0.20 + 0.05 tanh(log s), time-independent."""

    model = M0()

    def test_v_at_s1(self):
        # tanh(0) = 0, so v(1, t) = 0.20
        assert_allclose(self.model.v(1.0, 0.0), 0.20, rtol=1e-14)
        assert_allclose(self.model.v(1.0, 0.5), 0.20, rtol=1e-14)

    def test_v_time_independent(self):
        # M0 has no time dependence
        for t in [0.0, 0.25, 0.5]:
            assert_allclose(self.model.v(1.5, t), self.model.v(1.5, 0.0), rtol=1e-14)

    def test_v_s_at_s1(self):
        # v_s(1, t) = 0.05 / cosh²(0) / 1 = 0.05
        assert_allclose(self.model.v_s(1.0, 0.0), 0.05, rtol=1e-12)

    def test_skew_target_at_s1(self):
        # skew_target = (1/2) * s * v_s = (1/2) * 1 * 0.05 = 0.025
        assert_allclose(self.model.skew_target(1.0, 0.0), 0.025, rtol=1e-12)

    def test_v_s_via_finite_difference(self):
        """v_s must match numerical d/ds v(s,t) to 5 decimal places."""
        for s in SPOTS:
            eps = s * 1e-5
            numerical_vs = (self.model.v(s + eps, 0.0) - self.model.v(s - eps, 0.0)) / (2 * eps)
            analytic_vs = float(self.model.v_s(s, 0.0))
            assert_allclose(analytic_vs, numerical_vs, rtol=1e-5,
                            err_msg=f"v_s FD check failed at s={s:.4f}")

    def test_a_and_a_s(self):
        # a(s,t) = s * v(s,t)
        for s in SPOTS:
            assert_allclose(self.model.a(s, 0.0), s * float(self.model.v(s, 0.0)), rtol=1e-14)
            expected_a_s = float(self.model.v(s, 0.0)) + s * float(self.model.v_s(s, 0.0))
            assert_allclose(self.model.a_s(s, 0.0), expected_a_s, rtol=1e-14)


class TestM1:
    """M1: v(s,t) = 0.20 + 0.05 tanh(log s) + 0.03 sin(π t)."""

    model = M1()

    def test_v_time_dependent(self):
        # sin(π * 0) = 0, sin(π * 0.5) = 1, so difference should be 0.03
        diff = float(self.model.v(1.0, 0.5)) - float(self.model.v(1.0, 0.0))
        assert_allclose(diff, 0.03 * np.sin(np.pi * 0.5), rtol=1e-12)

    def test_v_s_same_as_m0(self):
        # v_s is identical to M0 for all t because sin(πt) is spatially constant
        m0 = M0()
        for s in SPOTS:
            for t in TIMES:
                assert_allclose(
                    float(self.model.v_s(s, t)),
                    float(m0.v_s(s, t)),
                    rtol=1e-14
                )

    def test_v_s_fd(self):
        for s in SPOTS:
            eps = s * 1e-5
            numerical_vs = (self.model.v(s + eps, 0.25) - self.model.v(s - eps, 0.25)) / (2 * eps)
            analytic_vs = float(self.model.v_s(s, 0.25))
            assert_allclose(analytic_vs, numerical_vs, rtol=1e-5)


class TestM2:
    """M2: smooth positive model without global uniform ellipticity lower bound."""

    model = M2()

    def test_v_at_s1_t0(self):
        # b(0) = 0.10, x=0 → v = 0.10/(1+0) + 0.03*(1+0) = 0.13
        expected = 0.10 / 1.0 + 0.03 * (1 + 0.0)
        assert_allclose(self.model.v(1.0, 0.0), expected, rtol=1e-13)

    def test_skew_target_at_s1_t0(self):
        # At s=1, x=0: s v_s = (-2b*0/(1+0)^2 + 0.03/1) / 1 * 1 = 0.03
        # skew_target = 0.5 * 0.03 = 0.015
        assert_allclose(self.model.skew_target(1.0, 0.0), 0.015, rtol=1e-12)

    def test_v_s_fd(self):
        for s in SPOTS:
            for t in TIMES:
                eps = s * 1e-5
                numerical_vs = (self.model.v(s + eps, t) - self.model.v(s - eps, t)) / (2 * eps)
                analytic_vs = float(self.model.v_s(s, t))
                assert_allclose(analytic_vs, numerical_vs, rtol=1e-5,
                                err_msg=f"M2 v_s FD check failed at s={s:.4f}, t={t}")

    def test_sigma_x_via_sigma_fd(self):
        """sigma_x(x,t) = d/dx sigma should match finite diff."""
        for s in SPOTS:
            x = np.log(s)
            eps = 1e-5
            numerical = (float(self.model.sigma(x + eps, 0.25)) -
                         float(self.model.sigma(x - eps, 0.25))) / (2 * eps)
            analytic = float(self.model.sigma_x(x, 0.25))
            assert_allclose(analytic, numerical, rtol=1e-5)


class TestM3:
    """M3: flat volatility, v_s = 0, skew target = 0."""

    model = M3()

    def test_v_constant(self):
        for s in SPOTS:
            for t in TIMES:
                assert_allclose(float(self.model.v(s, t)), 0.20, rtol=1e-14)

    def test_v_s_zero(self):
        for s in SPOTS:
            assert float(self.model.v_s(s, 0.0)) == 0.0

    def test_skew_target_zero(self):
        for s in SPOTS:
            assert float(self.model.skew_target(s, 0.0)) == 0.0

    def test_array_v_s_zero(self):
        s_arr = np.array(SPOTS)
        v_s_arr = self.model.v_s(s_arr, 0.0)
        assert np.all(v_s_arr == 0.0)


class TestAllModels:
    """Generic tests applicable to all models."""

    @pytest.mark.parametrize("model", ALL_MODELS)
    def test_sigma_matches_v(self, model):
        """sigma(log s, t) must equal v(s, t)."""
        for s in SPOTS:
            x = np.log(s)
            assert_allclose(float(model.sigma(x, 0.0)), float(model.v(s, 0.0)), rtol=1e-14)

    @pytest.mark.parametrize("model", ALL_MODELS)
    def test_sigma_x_matches_s_vs(self, model):
        """sigma_x(log s, t) must equal s * v_s(s, t)."""
        for s in SPOTS:
            x = np.log(s)
            assert_allclose(
                float(model.sigma_x(x, 0.0)),
                s * float(model.v_s(s, 0.0)),
                rtol=1e-14
            )

    @pytest.mark.parametrize("model", ALL_MODELS)
    def test_a_s_formula(self, model):
        """a_s = v + s * v_s for all grid points."""
        for s in SPOTS:
            for t in TIMES:
                expected = float(model.v(s, t)) + s * float(model.v_s(s, t))
                assert_allclose(float(model.a_s(s, t)), expected, rtol=1e-14)
