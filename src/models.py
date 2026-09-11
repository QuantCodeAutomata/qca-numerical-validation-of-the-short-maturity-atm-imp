"""
Local volatility model definitions for the short-maturity skew experiments.

Each model specifies:
    dS_u = a(S_u, u) dB_u   (zero rates, zero dividends)
with relative local volatility v(s, t) = a(s, t) / s.

Models:
    M0: v(s,t) = 0.20 + 0.05 tanh(log s)         — time-independent control
    M1: v(s,t) = 0.20 + 0.05 tanh(log s) + 0.03 sin(π t)  — time-dependent
    M2: v(s,t) = (0.10 + 0.02 sin(π t))/(1+x²) + 0.03(1+tanh(x)), x=log s
                 — smooth positive, no global uniform lower bound
    M3: v(s,t) = 0.20  — flat, edge case with v_s = 0

In log-space (x = log s), we also need:
    sigma(x, t) = v(exp(x), t)
    sigma_x(x, t) = d/dx sigma(x,t) = s * v_s(s, t), s = exp(x)
"""

from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod


class LocalVolModel(ABC):
    """Abstract base class for local volatility models."""

    name: str

    # ------------------------------------------------------------------ #
    # Primary interface: v and v_s in price space                          #
    # ------------------------------------------------------------------ #

    @abstractmethod
    def v(self, s: np.ndarray | float, t: float) -> np.ndarray | float:
        """Relative local volatility v(s, t) = a(s, t) / s."""

    @abstractmethod
    def v_s(self, s: np.ndarray | float, t: float) -> np.ndarray | float:
        """Analytic derivative dv/ds."""

    # ------------------------------------------------------------------ #
    # Derived quantities                                                   #
    # ------------------------------------------------------------------ #

    def a(self, s: np.ndarray | float, t: float) -> np.ndarray | float:
        """Absolute local volatility a(s, t) = s * v(s, t)."""
        return s * self.v(s, t)

    def a_s(self, s: np.ndarray | float, t: float) -> np.ndarray | float:
        """da/ds = v(s, t) + s * v_s(s, t)."""
        return self.v(s, t) + s * self.v_s(s, t)

    # ------------------------------------------------------------------ #
    # Log-space interface used by the PDE solver                           #
    # ------------------------------------------------------------------ #

    def sigma(self, x: np.ndarray | float, t: float) -> np.ndarray | float:
        """sigma(x, t) = v(e^x, t)  — local vol in log-space."""
        return self.v(np.exp(x), t)

    def sigma_x(self, x: np.ndarray | float, t: float) -> np.ndarray | float:
        """d/dx sigma(x, t) = s * v_s(s, t), s = e^x."""
        s = np.exp(x)
        return s * self.v_s(s, t)

    # ------------------------------------------------------------------ #
    # Skew target (paper Theorem: lim S_h = (1/2) s v_s(s, t))           #
    # ------------------------------------------------------------------ #

    def skew_target(self, s: float, t: float) -> float:
        """Analytic short-maturity ATM skew limit (1/2) * s * v_s(s, t)."""
        return 0.5 * s * self.v_s(s, t)

    def ssr_target(self) -> float:
        """Analytic SSR limit = 2 (theorem)."""
        return 2.0

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


class M0(LocalVolModel):
    """
    Time-independent control model.
    v(s, t) = 0.20 + 0.05 * tanh(log s)
    v_s(s, t) = 0.05 * sech²(log s) / s
    """

    name = "M0"

    def v(self, s, t):
        return 0.20 + 0.05 * np.tanh(np.log(np.asarray(s, dtype=np.float64)))

    def v_s(self, s, t):
        s = np.asarray(s, dtype=np.float64)
        log_s = np.log(s)
        # d/ds [0.05 tanh(log s)] = 0.05 * (1 - tanh²(log s)) * (1/s)
        return 0.05 / (np.cosh(log_s) ** 2 * s)


class M1(LocalVolModel):
    """
    Time-dependent model.
    v(s, t) = 0.20 + 0.05 * tanh(log s) + 0.03 * sin(π t)
    v_s(s, t) = 0.05 * sech²(log s) / s  (same as M0, time enters only offset)
    """

    name = "M1"

    def v(self, s, t):
        s = np.asarray(s, dtype=np.float64)
        return 0.20 + 0.05 * np.tanh(np.log(s)) + 0.03 * np.sin(np.pi * t)

    def v_s(self, s, t):
        s = np.asarray(s, dtype=np.float64)
        log_s = np.log(s)
        return 0.05 / (np.cosh(log_s) ** 2 * s)


class M2(LocalVolModel):
    """
    Smooth positive model without a global uniform positive lower bound.
    v(s,t) = b(t)/(1 + x²) + 0.03*(1 + tanh(x)),  x = log s,  b(t)=0.10+0.02 sin(πt)

    Analytic v_s:
        d/ds [b/(1+x²)] = d/dx [b/(1+x²)] / s = -2bx/(1+x²)² / s
        d/ds [0.03*(1+tanh(x))] = 0.03 * sech²(x) / s
    """

    name = "M2"

    def _b(self, t: float) -> float:
        return 0.10 + 0.02 * np.sin(np.pi * t)

    def v(self, s, t):
        s = np.asarray(s, dtype=np.float64)
        x = np.log(s)
        b = self._b(t)
        return b / (1.0 + x ** 2) + 0.03 * (1.0 + np.tanh(x))

    def v_s(self, s, t):
        s = np.asarray(s, dtype=np.float64)
        x = np.log(s)
        b = self._b(t)
        dv_dx = -2.0 * b * x / (1.0 + x ** 2) ** 2 + 0.03 / np.cosh(x) ** 2
        return dv_dx / s  # chain rule: dv/ds = dv/dx * (1/s)


class M3(LocalVolModel):
    """
    Flat volatility edge case.
    v(s, t) = 0.20   →   v_s = 0   →   skew target = 0.
    """

    name = "M3"

    def v(self, s, t):
        s = np.asarray(s, dtype=np.float64)
        return np.full_like(s, 0.20) if s.ndim > 0 else np.float64(0.20)

    def v_s(self, s, t):
        s = np.asarray(s, dtype=np.float64)
        return np.zeros_like(s) if s.ndim > 0 else np.float64(0.0)


ALL_MODELS: list[LocalVolModel] = [M0(), M1(), M2(), M3()]
