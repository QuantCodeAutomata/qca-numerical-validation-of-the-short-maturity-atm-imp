"""
Black-Scholes utilities for the short-maturity skew experiments.

Key identity (paper, ATM, zero rates):
    p_BS(s, K=s, w) = s * [2 Φ(√w/2) - 1]

Inversion (exact, as specified by paper):
    z_h = Φ⁻¹((p_h/s + 1)/2)
    √w_h = 2 z_h
    w_h = 4 z_h²

No generic root-finding is used; the above closed-form inversion is exact.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


# ------------------------------------------------------------------ #
# Normal distribution helpers                                          #
# ------------------------------------------------------------------ #

def Phi(x: np.ndarray | float) -> np.ndarray | float:
    """Standard normal CDF Φ(x)."""
    return norm.cdf(x)


def phi(x: np.ndarray | float) -> np.ndarray | float:
    """Standard normal PDF φ(x)."""
    return norm.pdf(x)


def Phi_inv(p: np.ndarray | float) -> np.ndarray | float:
    """Inverse CDF Φ⁻¹(p) = quantile function (ppf)."""
    return norm.ppf(p)


# ------------------------------------------------------------------ #
# ATM Black-Scholes put price                                          #
# ------------------------------------------------------------------ #

def bs_atm_put(s: float, w: float) -> float:
    """
    ATM Black-Scholes put price with zero rates.

    p_BS(s, K=s, w) = s * [2 Φ(√w / 2) - 1]

    Parameters
    ----------
    s : float
        Spot price (= ATM strike).
    w : float
        Total implied variance w = σ_IV² * T.

    Returns
    -------
    float
        ATM put price.
    """
    if w < 0.0:
        raise ValueError(f"Total variance w must be non-negative, got {w}")
    return float(s * (2.0 * Phi(np.sqrt(w) / 2.0) - 1.0))


# ------------------------------------------------------------------ #
# Exact ATM inversion (paper Eq. — closed form)                       #
# ------------------------------------------------------------------ #

def bs_atm_invert(s: float, p_h: float) -> tuple[float, float]:
    """
    Invert the ATM Black-Scholes put price to total variance.

    Paper's exact procedure:
        z_h = Φ⁻¹((p_h/s + 1) / 2)
        √w_h = 2 z_h
        w_h = 4 z_h²

    Parameters
    ----------
    s : float
        Spot price (= ATM strike).
    p_h : float
        ATM put price.

    Returns
    -------
    z_h : float
        Half the implied standard deviation.
    w_h : float
        ATM implied total variance (≥ 0).
    """
    if s <= 0.0:
        raise ValueError(f"Spot s must be positive, got {s}")
    if p_h < 0.0:
        raise ValueError(f"Put price p_h must be non-negative, got {p_h}")

    arg = (p_h / s + 1.0) / 2.0
    arg = np.clip(arg, 1e-15, 1.0 - 1e-15)
    z_h = float(Phi_inv(arg))
    w_h = 4.0 * z_h ** 2
    return z_h, w_h


# ------------------------------------------------------------------ #
# Reconstruction check                                                 #
# ------------------------------------------------------------------ #

def bs_atm_invert_validate(s: float, p_h: float, tol: float = 1e-10) -> None:
    """
    Validate that the inverted total variance reproduces p_h to within tol.

    Raises AssertionError if reconstruction error exceeds tol.
    """
    z_h, w_h = bs_atm_invert(s, p_h)
    p_reconstructed = bs_atm_put(s, w_h)
    error = abs(p_reconstructed - p_h)
    assert error < tol, (
        f"ATM inversion round-trip error {error:.2e} exceeds tolerance {tol:.2e}. "
        f"s={s}, p_h={p_h}, w_h={w_h}, p_reconstructed={p_reconstructed}"
    )


# ------------------------------------------------------------------ #
# Paper X / Y transformed quantities                                   #
# ------------------------------------------------------------------ #

def compute_Y(d_h: float, p_h: float, s: float) -> float:
    """
    Y_h = d_h - Φ(z_h)  =  d_h - (p_h/s + 1) / 2

    Paper equivalent forms used here (second is direct).
    """
    return d_h - (p_h / s + 1.0) / 2.0


def compute_X(d_h: float, d_tilde_h: float, p_h: float, s: float) -> float:
    """
    X_h = Y_h + Φ(-z_h) - d̃_h  =  d_h - d̃_h - p_h/s

    Paper equivalent direct form used here.
    """
    return d_h - d_tilde_h - p_h / s


def compute_skew(Y_h: float, h: float, z_h: float) -> float:
    """
    S_h = Y_h / (√h · φ(z_h))

    Primary skew estimator from the paper (avoids numerical differentiation).
    """
    denom = np.sqrt(h) * phi(z_h)
    if abs(denom) < 1e-30:
        return np.nan
    return Y_h / denom


def compute_ssr(X_h: float, Y_h: float, threshold: float = 1e-8) -> float:
    """
    R_h = X_h / Y_h  (SSR estimator)

    Returns np.nan if |Y_h| < threshold (denominator too small → M3 edge case).
    """
    if abs(Y_h) < threshold:
        return np.nan
    return X_h / Y_h
