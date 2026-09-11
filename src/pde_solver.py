"""
Backward PDE solver in log-price space for the ATM skew experiments.

Diffusions solved:
    Original:  dX_u = -(1/2)σ²(X_u,u) du + σ(X_u,u) dB_u
    Auxiliary: dX̃_u = [(1/2)σ² + σ σ_x](X̃_u,u) du + σ(X̃_u,u) dB̃_u

The backward PDE for u(x, t) = E[f(X_T) | X_t = x]:
    ∂u/∂t + (1/2)σ²(x,t) ∂²u/∂x² + μ(x,t) ∂u/∂x = 0

Setting τ = T - t (time-to-maturity), this becomes the forward-in-τ PDE:
    ∂u/∂τ = (1/2)σ²(x,T-τ) ∂²u/∂x² + μ(x,T-τ) ∂u/∂x

Scheme: Crank-Nicolson with scipy.linalg.solve_banded.
  — Using: Context7 confirmed scipy.linalg.solve_banded for banded (l=u=1) systems.

Kink elimination (critical for small-h accuracy):
    The put payoff (K-e^x)+ and the digital payoff 1_{x<log K} both have
    discontinuous derivatives at x = log K.  For small h the resulting
    O(Δx/√h) PDE error overwhelms Y_h = O(√h), destroying the asymptotic
    signal.

    Fix — exact first step:
      • Puts:    u1(xᵢ) = K Φ(d2) − e^{xᵢ+μᵢdt} Φ(d2−σᵢ√dt),  d2=(logK−xᵢ−μᵢdt)/(σᵢ√dt)
      • Digital: u1(xᵢ) = Φ((logK−xᵢ−μᵢdt)/(σᵢ√dt))
    Both use the LOCAL drift and volatility at each grid point, so they are
    O(Δx²) accurate and completely kink-free.  Subsequent steps use standard
    Crank-Nicolson on the now-smooth field.

    Digitals are solved directly (not via finite-difference of put prices)
    so the O(ε²/√h) finite-difference bias is also eliminated.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded
from scipy.stats import norm as _sp_norm  # used only by exact first-step kernels

from .models import LocalVolModel
from .bs_utils import bs_atm_invert


# ------------------------------------------------------------------ #
# Grid / solver configuration                                          #
# ------------------------------------------------------------------ #

@dataclass
class PDEConfig:
    """
    Parameters for the PDE grid and stepping.

    Two-tier accuracy strategy (see module docstring and solver comments):
      • Puts   : one exact analytical step (n_tau=1, any small n_x suffices).
                 n_x_put is used only for the put grid; since the exact step
                 reads only the centre node, n_x_put can be small (e.g. 64).
      • Digitals: full Crank-Nicolson with a fine spatial grid (n_x).
                 The kink error scales as O(dx² / √h); n_x must satisfy
                 dx = half_width / (n_x//2 + 0.5) ≪ √h_min to keep
                 |d_h error| ≪ |Y_h|.

    Attributes
    ----------
    n_x : int
        Interior grid points for digital PDEs.
    n_x_put : int
        Interior grid points for put PDEs.  Only the centre node is read
        when n_tau_put == 1, so this can be small.
    half_width : float
        Domain half-width in log-space: [x0 - half_width, x0 + half_width].
    n_tau_per_unit : int
        Digital time steps per unit of time-to-maturity.
    min_n_tau : int
        Minimum digital time steps regardless of h.
    n_tau_put : int
        Number of time steps for put PDE.  Set to 1 to use only the exact
        analytical first step (recommended: eliminates O(dx²/h) bias).
    eps_rel : float
        Unused stripe parameter kept for API compatibility.
    """

    n_x: int = 6000
    n_x_put: int = 64
    half_width: float = 2.5
    n_tau_per_unit: int = 8000
    min_n_tau: int = 60
    n_tau_put: int = 1          # 1 = exact-step-only for ATM puts
    eps_rel: float = 5e-3

    def __post_init__(self) -> None:
        if self.n_x <= 0:
            raise ValueError(f"n_x must be positive, got {self.n_x}")
        if self.n_x_put <= 0:
            raise ValueError(f"n_x_put must be positive, got {self.n_x_put}")
        if self.half_width <= 0.0:
            raise ValueError(f"half_width must be positive, got {self.half_width}")
        if self.min_n_tau <= 0:
            raise ValueError(f"min_n_tau must be positive, got {self.min_n_tau}")
        if self.n_tau_put < 1:
            raise ValueError(f"n_tau_put must be >= 1, got {self.n_tau_put}")


DEFAULT_CONFIG = PDEConfig()


# ------------------------------------------------------------------ #
# Drift coefficient helpers (exposed for testing)                      #
# ------------------------------------------------------------------ #

def _orig_drift(sigma: float | np.ndarray) -> float | np.ndarray:
    """Original log-diffusion drift: μ = -(1/2) σ²."""
    return -0.5 * np.asarray(sigma, dtype=np.float64) ** 2


def _aux_drift(sigma: float | np.ndarray, sigma_x: float | np.ndarray) -> float | np.ndarray:
    """Auxiliary log-diffusion drift: μ̃ = (1/2) σ² + σ σ_x."""
    sigma = np.asarray(sigma, dtype=np.float64)
    sigma_x = np.asarray(sigma_x, dtype=np.float64)
    return 0.5 * sigma ** 2 + sigma * sigma_x


# ------------------------------------------------------------------ #
# Exact first-step kernels (kink elimination)                          #
# ------------------------------------------------------------------ #

def _exact_step_put(
    x_int: np.ndarray,
    K: float,
    sig: np.ndarray,
    mu: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Analytically propagate put payoff (K-e^X)+ one step backward.

    For each interior grid node xᵢ, treats the local diffusion as flat with
    drift μᵢ and vol σᵢ over [T-dt, T], giving the exact lognormal put:

        u1(xᵢ) = K Φ(d2ᵢ) − exp(xᵢ + μᵢ dt) Φ(d2ᵢ − σᵢ √dt)
        d2ᵢ    = (log K − xᵢ − μᵢ dt) / (σᵢ √dt)

    This removes the O(Δx/√dt) kink error that CN produces on the first step.
    The approximation error from spatially-varying vol is O(σ_x Δx √dt), which
    is orders of magnitude smaller.

    Parameters
    ----------
    x_int : interior grid nodes
    K     : put strike
    sig   : σ(xᵢ, t_mid) at each node
    mu    : drift μ(xᵢ, t_mid) at each node
    dt    : time-step size

    Returns
    -------
    u1 : (N,) ndarray, non-negative
    """
    # E[(K-e^X)+] for X ~ N(xᵢ + μᵢ dt, σᵢ² dt):
    #   = K Φ(d₂) − exp(xᵢ + μᵢ dt + ½σᵢ² dt) Φ(d₂ − σᵢ√dt)
    # For the original drift μ = −½σ², the Ito correction ½σ²dt cancels
    # the drift, leaving exp(xᵢ) — consistent with the zero-rate martingale.
    log_K = np.log(K)
    sig_sqdt = sig * np.sqrt(dt)
    d2 = (log_K - x_int - mu * dt) / sig_sqdt
    lognormal_mean = x_int + mu * dt + 0.5 * sig ** 2 * dt
    u1 = K * _sp_norm.cdf(d2) - np.exp(lognormal_mean) * _sp_norm.cdf(d2 - sig_sqdt)
    return np.maximum(u1, 0.0)


def _exact_step_digital(
    x_int: np.ndarray,
    log_K: float,
    sig: np.ndarray,
    mu: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Analytically propagate digital payoff 1_{X_T < log K} one step backward.

    For each interior grid node xᵢ:

        u1(xᵢ) = Φ((log K − xᵢ − μᵢ dt) / (σᵢ √dt))

    This is the exact conditional CDF under the flat-vol approximation, removing
    the O(Δx/√dt) Dirac-delta discretisation error that CN produces.

    Parameters
    ----------
    x_int  : interior grid nodes
    log_K  : log-strike (discontinuity location)
    sig    : σ(xᵢ, t_mid)
    mu     : drift μ(xᵢ, t_mid)
    dt     : time-step size

    Returns
    -------
    u1 : (N,) ndarray in [0, 1]
    """
    sig_sqdt = sig * np.sqrt(dt)
    d = (log_K - x_int - mu * dt) / sig_sqdt
    return _sp_norm.cdf(d)


# ------------------------------------------------------------------ #
# Core Crank-Nicolson step                                             #
# ------------------------------------------------------------------ #

def _cn_step(
    u: np.ndarray,
    x: np.ndarray,
    t_current: float,  # actual model time at start of step
    t_next: float,     # actual model time at end of step
    dt: float,
    dx: float,
    model: LocalVolModel,
    use_auxiliary: bool,
    left_bc: float,
    right_bc: float,
) -> np.ndarray:
    """
    Advance solution u by one Crank-Nicolson step from t_current to t_next.

    We use the midpoint time (t_current + t_next)/2 to evaluate coefficients
    (time-averaged for CN).

    Parameters
    ----------
    u : (N,) array
        Current solution at interior points.
    x : (N,) array
        Interior grid points.
    t_current, t_next : float
        Model-time boundaries of this step (t_next = t_current + dt).
    dt, dx : float
        Time and space step sizes.
    model : LocalVolModel
        Local volatility model.
    use_auxiliary : bool
        If True, use auxiliary drift; otherwise original drift.
    left_bc, right_bc : float
        Dirichlet boundary values u[0] and u[-1] (ghost nodes).

    Returns
    -------
    u_new : (N,) array
        Updated solution.
    """
    N = len(u)
    # Evaluate σ and drift at midpoint time for CN
    t_mid = 0.5 * (t_current + t_next)
    sig = model.sigma(x, t_mid)              # shape (N,)
    D = 0.5 * sig ** 2                       # diffusion coefficient

    if use_auxiliary:
        sig_x = model.sigma_x(x, t_mid)     # σ_x = s * v_s
        mu = 0.5 * sig ** 2 + sig * sig_x   # auxiliary drift
    else:
        mu = -0.5 * sig ** 2                 # original drift

    # CN coefficients
    alpha = 0.5 * dt * D / dx ** 2  # diffusion weight
    gamma = 0.5 * dt * mu / (2.0 * dx)  # advection weight

    a_sub = -(alpha - gamma)   # coefficient of u[i-1] on LHS
    b_dia = 1.0 + 2.0 * alpha  # coefficient of u[i]   on LHS
    c_sup = -(alpha + gamma)   # coefficient of u[i+1] on LHS

    # Build banded matrix (l=u=1)
    # ab[0, j] = superdiagonal: a[j-1, j]
    # ab[1, j] = diagonal:     a[j,   j]
    # ab[2, j] = subdiagonal:  a[j+1, j]
    ab = np.zeros((3, N), dtype=np.float64)
    ab[0, 1:] = c_sup[:-1]   # superdiagonal (index j: element above diag)
    ab[1, :] = b_dia
    ab[2, :-1] = a_sub[1:]   # subdiagonal

    # RHS: explicit part
    rhs = np.empty(N, dtype=np.float64)
    # Interior nodes i=1,...,N-2
    rhs[1:-1] = (
        (alpha[1:-1] - gamma[1:-1]) * u[:-2]
        + (1.0 - 2.0 * alpha[1:-1]) * u[1:-1]
        + (alpha[1:-1] + gamma[1:-1]) * u[2:]
    )
    # Leftmost interior node (i=0): u[-1] = left_bc
    rhs[0] = (
        (alpha[0] - gamma[0]) * left_bc
        + (1.0 - 2.0 * alpha[0]) * u[0]
        + (alpha[0] + gamma[0]) * u[1]
    )
    # Rightmost interior node (i=N-1): u[N] = right_bc
    rhs[-1] = (
        (alpha[-1] - gamma[-1]) * u[-2]
        + (1.0 - 2.0 * alpha[-1]) * u[-1]
        + (alpha[-1] + gamma[-1]) * right_bc
    )

    # Adjust LHS for BCs (move BC contributions from LHS to RHS)
    rhs[0] -= a_sub[0] * left_bc
    rhs[-1] -= c_sup[-1] * right_bc

    # Using scipy.linalg.solve_banded — Context7 confirmed
    u_new = solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=True,
                         check_finite=False)
    return u_new


# ------------------------------------------------------------------ #
# Put price PDE solver                                                 #
# ------------------------------------------------------------------ #

def solve_put_price(
    model: LocalVolModel,
    t: float,
    T: float,
    s_start: float,
    K: float,
    config: PDEConfig = DEFAULT_CONFIG,
    use_auxiliary: bool = False,
) -> float:
    """
    Solve the backward PDE for put price P(t, s_start; K, T).

    Parameters
    ----------
    model : LocalVolModel
    t : float
        Current time (evaluation time).
    T : float
        Maturity, T > t.
    s_start : float
        Current spot (= exp(x_0)).
    K : float
        Put strike.
    config : PDEConfig
    use_auxiliary : bool
        If True, use auxiliary diffusion drift.

    Returns
    -------
    float
        Put price evaluated at spot s_start.
    """
    h = T - t
    if h <= 0.0:
        return max(K - s_start, 0.0)

    x0 = np.log(s_start)

    # Use the put-specific grid (n_x_put, typically small).
    # When n_tau_put == 1 (recommended), only the centre node u[half_N] is
    # used after the exact step, so n_x_put can be as small as 2 (just to
    # have a valid grid).  The exact step formula depends only on sigma/mu
    # at the centre node, not on neighbours.
    half_N = config.n_x_put // 2
    dx = config.half_width / (half_N + 0.5)
    x_int = x0 + dx * np.arange(-half_N, half_N + 1, dtype=np.float64)
    x_min = x_int[0] - dx
    # right BC not needed for n_tau_put==1 but build it for the CN loop.
    left_bc = max(K - np.exp(x_min), 0.0)
    right_bc = 0.0

    # Time stepping: use config.n_tau_put (default 1 → exact-step only).
    n_tau = max(config.n_tau_put, int(h * config.n_tau_per_unit)) \
        if config.n_tau_put > 1 else 1
    dt = h / n_tau
    t_model = T

    # --- Step 0: exact analytical first step (eliminates kink error) ---
    # For the put under the original process, μ = −½σ² and the Ito
    # lognormal mean is xᵢ + μᵢdt + ½σᵢ²dt = xᵢ (martingale), so this
    # step is exactly equal to the Black-Scholes put price at each node.
    t_mid0 = 0.5 * (t_model + (t_model - dt))
    sig0 = model.sigma(x_int, t_mid0)
    mu0 = (_aux_drift(sig0, model.sigma_x(x_int, t_mid0))
           if use_auxiliary else _orig_drift(sig0))
    u = _exact_step_put(x_int, K, sig0, mu0, dt)
    t_model -= dt

    # --- Steps 1..n_tau-1: standard Crank-Nicolson on the smooth field ---
    for _ in range(n_tau - 1):
        t_next = t_model - dt
        u = _cn_step(u, x_int, t_next, t_model, dt, dx,
                     model, use_auxiliary, left_bc, right_bc)
        t_model = t_next

    # x_int[half_N] = x0 exactly → direct lookup, zero interpolation error.
    return float(u[half_N])


# ------------------------------------------------------------------ #
# General backward PDE entry point                                     #
# ------------------------------------------------------------------ #

def solve_backward_pde(
    model: LocalVolModel,
    t: float,
    T: float,
    s_start: float,
    K: float,
    payoff_type: str = "put",
    config: PDEConfig = DEFAULT_CONFIG,
    use_auxiliary: bool = False,
) -> float:
    """
    Solve the backward PDE for an option value.

    Parameters
    ----------
    model : LocalVolModel
    t : float
        Evaluation time.
    T : float
        Maturity.
    s_start : float
        Starting spot (= exp(x_0)).
    K : float
        Strike.
    payoff_type : str
        'put' — European put payoff (K - S_T)+.
        'digital' — via finite-difference of put prices in K.
    config : PDEConfig
    use_auxiliary : bool
        Use auxiliary diffusion instead of original.

    Returns
    -------
    float
        Option value at (t, s_start, K).
    """
    if payoff_type == "put":
        return solve_put_price(model, t, T, s_start, K, config, use_auxiliary)
    elif payoff_type == "digital":
        return solve_digital_prob(model, t, T, s_start, K, config, use_auxiliary)
    else:
        raise ValueError(f"Unknown payoff_type {payoff_type!r}; expected 'put' or 'digital'.")


# ------------------------------------------------------------------ #
# Digital probability via finite-difference of put prices              #
# ------------------------------------------------------------------ #

def solve_digital_prob(
    model: LocalVolModel,
    t: float,
    T: float,
    s_start: float,
    K: float,
    config: PDEConfig = DEFAULT_CONFIG,
    use_auxiliary: bool = False,
) -> float:
    """
    Compute P(S_T < K | S_t = s_start) by a direct backward PDE.

    The digital payoff 1_{X_T < log K} is discontinuous, so we use the
    exact first step (see module docstring) to propagate it analytically
    for the initial sub-interval; subsequent steps use Crank-Nicolson on
    the resulting smooth field.

    Boundary conditions (stationary, independent of t < T):
        left  : u = 1  (x_min ≪ log K → certainly below K)
        right : u = 0  (x_max ≫ log K → certainly above K)

    Parameters
    ----------
    model : LocalVolModel
    t : float
    T : float
    s_start : float
    K : float
        Strike at which digital probability is evaluated.
    config : PDEConfig
    use_auxiliary : bool

    Returns
    -------
    float
        Digital probability P(S_T < K | S_t = s_start).
    """
    h = T - t
    if h <= 0.0:
        return 1.0 if s_start < K else 0.0

    x0 = np.log(s_start)
    log_K = np.log(K)

    # Grid centered exactly at x0 (same convention as put grid) so that
    # the starting-point x0 is an exact grid node (zero interpolation error).
    # For ATM (K=s), log_K = x0 is also an exact node, which is critical
    # because the exact-step kernel has infinite curvature at log_K.
    half_N = config.n_x // 2
    dx = config.half_width / (half_N + 0.5)
    x_int = x0 + dx * np.arange(-half_N, half_N + 1, dtype=np.float64)
    N = len(x_int)
    x_min = x_int[0] - dx
    x_max = x_int[-1] + dx

    # Dirichlet BCs (time-independent for digital with zero rates)
    left_bc = 1.0 if x_min < log_K else 0.0
    right_bc = 1.0 if x_max < log_K else 0.0

    # Time stepping
    n_tau = max(config.min_n_tau, int(h * config.n_tau_per_unit))
    dt = h / n_tau
    t_model = T

    # --- Step 0: exact analytical first step (eliminates Dirac-delta kink) ---
    t_next0 = t_model - dt
    t_mid0 = 0.5 * (t_model + t_next0)
    sig0 = model.sigma(x_int, t_mid0)
    if use_auxiliary:
        mu0 = _aux_drift(sig0, model.sigma_x(x_int, t_mid0))
    else:
        mu0 = _orig_drift(sig0)
    u = _exact_step_digital(x_int, log_K, sig0, mu0, dt)
    t_model = t_next0

    # --- Steps 1..n_tau-1: standard CN on the smooth field ---
    for _ in range(n_tau - 1):
        t_next = t_model - dt
        u = _cn_step(
            u, x_int, t_next, t_model, dt, dx, model, use_auxiliary,
            left_bc, right_bc,
        )
        t_model = t_next

    # x_int[half_N] = x0 exactly → direct lookup, zero interpolation error.
    return float(np.clip(u[half_N], 0.0, 1.0))


# ------------------------------------------------------------------ #
# Compute raw quantities (p_h, d_h, d̃_h) for one grid point         #
# ------------------------------------------------------------------ #

def compute_raw_quantities(
    model: LocalVolModel,
    t: float,
    s: float,
    h: float,
    config: PDEConfig = DEFAULT_CONFIG,
) -> dict[str, float]:
    """
    Compute raw quantities for one (model, t, s, h) tuple.

    Returns
    -------
    dict with keys:
        p_h       : ATM put price (original diffusion, K=s)
        d_h       : ATM digital P(S_T < s) (original diffusion)
        d_tilde_h : ATM digital P(S̃_T < s) (auxiliary diffusion)
        z_h       : half implied std from exact ATM inversion
        w_h       : ATM implied total variance
    """
    T = t + h

    # ATM put under original diffusion
    p_h = solve_put_price(model, t, T, s, s, config, use_auxiliary=False)
    # ATM digital under original diffusion
    d_h = solve_digital_prob(model, t, T, s, s, config, use_auxiliary=False)
    # ATM digital under auxiliary diffusion
    d_tilde_h = solve_digital_prob(model, t, T, s, s, config, use_auxiliary=True)

    # Exact ATM BS inversion
    z_h, w_h = bs_atm_invert(s, p_h)

    return {
        "p_h": p_h,
        "d_h": d_h,
        "d_tilde_h": d_tilde_h,
        "z_h": z_h,
        "w_h": w_h,
    }
