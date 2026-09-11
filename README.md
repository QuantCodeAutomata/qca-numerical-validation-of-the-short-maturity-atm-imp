# Numerical Validation of the Short-Maturity ATM Implied-Volatility Skew and SSR Limits under Local Volatility

## Overview

This repository provides a fully self-contained, synthetic numerical implementation to validate two theorems from the short-maturity local-volatility literature:

**Experiment 1** — ATM implied-volatility log-strike skew limit:
$$\lim_{h \downarrow 0} S_h(t,s) = \tfrac{1}{2}\, s\, v_s(s,t)$$

**Experiment 2** — Skew stickiness ratio (SSR) limit:
$$\lim_{h \downarrow 0} R_h(t,s) = \frac{X_h}{Y_h} = 2$$

No empirical market data are used. All quantities are computed from four synthetic local-volatility models solved via a backward PDE Crank-Nicolson scheme in log-price space.

---

## Repository Structure

```
├── src/
│   ├── models.py        # M0-M3 local volatility models + analytic derivatives
│   ├── bs_utils.py      # Exact ATM Black-Scholes inversion, X/Y/skew/SSR helpers
│   ├── pde_solver.py    # Backward Kolmogorov PDE (Crank-Nicolson, SciPy banded)
│   └── diagnostics.py   # Asymptotic analysis, extrapolation, success checks
├── exp/
│   ├── exp1_skew_limit.py   # Experiment 1 runner
│   └── exp2_ssr_limit.py    # Experiment 2 runner
├── tests/               # pytest suite
├── data/                # Synthetic data (no market data)
├── results/             # Output tables, plots, RESULTS.md
├── requirements.txt
└── README.md
```

---

## Models

| ID | Formula | Notes |
|----|---------|-------|
| M0 | `v(s,t) = 0.20 + 0.05 tanh(log s)` | Time-independent control |
| M1 | `v(s,t) = 0.20 + 0.05 tanh(log s) + 0.03 sin(πt)` | Explicit time dependence |
| M2 | `v(s,t) = b(t)/(1+x²) + 0.03(1+tanh(x))`, `x=log s` | No global uniform lower bound |
| M3 | `v(s,t) = 0.20` | Flat vol, edge case: skew=0, SSR undefined |

---

## Methodology

### PDE Setup (log-space)
- **Original diffusion**: `dX_u = -(½)σ² du + σ dB_u`
- **Auxiliary diffusion**: `dX̃_u = [(½)σ² + σ σ_x] du + σ dB̃_u`
- Domain: `[x₀ - 2.5, x₀ + 2.5]`, 600 interior points, Crank-Nicolson scheme
- Digital probabilities via finite-difference of put prices in strike (smooth payoffs only)

### Key Paper Identities
- `Y_h = d_h − Φ(z_h) = d_h − (p_h/s + 1)/2`
- `X_h = d_h − d̃_h − p_h/s`
- Skew: `S_h = Y_h / [√h φ(z_h)]`
- SSR: `R_h = X_h / Y_h`

### Experiment Grid
- Times `t ∈ {0, 0.25, 0.50}`
- Spots `s ∈ {exp(-0.25), 1, exp(0.25)}`
- Maturity gaps `h ∈ {2⁻⁴, 2⁻⁵, …, 2⁻¹⁰}`

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running Experiments

```bash
# Experiment 1: ATM skew limit
python exp/exp1_skew_limit.py

# Experiment 2: SSR limit
python exp/exp2_ssr_limit.py

# Tests
pytest tests/ -v
```

---

## Results

See [`results/RESULTS.md`](results/RESULTS.md) for a full summary of numerical findings including tables and links to plots.

---

## Key Findings

- **Exp 1**: For models M0, M1, M2 the ATM skew `S_h` converges to `(1/2) s v_s(s,t)` as `h → 0`, confirmed for time-dependent and non-uniformly elliptic specifications.
- **Exp 2**: The SSR `R_h = X_h/Y_h` converges to 2 for all models with nonzero `v_s`, including explicitly time-dependent (M1) and non-uniformly elliptic (M2) cases.
- **M3 (edge case)**: Flat volatility yields `S_h → 0` and SSR undefined, as expected by the theorem.
