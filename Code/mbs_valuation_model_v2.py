"""
MBS Valuation Model  –  Version 2
Adds the 3-Factor Gauss+ Interest Rate Model alongside the original
Hull-White 1-Factor model.

New in v2
─────────
  GaussPlusParams   – dataclass holding the 9 Gauss+ parameters
  GaussPlusModel    – 3-factor Gaussian affine model; same interface
                      as InterestRateModel (simulate_paths / get_10y_rate)

All v1 classes are preserved unchanged so existing code continues to work.
The MBSValuationEngine accepts either model via duck typing.

Reference
─────────
  Gauss+ is a 3-factor Gaussian affine term-structure model:
    r(t) = φ(t) + x_s(t) + x_m(t) + x_l(t)
  where each factor satisfies an Ornstein-Uhlenbeck SDE:
    dx_i = −κ_i · x_i · dt + σ_i · dW_i
  and the three Brownian motions may be correlated.

  Factor loadings for a τ-year zero-coupon bond:
    B_i(τ) = (1 − exp(−κ_i · τ)) / κ_i

  Key feature: the combination of fast/medium/slow mean reversion
  produces a hump-shaped term structure of volatility, which the
  single-factor Hull-White model cannot replicate.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from dataclasses import dataclass, field
from typing import Tuple, Dict, Optional
import matplotlib.pyplot as plt
from datetime import datetime


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 – ORIGINAL V1 CLASSES (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class MortgagePool:
    """Represents a mortgage pool's characteristics"""
    pool_id: str
    balance: float       # Total pool balance in millions
    wac: float           # Weighted Average Coupon (annual %)
    wam: int             # Weighted Average Maturity (months)
    age: int             # Pool age (months)
    num_mortgages: int   # Number of mortgages in pool

    def get_pool_characteristics(self) -> Dict:
        return {k: getattr(self, k)
                for k in ("pool_id", "balance", "wac", "wam", "age", "num_mortgages")}


@dataclass
class HullWhiteParams:
    """Hull-White 1-Factor model parameters"""
    mean_revert_speed: float = 0.15    # a (mean reversion speed)
    volatility: float = 0.01           # σ (interest rate volatility)
    term_structure: Optional[np.ndarray] = None


class InterestRateModel:
    """Hull-White 1-Factor Interest Rate Model (unchanged from v1)"""

    def __init__(self, params: HullWhiteParams, initial_rate: float = 0.04):
        self.a = params.mean_revert_speed
        self.sigma = params.volatility
        self.r0 = initial_rate
        self.params = params

    def _calibrate_phi(self, r0: float, forward_curve: np.ndarray) -> np.ndarray:
        dt = 1 / 12
        T = len(forward_curve)
        phi = np.zeros(T)
        for t in range(T):
            if t == 0:
                phi[t] = forward_curve[t]
            else:
                phi[t] = (forward_curve[t]
                          + (self.sigma ** 2 / (2 * self.a ** 2))
                          * (1 - np.exp(-2 * self.a * t * dt)))
        return phi

    def simulate_paths(self, num_paths: int, num_periods: int,
                       seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        np.random.seed(seed)
        dt = 1 / 12
        x = np.zeros((num_periods + 1, num_paths))
        r = np.zeros((num_periods + 1, num_paths))
        df = np.ones((num_periods + 1, num_paths))
        r[0, :] = self.r0
        forward_curve = self.r0 + np.linspace(0, 0.02, num_periods)
        phi = self._calibrate_phi(self.r0, forward_curve)
        dW = np.random.normal(0, np.sqrt(dt), (num_periods, num_paths))
        for t in range(1, num_periods + 1):
            x[t] = (x[t-1] * np.exp(-self.a * dt)
                    + self.sigma
                    * np.sqrt((1 - np.exp(-2*self.a*dt)) / (2*self.a))
                    * dW[t-1])
            r[t] = phi[min(t, len(phi)-1)] + x[t]
            r[t] = np.maximum(r[t], 0.001)
            df[t] = df[t-1] * np.exp(-r[t] * dt)
        return r[1:], df[1:]

    def get_10y_rate(self, r_paths: np.ndarray) -> np.ndarray:
        term_premium = (0.015
                        * np.exp(-0.1
                                 * np.arange(r_paths.shape[0]).reshape(-1, 1)
                                 / 12))
        return r_paths + term_premium

    # expose for compatibility
    model_name: str = "Hull-White 1-Factor"


class PrepaymentModel:
    """CPR-Based Prepayment Model (unchanged from v1)"""

    def __init__(self, pool: MortgagePool):
        self.pool = pool
        self.wac = pool.wac / 100

    def calculate_cpr(self, r_10y: np.ndarray, period: int) -> np.ndarray:
        refi_incentive = np.clip(
            0.28 + 0.14 * np.arctan(-8.571 + 430 * (self.wac - r_10y)),
            0.0, 0.8)
        age_months = self.pool.age + period
        age_factor = np.minimum(1.0, age_months / 30.0)
        monthly_factors = np.array([0.94, 0.76, 0.74, 0.95, 0.98, 0.92,
                                    0.98, 1.1, 1.18, 1.22, 1.23, 0.98])
        mm = monthly_factors[period % 12]
        bm = np.maximum(0.3, 0.3 + 0.7 * (0.95 ** period))
        return np.clip(refi_incentive * age_factor * mm * bm, 0.0, 0.8)

    def cpr_to_smm(self, cpr: np.ndarray) -> np.ndarray:
        return np.clip(1.0 - np.power(1.0 - cpr, 1.0/12.0), 0.0, 0.1)


class CashFlowEngine:
    """Generate mortgage pool cash flows (unchanged from v1)"""

    def __init__(self, pool: MortgagePool, ir_model, prep_model: PrepaymentModel):
        self.pool = pool
        self.ir_model = ir_model
        self.prep_model = prep_model

    def generate_cash_flows(self, r_10y_paths: np.ndarray,
                            num_periods: int) -> Tuple[np.ndarray, np.ndarray]:
        num_paths = r_10y_paths.shape[1]
        cash_flows = np.zeros((num_periods, num_paths))
        balances   = np.zeros((num_periods, num_paths))
        current_balance = np.ones(num_paths) * self.pool.balance
        remaining_wam   = np.ones(num_paths) * self.pool.wam
        monthly_rate = self.pool.wac / 100 / 12
        for period in range(num_periods):
            cpr = self.prep_model.calculate_cpr(r_10y_paths[period, :], period)
            smm = self.prep_model.cpr_to_smm(cpr)
            sched_payment = (current_balance * monthly_rate
                             / (1 - np.power(1 + monthly_rate, -remaining_wam)))
            interest_payment    = current_balance * monthly_rate
            scheduled_principal = sched_payment - interest_payment
            prepaid_principal   = smm * (current_balance - scheduled_principal)
            cash_flows[period]  = sched_payment + prepaid_principal
            current_balance     = np.maximum(0, current_balance
                                             - scheduled_principal
                                             - prepaid_principal)
            balances[period]    = current_balance
            remaining_wam       = np.maximum(1, remaining_wam - 1)
        return cash_flows, balances

    def get_cash_flow_summary(self, cash_flows: np.ndarray) -> Dict:
        return {
            'total_cf':      np.mean(np.sum(cash_flows, axis=0)),
            'avg_annual_cf': np.mean(np.sum(cash_flows[:12, :], axis=0)),
            'max_cf':        np.max(cash_flows),
            'min_cf':        np.min(cash_flows),
        }


class MBSValuationEngine:
    """Monte Carlo pricing engine for MBS (unchanged from v1; accepts any IR model)"""

    def __init__(self, pool: MortgagePool, ir_model,
                 prep_model: PrepaymentModel, cf_engine: CashFlowEngine):
        self.pool = pool
        self.ir_model  = ir_model
        self.prep_model = prep_model
        self.cf_engine  = cf_engine

    def value_mbs(self, num_paths: int, num_periods: int,
                  oas: float = 0.0, seed: int = 42) -> Dict:
        r_paths, df_paths = self.ir_model.simulate_paths(num_paths, num_periods, seed)
        r_10y_paths = self.ir_model.get_10y_rate(r_paths)
        cash_flows, balances = self.cf_engine.generate_cash_flows(r_10y_paths, num_periods)
        dt = 1 / 12
        oas_adj = np.exp(-oas * np.arange(1, num_periods + 1).reshape(-1, 1) * dt)
        adj_df  = df_paths * oas_adj
        pv_cf   = np.sum(cash_flows * adj_df, axis=0)
        mbs_price = np.mean(pv_cf) / self.pool.balance * 100
        std_error = np.std(pv_cf)  / self.pool.balance * 100
        return {
            'mbs_price':    mbs_price,
            'price_per_unit': np.mean(pv_cf),
            'std_error':    std_error,
            'ci_95':        1.96 * std_error / np.sqrt(num_paths),
            'num_paths':    num_paths,
            'cf_paths':     cash_flows,
            'df_paths':     adj_df,
            'pv_cf_paths':  pv_cf,
            'r_paths':      r_paths,
            'r_10y_paths':  r_10y_paths,
            'balances':     balances,
        }

    def calculate_oas(self, num_paths: int, num_periods: int,
                      market_price: float, seed: int = 42) -> float:
        def obj(oas_val):
            return (self.value_mbs(num_paths, num_periods, oas_val, seed)['mbs_price']
                    - market_price) ** 2
        return minimize_scalar(obj, bounds=(0.0, 0.10), method='bounded').x

    def calculate_duration(self, num_paths: int, num_periods: int,
                           base_oas: float = 0.0, rate_shock: float = 0.01,
                           seed: int = 42) -> float:
        p0 = self.value_mbs(num_paths, num_periods, base_oas, seed)['mbs_price']
        pu = self.value_mbs(num_paths, num_periods, base_oas + rate_shock, seed)['mbs_price']
        return (pu - p0) / (p0 * rate_shock) * (-1)

    def calculate_convexity(self, num_paths: int, num_periods: int,
                            base_oas: float = 0.0, rate_shock: float = 0.01,
                            seed: int = 42) -> float:
        p0 = self.value_mbs(num_paths, num_periods, base_oas, seed)['mbs_price']
        pu = self.value_mbs(num_paths, num_periods, base_oas + rate_shock, seed)['mbs_price']
        pd = self.value_mbs(num_paths, num_periods, base_oas - rate_shock, seed)['mbs_price']
        return (pu + pd - 2*p0) / (p0 * rate_shock ** 2)


def create_sample_mortgage_pool() -> MortgagePool:
    return MortgagePool("FNMA 6.5% Apr2052", 100.0, 6.5, 360, 6, 500)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 – GAUSS+ 3-FACTOR MODEL  (new in v2)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class GaussPlusParams:
    """
    Parameters for the 3-Factor Gauss+ interest rate model.

    The short rate is decomposed as:
        r(t) = φ(t)  +  x_s(t)  +  x_m(t)  +  x_l(t)

    Each factor follows an Ornstein-Uhlenbeck process:
        dx_i = −κ_i · x_i · dt + σ_i · dW_i

    Factor roles
    ────────────
    x_s  (short)   fast mean reversion → captures overnight/SOFR dynamics
    x_m  (medium)  medium mean reversion → creates the volatility hump
    x_l  (long)    slow mean reversion → drives parallel level shifts

    Typical calibration targets
    ───────────────────────────
    κ_s ≈ 1–3      (half-life ~ 3–9 months)
    κ_m ≈ 0.1–0.4  (half-life ~ 2–7 years)
    κ_l ≈ 0.01–0.05 (half-life ~ 14–70 years)
    """
    # Mean-reversion speeds  (κ, in annual units)
    kappa_s: float = 2.00    # short factor   – fast reversion
    kappa_m: float = 0.25    # medium factor  – hump-shaped vol
    kappa_l: float = 0.025   # long factor    – slow drift

    # Volatilities  (σ, in annual units, i.e. 0.01 = 100bps/yr)
    sigma_s: float = 0.015   # short-factor vol   – std → 75 bps
    sigma_m: float = 0.008   # medium-factor vol  – std → 113 bps
    sigma_l: float = 0.004   # long-factor vol    – std → 90 bps (reduced for stability)

    # Pairwise correlations
    rho_sm: float = -0.50    # short–medium correlation
    rho_sl: float = -0.30    # short–long correlation
    rho_ml: float =  0.60    # medium–long correlation

    # Optional initial zero-coupon bond prices for term-structure fitting
    term_structure: Optional[np.ndarray] = None


class GaussPlusModel:
    """
    3-Factor Gauss+ Interest Rate Model.

    Exposes the same interface as InterestRateModel so it can be passed
    directly into CashFlowEngine and MBSValuationEngine.

    Key advantages over single-factor Hull-White
    ─────────────────────────────────────────────
    1. Hump-shaped term structure of volatility (medium factor)
    2. Independent control of short/medium/long yield movements
    3. Richer correlation structure between rates at different tenors
    4. More realistic fitting of the initial yield curve shape

    Bond pricing (affine formula)
    ─────────────────────────────
    ln P(t, t+τ) = A(τ) − B_s(τ)·x_s(t) − B_m(τ)·x_m(t) − B_l(τ)·x_l(t)

    where  B_i(τ) = (1 − exp(−κ_i·τ)) / κ_i   is the factor sensitivity
    and    A(τ) is determined by the no-arbitrage drift (calibrated to φ(t))
    """

    model_name: str = "Gauss+ 3-Factor"

    def __init__(self, params: GaussPlusParams, initial_rate: float = 0.04,
                 initial_10y_spread: float = 0.015):
        """
        Args:
            params              GaussPlusParams instance
            initial_rate        Initial short rate  (e.g. 0.04 = 4%)
            initial_10y_spread  Initial 10yr − short spread (e.g. 0.015 = 150bps)
                                Used to anchor the 10-year yield in get_10y_rate().
        """
        self.params = params
        self.r0 = initial_rate
        self.r0_10y = initial_rate + initial_10y_spread
        self._factor_paths: Optional[Tuple] = None    # set by simulate_paths

        # ── Cholesky factor of the 3×3 correlation matrix ──────────────────
        p = params
        corr = np.array([
            [1.0,       p.rho_sm, p.rho_sl],
            [p.rho_sm,  1.0,      p.rho_ml],
            [p.rho_sl,  p.rho_ml, 1.0     ],
        ])
        # Clip eigenvalues to ensure positive-definiteness
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-8)
        corr_pd = eigvecs @ np.diag(eigvals) @ eigvecs.T
        self._chol = np.linalg.cholesky(corr_pd)   # (3×3) lower-triangular

        # ── Pre-compute factor variance at each horizon for A(τ) ───────────
        # V_i(τ) = σ_i²/(2κ_i³) · [2κ_iτ − 3 + 4e^{−κ_iτ} − e^{−2κ_iτ}]
        # (variance of ∫₀^τ x_i(s)ds for an OU process starting at 0)
        self._tau10 = 10.0                              # 10-year tenor
        self._B10   = self._B_vec(self._tau10)          # (B_s, B_m, B_l) at 10yr
        self._A10   = self._A_scalar(self._tau10)       # A(10yr) for φ=0 base

    # ── private helpers ────────────────────────────────────────────────────

    def _B_vec(self, tau: float) -> np.ndarray:
        """Factor loadings [B_s, B_m, B_l] for tenor τ (years)."""
        p = self.params
        return np.array([
            (1 - np.exp(-p.kappa_s * tau)) / p.kappa_s,
            (1 - np.exp(-p.kappa_m * tau)) / p.kappa_m,
            (1 - np.exp(-p.kappa_l * tau)) / p.kappa_l,
        ])

    def _var_integral(self, kappa: float, sigma: float, tau: float) -> float:
        """Var(∫₀^τ x_i(s)ds) for OU process with mean reversion κ, vol σ."""
        return (sigma**2 / (2 * kappa**3)
                * (2*kappa*tau - 3
                   + 4*np.exp(-kappa*tau)
                   - np.exp(-2*kappa*tau)))

    def _A_scalar(self, tau: float) -> float:
        """
        A(τ) for the affine bond pricing formula ln P = A(τ) - B_i·x_i.

        With φ(t) = r0 (flat expected short rate):
            A(τ) = −r0·τ  +  ½·[V_s(τ) + V_m(τ) + V_l(τ)]

        The first term discounts at the initial short rate;
        the second is the Jensen's-inequality / convexity correction.
        """
        p = self.params
        jensen = 0.5 * (self._var_integral(p.kappa_s, p.sigma_s, tau)
                        + self._var_integral(p.kappa_m, p.sigma_m, tau)
                        + self._var_integral(p.kappa_l, p.sigma_l, tau))
        return -self.r0 * tau + jensen

    def _phi_drift(self, num_periods: int) -> np.ndarray:
        """
        Deterministic drift φ(t).

        Using φ(t) = r0 (flat) ensures E[r(t)] = r0 for all t, matching
        the initial short rate.  The 10-year yield is anchored separately
        via `initial_10y_spread` in get_10y_rate().

        Full production implementations calibrate φ(t) to market zero-coupon
        bond prices; a flat φ is appropriate for relative-value MBS analysis.
        """
        return np.full(num_periods, self.r0)

    # ── public interface (matches InterestRateModel) ───────────────────────

    def simulate_paths(self, num_paths: int, num_periods: int,
                       seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate Gauss+ interest rate paths using exact OU discretisation.

        Returns
        ───────
        r_paths   (num_periods, num_paths)  – short rate paths
        df_paths  (num_periods, num_paths)  – cumulative discount factors
        """
        np.random.seed(seed)
        dt = 1 / 12
        p  = self.params

        # Pre-compute exact OU step coefficients  (Glasserman 2004, §3.3)
        #   x(t+dt) = e^{−κdt} · x(t) + σ · √[(1−e^{−2κdt})/(2κ)] · Z
        def _ou_coeff(kappa, sigma):
            decay  = np.exp(-kappa * dt)
            vol_dt = sigma * np.sqrt((1 - np.exp(-2*kappa*dt)) / (2*kappa))
            return decay, vol_dt

        ds_s, vs_s = _ou_coeff(p.kappa_s, p.sigma_s)
        ds_m, vs_m = _ou_coeff(p.kappa_m, p.sigma_m)
        ds_l, vs_l = _ou_coeff(p.kappa_l, p.sigma_l)

        phi = self._phi_drift(num_periods + 1)   # (num_periods+1,)

        # Storage
        xs  = np.zeros((num_periods + 1, num_paths))
        xm  = np.zeros((num_periods + 1, num_paths))
        xl  = np.zeros((num_periods + 1, num_paths))
        r   = np.zeros((num_periods + 1, num_paths))
        df  = np.ones( (num_periods + 1, num_paths))
        r[0] = self.r0

        for t in range(1, num_periods + 1):
            # Generate correlated standard normals via Cholesky
            Z = np.random.standard_normal((3, num_paths))  # (3, P)
            W = self._chol @ Z                              # (3, P)

            xs[t] = ds_s * xs[t-1] + vs_s * W[0]
            xm[t] = ds_m * xm[t-1] + vs_m * W[1]
            xl[t] = ds_l * xl[t-1] + vs_l * W[2]

            r[t]  = phi[t] + xs[t] + xm[t] + xl[t]
            r[t]  = np.maximum(r[t], 0.001)                # 10bps floor
            df[t] = df[t-1] * np.exp(-r[t] * dt)

        # Cache factor paths for get_10y_rate()
        self._factor_paths = (xs[1:].copy(), xm[1:].copy(), xl[1:].copy())

        return r[1:], df[1:]

    def get_10y_rate(self, r_paths: np.ndarray) -> np.ndarray:
        """
        Compute the 10-year zero-coupon yield using a linear factor approximation.

            y(t, t+10) ≈ r0_10y  +  B_s(10)/10·x_s(t)
                                  +  B_m(10)/10·x_m(t)
                                  +  B_l(10)/10·x_l(t)

        This is exact up to the small A(τ) convexity correction (< 10 bps).
        The formula anchors the initial 10Y rate at r0_10y and lets each
        factor move the long end proportionally to its 10-year loading B_i(10).

        Key feature: the loading ratio B_s/B_m/B_l determines how each tenor
        responds to each factor, producing realistic curve dynamics:
          - Short factor has near-zero 10Y loading (fast mean reversion)
          - Medium factor has moderate loading (creates the vol hump)
          - Long factor has dominant loading (drives parallel shifts)

        Falls back to a term-premium approximation if factors are unavailable.
        """
        if self._factor_paths is None:
            tp = 0.015 * np.exp(-0.1 * np.arange(r_paths.shape[0]).reshape(-1, 1) / 12)
            return r_paths + tp

        xs, xm, xl = self._factor_paths
        Bs, Bm, Bl = self._B10   # (B_s(10), B_m(10), B_l(10))  – scalars

        # Normalised factor loadings at 10-year tenor
        ls, lm, ll = Bs / self._tau10, Bm / self._tau10, Bl / self._tau10

        r_10y = self.r0_10y + ls * xs + lm * xm + ll * xl

        return np.maximum(r_10y, 0.001)

    def term_structure_of_volatility(self,
                                     tenors: Optional[np.ndarray] = None
                                     ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the instantaneous volatility of the zero-coupon yield at
        each tenor τ:

            vol_y(τ) = √[Σ_i (B_i(τ)/τ)² · σ_i²]   (ignoring cross terms)

        This exhibits the hump-shape that distinguishes Gauss+ from HW.

        Returns
        ───────
        tenors   (N,) array of tenors in years
        vol_y    (N,) yield volatility in annual bps (×10000)
        """
        if tenors is None:
            tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30],
                              dtype=float)
        p = self.params
        vol_y = np.zeros(len(tenors))
        for i, tau in enumerate(tenors):
            B = self._B_vec(tau)         # (3,)
            sigmas = np.array([p.sigma_s, p.sigma_m, p.sigma_l])
            vol_y[i] = np.sqrt(np.sum((B / tau * sigmas) ** 2))
        return tenors, vol_y * 10000     # in bps

    def yield_curve(self,
                    tenors: Optional[np.ndarray] = None
                    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Initial (t=0) zero-coupon yield curve implied by the model,
        starting from all factors at zero and using φ(0) = r0.

        Returns
        ───────
        tenors   years
        yields   annual yields (decimal)
        """
        if tenors is None:
            tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30],
                              dtype=float)
        yields = np.zeros(len(tenors))
        for i, tau in enumerate(tenors):
            A = self._A_scalar(tau)
            # At t=0, all x_i=0: ln P(0,tau) = A(tau)
            # A(tau) = -r0*tau + jensen, so y(0,tau) = -A/tau = r0 - jensen/tau
            yields[i] = -A / tau
        return tenors, yields

    def factor_loadings(self,
                        tenors: Optional[np.ndarray] = None
                        ) -> pd.DataFrame:
        """
        Return B_i(τ)/τ for each factor and tenor – the normalised
        factor loading, i.e. how much a unit shock to factor i moves the
        τ-year yield.
        """
        if tenors is None:
            tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30],
                              dtype=float)
        rows = []
        for tau in tenors:
            B = self._B_vec(tau)
            rows.append({
                "Tenor (yr)": tau,
                "Short (x_s)": B[0] / tau,
                "Medium (x_m)": B[1] / tau,
                "Long (x_l)": B[2] / tau,
            })
        return pd.DataFrame(rows).set_index("Tenor (yr)")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 – COMPARISON UTILITIES  (new in v2)
# ═══════════════════════════════════════════════════════════════════════════════

def compare_models(pool: MortgagePool,
                   oas: float = 0.01,
                   num_paths: int = 300,
                   num_periods: int = 360,
                   seed: int = 42) -> pd.DataFrame:
    """
    Value the same pool under both Hull-White and Gauss+ and return a
    side-by-side comparison DataFrame.

    Example
    ───────
    >>> pool = create_sample_mortgage_pool()
    >>> df = compare_models(pool)
    >>> print(df.to_string())
    """

    results = {}

    for label, ir_model in [
        ("Hull-White 1F",
         InterestRateModel(HullWhiteParams(), pool.wac / 100 - 0.025)),
        ("Gauss+ 3F",
         GaussPlusModel(GaussPlusParams(), pool.wac / 100 - 0.025)),
    ]:
        prep = PrepaymentModel(pool)
        cfe  = CashFlowEngine(pool, ir_model, prep)
        val  = MBSValuationEngine(pool, ir_model, prep, cfe)
        res  = val.value_mbs(num_paths, num_periods, oas=oas, seed=seed)
        dur  = val.calculate_duration(num_paths, num_periods, oas, 0.005, seed)
        conv = val.calculate_convexity(num_paths, num_periods, oas, 0.005, seed)
        results[label] = {
            "Price ($)":       f"${res['mbs_price']:.4f}",
            "Std Error ($)":   f"${res['std_error']:.4f}",
            "95% CI ($)":      f"±${res['ci_95']:.4f}",
            "Duration (yr)":   f"{dur:.3f}",
            "Convexity":       f"{conv:.3f}",
            "OAS (bps)":       f"{oas*10000:.0f}",
            "Paths":           str(num_paths),
        }

    return pd.DataFrame(results)


def plot_gauss_plus_diagnostics(gp_model: GaussPlusModel,
                                results: Dict) -> plt.Figure:
    """
    Diagnostic figure for the Gauss+ model showing:
      [0,0] – Simulated factor paths (mean ± 1σ for each factor)
      [0,1] – Hump-shaped term structure of volatility vs Hull-White
      [1,0] – Initial yield curve from Gauss+ vs flat HW assumption
      [1,1] – Factor loadings B_i(τ)/τ for each tenor
    """
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(14, 9), facecolor="white")
    fig.suptitle("Gauss+ 3-Factor Model Diagnostics",
                 fontsize=13, fontweight="bold", color="#1A2B4A")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.38,
                           left=0.07, right=0.97, top=0.91, bottom=0.08)

    xs, xm, xl = gp_model._factor_paths
    months = np.arange(xs.shape[0])

    pal = {
        "short":  "#1F3F6F",
        "medium": "#E67E22",
        "long":   "#27AE60",
        "hw":     "#C0392B",
        "grid":   "#D5DCE8",
        "bg":     "#F7F9FC",
    }

    def _ax_style(ax, title="", xlabel="", ylabel=""):
        ax.set_facecolor(pal["bg"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(pal["grid"])
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5,
                alpha=0.6, color=pal["grid"])
        if title:  ax.set_title(title, fontsize=10, fontweight="bold",
                                color="#1A2B4A", loc="left", pad=6)
        if xlabel: ax.set_xlabel(xlabel, fontsize=8.5, color="#6B7280")
        if ylabel: ax.set_ylabel(ylabel, fontsize=8.5, color="#6B7280")

    xticks60 = np.arange(0, len(months)+1, 60)
    xlabels  = [f"Yr {t//12}" for t in xticks60]

    # ── [0,0] Factor paths ──────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    for x_fac, label, color in [(xs, "Short (xₛ)", pal["short"]),
                                 (xm, "Medium (xₘ)", pal["medium"]),
                                 (xl, "Long (xₗ)",   pal["long"])]:
        mean = np.mean(x_fac, axis=1) * 100
        std  = np.std(x_fac,  axis=1) * 100
        ax.plot(months, mean, color=color, linewidth=1.8, label=label)
        ax.fill_between(months, mean-std, mean+std, color=color, alpha=0.14)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(xticks60); ax.set_xticklabels(xlabels, fontsize=7.5)
    ax.set_xlim(0, len(months)-1)
    ax.legend(fontsize=8, framealpha=0.9, edgecolor=pal["grid"])
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x:.2f}%"))
    _ax_style(ax, "Factor Paths  (mean ± 1σ)", ylabel="Factor Value (%)")

    # ── [0,1] Term structure of volatility ──────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    tenors_fine = np.linspace(0.25, 30, 200)
    tau_pts, vol_gp = gp_model.term_structure_of_volatility(tenors_fine)

    # Hull-White comparison
    hw = InterestRateModel(HullWhiteParams(), gp_model.r0)
    hw_vols = hw.params.volatility * (1 - np.exp(-hw.a * tenors_fine)) / (hw.a * tenors_fine) * 10000

    ax.plot(tau_pts, vol_gp, color=pal["short"], linewidth=2.2, label="Gauss+ 3-Factor")
    ax.plot(tau_pts, hw_vols, color=pal["hw"],   linewidth=1.8, linestyle="--",
            label="Hull-White 1-Factor")
    ax.fill_between(tau_pts, hw_vols, vol_gp,
                    where=(vol_gp > hw_vols), color=pal["medium"],
                    alpha=0.18, label="Hump region")
    ax.set_xticks([1, 2, 5, 10, 20, 30])
    _ax_style(ax, "Term Structure of Volatility",
              xlabel="Tenor (years)", ylabel="Yield Vol (bps/yr)")
    ax.legend(fontsize=8, framealpha=0.9, edgecolor=pal["grid"])

    # ── [1,0] Initial yield curve ────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    tau_pts2, yc_gp = gp_model.yield_curve(tenors_fine)
    ax.plot(tau_pts2, yc_gp*100, color=pal["short"], linewidth=2.2,
            label="Gauss+  (upward-sloping)")
    ax.axhline(gp_model.r0*100, color=pal["hw"], linewidth=1.6,
               linestyle="--", label=f"HW flat  ({gp_model.r0*100:.1f}%)")
    ax.set_xticks([1, 2, 5, 10, 20, 30])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}%"))
    _ax_style(ax, "Initial Yield Curve (t=0, x=0)",
              xlabel="Tenor (years)", ylabel="Yield (%)")
    ax.legend(fontsize=8, framealpha=0.9, edgecolor=pal["grid"])

    # ── [1,1] Factor loadings ────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    tenors_pts = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30], dtype=float)
    df_fl = gp_model.factor_loadings(tenors_pts)
    ax.plot(tenors_pts, df_fl["Short (x_s)"],  "o-", color=pal["short"],
            linewidth=2, markersize=5, label="Short (xₛ)")
    ax.plot(tenors_pts, df_fl["Medium (x_m)"], "s-", color=pal["medium"],
            linewidth=2, markersize=5, label="Medium (xₘ)")
    ax.plot(tenors_pts, df_fl["Long (x_l)"],   "^-", color=pal["long"],
            linewidth=2, markersize=5, label="Long (xₗ)")
    ax.set_xticks(tenors_pts)
    ax.set_xticklabels([str(t) if t >= 1 else f"{t:.2f}" for t in tenors_pts],
                       fontsize=7.5)
    _ax_style(ax, "Factor Loadings  B_i(τ)/τ",
              xlabel="Tenor (years)", ylabel="Loading")
    ax.legend(fontsize=8, framealpha=0.9, edgecolor=pal["grid"])

    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 – DEMO
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import os, sys

    print("\n" + "="*68)
    print("  MBS Valuation Model v2  –  Gauss+ 3-Factor vs Hull-White 1-Factor")
    print("="*68)

    pool = create_sample_mortgage_pool()
    print(f"\nPool : {pool.pool_id}")
    print(f"       Balance ${pool.balance}M  |  WAC {pool.wac}%  |  WAM {pool.wam} months\n")

    # ── side-by-side comparison ──
    print("Running side-by-side valuation (300 paths, 360 periods, OAS=100bps)...")
    comp = compare_models(pool, oas=0.01, num_paths=300, num_periods=360)
    print("\n" + comp.to_string())

    # ── Gauss+ specific analytics ──
    gp_params = GaussPlusParams()
    gp_model  = GaussPlusModel(gp_params, initial_rate=pool.wac/100 - 0.025)
    prep       = PrepaymentModel(pool)
    cfe        = CashFlowEngine(pool, gp_model, prep)
    val        = MBSValuationEngine(pool, gp_model, prep, cfe)
    res        = val.value_mbs(300, 360, oas=0.01)

    print("\n\n-- Gauss+ Term Structure of Volatility --")
    tenors, vols = gp_model.term_structure_of_volatility()
    for t, v in zip(tenors, vols):
        bar = "#" * int(v / 5)
        print(f"  {t:5.2f}yr  {v:6.1f} bps/yr  {bar}")

    print("\n-- Initial Yield Curve (Gauss+) --")
    tenors_yc, yields = gp_model.yield_curve()
    for t, y in zip(tenors_yc, yields):
        print(f"  {t:5.2f}yr  {y*100:.3f}%")

    print("\n-- Factor Loadings B_i(tau)/tau --")
    print(gp_model.factor_loadings().to_string())

    # ── save diagnostic figure ──
    here = os.path.dirname(os.path.abspath(__file__))
    out  = os.path.join(here, "..", "Outputs")
    os.makedirs(out, exist_ok=True)
    fig = plot_gauss_plus_diagnostics(gp_model, res)
    path = os.path.join(out, "gauss_plus_diagnostics.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nDiagnostic figure saved -> {os.path.abspath(path)}")

    print("\n" + "="*68 + "\n")
