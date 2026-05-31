"""
MBS Valuation - Enhanced Figures & Visualizations
Professional-grade charts for MBS analysis and presentation

Figures produced:
  1. Interest Rate Fan Chart          – short-rate & 10Y percentile bands
  2. Cash Flow Decomposition          – interest / sched. principal / prepayment stacked
  3. OAS Price & Convexity Analytics  – price-OAS curve, duration, convexity comparison
  4. Monte Carlo Price Distribution   – histogram + KDE, VaR percentiles
  5. Prepayment Dynamics              – CPR components, seasonal pattern, burnout
  6. Scenario Analysis                – rate shock price impacts
  7. Master Dashboard                 – all key outputs in one 3×3 grid
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy import stats
import seaborn as sns

warnings.filterwarnings("ignore")

# ── allow running this file from any working directory ──────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from mbs_valuation_model import (
    MortgagePool, HullWhiteParams, InterestRateModel,
    PrepaymentModel, CashFlowEngine, MBSValuationEngine,
    create_sample_mortgage_pool,
)
from mbs_analysis import MBSAnalysis

# ═══════════════════════════════════════════════════════════════════════════════
# STYLE CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

PAL = {
    "navy":    "#1F3F6F",
    "red":     "#C0392B",
    "steel":   "#2980B9",
    "amber":   "#E67E22",
    "green":   "#27AE60",
    "purple":  "#8E44AD",
    "gray":    "#7F8C8D",
    "bg":      "#F7F9FC",
    "panel":   "#EBF0F7",
    "grid":    "#D5DCE8",
    "pos":     "#27AE60",
    "neg":     "#C0392B",
}

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ── helpers ─────────────────────────────────────────────────────────────────

def _fmt_pct(x, _=None):  return f"{x:.1f}%"
def _fmt_bps(x, _=None):  return f"{x:.0f}"
def _fmt_dollar(x, _=None): return f"${x:.2f}"
def _fmt_dollarM(x, _=None): return f"${x:.3f}M"


def _style_ax(ax, title="", sub="", xlabel="", ylabel="",
              pct_y=False, dollar_y=False, grid_x=False):
    """Apply consistent professional finish to an axes object."""
    ax.set_facecolor(PAL["bg"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(PAL["grid"])
    ax.tick_params(colors="#374151", labelsize=8.5)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.55, alpha=0.7, color=PAL["grid"])
    if grid_x:
        ax.grid(True, axis="x", linestyle="--", linewidth=0.55, alpha=0.5, color=PAL["grid"])
    if title:
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1A2B4A", pad=6,
                     loc="left")
    if sub:
        ax.text(0, 1.01, sub, transform=ax.transAxes, fontsize=8.2,
                color=PAL["gray"], va="bottom")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.5, color=PAL["gray"], labelpad=4)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5, color=PAL["gray"], labelpad=4)
    if pct_y:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_pct))
    if dollar_y:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dollar))


def _pool_stamp(ax, pool, results, loc="lower right"):
    """Add a small pool-info annotation box to an axes."""
    txt = (f"{pool.pool_id}\n"
           f"Bal: ${pool.balance:.0f}M | WAC: {pool.wac:.1f}% | WAM: {pool.wam}m\n"
           f"Price: ${results['mbs_price']:.3f} | σ: ${results['std_error']:.3f}")
    kwargs = dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=PAL["grid"],
                  alpha=0.88)
    if loc == "lower right":
        ax.text(0.98, 0.03, txt, transform=ax.transAxes, fontsize=7.2,
                va="bottom", ha="right", family="monospace", bbox=kwargs)
    else:
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, fontsize=7.2,
                va="top", ha="left", family="monospace", bbox=kwargs)


def _fan_fill(ax, x, paths, color, percentiles=((5, 95), (15, 85), (25, 75))):
    """Draw a fan chart (multiple alpha-filled percentile bands)."""
    alphas = [0.12, 0.18, 0.25]
    for (lo, hi), alpha in zip(percentiles, alphas):
        ax.fill_between(x,
                        np.percentile(paths, lo, axis=1),
                        np.percentile(paths, hi, axis=1),
                        color=color, alpha=alpha)
    # median
    ax.plot(x, np.median(paths, axis=1), color=color, linewidth=2.0, label="Median")
    # mean
    ax.plot(x, np.mean(paths, axis=1), color=color, linewidth=1.2,
            linestyle="--", alpha=0.8, label="Mean")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN FIGURES CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class MBSFigures:
    """
    Professional visualization suite for MBS valuation results.

    Usage:
        analysis = MBSAnalysis(pool, num_paths=300)
        figs = MBSFigures(analysis)
        figs.save_all("outputs/")          # saves all 7 figures
        plt.show()                          # or display interactively
    """

    def __init__(self, analysis: MBSAnalysis, oas: float = 0.01):
        self.analysis = analysis
        self.pool = analysis.pool
        self._oas = oas
        self._ensure_results()

    # ── setup ────────────────────────────────────────────────────────────────

    def _ensure_results(self):
        if self.analysis.valuation_results is None:
            self.analysis.run_base_case_valuation(oas=self._oas)
        if self.analysis.sensitivity_results is None:
            self.analysis.analyze_interest_rate_sensitivity()

    @property
    def _res(self):
        return self.analysis.valuation_results

    @property
    def _months(self):
        return np.arange(self._res["r_paths"].shape[0])

    # ─────────────────────────────────────────────────────────────────────────
    # FIG 1 – INTEREST RATE FAN CHART
    # ─────────────────────────────────────────────────────────────────────────

    def fig_rate_fan_chart(self) -> plt.Figure:
        """
        Fan chart of simulated interest rate paths.
        Shows median, mean, and percentile bands (5th–95th, 15th–85th, 25th–75th).
        """
        r_short = self._res["r_paths"] * 100          # → percent
        r_10y   = self._res["r_10y_paths"] * 100
        months  = self._months

        fig, axes = plt.subplots(2, 1, figsize=(13, 9), facecolor="white",
                                 gridspec_kw={"hspace": 0.38})
        fig.suptitle("Interest Rate Fan Chart  —  Hull-White 1-Factor Simulation",
                     fontsize=13, fontweight="bold", color="#1A2B4A", y=0.97)

        # ── short rate ──
        ax = axes[0]
        _fan_fill(ax, months, r_short, PAL["navy"])
        _style_ax(ax, title="Short Rate (Fed Funds Proxy)",
                  ylabel="Rate (%)", pct_y=False)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))
        # add sample paths (thin, transparent)
        n_sample = min(40, r_short.shape[1])
        for i in range(n_sample):
            ax.plot(months, r_short[:, i], color=PAL["navy"], alpha=0.06, linewidth=0.6)
        # percentile legend patches
        legend_items = [
            mpatches.Patch(color=PAL["navy"], alpha=0.37, label="25th–75th pct"),
            mpatches.Patch(color=PAL["navy"], alpha=0.30, label="15th–85th pct"),
            mpatches.Patch(color=PAL["navy"], alpha=0.19, label="5th–95th pct"),
            Line2D([0], [0], color=PAL["navy"], lw=2, label="Median"),
            Line2D([0], [0], color=PAL["navy"], lw=1.2, ls="--", alpha=0.8, label="Mean"),
        ]
        ax.legend(handles=legend_items, fontsize=7.8, loc="upper right",
                  framealpha=0.8, edgecolor=PAL["grid"])
        ax.set_xlim(0, len(months) - 1)

        # ── 10-year rate ──
        ax = axes[1]
        _fan_fill(ax, months, r_10y, PAL["steel"])
        _style_ax(ax, title="10-Year Rate (Mortgage Benchmark)",
                  xlabel="Month", ylabel="Rate (%)")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))
        for i in range(n_sample):
            ax.plot(months, r_10y[:, i], color=PAL["steel"], alpha=0.06, linewidth=0.6)
        ax.legend(handles=legend_items, fontsize=7.8, loc="upper right",
                  framealpha=0.8, edgecolor=PAL["grid"])
        ax.set_xlim(0, len(months) - 1)

        # year labels on x-axis
        for ax_ in axes:
            xticks = np.arange(0, len(months) + 1, 60)
            ax_.set_xticks(xticks)
            ax_.set_xticklabels([f"Yr {t//12}" for t in xticks])

        _pool_stamp(axes[0], self.pool, self._res)
        return fig

    # ─────────────────────────────────────────────────────────────────────────
    # FIG 2 – CASH FLOW DECOMPOSITION
    # ─────────────────────────────────────────────────────────────────────────

    def fig_cashflow_decomposition(self) -> plt.Figure:
        """
        Stacked area chart decomposing cash flows into:
        interest / scheduled principal / prepaid principal.
        Bottom panel shows outstanding balance with CPR overlay.
        """
        cf_paths  = self._res["cf_paths"]
        balances  = self._res["balances"]
        num_periods, num_paths = cf_paths.shape

        # Reconstruct beginning-of-period balance
        init_bal   = np.ones((1, num_paths)) * self.pool.balance
        beg_bal    = np.vstack([init_bal, balances[:-1]])     # (T, P)

        monthly_rate = self.pool.wac / 100 / 12
        interest_paths = beg_bal * monthly_rate                # (T, P)
        principal_paths = cf_paths - interest_paths            # (T, P) – sched + prepaid

        # Approximate scheduled vs prepaid via balance delta
        total_principal_paid = beg_bal - balances              # (T, P)
        prepaid_paths   = np.maximum(0, principal_paths - total_principal_paid)
        sched_paths     = np.maximum(0, total_principal_paid - (beg_bal * monthly_rate))

        # Mean across paths
        mean_interest = np.mean(interest_paths, axis=1)
        mean_sched    = np.maximum(0, np.mean(total_principal_paid, axis=1) - 0)
        mean_prepaid  = np.maximum(0, np.mean(cf_paths, axis=1) - mean_interest - mean_sched)
        mean_balance  = np.mean(balances, axis=1)

        # CPR (on mean 10Y path)
        mean_10y = np.mean(self._res["r_10y_paths"], axis=1)
        cprs = np.array([
            self.analysis.prep_model.calculate_cpr(
                mean_10y[p:p+1], p)[0] * 100
            for p in range(num_periods)
        ])

        months = self._months
        fig, axes = plt.subplots(2, 1, figsize=(14, 10), facecolor="white",
                                 gridspec_kw={"hspace": 0.40})
        fig.suptitle("Cash Flow Decomposition & Pool Balance",
                     fontsize=13, fontweight="bold", color="#1A2B4A", y=0.97)

        # ── stacked cash flows ──
        ax = axes[0]
        ax.stackplot(months,
                     mean_interest,
                     mean_sched,
                     mean_prepaid,
                     colors=[PAL["navy"], PAL["steel"], PAL["amber"]],
                     alpha=0.82,
                     labels=["Interest", "Scheduled Principal", "Prepaid Principal"])
        _style_ax(ax, title="Monthly Cash Flow Breakdown",
                  ylabel="Cash Flow ($M)")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dollarM))
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9,
                  edgecolor=PAL["grid"])
        ax.set_xlim(0, num_periods - 1)
        xticks = np.arange(0, num_periods + 1, 60)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"Yr {t//12}" for t in xticks])

        # ── balance + CPR ──
        ax2 = axes[1]
        ax2.fill_between(months, 0, mean_balance, alpha=0.30, color=PAL["steel"])
        ax2.plot(months, mean_balance, color=PAL["navy"], linewidth=2.2,
                 label="Outstanding Balance (left)")
        _style_ax(ax2, title="Outstanding Balance  &  Conditional Prepayment Rate (CPR)",
                  xlabel="Month", ylabel="Balance ($M)")
        ax2.set_xlim(0, num_periods - 1)
        ax2.set_xticks(xticks)
        ax2.set_xticklabels([f"Yr {t//12}" for t in xticks])

        ax_cpr = ax2.twinx()
        ax_cpr.plot(months, cprs, color=PAL["amber"], linewidth=1.6,
                    linestyle="-.", label="CPR % (right)")
        ax_cpr.set_ylabel("CPR (%)", fontsize=8.5, color=PAL["amber"], labelpad=4)
        ax_cpr.tick_params(axis="y", colors=PAL["amber"], labelsize=8)
        ax_cpr.set_ylim(0, max(cprs) * 1.3)
        ax_cpr.spines["top"].set_visible(False)

        # combined legend
        lines2, labels2 = ax2.get_legend_handles_labels()
        lines_cpr, labels_cpr = ax_cpr.get_legend_handles_labels()
        ax2.legend(lines2 + lines_cpr, labels2 + labels_cpr,
                   loc="upper right", fontsize=8.5, framealpha=0.9,
                   edgecolor=PAL["grid"])

        _pool_stamp(axes[0], self.pool, self._res)
        return fig

    # ─────────────────────────────────────────────────────────────────────────
    # FIG 3 – OAS PRICE & CONVEXITY ANALYTICS
    # ─────────────────────────────────────────────────────────────────────────

    def fig_oas_price_analytics(self) -> plt.Figure:
        """
        Three-panel figure:
          Left  – Price-OAS curve with duration tangent at base OAS
          Centre – Duration vs OAS (shows extension risk)
          Right  – Convexity comparison: MBS vs hypothetical bullet bond
        """
        sens = self.analysis.sensitivity_results
        oas_bps = sens["oas_levels"] * 100
        prices  = sens["prices"]

        # compute effective duration at each OAS level
        n_paths = self.analysis.num_paths
        durations = []
        convexities = []
        for oas in sens["oas_levels"]:
            d = self.analysis.valuation_engine.calculate_duration(
                n_paths, 360, base_oas=oas, rate_shock=0.005)
            c = self.analysis.valuation_engine.calculate_convexity(
                n_paths, 360, base_oas=oas, rate_shock=0.005)
            durations.append(d)
            convexities.append(c)

        durations   = np.array(durations)
        convexities = np.array(convexities)

        # bullet bond for comparison (modified duration ≈ constant)
        bullet_dur = durations[len(durations)//2]  # assume flat bullet
        bullet_conv = +bullet_dur ** 2 / 100       # approximate positive convexity

        fig, axes = plt.subplots(1, 3, figsize=(16, 6), facecolor="white",
                                 gridspec_kw={"wspace": 0.38})
        fig.suptitle("OAS / Price Analytics  —  Duration & Convexity Profile",
                     fontsize=13, fontweight="bold", color="#1A2B4A", y=1.01)

        # ── panel 1: price-OAS ──
        ax = axes[0]
        ax.plot(oas_bps, prices, marker="o", color=PAL["navy"],
                linewidth=2.5, markersize=6, zorder=3, label="MBS Price")

        # tangent line at base OAS (show negative convexity visually)
        base_idx = 2  # OAS=10 bps (index 2 in 0,5,10,15,20,30,50)
        p0   = prices[base_idx]
        d0   = durations[base_idx]
        oas0 = oas_bps[base_idx]
        tangent = p0 - d0 * (oas_bps - oas0) / 100
        ax.plot(oas_bps, tangent, linestyle="--", color=PAL["red"],
                linewidth=1.4, alpha=0.8, label=f"Duration Approx (D={d0:.1f}yr)")
        ax.fill_between(oas_bps, prices, tangent,
                        where=(prices < tangent),
                        color=PAL["red"], alpha=0.12, label="Convexity Shortfall")

        for x, y in zip(oas_bps, prices):
            ax.annotate(f"${y:.2f}", xy=(x, y), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=7,
                        color="#1A2B4A")
        _style_ax(ax, title="Price vs. OAS",
                  xlabel="OAS (bps)", ylabel="Price ($ per $100 par)",
                  dollar_y=True)
        ax.legend(fontsize=7.8, framealpha=0.9, edgecolor=PAL["grid"])

        # ── panel 2: duration vs OAS ──
        ax = axes[1]
        ax.plot(oas_bps, durations, marker="s", color=PAL["steel"],
                linewidth=2.2, markersize=6, label="Effective Duration")
        ax.axhline(bullet_dur, color=PAL["gray"], linewidth=1.2,
                   linestyle=":", label=f"Bullet Bond ≈ {bullet_dur:.1f} yr")
        _style_ax(ax, title="Effective Duration vs. OAS",
                  xlabel="OAS (bps)", ylabel="Duration (years)")
        ax.legend(fontsize=7.8, framealpha=0.9, edgecolor=PAL["grid"])
        ax.fill_between(oas_bps, durations, bullet_dur,
                        where=(durations > bullet_dur),
                        color=PAL["amber"], alpha=0.18, label="Extension Risk")

        for x, y in zip(oas_bps, durations):
            ax.annotate(f"{y:.1f}", xy=(x, y), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=7)

        # ── panel 3: convexity ──
        ax = axes[2]
        ax.bar(oas_bps - 1.5, convexities, width=3, color=PAL["navy"],
               alpha=0.78, label="MBS Convexity")
        ax.bar(oas_bps + 1.5, [bullet_conv]*len(oas_bps), width=3,
               color=PAL["green"], alpha=0.65, label=f"Bullet ≈ +{bullet_conv:.1f}")
        ax.axhline(0, color="black", linewidth=0.8)
        _style_ax(ax, title="Effective Convexity vs. OAS",
                  xlabel="OAS (bps)", ylabel="Convexity")
        ax.legend(fontsize=7.8, framealpha=0.9, edgecolor=PAL["grid"])
        ax.set_xticks(oas_bps)

        for ax_ in axes:
            ax_.set_facecolor(PAL["bg"])
            ax_.spines[["top", "right"]].set_visible(False)
            ax_.spines[["left", "bottom"]].set_color(PAL["grid"])

        return fig

    # ─────────────────────────────────────────────────────────────────────────
    # FIG 4 – MONTE CARLO PRICE DISTRIBUTION
    # ─────────────────────────────────────────────────────────────────────────

    def fig_mc_price_distribution(self) -> plt.Figure:
        """
        Histogram of simulated prices with KDE overlay.
        Highlights VaR percentiles (5th, 25th, 75th, 95th) in color bands.
        """
        pv_vals = self._res["pv_cf_paths"] / self.pool.balance * 100

        mean_p  = np.mean(pv_vals)
        std_p   = np.std(pv_vals)
        p5, p25, p75, p95 = np.percentile(pv_vals, [5, 25, 75, 95])

        fig, ax = plt.subplots(figsize=(12, 7), facecolor="white")
        fig.suptitle("Monte Carlo Price Distribution",
                     fontsize=13, fontweight="bold", color="#1A2B4A")

        # histogram
        n_bins = max(30, int(np.sqrt(len(pv_vals)) * 2))
        n, bins, patches = ax.hist(pv_vals, bins=n_bins, density=True,
                                   color=PAL["steel"], alpha=0.55,
                                   edgecolor="white", linewidth=0.4)

        # KDE
        kde   = stats.gaussian_kde(pv_vals)
        x_kde = np.linspace(pv_vals.min() - 0.5, pv_vals.max() + 0.5, 400)
        ax.plot(x_kde, kde(x_kde), color=PAL["navy"], linewidth=2.5, label="KDE")

        # colour bands
        ax.axvspan(pv_vals.min(), p5,  alpha=0.18, color=PAL["neg"],  label=f"<5th pct  (${p5:.2f})")
        ax.axvspan(p5,  p25, alpha=0.10, color=PAL["amber"], label=f"5–25th pct")
        ax.axvspan(p75, p95, alpha=0.10, color=PAL["green"],  label=f"75–95th pct")
        ax.axvspan(p95, pv_vals.max(), alpha=0.18, color=PAL["pos"],  label=f">95th pct (${p95:.2f})")

        # reference lines
        ax.axvline(mean_p, color=PAL["red"],   linewidth=2.0, linestyle="--",
                   label=f"Mean  ${mean_p:.3f}")
        ax.axvline(mean_p - std_p, color=PAL["amber"], linewidth=1.4,
                   linestyle=":", label=f"±1σ   ${std_p:.3f}")
        ax.axvline(mean_p + std_p, color=PAL["amber"], linewidth=1.4, linestyle=":")

        _style_ax(ax, title="Simulated MBS Price per $100 Par",
                  sub=f"{self._res['num_paths']} Monte Carlo Paths",
                  xlabel="Price ($ per $100 par)", ylabel="Density")
        ax.legend(fontsize=8.0, loc="upper left", framealpha=0.9,
                  edgecolor=PAL["grid"])

        # stats box
        ci95 = self._res["ci_95"]
        stats_txt = (f"Mean:       ${mean_p:.4f}\n"
                     f"Std Dev:    ${std_p:.4f}\n"
                     f"95% CI:     ±${ci95:.4f}\n"
                     f"5th pct:    ${p5:.4f}\n"
                     f"95th pct:   ${p95:.4f}\n"
                     f"Skewness:   {stats.skew(pv_vals):.3f}\n"
                     f"Kurtosis:   {stats.kurtosis(pv_vals):.3f}")
        ax.text(0.978, 0.97, stats_txt, transform=ax.transAxes, fontsize=8.0,
                va="top", ha="right", family="monospace",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                          edgecolor=PAL["grid"], alpha=0.92))

        return fig

    # ─────────────────────────────────────────────────────────────────────────
    # FIG 5 – PREPAYMENT DYNAMICS
    # ─────────────────────────────────────────────────────────────────────────

    def fig_prepayment_dynamics(self) -> plt.Figure:
        """
        2×2 panel showing prepayment model components:
          TL – CPR over loan life (fan across paths)
          TR – Refinancing incentive S-curve
          BL – Seasonal monthly multiplier
          BR – Burnout factor decay
        """
        prep  = self.analysis.prep_model
        r_10y = self._res["r_10y_paths"]
        months = self._months
        num_periods = len(months)

        # CPR across all paths
        cpr_paths = np.zeros_like(r_10y)
        for p in range(num_periods):
            cpr_paths[p, :] = prep.calculate_cpr(r_10y[p, :], p) * 100

        # S-curve: vary market rate vs WAC
        spread_range  = np.linspace(-0.04, 0.04, 200)  # WAC - r10y
        ref_rate      = self.pool.wac / 100
        ri_values     = 0.28 + 0.14 * np.arctan(-8.571 + 430 * spread_range)
        ri_values     = np.clip(ri_values, 0, 0.8) * 100

        # seasonal multipliers
        months_of_year = np.arange(1, 13)
        seasonal = np.array([0.94, 0.76, 0.74, 0.95, 0.98, 0.92,
                             0.98, 1.10, 1.18, 1.22, 1.23, 0.98])

        # burnout factor
        burnout_months = np.arange(0, 360)
        burnout = np.maximum(0.3, 0.3 + 0.7 * (0.95 ** burnout_months))

        fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor="white",
                                 gridspec_kw={"wspace": 0.35, "hspace": 0.42})
        fig.suptitle("Prepayment Model Dynamics",
                     fontsize=13, fontweight="bold", color="#1A2B4A", y=0.98)

        # ── TL: CPR fan ──
        ax = axes[0, 0]
        _fan_fill(ax, months, cpr_paths, PAL["green"])
        n_sample = min(30, cpr_paths.shape[1])
        for i in range(n_sample):
            ax.plot(months, cpr_paths[:, i], color=PAL["green"], alpha=0.05, linewidth=0.7)
        _style_ax(ax, title="CPR Over Loan Life",
                  sub="Across all Monte Carlo paths",
                  xlabel="Month", ylabel="CPR (%)")
        ax.set_xlim(0, num_periods - 1)
        xticks = np.arange(0, num_periods + 1, 60)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"Yr {t//12}" for t in xticks])

        legend_items = [
            mpatches.Patch(color=PAL["green"], alpha=0.37, label="25–75th pct"),
            Line2D([0], [0], color=PAL["green"], lw=2, label="Median"),
        ]
        ax.legend(handles=legend_items, fontsize=8, framealpha=0.9,
                  edgecolor=PAL["grid"])

        # ── TR: S-curve ──
        ax = axes[0, 1]
        spread_bps = spread_range * 10000
        ax.plot(spread_bps, ri_values, color=PAL["navy"], linewidth=2.5)
        ax.axvline(0, color=PAL["red"], linewidth=1.0, linestyle="--",
                   alpha=0.7, label="At-the-money")
        ax.fill_between(spread_bps, ri_values,
                        where=(spread_bps > 0),
                        color=PAL["green"], alpha=0.15, label="In-the-money")
        ax.fill_between(spread_bps, ri_values,
                        where=(spread_bps < 0),
                        color=PAL["red"], alpha=0.12, label="Out-of-money")
        _style_ax(ax, title="Refinancing Incentive S-Curve",
                  sub="RI = 0.28 + 0.14·arctan(−8.57 + 430·(WAC−r10y))",
                  xlabel="WAC − Market Rate (bps)", ylabel="Refinancing Incentive (%)")
        ax.legend(fontsize=8, framealpha=0.9, edgecolor=PAL["grid"])
        ax.set_xlim(spread_bps[0], spread_bps[-1])

        # ── BL: seasonal ──
        ax = axes[1, 0]
        colors_bar = [PAL["green"] if s >= 1.0 else PAL["red"] for s in seasonal]
        bars = ax.bar(months_of_year, seasonal, color=colors_bar, alpha=0.78,
                      edgecolor="white")
        ax.axhline(1.0, color="black", linewidth=0.9, linestyle="--", alpha=0.5,
                   label="Baseline (1.0×)")
        for bar, val in zip(bars, seasonal):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
        _style_ax(ax, title="Seasonal Monthly Multiplier",
                  sub="Higher prepayments in summer (spring home-sale season)",
                  xlabel="Month", ylabel="Multiplier")
        ax.set_xticks(months_of_year)
        ax.set_xticklabels(MONTH_LABELS, fontsize=8)
        ax.set_ylim(0, 1.45)
        ax.legend(fontsize=8, framealpha=0.9, edgecolor=PAL["grid"])

        # ── BR: burnout ──
        ax = axes[1, 1]
        ax.plot(burnout_months, burnout * 100, color=PAL["amber"], linewidth=2.5,
                label="Burnout Factor")
        ax.fill_between(burnout_months, 30, burnout * 100,
                        color=PAL["amber"], alpha=0.18)
        ax.axhline(30, color=PAL["red"], linewidth=1.0, linestyle="--",
                   alpha=0.7, label="Floor = 30%")
        _style_ax(ax, title="Burnout Factor Decay",
                  sub="BM = max(0.30, 0.30 + 0.70·0.95^t)",
                  xlabel="Month", ylabel="Burnout Multiplier (%)")
        ax.legend(fontsize=8, framealpha=0.9, edgecolor=PAL["grid"])
        xticks = np.arange(0, 361, 60)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"Yr {t//12}" for t in xticks])
        ax.set_xlim(0, 360)
        ax.set_ylim(0, 105)

        _pool_stamp(axes[0, 0], self.pool, self._res)
        return fig

    # ─────────────────────────────────────────────────────────────────────────
    # FIG 6 – RATE SCENARIO ANALYSIS
    # ─────────────────────────────────────────────────────────────────────────

    def fig_scenario_analysis(self) -> plt.Figure:
        """
        Two-panel figure:
          Top    – MBS price across rate scenarios (± 300 bps in 50-bp steps)
          Bottom – Price change, duration-predicted change, and convexity effect
        """
        rate_changes = np.arange(-0.03, 0.035, 0.005)     # −300 to +300 bps
        base_rate    = self.analysis.ir_model.r0
        base_price   = self._res["mbs_price"]
        base_oas     = self._oas
        n_paths      = self.analysis.num_paths
        n_periods    = 360

        base_dur = self.analysis.valuation_engine.calculate_duration(
            n_paths, n_periods, base_oas, rate_shock=0.005)
        base_conv = self.analysis.valuation_engine.calculate_convexity(
            n_paths, n_periods, base_oas, rate_shock=0.005)

        scenario_prices = []
        for dr in rate_changes:
            new_rate = max(0.001, base_rate + dr)
            from mbs_valuation_model import InterestRateModel, HullWhiteParams
            ir_m = InterestRateModel(HullWhiteParams(), new_rate)
            cf_e = CashFlowEngine(self.pool, ir_m, self.analysis.prep_model)
            val_e = MBSValuationEngine(
                self.pool, ir_m, self.analysis.prep_model, cf_e)
            res = val_e.value_mbs(n_paths, n_periods, base_oas)
            scenario_prices.append(res["mbs_price"])

        scenario_prices = np.array(scenario_prices)
        dr_bps          = rate_changes * 100
        price_change    = scenario_prices - base_price

        # duration-only prediction
        dur_pred = -base_dur * rate_changes * base_price / 100

        # convexity adjustment
        conv_adj = 0.5 * base_conv * rate_changes**2 * base_price / 100

        fig, axes = plt.subplots(2, 1, figsize=(13, 9), facecolor="white",
                                 gridspec_kw={"hspace": 0.42})
        fig.suptitle("Rate Scenario Analysis  —  Price & P&L Attribution",
                     fontsize=13, fontweight="bold", color="#1A2B4A", y=0.97)

        # ── top: price across scenarios ──
        ax = axes[0]
        colors = [PAL["pos"] if p >= base_price else PAL["neg"]
                  for p in scenario_prices]
        ax.bar(dr_bps, scenario_prices, width=4.0, color=colors, alpha=0.75,
               edgecolor="white")
        ax.axhline(base_price, color=PAL["navy"], linewidth=1.8,
                   linestyle="--", label=f"Base Price ${base_price:.3f}")
        ax.plot(dr_bps, scenario_prices, "o", color=PAL["navy"],
                markersize=5, zorder=4)
        for x, y in zip(dr_bps, scenario_prices):
            ax.annotate(f"${y:.2f}", xy=(x, y),
                        xytext=(0, 6 if y >= base_price else -14),
                        textcoords="offset points", ha="center", fontsize=7)
        _style_ax(ax, title="MBS Price by Rate Scenario",
                  ylabel="Price ($ per $100 par)", dollar_y=True)
        ax.set_xlabel("Rate Change (bps)", fontsize=8.5, color=PAL["gray"])
        ax.legend(fontsize=8.5, framealpha=0.9, edgecolor=PAL["grid"])
        ax.set_xticks(dr_bps[::2])

        # ── bottom: price change attribution ──
        ax = axes[1]
        ax.plot(dr_bps, price_change, "o-", color=PAL["navy"],
                linewidth=2.2, markersize=5, label="Actual ΔPrice (MC)")
        ax.plot(dr_bps, dur_pred, "--", color=PAL["red"],
                linewidth=1.6, label=f"Duration Only (D={base_dur:.2f})")
        ax.plot(dr_bps, dur_pred + conv_adj, ":", color=PAL["amber"],
                linewidth=1.8, label=f"Dur + Convexity (C={base_conv:.2f})")
        ax.fill_between(dr_bps, price_change, dur_pred + conv_adj,
                        color=PAL["purple"], alpha=0.12,
                        label="Model Residual")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0, color=PAL["gray"], linewidth=0.8, linestyle="--")
        _style_ax(ax, title="Price Change Attribution",
                  sub="ΔP ≈ −D·Δy·P₀ + ½·C·Δy²·P₀",
                  xlabel="Rate Change (bps)", ylabel="Price Change ($)")
        ax.legend(fontsize=8.0, framealpha=0.9, edgecolor=PAL["grid"],
                  loc="upper right")
        ax.set_xticks(dr_bps[::2])

        _pool_stamp(axes[0], self.pool, self._res)
        return fig

    # ─────────────────────────────────────────────────────────────────────────
    # FIG 7 – MASTER DASHBOARD
    # ─────────────────────────────────────────────────────────────────────────

    def fig_master_dashboard(self) -> plt.Figure:
        """
        3×3 master dashboard: all key outputs in one presentation-ready figure.
        """
        res    = self._res
        pool   = self.pool
        months = self._months
        n_per  = len(months)

        # pre-compute everything we need
        r_short_mean  = np.mean(res["r_paths"], axis=1) * 100
        r_short_p5    = np.percentile(res["r_paths"] * 100, 5,  axis=1)
        r_short_p95   = np.percentile(res["r_paths"] * 100, 95, axis=1)

        r_10y_mean    = np.mean(res["r_10y_paths"], axis=1) * 100

        cf_mean   = np.mean(res["cf_paths"], axis=1)
        bal_mean  = np.mean(res["balances"], axis=1)

        # cash flow decomposition
        init_bal     = np.ones((1, res["cf_paths"].shape[1])) * pool.balance
        beg_bal      = np.vstack([init_bal, res["balances"][:-1]])
        interest_m   = np.mean(beg_bal * pool.wac / 100 / 12, axis=1)
        principal_m  = np.mean(beg_bal - res["balances"], axis=1)
        prepaid_m    = np.maximum(0, cf_mean - interest_m - principal_m)

        pv_vals = res["pv_cf_paths"] / pool.balance * 100
        sens    = self.analysis.sensitivity_results
        oas_bps = sens["oas_levels"] * 100
        prices  = sens["prices"]

        # CPR on mean 10Y path
        prep = self.analysis.prep_model
        cprs = np.array([prep.calculate_cpr(r_10y_mean[p:p+1]/100, p)[0]*100
                         for p in range(n_per)])

        # ── layout ──
        fig = plt.figure(figsize=(18, 13), facecolor="white")
        fig.suptitle(
            f"MBS Valuation Dashboard  —  {pool.pool_id}",
            fontsize=14, fontweight="bold", color="#1A2B4A", y=0.99)

        gs = gridspec.GridSpec(3, 3, figure=fig,
                               hspace=0.50, wspace=0.40,
                               left=0.06, right=0.97,
                               top=0.94, bottom=0.06)

        axes = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(3)]

        xticks60 = np.arange(0, n_per + 1, 60)
        xlabels  = [f"Yr {t//12}" for t in xticks60]

        # ── [0,0] Rate fan (short rate) ──
        ax = axes[0][0]
        ax.fill_between(months, r_short_p5, r_short_p95,
                        color=PAL["navy"], alpha=0.15, label="5–95th pct")
        ax.fill_between(months,
                        np.percentile(res["r_paths"]*100, 25, axis=1),
                        np.percentile(res["r_paths"]*100, 75, axis=1),
                        color=PAL["navy"], alpha=0.25, label="25–75th pct")
        ax.plot(months, r_short_mean, color=PAL["navy"], linewidth=1.8, label="Mean")
        _style_ax(ax, title="Short Rate Fan",
                  ylabel="Rate (%)")
        ax.set_xticks(xticks60); ax.set_xticklabels(xlabels, fontsize=7)
        ax.set_xlim(0, n_per - 1)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))
        ax.legend(fontsize=6.5, framealpha=0.9, edgecolor=PAL["grid"],
                  loc="upper right")

        # ── [0,1] Cash flow decomposition (stacked) ──
        ax = axes[0][1]
        ax.stackplot(months, interest_m, principal_m, prepaid_m,
                     colors=[PAL["navy"], PAL["steel"], PAL["amber"]],
                     alpha=0.80,
                     labels=["Interest", "Scheduled Prin.", "Prepaid Prin."])
        _style_ax(ax, title="Cash Flow Breakdown",
                  ylabel="CF ($M)")
        ax.set_xticks(xticks60); ax.set_xticklabels(xlabels, fontsize=7)
        ax.set_xlim(0, n_per - 1)
        ax.legend(fontsize=6.5, framealpha=0.9, edgecolor=PAL["grid"],
                  loc="upper right")

        # ── [0,2] Outstanding balance ──
        ax = axes[0][2]
        ax.fill_between(months, 0, bal_mean, color=PAL["steel"], alpha=0.25)
        ax.plot(months, bal_mean, color=PAL["navy"], linewidth=1.8)
        _style_ax(ax, title="Outstanding Balance",
                  ylabel="Balance ($M)")
        ax.set_xticks(xticks60); ax.set_xticklabels(xlabels, fontsize=7)
        ax.set_xlim(0, n_per - 1)
        ax.set_ylim(0, pool.balance * 1.05)

        # ── [1,0] Price-OAS curve ──
        ax = axes[1][0]
        ax.plot(oas_bps, prices, "o-", color=PAL["navy"],
                linewidth=2, markersize=5, label="MBS Price")
        for x, y in zip(oas_bps, prices):
            ax.annotate(f"${y:.2f}", xy=(x, y), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=6.5)
        _style_ax(ax, title="Price vs. OAS",
                  xlabel="OAS (bps)", ylabel="Price ($)", dollar_y=True)
        ax.legend(fontsize=7, framealpha=0.9, edgecolor=PAL["grid"])

        # ── [1,1] MC distribution ──
        ax = axes[1][1]
        n_bins = max(25, int(np.sqrt(len(pv_vals)) * 1.5))
        ax.hist(pv_vals, bins=n_bins, density=True,
                color=PAL["steel"], alpha=0.60,
                edgecolor="white", linewidth=0.3)
        kde   = stats.gaussian_kde(pv_vals)
        x_kde = np.linspace(pv_vals.min() - 0.3, pv_vals.max() + 0.3, 300)
        ax.plot(x_kde, kde(x_kde), color=PAL["navy"], linewidth=2)
        ax.axvline(np.mean(pv_vals), color=PAL["red"],
                   linewidth=1.8, linestyle="--",
                   label=f"Mean ${np.mean(pv_vals):.2f}")
        _style_ax(ax, title="Price Distribution",
                  xlabel="Price ($)", ylabel="Density")
        ax.legend(fontsize=7, framealpha=0.9, edgecolor=PAL["grid"])

        # ── [1,2] CPR over time ──
        ax = axes[1][2]
        ax.plot(months, cprs, color=PAL["green"], linewidth=1.8)
        ax.fill_between(months, 0, cprs, color=PAL["green"], alpha=0.20)
        _style_ax(ax, title="CPR Over Time",
                  xlabel="Month", ylabel="CPR (%)")
        ax.set_xticks(xticks60); ax.set_xticklabels(xlabels, fontsize=7)
        ax.set_xlim(0, n_per - 1)

        # ── [2,0] Seasonal multiplier (bar) ──
        ax = axes[2][0]
        seasonal = np.array([0.94, 0.76, 0.74, 0.95, 0.98, 0.92,
                             0.98, 1.10, 1.18, 1.22, 1.23, 0.98])
        bar_cols = [PAL["green"] if s >= 1.0 else PAL["red"] for s in seasonal]
        ax.bar(np.arange(1, 13), seasonal, color=bar_cols, alpha=0.78,
               edgecolor="white")
        ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(np.arange(1, 13))
        ax.set_xticklabels(MONTH_LABELS, fontsize=7.5)
        _style_ax(ax, title="Seasonal Prepay Multiplier",
                  ylabel="Multiplier")
        ax.set_ylim(0, 1.45)

        # ── [2,1] Refinancing incentive S-curve ──
        ax = axes[2][1]
        spread_range = np.linspace(-0.04, 0.04, 200)
        ri_values    = np.clip(0.28 + 0.14 * np.arctan(-8.571 + 430*spread_range),
                               0, 0.8) * 100
        ax.plot(spread_range * 10000, ri_values,
                color=PAL["navy"], linewidth=2)
        ax.axvline(0, color=PAL["red"], linewidth=0.9, linestyle="--",
                   alpha=0.7, label="At-the-money")
        ax.fill_between(spread_range * 10000, ri_values,
                        where=(spread_range > 0),
                        color=PAL["green"], alpha=0.12)
        _style_ax(ax, title="Refi Incentive S-Curve",
                  xlabel="WAC − Market Rate (bps)", ylabel="Incentive (%)")
        ax.legend(fontsize=7, framealpha=0.9, edgecolor=PAL["grid"])

        # ── [2,2] Pool metrics text panel ──
        ax = axes[2][2]
        ax.set_facecolor(PAL["panel"])
        ax.axis("off")

        dur = self.analysis.valuation_engine.calculate_duration(
            self.analysis.num_paths, 360, self._oas, 0.005)
        conv = self.analysis.valuation_engine.calculate_convexity(
            self.analysis.num_paths, 360, self._oas, 0.005)
        dv01 = res["mbs_price"] * dur / 10000

        cf_analysis = self.analysis.analyze_cash_flows()
        wal = self.analysis._calculate_wal(cf_analysis["monthly_cf_mean"])

        lines = [
            ("POOL CHARACTERISTICS", True),
            (f"  ID:               {pool.pool_id}", False),
            (f"  Balance:          ${pool.balance:.1f}M", False),
            (f"  WAC:              {pool.wac:.2f}%", False),
            (f"  WAM:              {pool.wam} months", False),
            (f"  Age:              {pool.age} months", False),
            ("", False),
            ("VALUATION RESULTS", True),
            (f"  Price:            ${res['mbs_price']:.4f}", False),
            (f"  Std Error:        ${res['std_error']:.4f}", False),
            (f"  95% CI:           ±${res['ci_95']:.4f}", False),
            (f"  OAS:              {self._oas*100:.0f} bps", False),
            ("", False),
            ("RISK METRICS", True),
            (f"  Eff. Duration:    {dur:.2f} yrs", False),
            (f"  Eff. Convexity:   {conv:.3f}", False),
            (f"  DV01 / $100 par:  ${dv01:.4f}", False),
            (f"  WAL:              {wal:.2f} yrs", False),
        ]

        y_pos = 0.97
        for text, bold in lines:
            weight = "bold" if bold else "normal"
            color  = PAL["navy"] if bold else "#1F2937"
            ax.text(0.05, y_pos, text, transform=ax.transAxes,
                    fontsize=8, fontweight=weight, color=color,
                    family="monospace", va="top")
            y_pos -= 0.053

        return fig

    # ─────────────────────────────────────────────────────────────────────────
    # SAVE ALL
    # ─────────────────────────────────────────────────────────────────────────

    def save_all(self, output_dir: str = ".", dpi: int = 150,
                 fmt: str = "png") -> list:
        """
        Generate and save all 7 figures.

        Args:
            output_dir: Directory to write files (created if absent)
            dpi:        Resolution (default 150; use 300 for print)
            fmt:        File format — 'png', 'pdf', or 'svg'

        Returns:
            List of saved file paths.
        """
        os.makedirs(output_dir, exist_ok=True)

        figures = [
            ("01_rate_fan_chart",       self.fig_rate_fan_chart),
            ("02_cashflow_decomp",      self.fig_cashflow_decomposition),
            ("03_oas_price_analytics",  self.fig_oas_price_analytics),
            ("04_mc_distribution",      self.fig_mc_price_distribution),
            ("05_prepayment_dynamics",  self.fig_prepayment_dynamics),
            ("06_scenario_analysis",    self.fig_scenario_analysis),
            ("07_master_dashboard",     self.fig_master_dashboard),
        ]

        saved = []
        for name, fn in figures:
            print(f"  Rendering {name}…", end=" ", flush=True)
            fig = fn()
            path = os.path.join(output_dir, f"{name}.{fmt}")
            fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(f"saved -> {os.path.abspath(path)}")
            saved.append(path)

        return saved


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "=" * 68)
    print("  MBS Valuation — Enhanced Figure Suite")
    print("=" * 68)

    # ── build pool & analysis ──
    pool = create_sample_mortgage_pool()
    print(f"\nPool : {pool.pool_id}")
    print(f"       Balance ${pool.balance}M | WAC {pool.wac}% | WAM {pool.wam}m")

    analysis = MBSAnalysis(pool, num_paths=300)
    print("\nRunning base valuation  (300 paths, 360 periods)…")
    analysis.run_base_case_valuation(oas=0.01)
    analysis.analyze_interest_rate_sensitivity()

    res = analysis.valuation_results
    print(f"  Price     : ${res['mbs_price']:.4f}")
    print(f"  Std Error : ${res['std_error']:.4f}")
    print(f"  95% CI    : ±${res['ci_95']:.4f}")

    # ── generate and save figures ──
    output_dir = os.path.join(_HERE, "..", "Outputs")
    figs = MBSFigures(analysis, oas=0.01)

    print(f"\nSaving figures to  {os.path.abspath(output_dir)}/")
    print("-" * 68)
    saved = figs.save_all(output_dir=output_dir, dpi=150)

    print("\n" + "=" * 68)
    print(f"  Done — {len(saved)} figures saved")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
