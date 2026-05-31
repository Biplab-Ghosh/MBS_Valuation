"""
MBS VALUATION MODEL - QUICK START GUIDE
Practical examples and templates for immediate use
"""

# =============================================================================
# EXAMPLE 1: BASIC MBS PRICING (5 lines of code)
# =============================================================================

from mbs_valuation_model import *

pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)
ir_model = InterestRateModel(HullWhiteParams(), 0.04)
prep_model = PrepaymentModel(pool)
cf_engine = CashFlowEngine(pool, ir_model, prep_model)
val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)

results = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.01)
print(f"Price: ${results['mbs_price']:.4f} per $100 par")


# =============================================================================
# EXAMPLE 2: PRICE-OAS CURVE (Interest Rate Sensitivity)
# =============================================================================

import pandas as pd

def get_price_oas_curve(pool, oas_levels):
    """Generate price-OAS sensitivity curve"""
    
    ir_model = InterestRateModel(HullWhiteParams(), 0.04)
    prep_model = PrepaymentModel(pool)
    cf_engine = CashFlowEngine(pool, ir_model, prep_model)
    val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
    
    results = []
    for oas in oas_levels:
        result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=oas)
        results.append({
            'OAS_bps': oas * 100,
            'Price': result['mbs_price'],
            'Std_Dev': result['std_error']
        })
    
    return pd.DataFrame(results)

# Usage:
pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)
oas_levels = np.array([0.000, 0.005, 0.010, 0.015, 0.020])
df = get_price_oas_curve(pool, oas_levels)
print(df.to_string())


# =============================================================================
# EXAMPLE 3: MULTIPLE POOL COMPARISON
# =============================================================================

def compare_pools(pool_list):
    """Price multiple pools side-by-side"""
    
    results = []
    for pool in pool_list:
        ir_model = InterestRateModel(HullWhiteParams(), 0.04)
        prep_model = PrepaymentModel(pool)
        cf_engine = CashFlowEngine(pool, ir_model, prep_model)
        val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
        
        result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.01)
        
        results.append({
            'Pool_ID': pool.pool_id,
            'Balance': pool.balance,
            'WAC': f"{pool.wac:.2f}%",
            'WAM': pool.wam,
            'Price': f"${result['mbs_price']:.4f}",
            'Std_Dev': f"${result['std_error']:.4f}"
        })
    
    return pd.DataFrame(results)

# Usage:
pools = [
    MortgagePool("FNMA 5.5%", 100, 5.5, 360, 6, 500),
    MortgagePool("FNMA 6.0%", 150, 6.0, 360, 6, 750),
    MortgagePool("FNMA 6.5%", 200, 6.5, 360, 6, 1000),
    MortgagePool("GNMA 6.5%", 100, 6.5, 355, 12, 500),
]

comparison = compare_pools(pools)
print(comparison.to_string())


# =============================================================================
# EXAMPLE 4: DURATION & CONVEXITY ANALYSIS
# =============================================================================

def analyze_risk_metrics(pool):
    """Calculate duration and convexity"""
    
    ir_model = InterestRateModel(HullWhiteParams(), 0.04)
    prep_model = PrepaymentModel(pool)
    cf_engine = CashFlowEngine(pool, ir_model, prep_model)
    val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
    
    # Base case
    base = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.01)
    
    # Duration: ±100 bps shock
    duration = val_engine.calculate_duration(
        num_paths=300, num_periods=360, base_oas=0.01, rate_shock=0.01
    )
    
    # Convexity
    convexity = val_engine.calculate_convexity(
        num_paths=300, num_periods=360, base_oas=0.01, rate_shock=0.01
    )
    
    return {
        'Base_Price': base['mbs_price'],
        'Duration': duration,
        'Convexity': convexity,
        'DV01_per_100M': base['mbs_price'] * duration / 10000 * 100
    }

# Usage:
pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)
metrics = analyze_risk_metrics(pool)
print(f"Base Price: ${metrics['Base_Price']:.4f}")
print(f"Duration: {metrics['Duration']:.2f} years")
print(f"Convexity: {metrics['Convexity']:.4f}")
print(f"DV01 per $100M: ${metrics['DV01_per_100M']:.2f}")


# =============================================================================
# EXAMPLE 5: FINDING THE OAS THAT MATCHES A MARKET PRICE
# =============================================================================

def find_oas_for_price(pool, market_price):
    """Calculate OAS that matches market price"""
    
    ir_model = InterestRateModel(HullWhiteParams(), 0.04)
    prep_model = PrepaymentModel(pool)
    cf_engine = CashFlowEngine(pool, ir_model, prep_model)
    val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
    
    # This uses internal optimization
    oas = val_engine.calculate_oas(
        num_paths=300, num_periods=360, market_price=market_price
    )
    
    return oas

# Usage:
pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)
market_price = 102.50
implied_oas = find_oas_for_price(pool, market_price)
print(f"Market Price: ${market_price:.4f}")
print(f"Implied OAS: {implied_oas*100:.1f} bps")


# =============================================================================
# EXAMPLE 6: SCENARIO ANALYSIS (Rate Moves)
# =============================================================================

def scenario_analysis(pool, rate_scenarios):
    """
    Analyze MBS price under different interest rate scenarios
    
    rate_scenarios: dict of scenario names to rate changes
    Example: {'Rates +100bp': +0.01, 'Rates -200bp': -0.02}
    """
    
    results = {}
    
    for scenario_name, rate_change in rate_scenarios.items():
        initial_rate = 0.04 + rate_change
        
        ir_model = InterestRateModel(HullWhiteParams(), initial_rate)
        prep_model = PrepaymentModel(pool)
        cf_engine = CashFlowEngine(pool, ir_model, prep_model)
        val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
        
        result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.01)
        results[scenario_name] = result['mbs_price']
    
    return pd.DataFrame(list(results.items()), columns=['Scenario', 'Price'])

# Usage:
pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)
scenarios = {
    'Rates -200 bp': -0.02,
    'Rates -100 bp': -0.01,
    'Base Case':      0.00,
    'Rates +100 bp': +0.01,
    'Rates +200 bp': +0.02,
}

scenario_df = scenario_analysis(pool, scenarios)
print(scenario_df.to_string(index=False))

# Show negative convexity:
# Price gains when rates fall less than losses when rates rise


# =============================================================================
# EXAMPLE 7: CASH FLOW PROJECTION
# =============================================================================

def project_cash_flows(pool, num_years=10):
    """Project average monthly cash flows"""
    
    ir_model = InterestRateModel(HullWhiteParams(), 0.04)
    prep_model = PrepaymentModel(pool)
    cf_engine = CashFlowEngine(pool, ir_model, prep_model)
    
    # Simulate
    r_paths, _ = ir_model.simulate_paths(300, num_years*12)
    r_10y_paths = ir_model.get_10y_rate(r_paths)
    
    # Generate cash flows
    cf_paths, balance_paths = cf_engine.generate_cash_flows(r_10y_paths, num_years*12)
    
    # Average across paths
    months = np.arange(num_years*12)
    avg_cf = np.mean(cf_paths, axis=1)
    avg_balance = np.mean(balance_paths, axis=1)
    
    return pd.DataFrame({
        'Month': months,
        'Avg_CF': avg_cf,
        'Avg_Balance': avg_balance,
        'Principal': avg_cf - (avg_balance * pool.wac/100/12)
    })

# Usage:
pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)
cf_df = project_cash_flows(pool, num_years=5)
print(cf_df.head(12).to_string())  # First year


# =============================================================================
# EXAMPLE 8: RELATIVE VALUE (YIELD SPREAD ANALYSIS)
# =============================================================================

def relative_value_analysis(pools_and_prices):
    """
    Compare pools on a relative value basis
    
    pools_and_prices: list of (pool, market_price) tuples
    """
    
    results = []
    
    for pool, market_price in pools_and_prices:
        ir_model = InterestRateModel(HullWhiteParams(), 0.04)
        prep_model = PrepaymentModel(pool)
        cf_engine = CashFlowEngine(pool, ir_model, prep_model)
        val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
        
        # Find implied OAS
        implied_oas = val_engine.calculate_oas(
            num_paths=300, num_periods=360, market_price=market_price
        )
        
        # Calculate duration
        duration = val_engine.calculate_duration(
            num_paths=300, num_periods=360, base_oas=implied_oas
        )
        
        # OAS per unit of duration
        oas_to_duration = (implied_oas * 100) / duration
        
        results.append({
            'Pool': pool.pool_id,
            'Market_Price': f"${market_price:.4f}",
            'Implied_OAS_bps': f"{implied_oas*100:.1f}",
            'Duration': f"{duration:.2f}",
            'OAS_Duration_Ratio': f"{oas_to_duration:.2f}"
        })
    
    return pd.DataFrame(results)

# Usage:
pools_prices = [
    (MortgagePool("FNMA 5.5%", 100, 5.5, 360, 6, 500), 102.50),
    (MortgagePool("FNMA 6.0%", 100, 6.0, 360, 6, 500), 103.25),
    (MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500), 104.00),
]

rel_value = relative_value_analysis(pools_prices)
print(rel_value.to_string(index=False))


# =============================================================================
# EXAMPLE 9: PARAMETER SENSITIVITY
# =============================================================================

def sensitivity_to_wac(base_pool, wac_range):
    """See how price changes with pool WAC"""
    
    results = []
    
    for wac in wac_range:
        pool = MortgagePool(
            f"Pool {wac:.2f}%",
            base_pool.balance,
            wac,
            base_pool.wam,
            base_pool.age,
            base_pool.num_mortgages
        )
        
        ir_model = InterestRateModel(HullWhiteParams(), 0.04)
        prep_model = PrepaymentModel(pool)
        cf_engine = CashFlowEngine(pool, ir_model, prep_model)
        val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
        
        result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.01)
        
        results.append({
            'WAC': f"{wac:.2f}%",
            'Price': f"${result['mbs_price']:.4f}"
        })
    
    return pd.DataFrame(results)

# Usage:
base_pool = MortgagePool("Base", 100, 6.5, 360, 6, 500)
wac_range = np.arange(4.5, 8.0, 0.5)
wac_sensitivity = sensitivity_to_wac(base_pool, wac_range)
print(wac_sensitivity.to_string(index=False))


# =============================================================================
# EXAMPLE 10: BUILD A SIMPLE PORTFOLIO HEDGING STRATEGY
# =============================================================================

def calculate_hedge_ratio(mbs_pool, treasury_pool, mbs_position):
    """
    Calculate how many Treasury futures needed to hedge MBS position
    
    mbs_position: Dollar amount of MBS (e.g., 1000 for $1B)
    """
    
    # Value MBS
    ir_model = InterestRateModel(HullWhiteParams(), 0.04)
    prep_model = PrepaymentModel(mbs_pool)
    cf_engine = CashFlowEngine(mbs_pool, ir_model, prep_model)
    mbs_val_engine = MBSValuationEngine(mbs_pool, ir_model, prep_model, cf_engine)
    
    # Calculate MBS duration
    mbs_duration = mbs_val_engine.calculate_duration(
        num_paths=300, num_periods=360, base_oas=0.01
    )
    
    # Calculate Treasury duration
    tsy_result = mbs_val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.005)
    tsy_duration = 8.5  # Assume 10Y Treasury has 8.5 year duration
    
    # Hedge ratio
    mbs_dv01_total = mbs_position * mbs_duration / 10000
    tsy_dv01_per_contract = 100 * tsy_duration / 10000  # $100k contract
    
    num_contracts = mbs_dv01_total / tsy_dv01_per_contract
    
    return {
        'MBS_Duration': mbs_duration,
        'Treasury_Duration': tsy_duration,
        'MBS_Position_$M': mbs_position,
        'MBS_DV01': mbs_dv01_total,
        'Futures_Contracts': int(np.round(num_contracts))
    }

# Usage:
mbs_pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)
hedge = calculate_hedge_ratio(mbs_pool, mbs_pool, 1000)  # $1B position
print(f"Hedge {hedge['MBS_Position_$M']}M MBS position")
print(f"MBS Duration: {hedge['MBS_Duration']:.2f} years")
print(f"Sell {hedge['Futures_Contracts']} Treasury futures contracts")


# =============================================================================
# TEMPLATE: CUSTOM FUNCTION PATTERN
# =============================================================================

def template_custom_analysis(pool, analysis_name):
    """
    Template for custom analysis
    
    Copy and modify this pattern for your specific needs
    """
    
    print(f"\n{'='*60}")
    print(f"  {analysis_name}")
    print(f"{'='*60}\n")
    
    # Initialize models
    ir_model = InterestRateModel(HullWhiteParams(), 0.04)
    prep_model = PrepaymentModel(pool)
    cf_engine = CashFlowEngine(pool, ir_model, prep_model)
    val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
    
    # Your analysis here
    result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.01)
    
    # Print results
    print(f"Pool: {pool.pool_id}")
    print(f"Price: ${result['mbs_price']:.4f}")
    print(f"Std Error: ${result['std_error']:.4f}")
    
    return result


# =============================================================================
# KEY PERFORMANCE TIPS
# =============================================================================

"""
PERFORMANCE OPTIMIZATION TIPS:

1. For quick estimates, use fewer paths:
   - Speed test: 100 paths = ~0.5 seconds
   - Production: 300-500 paths = 2-5 seconds
   - High precision: 1000+ paths = 10+ seconds

2. For sensitivity analysis, use fewer periods:
   - If analyzing pools with <10 year WAL, use 240 periods
   - Full projection needs 360 periods for 30-year mortgages

3. Parallelize across pools:
   from concurrent.futures import ProcessPoolExecutor
   
   def price_pool(pool):
       # ... valuation code ...
       return result
   
   with ProcessPoolExecutor() as executor:
       results = list(executor.map(price_pool, pools))

4. Cache results if analyzing same pool multiple times:
   price_cache = {}
   
   def get_price(pool, oas):
       key = (pool.pool_id, oas)
       if key not in price_cache:
           # Calculate price
           price_cache[key] = result
       return price_cache[key]
"""


# =============================================================================
# TROUBLESHOOTING COMMON ISSUES
# =============================================================================

"""
ISSUE 1: Prices seem unrealistic
- Check OAS level (typical: 50-150 bps for agency MBS)
- Verify pool characteristics (WAC, WAM, age)
- Increase num_paths for stability

ISSUE 2: Very high or low standard error
- Standard error decreases with sqrt(N_paths)
- Need 4x paths to cut error in half
- 300 paths typically gives $0.15-0.25 std error

ISSUE 3: Negative or very high convexity
- MBS typically have negative convexity (0 to -100)
- High WAC pools have less negative convexity
- New pools season and prepay differently

ISSUE 4: Duration changes with rates
- This is expected (negative convexity)
- Duration increases when rates rise
- Duration decreases when rates fall

ISSUE 5: Calculation takes too long
- Reduce num_paths or num_periods
- Use batch processing for multiple pools
- Consider simpler models for pre-screening
"""

# =============================================================================
# EXAMPLE 11: GAUSS+ 3-FACTOR MODEL – BASIC PRICING
# =============================================================================
"""
The Gauss+ model extends Hull-White with three correlated Ornstein-Uhlenbeck
factors (short / medium / long), producing a hump-shaped term structure of
volatility that better matches observed market dynamics.

Import from the v2 model file:
"""

from mbs_valuation_model_v2 import (
    MortgagePool, GaussPlusParams, GaussPlusModel,
    PrepaymentModel, CashFlowEngine, MBSValuationEngine,
    create_sample_mortgage_pool,
)

def price_with_gauss_plus(pool, oas=0.01, num_paths=300):
    """Price an MBS pool using the Gauss+ 3-Factor interest rate model."""

    gp_params = GaussPlusParams(
        kappa_s=2.00,  sigma_s=0.015,   # short factor  – fast reversion
        kappa_m=0.25,  sigma_m=0.010,   # medium factor – creates vol hump
        kappa_l=0.025, sigma_l=0.008,   # long factor   – level shifts
        rho_sm=-0.50,  rho_sl=-0.30, rho_ml=0.60,
    )

    initial_rate = pool.wac / 100 - 0.025   # start 250bps below WAC
    gp_model  = GaussPlusModel(gp_params, initial_rate)
    prep      = PrepaymentModel(pool)
    cfe       = CashFlowEngine(pool, gp_model, prep)
    val       = MBSValuationEngine(pool, gp_model, prep, cfe)

    result = val.value_mbs(num_paths=num_paths, num_periods=360, oas=oas)
    return result, gp_model

# Usage:
pool = create_sample_mortgage_pool()
result, gp_model = price_with_gauss_plus(pool)
print(f"Gauss+ Price : ${result['mbs_price']:.4f} per $100 par")
print(f"Std Error    : ${result['std_error']:.4f}")
print(f"95% CI       : ±${result['ci_95']:.4f}")


# =============================================================================
# EXAMPLE 12: HULL-WHITE vs GAUSS+ SIDE-BY-SIDE COMPARISON
# =============================================================================

from mbs_valuation_model_v2 import (
    HullWhiteParams, InterestRateModel, compare_models,
    plot_gauss_plus_diagnostics,
)
import pandas as pd
import numpy as np

def model_comparison_report(pool, oas=0.01, num_paths=300):
    """
    Compare Hull-White 1-Factor and Gauss+ 3-Factor models on:
      - MBS price and standard error
      - Effective duration and convexity
      - Term structure of volatility (hump vs. monotone)
      - Factor loadings across tenors
    """

    print("\n" + "="*65)
    print("  HULL-WHITE  vs  GAUSS+  –  Side-by-Side Comparison")
    print("="*65)

    # ── 1. Price comparison ──────────────────────────────────────────────
    comp = compare_models(pool, oas=oas, num_paths=num_paths)
    print("\n1. Valuation Results\n")
    print(comp.to_string())

    # ── 2. Term structure of volatility ─────────────────────────────────
    print("\n2. Term Structure of Volatility  (bps/yr)\n")

    initial_rate = pool.wac / 100 - 0.025
    hw  = InterestRateModel(HullWhiteParams(), initial_rate)
    gp  = GaussPlusModel(GaussPlusParams(), initial_rate)

    tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30], dtype=float)

    # Hull-White yield vol: σ_hw · B(τ)/τ  where B(τ)=(1-e^{-aτ})/a
    hw_vols = (hw.params.volatility
               * (1 - np.exp(-hw.a * tenors))
               / (hw.a * tenors) * 10000)
    _, gp_vols = gp.term_structure_of_volatility(tenors)

    vol_df = pd.DataFrame({
        "Tenor (yr)":          tenors,
        "HW Vol (bps/yr)":     hw_vols.round(1),
        "Gauss+ Vol (bps/yr)": gp_vols.round(1),
        "Difference (bps)":    (gp_vols - hw_vols).round(1),
    })
    print(vol_df.to_string(index=False))

    # ── 3. Factor loadings (Gauss+ only) ────────────────────────────────
    print("\n3. Gauss+ Factor Loadings  B_i(τ)/τ\n")
    print(gp.factor_loadings(tenors).round(4).to_string())

    # ── 4. Initial yield curve ───────────────────────────────────────────
    print("\n4. Initial Yield Curve  (Gauss+ upward-sloping vs HW flat)\n")
    _, yc = gp.yield_curve(tenors)
    yc_df = pd.DataFrame({
        "Tenor (yr)":      tenors,
        "HW Yield (%)":    [f"{initial_rate*100:.3f}"] * len(tenors),
        "Gauss+ Yield (%)": [f"{y*100:.3f}" for y in yc],
    })
    print(yc_df.to_string(index=False))

    return comp

# Usage:
pool = create_sample_mortgage_pool()
comp_df = model_comparison_report(pool)


# =============================================================================
# EXAMPLE 13: GAUSS+ OAS SENSITIVITY (same API as Hull-White)
# =============================================================================

def gauss_plus_oas_curve(pool, oas_levels=None):
    """
    Generate a price-OAS curve using Gauss+.
    The API is identical to the Hull-White version in Example 2.
    """
    if oas_levels is None:
        oas_levels = np.array([0.000, 0.005, 0.010, 0.015, 0.020, 0.030, 0.050])

    initial_rate = pool.wac / 100 - 0.025
    gp_model  = GaussPlusModel(GaussPlusParams(), initial_rate)
    prep      = PrepaymentModel(pool)
    cfe       = CashFlowEngine(pool, gp_model, prep)
    val       = MBSValuationEngine(pool, gp_model, prep, cfe)

    rows = []
    for oas in oas_levels:
        res = val.value_mbs(num_paths=300, num_periods=360, oas=oas)
        rows.append({
            "OAS (bps)":   oas * 100,
            "Price ($)":   round(res["mbs_price"], 4),
            "Std Dev ($)": round(res["std_error"], 4),
        })

    return pd.DataFrame(rows)

# Usage:
pool = create_sample_mortgage_pool()
gp_oas_df = gauss_plus_oas_curve(pool)
print("\nGauss+ Price-OAS Curve:")
print(gp_oas_df.to_string(index=False))


if __name__ == "__main__":
    print("\nMBS Valuation Model - Quick Start Examples")
    print("=" * 60)
    print("\nRun individual examples above to see different features.")
    print("Copy patterns to build your own analysis.\n")
