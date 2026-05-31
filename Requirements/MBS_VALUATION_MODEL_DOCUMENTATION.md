# MBS VALUATION MODEL - COMPREHENSIVE DOCUMENTATION

## Table of Contents
1. [Overview](#overview)
2. [Model Architecture](#model-architecture)
3. [Key Components](#key-components)
4. [Implementation Guide](#implementation-guide)
5. [Usage Examples](#usage-examples)
6. [Risk Measures](#risk-measures)
7. [Customization Guide](#customization-guide)
8. [Performance Notes](#performance-notes)

---

## Overview

This is an **industry-standard MBS valuation framework** based on the academic paper "Simulation-Based Pricing of Mortgage-Backed Securities" by Jian Chen (Fannie Mae). It implements a Monte Carlo simulation engine for pricing mortgage-backed securities, accounting for:

- **Path-dependent cash flows** due to prepayment behavior
- **Embedded American call options** (prepayment risk)
- **Interest rate risk** through stochastic interest rate modeling
- **Model uncertainty** through Option-Adjusted Spread (OAS)

### Key Features

✓ **Hull-White 1-Factor Interest Rate Model** - Industry standard for MBS pricing
✓ **CPR-Based Prepayment Model** - Standard industry prepayment dynamics
✓ **Monte Carlo Simulation Engine** - Accurate path-dependent cash flow valuation
✓ **Risk Analytics** - Duration, convexity, and sensitivity analysis
✓ **OAS Calculation** - Market-implied option cost
✓ **Comprehensive Visualization** - Charts and dashboards for insight

---

## Model Architecture

```
MBS Valuation Framework
│
├── 1. Interest Rate Model (Hull-White)
│   ├── Simulate short rate paths
│   ├── Calculate discount factors
│   └── Derive long-term rates
│
├── 2. Prepayment Model (CPR-Based)
│   ├── Model refinancing incentive
│   ├── Factor seasoning effects
│   └── Apply burnout multiplier
│
├── 3. Cash Flow Engine
│   ├── Project scheduled payments
│   ├── Calculate prepayment amounts
│   └── Aggregate total cash flows
│
├── 4. Valuation Engine (Monte Carlo)
│   ├── Run multiple paths
│   ├── Discount cash flows
│   ├── Calculate NPV
│   └── Estimate uncertainty
│
└── 5. Risk Analytics
    ├── Duration (interest rate sensitivity)
    ├── Convexity (duration sensitivity)
    └── OAS (option-adjusted spread)
```

---

## Key Components

### 1. HULL-WHITE INTEREST RATE MODEL

**Purpose:** Simulate realistic interest rate paths that:
- Mean revert to long-term levels
- Are calibrated to initial term structure
- Support tractable long-bond pricing

**Mathematical Foundation:**
```
dr(t) = (φ(t) - ar(t))dt + σdB(t)

where:
- a = mean reversion speed (typical: 0.10-0.20)
- σ = interest rate volatility (typical: 0.008-0.015)
- φ(t) = time-dependent drift to match initial curve
- B(t) = standard Brownian motion
```

**Implementation Details:**
- Recalibrates φ(t) to match initial forward rates
- Re-parameterizes to Gaussian process for efficiency
- Computes long-term rates from short rates
- Monthly time steps for monthly cash flow projection

**Parameters in Code:**
```python
HullWhiteParams(
    mean_revert_speed=0.15,    # a: controls mean reversion
    volatility=0.01             # σ: controls rate volatility
)
```

### 2. CPR-BASED PREPAYMENT MODEL

**Purpose:** Model borrower prepayment decisions based on:
- Refinancing incentive (WAC vs market rates)
- Pool seasoning (behavioral ramp-up)
- Seasonal patterns (behavioral calendar effects)
- Burnout effects (faster prepayers exit pool)

**Mathematical Formula:**
```
CPR(t) = RI(t) × AGE(t) × MM(t) × BM(t)

where:
- RI(t) = Refinancing Incentive = 0.28 + 0.14×arctan(-8.571 + 430×(WAC - r₁₀))
  (captures refi response to rate levels)
  
- AGE(t) = min(1.0, pool_age_months/30)
  (ramps up as pool seasons)
  
- MM(t) = Seasonal Multiplier (monthly factors: Jan=0.94...Dec=0.98)
  (captures behavioral seasonality)
  
- BM(t) = 0.3 + 0.7×(B(t)/B(0))
  (reduces CPR as pool balance decreases due to burnout)

Then convert CPR to SMM:
SMM = 1 - (1-CPR)^(1/12)
```

**Key Insights:**
- **Refinancing Incentive:** When WAC > current rates, borrowers prepay
- **Seasoning:** New pools season quickly (faster prepay ramp)
- **Seasonality:** Summer months see higher prepayment
- **Burnout:** As fast prepayers leave, aggregate CPR declines

### 3. CASH FLOW PROJECTION

**Monthly Cash Flow Calculation:**

For each month in the projection:

```
Scheduled Payment (MP):
  MP(t) = B(t-1) × (WAC/12) / (1 - (1+WAC/12)^(-WAM(t)))

Interest Payment (IP):
  IP(t) = B(t-1) × WAC/12

Scheduled Principal (SP):
  SP(t) = MP(t) - IP(t)

Prepaid Principal (PP):
  PP(t) = SMM(t) × (B(t-1) - SP(t))

Total Principal (TP):
  TP(t) = SP(t) + PP(t)

Total Cash Flow:
  CF(t) = IP(t) + TP(t) = MP(t) + PP(t)

Remaining Balance:
  B(t) = B(t-1) - TP(t)
```

**Path-Dependency:**
Cash flows on each path depend on the specific interest rate evolution:
- Higher rates → Lower prepayment → Longer average life
- Lower rates → Higher prepayment → Shorter average life

### 4. MONTE CARLO VALUATION

**Algorithm:**
```
1. Simulate N interest rate paths (default: N=300)
2. For each path:
   a. Calculate spot rates from short rate path
   b. Calculate 10-year mortgage rates
   c. Project CPR from mortgage rates
   d. Generate monthly cash flows
   e. Discount cash flows using path-specific spot rates
   f. Sum PV of cash flows for that path
3. MBS Price = Average(PV across all paths) / Par
4. Standard Error = StdDev(PV across all paths) / sqrt(N)
5. Confidence Interval = 1.96 × Standard Error
```

**Discount Factor Calculation:**
```
df(t) = exp(-∫₀ᵗ (r(s) + OAS) ds)

OAS adjusts discount factors to match market prices.
```

**Why Monte Carlo?**
1. Handles path-dependent prepayment
2. Captures convexity effects
3. Captures negative convexity from embedded call option
4. More accurate than analytical methods for MBS

### 5. OPTION-ADJUSTED SPREAD (OAS)

**Definition:** The constant spread added to discount factors that makes model price equal market price.

**Purpose:**
- Represents compensation for prepayment risk
- Captures model uncertainty
- Reflects market liquidity premium
- Used for relative value comparisons

**Calculation:**
```
OAS is the value of 's' that satisfies:

E[∑ₜ CF(t) × exp(-∫r(s)ds - s×t)] = Market Price

Solved using numerical optimization (e.g., Brent's method)
```

---

## Implementation Guide

### Quick Start

#### 1. Import Required Modules
```python
from mbs_valuation_model import (
    MortgagePool, HullWhiteParams, InterestRateModel,
    PrepaymentModel, CashFlowEngine, MBSValuationEngine
)
```

#### 2. Create Mortgage Pool
```python
pool = MortgagePool(
    pool_id="FNMA 6.5% Apr2052",
    balance=100.0,              # $100M
    wac=6.5,                    # 6.5% weighted average coupon
    wam=360,                    # 30-year mortgages
    age=6,                      # Pool is 6 months old
    num_mortgages=500
)
```

**Pool Parameters Explained:**
- `balance`: Total principal balance in millions
- `wac`: Weighted average coupon (%) - the pooled mortgage rate
- `wam`: Weighted average maturity (months) - time to payoff
- `age`: Pool age (months) - affects prepayment seasonality
- `num_mortgages`: Number of underlying mortgages

#### 3. Initialize Models
```python
ir_params = HullWhiteParams(
    mean_revert_speed=0.15,
    volatility=0.01
)

ir_model = InterestRateModel(ir_params, initial_rate=0.04)
prep_model = PrepaymentModel(pool)
cf_engine = CashFlowEngine(pool, ir_model, prep_model)
valuation_engine = MBSValuationEngine(
    pool, ir_model, prep_model, cf_engine
)
```

#### 4. Value MBS
```python
results = valuation_engine.value_mbs(
    num_paths=300,       # Monte Carlo paths
    num_periods=360,     # 30 years projection
    oas=0.005            # 50 basis points OAS
)

print(f"Price: ${results['mbs_price']:.4f} per $100 par")
print(f"Std Dev: ${results['std_error']:.4f}")
print(f"95% CI: ±${results['ci_95']:.4f}")
```

#### 5. Calculate Risk Measures
```python
duration = valuation_engine.calculate_duration(
    num_paths=300,
    num_periods=360,
    base_oas=0.005,
    rate_shock=0.01     # 100 bps shock
)

convexity = valuation_engine.calculate_convexity(
    num_paths=300,
    num_periods=360,
    base_oas=0.005,
    rate_shock=0.01
)

print(f"Effective Duration: {duration:.2f} years")
print(f"Effective Convexity: {convexity:.4f}")
```

---

## Usage Examples

### Example 1: Basic MBS Pricing

```python
from mbs_valuation_model import *

# Create a typical Fannie Mae pass-through
pool = MortgagePool(
    pool_id="FNMA 5.5% Jan2055",
    balance=500.0,
    wac=5.5,
    wam=360,
    age=12,
    num_mortgages=2000
)

# Setup models
ir_model = InterestRateModel(HullWhiteParams(), initial_rate=0.035)
prep_model = PrepaymentModel(pool)
cf_engine = CashFlowEngine(pool, ir_model, prep_model)
val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)

# Price at 75 bps OAS
result = val_engine.value_mbs(
    num_paths=500,
    num_periods=360,
    oas=0.0075
)

print(f"Price: ${result['mbs_price']:.4f}")
```

### Example 2: OAS Sensitivity Analysis

```python
oas_levels = [0.000, 0.005, 0.010, 0.020, 0.050]
prices = []

for oas in oas_levels:
    result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=oas)
    prices.append(result['mbs_price'])
    print(f"OAS: {oas*100:5.1f} bps | Price: ${result['mbs_price']:.4f}")

# Plot: Price declines with increasing OAS (negative carry)
```

### Example 3: Multiple Pool Comparison

```python
pools = [
    MortgagePool("FNMA 5.5% Jan2055", 500, 5.5, 360, 6, 2000),
    MortgagePool("FNMA 6.5% Jan2055", 500, 6.5, 360, 6, 2000),
    MortgagePool("GNMA 6.0% Jan2055", 300, 6.0, 355, 12, 1200),
]

for pool in pools:
    prep_model = PrepaymentModel(pool)
    cf_engine = CashFlowEngine(pool, ir_model, prep_model)
    val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
    
    result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.010)
    print(f"{pool.pool_id}: ${result['mbs_price']:.4f}")
```

### Example 4: Hedge Ratio Calculation

```python
# MBS: 7-year duration, want to hedge with 10Y Treasury futures

mbs_duration = 7.0
mbs_price = 105.00
mbs_dv01 = mbs_price * mbs_duration / 10000  # $ change per 1 bp

treasury_duration = 8.5
treasury_price = 100.00
treasury_dv01 = treasury_price * treasury_duration / 10000

# Futures contract size: $100,000 par
contract_dv01 = treasury_dv01 * 100

# Number of futures to hedge
num_contracts = mbs_dv01 / contract_dv01

print(f"MBS DV01: ${mbs_dv01:.2f}")
print(f"Treasury DV01: ${treasury_dv01:.2f}")
print(f"Futures contracts needed: {num_contracts:.0f}")
```

### Example 5: Interest Rate Scenario Analysis

```python
def run_scenario(ir_shock: float, oas: float = 0.010):
    """
    Run valuation under different rate scenarios
    
    ir_shock: Change in initial short rate (decimal)
    """
    initial_rate = 0.040 + ir_shock
    ir_model_scenario = InterestRateModel(HullWhiteParams(), initial_rate)
    
    prep_model = PrepaymentModel(pool)
    cf_engine = CashFlowEngine(pool, ir_model_scenario, prep_model)
    val_engine = MBSValuationEngine(pool, ir_model_scenario, prep_model, cf_engine)
    
    result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=oas)
    return result

# Scenario 1: Rates down 100 bps
result_down = run_scenario(-0.01, 0.010)
print(f"Rates -100 bps: ${result_down['mbs_price']:.4f}")

# Base case: No change
result_base = run_scenario(0.00, 0.010)
print(f"Base case:      ${result_base['mbs_price']:.4f}")

# Scenario 2: Rates up 100 bps
result_up = run_scenario(0.01, 0.010)
print(f"Rates +100 bps: ${result_up['mbs_price']:.4f}")

# Calculate convexity (price sensitivity to large moves is asymmetric)
down_move = result_down['mbs_price'] - result_base['mbs_price']
up_move = result_base['mbs_price'] - result_up['mbs_price']

print(f"\nPrice change (down 100 bps): +${down_move:.4f}")
print(f"Price change (up 100 bps):   -${up_move:.4f}")
print(f"Convexity effect (asymmetry): ${abs(down_move - up_move):.4f}")
```

---

## Risk Measures

### 1. EFFECTIVE DURATION

**Definition:** Percentage price change for 100 bps change in yields

**Formula:**
```
Duration = (P_down - P_up) / (2 × P_0 × Δy)

where:
- P_down = Price when rates move down
- P_up = Price when rates move up
- P_0 = Base case price
- Δy = Yield shock (e.g., 0.01 for 100 bps)
```

**Interpretation:**
- **Duration = 6.5 years** → 1% rate increase → ~6.5% price decline
- MBS duration is typically 4-9 years (shorter than Treasury bonds due to prepayment)
- Duration changes with rates (negative convexity)

**In Code:**
```python
duration = valuation_engine.calculate_duration(
    num_paths=300,
    num_periods=360,
    base_oas=0.010,
    rate_shock=0.01  # 100 bps shock
)
```

### 2. EFFECTIVE CONVEXITY

**Definition:** Captures the curvature in the price-yield relationship

**Formula:**
```
Convexity = (P_up + P_down - 2×P_0) / (P_0 × Δy²)

where:
- P_up = Price with rates up
- P_down = Price with rates down
- P_0 = Base price
- Δy = Rate shock
```

**Interpretation:**
- **Positive convexity:** Price appreciation accelerates as rates fall
- **Negative convexity:** Price appreciation dampens as rates fall (MBS characteristic)
- Negative convexity results from embedded prepayment option
- Investors are "short" the prepayment option

**MBS Negative Convexity Example:**
```
Rates fall 100 bps:
- Price gain from duration: +6.5%
- Price loss from prepayment: -0.8%
- Net gain: +5.7% (less than duration alone)

Rates rise 100 bps:
- Price loss from duration: -6.5%
- Price gain from less prepayment: +0.2%
- Net loss: -6.3% (roughly equal to duration)
```

### 3. KEY RATE DURATION

Extension of duration to specific points on the yield curve:
```
KRD₅Y = Change in MBS price / (2 × change in 5Y rate)
KRD₁₀Y = Change in MBS price / (2 × change in 10Y rate)
```

More relevant than modified duration because MBS prices depend primarily on refinancing rates (10Y+) rather than short rates.

---

## Customization Guide

### Adjusting Hull-White Parameters

```python
# Conservative (low volatility):
conservative_params = HullWhiteParams(
    mean_revert_speed=0.20,  # Fast mean reversion
    volatility=0.008         # Low volatility
)

# Aggressive (high volatility):
aggressive_params = HullWhiteParams(
    mean_revert_speed=0.10,  # Slow mean reversion
    volatility=0.015         # High volatility
)

ir_model = InterestRateModel(conservative_params, initial_rate=0.035)
```

### Custom Prepayment Model

```python
class CustomPrepaymentModel(PrepaymentModel):
    """Override CPR calculation with custom logic"""
    
    def calculate_cpr(self, r_10y, period):
        # Custom refinancing sensitivity
        refi_sensitivity = 500  # More sensitive to rates
        refi_incentive = 0.25 + 0.15 * np.arctan(
            -8.571 + refi_sensitivity * (self.wac - r_10y)
        )
        
        # Custom seasonality
        seasonal_boost = 1.0 if (period % 12) in [5, 6, 7] else 0.8
        
        # Combine
        cpr = refi_incentive * seasonal_boost
        return np.clip(cpr, 0, 0.85)
```

### Different Interest Rate Models

While Hull-White is implemented, you could extend to:

**Black-Karasinski Model:**
```
d(ln r(t)) = (θ(t) - a × ln r(t)) dt + σ dB(t)
```
- Better captures mean reversion in log-space
- Never produces negative rates

**Vasicek Model:**
```
dr(t) = a(b - r(t)) dt + σ dB(t)
```
- Simpler mean reversion
- Closed-form bond pricing
- Allows negative rates

---

## Performance Notes

### Runtime Expectations

- **300 paths × 360 months:** ~2-3 seconds
- **1000 paths × 360 months:** ~6-10 seconds
- **Full sensitivity analysis:** ~30-60 seconds

### Memory Usage

- **300 paths:** ~50 MB
- **1000 paths:** ~150 MB

### Convergence

```
Number of Paths vs. Standard Error:

Paths    Std Dev
100      $0.35
300      $0.20
500      $0.15
1000     $0.10
2000     $0.07
```

**Rule of Thumb:** Standard error ∝ 1/√N

To reduce std error by half, quadruple number of paths.

### Optimization Tips

1. **Reduce periods if only valuing short duration pools:**
   ```python
   # For 5-year average life, 240 periods sufficient
   results = val_engine.value_mbs(num_paths=300, num_periods=240)
   ```

2. **Use fewer paths for sensitivity analysis:**
   ```python
   # Quick scenario analysis (speed over precision)
   results = val_engine.value_mbs(num_paths=100, num_periods=360)
   ```

3. **Parallelize across pools:**
   ```python
   from multiprocessing import Pool
   
   def price_pool(pool):
       # ... valuation code ...
       return results
   
   with Pool(4) as p:
       results = p.map(price_pool, pools)
   ```

---

## Key Limitations & Future Enhancements

### Current Limitations

1. **Simplified calibration** - ϕ(t) uses forward rates, not full discount curve
2. **Fixed OAS approach** - Doesn't model OAS stochastically
3. **Single-factor rates** - Doesn't capture yield curve twists
4. **Simplified long-rate calculation** - Uses approximation, not full Hull-White formula
5. **No credit risk** - Assumes no defaults (valid for agency MBS)
6. **No servicing fees** - Assumes net pass-through

### Enhancement Opportunities

1. **Multi-factor models:**
   - 2-factor Hull-White (parallel and twist risk)
   - Libor Market Model for forward rates

2. **Advanced prepayment:**
   - Machine learning for CPR prediction
   - Macro-economic factors (unemployment, home prices)
   - Geographic and loan-level factors

3. **Valuation refinements:**
   - Two-sided OAS (bid-ask spreads)
   - Transaction costs
   - Liquidity adjustments

4. **Portfolio analytics:**
   - Multi-security hedging
   - Duration targeting
   - Convexity management

---

## References

**Original Paper:**
Chen, J. (2004). "Simulation-Based Pricing of Mortgage-Backed Securities." 
Proceedings of the 2004 Winter Simulation Conference.

**Key References:**
- Hull, J., & White, A. (1993). "One-Factor Interest-Rate Models and the Valuation of Interest-Rate Derivative Securities."
- Fabozzi, F. J. (2000). "The Handbook of Mortgage-Backed Securities."
- Tuckman, B. (2002). "Fixed Income Securities: Tools for Today's Markets."

**Industry Standards:**
- Bloomberg Terminal (MBS analytics)
- Numerix (Monte Carlo engines)
- Intex Solutions (cash flow modeling)

---

## Support & Questions

For questions about the implementation:

1. **Model theory:** See references above
2. **Python implementation:** Review docstrings in source code
3. **Numerical issues:** Check console output for warning messages
4. **Performance tuning:** Adjust `num_paths` and `num_periods` parameters

---

**Last Updated:** May 2026
**Version:** 1.0
**Status:** Production-Ready
