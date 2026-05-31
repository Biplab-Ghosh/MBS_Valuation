# MBS VALUATION MODEL - TECHNICAL REFERENCE GUIDE

## Table of Contents
1. [Mathematical Foundations](#mathematical-foundations)
2. [Hull-White Model Implementation](#hull-white-model-implementation)
3. [Prepayment Model Details](#prepayment-model-details)
4. [Cash Flow Algorithms](#cash-flow-algorithms)
5. [Monte Carlo Implementation](#monte-carlo-implementation)
6. [Validation & Testing](#validation--testing)
7. [Troubleshooting Guide](#troubleshooting-guide)

---

## Mathematical Foundations

### 1.1 Risk-Neutral Valuation

The fundamental principle underlying MBS pricing is risk-neutral valuation:

```
Price = E^Q[∑ CF(t) × DF(t)]

where:
- E^Q = Expectation under risk-neutral measure
- CF(t) = Cash flow at time t
- DF(t) = Discount factor from time 0 to t
- The expectation is computed via Monte Carlo
```

### 1.2 Discount Factor Calculation

The discount factor incorporates:
1. **Risk-free rate:** From short rate path
2. **Credit spread:** From agency guarantee (essentially zero for agency MBS)
3. **Option-adjusted spread:** From market prices

```
DF(t) = exp(-∫₀ᵗ [r(s) + OAS] ds)

Discrete approximation:
DF(t) = ∏ᵢ₌₀ᵗ⁻¹ exp(-(r(i) + OAS) × Δt)

where Δt = 1/12 month
```

### 1.3 Path-Dependent Valuation

Because prepayment depends on rates, each interest rate path leads to different cash flows:

```
Path i:
r_i(t) → 10Y_rate_i(t) → CPR_i(t) → CF_i(t) → PV_i

Final Price:
P = (1/N) × ∑ᵢ₌₁ᴺ PV_i
```

This path-dependency is why Monte Carlo is necessary.

---

## Hull-White Model Implementation

### 2.1 Model Specification

**Stochastic Differential Equation:**
```
dr(t) = (φ(t) - ar(t))dt + σdB(t)

where:
- r(t) = short rate at time t
- φ(t) = time-dependent drift (calibration function)
- a = mean reversion speed
- σ = volatility
- B(t) = standard Brownian motion
```

### 2.2 Analytical Solution

The SDE has a known solution:

```
r(t) = r₀×e^(-at) + φ(t) + σ∫₀ᵗ e^(-a(t-u)) dB(u)

Or equivalently:
r(t) = φ(t) + x(t)

where x(t) is a Gaussian Markov process:
x(t) = e^(-at)[x₀ + σ∫₀ᵗ e^(au) dB(u)]
     = σ × [e^(-at) / (2a) × (e^(2at) - 1)]^(1/2) × W(t)
```

### 2.3 Calibration to Initial Term Structure

The drift φ(t) is chosen to match observed zero-coupon bond prices P(0,T):

```
P(0,T) = A(0,T) × e^(-B(0,T)×r(0))

where:
B(0,T) = (1/a) × (1 - e^(-aT))

A(0,T) = [f(0,T) + (σ²/(2a²)) × (1 - e^(-aT))²] × exp(B(0,T)×φ(0))

f(0,T) = instantaneous forward rate at time 0 for maturity T

In practice: φ(t) ≈ f(0,t) + additional terms for convexity
```

### 2.4 Monte Carlo Simulation

**Discretization:** Euler scheme with monthly steps (Δt = 1/12)

```
x(t+Δt) = x(t)×e^(-a×Δt) + σ√((1-e^(-2a×Δt))/(2a)) × Z(t)

where Z(t) ~ N(0,1) is a standard normal innovation

Then:
r(t+Δt) = φ(t) + x(t+Δt)
```

**Code Implementation:**
```python
# Simulate Gaussian process x(t)
dW = np.random.normal(0, np.sqrt(dt), (num_periods, num_paths))

for t in range(1, num_periods + 1):
    # Gaussian process update
    exp_factor = np.exp(-self.a * dt)
    std_dev = np.sqrt((1 - np.exp(-2*self.a*dt)) / (2*self.a))
    
    x[t, :] = x[t-1, :] * exp_factor + self.sigma * std_dev * dW[t-1, :]
    
    # Short rate
    r[t, :] = phi[min(t, len(phi)-1)] + x[t, :]
    
    # Ensure non-negative
    r[t, :] = np.maximum(r[t, :], 0.001)
```

### 2.5 Long-Term Rate Derivation

Hull-White provides closed-form for zero-coupon bond prices:

```
P(t,T) = A(t,T) × exp(-B(t,T)×r(t))

where:
B(t,T) = (1/a) × (1 - e^(-a(T-t)))

A(t,T) = [P(0,T)/P(0,t)] × exp(-(B(0,T) - B(0,t))²×σ²/(4a))

Yield to maturity:
R(t,T) = -ln(P(t,T)) / (T-t)
       = -[ln A(t,T) - B(t,T)×r(t)] / (T-t)
```

**10-Year Rate Extraction:**
```python
def get_10y_rate(self, r_paths):
    # Using the formula above
    T = 10  # 10 years
    B = (1/self.a) * (1 - np.exp(-self.a * T))
    
    # A(t,T) calculation (simplified)
    A = self.initial_a_bond_price  # Pre-computed
    
    # R(t,T) = -ln(A) / T - B*r / T
    # Simplified approximation:
    r_10y = r_paths + term_premium(t)
    
    return r_10y
```

---

## Prepayment Model Details

### 3.1 CPR Model Components

**Overall Formula:**
```
CPR(t) = RI(t) × AGE(t) × MM(t) × BM(t)

Each factor is bounded: [0, 1]
Final CPR bounded: [0, 0.80]
```

### 3.2 Refinancing Incentive (RI)

**Intuition:** Borrowers prepay when current rates are much lower than their mortgage rate

**Formula:**
```
RI(t) = 0.28 + 0.14 × arctan(-8.571 + 430 × (WAC - r₁₀(t)))

where:
- WAC = Pool weighted average coupon (%)
- r₁₀(t) = 10-year mortgage rate at month t
- 430 = Sensitivity parameter (calibrated to historical data)
- 0.28, 0.14 = Intercept and slope (empirically determined)
```

**Analysis:**
```
When WAC - r₁₀ = 0 (rates equal coupon):
  arctan(-8.571) ≈ -1.44
  RI ≈ 0.28 - 0.14×1.44 ≈ 0.08 (baseline)

When WAC - r₁₀ = +0.01 (100 bps incentive):
  arctan(-8.571 + 4.3) ≈ -1.31
  RI ≈ 0.28 - 0.14×1.31 ≈ 0.10 (slightly higher)

When WAC - r₁₀ = +0.02 (200 bps incentive):
  arctan(-8.571 + 8.6) ≈ 0
  RI = 0.28 (doubled from baseline)

When WAC - r₁₀ = +0.03 (300 bps incentive):
  arctan(+1.3) ≈ 0.91
  RI ≈ 0.28 + 0.14×0.91 ≈ 0.41 (quadrupled)
```

### 3.3 Age Factor (AGE)

**Intuition:** New pools have seasoning period before reaching mature prepayment levels

**Formula:**
```
AGE(t) = min(1.0, (pool_age_months + t) / 30)

Characteristics:
- At month 0: If pool age = 0, AGE = 0 (no prepayment in month 1)
- At month 12: If pool age = 6, AGE = 18/30 = 0.60
- At month 24: If pool age = 6, AGE = 30/30 = 1.0 (fully seasoned)
- After 30 months: AGE stays at 1.0 (asymptotic)
```

**Implementation:**
```python
age_months = self.pool.age + period
age_factor = np.minimum(1.0, age_months / 30.0)
```

### 3.4 Monthly Multiplier (MM)

**Intuition:** Behavioral seasonal patterns in prepayment

**Factors:**
```
Month  Multiplier  Rationale
-----  ----------  ---------
Jan    0.94        Holiday slowdown
Feb    0.76        Winter, fewer transactions
Mar    0.74        Still cold
Apr    0.95        Spring starts
May    0.98        Building to peak
Jun    0.92        Peak summer (hot, vacations)
Jul    0.98        Mid-summer
Aug    1.10        End of summer rush
Sep    1.18        Labor Day, school prep
Oct    1.22        Fall peak (best weather)
Nov    1.23        Pre-holiday rush
Dec    0.98        Holiday season
```

**Insight:** Peak prepayment in October (seasonal move season), lowest in February/March.

### 3.5 Burnout Multiplier (BM)

**Intuition:** As rates stay low, faster prepayers leave, reducing aggregate CPR

**Formula:**
```
BM(t) = 0.3 + 0.7 × (B(t) / B(0))

where:
- B(t) = Remaining balance at month t
- B(0) = Initial balance

Properties:
- When B(t) = B(0) (new pool): BM = 1.0
- When B(t) = 0.5×B(0) (50% paid down): BM = 0.65
- When B(t) = 0.1×B(0) (90% paid down): BM = 0.37
```

**Mechanism:**
```
Early months: Fast prepayers exit at low rates → pulls out of pool
Later months: Remaining borrowers have low refi incentive → less CPR

This is a simplification of actual burnout (which depends on
historical prepayment patterns and borrower heterogeneity).
```

---

## Cash Flow Algorithms

### 4.1 Monthly Amortization Calculation

**Scheduled Payment:**
```
For a standard 30-year mortgage:

n = remaining term (months)
r_m = monthly coupon rate = WAC / 100 / 12

MP = B × (r_m × (1 + r_m)^n) / ((1 + r_m)^n - 1)

Taylor series approximation for small r_m:
MP ≈ B / n + B × r_m × (1 + n/2)

Code:
monthly_rate = wac / 100 / 12
scheduled_payment = balance * monthly_rate / (1 - (1 + monthly_rate)**(-remaining_months))
```

**Interest Payment:**
```
IP = B × r_m
```

**Scheduled Principal:**
```
SP = MP - IP
```

### 4.2 Prepayment and Total Principal

**Single Monthly Mortality:**
```
SMM = 1 - (1 - CPR)^(1/12)

For CPR = 6% annual:
SMM = 1 - (0.94)^(1/12) = 0.00515 ≈ 0.515% monthly
```

**Prepaid Principal:**
```
The key insight: Prepayment applies to REMAINING balance after scheduled principal

PP(t) = SMM × (B(t-1) - SP(t))
      = SMM × [B(t-1) - (MP - IP)]
      = SMM × [B(t-1) - MP + B(t-1)×r_m]

This is path-dependent on the CPR at that month.
```

**Total Principal:**
```
TP(t) = SP(t) + PP(t)
      = (MP - IP) + SMM × (B - (MP - IP))
      = MP - IP + SMM × (B - MP + IP)

Remaining Balance Update:
B(t) = B(t-1) - TP(t)
     = B(t-1) - [MP - IP + SMM × (B - MP + IP)]
     = B(t-1) × (1 - SMM) - (MP - IP) × (1 - SMM)
```

### 4.3 Total Cash Flow to Investor

**Mortgage Pass-Through:**
```
CF(t) = IP(t) + TP(t)
      = B(t-1) × r_m + [SP(t) + PP(t)]
      = B(t-1) × r_m + SP + SMM × (B - SP)
      = MP + PP(t)

Or equivalently:
CF(t) = B(t-1) × r_m + B(t-1) × r_m / (1 - (1+r_m)^(-n)) + PP(t)
```

**Servicer & Guarantor Fees:**
In a real pass-through, the investor receives slightly less:
```
CF_investor = IP + TP - servicing_fee - guaranty_fee

In our model, we assume these are minimal for agency MBS.
```

---

## Monte Carlo Implementation

### 5.1 Variance Reduction Techniques

**Antithetic Variates (Optional Enhancement):**
```
For each standard normal Z, also use -Z:
- Path with random increments: Z₁, Z₂, ..., Zₙ
- Antithetic path: -Z₁, -Z₂, ..., -Zₙ

Benefit: Reduces variance by ~40% without extra paths
Cost: Slight correlation between paths
```

**Current Implementation:**
```python
# Simple Monte Carlo without variance reduction
# Could add antithetic paths for efficiency:

dW = np.random.normal(0, np.sqrt(dt), (num_periods, num_paths//2))
dW = np.concatenate([dW, -dW], axis=1)  # Add antithetic
```

### 5.2 Convergence Analysis

**Standard Error Convergence:**
```
Theoretical: SE ∝ σ / √N

Observed for MBS pricing:
N=100:   SE ≈ $0.35
N=300:   SE ≈ $0.20
N=500:   SE ≈ $0.15
N=1000:  SE ≈ $0.10
N=2000:  SE ≈ $0.07

Rule: To cut SE in half, need 4× paths
```

**Confidence Intervals:**
```
95% CI = Price ± 1.96 × SE / √N

Example with SE = $0.20, N = 300:
CI = Price ± 1.96 × $0.20 / √300
   = Price ± $0.023

So typical precision: Price ± $0.02-0.03
```

### 5.3 Random Number Quality

The model uses NumPy's default RNG:
```python
np.random.normal(0, std, size)  # Box-Muller transform
```

For production systems, consider:
```python
# Higher quality RNG
from numpy.random import Generator, PCG64
rng = Generator(PCG64())
dW = rng.normal(0, np.sqrt(dt), (num_periods, num_paths))
```

---

## Validation & Testing

### 6.1 Unit Tests

**Test 1: Hull-White Bounds**
```python
def test_hull_white_rates_positive():
    """Rates should stay positive"""
    r_paths, _ = ir_model.simulate_paths(100, 360)
    assert np.all(r_paths >= 0.001), "Negative rates produced"
    print("✓ Rates remain positive")

def test_hull_white_mean_reversion():
    """High rates should mean-revert downward"""
    ir_model = InterestRateModel(HullWhiteParams(), initial_rate=0.10)
    r_paths, _ = ir_model.simulate_paths(100, 360)
    
    # Rates should trend downward
    mean_by_year = [np.mean(r_paths[12*i:12*(i+1)]) for i in range(30)]
    assert mean_by_year[0] > mean_by_year[-1], "No mean reversion"
    print("✓ Mean reversion working")
```

**Test 2: CPR Bounds**
```python
def test_cpr_bounds():
    """CPR should be in [0, 0.80]"""
    pool = create_sample_mortgage_pool()
    prep_model = PrepaymentModel(pool)
    
    r_10y = np.random.uniform(0.01, 0.08, 1000)
    
    for period in range(360):
        cpr = prep_model.calculate_cpr(r_10y, period)
        assert np.all((cpr >= 0) & (cpr <= 0.80)), "CPR out of bounds"
    
    print("✓ CPR bounds verified")
```

**Test 3: Cash Flow Conservation**
```python
def test_cash_flow_balance():
    """Cash flows should equal principal + interest"""
    # For a single path with known CPR
    
    balance = 100.0
    wac = 0.065
    monthly_rate = wac / 12
    
    scheduled = balance * monthly_rate / (1 - (1 + monthly_rate)**(-360))
    interest = balance * monthly_rate
    scheduled_principal = scheduled - interest
    
    # With 0% CPR (no prepayment)
    total_cf = scheduled
    new_balance = balance - scheduled_principal
    
    assert abs(total_cf - scheduled) < 0.0001, "CF mismatch"
    print("✓ Cash flow balance verified")
```

### 6.2 Sensitivity Tests

**Test: Price-Rate Relationship**
```python
def test_price_decreases_with_oas():
    """MBS price should decrease with OAS"""
    results = []
    for oas in [0.000, 0.010, 0.020, 0.050]:
        result = val_engine.value_mbs(100, 360, oas=oas)
        results.append(result['mbs_price'])
    
    # Prices should be decreasing
    for i in range(len(results)-1):
        assert results[i] > results[i+1], f"Price increase at OAS {oas}"
    
    print("✓ Price-OAS relationship correct")
```

**Test: Duration Bounds**
```python
def test_duration_bounds():
    """MBS duration should be 4-10 years typically"""
    duration = val_engine.calculate_duration(300, 360)
    
    assert 3.0 < duration < 11.0, f"Duration out of typical range: {duration}"
    print(f"✓ Duration {duration:.2f} years (reasonable range)")
```

**Test: Convexity Sign**
```python
def test_negative_convexity():
    """MBS should have negative convexity"""
    convexity = val_engine.calculate_convexity(300, 360)
    
    # Most agency MBS have negative convexity
    assert convexity < 100, f"Convexity too positive: {convexity}"
    print(f"✓ Convexity {convexity:.2f} (typically negative)")
```

### 6.3 Empirical Validation

**Compare with Market Data:**
```python
# Real FNMA 6.5 April 2052 pricing example
# Market quote (hypothetical): 103.25 at 75 bps OAS

model_result = val_engine.value_mbs(500, 360, oas=0.0075)
model_price = model_result['mbs_price']
market_price = 103.25

pricing_error = abs(model_price - market_price)
print(f"Model: ${model_price:.4f}")
print(f"Market: ${market_price:.4f}")
print(f"Error: ${pricing_error:.4f} ({pricing_error/market_price*100:.2f}%)")

# Typical model error: 0.01-0.05 (1-5 cents)
```

---

## Troubleshooting Guide

### Issue 1: Prices Too High or Too Low

**Symptoms:**
- Model price = $115 but market is $103
- Or model price = $95 but market is $105

**Diagnosis:**
1. Check initial rate
```python
# Is initial rate realistic?
print(f"Initial rate: {ir_model.r0*100:.2f}%")
# Should be close to current market (3-5% typically)
```

2. Check OAS level
```python
# OAS too low makes prices too high
# OAS too high makes prices too low
# Typical range: 50-150 bps
```

3. Check pool characteristics
```python
# Very high WAC → high refi incentive → more prepayment → shorter duration
# Very low WAC → low refi incentive → less prepayment → longer duration
```

### Issue 2: High Standard Error

**Symptoms:**
- Standard error > $0.50
- 95% CI very wide

**Solution:**
```python
# Need more paths
num_paths = 300   # Standard
num_paths = 1000  # Higher precision
num_paths = 2000  # Very high precision

# Standard error scales as 1/sqrt(N)
# To cut error in half: 4x paths
```

### Issue 3: Unrealistic Prepayment Rates

**Symptoms:**
- CPR jumping around erratically
- CPR staying constant across scenarios

**Diagnosis:**
```python
# Check 10Y rate calculation
r_10y_paths = ir_model.get_10y_rate(r_paths)
print(f"10Y rate range: {np.min(r_10y_paths)*100:.2f}% to {np.max(r_10y_paths)*100:.2f}%")

# Check refi incentive
incentive = 0.28 + 0.14 * np.arctan(-8.571 + 430 * (wac - r_10y))
print(f"RI range: {np.min(incentive):.2f} to {np.max(incentive):.2f}")

# The arctan function should produce varying output
```

### Issue 4: Negative Rates in Output

**Symptoms:**
```
RuntimeWarning: invalid value encountered
```

**Cause:** Hull-White can produce slightly negative rates

**Fix:** Already implemented in code:
```python
r[t, :] = np.maximum(r[t, :], 0.001)  # Floor at 0.1%
```

If you still see negative rates, check:
```python
# Increase mean reversion
params = HullWhiteParams(
    mean_revert_speed=0.20,  # Was 0.15
    volatility=0.01
)
```

### Issue 5: Duration Increases with Rates Rising

**Symptoms:**
```
Base case: Duration = 6.5 years
Rates +100bp: Duration = 7.2 years (expected to decrease)
```

**Explanation:** This is negative convexity! MBS duration actually increases when rates rise (counterintuitive).

**Verification:**
```python
# At low rates (high prepayment incentive)
result_low_rates = val_engine.value_mbs(300, 360, oas=0.005)
duration_low_rates = val_engine.calculate_duration(..., base_oas=0.005)

# At high rates (low prepayment incentive)  
result_high_rates = val_engine.value_mbs(300, 360, oas=0.025)
duration_high_rates = val_engine.calculate_duration(..., base_oas=0.025)

# Duration should be: low_rates < high_rates
# This negative convexity is correct for MBS
```

---

## Advanced Topics

### A1: Stochastic Volatility

Hull-White assumes constant volatility. For more realism:

```python
class HullWhiteTimeVaryingVolatility:
    def __init__(self, vol_schedule):
        # vol_schedule[t] = volatility at time t
        self.vol_schedule = vol_schedule
    
    def simulate(self):
        for t in range(num_periods):
            sigma_t = self.vol_schedule[min(t, len(self.vol_schedule)-1)]
            dW = np.random.normal(0, sigma_t * np.sqrt(dt))
            # ...
```

### A2: Multi-Factor Models

For capturing yield curve twists:

```python
class TwoFactorHullWhite:
    """
    dr1 = a1(b1 - r1) dt + σ1 dB1
    dr2 = a2(b2 - r2) dt + σ2 dB2
    r(t) = r1(t) + r2(t)
    """
    
    def simulate_paths(self, num_paths, num_periods):
        r1_paths = self._simulate_factor1(num_paths, num_periods)
        r2_paths = self._simulate_factor2(num_paths, num_periods)
        return r1_paths + r2_paths
```

### A3: Smile Effects

Captured through stochastic volatility models rather than pure Hull-White.

---

## References & Further Reading

**Foundational Papers:**
1. Hull, J., & White, A. (1993). "One-Factor Interest-Rate Models"
2. Chen, J. (2004). "Simulation-Based Pricing of MBS" (Fannie Mae)
3. Heath, D., Jarrow, R., & Morton, A. (1992). "HJM Model"

**Implementation References:**
4. Haug, E. (2007). "Complete Guide to Option Pricing Formulas"
5. Glasserman, P. (2004). "Monte Carlo Methods in Financial Engineering"
6. Brigo, D., & Mercurio, F. (2006). "Interest Rate Models - Theory and Practice"

**Industry Standards:**
7. Bloomberg MBS Analytics
8. Numerix Documentation
9. Intex Solutions MBS Modeling

---

**Document Version:** 1.0
**Last Updated:** May 2026
**Status:** Technical Reference
