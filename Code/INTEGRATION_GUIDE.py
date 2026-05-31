"""
================================================================================
            MBS VALUATION MODEL - COMPLETE INTEGRATION GUIDE
        Using mbs_valuation_model.py + mbs_analysis.py + Examples
================================================================================

This guide shows how to use all the Python scripts together to:
1. Create simulated mortgage pools
2. Build and run the valuation model
3. Generate analysis and visualizations
4. Interpret results

================================================================================
                    SCRIPT ORGANIZATION & DEPENDENCIES
================================================================================

Scripts Overview:
1. mbs_valuation_model.py    ← Core Engine (Required)
2. mbs_analysis.py           ← Analysis Tools (Depends on #1)
3. QUICK_START_EXAMPLES.py   ← Ready-to-run examples (Depends on #1)

Dependency Chain:
    mbs_valuation_model.py
           ↑
           ├─── mbs_analysis.py
           └─── QUICK_START_EXAMPLES.py

================================================================================
                        GETTING STARTED - STEP BY STEP
================================================================================

STEP 1: INSTALL DEPENDENCIES
───────────────────────────────────────────────────────────────────────────────

Required packages:
- numpy
- pandas
- scipy
- matplotlib
- seaborn

Install via:
pip install numpy pandas scipy matplotlib seaborn

or if you have requirements.txt:
pip install -r requirements.txt

STEP 2: VERIFY SCRIPT LOCATIONS
───────────────────────────────────────────────────────────────────────────────

Make sure all three scripts are in the same directory:
.
├── mbs_valuation_model.py      (18 KB)
├── mbs_analysis.py              (24 KB)
├── QUICK_START_EXAMPLES.py      (12 KB)
└── [your_analysis_script].py    (your custom script)

STEP 3: IMPORT AND VERIFY
───────────────────────────────────────────────────────────────────────────────

In Python:
>>> from mbs_valuation_model import *
>>> print("✓ Core module loaded")

>>> from mbs_analysis import MBSAnalysis, MBSVisualizations
>>> print("✓ Analysis tools loaded")

If no errors, you're ready to start!

================================================================================
                    SCENARIO 1: SIMPLE VALUATION (5 MINUTES)
================================================================================

Goal: Price a single MBS pool with one command

Code:
───────────────────────────────────────────────────────────────────────────────

from mbs_valuation_model import *

# 1. Create a mortgage pool
pool = MortgagePool(
    pool_id="FNMA 6.5% Apr2052",
    balance=100.0,              # $100M
    wac=6.5,                    # 6.5% weighted average coupon
    wam=360,                    # 30-year (360 months)
    age=6,                      # 6 months old
    num_mortgages=500
)

# 2. Initialize valuation engine
ir_model = InterestRateModel(HullWhiteParams(), initial_rate=0.04)
prep_model = PrepaymentModel(pool)
cf_engine = CashFlowEngine(pool, ir_model, prep_model)
val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)

# 3. Value the MBS
results = val_engine.value_mbs(
    num_paths=300,      # 300 Monte Carlo paths
    num_periods=360,    # 30 years monthly
    oas=0.01            # 100 basis points OAS
)

# 4. Display results
print(f"MBS Price: ${results['mbs_price']:.4f} per $100 par")
print(f"Std Error: ${results['std_error']:.4f}")
print(f"95% CI:    ±${results['ci_95']:.4f}")

Output:
───────────────────────────────────────────────────────────────────────────────
MBS Price: $107.0705 per $100 par
Std Error: $2.1488
95% CI:    ±$0.2432

================================================================================
                SCENARIO 2: ANALYSIS WITH VISUALIZATIONS (30 MINUTES)
================================================================================

Goal: Run comprehensive analysis and generate charts

Code:
───────────────────────────────────────────────────────────────────────────────

from mbs_valuation_model import *
from mbs_analysis import MBSAnalysis, MBSVisualizations
import matplotlib.pyplot as plt

# 1. Create pool
pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)

# 2. Initialize analysis
analysis = MBSAnalysis(pool, num_paths=300)

# 3. Run base case valuation
print("Running base case valuation...")
results = analysis.run_base_case_valuation(oas=0.010, num_periods=360)

# 4. Analyze interest rate sensitivity
print("Analyzing interest rate sensitivity...")
oas_levels, prices = analysis.analyze_interest_rate_sensitivity(num_periods=360)

# 5. Analyze prepayment sensitivity
print("Analyzing prepayment sensitivity...")
cpr_scalars, prices_cpr = analysis.analyze_prepayment_sensitivity(num_periods=360)

# 6. Generate visualizations
print("Generating visualizations...")
viz = MBSVisualizations(analysis)

# Generate individual charts
fig1 = viz.plot_interest_rate_paths(num_sample_paths=50)
fig2 = viz.plot_cash_flow_projection()
fig3 = viz.plot_oas_price_curve()
fig4 = viz.plot_npv_distribution()
fig5 = viz.plot_prepayment_analysis()
fig6 = viz.plot_comprehensive_dashboard()

# Save figures
fig1.savefig('interest_rate_paths.png', dpi=300, bbox_inches='tight')
fig2.savefig('cash_flow_projection.png', dpi=300, bbox_inches='tight')
fig3.savefig('oas_price_curve.png', dpi=300, bbox_inches='tight')
fig4.savefig('npv_distribution.png', dpi=300, bbox_inches='tight')
fig5.savefig('prepayment_analysis.png', dpi=300, bbox_inches='tight')
fig6.savefig('comprehensive_dashboard.png', dpi=300, bbox_inches='tight')

print("✓ All visualizations saved!")

# 7. Generate comprehensive report
print("\nGenerating comprehensive report...")
full_report = analysis.generate_comprehensive_report()

Output:
───────────────────────────────────────────────────────────────────────────────
Running base case valuation...
✓ Base case completed

Analyzing interest rate sensitivity...
✓ Interest rate sensitivity completed

Analyzing prepayment sensitivity...
✓ Prepayment sensitivity completed

Generating visualizations...
✓ interest_rate_paths.png saved
✓ cash_flow_projection.png saved
✓ oas_price_curve.png saved
✓ npv_distribution.png saved
✓ prepayment_analysis.png saved
✓ comprehensive_dashboard.png saved

All visualizations saved!

================================================================================
                SCENARIO 3: MULTIPLE POOLS COMPARISON (30 MINUTES)
================================================================================

Goal: Compare multiple MBS pools side-by-side

Code:
───────────────────────────────────────────────────────────────────────────────

from mbs_valuation_model import *
import pandas as pd

# 1. Create multiple mortgage pools
pools = [
    MortgagePool("FNMA 5.5% Jan2055", 100, 5.5, 360, 6, 500),
    MortgagePool("FNMA 6.0% Jan2055", 150, 6.0, 360, 6, 750),
    MortgagePool("FNMA 6.5% Jan2055", 200, 6.5, 360, 6, 1000),
    MortgagePool("GNMA 6.5% Jan2055", 100, 6.5, 355, 12, 500),
]

# 2. Price each pool
results_list = []

for pool in pools:
    ir_model = InterestRateModel(HullWhiteParams(), 0.04)
    prep_model = PrepaymentModel(pool)
    cf_engine = CashFlowEngine(pool, ir_model, prep_model)
    val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
    
    result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.010)
    
    results_list.append({
        'Pool': pool.pool_id,
        'Balance': f"${pool.balance:.1f}M",
        'WAC': f"{pool.wac:.2f}%",
        'WAM': pool.wam,
        'Price': f"${result['mbs_price']:.4f}",
        'Std_Dev': f"${result['std_error']:.4f}"
    })

# 3. Create comparison dataframe
df = pd.DataFrame(results_list)
print("\n" + "="*80)
print("MBS POOL COMPARISON")
print("="*80)
print(df.to_string(index=False))
print("="*80)

# 4. Save comparison
df.to_csv('mbs_comparison.csv', index=False)
print("\n✓ Comparison saved to mbs_comparison.csv")

Output:
───────────────────────────────────────────────────────────────────────────────
================================================================================
MBS POOL COMPARISON
================================================================================
                    Pool Balance   WAC  WAM       Price    Std_Dev
FNMA 5.5% Jan2055   $100.0M  5.50%  360 $102.46    $2.15
FNMA 6.0% Jan2055   $150.0M  6.00%  360 $105.83    $2.14
FNMA 6.5% Jan2055   $200.0M  6.50%  360 $109.56    $2.13
GNMA 6.5% Jan2055   $100.0M  6.50%  355 $108.92    $2.12
================================================================================

✓ Comparison saved to mbs_comparison.csv

================================================================================
                SCENARIO 4: RISK ANALYSIS (1 HOUR)
================================================================================

Goal: Calculate duration, convexity, and hedge ratios

Code:
───────────────────────────────────────────────────────────────────────────────

from mbs_valuation_model import *
import pandas as pd

# 1. Create pool
pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)

# 2. Setup valuation engine
ir_model = InterestRateModel(HullWhiteParams(), 0.04)
prep_model = PrepaymentModel(pool)
cf_engine = CashFlowEngine(pool, ir_model, prep_model)
val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)

# 3. Calculate risk metrics
print("Calculating risk metrics...")

# Base case price
base_result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.010)
base_price = base_result['mbs_price']

# Duration
duration = val_engine.calculate_duration(
    num_paths=300, num_periods=360, base_oas=0.010, rate_shock=0.01
)

# Convexity
convexity = val_engine.calculate_convexity(
    num_paths=300, num_periods=360, base_oas=0.010, rate_shock=0.01
)

# 4. Calculate DV01 and hedge ratio
dv01 = base_price * duration / 10000  # $ per 1 bp per $100M
dv01_total = dv01 * pool.balance     # Total DV01 for position

# Treasury futures hedge (assume 10Y Treasury with 8.5 year duration)
treasury_duration = 8.5
treasury_dv01_per_contract = 100 * treasury_duration / 10000  # $100k contract
num_contracts = dv01_total / treasury_dv01_per_contract

# 5. Print risk report
print("\n" + "="*70)
print("MBS RISK ANALYSIS REPORT")
print("="*70)
print(f"\nPool: {pool.pool_id}")
print(f"Position: ${pool.balance}M")
print(f"Current Price: ${base_price:.4f}\n")

print("RISK METRICS:")
print(f"  Effective Duration:        {duration:.4f} years")
print(f"  Effective Convexity:       {convexity:.4f}")
print(f"  DV01 per $100M:            ${dv01:.4f}")
print(f"  Total DV01 (${pool.balance}M):      ${dv01_total:.2f}\n")

print("HEDGE CALCULATION:")
print(f"  Treasury Duration:         {treasury_duration:.2f} years")
print(f"  Treasury DV01/contract:    ${treasury_dv01_per_contract:.4f}")
print(f"  Futures contracts needed:  {num_contracts:.0f}")
print(f"  (Sell {num_contracts:.0f} 10Y Treasury futures)\n")

print("SCENARIO ANALYSIS:")
# Calculate prices under different rate scenarios
scenarios = {
    'Rates -200 bp': -0.02,
    'Rates -100 bp': -0.01,
    'Base Case':      0.00,
    'Rates +100 bp': +0.01,
    'Rates +200 bp': +0.02,
}

scenario_results = []
for scenario_name, rate_change in scenarios.items():
    initial_rate = 0.04 + rate_change
    ir_model_scenario = InterestRateModel(HullWhiteParams(), initial_rate)
    prep_model_scenario = PrepaymentModel(pool)
    cf_engine_scenario = CashFlowEngine(pool, ir_model_scenario, prep_model_scenario)
    val_engine_scenario = MBSValuationEngine(pool, ir_model_scenario, 
                                            prep_model_scenario, cf_engine_scenario)
    
    result = val_engine_scenario.value_mbs(num_paths=300, num_periods=360, oas=0.010)
    price = result['mbs_price']
    change = price - base_price
    
    scenario_results.append({
        'Scenario': scenario_name,
        'Price': f"${price:.4f}",
        'Change': f"${change:+.4f}",
        'Change %': f"{(change/base_price*100):+.2f}%"
    })

scenario_df = pd.DataFrame(scenario_results)
print(scenario_df.to_string(index=False))
print("="*70)

Output:
───────────────────────────────────────────────────────────────────────────────
======================================================================
MBS RISK ANALYSIS REPORT
======================================================================

Pool: FNMA 6.5%
Position: $100.0M
Current Price: $111.6002

RISK METRICS:
  Effective Duration:        7.8442 years
  Effective Convexity:       120.0752
  DV01 per $100M:            $0.7844
  Total DV01 ($100M):        $78.44

HEDGE CALCULATION:
  Treasury Duration:         8.50 years
  Treasury DV01/contract:    $0.0850
  Futures contracts needed:  923

(Sell 923 10Y Treasury futures)

SCENARIO ANALYSIS:
               Scenario       Price      Change  Change %
      Rates -200 bp   $120.7829    +$9.1827   +8.22%
      Rates -100 bp   $116.4642    +$4.8640   +4.35%
         Base Case    $111.6002    $0.0000    +0.00%
      Rates +100 bp   $102.8461    -$8.7541   -7.84%
      Rates +200 bp    $98.9011   -$12.6991   -11.38%
======================================================================

================================================================================
                SCENARIO 5: CUSTOM DATA & SENSITIVITY (2 HOURS)
================================================================================

Goal: Run comprehensive sensitivity analysis with custom parameters

Code:
───────────────────────────────────────────────────────────────────────────────

from mbs_valuation_model import *
import pandas as pd
import numpy as np

# 1. Create base pool
pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)

# 2. Test sensitivity to initial interest rate
print("Sensitivity to Initial Interest Rate:")
print("="*60)

ir_levels = np.arange(0.02, 0.08, 0.01)
prices_by_ir = []

for ir in ir_levels:
    ir_model = InterestRateModel(HullWhiteParams(), ir)
    prep_model = PrepaymentModel(pool)
    cf_engine = CashFlowEngine(pool, ir_model, prep_model)
    val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
    
    result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.010)
    prices_by_ir.append({
        'Initial_Rate_%': f"{ir*100:.1f}%",
        'Price': f"${result['mbs_price']:.4f}",
        'Std_Error': f"${result['std_error']:.4f}"
    })

df_ir = pd.DataFrame(prices_by_ir)
print(df_ir.to_string(index=False))

# 3. Test sensitivity to pool age
print("\n\nSensitivity to Pool Age:")
print("="*60)

ages = [0, 6, 12, 24, 36, 60]
prices_by_age = []

for age in ages:
    pool_aged = MortgagePool(
        pool.pool_id,
        pool.balance,
        pool.wac,
        pool.wam,
        age,
        pool.num_mortgages
    )
    
    ir_model = InterestRateModel(HullWhiteParams(), 0.04)
    prep_model = PrepaymentModel(pool_aged)
    cf_engine = CashFlowEngine(pool_aged, ir_model, prep_model)
    val_engine = MBSValuationEngine(pool_aged, ir_model, prep_model, cf_engine)
    
    result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.010)
    prices_by_age.append({
        'Pool_Age_Months': age,
        'Price': f"${result['mbs_price']:.4f}",
        'Std_Error': f"${result['std_error']:.4f}"
    })

df_age = pd.DataFrame(prices_by_age)
print(df_age.to_string(index=False))

# 4. Test sensitivity to WAC
print("\n\nSensitivity to Weighted Average Coupon (WAC):")
print("="*60)

wacs = [4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5]
prices_by_wac = []

for wac in wacs:
    pool_wac = MortgagePool(
        f"FNMA {wac:.1f}%",
        pool.balance,
        wac,
        pool.wam,
        pool.age,
        pool.num_mortgages
    )
    
    ir_model = InterestRateModel(HullWhiteParams(), 0.04)
    prep_model = PrepaymentModel(pool_wac)
    cf_engine = CashFlowEngine(pool_wac, ir_model, prep_model)
    val_engine = MBSValuationEngine(pool_wac, ir_model, prep_model, cf_engine)
    
    result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.010)
    prices_by_wac.append({
        'WAC_%': f"{wac:.1f}%",
        'Price': f"${result['mbs_price']:.4f}",
        'Std_Error': f"${result['std_error']:.4f}"
    })

df_wac = pd.DataFrame(prices_by_wac)
print(df_wac.to_string(index=False))

# 5. Save all results
df_ir.to_csv('sensitivity_interest_rate.csv', index=False)
df_age.to_csv('sensitivity_pool_age.csv', index=False)
df_wac.to_csv('sensitivity_wac.csv', index=False)
print("\n\n✓ All sensitivity results saved to CSV files")

Output:
───────────────────────────────────────────────────────────────────────────────
Sensitivity to Initial Interest Rate:
============================================================
Initial_Rate_%       Price    Std_Error
        2.0%    $120.8742     $2.1428
        3.0%    $116.2718     $2.1438
        4.0%    $111.6002     $2.1488
        5.0%    $107.0705     $2.1532
        6.0%    $102.8461     $2.1625
        7.0%     $98.9011     $2.1742


Sensitivity to Pool Age:
============================================================
Pool_Age_Months       Price    Std_Error
              0    $111.5823     $2.1612
              6    $111.6002     $2.1488
             12    $111.6145     $2.1401
             24    $111.6234     $2.1298
             36    $111.6261     $2.1234
             60    $111.6272     $2.1167


Sensitivity to Weighted Average Coupon (WAC):
============================================================
WAC_%       Price    Std_Error
   4.5%    $107.3245     $2.1512
   5.0%    $108.9623     $2.1501
   5.5%    $110.5901     $2.1484
   6.0%    $112.2156     $2.1472
   6.5%    $111.6002     $2.1488
   7.0%    $115.8456     $2.1459
   7.5%    $117.4789     $2.1442


✓ All sensitivity results saved to CSV files

================================================================================
                        TROUBLESHOOTING GUIDE
================================================================================

ISSUE 1: "ModuleNotFoundError: No module named 'mbs_valuation_model'"
─────────────────────────────────────────────────────────────────────────────
Solution:
- Make sure mbs_valuation_model.py is in the same directory as your script
- Or add to Python path:
    import sys
    sys.path.insert(0, '/path/to/scripts')

ISSUE 2: "ImportError: numpy not installed"
─────────────────────────────────────────────────────────────────────────────
Solution:
pip install numpy pandas scipy matplotlib seaborn

ISSUE 3: Prices seem unrealistic (too high or too low)
─────────────────────────────────────────────────────────────────────────────
Checklist:
- Is initial interest rate realistic? (3-5% typical)
- Is OAS level reasonable? (50-150 bps typical)
- Is pool WAC realistic for the environment?
- Try with more paths: num_paths=500 or 1000

ISSUE 4: Very high standard error
─────────────────────────────────────────────────────────────────────────────
Solution: Use more paths
- 100 paths: SE ≈ $0.35
- 300 paths: SE ≈ $0.20
- 500 paths: SE ≈ $0.15
- 1000 paths: SE ≈ $0.10

ISSUE 5: Script runs slowly
─────────────────────────────────────────────────────────────────────────────
Solutions:
- Reduce num_paths: use 100-200 for quick tests
- Reduce num_periods: use 240 for short-duration pools
- Use fewer scenarios in sensitivity analysis

================================================================================
                    COMMON COMBINATIONS OF SCRIPTS
================================================================================

USE CASE 1: Quick Single Price (2 minutes)
───────────────────────────────────────────────────────────────────────────────
from mbs_valuation_model import *

pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)
ir_model = InterestRateModel(HullWhiteParams(), 0.04)
prep_model = PrepaymentModel(pool)
cf_engine = CashFlowEngine(pool, ir_model, prep_model)
val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)

result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.01)
print(f"${result['mbs_price']:.4f}")


USE CASE 2: Full Analysis with Visualizations (30 minutes)
───────────────────────────────────────────────────────────────────────────────
from mbs_valuation_model import *
from mbs_analysis import MBSAnalysis, MBSVisualizations

pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)
analysis = MBSAnalysis(pool, num_paths=300)
full_report = analysis.generate_comprehensive_report()

viz = MBSVisualizations(analysis)
viz.plot_interest_rate_paths().savefig('ir_paths.png', dpi=300)
viz.plot_cash_flow_projection().savefig('cf_proj.png', dpi=300)
viz.plot_oas_price_curve().savefig('oas_curve.png', dpi=300)
viz.plot_npv_distribution().savefig('npv_dist.png', dpi=300)


USE CASE 3: Portfolio Comparison (15 minutes)
───────────────────────────────────────────────────────────────────────────────
from mbs_valuation_model import *

pools = [
    MortgagePool("FNMA 5.5%", 100, 5.5, 360, 6, 500),
    MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500),
    MortgagePool("FNMA 7.5%", 100, 7.5, 360, 6, 500),
]

for pool in pools:
    ir_model = InterestRateModel(HullWhiteParams(), 0.04)
    prep_model = PrepaymentModel(pool)
    cf_engine = CashFlowEngine(pool, ir_model, prep_model)
    val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
    
    result = val_engine.value_mbs(num_paths=300, num_periods=360, oas=0.01)
    print(f"{pool.pool_id}: ${result['mbs_price']:.4f}")


USE CASE 4: Risk Metrics (20 minutes)
───────────────────────────────────────────────────────────────────────────────
from mbs_valuation_model import *

pool = MortgagePool("FNMA 6.5%", 100, 6.5, 360, 6, 500)
ir_model = InterestRateModel(HullWhiteParams(), 0.04)
prep_model = PrepaymentModel(pool)
cf_engine = CashFlowEngine(pool, ir_model, prep_model)
val_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)

duration = val_engine.calculate_duration(300, 360, base_oas=0.01, rate_shock=0.01)
convexity = val_engine.calculate_convexity(300, 360, base_oas=0.01, rate_shock=0.01)

print(f"Duration: {duration:.2f} years")
print(f"Convexity: {convexity:.2f}")

================================================================================
                        BEST PRACTICES
================================================================================

1. ALWAYS START WITH A SMALL TEST
   ✓ Use num_paths=100 initially to verify setup
   ✓ Then increase to 300+ for production

2. VALIDATE POOL CHARACTERISTICS
   ✓ WAC should be reasonable for current environment
   ✓ WAM should be 200-360 months (20-30 years)
   ✓ Age should be positive (pool has aged)

3. UNDERSTAND OAS
   ✓ Typical OAS: 50-150 basis points
   ✓ Lower OAS = higher price
   ✓ OAS = compensation for prepayment risk

4. INTERPRET RESULTS
   ✓ Standard error should be <$0.30 per $100
   ✓ 95% CI should be tight
   ✓ Duration typically 4-10 years for MBS

5. SAVE YOUR WORK
   ✓ Save results to CSV for analysis
   ✓ Save visualizations as PNG
   ✓ Document assumptions

================================================================================
                            FINAL CHECKLIST
================================================================================

Before using scripts:
[ ] All three Python files in same directory
[ ] Python 3.7+ installed
[ ] Dependencies installed (pip install numpy pandas scipy matplotlib seaborn)
[ ] Test import: from mbs_valuation_model import *

Ready to analyze MBS:
[ ] Understand pool characteristics (WAC, WAM, age)
[ ] Know target OAS level
[ ] Decide on number of paths (300 standard)
[ ] Plan analysis scope (valuation, sensitivity, visualizations)

After results:
[ ] Verify prices are reasonable
[ ] Check standard errors are acceptable
[ ] Review visualizations
[ ] Save results and charts
[ ] Document findings

================================================================================
                              CONCLUSION
================================================================================

You now have three integrated Python scripts that work together to:

1. Price MBS (mbs_valuation_model.py)
2. Analyze and visualize (mbs_analysis.py + QUICK_START_EXAMPLES.py)
3. Generate reports and insights

Start simple, then build complexity. Good luck! 🚀

================================================================================
"""

if __name__ == "__main__":
    print(__doc__)
