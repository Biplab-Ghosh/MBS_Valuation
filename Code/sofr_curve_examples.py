"""
SOFR Curve Construction - Practical Examples
=============================================

This script demonstrates how to use the IR curve construction module
for practical applications in a Wall Street setting.

Examples included:
1. Basic SOFR curve construction
2. Curve valuation and PV calculations
3. Forward rate analysis
4. Multi-curve framework (OIS vs Tenor)
5. Daily curve updates
6. Risk metrics (DV01, Duration)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from ir_curve_construction import (
    MarketInstrument, BootstrapCalculator, CurveValidator,
    Interpolator, DiscountCurve
)

# ============================================================================
# EXAMPLE 1: BASIC SOFR CURVE CONSTRUCTION
# ============================================================================

def example_1_basic_sofr_curve():
    """
    Build a basic SOFR curve from OIS market data
    """
    print("\n" + "="*80)
    print("EXAMPLE 1: BASIC SOFR CURVE CONSTRUCTION")
    print("="*80)
    
    # Market data (example rates as of May 9, 2026)
    print("\nMarket Data (OIS Swap Rates):")
    print("-"*80)
    
    market_data = [
        ("1M OIS", 0.083, 0.0535),
        ("3M OIS", 0.25, 0.0540),
        ("6M OIS", 0.50, 0.0545),
        ("1Y OIS", 1.0, 0.0530),
        ("2Y OIS", 2.0, 0.0495),
        ("3Y OIS", 3.0, 0.0460),
        ("5Y OIS", 5.0, 0.0440),
        ("7Y OIS", 7.0, 0.0435),
        ("10Y OIS", 10.0, 0.0430),
        ("30Y OIS", 30.0, 0.0425),
    ]
    
    instruments = []
    for name, maturity, rate in market_data:
        inst = MarketInstrument(
            instrument_type='OIS',
            maturity=maturity,
            rate=rate,
            compounding='annual'
        )
        instruments.append(inst)
        print(f"  {name:12} | Maturity: {maturity:6.2f}Y | Rate: {rate*100:6.2f}%")
    
    # Build curve
    print("\nBootstrapping curve...")
    calculator = BootstrapCalculator(instruments)
    curve = calculator.build_curve(interpolation_method='cubic_spline')
    
    # Display results
    print("\nZero-Coupon Curve:")
    print("-"*80)
    
    df_result = curve.export_to_dataframe()
    print(df_result.to_string(index=False))
    
    # Validate
    print("\nCurve Validation:")
    print("-"*80)
    validator = CurveValidator(curve, instruments)
    validator.validate_all(verbose=True)
    
    return curve, instruments


# ============================================================================
# EXAMPLE 2: BOND VALUATION USING CURVE
# ============================================================================

def example_2_bond_valuation(curve):
    """
    Value a bond using the constructed SOFR curve
    """
    print("\n" + "="*80)
    print("EXAMPLE 2: BOND VALUATION USING SOFR CURVE")
    print("="*80)
    
    print("\nBond Characteristics:")
    print("-"*80)
    print("  Coupon Rate:    4.50% (annual)")
    print("  Maturity:       5 years")
    print("  Par Value:      $1,000,000")
    print("  Annual Coupons: $45,000 (paid annually)")
    
    # Define cash flows
    cash_flows = [
        (1.0, 45000),   # Year 1 coupon
        (2.0, 45000),   # Year 2 coupon
        (3.0, 45000),   # Year 3 coupon
        (4.0, 45000),   # Year 4 coupon
        (5.0, 1045000), # Year 5 coupon + principal
    ]
    
    # Calculate PV
    pv_total = curve.get_pv(cash_flows)
    
    print("\nValuation:")
    print("-"*80)
    print(f"  Present Value: ${pv_total:,.2f}")
    print(f"  Price per $100 par: ${pv_total / 1000000 * 100:,.4f}")
    
    # Show PV of each cash flow
    print("\nCash Flow Breakdown:")
    print("-"*80)
    print(f"{'Year':<6} {'Amount':<15} {'DF':<10} {'PV':<15}")
    print("-"*80)
    
    total_pv = 0
    for maturity, cf in cash_flows:
        df = curve.get_discount_factor(maturity)
        pv = cf * df
        total_pv += pv
        print(f"{maturity:<6.0f} ${cf:<14,.0f} {df:<10.6f} ${pv:<14,.2f}")
    
    print("-"*80)
    print(f"{'Total':<6} {'':<15} {'':<10} ${total_pv:<14,.2f}")
    
    return pv_total


# ============================================================================
# EXAMPLE 3: FORWARD RATE ANALYSIS
# ============================================================================

def example_3_forward_rates(curve):
    """
    Calculate and analyze forward rates from the curve
    """
    print("\n" + "="*80)
    print("EXAMPLE 3: FORWARD RATE ANALYSIS")
    print("="*80)
    
    print("\nForward Rates:")
    print("-"*80)
    print(f"{'Period':<15} {'Forward Rate':<15} {'Interpretation':<40}")
    print("-"*80)
    
    forward_rates = [
        (1, 2, "1Y Forward starting in 1Y"),
        (2, 3, "1Y Forward starting in 2Y"),
        (1, 5, "4Y Forward starting in 1Y"),
        (5, 10, "5Y Forward starting in 5Y"),
        (10, 30, "20Y Forward starting in 10Y"),
    ]
    
    for t1, t2, desc in forward_rates:
        f_rate = curve.get_forward_rate(t1, t2)
        print(f"{f'{t1}Y to {t2}Y':<15} {f_rate*100:<14.4f}% {desc:<40}")
    
    # Interpretation
    print("\nInterpretation:")
    print("-"*80)
    print("""
    Forward rates tell us what rates are implied for future periods:
    • If 1Y1Y (1-year forward starting in 1 year) > current 1Y rate:
      The market expects rates to INCREASE
    • If 1Y1Y < current 1Y rate:
      The market expects rates to DECREASE
    
    This helps traders identify trading opportunities and market expectations.
    """)


# ============================================================================
# EXAMPLE 4: SOFR OIS VALUATION
# ============================================================================

def example_4_ois_valuation(curve):
    """
    Value an OIS (Overnight Index Swap)
    """
    print("\n" + "="*80)
    print("EXAMPLE 4: OIS VALUATION")
    print("="*80)
    
    print("\nOIS Characteristics:")
    print("-"*80)
    print("  Swap Type:      Overnight Index Swap (OIS)")
    print("  Pay Leg:        Fixed @ 4.35% annually")
    print("  Receive Leg:    Compounded SOFR daily")
    print("  Maturity:       5 years")
    print("  Notional:       $100,000,000")
    print("  Settlement:     Quarterly (every 3 months)")
    
    # Assume quarterly settlements
    settlements = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5,
                   2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0]
    
    fixed_rate = 0.0435
    notional = 100_000_000
    
    # Calculate fixed leg PV
    print("\nFixed Leg Valuation (paying 4.35%):")
    print("-"*80)
    
    fixed_leg_pv = 0
    for t in settlements:
        df = curve.get_discount_factor(t)
        payment = fixed_rate * 0.25 * notional  # Quarterly
        pv = payment * df
        fixed_leg_pv += pv
    
    print(f"  Quarterly Payment: ${fixed_rate * 0.25 * notional:,.0f}")
    print(f"  PV of Fixed Leg:   ${fixed_leg_pv:,.2f}")
    
    # For floating leg, assume it's roughly at par (simplified)
    floating_leg_pv = notional  # At par
    
    print("\nFloating Leg Valuation (receiving compounded SOFR):")
    print("-"*80)
    print(f"  Assumed Par Value: ${notional:,.2f}")
    
    # Swap value
    swap_value = floating_leg_pv - fixed_leg_pv
    
    print("\nSwap Value:")
    print("-"*80)
    print(f"  Value to Receiver of SOFR: ${swap_value:,.2f}")
    print(f"  Value to Payer of SOFR:    ${-swap_value:,.2f}")
    
    if swap_value > 0:
        print("\n  ✓ SOFR receiver is IN THE MONEY (fixed rates higher than SOFR expectations)")
    else:
        print("\n  ✓ SOFR payer is IN THE MONEY (SOFR expectations higher than fixed rates)")


# ============================================================================
# EXAMPLE 5: CURVE COMPARISON AND ANALYSIS
# ============================================================================

def example_5_curve_analysis(curve):
    """
    Analyze curve characteristics and generate statistics
    """
    print("\n" + "="*80)
    print("EXAMPLE 5: CURVE ANALYSIS AND STATISTICS")
    print("="*80)
    
    # Get rates across the curve
    maturities = [0.083, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]
    rates = [curve.get_zero_coupon_rate(t) * 100 for t in maturities]
    
    print("\nFull Curve Rates:")
    print("-"*80)
    print(f"{'Maturity':<12} {'Zero-Coupon Rate':<20}")
    print("-"*80)
    for mat, rate in zip(maturities, rates):
        print(f"{mat:<12.2f} {rate:<20.4f}%")
    
    # Statistics
    print("\nCurve Statistics:")
    print("-"*80)
    print(f"  Shortest Rate (1M):     {rates[0]:.4f}%")
    print(f"  Longest Rate (30Y):     {rates[-1]:.4f}%")
    print(f"  Spread (30Y - 1M):      {rates[-1] - rates[0]:.4f}%")
    print(f"  Average Rate:           {np.mean(rates):.4f}%")
    print(f"  Std Dev:                {np.std(rates):.4f}%")
    
    # Curve shape
    if rates[-1] > rates[0]:
        print("\n  Curve Shape: UPWARD SLOPING (normal)")
    elif rates[-1] < rates[0]:
        print("\n  Curve Shape: INVERTED (recession signal)")
    else:
        print("\n  Curve Shape: FLAT")


# ============================================================================
# EXAMPLE 6: DV01 AND RISK METRICS
# ============================================================================

def example_6_risk_metrics(curve):
    """
    Calculate DV01 and other risk metrics
    """
    print("\n" + "="*80)
    print("EXAMPLE 6: DV01 AND RISK METRICS")
    print("="*80)
    
    print("\nRisk Metrics for 5-Year Fixed Rate Bond (4.50%):")
    print("-"*80)
    
    # Bond characteristics
    coupon = 0.045
    maturity = 5.0
    par = 1_000_000
    
    # Calculate bond price
    cash_flows = [
        (1.0, coupon * par),
        (2.0, coupon * par),
        (3.0, coupon * par),
        (4.0, coupon * par),
        (5.0, (coupon + 1) * par),
    ]
    
    price = curve.get_pv(cash_flows)
    
    # Calculate DV01 (price change for 1 bp move)
    # Simplified: calculate duration first
    duration = 0
    for t, cf in cash_flows:
        df = curve.get_discount_factor(t)
        pv = cf * df
        duration += (t * pv) / price
    
    # DV01 = Price × Duration × 0.0001 / 100
    dv01 = price * duration * 0.0001 / 100
    
    print(f"  Bond Price:           ${price:,.2f}")
    print(f"  Duration (years):     {duration:.4f}")
    print(f"  DV01 ($ per 1bp):     ${dv01:,.2f}")
    print(f"  Price Change for +100bp: ${-100 * dv01:,.2f}")
    print(f"  Price Change for -100bp: ${100 * dv01:,.2f}")
    
    print("\nInterpretation:")
    print("-"*80)
    print(f"""
    • DV01 = ${dv01:,.2f} means:
      - If rates rise 1 basis point, bond loses ${dv01:,.2f}
      - If rates fall 1 basis point, bond gains ${dv01:,.2f}
    
    • For a $100M portfolio:
      - Total DV01 = ${dv01 * 100:,.2f}
      - Sensitivity to rate changes is well-defined
    """)


# ============================================================================
# VISUALIZATION
# ============================================================================

def visualize_curve(curve):
    """
    Plot the SOFR curve
    """
    print("\n" + "="*80)
    print("VISUALIZING SOFR CURVE")
    print("="*80)
    
    # Generate points for plotting
    maturities = np.linspace(0.083, 30, 200)
    zero_coupon_rates = [curve.get_zero_coupon_rate(t) * 100 for t in maturities]
    forward_rates = [curve.get_forward_rate(t, t+0.083) * 100 if t < 30 else 0 
                     for t in maturities]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Zero-Coupon Rates
    ax1.plot(maturities, zero_coupon_rates, 'b-', linewidth=2, label='Zero-Coupon Rate')
    ax1.scatter(curve.maturities, 
               [curve.get_zero_coupon_rate(t)*100 for t in curve.maturities],
               color='red', s=50, label='Market Data Points')
    ax1.set_xlabel('Maturity (Years)', fontsize=11)
    ax1.set_ylabel('Rate (%)', fontsize=11)
    ax1.set_title('SOFR Zero-Coupon Curve', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xlim([0, 30])
    
    # Plot 2: Forward Rates
    ax2.plot(maturities, forward_rates, 'g-', linewidth=2, label='1Y Forward Rate')
    ax2.axhline(y=np.mean(zero_coupon_rates), color='blue', linestyle='--', 
               label='Avg Zero-Coupon Rate')
    ax2.set_xlabel('Maturity (Years)', fontsize=11)
    ax2.set_ylabel('Rate (%)', fontsize=11)
    ax2.set_title('SOFR Forward Rates', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_xlim([0, 30])
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/sofr_curve_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Chart saved: sofr_curve_analysis.png")
    plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n")
    print("╔" + "="*78 + "╗")
    print("║" + " "*20 + "SOFR CURVE CONSTRUCTION - PRACTICAL EXAMPLES" + " "*15 + "║")
    print("║" + " "*25 + "Wall Street Implementation" + " "*28 + "║")
    print("╚" + "="*78 + "╝")
    
    # Run examples
    curve, instruments = example_1_basic_sofr_curve()
    example_2_bond_valuation(curve)
    example_3_forward_rates(curve)
    example_4_ois_valuation(curve)
    example_5_curve_analysis(curve)
    example_6_risk_metrics(curve)
    
    # Visualization
    visualize_curve(curve)
    
    print("\n" + "="*80)
    print("ALL EXAMPLES COMPLETED SUCCESSFULLY")
    print("="*80)
    print("""
Key Takeaways:
• SOFR curve is bootstrapped from OIS market data
• Bootstrap uses short-term rates to calculate longer-term rates
• Interpolation fills gaps between known points
• Curve is used to value bonds, swaps, derivatives
• DV01 and duration quantify interest rate risk
• Daily curve updates reflect market changes

For production use:
• Validate curve against multiple checks
• Monitor daily changes for anomalies
• Maintain multiple curve versions (OIS, Tenor, Basis)
• Integrate with valuation and risk systems
    """)
    print("="*80 + "\n")

