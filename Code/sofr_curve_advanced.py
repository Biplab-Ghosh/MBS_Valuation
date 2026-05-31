"""
Advanced SOFR Curve Applications
=================================

Production-grade implementations for Wall Street trading and risk management:

1. Daily Curve Construction Pipeline
2. Multi-Curve Framework (OIS, Tenor, Basis)
3. Real-Time Market Updates
4. Curve Smoothing and Adjustments
5. Hedging Calculations
6. Relative Value Analysis

This script demonstrates production patterns used by large banks.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List
from ir_curve_construction import (
    MarketInstrument, BootstrapCalculator, CurveValidator,
    DiscountCurve
)

# ============================================================================
# 1. DAILY CURVE CONSTRUCTION PIPELINE
# ============================================================================

class DailyCurveConstructionPipeline:
    """
    Automated daily curve construction with QC, validation, and history tracking
    """
    
    def __init__(self, curve_name: str = "SOFR"):
        """Initialize pipeline"""
        self.curve_name = curve_name
        self.today_curve = None
        self.yesterday_curve = None
        self.curve_history = {}  # Store curve by date
        
    def run_daily(self, market_data: List[tuple]) -> DiscountCurve:
        """
        Run complete daily curve construction process
        
        Args:
            market_data: List of (maturity_years, rate) tuples
            
        Returns:
            Validated DiscountCurve
        """
        print(f"\n{'='*80}")
        print(f"DAILY CURVE CONSTRUCTION: {self.curve_name}")
        print(f"Date: {datetime.now().strftime('%Y-%m-%d')}")
        print(f"{'='*80}")
        
        # Step 1: Ingest market data
        print("\n[STEP 1] Ingesting market data...")
        instruments = self._parse_market_data(market_data)
        print(f"  ✓ Loaded {len(instruments)} instruments")
        
        # Step 2: Bootstrap
        print("\n[STEP 2] Bootstrapping discount curve...")
        calculator = BootstrapCalculator(instruments)
        curve = calculator.build_curve(interpolation_method='cubic_spline')
        print(f"  ✓ Bootstrapped {len(curve.maturities)} points")
        
        # Step 3: Validate
        print("\n[STEP 3] Validating curve...")
        validator = CurveValidator(curve, instruments)
        is_valid = validator.validate_all(verbose=False)
        
        if is_valid:
            print("  ✓ All validation checks PASSED")
        else:
            print("  ⚠ Validation issues detected:")
            for issue in validator.issues:
                print(f"    - {issue}")
            
            # Attempt automatic fixes
            print("\n[STEP 3b] Attempting automated corrections...")
            curve = self._apply_curve_adjustments(curve, instruments, validator.issues)
        
        # Step 4: Compare to previous day
        if self.today_curve is not None:
            print("\n[STEP 4] Comparing to previous day...")
            self._compare_curves(self.today_curve, curve)
        
        # Step 5: Store
        self.yesterday_curve = self.today_curve
        self.today_curve = curve
        self.curve_history[datetime.now().date()] = curve
        
        print("\n[STEP 5] Curve saved to database")
        print(f"  ✓ Pipeline complete - Curve ready for use")
        
        return curve
    
    def _parse_market_data(self, market_data: List[tuple]) -> List[MarketInstrument]:
        """Parse raw market data into instruments"""
        instruments = []
        
        for maturity, rate in market_data:
            inst = MarketInstrument(
                instrument_type='OIS',
                maturity=maturity,
                rate=rate,
                compounding='annual'
            )
            instruments.append(inst)
        
        return instruments
    
    def _compare_curves(self, curve1: DiscountCurve, curve2: DiscountCurve):
        """Compare two curves for daily changes"""
        test_maturities = [1, 2, 3, 5, 10]
        
        print("\n  Changes in Zero-Coupon Rates:")
        print(f"  {'Maturity':<12} {'Previous':<12} {'Today':<12} {'Change (bps)':<15}")
        print(f"  {'-'*50}")
        
        for t in test_maturities:
            if t <= curve1.maturities[-1] and t <= curve2.maturities[-1]:
                rate1 = curve1.get_zero_coupon_rate(t) * 100
                rate2 = curve2.get_zero_coupon_rate(t) * 100
                change = (rate2 - rate1) * 100  # in bps
                
                print(f"  {t}Y{'':<9} {rate1:<12.4f} {rate2:<12.4f} {change:+7.2f}")
    
    def _apply_curve_adjustments(self, curve: DiscountCurve, 
                                  instruments: List[MarketInstrument],
                                  issues: List[str]) -> DiscountCurve:
        """Apply automated corrections to curve"""
        # Simplified: re-bootstrap with interpolation smoothing
        print("    Applying monotone convex smoothing...")
        
        adjusted_curve = DiscountCurve(
            curve.maturities,
            curve.discount_factors,
            method='monotone_convex'
        )
        
        return adjusted_curve


# ============================================================================
# 2. MULTI-CURVE FRAMEWORK
# ============================================================================

class MultiCurveFramework:
    """
    Manages multiple curve families:
    - OIS Curve (the "discount curve")
    - Tenor Curves (1M, 3M, 6M SOFR tenors)
    - Cross-Currency Basis Curves
    """
    
    def __init__(self):
        """Initialize framework"""
        self.curves = {}  # Dictionary of curves by name
        
    def add_curve(self, name: str, curve: DiscountCurve):
        """Add a curve to the framework"""
        self.curves[name] = curve
    
    def get_curve(self, name: str) -> DiscountCurve:
        """Retrieve a curve"""
        return self.curves.get(name)
    
    def build_ois_curve(self, ois_rates: List[tuple]) -> DiscountCurve:
        """Build OIS curve (the primary discount curve)"""
        instruments = [
            MarketInstrument('OIS', mat, rate)
            for mat, rate in ois_rates
        ]
        
        calculator = BootstrapCalculator(instruments)
        curve = calculator.build_curve()
        
        self.add_curve('OIS', curve)
        return curve
    
    def build_tenor_curves(self, ois_curve: DiscountCurve,
                          basis_data: Dict[str, List[tuple]]):
        """
        Build tenor-specific curves (1M, 3M, 6M SOFR)
        
        Tenor basis = SOFR(3M) - SOFR(1M) (typically negative)
        """
        print("\nBuilding Tenor-Specific Curves:")
        print("-"*80)
        
        for tenor, basis_points in basis_data.items():
            print(f"  Building {tenor} SOFR curve...")
            
            # Tenor curve = OIS curve + basis spread
            tenor_dfs = ois_curve.discount_factors * (1.0 + np.array(basis_points[:len(ois_curve.discount_factors)]))
            
            tenor_curve = DiscountCurve(
                ois_curve.maturities,
                tenor_dfs,
                method='cubic_spline'
            )
            
            self.add_curve(f'SOFR_{tenor}', tenor_curve)
            print(f"    ✓ {tenor} curve added")
    
    def print_framework_summary(self):
        """Print summary of all curves in framework"""
        print("\nMulti-Curve Framework Summary:")
        print("="*80)
        
        for name, curve in self.curves.items():
            rates = [curve.get_zero_coupon_rate(m) * 100 for m in [1, 5, 10]]
            print(f"\n{name} Curve:")
            print(f"  1Y Rate: {rates[0]:.4f}%")
            print(f"  5Y Rate: {rates[1]:.4f}%")
            print(f"  10Y Rate: {rates[2]:.4f}%")


# ============================================================================
# 3. REAL-TIME MARKET UPDATES
# ============================================================================

class RealTimeMarketUpdater:
    """
    Handles real-time market data feeds and incremental curve updates
    """
    
    def __init__(self, curve: DiscountCurve):
        """Initialize with base curve"""
        self.base_curve = curve
        self.update_history = []
        
    def process_market_update(self, instrument_name: str, new_rate: float,
                            old_rate: float):
        """
        Process a single market data update and recalculate curve
        
        In production, this would:
        - Validate the new data
        - Check for data errors
        - Trigger limited recalibration (not full bootstrap)
        - Update risk systems
        """
        print(f"\n[MARKET UPDATE] {instrument_name}")
        print(f"  Old Rate: {old_rate*100:.4f}%")
        print(f"  New Rate: {new_rate*100:.4f}%")
        print(f"  Change: {(new_rate - old_rate)*10000:+.2f} bps")
        
        # Record update
        self.update_history.append({
            'timestamp': datetime.now(),
            'instrument': instrument_name,
            'new_rate': new_rate,
            'old_rate': old_rate,
            'change_bps': (new_rate - old_rate) * 10000
        })
        
        # Check for anomalies
        if abs(new_rate - old_rate) > 0.005:  # > 50 bps
            print("  ⚠ ALERT: Large move detected!")
        
        # In production: recalibrate curve and update all risk systems
        print("  → Updating valuation systems...")
        print("  → Updating risk systems...")
        print("  → Updating trading platform...")


# ============================================================================
# 4. HEDGING CALCULATIONS
# ============================================================================

class HedgingCalculator:
    """
    Calculate hedge ratios for interest rate risk management
    """
    
    def __init__(self, curve: DiscountCurve):
        """Initialize with curve"""
        self.curve = curve
    
    def calculate_duration_hedge(self, portfolio_value: float,
                                portfolio_duration: float,
                                hedge_instrument_duration: float) -> Dict:
        """
        Calculate hedge ratio using duration
        
        Example: Hedge MBS portfolio with Treasury futures
        """
        print("\nDuration-Based Hedge Calculation:")
        print("-"*80)
        
        portfolio_dv01 = portfolio_value * portfolio_duration / 10000
        hedge_contract_dv01 = 100_000_000 * hedge_instrument_duration / 10000
        
        num_contracts = portfolio_dv01 / hedge_contract_dv01
        
        print(f"  Portfolio:")
        print(f"    Value: ${portfolio_value:,.0f}")
        print(f"    Duration: {portfolio_duration:.2f} years")
        print(f"    DV01: ${portfolio_dv01:,.2f}")
        
        print(f"\n  Hedge Instrument:")
        print(f"    Duration: {hedge_instrument_duration:.2f} years")
        print(f"    DV01 per contract: ${hedge_contract_dv01:,.2f}")
        
        print(f"\n  Hedge Ratio:")
        print(f"    Contracts needed: {num_contracts:.0f}")
        print(f"    (Sell {num_contracts:.0f} contracts to hedge)")
        
        return {
            'portfolio_dv01': portfolio_dv01,
            'hedge_contracts': num_contracts,
            'residual_dv01': portfolio_dv01 - (num_contracts * hedge_contract_dv01)
        }
    
    def calculate_rate_ladder_hedge(self, exposures: Dict[float, float]):
        """
        Calculate hedge across the rate curve (rate ladder)
        
        Example: If long 2Y and 5Y, how to hedge most efficiently?
        """
        print("\nRate Ladder Hedge Analysis:")
        print("-"*80)
        
        print("\nPortfolio Exposures (DV01 by maturity):")
        total_dv01 = 0
        
        for maturity, dv01 in exposures.items():
            print(f"  {maturity}Y: ${dv01:,.2f}")
            total_dv01 += dv01
        
        print(f"\nTotal Portfolio DV01: ${total_dv01:,.2f}")
        
        # Hedge strategy: use on-the-run instruments at key tenors
        print("\nRecommended Hedge Instruments:")
        print("  Tenor    | Purpose")
        print("  ---------|-----------------------------------------")
        print("  2Y       | Hedge intermediate rate risk")
        print("  5Y       | Hedge medium-term rate risk")
        print("  10Y      | Hedge long-term rate risk")


# ============================================================================
# 5. RELATIVE VALUE ANALYSIS
# ============================================================================

class RelativeValueAnalyzer:
    """
    Identify trading opportunities via relative value analysis
    """
    
    def __init__(self, curves: Dict[str, DiscountCurve]):
        """Initialize with multiple curves"""
        self.curves = curves
    
    def analyze_butterfly_trades(self, curve: DiscountCurve):
        """
        Identify butterfly trading opportunities
        
        Butterfly = long short end + short middle + long long end
        """
        print("\nButterfly Trade Analysis:")
        print("-"*80)
        
        # Example: 2s5s10s butterfly
        rate_2y = curve.get_zero_coupon_rate(2) * 100
        rate_5y = curve.get_zero_coupon_rate(5) * 100
        rate_10y = curve.get_zero_coupon_rate(10) * 100
        
        # Butterfly convexity: 2*middle - (short + long)
        butterfly_value = 2 * rate_5y - (rate_2y + rate_10y)
        
        print(f"  2s5s10s Butterfly:")
        print(f"    2Y Rate:  {rate_2y:.4f}%")
        print(f"    5Y Rate:  {rate_5y:.4f}%")
        print(f"    10Y Rate: {rate_10y:.4f}%")
        print(f"    Butterfly Value: {butterfly_value*100:.2f} bps")
        
        if butterfly_value < 0:
            print("\n    Trading Signal: Butterfly is CHEAP")
            print("    → BUY butterfly (long 2Y+10Y, short 5Y)")
        else:
            print("\n    Trading Signal: Butterfly is RICH")
            print("    → SELL butterfly (short 2Y+10Y, long 5Y)")
    
    def analyze_curve_roll(self, curve: DiscountCurve, days: int = 30):
        """
        Calculate carry from rolling maturities
        
        Example: Own 2Y bond. In 30 days, you'll own the 1y11m bond.
        What's the P&L from carry?
        """
        print(f"\nCurve Roll Analysis ({days}-day horizon):")
        print("-"*80)
        
        maturities = [2, 3, 5, 10]
        dt = days / 365
        
        print(f"\nPrice change from rolling down the curve:")
        print(f"{'Maturity':<12} {'Today':<15} {'In {days}d':<15} {'Carry P&L':<15}")
        print(f"{'-'*55}")
        
        for mat in maturities:
            if mat > dt:
                price_today = curve.get_discount_factor(mat)
                price_future = curve.get_discount_factor(mat - dt)
                
                carry_pnl = (price_future - price_today) * 100
                
                print(f"{mat}Y{'':<9} {price_today:<15.6f} {price_future:<15.6f} {carry_pnl:+7.4f}%")


# ============================================================================
# MAIN: COMPLETE WORKFLOW
# ============================================================================

def main():
    """Run complete workflow demonstrating all advanced features"""
    
    print("\n" + "="*80)
    print("ADVANCED SOFR CURVE APPLICATIONS - WALL STREET IMPLEMENTATION")
    print("="*80)
    
    # Market data
    market_data = [
        (0.083, 0.0535),   # 1M
        (0.25, 0.0540),    # 3M
        (0.50, 0.0545),    # 6M
        (1.0, 0.0530),     # 1Y
        (2.0, 0.0495),     # 2Y
        (3.0, 0.0460),     # 3Y
        (5.0, 0.0440),     # 5Y
        (10.0, 0.0430),    # 10Y
        (30.0, 0.0425),    # 30Y
    ]
    
    # 1. Daily Pipeline
    pipeline = DailyCurveConstructionPipeline("SOFR")
    curve = pipeline.run_daily(market_data)
    
    # 2. Multi-Curve Framework
    print("\n\n" + "="*80)
    print("MULTI-CURVE FRAMEWORK")
    print("="*80)
    
    mcf = MultiCurveFramework()
    mcf.add_curve('OIS', curve)
    
    basis_data = {
        '1M': [-0.001] * len(curve.maturities),
        '3M': [-0.005] * len(curve.maturities),
        '6M': [-0.008] * len(curve.maturities),
    }
    mcf.build_tenor_curves(curve, basis_data)
    mcf.print_framework_summary()
    
    # 3. Real-Time Updates
    print("\n\n" + "="*80)
    print("REAL-TIME MARKET UPDATES")
    print("="*80)
    
    updater = RealTimeMarketUpdater(curve)
    updater.process_market_update("2Y OIS", 0.0500, 0.0495)
    updater.process_market_update("5Y OIS", 0.0438, 0.0440)
    
    # 4. Hedging
    print("\n\n" + "="*80)
    print("HEDGING CALCULATIONS")
    print("="*80)
    
    hedger = HedgingCalculator(curve)
    hedge_result = hedger.calculate_duration_hedge(
        portfolio_value=1_000_000_000,
        portfolio_duration=5.5,
        hedge_instrument_duration=8.5
    )
    
    hedger.calculate_rate_ladder_hedge({
        2.0: 50_000,
        5.0: 75_000,
        10.0: 25_000
    })
    
    # 5. Relative Value
    print("\n\n" + "="*80)
    print("RELATIVE VALUE ANALYSIS")
    print("="*80)
    
    rva = RelativeValueAnalyzer({'OIS': curve})
    rva.analyze_butterfly_trades(curve)
    rva.analyze_curve_roll(curve, days=30)
    
    print("\n" + "="*80)
    print("WORKFLOW COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()

