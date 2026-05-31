"""
MBS Valuation Model Implementation
Based on "Simulation-Based Pricing of Mortgage-Backed Securities" by Jian Chen (Fannie Mae)

This module implements an industry-standard MBS valuation framework including:
1. Hull-White 1-factor interest rate model
2. CPR-based prepayment model
3. Path-dependent cash flow projection
4. Monte Carlo simulation engine
5. OAS calculation
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, brentq
from dataclasses import dataclass
from typing import Tuple, List, Dict
import matplotlib.pyplot as plt
from datetime import datetime, timedelta


@dataclass
class MortgagePool:
    """Represents a mortgage pool characteristics"""
    pool_id: str
    balance: float  # Total pool balance in millions
    wac: float  # Weighted Average Coupon (annual %)
    wam: int  # Weighted Average Maturity (months)
    age: int  # Pool age (months)
    num_mortgages: int  # Number of mortgages in pool
    
    def get_pool_characteristics(self):
        """Return pool characteristics as dictionary"""
        return {
            'pool_id': self.pool_id,
            'balance': self.balance,
            'wac': self.wac,
            'wam': self.wam,
            'age': self.age,
            'num_mortgages': self.num_mortgages
        }


@dataclass
class HullWhiteParams:
    """Hull-White model parameters"""
    mean_revert_speed: float = 0.15  # a (mean reversion speed)
    volatility: float = 0.01  # σ (interest rate volatility)
    term_structure: np.ndarray = None  # Initial zero-coupon bond prices


class InterestRateModel:
    """Hull-White 1-Factor Interest Rate Model"""
    
    def __init__(self, params: HullWhiteParams, initial_rate: float = 0.04):
        """
        Initialize Hull-White model
        
        Args:
            params: HullWhiteParams object
            initial_rate: Initial short rate (annual)
        """
        self.a = params.mean_revert_speed
        self.sigma = params.volatility
        self.r0 = initial_rate
        self.params = params
        
    def _calibrate_phi(self, r0: float, forward_curve: np.ndarray) -> np.ndarray:
        """
        Calibrate phi(t) to match initial term structure
        
        Args:
            r0: Initial short rate
            forward_curve: Initial forward rate curve
            
        Returns:
            phi(t) values for each time step
        """
        dt = 1/12  # Monthly steps
        T = len(forward_curve)
        phi = np.zeros(T)
        
        for t in range(T):
            # Simplified calibration (full calibration would use discount factors)
            if t == 0:
                phi[t] = forward_curve[t]
            else:
                # Fit to initial curve
                phi[t] = forward_curve[t] + (self.sigma ** 2 / (2 * self.a ** 2)) * (1 - np.exp(-2 * self.a * t * dt))
        
        return phi
    
    def simulate_paths(self, num_paths: int, num_periods: int, 
                       seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate interest rate paths using Hull-White model
        
        Args:
            num_paths: Number of Monte Carlo paths
            num_periods: Number of time periods (months)
            seed: Random seed
            
        Returns:
            short_rates: (num_periods, num_paths) array of short rates
            discount_factors: (num_periods, num_paths) array of discount factors
        """
        np.random.seed(seed)
        dt = 1/12  # Monthly time step
        
        # Initialize arrays
        x = np.zeros((num_periods + 1, num_paths))  # Gaussian process
        r = np.zeros((num_periods + 1, num_paths))
        df = np.ones((num_periods + 1, num_paths))  # Discount factors
        
        # Initial conditions
        r[0, :] = self.r0
        df[0, :] = 1.0
        
        # Simple forward curve assumption (upward sloping)
        forward_curve = self.r0 + np.linspace(0, 0.02, num_periods)
        phi = self._calibrate_phi(self.r0, forward_curve)
        
        # Simulate paths
        dW = np.random.normal(0, np.sqrt(dt), (num_periods, num_paths))
        
        for t in range(1, num_periods + 1):
            # Hull-White: dx = -a*x*dt + sigma*dW
            x[t, :] = x[t-1, :] * np.exp(-self.a * dt) + self.sigma * np.sqrt((1 - np.exp(-2*self.a*dt)) / (2*self.a)) * dW[t-1, :]
            
            # r(t) = phi(t) + x(t)
            r[t, :] = phi[min(t, len(phi)-1)] + x[t, :]
            
            # Ensure positive rates
            r[t, :] = np.maximum(r[t, :], 0.001)
            
            # Discount factor: df(t) = exp(-integral(r(s)ds))
            df[t, :] = df[t-1, :] * np.exp(-r[t, :] * dt)
        
        return r[1:], df[1:]
    
    def get_10y_rate(self, r_paths: np.ndarray) -> np.ndarray:
        """
        Estimate 10-year rate from short rate paths
        In Hull-White, long rates are deterministic functions of short rates
        This is a simplified approximation
        
        Args:
            r_paths: Short rate paths (num_periods, num_paths)
            
        Returns:
            10-year rates (num_periods, num_paths)
        """
        # Simplified: 10Y rate = short rate + term premium
        # Full implementation would use Hull-White bond pricing formula
        term_premium = 0.015 * np.exp(-0.1 * np.arange(r_paths.shape[0]).reshape(-1, 1) / 12)
        r_10y = r_paths + term_premium
        return r_10y


class PrepaymentModel:
    """CPR-Based Prepayment Model"""
    
    def __init__(self, pool: MortgagePool):
        """
        Initialize prepayment model
        
        Args:
            pool: MortgagePool object
        """
        self.pool = pool
        self.wac = pool.wac / 100  # Convert to decimal
        
    def calculate_cpr(self, r_10y: np.ndarray, period: int) -> np.ndarray:
        """
        Calculate CPR (Conditional Prepayment Rate) using standard model
        CPR(t) = RI(t) * AGE(t) * MM(t) * BM(t)
        
        Args:
            r_10y: 10-year mortgage rate (array of paths)
            period: Current period (month)
            
        Returns:
            CPR rates (same shape as r_10y)
        """
        # Refinancing Incentive (RI)
        # RI(t) = 0.28 + 0.14 * arctan(-8.571 + 430*(WAC - r10y))
        refi_incentive = 0.28 + 0.14 * np.arctan(-8.571 + 430 * (self.wac - r_10y))
        refi_incentive = np.clip(refi_incentive, 0.0, 0.8)
        
        # Age factor (AGE)
        # Ramps up as pool seasons, asymptotes at 1.0 after ~30 months
        age_months = self.pool.age + period
        age_factor = np.minimum(1.0, age_months / 30.0)
        
        # Monthly multiplier (MM) - seasonal pattern
        # Reflects behavioral patterns (higher prepay in summer)
        monthly_factors = np.array([0.94, 0.76, 0.74, 0.95, 0.98, 0.92, 
                                    0.98, 1.1, 1.18, 1.22, 1.23, 0.98])
        mm = monthly_factors[period % 12]
        
        # Burnout multiplier (BM)
        # Reduces prepayment as faster prepayers exit the pool
        # BM(t) = 0.3 + 0.7 * (B(t) / B(0))
        # Simplified: assume 5% monthly burnout
        bm = np.maximum(0.3, 0.3 + 0.7 * (0.95 ** period))
        
        # Combined CPR
        cpr = refi_incentive * age_factor * mm * bm
        cpr = np.clip(cpr, 0.0, 0.8)  # Cap at 80%
        
        return cpr
    
    def cpr_to_smm(self, cpr: np.ndarray) -> np.ndarray:
        """
        Convert CPR (annual) to SMM (monthly)
        SMM = 1 - (1 - CPR)^(1/12)
        
        Args:
            cpr: CPR rates
            
        Returns:
            SMM rates
        """
        smm = 1.0 - np.power(1.0 - cpr, 1.0/12.0)
        return np.clip(smm, 0.0, 0.1)


class CashFlowEngine:
    """Generate mortgage pool cash flows"""
    
    def __init__(self, pool: MortgagePool, ir_model: InterestRateModel, 
                 prep_model: PrepaymentModel):
        """
        Initialize cash flow engine
        
        Args:
            pool: MortgagePool object
            ir_model: InterestRateModel object
            prep_model: PrepaymentModel object
        """
        self.pool = pool
        self.ir_model = ir_model
        self.prep_model = prep_model
        
    def generate_cash_flows(self, r_10y_paths: np.ndarray, num_periods: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate mortgage pool cash flows for all paths
        
        Args:
            r_10y_paths: 10-year rate paths (num_periods, num_paths)
            num_periods: Number of periods to project
            
        Returns:
            cash_flows: (num_periods, num_paths) cash flow array
            balances: (num_periods, num_paths) remaining balance array
        """
        num_paths = r_10y_paths.shape[1]
        
        # Initialize arrays
        cash_flows = np.zeros((num_periods, num_paths))
        balances = np.zeros((num_periods, num_paths))
        principal_prepay = np.zeros((num_periods, num_paths))
        
        # Initial balance
        current_balance = np.ones(num_paths) * self.pool.balance
        remaining_wam = np.ones(num_paths) * self.pool.wam
        
        for period in range(num_periods):
            # Calculate CPR and SMM
            cpr = self.prep_model.calculate_cpr(r_10y_paths[period, :], period)
            smm = self.prep_model.cpr_to_smm(cpr)
            
            # Scheduled payment calculation
            # MP(t) = B(t-1) * (WAC/12) / (1 - (1+WAC/12)^(-WAM(t)))
            monthly_rate = self.pool.wac / 100 / 12
            scheduled_payment = current_balance * monthly_rate / (1 - np.power(1 + monthly_rate, -remaining_wam))
            
            # Interest payment
            interest_payment = current_balance * monthly_rate
            
            # Scheduled principal
            scheduled_principal = scheduled_payment - interest_payment
            
            # Prepaid principal
            # PP(t) = SMM(t) * (B(t-1) - SP(t))
            prepaid_principal = smm * (current_balance - scheduled_principal)
            principal_prepay[period, :] = prepaid_principal
            
            # Total principal payment
            total_principal = scheduled_principal + prepaid_principal
            
            # Total cash flow
            cash_flows[period, :] = scheduled_payment + prepaid_principal
            
            # Update balance
            current_balance = np.maximum(0, current_balance - total_principal)
            balances[period, :] = current_balance
            
            # Update remaining WAM
            remaining_wam = np.maximum(1, remaining_wam - 1)
        
        return cash_flows, balances
    
    def get_cash_flow_summary(self, cash_flows: np.ndarray) -> Dict:
        """Get summary statistics of cash flows"""
        return {
            'total_cf': np.mean(np.sum(cash_flows, axis=0)),
            'avg_annual_cf': np.mean(np.sum(cash_flows[:12, :], axis=0)),
            'max_cf': np.max(cash_flows),
            'min_cf': np.min(cash_flows)
        }


class MBSValuationEngine:
    """Monte Carlo pricing engine for MBS"""
    
    def __init__(self, pool: MortgagePool, ir_model: InterestRateModel,
                 prep_model: PrepaymentModel, cf_engine: CashFlowEngine):
        """
        Initialize valuation engine
        
        Args:
            pool: MortgagePool object
            ir_model: InterestRateModel
            prep_model: PrepaymentModel
            cf_engine: CashFlowEngine
        """
        self.pool = pool
        self.ir_model = ir_model
        self.prep_model = prep_model
        self.cf_engine = cf_engine
        
    def value_mbs(self, num_paths: int, num_periods: int, 
                  oas: float = 0.0, seed: int = 42) -> Dict:
        """
        Value MBS using Monte Carlo simulation
        
        Args:
            num_paths: Number of simulation paths
            num_periods: Number of months to project
            oas: Option-Adjusted Spread (in decimal, e.g., 0.015 for 1.5%)
            seed: Random seed for reproducibility
            
        Returns:
            Valuation results dictionary
        """
        # Simulate interest rate paths
        r_paths, df_paths = self.ir_model.simulate_paths(num_paths, num_periods, seed)
        
        # Get 10-year rates
        r_10y_paths = self.ir_model.get_10y_rate(r_paths)
        
        # Generate cash flows
        cash_flows, balances = self.cf_engine.generate_cash_flows(r_10y_paths, num_periods)
        
        # Apply OAS to discount factors
        dt = 1/12
        oas_adjustment = np.exp(-oas * np.arange(1, num_periods + 1).reshape(-1, 1) * dt)
        adjusted_df = df_paths * oas_adjustment
        
        # Calculate PV of cash flows for each path
        pv_cash_flows = np.sum(cash_flows * adjusted_df, axis=0)
        
        # MBS price (per $100 par)
        mbs_price = np.mean(pv_cash_flows) / self.pool.balance * 100
        
        # Standard error
        std_error = np.std(pv_cash_flows) / self.pool.balance * 100
        
        # Confidence interval (95%)
        ci_95 = 1.96 * std_error / np.sqrt(num_paths)
        
        return {
            'mbs_price': mbs_price,
            'price_per_unit': np.mean(pv_cash_flows),
            'std_error': std_error,
            'ci_95': ci_95,
            'num_paths': num_paths,
            'cf_paths': cash_flows,
            'df_paths': adjusted_df,
            'pv_cf_paths': pv_cash_flows,
            'r_paths': r_paths,
            'r_10y_paths': r_10y_paths,
            'balances': balances
        }
    
    def calculate_oas(self, num_paths: int, num_periods: int, 
                      market_price: float, seed: int = 42) -> float:
        """
        Calculate OAS that matches market price
        
        Args:
            num_paths: Number of simulation paths
            num_periods: Number of months
            market_price: Market price to match (per $100 par)
            seed: Random seed
            
        Returns:
            OAS (in decimal)
        """
        def objective(oas_val):
            result = self.value_mbs(num_paths, num_periods, oas_val, seed)
            return (result['mbs_price'] - market_price) ** 2
        
        # Use optimization to find OAS
        opt_result = minimize_scalar(objective, bounds=(0.0, 0.10), method='bounded')
        return opt_result.x
    
    def calculate_duration(self, num_paths: int, num_periods: int, 
                          base_oas: float = 0.0, rate_shock: float = 0.01, 
                          seed: int = 42) -> float:
        """
        Calculate effective duration
        
        Args:
            num_paths: Number of paths
            num_periods: Number of periods
            base_oas: Base OAS
            rate_shock: Rate shock (e.g., 0.01 for 1%)
            seed: Random seed
            
        Returns:
            Effective duration
        """
        # Base case
        base_result = self.value_mbs(num_paths, num_periods, base_oas, seed)
        p0 = base_result['mbs_price']
        
        # For simplified duration calculation (would need to adjust IR model in practice)
        # Approximate: change OAS by shock
        shocked_result = self.value_mbs(num_paths, num_periods, 
                                       base_oas + rate_shock, seed)
        p_up = shocked_result['mbs_price']
        
        # Duration ≈ (P_down - P_up) / (2 * P0 * shock)
        # Simplified using OAS shock as proxy for rate shock
        duration = (p_up - p0) / (p0 * rate_shock) * (-1)
        
        return duration
    
    def calculate_convexity(self, num_paths: int, num_periods: int,
                           base_oas: float = 0.0, rate_shock: float = 0.01,
                           seed: int = 42) -> float:
        """
        Calculate effective convexity
        
        Args:
            num_paths: Number of paths
            num_periods: Number of periods
            base_oas: Base OAS
            rate_shock: Rate shock
            seed: Random seed
            
        Returns:
            Effective convexity
        """
        # Base case
        base_result = self.value_mbs(num_paths, num_periods, base_oas, seed)
        p0 = base_result['mbs_price']
        
        # Up shock
        up_result = self.value_mbs(num_paths, num_periods, 
                                   base_oas + rate_shock, seed)
        p_up = up_result['mbs_price']
        
        # Down shock
        down_result = self.value_mbs(num_paths, num_periods, 
                                     base_oas - rate_shock, seed)
        p_down = down_result['mbs_price']
        
        # Convexity = (P_up + P_down - 2*P0) / (P0 * shock^2)
        convexity = (p_up + p_down - 2*p0) / (p0 * rate_shock ** 2)
        
        return convexity


def create_sample_mortgage_pool() -> MortgagePool:
    """Create a sample mortgage pool for demonstration"""
    return MortgagePool(
        pool_id="FNMA 6.5% Apr2052",
        balance=100.0,  # $100 million
        wac=6.5,  # 6.5% weighted average coupon
        wam=360,  # 30-year mortgages (360 months)
        age=6,  # 6 months old
        num_mortgages=500
    )


if __name__ == "__main__":
    # Example usage
    pool = create_sample_mortgage_pool()
    
    # Initialize models
    ir_params = HullWhiteParams()
    ir_model = InterestRateModel(ir_params, initial_rate=0.04)
    prep_model = PrepaymentModel(pool)
    cf_engine = CashFlowEngine(pool, ir_model, prep_model)
    valuation_engine = MBSValuationEngine(pool, ir_model, prep_model, cf_engine)
    
    # Value MBS
    print("Valuing MBS...")
    results = valuation_engine.value_mbs(num_paths=300, num_periods=360, oas=0.005)
    
    print(f"\nMBS Valuation Results:")
    print(f"Price: ${results['mbs_price']:.4f} per $100 par")
    print(f"Std Error: ${results['std_error']:.4f}")
    print(f"95% CI: ±${results['ci_95']:.4f}")
    
    # Calculate risk measures
    print("\nRisk Measures:")
    duration = valuation_engine.calculate_duration(300, 360, base_oas=0.005)
    print(f"Effective Duration: {duration:.2f} years")
    
    convexity = valuation_engine.calculate_convexity(300, 360, base_oas=0.005)
    print(f"Effective Convexity: {convexity:.2f}")
