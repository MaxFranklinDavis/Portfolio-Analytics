import numpy as np
import pandas as pd


def individual_returns(returns: pd.DataFrame) -> pd.Series:
    """Annualized return for each asset."""
    return returns.apply(lambda r: (1 + r).prod() ** (252 / len(r)) - 1)


def individual_volatility(returns: pd.DataFrame) -> pd.Series:
    """Annualized volatility for each asset."""
    return returns.std() * np.sqrt(252)


def return_contribution(returns: pd.DataFrame, weights: list[float]) -> pd.Series:
    """Each asset's contribution to total portfolio return (weight * asset return)."""
    w = pd.Series(weights, index=returns.columns)
    asset_ann_returns = individual_returns(returns)
    return w * asset_ann_returns


def volatility_contribution(returns: pd.DataFrame, weights: list[float]) -> pd.Series:
    """Each asset's component contribution to portfolio annualized volatility.

    Uses the standard risk decomposition: contrib_i = w_i * (Σw)_i / σ_p
    Component contributions sum to total portfolio volatility.
    """
    w = np.array(weights)
    cov = returns.cov() * 252
    cov_matrix = cov.values

    portfolio_variance = w @ cov_matrix @ w
    portfolio_vol = np.sqrt(portfolio_variance)

    marginal_contrib = cov_matrix @ w
    component_contrib = w * marginal_contrib / portfolio_vol

    return pd.Series(component_contrib, index=returns.columns)


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()


def covariance_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualized covariance matrix."""
    return returns.cov() * 252


def summary(returns: pd.DataFrame, weights: list[float]) -> pd.DataFrame:
    """Asset-level breakdown as a single DataFrame."""
    w = pd.Series(weights, index=returns.columns)
    df = pd.DataFrame({
        "Weight": w,
        "Annualized Return": individual_returns(returns),
        "Annualized Volatility": individual_volatility(returns),
        "Return Contribution": return_contribution(returns, weights),
        "Vol Contribution": volatility_contribution(returns, weights),
    })
    df["% of Portfolio Vol"] = df["Vol Contribution"] / df["Vol Contribution"].sum()
    return df
