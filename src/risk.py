import numpy as np
import pandas as pd


def value_at_risk(returns: pd.Series, confidence: float = 0.95) -> float:
    return returns.quantile(1 - confidence)


def expected_shortfall(returns: pd.Series, confidence: float = 0.95) -> float:
    var = value_at_risk(returns, confidence)
    return returns[returns <= var].mean()


def downside_volatility(returns: pd.Series, rf: float = 0.04) -> float:
    daily_rf = (1 + rf) ** (1 / 252) - 1
    downside = returns[returns < daily_rf]
    return downside.std() * np.sqrt(252)


def rolling_volatility(returns: pd.Series, window: int = 21) -> pd.Series:
    return returns.rolling(window).std() * np.sqrt(252)
