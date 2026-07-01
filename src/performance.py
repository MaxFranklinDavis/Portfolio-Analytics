import numpy as np
import pandas as pd

TRADING_DAYS = 252


def cumulative_return(returns: pd.Series) -> float:
    return (1 + returns).prod() - 1


def annualized_return(returns: pd.Series) -> float:
    n_years = len(returns) / TRADING_DAYS
    return (1 + cumulative_return(returns)) ** (1 / n_years) - 1


def annualized_volatility(returns: pd.Series) -> float:
    return returns.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(returns: pd.Series, rf: float = 0.04) -> float:
    daily_rf = (1 + rf) ** (1 / TRADING_DAYS) - 1
    excess = returns - daily_rf
    return (excess.mean() / excess.std()) * np.sqrt(TRADING_DAYS)


def sortino_ratio(returns: pd.Series, rf: float = 0.04) -> float:
    daily_rf = (1 + rf) ** (1 / TRADING_DAYS) - 1
    excess = returns - daily_rf
    downside = excess[excess < 0].std() * np.sqrt(TRADING_DAYS)
    return annualized_return(returns) / downside if downside != 0 else np.nan


def max_drawdown(returns: pd.Series) -> float:
    cumulative = (1 + returns).cumprod()
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak
    return drawdown.min()


def drawdown_series(returns: pd.Series) -> pd.Series:
    cumulative = (1 + returns).cumprod()
    peak = cumulative.cummax()
    return (cumulative - peak) / peak


def calmar_ratio(returns: pd.Series) -> float:
    mdd = abs(max_drawdown(returns))
    return annualized_return(returns) / mdd if mdd != 0 else np.nan


def best_day(returns: pd.Series) -> float:
    return returns.max()


def worst_day(returns: pd.Series) -> float:
    return returns.min()


def pct_positive_days(returns: pd.Series) -> float:
    return (returns > 0).mean()


def to_monthly(returns: pd.Series) -> pd.Series:
    return returns.resample("ME").apply(lambda r: (1 + r).prod() - 1)


def best_month(returns: pd.Series) -> float:
    return to_monthly(returns).max()


def worst_month(returns: pd.Series) -> float:
    return to_monthly(returns).min()


def summary(returns: pd.Series, rf: float = 0.04) -> dict:
    return {
        "Cumulative Return": cumulative_return(returns),
        "Annualized Return": annualized_return(returns),
        "Annualized Volatility": annualized_volatility(returns),
        "Sharpe Ratio": sharpe_ratio(returns, rf),
        "Sortino Ratio": sortino_ratio(returns, rf),
        "Max Drawdown": max_drawdown(returns),
        "Calmar Ratio": calmar_ratio(returns),
        "Best Day": best_day(returns),
        "Worst Day": worst_day(returns),
        "% Positive Days": pct_positive_days(returns),
    }
