import numpy as np
import pandas as pd
from src.performance import annualized_return, annualized_volatility, TRADING_DAYS


def excess_return(portfolio: pd.Series, benchmark: pd.Series) -> float:
    return annualized_return(portfolio) - annualized_return(benchmark)


def tracking_error(portfolio: pd.Series, benchmark: pd.Series) -> float:
    active = portfolio - benchmark
    return active.std() * np.sqrt(TRADING_DAYS)


def information_ratio(portfolio: pd.Series, benchmark: pd.Series) -> float:
    te = tracking_error(portfolio, benchmark)
    return excess_return(portfolio, benchmark) / te if te != 0 else np.nan


def beta(portfolio: pd.Series, benchmark: pd.Series) -> float:
    cov = np.cov(portfolio, benchmark)
    return cov[0, 1] / cov[1, 1]


def alpha(portfolio: pd.Series, benchmark: pd.Series, rf: float = 0.04) -> float:
    daily_rf = (1 + rf) ** (1 / TRADING_DAYS) - 1
    b = beta(portfolio, benchmark)
    port_ann = annualized_return(portfolio)
    bench_ann = annualized_return(benchmark)
    return port_ann - (rf + b * (bench_ann - rf))


def rolling_beta(portfolio: pd.Series, benchmark: pd.Series, window: int = 63) -> pd.Series:
    def _beta(x):
        cov = np.cov(x, benchmark.loc[x.index])
        return cov[0, 1] / cov[1, 1]
    return portfolio.rolling(window).apply(_beta, raw=False)


def rolling_correlation(portfolio: pd.Series, benchmark: pd.Series, window: int = 63) -> pd.Series:
    return portfolio.rolling(window).corr(benchmark)


def summary(portfolio: pd.Series, benchmark: pd.Series, rf: float = 0.04) -> dict:
    return {
        "Portfolio Return": annualized_return(portfolio),
        "Benchmark Return": annualized_return(benchmark),
        "Excess Return": excess_return(portfolio, benchmark),
        "Tracking Error": tracking_error(portfolio, benchmark),
        "Information Ratio": information_ratio(portfolio, benchmark),
        "Beta": beta(portfolio, benchmark),
        "Alpha": alpha(portfolio, benchmark, rf),
    }
