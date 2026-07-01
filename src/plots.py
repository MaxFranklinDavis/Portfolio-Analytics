import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from src.performance import drawdown_series
from src.risk import rolling_volatility


def plot_cumulative_returns(portfolio: pd.Series, benchmark: pd.Series, ax=None):
    ax = ax or plt.gca()
    (1 + portfolio).cumprod().plot(ax=ax, label="Portfolio")
    (1 + benchmark).cumprod().plot(ax=ax, label="Benchmark", linestyle="--")
    ax.set_title("Cumulative Returns")
    ax.set_ylabel("Growth of $1")
    ax.legend()
    return ax


def plot_drawdown(returns: pd.Series, label: str = "Portfolio", ax=None):
    ax = ax or plt.gca()
    drawdown_series(returns).plot(ax=ax, label=label, color="red")
    ax.fill_between(drawdown_series(returns).index, drawdown_series(returns), alpha=0.3, color="red")
    ax.set_title("Drawdown")
    ax.set_ylabel("Drawdown")
    ax.legend()
    return ax


def plot_rolling_volatility(returns: pd.Series, window: int = 21, label: str = "Portfolio", ax=None):
    ax = ax or plt.gca()
    rolling_volatility(returns, window).plot(ax=ax, label=label)
    ax.set_title(f"Rolling {window}-Day Volatility (Annualized)")
    ax.set_ylabel("Volatility")
    ax.legend()
    return ax


def plot_correlation_heatmap(returns_df: pd.DataFrame, ax=None):
    ax = ax or plt.gca()
    corr = returns_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Matrix")
    return ax


def plot_rolling_beta(portfolio: pd.Series, benchmark: pd.Series, window: int = 63, ax=None):
    from src.benchmark import rolling_beta
    ax = ax or plt.gca()
    rolling_beta(portfolio, benchmark, window).plot(ax=ax, label=f"{window}-Day Rolling Beta")
    ax.axhline(1.0, linestyle="--", color="grey", linewidth=0.8, label="Beta = 1")
    ax.set_title(f"Rolling {window}-Day Beta vs Benchmark")
    ax.set_ylabel("Beta")
    ax.legend()
    return ax


def plot_rolling_correlation(portfolio: pd.Series, benchmark: pd.Series, window: int = 63, ax=None):
    from src.benchmark import rolling_correlation
    ax = ax or plt.gca()
    rolling_correlation(portfolio, benchmark, window).plot(ax=ax, label=f"{window}-Day Rolling Correlation")
    ax.axhline(0.0, linestyle="--", color="grey", linewidth=0.8)
    ax.set_title(f"Rolling {window}-Day Correlation vs Benchmark")
    ax.set_ylabel("Correlation")
    ax.legend()
    return ax


def plot_monthly_returns_bar(returns: pd.Series, ax=None):
    from src.performance import to_monthly
    ax = ax or plt.gca()
    monthly = to_monthly(returns)
    colors = ["steelblue" if r >= 0 else "tomato" for r in monthly]
    ax.bar(monthly.index, monthly.values, color=colors, width=20)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Monthly Returns")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_xlabel("")
    return ax


def plot_monthly_returns_histogram(returns: pd.Series, ax=None):
    from src.performance import to_monthly
    ax = ax or plt.gca()
    monthly = to_monthly(returns)
    ax.hist(monthly, bins=20, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(monthly.mean(), color="orange", linewidth=1.2, linestyle="--", label=f"Mean: {monthly.mean():.1%}")
    ax.set_title("Distribution of Monthly Returns")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_xlabel("Monthly Return")
    ax.set_ylabel("Frequency")
    ax.legend()
    return ax


def plot_stress_test(stress_df: pd.DataFrame, ax=None):
    ax = ax or plt.gca()
    x = range(len(stress_df))
    width = 0.35
    bars1 = ax.bar([i - width / 2 for i in x], stress_df["Portfolio Return"], width, label="Portfolio", color="steelblue")
    bars2 = ax.bar([i + width / 2 for i in x], stress_df["Benchmark Return"], width, label="Benchmark", color="lightcoral")
    ax.set_xticks(list(x))
    ax.set_xticklabels(stress_df.index, rotation=15, ha="right")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Stress Period Returns")
    ax.set_ylabel("Return")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend()
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.1%}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.1%}", ha="center", va="bottom", fontsize=8)
    return ax
