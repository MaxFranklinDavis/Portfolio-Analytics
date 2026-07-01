import streamlit as st
import matplotlib.pyplot as plt
from src.data_loader import load_prices, compute_returns, compute_portfolio_returns
from src import performance, benchmark, risk, asset_contributions, stress_testing, plots
from src.ticker_universe import get_ticker_universe, format_options, parse_ticker

st.set_page_config(page_title="Portfolio Analytics", layout="wide")
st.title("Portfolio Risk & Performance Analytics")

# ── Ticker universe (cached so Wikipedia is only fetched once per session) ────

@st.cache_data(show_spinner="Loading ticker universe...")
def load_universe():
    return get_ticker_universe()

universe = load_universe()
options = format_options(universe)

# ── Sidebar inputs ────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Portfolio Inputs")

    defaults = [o for o in options if o.startswith(("AAPL —", "MSFT —", "GOOGL —"))]
    selected_options = st.multiselect(
        "Search tickers",
        options=options,
        default=defaults,
        placeholder="Type a ticker or company name...",
    )
    tickers = [parse_ticker(o) for o in selected_options]

    custom_input = st.text_input(
        "Add unlisted ticker",
        placeholder="e.g. BRK-B, ASML.AS, 7203.T",
        help="For any ticker not found above. Separate multiple with commas.",
    )
    if custom_input:
        custom_tickers = [t.strip().upper() for t in custom_input.split(",") if t.strip()]
        tickers = tickers + [t for t in custom_tickers if t not in tickers]

    weights = []
    if tickers:
        st.markdown("**Weights**")
        n = len(tickers)
        default_w = round(1 / n, 2)
        for ticker in tickers:
            w = st.number_input(ticker, min_value=0.0, max_value=1.0,
                                value=default_w, step=0.05, format="%.2f",
                                key=f"w_{ticker}")
            weights.append(w)

        weight_sum = sum(weights)
        if abs(weight_sum - 1.0) > 0.01:
            st.warning(f"Weights sum to {weight_sum:.2f} — must equal 1.00")
        else:
            st.success(f"Weights sum to {weight_sum:.2f} ✓")

    st.divider()
    start_date = st.date_input("Start Date", value=None)
    end_date = st.date_input("End Date", value=None)
    rf_rate = st.slider("Risk-Free Rate (%)", min_value=0.0, max_value=10.0,
                        value=4.0, step=0.25) / 100

    weights_valid = len(weights) > 0 and abs(sum(weights) - 1.0) <= 0.01
    run = st.button("Run Analysis", type="primary",
                    disabled=not (tickers and weights_valid))

# ── Main content ──────────────────────────────────────────────────────────────

if not run:
    st.info("Search for tickers in the sidebar, set weights, and click **Run Analysis**.")
    st.stop()

if not tickers:
    st.error("Please select at least one ticker.")
    st.stop()

with st.spinner("Downloading data..."):
    try:
        prices = load_prices(tickers, str(start_date), str(end_date))
        spy_prices = load_prices(["SPY"], str(start_date), str(end_date))
    except Exception as e:
        st.error(f"Data error: {e}")
        st.stop()

if prices.empty:
    st.error("No data returned for those tickers and date range. Check the tickers and try again.")
    st.stop()

asset_returns = compute_returns(prices)
port_returns = compute_portfolio_returns(asset_returns, weights)
spy_returns = compute_returns(spy_prices).squeeze()

# Align to common dates so benchmark calculations don't fail when tickers
# have different histories (e.g. a recent IPO vs SPY's full history).
port_returns, spy_returns = port_returns.align(spy_returns, join="inner")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Performance", "Benchmark", "Risk", "Asset Contributions", "Stress Testing"
])

# ── Tab 1: Performance ────────────────────────────────────────────────────────

with tab1:
    st.subheader("Portfolio Performance Summary")

    stats = performance.summary(port_returns, rf=rf_rate)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Cumulative Return", f"{stats['Cumulative Return']:.1%}",
                help="Total return over the entire period, compounded. A 100% cumulative return means the portfolio doubled.")
    col2.metric("Annualized Return", f"{stats['Annualized Return']:.1%}",
                help="Cumulative return scaled to a per-year equivalent, assuming compounding. Allows fair comparison across different time periods.")
    col3.metric("Annualized Volatility", f"{stats['Annualized Volatility']:.1%}",
                help="Standard deviation of daily returns, scaled to annual. Measures how much the portfolio fluctuates. Higher = more uncertainty.")
    col4.metric("Sharpe Ratio", f"{stats['Sharpe Ratio']:.2f}",
                help="Excess return above the risk-free rate per unit of total volatility. Higher is better. Above 1.0 is strong; below 0.5 is weak.")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Sortino Ratio", f"{stats['Sortino Ratio']:.2f}",
                help="Like the Sharpe ratio, but only penalises downside volatility (losses), not upside. A better measure of risk-adjusted return for asymmetric portfolios.")
    col6.metric("Max Drawdown", f"{stats['Max Drawdown']:.1%}",
                help="The largest peak-to-trough decline in the portfolio's value over the period. Measures worst-case loss from a high point.")
    col7.metric("Calmar Ratio", f"{stats['Calmar Ratio']:.2f}",
                help="Annualised return divided by maximum drawdown. Measures return per unit of drawdown risk. Higher is better.")
    col8.metric("% Positive Days", f"{stats['% Positive Days']:.1%}",
                help="Proportion of trading days where the portfolio had a positive return. Equity markets typically sit around 52–55%.")

    col9, col10 = st.columns(2)
    col9.metric("Best Month", f"{performance.best_month(port_returns):.1%}",
                help="The single best calendar month return over the period.")
    col10.metric("Worst Month", f"{performance.worst_month(port_returns):.1%}",
                help="The single worst calendar month return over the period.")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        fig, ax = plt.subplots(figsize=(7, 4))
        plots.plot_cumulative_returns(port_returns, spy_returns, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        fig, ax = plt.subplots(figsize=(7, 4))
        plots.plot_drawdown(port_returns, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 4))
    plots.plot_monthly_returns_bar(port_returns, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    plots.plot_monthly_returns_histogram(port_returns, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

# ── Tab 2: Benchmark ──────────────────────────────────────────────────────────

with tab2:
    st.subheader("Benchmark Comparison (vs SPY)")

    bmark_stats = benchmark.summary(port_returns, spy_returns, rf=rf_rate)

    col1, col2, col3 = st.columns(3)
    col1.metric("Portfolio Return", f"{bmark_stats['Portfolio Return']:.1%}",
                help="Annualised return of the portfolio over the selected period.")
    col2.metric("Benchmark Return", f"{bmark_stats['Benchmark Return']:.1%}",
                help="Annualised return of SPY (S&P 500) over the same period.")
    col3.metric("Excess Return", f"{bmark_stats['Excess Return']:.1%}",
                help="Portfolio return minus benchmark return, annualised. Positive means the portfolio outperformed the market.")

    col4, col5, col6, col7 = st.columns(4)
    col4.metric("Alpha", f"{bmark_stats['Alpha']:.1%}",
                help="Return in excess of what the portfolio's beta exposure would predict. Positive alpha means the portfolio outperformed on a risk-adjusted basis after accounting for market exposure.")
    col5.metric("Beta", f"{bmark_stats['Beta']:.2f}",
                help="Sensitivity of the portfolio to benchmark moves. Beta of 1.2 means the portfolio tends to rise/fall 1.2% for every 1% move in the benchmark.")
    col6.metric("Tracking Error", f"{bmark_stats['Tracking Error']:.1%}",
                help="Annualised standard deviation of the difference between portfolio and benchmark daily returns. Low tracking error means the portfolio closely follows the benchmark.")
    col7.metric("Information Ratio", f"{bmark_stats['Information Ratio']:.2f}",
                help="Excess return divided by tracking error. Measures how consistently the portfolio outperforms the benchmark. Above 0.5 is good; above 1.0 is exceptional.")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        fig, ax = plt.subplots(figsize=(7, 4))
        plots.plot_rolling_beta(port_returns, spy_returns, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        fig, ax = plt.subplots(figsize=(7, 4))
        plots.plot_rolling_correlation(port_returns, spy_returns, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

# ── Tab 3: Risk ───────────────────────────────────────────────────────────────

with tab3:
    st.subheader("Risk Analysis")

    col1, col2, col3 = st.columns(3)
    col1.metric("VaR (95%, Daily)", f"{risk.value_at_risk(port_returns, confidence=0.95):.2%}",
                help="Value at Risk: on a typical bad day (worst 5% of days), the portfolio loses at least this much. A daily VaR of -2% means there is a 5% chance of losing more than 2% in a single day.")
    col2.metric("Expected Shortfall (95%)", f"{risk.expected_shortfall(port_returns, confidence=0.95):.2%}",
                help="Also called Conditional VaR (CVaR). The average loss on the worst 5% of days — i.e. what you actually lose when things go badly, not just the threshold. A more complete picture of tail risk than VaR alone.")
    col3.metric("Downside Volatility", f"{risk.downside_volatility(port_returns, rf=rf_rate):.1%}",
                help="Volatility calculated using only negative returns (days below the risk-free rate). Used in the Sortino ratio. Lower than total volatility means the portfolio's swings are skewed to the upside.")

    col4, col5 = st.columns(2)
    col4.metric("VaR (99%, Daily)", f"{risk.value_at_risk(port_returns, confidence=0.99):.2%}",
                help="Stricter Value at Risk threshold: on the worst 1% of days, the portfolio loses at least this much. Higher than VaR 95% — used for stress testing and regulatory capital calculations.")
    col5.metric("Expected Shortfall (99%)", f"{risk.expected_shortfall(port_returns, confidence=0.99):.2%}",
                help="Average loss on the worst 1% of days. Captures extreme tail risk more conservatively than the 95% figure. Commonly used in institutional risk management frameworks.")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        fig, ax = plt.subplots(figsize=(7, 4))
        plots.plot_rolling_volatility(port_returns, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        fig, ax = plt.subplots(figsize=(7, 4))
        plots.plot_drawdown(port_returns, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

# ── Tab 4: Asset Contributions ────────────────────────────────────────────────

with tab4:
    st.subheader("Asset-Level Breakdown")

    contrib_df = asset_contributions.summary(asset_returns, weights)

    fmt = {
        "Weight": "{:.1%}",
        "Annualized Return": "{:.1%}",
        "Annualized Volatility": "{:.1%}",
        "Return Contribution": "{:.1%}",
        "Vol Contribution": "{:.1%}",
        "% of Portfolio Vol": "{:.1%}",
    }
    st.dataframe(contrib_df.style.format(fmt), use_container_width=True)

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        fig, ax = plt.subplots(figsize=(7, 5))
        plots.plot_correlation_heatmap(asset_returns, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        fig, ax = plt.subplots(figsize=(7, 5))
        vol_contribs = asset_contributions.volatility_contribution(asset_returns, weights)
        ax.pie(vol_contribs, labels=vol_contribs.index, autopct="%1.1f%%", startangle=90)
        ax.set_title("Contribution to Portfolio Volatility")
        st.pyplot(fig)
        plt.close(fig)

# ── Tab 5: Stress Testing ─────────────────────────────────────────────────────

with tab5:
    st.subheader("Stress Period Analysis")

    stress_df = stress_testing.stress_period_returns(port_returns, spy_returns)

    if stress_df.empty:
        st.warning("No stress periods fall within the selected date range.")
    else:
        fmt_stress = {
            "Portfolio Return": "{:.1%}",
            "Benchmark Return": "{:.1%}",
            "Relative Performance": "{:.1%}",
        }
        st.dataframe(stress_df.style.format(fmt_stress), use_container_width=True)

        st.divider()

        fig, ax = plt.subplots(figsize=(10, 5))
        plots.plot_stress_test(stress_df, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
