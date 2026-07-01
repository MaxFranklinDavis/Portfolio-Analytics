import pandas as pd

STRESS_PERIODS = {
    "COVID Crash": ("2020-02-19", "2020-03-23"),
    "2022 Rate Hike Selloff": ("2022-01-03", "2022-10-12"),
    "2008 Financial Crisis": ("2007-10-09", "2009-03-09"),
    "2018 Q4 Selloff": ("2018-10-03", "2018-12-24"),
    "Dot-com Bust": ("2000-03-24", "2002-10-09"),
}


def stress_period_returns(
    portfolio: pd.Series,
    benchmark: pd.Series,
    periods: dict = None,
) -> pd.DataFrame:
    if periods is None:
        periods = STRESS_PERIODS

    rows = []
    for name, (start, end) in periods.items():
        p = portfolio.loc[start:end]
        b = benchmark.loc[start:end]
        if p.empty:
            continue
        port_ret = (1 + p).prod() - 1
        bench_ret = (1 + b).prod() - 1
        rows.append({
            "Period": name,
            "Start": start,
            "End": end,
            "Portfolio Return": port_ret,
            "Benchmark Return": bench_ret,
            "Relative Performance": port_ret - bench_ret,
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("Period")
