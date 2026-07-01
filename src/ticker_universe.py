import pandas as pd

SUPPLEMENTAL = {
    # Broad market ETFs
    "SPY": "SPDR S&P 500 ETF",
    "QQQ": "Invesco QQQ (Nasdaq-100 ETF)",
    "VTI": "Vanguard Total Stock Market ETF",
    "IWM": "iShares Russell 2000 ETF",
    "DIA": "SPDR Dow Jones Industrial Average ETF",
    # International ETFs
    "EFA": "iShares MSCI EAFE ETF (Developed Markets ex-US)",
    "EEM": "iShares MSCI Emerging Markets ETF",
    "VEA": "Vanguard FTSE Developed Markets ETF",
    "VWO": "Vanguard FTSE Emerging Markets ETF",
    # Fixed income ETFs
    "TLT": "iShares 20+ Year Treasury Bond ETF",
    "IEF": "iShares 7-10 Year Treasury Bond ETF",
    "SHY": "iShares 1-3 Year Treasury Bond ETF",
    "BIL": "SPDR Bloomberg 1-3 Month T-Bill ETF",
    "AGG": "iShares Core U.S. Aggregate Bond ETF",
    "LQD": "iShares Investment Grade Corporate Bond ETF",
    "HYG": "iShares High Yield Corporate Bond ETF",
    "TIP": "iShares TIPS Bond ETF",
    # Commodity ETFs
    "GLD": "SPDR Gold Shares ETF",
    "IAU": "iShares Gold Trust ETF",
    "SLV": "iShares Silver Trust ETF",
    "USO": "United States Oil Fund",
    "UNG": "United States Natural Gas Fund",
    "PDBC": "Invesco Optimum Yield Diversified Commodity ETF",
    "DJP": "iPath Bloomberg Commodity Index ETN",
    # Sector ETFs
    "XLF": "Financial Select Sector SPDR ETF",
    "XLE": "Energy Select Sector SPDR ETF",
    "XLK": "Technology Select Sector SPDR ETF",
    "XLV": "Health Care Select Sector SPDR ETF",
    "XLI": "Industrial Select Sector SPDR ETF",
    "XLY": "Consumer Discretionary Select Sector SPDR ETF",
    "XLP": "Consumer Staples Select Sector SPDR ETF",
    "XLU": "Utilities Select Sector SPDR ETF",
    "XLRE": "Real Estate Select Sector SPDR ETF",
    "VNQ": "Vanguard Real Estate ETF",
    # Crypto ETFs
    "IBIT": "iShares Bitcoin Trust ETF",
    "FBTC": "Fidelity Wise Origin Bitcoin Fund",
    "GBTC": "Grayscale Bitcoin Trust",
    # Large-cap US stocks (fallback if Wikipedia fetch fails)
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "NVDA": "NVIDIA Corporation",
    "GOOGL": "Alphabet Inc. (Class A)",
    "GOOG": "Alphabet Inc. (Class C)",
    "AMZN": "Amazon.com Inc.",
    "META": "Meta Platforms Inc.",
    "TSLA": "Tesla Inc.",
    "BRK-B": "Berkshire Hathaway Inc. (Class B)",
    "BRK-A": "Berkshire Hathaway Inc. (Class A)",
    "LLY": "Eli Lilly and Company",
    "JPM": "JPMorgan Chase & Co.",
    "V": "Visa Inc.",
    "UNH": "UnitedHealth Group Inc.",
    "XOM": "Exxon Mobil Corporation",
    "MA": "Mastercard Inc.",
    "JNJ": "Johnson & Johnson",
    "PG": "Procter & Gamble Co.",
    "HD": "Home Depot Inc.",
    "AVGO": "Broadcom Inc.",
    "CVX": "Chevron Corporation",
    "MRK": "Merck & Co. Inc.",
    "ABBV": "AbbVie Inc.",
    "KO": "Coca-Cola Company",
    "PEP": "PepsiCo Inc.",
    "COST": "Costco Wholesale Corporation",
    "WMT": "Walmart Inc.",
    "BAC": "Bank of America Corporation",
    "CRM": "Salesforce Inc.",
    "AMD": "Advanced Micro Devices Inc.",
    "NFLX": "Netflix Inc.",
    "ACN": "Accenture PLC",
    "TMO": "Thermo Fisher Scientific Inc.",
    "ORCL": "Oracle Corporation",
    "MCD": "McDonald's Corporation",
    "LIN": "Linde PLC",
    "CSCO": "Cisco Systems Inc.",
    "GE": "GE Aerospace",
    "ADBE": "Adobe Inc.",
    "WFC": "Wells Fargo & Company",
    "TXN": "Texas Instruments Inc.",
    "IBM": "International Business Machines Corp.",
    "INTU": "Intuit Inc.",
    "MS": "Morgan Stanley",
    "GS": "Goldman Sachs Group Inc.",
    "UNP": "Union Pacific Corporation",
    "CAT": "Caterpillar Inc.",
    "SPGI": "S&P Global Inc.",
    "ISRG": "Intuitive Surgical Inc.",
    "BKNG": "Booking Holdings Inc.",
    "QCOM": "Qualcomm Inc.",
    "RTX": "RTX Corporation",
    "BA": "Boeing Company",
    "NOW": "ServiceNow Inc.",
    "AMGN": "Amgen Inc.",
    "DE": "Deere & Company",
    "BLK": "BlackRock Inc.",
    "SCHW": "Charles Schwab Corporation",
    "PFE": "Pfizer Inc.",
    "UBER": "Uber Technologies Inc.",
    "ABNB": "Airbnb Inc.",
    "SHOP": "Shopify Inc.",
    "SQ": "Block Inc.",
    "PYPL": "PayPal Holdings Inc.",
    "COIN": "Coinbase Global Inc.",
    "PLTR": "Palantir Technologies Inc.",
    "ARM": "Arm Holdings PLC",
    "SNOW": "Snowflake Inc.",
}


def get_ticker_universe() -> dict[str, str]:
    """Returns {ticker: company_name} from S&P 500 + supplemental list."""
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        # Try to find the right table (constituents table has Symbol and Security columns)
        sp500_dict = {}
        for table in tables:
            if "Symbol" in table.columns and "Security" in table.columns:
                sp500_dict = dict(
                    zip(
                        table["Symbol"].str.replace(".", "-", regex=False),
                        table["Security"],
                    )
                )
                break
    except Exception:
        sp500_dict = {}

    return {**SUPPLEMENTAL, **sp500_dict}


def format_options(universe: dict[str, str]) -> list[str]:
    return sorted([f"{ticker} — {name}" for ticker, name in universe.items()])


def parse_ticker(option: str) -> str:
    return option.split(" — ")[0]
