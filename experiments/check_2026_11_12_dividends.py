"""Read-only check of 2026-11-12: do the prices of the data file include dividends?

The S&P 500 sheet (data/prices.pkl, SPX_last) is compared with Yahoo Finance on a
few high-dividend stocks without spin-offs or reverse splits in 2005-2025. Yahoo
"Close" is adjusted for splits only; "Adj Close" for splits and dividends. If the
file has dividends in it, it follows Adj Close; if not, it follows Close.

Per stock, on the common days:
    ratio_close_*, ratio_adj_*   file / Yahoo at the first and the last common day
    med_abs_dev_close / _adj     median |file / Yahoo - 1| over all common days
    exdiv_*                      on the ex-dividend days, median |r_file - r_yahoo|
                                 (daily log-returns), against Close and Adj Close
    total_logret_*               log(last / first) for the file, Close, Adj Close
    verdict                      which Yahoo series the file follows

Nothing in the thesis, numbers.tex or the existing results is changed: the only
output is results/check_2026-11-12_dividends.csv (and the Yahoo pull, saved as
results/check_2026-11-12_dividends_yahoo.csv, so the check can be rerun offline).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config as cfg
from src.data_io import load_prices

# File column -> Yahoo ticker. High dividend yield, no spin-off or reverse split in 2005-2025.
STOCKS = {"EXXON MOBIL CORP": "XOM", "CHEVRON CORP": "CVX", "VERIZON COMMUNIC": "VZ",
          "COCA-COLA CO/THE": "KO", "SOUTHERN CO": "SO", "REALTY INCOME": "O",
          "JOHNSON&JOHNSON": "JNJ"}
OUT = cfg.RESULTS / "check_2026-11-12_dividends.csv"
RAW = cfg.RESULTS / "check_2026-11-12_dividends_yahoo.csv"


def yahoo(tickers, start, end):
    """Daily Close, Adj Close and Dividends from Yahoo (long format), cached in RAW."""
    if RAW.exists():
        return pd.read_csv(RAW, parse_dates=["date"])
    import yfinance as yf
    rows = []
    for t in tickers:
        h = yf.Ticker(t).history(start=start, end=end, auto_adjust=False, actions=True)
        h.index = h.index.tz_localize(None).normalize()
        rows.append(pd.DataFrame({"date": h.index, "ticker": t, "close": h["Close"].to_numpy(),
                                  "adj_close": h["Adj Close"].to_numpy(), "dividend": h["Dividends"].to_numpy()}))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(RAW, index=False)
    return df


def main():
    for p in (OUT,):
        assert not p.exists(), f"{p} exists: this check writes only new files"
    px = load_prices(log=False)                       # the 345 complete series, as in the experiments
    missing = [c for c in STOCKS if c not in px]
    assert not missing, f"not among the complete series: {missing}"
    start = px.index[0].strftime("%Y-%m-%d")
    end = (px.index[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    Y = yahoo(list(STOCKS.values()), start, end)
    rows = []
    for col, t in STOCKS.items():
        y = Y[Y.ticker == t].set_index("date")
        f = px[col]
        common = f.index.intersection(y.index)
        f, c, a = f[common], y.close[common], y.adj_close[common]
        rc, ra = f / c, f / a
        lf, lc, la = np.log(f).diff(), np.log(c).diff(), np.log(a).diff()
        ex = y.index[(y.dividend > 0)].intersection(common)
        ex = ex[ex > common[0]]
        dc = (lf - lc).abs()[ex].median()
        da = (lf - la).abs()[ex].median()
        mc, ma = (rc - 1).abs().median(), (ra - 1).abs().median()
        verdict = "Close (no dividends)" if mc < ma and dc < da else ("Adj Close (with dividends)"
                                                                       if ma < mc and da < dc else "unclear")
        rows.append(dict(file_column=col, ticker=t, common_days=len(common), ex_div_days=len(ex),
                         first_day=common[0].date(), last_day=common[-1].date(),
                         file_first=f.iloc[0], close_first=c.iloc[0], adj_first=a.iloc[0],
                         ratio_close_first=rc.iloc[0], ratio_close_last=rc.iloc[-1],
                         ratio_adj_first=ra.iloc[0], ratio_adj_last=ra.iloc[-1],
                         med_abs_dev_close=mc, med_abs_dev_adj=ma,
                         exdiv_med_abs_diff_close=dc, exdiv_med_abs_diff_adj=da,
                         exdiv_med_file_ret=lf[ex].median(), exdiv_med_div_yield=(y.dividend[ex] / c.shift(1)[ex]).median(),
                         total_logret_file=np.log(f.iloc[-1] / f.iloc[0]),
                         total_logret_close=np.log(c.iloc[-1] / c.iloc[0]),
                         total_logret_adj=np.log(a.iloc[-1] / a.iloc[0]), verdict=verdict))
    R = pd.DataFrame(rows)
    R.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(R[["ticker", "common_days", "ex_div_days", "ratio_close_first", "ratio_close_last", "ratio_adj_first",
                 "ratio_adj_last", "med_abs_dev_close", "med_abs_dev_adj", "exdiv_med_abs_diff_close",
                 "exdiv_med_abs_diff_adj", "total_logret_file", "total_logret_close", "total_logret_adj",
                 "verdict"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nwritten {OUT}")


if __name__ == "__main__":
    main()
