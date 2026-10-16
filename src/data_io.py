"""Loading and preparing the price panel."""
import pickle
import numpy as np
import pandas as pd
import config as cfg


def xlsx_to_pickle(xlsx_path=None, out_path=None):
    """Read the professor's workbook (one sheet per index) into a dict of
    DataFrames and cache it. Header sits on row 4; the index column is 'date'."""
    xlsx_path = xlsx_path or cfg.PRICES_XLSX
    out_path = out_path or cfg.PRICES_PKL
    sheets = pd.read_excel(xlsx_path, sheet_name=None, header=3)
    out = {}
    for name, df in sheets.items():
        df = df.rename(columns={df.columns[0]: "date"})
        df["date"] = pd.to_datetime(df["date"])
        out[name] = df.set_index("date").apply(pd.to_numeric, errors="coerce")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        pickle.dump(out, fh)
    return out


def load_prices(universe=None, log=None, complete_only=True):
    """Return the price panel as a DataFrame, log-transformed by default.
    complete_only keeps the series with no missing value over the whole period
    and no stretch of STALE_RUN or more consecutive zero returns (stale prices,
    e.g. a suspension or a dead ticker): see flat_runs."""
    universe = universe or cfg.UNIVERSE
    log = cfg.USE_LOG_PRICES if log is None else log
    with open(cfg.PRICES_PKL, "rb") as fh:
        panel = pickle.load(fh)
    px = panel[universe]
    if complete_only:
        px = px.dropna(axis=1)
        px = px.loc[:, flat_runs(px).run < cfg.STALE_RUN]
    if log:
        px = px.loc[:, (px > 0).all(axis=0)]   # keep only strictly positive series
    return np.log(px) if log else px


def draw_window(prices, rng, n_assets=None, t_in=None, t_out=None):
    """Sample a random set of assets and a random contiguous window.
    Returns (in-sample array, out-of-sample array, column names, start date)."""
    n_assets = n_assets or cfg.N_ASSETS
    t_in = t_in or cfg.T_IN
    t_out = t_out or cfg.T_OUT
    cols = rng.choice(prices.columns, n_assets, replace=False)
    start = int(rng.integers(0, len(prices) - t_in - t_out))
    block = prices[cols].iloc[start:start + t_in + t_out].values
    return block[:t_in], block[t_in:], list(cols), prices.index[start]


def flat_runs(px):
    """Longest stretch of unchanged prices in each column of a price or
    log-price panel (DataFrame). Returns a DataFrame indexed by column:
    run = consecutive zero returns, start / end = first and last day at that
    price (NaT when run is 0). NaN returns are not zero returns."""
    z = (np.diff(px.values, axis=0) == 0)
    rows = []
    for j in range(z.shape[1]):
        edges = np.diff(np.concatenate([[0], z[:, j].astype(int), [0]]))
        a, b = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        if len(a) == 0:
            rows.append((0, pd.NaT, pd.NaT))
            continue
        k = int(np.argmax(b - a))
        rows.append((int(b[k] - a[k]), px.index[a[k]], px.index[b[k]]))
    return pd.DataFrame(rows, index=px.columns, columns=["run", "start", "end"])


def load_yields(path=None, start=None, end=None):
    """US Treasury constant-maturity yields (FRED), in percent: LEVELS, no
    logarithm and no stale-price rule (flat stretches are real at the zero
    lower bound). Dates in [start, end]. The days on which every series is
    missing (market holidays) go first, then the series still incomplete in
    the period, then the dates with any missing value."""
    path = path or cfg.YIELDS_CSV
    start, end = start or cfg.TSY_START, end or cfg.TSY_END
    df = pd.read_csv(path, parse_dates=["observation_date"], index_col="observation_date")
    df = df.apply(pd.to_numeric, errors="coerce").loc[start:end].dropna(how="all")
    df = df.loc[:, df.notna().all(axis=0)]
    return df.dropna(axis=0, how="any")
