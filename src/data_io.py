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
    """Return the price panel as a DataFrame, log-transformed by default."""
    universe = universe or cfg.UNIVERSE
    log = cfg.USE_LOG_PRICES if log is None else log
    with open(cfg.PRICES_PKL, "rb") as fh:
        panel = pickle.load(fh)
    px = panel[universe]
    if complete_only:
        px = px.dropna(axis=1)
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
