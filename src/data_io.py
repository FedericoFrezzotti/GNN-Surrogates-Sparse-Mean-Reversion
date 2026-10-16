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


def _read_eia(path, sheet, keys):
    """One sheet of an EIA workbook: row 1 title, row 2 source keys, row 3
    names, data from row 4, dates in column A. Returns the series with the
    given keys (prices, NaN where missing) and the Python types found in the
    date column (datetime when Excel stored dates; text is parsed)."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    head = raw.iloc[1].tolist()
    data = raw.iloc[3:]
    dates = data.iloc[:, 0]
    types = sorted({type(v).__name__ for v in dates})
    out = data.iloc[:, [head.index(k) for k in keys]].apply(pd.to_numeric, errors="coerce")
    out.index = pd.DatetimeIndex(pd.to_datetime(dates))
    return out, types


def calendar_rolls(days, rule):
    """Roll days (bool over `days`) from NYMEX's last-trading-day rules, with
    `days` (the days of the data) as the business days; contract 1 becomes the
    next contract on the first day after the last trading day:
        "cl"         crude oil: 3 business days before the 25th calendar day of
                     the month, 4 if the 25th is not a business day
        "month_end"  RBOB, heating oil: the last business day of the month
        "ng"         natural gas: 3 business days before the first calendar day
                     of the next month
    Only months followed by data in the next month (the last, incomplete one
    is left out). A day missing from the data shifts the rule by one day."""
    days = pd.DatetimeIndex(days)
    roll = np.zeros(len(days), bool)
    months = days.to_period("M")
    for per in months.unique()[:-1]:
        m = days[months == per]
        if rule == "cl":
            d25 = pd.Timestamp(per.year, per.month, 25)
            before = m[m < d25]
            k = 3 if d25 in m else 4
            if len(before) < k:
                continue
            last = before[-k]
        elif rule == "month_end":
            last = m[-1]
        elif rule == "ng":
            if len(m) < 3:
                continue
            last = m[-3]
        else:
            raise ValueError(f"unknown roll rule {rule!r}")
        i = days.searchsorted(last, side="right")
        if i < len(days):
            roll[i] = True
    return roll


def futures_rolls(L):
    """Roll days of one commodity from its log prices L (days x 4, contracts
    1-4): day t is a roll if (c1, c2, c3)_t is closer (Euclidean) to
    (c2, c3, c4)_{t-1} than to (c1, c2, c3)_{t-1}. First day False. On these
    data it finds far more than 12 rolls a year (the daily move is often larger
    than the spread between contracts): kept for comparison only."""
    L = np.asarray(L, float)
    roll = np.zeros(len(L), bool)
    same = np.linalg.norm(L[1:, :3] - L[:-1, :3], axis=1)
    moved = np.linalg.norm(L[1:, :3] - L[:-1, 1:4], axis=1)
    roll[1:] = moved < same
    return roll


def roll_adjust(L, roll):
    """Continuous log prices of contracts 1-4: on normal days the log return of
    contract k is log c_k,t - log c_k,t-1; on a roll day log c_k,t -
    log c_k+1,t-1 for k = 1, 2, 3, and for k = 4 its own return (contract 5 is
    not in the data: an approximation). Starts from the observed first day."""
    L = np.asarray(L, float)
    r = np.diff(L, axis=0)
    on = roll[1:]
    r[on, :3] = L[1:, :3][on] - L[:-1, 1:4][on]
    return L[0] + np.vstack([np.zeros((1, L.shape[1])), np.cumsum(r, axis=0)])


def load_futures(start=None, end=None, corrected=True, details=False):
    """Log prices of the energy futures of FUT_SERIES, contracts 1-4 named
    wti1..wti4, rbob1..4, ho1..4, ng1..4, on [start, end] (FUT_START, FUT_END),
    only on the days where all of them are present and positive (a negative
    price has no logarithm: WTI on 2020-04-20). No stale-price rule.

    corrected=True glues the returns across the roll days of the NYMEX calendar
    (calendar_rolls, rule FUT_ROLL_RULE), commodity by commodity (roll_adjust);
    False gives the log prices as observed. details=True also returns a dict:
    raw and corrected log prices, rolls (DataFrame of bool, day x commodity),
    rolls_data (the data criterion futures_rolls, for comparison), days in the
    period with some series missing (missing) or not positive (nonpositive),
    the types found in the date columns.
    """
    start, end = start or cfg.FUT_START, end or cfg.FUT_END
    files = {"pet": cfg.FUT_PET_XLS, "ng": cfg.FUT_NG_XLS}
    parts, types = [], {}
    for name, (f, sheet, keys) in cfg.FUT_SERIES.items():
        s, types[name] = _read_eia(files[f], sheet, keys)
        s.columns = [f"{name}{k}" for k in range(1, len(keys) + 1)]
        parts.append(s)
    px = pd.concat(parts, axis=1).sort_index().loc[start:end]
    missing = px.isna().any(axis=1)
    nonpos = ~missing & (px <= 0).any(axis=1)
    px = px[~missing & ~nonpos]
    raw = np.log(px)
    rolls = pd.DataFrame({c: calendar_rolls(raw.index, cfg.FUT_ROLL_RULE[c]) for c in cfg.FUT_SERIES},
                         index=raw.index)
    rolls_data = pd.DataFrame({c: futures_rolls(raw[[f"{c}{k}" for k in range(1, 5)]].values)
                               for c in cfg.FUT_SERIES}, index=raw.index)
    adj = raw.copy()
    for c in cfg.FUT_SERIES:
        cols = [f"{c}{k}" for k in range(1, 5)]
        adj[cols] = roll_adjust(raw[cols].values, rolls[c].values)
    out = adj if corrected else raw
    if details:
        return out, dict(raw=raw, corrected=adj, rolls=rolls, rolls_data=rolls_data, missing=int(missing.sum()),
                         nonpositive=int(nonpos.sum()), nonpositive_days=[d.date() for d in nonpos.index[nonpos]],
                         date_types=types)
    return out
