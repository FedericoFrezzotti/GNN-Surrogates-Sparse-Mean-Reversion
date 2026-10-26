"""Loading and preparing the price panel."""
import pickle
import numpy as np
import pandas as pd
import config as cfg


# Run once (exp00): every later load reads the pickle, much faster than the workbook.
def xlsx_to_pickle(xlsx_path=None, out_path=None):
    """Read the professor's workbook (one sheet per index) into a dict of
    DataFrames and cache it. Header sits on row 4; the index column is 'date'."""
    xlsx_path = xlsx_path or cfg.PRICES_XLSX
    out_path = out_path or cfg.PRICES_PKL
    sheets = pd.read_excel(xlsx_path, sheet_name=None, header=3)
    # First column renamed 'date' and used as the index; any non-numeric cell becomes NaN.
    out = {}
    for name, df in sheets.items():
        df = df.rename(columns={df.columns[0]: "date"})
        df["date"] = pd.to_datetime(df["date"])
        out[name] = df.set_index("date").apply(pd.to_numeric, errors="coerce")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        pickle.dump(out, fh)
    return out


# The equity panel of the experiments: (days, assets), log prices by default.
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
    # Complete series only: no gap anywhere, no stale stretch of STALE_RUN zero returns or more.
    if complete_only:
        px = px.dropna(axis=1)
        px = px.loc[:, flat_runs(px).run < cfg.STALE_RUN]
    if log:
        px = px.loc[:, (px > 0).all(axis=0)]   # keep only strictly positive series
    return np.log(px) if log else px


# One random experiment: N_ASSETS assets, T_IN days in sample followed by T_OUT out of sample.
def draw_window(prices, rng, n_assets=None, t_in=None, t_out=None):
    """Sample a random set of assets and a random contiguous window.
    Returns (in-sample array, out-of-sample array, column names, start date)."""
    n_assets = n_assets or cfg.N_ASSETS
    t_in = t_in or cfg.T_IN
    t_out = t_out or cfg.T_OUT
    # The draw order (assets, then start) is what lets later experiments replay exp01's windows.
    cols = rng.choice(prices.columns, n_assets, replace=False)
    # First row uniform over the starts that leave t_in + t_out rows in the panel (upper end exclusive).
    start = int(rng.integers(0, len(prices) - t_in - t_out))
    block = prices[cols].iloc[start:start + t_in + t_out].values
    return block[:t_in], block[t_in:], list(cols), prices.index[start]


# Stale-price detector, used by load_prices and by the data checks.
def flat_runs(px):
    """Longest stretch of unchanged prices in each column of a price or
    log-price panel (DataFrame). Returns a DataFrame indexed by column:
    run = consecutive zero returns, start / end = first and last day at that
    price (NaT when run is 0). NaN returns are not zero returns."""
    z = (np.diff(px.values, axis=0) == 0)
    rows = []
    for j in range(z.shape[1]):
        # +1 / -1 steps of the zero-return indicator mark the start and the end of each flat stretch.
        edges = np.diff(np.concatenate([[0], z[:, j].astype(int), [0]]))
        a, b = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        if len(a) == 0:
            rows.append((0, pd.NaT, pd.NaT))
            continue
        k = int(np.argmax(b - a))
        rows.append((int(b[k] - a[k]), px.index[a[k]], px.index[b[k]]))
    return pd.DataFrame(rows, index=px.columns, columns=["run", "start", "end"])


# Yields in levels (no log): a basket of yields is a spread in percent, traded in DV01 (rates.py).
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
    # Holidays dropped first, so that they do not make a whole series look incomplete.
    df = df.loc[:, df.notna().all(axis=0)]
    return df.dropna(axis=0, how="any")


# The zip holds one CSV, read as is.
def _read_ecb(path):
    """The ECB history: euro reference rates (units of X per euro), one column
    per currency, 'N/A' = missing, the empty trailing column dropped."""
    import zipfile, io
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0]).decode("utf-8")
    df = pd.read_csv(io.StringIO(raw), na_values=["N/A"], parse_dates=["Date"]).set_index("Date").sort_index()
    return df.loc[:, ~df.columns.str.startswith("Unnamed")].apply(pd.to_numeric, errors="coerce")


# The FX universe: currencies in dollars, so the euro is an asset like the others.
def load_ecb_fx(path=None, start=None, end=None, details=False):
    """Log prices of currencies with the US dollar as numeraire, from the ECB
    reference rates: P_X = EURUSD / EURX dollars per unit of X, P_EUR = EURUSD.

    Currencies kept: a rate on at least FX_MIN_COVERAGE of the days in
    [start, end]; then out the ones in FX_EXCLUDE and any one fixed to the euro
    (its most frequent EURX value on FX_FIXED_SHARE of the days or more). Days:
    those where every kept currency has a rate. Assets: EUR and the kept
    currencies except USD. details=True also returns a dict with the rates
    (EURX) on the same days, the kept and the excluded currencies with the reason.
    """
    path, start = path or cfg.FX_ZIP, start or cfg.FX_START
    df = _read_ecb(path).loc[start:end]
    cover = df.notna().mean()
    kept, excluded = [], {}
    # Each currency kept or excluded, with the reason written down for the report.
    for c in df.columns:
        s = df[c].dropna()
        modal = float(s.value_counts().iloc[0] / len(s)) if len(s) else 0.0
        why = []
        if cover[c] < cfg.FX_MIN_COVERAGE:
            why.append(f"coverage {100 * cover[c]:.1f}% < {100 * cfg.FX_MIN_COVERAGE:.0f}%")
        if c in cfg.FX_EXCLUDE:
            why.append(cfg.FX_EXCLUDE[c])
        if modal >= cfg.FX_FIXED_SHARE:
            why.append(f"fixed to the euro (one value on {100 * modal:.0f}% of its days)")
        if why:
            excluded[c] = "; ".join(why)
        else:
            kept.append(c)
    # Days: only those on which every kept currency has a rate.
    rates = df[kept].dropna(how="any")
    # Dollar numeraire: log P_X = log EURUSD - log EURX (dollars per unit of X).
    eurusd = np.log(rates["USD"])
    logp = pd.DataFrame({"EUR": eurusd, **{c: eurusd - np.log(rates[c]) for c in kept if c != "USD"}})
    if details:
        return logp, dict(rates=rates, kept=kept, excluded=excluded, days_dropped=int(len(df) - len(rates)))
    return logp


# Run after any change to load_ecb_fx.
def ecb_fx_self_test(path=None):
    """Checks on load_ecb_fx: log P_DKK - log P_EUR = -log EURDKK, the euro is
    log EURUSD, no missing value, increasing dates, USD and HKD not among the
    assets, every kept currency above the coverage threshold. Returns the
    numbers and a pass flag per check."""
    logp, d = load_ecb_fx(path, details=True)
    r = d["rates"]
    out = {"dkk_identity_max": float(np.max(np.abs(logp["DKK"] - logp["EUR"] + np.log(r["DKK"]))))}
    out["dkk_identity_ok"] = out["dkk_identity_max"] < 1e-12
    out["eur_ok"] = bool(np.array_equal(logp["EUR"].values, np.log(r["USD"]).values))
    out["complete_ok"] = bool(logp.notna().all().all() and logp.index.is_monotonic_increasing)
    out["assets_ok"] = "USD" not in logp and "HKD" not in logp and "EUR" in logp
    out["coverage_ok"] = bool(all(c in d["kept"] for c in logp if c != "EUR"))
    return out


# The dual-class pairs (exp28, exp29), aligned to the panel's calendar.
def load_dual_class(days, column="Adj Close"):
    """Prices of both classes of the dual-class pairs (DUAL_PAIRS), from the
    Yahoo CSVs in DUAL_DIR, on the given days (the panel's). On the days the US
    market was closed (holidays: absent from Yahoo, where the panel repeats the
    previous price) the last Yahoo price is repeated; a day missing from Yahoo
    while the market was open stays NaN. Before a pair's first day, NaN.
    Returns (prices DataFrame, dict ticker -> number of days repeated)."""
    days = pd.DatetimeIndex(days)
    out, repeated = {}, {}
    for pair, (a, b, first) in cfg.DUAL_PAIRS.items():
        for t in (a, b):
            d = pd.read_csv(cfg.DUAL_DIR / f"{t}.csv", index_col=0, parse_dates=True)[column]
            for day, factor in cfg.DUAL_FIXES.get(t, ()):   # a spurious split factor undone
                d[d.index < pd.Timestamp(day)] *= factor
            x = d.reindex(days)                             # a row with no price stays NaN
            # A panel day absent from Yahoo after its first price = market closed: the last price repeated.
            closed = ~days.isin(d.index) & (days > d.index[0])
            x[closed] = d.dropna().reindex(days, method="ffill")[closed]
            # Before `first` (both classes trading) the pair does not exist: NaN.
            if first is not None:
                x[days < pd.Timestamp(first)] = np.nan
            out[t], repeated[t] = x, int(closed.sum())
    return pd.DataFrame(out, index=days), repeated


# Layout of the EIA spot and futures workbooks.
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
    # Columns found by their source key in row 2, not by position.
    out = data.iloc[:, [head.index(k) for k in keys]].apply(pd.to_numeric, errors="coerce")
    out.index = pd.DatetimeIndex(pd.to_datetime(dates))
    return out, types


# Contract 1 is always the nearest to expiry: on a roll day it becomes the next contract.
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
    # The last month is skipped: possibly incomplete, so its last trading day is unknown.
    for per in months.unique()[:-1]:
        m = days[months == per]
        # cl: before[-k] is the k-th data day before the 25th; ng: m[-3], 3 data days before the next month.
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
        # Roll day = the first data day after the last trading day.
        i = days.searchsorted(last, side="right")
        if i < len(days):
            roll[i] = True
    return roll


# Data-driven alternative to calendar_rolls, not used for the results (see the docstring).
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


# Removes the jump between contracts on the roll days: the series measure returns, not rolls.
def roll_adjust(L, roll):
    """Continuous log prices of contracts 1-4: on normal days the log return of
    contract k is log c_k,t - log c_k,t-1; on a roll day log c_k,t -
    log c_k+1,t-1 for k = 1, 2, 3, and for k = 4 its own return (contract 5 is
    not in the data: an approximation). Starts from the observed first day."""
    L = np.asarray(L, float)
    r = np.diff(L, axis=0)
    on = roll[1:]
    # On a roll day contract k today continues contract k + 1 of yesterday.
    r[on, :3] = L[1:, :3][on] - L[:-1, 1:4][on]
    return L[0] + np.vstack([np.zeros((1, L.shape[1])), np.cumsum(r, axis=0)])


# The energy universe of exp23: 4 commodities x contracts 1-4.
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
    # Only days with every series present and positive: the model works on logs.
    missing = px.isna().any(axis=1)
    nonpos = ~missing & (px <= 0).any(axis=1)
    px = px[~missing & ~nonpos]
    raw = np.log(px)
    rolls = pd.DataFrame({c: calendar_rolls(raw.index, cfg.FUT_ROLL_RULE[c]) for c in cfg.FUT_SERIES},
                         index=raw.index)
    rolls_data = pd.DataFrame({c: futures_rolls(raw[[f"{c}{k}" for k in range(1, 5)]].values)
                               for c in cfg.FUT_SERIES}, index=raw.index)
    # Roll-adjusted log prices, commodity by commodity, on the NYMEX calendar.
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
