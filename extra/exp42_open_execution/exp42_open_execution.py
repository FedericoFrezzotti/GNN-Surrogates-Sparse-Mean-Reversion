"""exp42 (extra, separate from the thesis): exp34's five configurations with
the execution at the next open. Preregistered in preregistration.md (this
folder), committed alone before the Yahoo data was downloaded.

Timings: (a) the weights decided at the close of d-1 on the close-to-close
return of d (GPZ); (b) the same weights on the close-to-close return of d+1;
(c) the same weights executed at the open of d and held to the open of d+1
(Yahoo Finance opens, auto_adjust=False). Nothing is retrained: the networks'
traded weights are those exp34 saved in results/exp34_weights.npz; the banded
rules (rev20, rev5, OU) are recomputed with exp34's own functions, bands chosen
on 2010-2016 as in exp34.

Everything this script writes stays in extra/exp42_open_execution/ (data/ and
results/); files outside it are only read. It never calls exp34's main,
analyze or Numbers.

    python -I -B extra/exp42_open_execution/exp42_open_execution.py --check     # step 0, no new data
    python -I -B extra/exp42_open_execution/exp42_open_execution.py --download  # step 2: Yahoo data + data check
    python -I -B extra/exp42_open_execution/exp42_open_execution.py --run       # step 3: timing (c), tables, test
"""
import sys
sys.dont_write_bytecode = True                         # no __pycache__ in experiments/, src/ or the root

import pathlib, time, argparse, hashlib, importlib.util, math, datetime

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd


def _load_exp34():
    """experiments/exp34_cost_aware.py executed by its path, as exp34's _load does (no copy of its functions)."""
    path = ROOT / "experiments" / "exp34_cost_aware.py"
    spec = importlib.util.spec_from_file_location("exp34_cost_aware", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP34 = _load_exp34()
EXP33 = EXP34.EXP33
EXP32 = EXP34.EXP32
cfg = EXP34.cfg

DATA_DIR = HERE / "data"
RES_DIR = HERE / "results"
YAHOO_PARQUET = DATA_DIR / "yahoo_ohlc_2026-11-15.parquet"
YAHOO_XLSX = DATA_DIR / "yahoo_ohlc_2026-11-15.xlsx"
FIELDS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
YAHOO_START, YAHOO_END_INCL = "2005-01-01", "2025-11-21"
CHECK_FROM, CHECK_TO = "2016-12-01", "2025-11-20"     # window of the close-to-close check
TOL, MIN_SHARE = 1e-3, 0.98                           # a stock is accepted if >= 98% of the days are within 0.001
MAX_REJECTED, MAX_BAD_OPEN_SHARE = 17, 0.005          # stop rule: > 17 stocks (5%) or > 0.5% of the stock-days
BLOCK, PAUSE = 50, 5.0                                # tickers per Yahoo request, seconds between requests

NETS = ("cnncost", "cnn")
TIM = ("paper", "delay", "open")                     # (a), (b), (c)
TIM_LABEL = {"paper": "a", "delay": "b", "open": "c"}
SEEDS = cfg.REPL_SEEDS
BP = cfg.COST_RULE_BP                                 # 2 bp per side


class Log:
    """print and append to results/log.txt (accepts exp33's flush=True)."""
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a, flush=True, **k):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")


def md5(path):
    """md5 of a file."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- tickers
def bloomberg_tickers(names):
    """Bloomberg ticker (row 3 of the workbook's sheet) of each panel column (company name, row 4, as pandas read
    it with header=3 in exp00) and the Yahoo ticker: exchange suffix dropped, "/" -> "-"."""
    head = pd.read_excel(cfg.PRICES_XLSX, sheet_name=cfg.UNIVERSE, header=None, nrows=4)
    cols = pd.read_excel(cfg.PRICES_XLSX, sheet_name=cfg.UNIVERSE, header=3, nrows=0).columns
    tick = head.iloc[2].tolist()
    assert len(cols) == len(tick)
    by_name = {c: t for c, t in zip(list(cols)[1:], tick[1:])}
    bbg = [by_name[n] for n in names]
    assert len(set(bbg)) == len(bbg) and all(isinstance(b, str) and b.endswith(" Equity") for b in bbg)
    yahoo = [b[:-len(" Equity")].rsplit(" ", 1)[0].replace("/", "-") for b in bbg]
    assert len(set(yahoo)) == len(yahoo)
    return bbg, yahoo


# ---------------------------------------------------------------- step 0: timings (a) and (b) rebuilt
def rebuild(log):
    """exp34's data, residuals and inputs; the banded rules with the k chosen on 2010-2016 (analyze's code); the
    networks' traded weights from the npz. Holdings H[(config, seed)] = (weights, decision days) and the series of
    timings (a) and (b) S[(config, seed)]."""
    t0 = time.perf_counter()
    spec = EXP33.Spec()
    dates, X, names, holidays = EXP34.full_data()
    _, R, names_r, _ = EXP32.trading_panel(EXP34.load_prices())
    rf = EXP33.risk_free(dates)
    assert names_r == names and np.array_equal(np.isnan(X), np.isnan(R))
    assert np.array_equal(X[1:], R[1:] - rf[1:, None])
    D, N = X.shape
    T0 = spec.first_test
    test_lo = int(np.flatnonzero(dates >= pd.Timestamp(cfg.COST_TEST_START))[0])
    sel_lo, sel_hi, test_hi = T0 + 1, test_lo - 1, D - 1
    log(f"{N} stocks, {D} days {dates[0].date()} .. {dates[-1].date()} ({holidays} holidays dropped); choices on "
        f"{dates[sel_lo].date()} .. {dates[sel_hi].date()}; test {dates[test_lo].date()} .. {dates[test_hi].date()} "
        f"({test_hi - test_lo + 1} days)")
    Q, B, eps = EXP33.residual_pass(X, spec, log)
    x = EXP33.signal_inputs(eps, spec)
    del eps
    t_res = time.perf_counter() - t0
    log(f"residuals and inputs: {t_res / 60:.1f} min")

    # ---- the banded rules, as in exp34's analyze
    days = np.arange(T0 - 1, D)
    xs = x[T0 - 1:]
    H, S, chosen, band_rows = {}, {}, {}, []
    for k, L in EXP34.RULES.items():
        if L is None:
            w_eps = np.concatenate([EXP33.ou_weights(xs[a:a + 1000]) for a in range(0, len(xs), 1000)])
        else:
            w_eps = EXP34.EXP33B.reversal_weights(xs, L, cfg.RESID_DECILE)
        WR = EXP33.stock_weights(w_eps, Q[days], B[days])
        for kk in cfg.COST_BANDS:
            sel = EXP34.series(EXP34.banded(WR, kk), X, days, sel_lo, sel_hi)["paper"]
            band_rows.append(dict(rule=k, k=kk, sharpe_net_two=EXP33.perf(EXP34.net(sel, BP))["sharpe"],
                                  sharpe_gross=EXP33.perf(sel["gross"])["sharpe"], turnover=float(sel["turnover"].mean())))
        bk = [r for r in band_rows if r["rule"] == k]
        chosen[k] = max(bk, key=lambda r: (r["sharpe_net_two"], -r["k"]))["k"]
        Hk = EXP34.banded(WR, chosen[k])
        H[(k, 0)] = (Hk, days)
        S[(k, 0)] = EXP34.series(Hk, X, days, test_lo, test_hi)
    del x, xs

    # ---- the networks: the traded weights saved by exp34 (cnncost already smoothed with the chosen lambda)
    z = np.load(cfg.RESULTS / "exp34_weights.npz", allow_pickle=True)   # `dates` is a string object array
    ndays = z["days"]
    assert np.array_equal(ndays, np.arange(test_lo - 2, D))
    assert list(z["dates"]) == [str(d.date()) for d in dates[ndays]]
    lam = float(z["cnncost_lambda"])
    # lambda chosen again from the unsmoothed weights (2010-2016, timing a), and the smoothed chain cut at `days`
    hdays = z["hat_days"]
    assert np.array_equal(hdays, np.arange(T0, D))
    W_hat = {s: z[f"cnncost_hat_seed{s + 1}"] for s in range(SEEDS)}
    for l_ in cfg.COST_LAMBDAS:
        per = [EXP33.perf(EXP34.net(EXP34.series(EXP34.smoothed(W_hat[s], l_), X, hdays, sel_lo, sel_hi)["paper"],
                                    BP))["sharpe"] for s in range(SEEDS)]
        band_rows.append(dict(rule="cnncost", k=l_, sharpe_net_two=float(np.mean(per)),
                              **{f"seed{s + 1}": v for s, v in enumerate(per)}))
    lam_rows = [r for r in band_rows if r["rule"] == "cnncost"]
    chosen["cnncost"] = max(lam_rows, key=lambda r: (r["sharpe_net_two"], r["k"]))["k"]
    smooth_gap = 0.0
    for tag in NETS:
        for s in range(SEEDS):
            Hn = z[f"{tag}_seed{s + 1}"]
            if tag == "cnncost":
                smooth_gap = max(smooth_gap, float(np.max(np.abs(EXP34.smoothed(W_hat[s], lam)[ndays - T0] - Hn))))
            H[(tag, s)] = (Hn, ndays)
            S[(tag, s)] = EXP34.series(Hn, X, ndays, test_lo, test_hi)
    del W_hat
    log(f"rebuild done: {(time.perf_counter() - t0) / 60:.1f} min; k and lambda chosen on 2010-2016: {chosen}")
    return dict(dates=dates, X=X, R=R, rf=rf, names=names, D=D, N=N, T0=T0, test_lo=test_lo, test_hi=test_hi,
                H=H, S=S, chosen=chosen, band_rows=band_rows, lam=lam, smooth_gap=smooth_gap, t_res=t_res,
                t_rebuild=time.perf_counter() - t0)


def stat_rows(S, timings):
    """One row per configuration, timing and seed (networks: plus the mean over the seeds of the per-seed
    statistics, as in exp34)."""
    rows = []
    for (c, s), ser in sorted(S.items()):
        seed = str(s + 1) if c in NETS else "-"
        for tm in timings:
            z = ser[tm]
            g, n2, ns = EXP33.perf(z["gross"]), EXP33.perf(EXP34.net(z, BP)), EXP33.perf(EXP34.net(z, BP, 1.0))
            rows.append(dict(config=c, timing=tm, timing_label=TIM_LABEL[tm], seed=seed, sharpe_gross=g["sharpe"],
                             sharpe_net_two=n2["sharpe"], sharpe_net_two_short=ns["sharpe"], mu_gross=g["mu"],
                             sigma_gross=g["sigma"], mu_net_two=n2["mu"], sigma_net_two=n2["sigma"],
                             turnover=float(np.mean(z["turnover"])), short=float(np.mean(z["short"])), days=g["days"]))
    T = pd.DataFrame(rows)
    num = [c for c in T.columns if c not in ("config", "timing", "timing_label", "seed")]
    m = T[T.config.isin(NETS)].groupby(["config", "timing", "timing_label"], as_index=False)[num].mean()
    m["seed"] = "mean"
    return pd.concat([T, m], ignore_index=True)[T.columns]


def stat(T, c, tm, col="sharpe_net_two"):
    """A statistic of the summary: the mean over the seeds for a network, the single row for a rule."""
    r = T[(T.config == c) & (T.timing == tm) & (T.seed == ("mean" if c in NETS else "-"))]
    assert len(r) == 1
    return float(r[col].iloc[0])


def lw_rows(S, tm, best, tag=""):
    """Ledoit-Wolf as in exp34: the CNN with costs (each seed and the mean of the seeds' daily returns) against
    the banded rule `best`, net at 2 bp, timing tm. value = annualised difference of the Sharpe ratios."""
    rule_net = EXP34.net(S[(best, 0)][tm], BP)
    seeds_net = [EXP34.net(S[("cnncost", s)][tm], BP) for s in range(SEEDS)]
    out = []
    for st, r in [*zip(EXP34.SEED_TAGS, seeds_net), ("mean", np.mean(seeds_net, axis=0))]:
        t_ = EXP32.lw_sharpe_test(r, rule_net)
        out.append(dict(part=tag or "lw", timing=tm, item=f"cnncost_{st}_vs_{best}",
                        value=t_["diff"] * math.sqrt(EXP34.YEAR), se=t_["se"] * math.sqrt(EXP34.YEAR), p=t_["p"]))
    return out


def check_exp34(ctx, log):
    """Step 0: (a) and (b) against exp34's saved outputs (daily series, bands, Ledoit-Wolf, summary). Returns the
    check rows and whether everything matched."""
    S, dates, test_lo, test_hi = ctx["S"], ctx["dates"], ctx["test_lo"], ctx["test_hi"]
    rows, ok = [], True
    # daily gross, turnover, short of every configuration, seed and timing
    old = pd.read_parquet(cfg.RESULTS / "exp34_daily.parquet")
    test_dates = dates[test_lo:test_hi + 1]
    gmax = 0.0
    for (c, s), ser in sorted(S.items()):
        seed = str(s + 1) if c in NETS else "-"
        for tm in EXP34.TIMINGS:
            z = ser[tm]
            assert np.array_equal(z["dates_idx"], np.arange(test_lo, test_hi + 1))
            o = old[(old.config == c) & (old.timing == tm) & (old.seed == seed)].sort_values("date")
            assert np.array_equal(pd.DatetimeIndex(o.date).values, test_dates.values), (c, seed, tm)
            for col in ("gross", "turnover", "short"):
                g = float(np.max(np.abs(o[col].to_numpy() - z[col])))
                gmax = max(gmax, g)
                rows.append(dict(part="check_daily", timing=tm, item=f"{c}_{seed}_{col}_max_abs_gap", value=g))
    n_series = len([1 for _ in S]) * len(EXP34.TIMINGS)
    good = gmax < 1e-10
    ok &= good
    log(f"check daily series vs exp34_daily.parquet: {n_series} series x 3 columns, max abs gap {gmax:.2e} "
        f"(< 1e-10: {good})")
    rows.append(dict(part="check", item="daily_max_abs_gap_all", value=gmax, holds=good))
    # bands and lambda
    bands = pd.read_csv(cfg.RESULTS / "exp34_bands.csv")
    mine = pd.DataFrame(ctx["band_rows"])
    # the k (ties: the smaller) and lambda (ties: the larger) that exp34's saved selection table implies
    chosen_old = {r: int(max(bands[bands.rule == r].itertuples(), key=lambda t: (t.sharpe_net_two, -t.k)).k)
                  for r in EXP34.RULES}
    chosen_old["cnncost"] = float(max(bands[bands.rule == "cnncost"].itertuples(),
                                      key=lambda t: (t.sharpe_net_two, t.k)).k)
    same_k = all(float(ctx["chosen"][k]) == float(chosen_old[k]) for k in chosen_old)
    same_lam = ctx["lam"] == chosen_old["cnncost"] == ctx["chosen"]["cnncost"]
    bgap = float(np.nanmax(np.abs(mine.sharpe_net_two.to_numpy() - bands.sharpe_net_two.to_numpy())))
    assert list(mine.rule) == list(bands.rule) and np.allclose(mine.k, bands.k)
    ok &= same_k and same_lam and bgap < 1e-10 and ctx["smooth_gap"] < 1e-12
    log(f"check bands: chosen now {ctx['chosen']}, in exp34_bands.csv {chosen_old}: same {same_k}; lambda in npz "
        f"{ctx['lam']}: same {same_lam}; max gap of the selection Sharpe ratios {bgap:.2e}; smoothed chain vs npz "
        f"{ctx['smooth_gap']:.1e}")
    rows += [dict(part="check", item="bands_same_k", value=float(same_k), holds=same_k),
             dict(part="check", item="lambda_same", value=ctx["lam"], holds=same_lam),
             dict(part="check", item="bands_selection_sharpe_max_gap", value=bgap, holds=bgap < 1e-10),
             dict(part="check", item="smoothed_chain_vs_npz_max_gap", value=ctx["smooth_gap"],
                  holds=ctx["smooth_gap"] < 1e-12)]
    # summary statistics of (a) and (b) against exp34_summary.csv (net 2 bp, gross, 2 bp + short)
    T = stat_rows(S, EXP34.TIMINGS)
    summ = pd.read_csv(cfg.RESULTS / "exp34_summary.csv", dtype={"seed": str, "cost_bp": str})
    sgap = 0.0
    for _, r in T.iterrows():
        for col, cb in (("sharpe_gross", "0.0"), ("sharpe_net_two", "2.0"), ("sharpe_net_two_short", "2+short")):
            o = summ[(summ.config == r.config) & (summ.timing == r.timing) & (summ.seed == r.seed) & (summ.cost_bp == cb)]
            assert len(o) == 1, (r.config, r.timing, r.seed, cb)
            sgap = max(sgap, abs(float(o.sharpe.iloc[0]) - r[col]))
    ok &= sgap < 1e-10
    log(f"check Sharpe ratios of (a), (b) vs exp34_summary.csv (gross, net 2 bp, 2 bp + short): max gap {sgap:.2e}")
    rows.append(dict(part="check", item="summary_sharpe_max_gap", value=sgap, holds=sgap < 1e-10))
    # Ledoit-Wolf of exp34: best banded rule on the test period (net 2 bp, timing a)
    best = max(EXP34.RULES, key=lambda k: stat(T, k, "paper"))
    lw = lw_rows(S, "paper", best, "lw_exp34_rebuilt")
    old_r = pd.read_csv(cfg.RESULTS / "exp34_rules.csv")
    lgap = 0.0
    for r in lw:
        o = old_r[(old_r.part == "lw") & (old_r.item == r["item"])]
        assert len(o) == 1, r["item"]
        lgap = max(lgap, abs(float(o.value.iloc[0]) - r["value"]), abs(float(o.p.iloc[0]) - r["p"]))
        log(f"  LW {r['item']}: {r['value']:+.4f} p {r['p']:.4f}  (exp34: {float(o.value.iloc[0]):+.4f} p "
            f"{float(o.p.iloc[0]):.4f})")
    ok &= lgap < 1e-10
    log(f"check Ledoit-Wolf vs exp34_rules.csv: best rule {best}, max gap of value and p {lgap:.2e}")
    rows += lw
    rows.append(dict(part="check", item="lw_max_gap", value=lgap, holds=lgap < 1e-10))
    # sum of the stock weights (how much the risk-free term weighs: portfolio excess = sum_i H_i (r_i - rf))
    for (c, s), (Hc, dc) in sorted(ctx["H"].items()):
        if s == 0:
            j = (dc >= test_lo - 1) & (dc <= test_hi - 1)
            log(f"  {c:<8} mean sum_i H_i on the test decisions {Hc[j].sum(1).mean():+.3f}, mean |sum| "
                f"{np.abs(Hc[j].sum(1)).mean():.3f}")
    return rows, bool(ok), T


# ---------------------------------------------------------------- step 2: Yahoo data
def download(names, log):
    """Daily OHLC + Adj Close + Volume from Yahoo (auto_adjust=False), blocks of 50 tickers with a pause; one
    retry for the tickers that return nothing. Long table: date, bbg, yahoo, the six fields."""
    import yfinance as yf
    bbg, yahoo = bloomberg_tickers(names)
    to_bbg = dict(zip(yahoo, bbg))
    log(f"yfinance {yf.__version__}: {len(yahoo)} tickers, {YAHOO_START} .. {YAHOO_END_INCL}, auto_adjust=False")
    end_excl = str((pd.Timestamp(YAHOO_END_INCL) + pd.Timedelta(days=1)).date())

    def fetch(tk):
        df = yf.download(tk, start=YAHOO_START, end=end_excl, auto_adjust=False, actions=False, progress=False,
                         group_by="column", threads=True, multi_level_index=True, timeout=30)
        if df is None or df.empty:
            return pd.DataFrame(columns=["date", "yahoo", *FIELDS])
        idx = pd.DatetimeIndex(df.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        df.index = idx.normalize()
        long = df.stack(level=1, future_stack=True).reset_index()
        long.columns = ["date", "yahoo", *[str(c) for c in long.columns[2:]]]
        return long

    frames = []
    for b in range(0, len(yahoo), BLOCK):
        t = time.perf_counter()
        frames.append(fetch(yahoo[b:b + BLOCK]))
        log(f"  block {b // BLOCK + 1}: {len(yahoo[b:b + BLOCK])} tickers, {time.perf_counter() - t:.0f} s")
        time.sleep(PAUSE)
    Y = pd.concat(frames, ignore_index=True)
    have = set(Y.dropna(subset=["Close"]).yahoo)
    miss = [t for t in yahoo if t not in have]
    if miss:
        log(f"  no data for {len(miss)} tickers, one retry: {miss}")
        time.sleep(PAUSE)
        Y = pd.concat([Y[~Y.yahoo.isin(miss)], fetch(miss)], ignore_index=True)
        have = set(Y.dropna(subset=["Close"]).yahoo)
        miss = [t for t in yahoo if t not in have]
        log(f"  still without data after the retry: {len(miss)} {miss}")
    for f in FIELDS:
        if f not in Y.columns:
            Y[f] = np.nan
    Y = Y.dropna(subset=list(FIELDS), how="all")
    Y["bbg"] = Y.yahoo.map(to_bbg)
    Y = Y[["date", "bbg", "yahoo", *FIELDS]].sort_values(["bbg", "date"]).reset_index(drop=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    Y.to_parquet(YAHOO_PARQUET, index=False)
    log(f"saved {YAHOO_PARQUET.name}: {len(Y)} rows, {Y.yahoo.nunique()} tickers, {Y.date.min().date()} .. "
        f"{Y.date.max().date()}; md5 {md5(YAHOO_PARQUET)}")
    t = time.perf_counter()
    write_xlsx(Y, names, bbg, yahoo)
    log(f"saved {YAHOO_XLSX.name} ({YAHOO_XLSX.stat().st_size / 1e6:.0f} MB, {time.perf_counter() - t:.0f} s); "
        f"md5 {md5(YAHOO_XLSX)}")
    return Y


def write_xlsx(Y, names, bbg, yahoo):
    """One sheet per field, rows = dates, columns = the panel's Bloomberg tickers (the order of the panel), and a
    sheet with Bloomberg ticker, name and Yahoo ticker."""
    import openpyxl
    wb = openpyxl.Workbook(write_only=True)
    for f in FIELDS:
        W = Y.pivot(index="date", columns="bbg", values=f).reindex(columns=bbg).sort_index()
        ws = wb.create_sheet(f)
        ws.append(["date", *bbg])
        vals = W.to_numpy(dtype=float)
        for d, row in zip(W.index, vals):
            ws.append([d.date(), *[None if not np.isfinite(v) else float(v) for v in row]])
    ws = wb.create_sheet("tickers")
    ws.append(["bloomberg", "name", "yahoo"])
    for r in zip(bbg, names, yahoo):
        ws.append(list(r))
    wb.save(YAHOO_XLSX)


def load_yahoo(log):
    """The saved Yahoo table and its md5."""
    Y = pd.read_parquet(YAHOO_PARQUET)
    log(f"Yahoo data {YAHOO_PARQUET.name}: {len(Y)} rows, {Y.yahoo.nunique()} tickers, md5 {md5(YAHOO_PARQUET)}")
    return Y


def panel_dates_and_returns():
    """Panel dates, returns before the risk-free rate, names and the risk-free rate, without the residuals."""
    dates, R, names, _ = EXP32.trading_panel(EXP34.load_prices())
    return dict(dates=dates, R=R, names=names, rf=EXP33.risk_free(dates), D=len(dates), N=len(names),
                test_lo=int(np.flatnonzero(dates >= pd.Timestamp(cfg.COST_TEST_START))[0]), test_hi=len(dates) - 1)


def data_check(ctx, Y, log, write=True):
    """The preregistered check of the stocks (on the closes) and of the opens, before any strategy return:
    a stock is accepted if >= 98% of the panel days 2016-12-01 .. 2025-11-20 have |Yahoo close-to-close -
    Bloomberg R| < 0.001; on the days the opens are needed (test_lo - 1 .. test_hi), a missing, zero or
    non-positive open is replaced by the Yahoo close of the previous panel day. Returns the open-to-open excess
    returns Xo (rows test_lo .. test_hi; a stock not accepted, or a stock-day still without an open, takes the
    close-to-close return of timing (b)), the per-stock table and whether the stop rule is passed."""
    dates, R, names, rf = ctx["dates"], ctx["R"], ctx["names"], ctx["rf"]
    D, N, test_lo, test_hi = ctx["D"], ctx["N"], ctx["test_lo"], ctx["test_hi"]
    bbg, yahoo = bloomberg_tickers(names)
    O = Y.pivot(index="date", columns="bbg", values="Open").reindex(index=dates, columns=bbg).to_numpy(float)
    C = Y.pivot(index="date", columns="bbg", values="Close").reindex(index=dates, columns=bbg).to_numpy(float)
    n_yahoo_extra = len(set(Y.date) - set(dates))
    # close-to-close on the panel days (previous panel day), against Bloomberg's R
    rc = np.full((D, N), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        rc[1:] = C[1:] / C[:-1] - 1
    win = (dates >= pd.Timestamp(CHECK_FROM)) & (dates <= pd.Timestamp(CHECK_TO))
    within = np.abs(rc - R) < TOL                          # NaN (a missing Yahoo day) counts as outside
    share = within[win].mean(0)
    accepted = share >= MIN_SHARE
    present = np.isfinite(C[win]).any(0)
    # opens on the days they are needed: d = test_lo - 1 .. test_hi
    need = np.arange(test_lo - 1, test_hi + 1)
    bad = ~(np.isfinite(O) & (O > 0))
    Cprev = np.full((D, N), np.nan)
    Cprev[1:] = C[:-1]
    repl = bad & np.isfinite(Cprev) & (Cprev > 0)
    O_use = np.where(repl, Cprev, O)
    O_use[bad & ~repl] = np.nan
    bad_need = bad[need]
    n_bad = int(bad_need[:, accepted].sum())
    n_cells = int(accepted.sum()) * len(need)
    bad_share = n_bad / n_cells if n_cells else np.nan
    # open-to-open excess return dated d+1: O[d+1] / O[d] - 1 - rf[d+1] (per stock, as exp34's X = R - rf)
    Xo = np.full((D, N), np.nan)
    X = R - rf[:, None]
    rows_c = np.arange(test_lo, test_hi + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Xo[rows_c] = O_use[rows_c] / O_use[rows_c - 1] - 1 - rf[rows_c, None]
    fall = ~np.isfinite(Xo[rows_c]) & accepted[None, :]
    Xo[rows_c] = np.where(np.isfinite(Xo[rows_c]) & accepted[None, :], Xo[rows_c], X[rows_c])
    assert np.isfinite(Xo[rows_c]).all()
    n_fall = int(fall.sum())
    n_rej = int((~accepted).sum())
    stop = n_rej > MAX_REJECTED or bad_share > MAX_BAD_OPEN_SHARE
    tab = pd.DataFrame(dict(bloomberg=bbg, name=names, yahoo=yahoo, days=int(win.sum()),
                            yahoo_days=np.isfinite(C[win]).sum(0), share_within=share, accepted=accepted,
                            opens_replaced=bad_need.sum(0), opens_replaced_and_no_close=(bad & ~repl)[need].sum(0),
                            returns_from_b=np.where(accepted, fall.sum(0), len(rows_c))))
    # diagnostics by year, accepted stocks, valid opens: |O_d / C_{d-1} - 1| and O_d == C_{d-1}
    yrows = []
    dyear = dates.year.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = O / Cprev - 1
    for yr in range(2016, 2026):
        m = win & (dyear == yr)
        J = jump[m][:, accepted]
        ok_ = np.isfinite(J) & ~bad[m][:, accepted]
        eq = (O[m][:, accepted] == Cprev[m][:, accepted]) & ok_
        yrows.append(dict(year=yr, days=int(m.sum()), stock_days=int(ok_.sum()),
                          median_abs_overnight=float(np.median(np.abs(J[ok_]))) if ok_.any() else np.nan,
                          share_open_eq_prev_close=float(eq.sum() / ok_.sum()) if ok_.any() else np.nan,
                          share_abs_overnight_gt_20pct=float((np.abs(J[ok_]) > 0.2).sum() / ok_.sum()) if ok_.any() else np.nan,
                          opens_bad=int(bad[m][:, accepted].sum())))
    yt = pd.DataFrame(yrows)
    if write:
        RES_DIR.mkdir(parents=True, exist_ok=True)
        tab.to_csv(RES_DIR / "data_check.csv", index=False)
        yt.to_csv(RES_DIR / "data_check_years.csv", index=False)
    log(f"data check: Yahoo days not in the panel {n_yahoo_extra}; window {CHECK_FROM} .. {CHECK_TO}, "
        f"{int(win.sum())} panel days")
    log(f"  stocks with Yahoo data {int(present.sum())} / {N}; accepted {int(accepted.sum())}, not accepted {n_rej} "
        f"(limit {MAX_REJECTED}); min share within 0.001 among accepted "
        f"{share[accepted].min() if accepted.any() else np.nan:.4f}")
    for _, r in tab[~tab.accepted].iterrows():
        log(f"    not accepted: {r.bloomberg} ({r['name']}) -> {r.yahoo}: share {r.share_within:.3f}, "
            f"Yahoo days {r.yahoo_days}")
    log(f"  opens needed {len(need)} days x {int(accepted.sum())} accepted stocks = {n_cells} stock-days; missing, "
        f"zero or non-positive {n_bad} ({100 * bad_share:.3f}%, limit 0.5%), of which without a previous close "
        f"{int((bad & ~repl)[need][:, accepted].sum())}; stock-days of (c) on the (b) return for lack of an open "
        f"{n_fall}")
    log("  by year (accepted stocks): " + "; ".join(
        f"{int(r.year)}: median |overnight| {100 * r.median_abs_overnight:.2f}%, open = previous close "
        f"{100 * r.share_open_eq_prev_close:.2f}%, |overnight| > 20% {100 * r.share_abs_overnight_gt_20pct:.3f}%"
        for r in yt.itertuples()))
    log(f"  stop rule: {'STOP' if stop else 'passed'}")
    return dict(Xo=Xo, table=tab, years=yt, accepted=accepted, n_rej=n_rej, n_bad=n_bad, bad_share=bad_share,
                n_fall=n_fall, stop=stop)


# ---------------------------------------------------------------- step 3: timing (c)
def results(ctx, dc, chk_rows, log):
    """Series (c) of every configuration and seed, the summary, the main test, the predictions and the outputs."""
    S, H, dates, test_lo, test_hi = ctx["S"], ctx["H"], ctx["dates"], ctx["test_lo"], ctx["test_hi"]
    Xo = dc["Xo"]
    daily = []
    test_dates = dates[test_lo:test_hi + 1]
    for key, (Hk, dk) in sorted(H.items()):
        # timing (c): exp34's series with the open-to-open returns in place of X, lag 1 (the j of timing b)
        c_ = EXP34.series(Hk, Xo, dk, test_lo, test_hi)["delay"]
        b_ = S[key]["delay"]
        assert np.array_equal(c_["dates_idx"], b_["dates_idx"]) and np.array_equal(c_["turnover"], b_["turnover"]) \
            and np.array_equal(c_["short"], b_["short"]) and np.array_equal(c_["dates_idx"], np.arange(test_lo, test_hi + 1))
        S[key]["open"] = c_
        c, s = key
        daily.append(pd.DataFrame(dict(date=test_dates, config=c, timing="open", seed=str(s + 1) if c in NETS else "-",
                                       gross=c_["gross"], turnover=c_["turnover"], short=c_["short"])))
    T = stat_rows(S, TIM)
    # main test: the CNN with costs (mean of the seeds) against the best banded rule in (c), net 2 bp
    best_c = max(EXP34.RULES, key=lambda k: stat(T, k, "open"))
    main = lw_rows(S, "open", best_c, "main")
    m = [r for r in main if r["item"].startswith("cnncost_mean")][0]
    tests = [dict(r, part="main" if r is m else "main_per_seed_descriptive") for r in main]
    # descriptive: the same test in (a) and (b), and against rev20 if it is not the best in (c)
    for tm in ("paper", "delay"):
        best_t = max(EXP34.RULES, key=lambda k: stat(T, k, tm))
        tests += [dict(r, part="descriptive") for r in lw_rows(S, tm, best_t)]
    if best_c != "rev20":
        tests += [dict(r, part="descriptive") for r in lw_rows(S, "open", "rev20")]
    # predictions
    preds = []
    for c in EXP34.CONFIGS:
        a, b, o = stat(T, c, "paper"), stat(T, c, "delay"), stat(T, c, "open")
        preds.append(dict(part="prediction", item=f"{c}_open_between_b_and_a", value=o,
                          holds=bool(min(a, b) <= o <= max(a, b)), detail=f"a {a:+.4f}, b {b:+.4f}"))
    cc, r20 = stat(T, "cnncost", "open"), stat(T, "rev20", "open")
    preds += [dict(part="prediction", item="cnncost_open_0.39_0.47", value=cc, holds=bool(0.39 <= cc <= 0.47)),
              dict(part="prediction", item="rev20_open_0.04_0.29", value=r20, holds=bool(0.04 <= r20 <= 0.29)),
              dict(part="prediction", item="main_test_p_gt_0.05", value=m["p"], holds=bool(m["p"] > 0.05))]
    data_rows = [dict(part="data", item="stocks_not_accepted", value=dc["n_rej"]),
                 dict(part="data", item="opens_replaced_stock_days", value=dc["n_bad"]),
                 dict(part="data", item="opens_replaced_share", value=dc["bad_share"]),
                 dict(part="data", item="stock_days_on_b_return_no_open", value=dc["n_fall"])]
    out = pd.DataFrame(tests + preds + data_rows + chk_rows)
    out["timing_label"] = out.timing.map(TIM_LABEL) if "timing" in out else np.nan
    RES_DIR.mkdir(parents=True, exist_ok=True)
    T.to_csv(RES_DIR / "summary.csv", index=False)
    out.to_csv(RES_DIR / "tests.csv", index=False)
    pd.concat(daily, ignore_index=True).to_parquet(RES_DIR / "daily.parquet", index=False)

    log("\nnet Sharpe at 2 bp per side, test 2017-2025 (networks: mean of the 3 seeds)")
    log(f"  {'config':<8} {'(a)':>7} {'(b)':>7} {'(c)':>7}   gross (a)/(b)/(c)          2bp+short (c)  turnover")
    for c in EXP34.CONFIGS:
        log(f"  {c:<8} " + " ".join(f"{stat(T, c, tm):+7.3f}" for tm in TIM) + "   "
            + " / ".join(f"{stat(T, c, tm, 'sharpe_gross'):+.3f}" for tm in TIM)
            + f"   {stat(T, c, 'open', 'sharpe_net_two_short'):+.3f}   {stat(T, c, 'open', 'turnover'):.3f}")
    for s in range(SEEDS):
        r = T[(T.config == "cnncost") & (T.seed == str(s + 1))].set_index("timing").sharpe_net_two
        log(f"  cnncost seed {s + 1}: " + " ".join(f"({TIM_LABEL[tm]}) {r[tm]:+.3f}" for tm in TIM))
    log(f"main test (Ledoit-Wolf, net 2 bp, timing c): best banded rule in (c) {best_c}; "
        + "; ".join(f"{r['item']} {r['value']:+.3f} p {r['p']:.3f}" for r in main))
    for r in tests:
        if r["part"] == "descriptive":
            log(f"  descriptive LW ({TIM_LABEL[r['timing']]}) {r['item']}: {r['value']:+.3f} p {r['p']:.3f}")
    for p in preds:
        log(f"  prediction {p['item']}: {p['value']:+.4f} -> {p['holds']}" + (f" ({p['detail']})" if "detail" in p else ""))
    return T, out


# ---------------------------------------------------------------- entry points
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="step 0: (a) and (b) rebuilt and checked, no new data")
    g.add_argument("--download", action="store_true", help="step 2: Yahoo data, saved, and the data check")
    g.add_argument("--run", action="store_true", help="step 3: everything from the saved data")
    a = ap.parse_args()
    log = Log(RES_DIR / "log.txt")
    mode = "check" if a.check else "download" if a.download else "run"
    t0 = time.perf_counter()
    log(f"\n==== exp42 --{mode}, {datetime.datetime.now().isoformat(timespec='seconds')}; numpy {np.__version__}, "
        f"pandas {pd.__version__}")
    if a.download:
        pc = panel_dates_and_returns()
        Y = download(pc["names"], log)
        dc = data_check(pc, Y, log)
        log(f"==== end --download: {(time.perf_counter() - t0) / 60:.1f} min")
        sys.exit(2 if dc["stop"] else 0)
    ctx = rebuild(log)
    chk_rows, ok, _ = check_exp34(ctx, log)
    log(f"step 0 checks: {'all passed' if ok else 'FAILED'}; rebuild {ctx['t_rebuild'] / 60:.1f} min, total "
        f"{(time.perf_counter() - t0) / 60:.1f} min")
    if not ok:
        sys.exit(1)
    if a.check:
        return
    Y = load_yahoo(log)
    dc = data_check(ctx, Y, log)
    if dc["stop"]:
        log("stop rule triggered: no strategy return of timing (c) computed")
        sys.exit(2)
    results(ctx, dc, chk_rows, log)
    log(f"==== end --run: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
