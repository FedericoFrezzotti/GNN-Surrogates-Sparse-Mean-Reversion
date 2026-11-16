"""exp43 (extra, separate from the thesis): exp33's replication of Guijarro-
Ordonez, Pelger and Zanotti on 2010-2016 with the execution at the next open.
Preregistered in preregistration.md (this folder), committed alone before the
training. Follows exp42 (extra/exp42_open_execution/): the same timing (c) and
the same Yahoo data, read only and cut at 2016-12-31 when loaded.

Timings: (a) the weights decided at the close of d-1 on the close-to-close
return of d (the paper); (b) the same weights on the return of d+1; (c) the same
weights executed at the open of d and held to the open of d+1. exp33 did not
save the networks' weights: the CNN+Transformer (3 seeds) is retrained exactly
as in exp33 (same Spec, seeds, workers, threads, float32 arrays, deterministic
algorithms). OU and the residual reversals over 5 and 20 days are recomputed
with exp33's and exp33b's functions. Nothing after 2016-12-31 enters any
computation.

Everything this script writes stays in extra/exp43_open_execution_replication/
(results/); files outside it are only read. It never calls exp33's or exp33b's
main or Numbers.

    python -I -B extra/exp43_open_execution_replication/exp43_open_execution_replication.py --check  # step 0
    python -I -B extra/exp43_open_execution_replication/exp43_open_execution_replication.py --run    # step 2
"""
import sys
sys.dont_write_bytecode = True                         # no __pycache__ in experiments/, src/ or the root

import pathlib, time, argparse, hashlib, importlib.util, math, datetime, io, contextlib, re, tempfile, shutil

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import multiprocessing as mp
import numpy as np
import pandas as pd
import torch


def _load(name):
    """experiments/<name>.py executed by its path, as exp33's _load does. It is also registered in sys.modules
    under its own name, so that the spawned workers of EXP33.trial can unpickle exp33's worker functions (this
    script runs again as __mp_main__ in every worker, so the registration happens there too)."""
    path = ROOT / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


EXP33 = _load("exp33_gpz_replication")       # data, residuals, inputs, OU, stock weights, network, trial, perf
EXP33B = _load("exp33b_addendum")            # reversal_weights, rule_returns
EXP32 = EXP33.EXP32                          # trading_panel, lw_sharpe_test
cfg = EXP33.cfg

RES_DIR = HERE / "results"
YAHOO_PARQUET = ROOT / "extra" / "exp42_open_execution" / "data" / "yahoo_ohlc_2026-11-15.parquet"
YAHOO_MD5 = "6c8fe42cad550ba3f37ab147eb415fa7"
CHECK_FROM, CHECK_TO = "2010-01-01", "2016-12-30"     # window of the close-to-close check
# accepted if >= 98% of the days are within TOL. exp42's 0.001 rejected 38 stocks on 2010-2016 (step 0, before any
# strategy return): one-day differences of a few cents in the Nasdaq closes of 2010-2013 that reverse the next day.
# Preregistered: 0.002 (13 rejected); exp42's 0.001 kept only for the descriptive (c) of TIM_SENS.
TOL, MIN_SHARE = 2e-3, 0.98
TOL_SENS = 1e-3
MAX_REJECTED, MAX_BAD_OPEN_SHARE = 17, 0.005          # stop rule: > 17 stocks (5%) or > 0.5% of the stock-days
MAX_HOURS = 4.0                                       # above this training estimate: stop and ask
RULES = EXP33B.RULES                                  # {"rev5": 5, "rev20": 20}
CONFIGS = ("cnn", "ou", *RULES)
TIM = ("paper", "delay", "open")                     # (a), (b), (c)
TIM_SENS = "open_tol0.001"                           # (c) with the stocks accepted at 0.001 (descriptive, no test)
TIM_LABEL = {"paper": "a", "delay": "b", "open": "c", TIM_SENS: "c_tol0.001"}
SEEDS = cfg.REPL_SEEDS
SEED_TAGS = EXP33.SEED_TAGS
YEAR = EXP33.YEAR
BP = 2.0                                              # descriptive net: 2 bp per side on the daily turnover


class Log:
    """print and append to results/log.txt (accepts exp33's flush=True)."""
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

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


def keep_awake():
    """Windows: keep the system out of sleep while this process runs (reset by the system when it exits; no
    setting is changed)."""
    if sys.platform == "win32":
        import ctypes
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001))
    return False


# ---------------------------------------------------------------- tickers (as exp42)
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
    return bbg, yahoo


# ---------------------------------------------------------------- step 0: data, residuals, rules
def rebuild(log):
    """exp33's stage-1 data (cut at 2016-12-31), residuals and inputs; OU and the two reversals on the decision
    days of exp33b (T0 - 1 .. D - 1), with exp33b's rule_returns (returns on T0 + 1 .. D - 1)."""
    t0 = time.perf_counter()
    spec = EXP33.Spec()
    dates, X, names, holidays = EXP33.stage1_data()
    end = pd.Timestamp(cfg.REPL_END)
    assert dates.max() <= end
    # Bloomberg's returns before the risk-free rate, from the same cut panel (for the check of the Yahoo closes)
    _, R, names_r, _ = EXP32.trading_panel(EXP33.load_prices().loc[:end])
    rf = EXP33.risk_free(dates)
    assert names_r == names and np.array_equal(X[1:], R[1:] - rf[1:, None])
    D, N = X.shape
    T0 = spec.first_test
    days = np.arange(T0 - 1, D)                            # decisions; returns on T0 + 1 .. D - 1
    log(f"{N} stocks, {D} days {dates[0].date()} .. {dates[-1].date()} ({holidays} holidays dropped); decisions "
        f"{dates[T0 - 1].date()} .. {dates[D - 1].date()}, returns {dates[T0 + 1].date()} .. {dates[D - 1].date()} "
        f"({D - 1 - T0} days)")
    Q, B, eps = EXP33.residual_pass(X, spec, log)
    x = EXP33.signal_inputs(eps, spec)
    log(f"residuals and inputs: {(time.perf_counter() - t0) / 60:.1f} min")
    W = {"ou": EXP33.ou_weights(x[days])}
    for k, L in RULES.items():
        W[k] = EXP33B.reversal_weights(x[days], L, cfg.RESID_DECILE)
    ex = {k: EXP33B.rule_returns(w, Q, B, X, days) for k, w in W.items()}
    return dict(spec=spec, dates=dates, X=X, R=R, rf=rf, names=names, D=D, N=N, T0=T0, days=days, Q=Q, B=B,
                eps=eps, x=x, W=W, ex=ex, t_rebuild=time.perf_counter() - t0)


def check_rules(ctx, log):
    """OU against exp33_daily.parquet (both timings, daily), OU and the reversals against exp33b_rules.csv
    (Sharpe, mu, sigma, turnover, break-even): largest gap < 1e-12."""
    dates, ex, T0, D = ctx["dates"], ctx["ex"], ctx["T0"], ctx["D"]
    ret_days = dates[T0 + 1:D]
    saved = pd.read_parquet(cfg.RESULTS / "exp33_daily.parquet")
    rows, ok = [], True
    for tm in EXP33.TIMINGS:
        old = saved[(saved.model == "ou") & (saved.timing == tm)].sort_values("date")
        assert np.array_equal(old.date.values, ret_days.values)
        g = float(np.max(np.abs(old.ret.to_numpy() - ex["ou"][tm][0])))
        ok &= g < 1e-12
        rows.append(dict(part="check", timing=tm, item="ou_daily_vs_exp33_max_gap", value=g, holds=g < 1e-12))
        log(f"check OU ({TIM_LABEL[tm]}) vs exp33_daily.parquet: max daily gap {g:.2e}")
    old_r = pd.read_csv(cfg.RESULTS / "exp33b_rules.csv")
    gmax = 0.0
    for k in ("ou", *RULES):
        for tm in EXP33.TIMINGS:
            r, to = ex[k][tm]
            p = EXP33.perf(r)
            mine = dict(sharpe=p["sharpe"], mu=p["mu"], sigma=p["sigma"], turnover=float(to.mean()),
                        breakeven_bp=r.mean() / to.mean() * 1e4)
            o = old_r[(old_r.model == k) & (old_r.timing == tm)]
            assert len(o) == 1 and int(o.days.iloc[0]) == len(r)
            g = max(abs(float(o[c].iloc[0]) - v) for c, v in mine.items())
            gmax = max(gmax, g)
            log(f"  {k:<5} ({TIM_LABEL[tm]}) gross SR {p['sharpe']:+.4f} (exp33b {float(o.sharpe.iloc[0]):+.4f}), "
                f"turnover {mine['turnover']:.4f}; max gap of the five statistics {g:.1e}")
    ok &= gmax < 1e-12
    rows.append(dict(part="check", item="rules_vs_exp33b_rules_max_gap", value=gmax, holds=gmax < 1e-12))
    log(f"check OU, rev5, rev20 vs exp33b_rules.csv: max gap {gmax:.2e} (< 1e-12: {gmax < 1e-12})")
    return rows, bool(ok)


# ---------------------------------------------------------------- Yahoo data and the check of exp42's rule
def load_yahoo(log):
    """exp42's Yahoo table, read only: md5 verified, then cut at 2016-12-31 before anything else."""
    h = md5(YAHOO_PARQUET)
    log(f"Yahoo data {YAHOO_PARQUET.relative_to(ROOT)}: md5 {h} (expected {YAHOO_MD5}: {h == YAHOO_MD5})")
    if h != YAHOO_MD5:
        raise SystemExit("md5 of the Yahoo data differs from exp42's: stop")
    Y = pd.read_parquet(YAHOO_PARQUET)
    Y = Y[Y.date <= pd.Timestamp(cfg.REPL_END)].reset_index(drop=True)
    assert Y.date.max() <= pd.Timestamp(cfg.REPL_END)
    log(f"  cut at {cfg.REPL_END}: {len(Y)} rows, {Y.yahoo.nunique()} tickers, {Y.date.min().date()} .. "
        f"{Y.date.max().date()}")
    return Y


def data_check(ctx, Y, log, tol=TOL, files=("data_check.csv", "data_check_years.csv")):
    """exp42's rule on 2010-01-01 .. 2016-12-30, with the tolerance tol (preregistered 0.002; 0.001 for the
    descriptive check): a stock is accepted if >= 98% of the panel days have |Yahoo
    close-to-close - Bloomberg R| < tol (a missing Yahoo day counts as outside); on the days the opens are
    needed (T0 .. D - 1: the decisions T0 .. D - 2 and the day after each), a missing, zero or non-positive open
    is replaced by the Yahoo close of the previous panel day. Returns the open-to-open excess returns Xo (rows
    T0 + 1 .. D - 1: O[t] / O[t-1] - 1 - rf[t] per stock; a stock not accepted, or a stock-day still without an
    open, takes the close-to-close return X[t] of timing (b)), the per-stock table and the stop rule."""
    dates, R, names, rf, X = ctx["dates"], ctx["R"], ctx["names"], ctx["rf"], ctx["X"]
    D, N, T0 = ctx["D"], ctx["N"], ctx["T0"]
    bbg, yahoo = bloomberg_tickers(names)
    O = Y.pivot(index="date", columns="bbg", values="Open").reindex(index=dates, columns=bbg).to_numpy(float)
    C = Y.pivot(index="date", columns="bbg", values="Close").reindex(index=dates, columns=bbg).to_numpy(float)
    n_extra = len(set(Y.date[Y.date >= pd.Timestamp(CHECK_FROM)]) - set(dates))
    rc = np.full((D, N), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        rc[1:] = C[1:] / C[:-1] - 1
    win = (dates >= pd.Timestamp(CHECK_FROM)) & (dates <= pd.Timestamp(CHECK_TO))
    within = np.abs(rc - R) < tol
    share = within[win].mean(0)
    accepted = share >= MIN_SHARE
    present = np.isfinite(C[win]).any(0)
    need = np.arange(T0, D)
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
    rows_c = np.arange(T0 + 1, D)
    Xo = np.full((D, N), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        Xo[rows_c] = O_use[rows_c] / O_use[rows_c - 1] - 1 - rf[rows_c, None]
    fall = ~np.isfinite(Xo[rows_c]) & accepted[None, :]
    Xo[rows_c] = np.where(np.isfinite(Xo[rows_c]) & accepted[None, :], Xo[rows_c], X[rows_c])
    assert np.isfinite(Xo[rows_c]).all()
    n_fall, n_rej = int(fall.sum()), int((~accepted).sum())
    stop = n_rej > MAX_REJECTED or bad_share > MAX_BAD_OPEN_SHARE
    tab = pd.DataFrame(dict(bloomberg=bbg, name=names, yahoo=yahoo, days=int(win.sum()),
                            yahoo_days=np.isfinite(C[win]).sum(0), share_within=share, accepted=accepted,
                            opens_replaced=bad_need.sum(0), opens_replaced_and_no_close=(bad & ~repl)[need].sum(0),
                            returns_from_b=np.where(accepted, fall.sum(0), len(rows_c))))
    yrows = []
    dyear = dates.year.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = O / Cprev - 1
    for yr in range(2010, 2017):
        m = win & (dyear == yr)
        J = jump[m][:, accepted]
        ok_ = np.isfinite(J) & ~bad[m][:, accepted]
        eq = (O[m][:, accepted] == Cprev[m][:, accepted]) & ok_
        yrows.append(dict(year=yr, days=int(m.sum()), stock_days=int(ok_.sum()),
                          median_abs_overnight=float(np.median(np.abs(J[ok_]))),
                          share_open_eq_prev_close=float(eq.sum() / ok_.sum()),
                          share_abs_overnight_gt_20pct=float((np.abs(J[ok_]) > 0.2).sum() / ok_.sum()),
                          opens_bad=int(bad[m][:, accepted].sum())))
    yt = pd.DataFrame(yrows)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    for f, t in zip(files, (tab, yt)):
        if f:
            t.to_csv(RES_DIR / f, index=False)
    log(f"data check, tolerance {tol}: window {CHECK_FROM} .. {CHECK_TO}, {int(win.sum())} panel days; Yahoo days in "
        f"the window not in the panel {n_extra}")
    log(f"  stocks with Yahoo data {int(present.sum())} / {N}; accepted {int(accepted.sum())}, not accepted {n_rej} "
        f"(limit {MAX_REJECTED}); min share within {tol} among accepted {share[accepted].min():.4f}")
    for _, r in tab[~tab.accepted].iterrows():
        log(f"    not accepted: {r.bloomberg} ({r['name']}) -> {r.yahoo}: share {r.share_within:.3f}, "
            f"Yahoo days {r.yahoo_days}")
    log(f"  opens needed {len(need)} days ({dates[need[0]].date()} .. {dates[need[-1]].date()}) x "
        f"{int(accepted.sum())} accepted stocks = {n_cells} stock-days; missing, zero or non-positive {n_bad} "
        f"({100 * bad_share:.3f}%, limit 0.5%), of which without a previous close "
        f"{int((bad & ~repl)[need][:, accepted].sum())}; stock-days of (c) on the (b) return for lack of an open "
        f"{n_fall}")
    log("  by year (accepted stocks): " + "; ".join(
        f"{int(r.year)}: median |overnight| {100 * r.median_abs_overnight:.2f}%, open = previous close "
        f"{100 * r.share_open_eq_prev_close:.2f}%, |overnight| > 20% {100 * r.share_abs_overnight_gt_20pct:.3f}%"
        for r in yt.itertuples()))
    log(f"  stop rule: {'STOP' if stop else 'passed'}")
    return dict(Xo=Xo, table=tab, years=yt, accepted=accepted, n_rej=n_rej, n_bad=n_bad, bad_share=bad_share,
                n_fall=n_fall, stop=stop)


def trial_estimate(ctx, log):
    """EXP33.trial() (writes nothing; its printout goes to the log) and the estimate for the CNN alone: each of
    the REPL_WORKERS workers runs one CNN job of n_refit x epochs x batches steps (3 seeds, 3 workers)."""
    buf = io.StringIO()
    t = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        EXP33.trial()
    for line in buf.getvalue().splitlines():
        log("  trial: " + line)
    step = float(re.search(r"CNN\+Transformer ([0-9.]+) s", buf.getvalue()).group(1))
    spec, D = ctx["spec"], ctx["D"]
    n_refit = len(range(spec.first_test, D, spec.refit))
    steps = spec.epochs * math.ceil(spec.train_days / spec.batch)
    rounds = math.ceil(SEEDS / cfg.REPL_WORKERS)
    est = ctx["t_rebuild"] + rounds * n_refit * steps * step
    log(f"trial {time.perf_counter() - t:.0f} s; CNN step {step:.3f} s with {cfg.REPL_WORKERS} workers x "
        f"{cfg.REPL_THREADS} threads; {SEEDS} seeds on {cfg.REPL_WORKERS} workers ({rounds} round), {n_refit} refits x "
        f"{steps} steps: estimate {est / 3600:.2f} h with the residuals (limit {MAX_HOURS} h)")
    return est


# ---------------------------------------------------------------- the CNN on the workers (spawn)
# The arrays of a worker process, memory-mapped by _init_worker, and the log file of the progress
_ARRS = {}
_WLOG = {}


def _wlog(*a, flush=True, **k):
    """Progress from a worker: printed and appended to the log file."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if "path" in _WLOG:
        with open(_WLOG["path"], "a", encoding="utf-8") as fh:
            fh.write(s + "\n")


def _init_worker(paths, log_path):
    """As exp33's: fixed torch threads, deterministic algorithms, the arrays memory-mapped read only."""
    torch.set_num_threads(cfg.REPL_THREADS)
    torch.use_deterministic_algorithms(True)
    _WLOG["path"] = log_path
    for k, p in paths.items():
        _ARRS[k] = np.load(p, mmap_mode="r")


def _job(args):
    """Worker job (seed, D): exp33's run_network for the CNN+Transformer with the paper's Spec (exp33's _job
    for kind "cnn"). Returns the seed, w_eps (D, N), the fit records and the seconds taken."""
    s, D = args
    arrs = [_ARRS["cnn_in"], _ARRS["phi_q"], _ARRS["phi_b"], _ARRS["excess"]]
    t = time.perf_counter()
    w, fits = EXP33.run_network("cnn", s, arrs, EXP33.Spec(), D, log=_wlog)
    return s, w, fits, time.perf_counter() - t


def train_cnn(ctx, log):
    """The 3 CNN jobs of exp33's run_all_networks on REPL_WORKERS processes, the float32 arrays passed through
    temporary .npy files (system temp folder, removed at the end)."""
    torch.set_num_threads(cfg.REPL_THREADS)
    torch.use_deterministic_algorithms(True)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="exp43_"))
    try:
        paths = {}
        for k, a in (("cnn_in", ctx["x"]), ("phi_q", ctx["Q"]), ("phi_b", ctx["B"]), ("excess", ctx["X"])):
            paths[k] = str(tmp / f"{k}.npy")
            np.save(paths[k], a.astype(np.float32))
        jobs = [(s, ctx["D"]) for s in range(SEEDS)]
        out, fits = {}, []
        pool_ctx = mp.get_context("spawn")
        with pool_ctx.Pool(cfg.REPL_WORKERS, initializer=_init_worker, initargs=(paths, str(log.path))) as pool:
            for s, w, f, secs in pool.imap_unordered(_job, jobs, chunksize=1):
                out[s] = w
                fits += f
                log(f"  cnn seed {s + 1}: {len(f)} fits, {secs / 60:.1f} min; in sample after training "
                    f"{np.mean([r['sharpe_after'] for r in f]):+.2f} (mean)")
        return out, sorted(fits, key=lambda r: (r["seed"], r["refit"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- step 2: the three timings
def lw_rows(cnn_series, rule_series, tm, rule, part):
    """Ledoit-Wolf as in exp33b: each seed and the mean of the seeds' daily returns against the rule (gross)."""
    out = []
    for tag, r in [*zip(SEED_TAGS, cnn_series), ("mean", np.mean(cnn_series, axis=0))]:
        t = EXP32.lw_sharpe_test(r, rule_series)
        out.append(dict(part=part, timing=tm, item=f"cnn_{tag}_vs_{rule}", sharpe_cnn=EXP33.perf(r)["sharpe"],
                        sharpe_rule=EXP33.perf(rule_series)["sharpe"], value=t["diff"] * math.sqrt(YEAR),
                        se=t["se"] * math.sqrt(YEAR), p=t["p"]))
    return out


def results(ctx, dc, dcs, nets, fits, chk_rows, log):
    """(a), (b), (c) of the CNN (retrained), OU and the reversals; reproducibility against exp33; summary,
    tests, predictions, daily series and the CNN's stock weights. dcs: the data check at TOL_SENS, whose Xo gives
    the descriptive (c) of TIM_SENS (same weights and turnover, no test)."""
    dates, X, Q, B, eps, T0, D = ctx["dates"], ctx["X"], ctx["Q"], ctx["B"], ctx["eps"], ctx["T0"], ctx["D"]
    Xo, Xs, days = dc["Xo"], dcs["Xo"], ctx["days"]
    rd = np.arange(T0 + 1, D)                                # the common return days
    S = {}                                                   # S[(config, seed)][timing] = (gross, turnover)
    # ---- rules: exp33b's rule_returns, (c) with Xo in place of X (its timing b: the weights of the day before)
    for k, w in ctx["W"].items():
        ex, exo, exs = ctx["ex"][k], EXP33B.rule_returns(w, Q, B, Xo, days), EXP33B.rule_returns(w, Q, B, Xs, days)
        assert np.array_equal(exo["delay"][1], ex["delay"][1], equal_nan=True)
        assert np.array_equal(exs["delay"][1], ex["delay"][1], equal_nan=True)
        S[(k, 0)] = {"paper": ex["paper"], "delay": ex["delay"], "open": exo["delay"], TIM_SENS: exs["delay"]}
    # ---- CNN: exp33's evaluate on the decisions T0 .. D - 1; (c) the weights of d on Xo[d + 1]
    WRs, pnl_gap, rep = {}, 0.0, []
    saved = pd.read_parquet(cfg.RESULTS / "exp33_daily.parquet")
    for s in range(SEEDS):
        e = EXP33.evaluate(nets[s], Q, B, X, eps, T0, D - 1)
        WR = e["WR"]
        WRs[s] = WR
        pnl_gap = max(pnl_gap, e["pnl_gap"])
        assert np.array_equal(e["days"], rd)
        # turnover of the decisions T0 + 1 .. D - 1 for (a); T0 .. D - 2 for (b) and (c), the first one entered
        # from cash (no position before T0)
        to_a = e["turnover"]
        to_b = np.r_[np.abs(WR[0]).sum(), to_a[:-1]]
        ret_c = (WR[:-1] * Xo[rd]).sum(1)
        ret_s = (WR[:-1] * Xs[rd]).sum(1)
        assert np.allclose((WR[:-1] * X[rd]).sum(1), e["ret_delay"], rtol=0, atol=1e-12)
        S[("cnn", s)] = {"paper": (e["ret_paper"], to_a), "delay": (e["ret_delay"], to_b), "open": (ret_c, to_b),
                         TIM_SENS: (ret_s, to_b)}
        for tm in EXP33.TIMINGS:
            o = saved[(saved.model == "cnn") & (saved.timing == tm) & (saved.seed == s + 1)].sort_values("date")
            assert np.array_equal(o.date.values, dates[rd].values)
            rep.append(dict(part="check_repro", timing=tm, item=f"cnn_seed{s + 1}_daily_vs_exp33_max_gap",
                            value=float(np.max(np.abs(o.ret.to_numpy() - S[("cnn", s)][tm][0])))))
    gap = max(r["value"] for r in rep)
    fold = pd.read_csv(cfg.RESULTS / "exp33_fits.csv")
    fold = fold[fold.model == "cnn"].sort_values(["seed", "refit"])
    fnew = pd.DataFrame(fits).sort_values(["seed", "refit"])
    assert np.array_equal(fold.refit.to_numpy(), fnew.refit.to_numpy())
    fgap = float(np.max(np.abs(fold.sharpe_after.to_numpy() - fnew.sharpe_after.to_numpy())))
    rep += [dict(part="check_repro", item="cnn_daily_vs_exp33_max_gap_all", value=gap, holds=gap <= 1e-8),
            dict(part="check_repro", item="cnn_in_sample_sharpe_after_vs_exp33_fits_max_gap", value=fgap),
            dict(part="check", item="pnl_residual_vs_stock_gap", value=pnl_gap)]
    log(f"reproducibility: CNN daily returns (a), (b) vs exp33_daily.parquet, max gap {gap:.2e} (<= 1e-8: "
        f"{gap <= 1e-8}); in-sample Sharpe after training vs exp33_fits.csv, max gap {fgap:.2e}; P&L residual vs "
        f"stocks {pnl_gap:.1e}")
    # ---- the CNN's stock weights on the decision days T0 .. D - 1
    dd = np.arange(T0, D)
    np.savez_compressed(RES_DIR / "cnn_weights.npz", days=dd, dates=np.array([str(d.date()) for d in dates[dd]]),
                        **{f"cnn_seed{s + 1}": WRs[s] for s in range(SEEDS)})
    # ---- summary
    rows, daily = [], []
    for (c, s), ser in sorted(S.items()):
        seed = str(s + 1) if c == "cnn" else "-"
        for tm in (*TIM, TIM_SENS):
            r, to = ser[tm]
            assert len(r) == len(rd) == len(to) and np.isfinite(r).all() and np.isfinite(to).all()
            g, n2 = EXP33.perf(r), EXP33.perf(r - BP / 1e4 * to)
            rows.append(dict(config=c, timing=tm, timing_label=TIM_LABEL[tm], seed=seed, sharpe_gross=g["sharpe"],
                             mu_gross=g["mu"], sigma_gross=g["sigma"], sharpe_net_two=n2["sharpe"], mu_net_two=n2["mu"],
                             sigma_net_two=n2["sigma"], turnover=float(to.mean()),
                             breakeven_bp=r.mean() / to.mean() * 1e4, days=g["days"]))
            daily.append(pd.DataFrame(dict(date=dates[rd], config=c, timing=tm, seed=seed, gross=r, turnover=to)))
    T = pd.DataFrame(rows)
    num = [c for c in T.columns if c not in ("config", "timing", "timing_label", "seed")]
    m = T[T.config == "cnn"].groupby(["config", "timing", "timing_label"], as_index=False)[num].mean()
    m["seed"] = "mean"
    T = pd.concat([T, m], ignore_index=True)[T.columns]

    def stat(c, tm, col="sharpe_gross"):
        """The mean over the seeds for the CNN, the single row for a rule."""
        r = T[(T.config == c) & (T.timing == tm) & (T.seed == ("mean" if c == "cnn" else "-"))]
        assert len(r) == 1
        return float(r[col].iloc[0])

    # ---- main test: the CNN (mean of the seeds' daily returns) against the better reversal by gross Sharpe in (c)
    best = {tm: max(RULES, key=lambda k: stat(k, tm)) for tm in TIM}
    tests = []
    for tm in TIM:
        part = "main" if tm == "open" else "descriptive"
        tests += lw_rows([S[("cnn", s)][tm][0] for s in range(SEEDS)], S[(best[tm], 0)][tm][0], tm, best[tm], part)
    tests = [dict(r, part="main_per_seed_descriptive") if r["part"] == "main" and "_mean_" not in r["item"] else r
             for r in tests]
    main = [r for r in tests if r["part"] == "main"][0]
    # descriptive: (a) and (b) against exp33b_lw.csv (the same test on exp33's CNN)
    old_lw = pd.read_csv(cfg.RESULTS / "exp33b_lw.csv")
    for r in tests:
        if r["timing"] in EXP33.TIMINGS:
            tag = r["item"].split("_")[1]
            o = old_lw[(old_lw.timing == r["timing"]) & (old_lw.cnn == tag)]
            r["exp33b_value"], r["exp33b_p"] = float(o["diff"].iloc[0]), float(o.p.iloc[0])
    # ---- predictions
    cc = stat("cnn", "open")
    preds = [dict(part="prediction", item="cnn_open_0.84_2.33", value=cc, holds=bool(0.84 <= cc <= 2.33)),
             dict(part="prediction", item="cnn_open_below_1.6", value=cc, holds=bool(cc < 1.6)),
             dict(part="prediction", item="ou_open_0.18_0.68", value=stat("ou", "open"),
                  holds=bool(0.18 <= stat("ou", "open") <= 0.68)),
             dict(part="prediction", item="rev20_open_0.51_0.97", value=stat("rev20", "open"),
                  holds=bool(0.51 <= stat("rev20", "open") <= 0.97)),
             dict(part="prediction", item="main_test_p_gt_0.05", value=main["p"], holds=bool(main["p"] > 0.05))]
    data_rows = [dict(part="data", item="stocks_not_accepted", value=dc["n_rej"]),
                 dict(part="data", item="opens_replaced_stock_days", value=dc["n_bad"]),
                 dict(part="data", item="opens_replaced_share", value=dc["bad_share"]),
                 dict(part="data", item="stock_days_on_b_return_no_open", value=dc["n_fall"]),
                 dict(part="data_tol0.001", item="stocks_not_accepted", value=dcs["n_rej"]),
                 dict(part="data_tol0.001", item="opens_replaced_stock_days", value=dcs["n_bad"]),
                 dict(part="data_tol0.001", item="stock_days_on_b_return_no_open", value=dcs["n_fall"])]
    # ---- descriptive: (c) with the stocks accepted at 0.001 (the others on the (b) return), no test
    sens = [dict(part="descriptive_tol0.001", timing=TIM_SENS, item=f"{c}_{col}_minus_open",
                 value=stat(c, TIM_SENS, col) - stat(c, "open", col))
            for c in CONFIGS for col in ("sharpe_gross", "sharpe_net_two")]
    out = pd.DataFrame(tests + preds + sens + data_rows + rep + chk_rows)
    out["timing_label"] = out.timing.map(TIM_LABEL)
    T.to_csv(RES_DIR / "summary.csv", index=False)
    out.to_csv(RES_DIR / "tests.csv", index=False)
    pd.concat(daily, ignore_index=True).to_parquet(RES_DIR / "daily.parquet", index=False)
    pd.DataFrame(fits).to_csv(RES_DIR / "fits.csv", index=False)

    log(f"\ntest 2010-02-09 .. 2016-12-30 ({len(rd)} days); CNN: mean of the 3 seeds' Sharpe ratios")
    log(f"  {'config':<6} gross (a)  (b)     (c)     | net 2 bp (a)  (b)     (c)     | turnover (a)")
    for c in CONFIGS:
        log(f"  {c:<6} " + " ".join(f"{stat(c, tm):+7.3f}" for tm in TIM) + "   | "
            + " ".join(f"{stat(c, tm, 'sharpe_net_two'):+7.3f}" for tm in TIM)
            + f"   | {stat(c, 'paper', 'turnover'):.3f}")
    for s in range(SEEDS):
        r = T[(T.config == "cnn") & (T.seed == str(s + 1))].set_index("timing").sharpe_gross
        log(f"  cnn seed {s + 1}: " + " ".join(f"({TIM_LABEL[tm]}) {r[tm]:+.3f}" for tm in TIM))
    log(f"main test (Ledoit-Wolf, gross, timing c): better reversal in (c) {best['open']}; "
        + "; ".join(f"{r['item']} {r['value']:+.3f} p {r['p']:.4f}" for r in tests if r["timing"] == "open"))
    for r in tests:
        if r["part"] == "descriptive":
            log(f"  descriptive LW ({TIM_LABEL[r['timing']]}) {r['item']}: {r['value']:+.3f} p {r['p']:.4f} "
                f"(exp33b: {r['exp33b_value']:+.3f} p {r['exp33b_p']:.4f})")
    for p in preds:
        log(f"  prediction {p['item']}: {p['value']:+.4f} -> {p['holds']}")
    log(f"descriptive (no test): (c) with exp42's tolerance 0.001 ({dcs['n_rej']} stocks on the (b) return) against "
        f"(c) at {TOL} ({dc['n_rej']} stocks)")
    for c in CONFIGS:
        log(f"  {c:<6} gross {stat(c, 'open'):+.3f} -> {stat(c, TIM_SENS):+.3f}; net 2 bp "
            f"{stat(c, 'open', 'sharpe_net_two'):+.3f} -> {stat(c, TIM_SENS, 'sharpe_net_two'):+.3f}")
    return T, out


# ---------------------------------------------------------------- entry points
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="step 0: rules, Yahoo data, trial (no training)")
    g.add_argument("--run", action="store_true", help="step 2: checks, training of the CNN, the three timings")
    a = ap.parse_args()
    log = Log(RES_DIR / "log.txt")
    t0 = time.perf_counter()
    log(f"\n==== exp43 --{'check' if a.check else 'run'}, {datetime.datetime.now().isoformat(timespec='seconds')}; "
        f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, torch {torch.__version__}; "
        f"{cfg.REPL_WORKERS} workers x {cfg.REPL_THREADS} threads")
    if a.run:
        log(f"keep the system awake while running: {keep_awake()}")
    ctx = rebuild(log)
    chk_rows, ok = check_rules(ctx, log)
    if not ok:
        log("step 0: the rules do not reproduce exp33 / exp33b: stop")
        sys.exit(1)
    Y = load_yahoo(log)
    dc = data_check(ctx, Y, log)
    if dc["stop"]:
        log("stop rule of the data triggered: stop")
        sys.exit(2)
    log(f"descriptive data check with exp42's tolerance {TOL_SENS} (no stop rule; for the descriptive (c) only)")
    dcs = data_check(ctx, Y, log, tol=TOL_SENS, files=("data_check_tol0.001.csv", None))
    if a.check:
        est = trial_estimate(ctx, log)
        log(f"==== end --check: {(time.perf_counter() - t0) / 60:.1f} min; estimate {'over' if est / 3600 > MAX_HOURS else 'within'} "
            f"{MAX_HOURS} h")
        sys.exit(3 if est / 3600 > MAX_HOURS else 0)
    t = time.perf_counter()
    log(f"training the CNN+Transformer, {SEEDS} seeds (exp33's run_network, Spec(), net_seed)")
    nets, fits = train_cnn(ctx, log)
    log(f"training done: {(time.perf_counter() - t) / 60:.1f} min")
    # the networks' residual weights kept until results() has finished (no retraining if it fails); removed after
    backup = RES_DIR / "_cnn_w_eps_backup.npz"
    np.savez_compressed(backup, **{f"seed{s + 1}": nets[s] for s in range(SEEDS)})
    pd.DataFrame(fits).to_csv(RES_DIR / "_fits_backup.csv", index=False)
    results(ctx, dc, dcs, nets, fits, chk_rows, log)
    backup.unlink()
    (RES_DIR / "_fits_backup.csv").unlink()
    log(f"md5 cnn_weights.npz {md5(RES_DIR / 'cnn_weights.npz')} ({(RES_DIR / 'cnn_weights.npz').stat().st_size / 1e6:.1f} MB)")
    log(f"==== end --run: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
