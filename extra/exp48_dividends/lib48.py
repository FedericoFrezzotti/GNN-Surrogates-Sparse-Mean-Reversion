"""exp48: helpers. The dividend yields from Yahoo, the positions of exp34's
rules computed from a return panel passed as an argument, the series with
total returns and their statistics.

Nothing here writes outside extra/exp48_dividends/. exp34, exp33, exp32 and
exp42 are loaded by their paths; their main(), analyze(), Numbers and the
writing branch of exp42's data_check (write=False) are never called.
"""
import sys
sys.dont_write_bytecode = True

import pathlib, time, hashlib, subprocess, importlib.util, contextlib, math

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd


def load_module(path, name):
    """A script executed by its path (no copy of its functions)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP42 = load_module(ROOT / "extra" / "exp42_open_execution" / "exp42_open_execution.py", "exp42_open_execution")
EXP34 = EXP42.EXP34
EXP33 = EXP34.EXP33
EXP32 = EXP34.EXP32
cfg = EXP34.cfg

RES = HERE / "results"
PREREG = HERE / "preregistration.md"
YAHOO = ROOT / "extra" / "exp42_open_execution" / "data" / "yahoo_ohlc_2026-11-15.parquet"
YAHOO_MD5 = "6c8fe42cad550ba3f37ab147eb415fa7"
DATA_CHECK = ROOT / "extra" / "exp42_open_execution" / "results" / "data_check.csv"
EXP42_RES = ROOT / "extra" / "exp42_open_execution" / "results"
CHECK1211 = ROOT / "results" / "check_2026-11-12_dividends.csv"

THRESH = 1e-4                 # |delta| below 1 bp: no dividend
EXTRA = 0.10                  # delta above 10%: extraordinary, listed
EX_CHECK = 0.002              # step 0.3: ex-days with delta > 0.2%
TOL = 1e-10
MAX_HOURS = 2.0
NETS = EXP42.NETS             # ("cnncost", "cnn")
CONFIGS = EXP34.CONFIGS       # cnncost, cnn, rev20, rev5, ou
RULES = EXP34.RULES
TIM = EXP42.TIM               # paper, delay, open = (a), (b), (c)
TIM_LABEL = EXP42.TIM_LABEL
SEEDS = cfg.REPL_SEEDS
BP = cfg.COST_RULE_BP         # 2 bp per side
YEAR = EXP34.YEAR
WINDOW_AFTER = 20             # level B: the decisions in the 20 days after an ex-date
DIV_RULE = "refined"          # chosen by Fede after step 0 (preregistration, section 2): see dividends()


class Log:
    """print and append to a log file."""
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a, flush=True, **k):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def amd5(a):
    """md5 of an array's bytes (C order)."""
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def keep_awake():
    if sys.platform == "win32":
        import ctypes
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001))
    return False


def free_ram():
    """(available, total) physical memory in bytes (Windows)."""
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys, m.ullTotalPhys


# ---------------------------------------------------------------- the panel
def panel():
    """exp34's panel: dates, R (simple returns before the risk-free rate, the R of exp34 and exp42), the
    risk-free rate, names. X = R - rf is computed exactly as exp34.full_data does."""
    dates, R, names, holidays = EXP32.trading_panel(EXP34.load_prices())
    rf = EXP33.risk_free(dates)
    return dict(dates=dates, R=R, rf=rf, names=names, holidays=holidays, D=len(dates), N=len(names),
                test_lo=int(np.flatnonzero(dates >= pd.Timestamp(cfg.COST_TEST_START))[0]), test_hi=len(dates) - 1)


def excess(R, rf, delta=None):
    """(R + delta) - rf, the operations in exp34's order: R - rf[:, None] when delta is None."""
    Rt = R if delta is None else R + delta
    return Rt - rf[:, None]


# ---------------------------------------------------------------- dividends
def dividends(pc, Y, dc, rule):
    """delta (D, N) on the panel days, from Yahoo:
        g = (AdjClose_t / AdjClose_t-1) / (Close_t / Close_t-1),  delta = 1 - 1/g
    on each stock's consecutive Yahoo days. |delta| < THRESH -> 0; delta <= -THRESH: anomaly, set to 0;
    delta > EXTRA: extraordinary, listed. A Yahoo day that is not a panel day gives its dividend to the next
    panel day (none after the last: dropped, counted). Stocks not accepted by exp42 (or absent): 0.

    rule "literal": every event with delta >= THRESH is kept (the prompt).
    rule "refined": an event is set to 0 when the panel already contains the distribution, i.e. on the ex-day
    the panel return is closer to Yahoo's Adj Close return than to its Close return; an extraordinary event
    (delta > EXTRA) is kept only if the panel shows the fall, R_panel <= -delta / 2.

    Returns delta, the table of the events (accepted stocks, every delta >= THRESH before the rule) and counts."""
    dates, R, names = pc["dates"], pc["R"], pc["names"]
    assert list(dc.name) == list(names), "data_check.csv is not in the order of the panel"
    bbg = list(dc.bloomberg)
    acc = dc.accepted.to_numpy(bool)
    ydays = pd.DatetimeIndex(sorted(Y.date.unique()))
    C = Y.pivot(index="date", columns="bbg", values="Close").reindex(index=ydays, columns=bbg)
    A = Y.pivot(index="date", columns="bbg", values="Adj Close").reindex(index=ydays, columns=bbg)
    # every accepted stock has Close and Adj Close on every Yahoo day from its first one
    for j in np.flatnonzero(acc):
        c, a = C.iloc[:, j], A.iloc[:, j]
        first = c.first_valid_index()
        assert c.loc[first:].notna().all() and a.loc[first:].notna().all(), f"gap in Yahoo for {bbg[j]}"
    Cv, Av = C.to_numpy(float), A.to_numpy(float)
    g = np.full(Cv.shape, np.nan)
    g[1:] = (Av[1:] / Av[:-1]) / (Cv[1:] / Cv[:-1])
    draw = 1 - 1 / g                                       # delta on the Yahoo grid, NaN where undefined
    fin = np.isfinite(draw) & acc[None, :]
    absg = np.abs(g - 1)
    # panel position of every Yahoo day: itself, or the next panel day; -1 after the last panel day
    pos = np.searchsorted(dates.values, ydays.values, side="left")
    in_panel = (pos < len(dates)) & (dates.values[np.minimum(pos, len(dates) - 1)] == ydays.values)
    pos = np.where(pos < len(dates), pos, -1)
    # returns of Yahoo Close and Adj Close on the panel grid (for the events and step 0.3)
    Cp, Ap = C.reindex(dates).to_numpy(float), A.reindex(dates).to_numpy(float)
    rc, ra = np.full(Cp.shape, np.nan), np.full(Ap.shape, np.nan)
    rc[1:], ra[1:] = Cp[1:] / Cp[:-1] - 1, Ap[1:] / Ap[:-1] - 1

    ev = fin & (draw >= THRESH)
    anom = fin & (draw <= -THRESH)
    I, J = np.nonzero(ev)
    rows = []
    for i, j in zip(I.tolist(), J.tolist()):
        p = int(pos[i])
        rp = R[p, j] if p >= 0 else np.nan
        rcp = rc[p, j] if p >= 0 else np.nan
        rap = ra[p, j] if p >= 0 else np.nan
        dlt = float(draw[i, j])
        follows = ("close" if abs(rp - rcp) < abs(rp - rap) else "adj") if p >= 0 else "outside"
        extra = dlt > EXTRA
        keep_ref = p >= 0 and follows == "close" and (not extra or rp <= -dlt / 2)
        rows.append(dict(yahoo_date=ydays[i], panel_date=dates[p] if p >= 0 else pd.NaT, panel_row=p,
                         bloomberg=bbg[j], name=names[j], col=j, delta=dlt, extraordinary=extra,
                         moved=bool(p >= 0 and not in_panel[i]), outside=bool(p < 0),
                         r_panel=rp, r_close=rcp, r_adj=rap, panel_within_1e3_of_close=bool(abs(rp - rcp) < 1e-3),
                         panel_closer_to=follows, kept_literal=bool(p >= 0), kept_refined=bool(keep_ref)))
    E = pd.DataFrame(rows)
    keep = E[f"kept_{rule}"].to_numpy(bool)
    delta = np.zeros(R.shape)
    np.add.at(delta, (E.panel_row.to_numpy()[keep], E.col.to_numpy()[keep]), E.delta.to_numpy()[keep])
    counts = dict(rule=rule, events=int(len(E)), kept=int(keep.sum()), anomalies=int(anom.sum()),
                  extraordinary=int(E.extraordinary.sum()), moved=int(E.moved.sum()), outside=int(E.outside.sum()),
                  yahoo_days_not_in_panel=[str(d.date()) for d in ydays[~in_panel]],
                  accepted=int(acc.sum()))
    noise = absg[fin & (np.abs(draw) < THRESH)]
    return dict(delta=delta, events=E, counts=counts, acc=acc, bbg=bbg, yahoo=list(dc.yahoo), rc=rc, ra=ra,
                noise=noise, ydays=ydays, draw=draw, fin=fin)


# ---------------------------------------------------------------- positions from a return panel
@contextlib.contextmanager
def spy_residuals(rec):
    """Record the md5 of the arrays EXP33.residual_pass returns (nothing else changes)."""
    orig = EXP33.residual_pass

    def wrapped(X, spec, log=None):
        out = orig(X, spec, log)
        rec.append(tuple(amd5(a) for a in out))
        return out

    EXP33.residual_pass = wrapped
    try:
        yield rec
    finally:
        EXP33.residual_pass = orig


def positions(pc, X, log, keep_signals=False):
    """exp34's positions with the excess returns X given as an argument (exp42's rebuild, which follows exp34's
    analyze, with X passed in instead of read): residuals and inputs from X, the three banded rules with k
    chosen on 2010-2016 by the net Sharpe at 2 bp, timing (a), on X (ties: the smaller k); the networks' traded
    weights from exp34_weights.npz, lambda chosen again on X from the unsmoothed weights. Returns the ctx that
    exp42's check_exp34 reads, the md5 of the residual arrays and (keep_signals) the unbanded residual weights
    of the rules on the decision days."""
    t0 = time.perf_counter()
    spec = EXP33.Spec()
    dates, D, N = pc["dates"], pc["D"], pc["N"]
    T0 = spec.first_test
    test_lo, test_hi = pc["test_lo"], pc["test_hi"]
    sel_lo, sel_hi = T0 + 1, test_lo - 1
    Q, B, eps = EXP33.residual_pass(X, spec, log)
    res_md5 = (amd5(Q), amd5(B), amd5(eps))
    x = EXP33.signal_inputs(eps, spec)
    del eps
    t_res = time.perf_counter() - t0
    days = np.arange(T0 - 1, D)
    xs = x[T0 - 1:]
    H, S, chosen, band_rows, sig = {}, {}, {}, [], {}
    for k, L in RULES.items():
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
        if keep_signals:
            sig[k] = w_eps.astype(np.int8)
        del WR, w_eps
    del x, xs, Q, B

    z = np.load(cfg.RESULTS / "exp34_weights.npz", allow_pickle=True)
    ndays = z["days"]
    assert np.array_equal(ndays, np.arange(test_lo - 2, D))
    assert list(z["dates"]) == [str(d.date()) for d in dates[ndays]]
    lam = float(z["cnncost_lambda"])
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
    return dict(dates=dates, X=X, D=D, N=N, T0=T0, test_lo=test_lo, test_hi=test_hi, H=H, S=S, chosen=chosen,
                band_rows=band_rows, lam=lam, smooth_gap=smooth_gap, res_md5=res_md5, sig=sig, sig_days=days,
                t_res=t_res, t_total=time.perf_counter() - t0)


# ---------------------------------------------------------------- series and statistics
def series_all(H, X, Xo, pc):
    """Series of every (config, seed) on the test days with the excess returns X (timings a, b) and Xo (timing
    c: exp42's open-to-open returns, lag 1)."""
    lo, hi = pc["test_lo"], pc["test_hi"]
    S = {}
    for key, (Hk, dk) in H.items():
        s = EXP34.series(Hk, X, dk, lo, hi)
        c = EXP34.series(Hk, Xo, dk, lo, hi)["delay"]
        assert np.array_equal(c["turnover"], s["delay"]["turnover"]) and np.array_equal(c["short"], s["delay"]["short"])
        s["open"] = c
        S[key] = s
    return S


def contribution(H, delta, pc):
    """sum_i H_i delta_i on each test day (timing a: delta of the day; b and c: delta of the next day), and the
    same for the long side (H > 0) and the short side (H < 0), with the gross exposure of each side."""
    lo, hi = pc["test_lo"], pc["test_hi"]
    out = {}
    for key, (Hk, dk) in H.items():
        Hp, Hm = np.clip(Hk, 0, None), np.clip(Hk, None, 0)
        d_all = EXP34.series(Hk, delta, dk, lo, hi)
        d_long = EXP34.series(Hp, delta, dk, lo, hi)
        d_short = EXP34.series(Hm, delta, dk, lo, hi)
        o = {}
        for tm, src in (("paper", "paper"), ("delay", "delay"), ("open", "delay")):
            lag = 0 if src == "paper" else 1
            j = np.flatnonzero((dk + lag >= lo) & (dk + lag <= hi))
            o[tm] = dict(div=d_all[src]["gross"], div_long=d_long[src]["gross"], div_short=d_short[src]["gross"],
                         exp_long=Hp[j].sum(1), exp_short=-Hm[j].sum(1), rows=dk[j] + lag, hold=j)
        out[key] = o
    return out


def stat_rows(S, timings, level, contrib=None):
    """One row per configuration, timing and seed (networks: plus the mean over the seeds of the per-seed
    statistics, as in exp34): Sharpe gross (= 0 bp), net 2 bp, net 2 bp + short (1 bp a day on the short side),
    net 5 bp, mu and sigma (gross and net 2 bp), turnover, short side; with contrib, the dividend contribution
    (annualised mean of sum_i H_i delta_i) and the dividend yields of the two sides."""
    rows = []
    for (c, s), ser in sorted(S.items()):
        seed = str(s + 1) if c in NETS else "-"
        for tm in timings:
            z = ser[tm]
            g, n2 = EXP33.perf(z["gross"]), EXP33.perf(EXP34.net(z, BP))
            ns, n5 = EXP33.perf(EXP34.net(z, BP, 1.0)), EXP33.perf(EXP34.net(z, 5.0))
            r = dict(level=level, config=c, timing=tm, timing_label=TIM_LABEL[tm], seed=seed,
                     sharpe_gross=g["sharpe"], sharpe_net_zero=g["sharpe"], sharpe_net_two=n2["sharpe"],
                     sharpe_net_two_short=ns["sharpe"], sharpe_net_five=n5["sharpe"], mu_gross=g["mu"],
                     sigma_gross=g["sigma"], mu_net_two=n2["mu"], sigma_net_two=n2["sigma"],
                     turnover=float(np.mean(z["turnover"])), short=float(np.mean(z["short"])), days=g["days"])
            if contrib is not None:
                d = contrib[(c, s)][tm]
                r.update(div_contribution=YEAR * float(np.mean(d["div"])),
                         div_long=YEAR * float(np.mean(d["div_long"])), div_short=YEAR * float(np.mean(d["div_short"])),
                         div_yield_long=YEAR * float(np.mean(d["div_long"])) / float(np.mean(d["exp_long"])),
                         div_yield_short=-YEAR * float(np.mean(d["div_short"])) / float(np.mean(d["exp_short"])),
                         exposure_long=float(np.mean(d["exp_long"])), exposure_short=float(np.mean(d["exp_short"])))
            rows.append(r)
    T = pd.DataFrame(rows)
    num = [c for c in T.columns if c not in ("level", "config", "timing", "timing_label", "seed")]
    m = T[T.config.isin(NETS)].groupby(["level", "config", "timing", "timing_label"], as_index=False)[num].mean()
    m["seed"] = "mean"
    return pd.concat([T, m], ignore_index=True)[T.columns]


def stat(T, c, tm, col="sharpe_net_two", level=None):
    r = T[(T.config == c) & (T.timing == tm) & (T.seed == ("mean" if c in NETS else "-"))]
    if level is not None:
        r = r[r.level == level]
    assert len(r) == 1, (c, tm, level, len(r))
    return float(r[col].iloc[0])


def lw(S, tm, rule, part, S_rule=None, level=""):
    """Ledoit-Wolf as in exp34 and exp42: the CNN with costs (each seed and the mean of the seeds' daily
    returns) against the banded rule, net at 2 bp, timing tm; value and se annualised."""
    rule_net = EXP34.net((S_rule or S)[(rule, 0)][tm], BP)
    seeds_net = [EXP34.net(S[("cnncost", s)][tm], BP) for s in range(SEEDS)]
    out = []
    for st, r in [*zip(EXP34.SEED_TAGS, seeds_net), ("mean", np.mean(seeds_net, axis=0))]:
        t_ = EXP32.lw_sharpe_test(r, rule_net)
        out.append(dict(part=part if st == "mean" else part + "_per_seed", level=level, timing=tm,
                        timing_label=TIM_LABEL[tm], item=f"cnncost_{st}_vs_{rule}",
                        value=t_["diff"] * math.sqrt(YEAR), se=t_["se"] * math.sqrt(YEAR), p=t_["p"]))
    return out
