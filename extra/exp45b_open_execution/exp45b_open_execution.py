"""exp45b (extra, post-thesis): exp45's moving-band baskets executed at the next open (timing (c)).

Motivated by a POST-HOC observation (exp45's posthoc.py, not preregistered): with timing (a), the close at which the
signal is computed, the found book beat the random book (t = 2.40); with (b), one close later, it did not (p = 0.99).
(a) cannot be executed. exp45b asks whether the advantage survives the realistic execution at the next day's open,
as exp42 and exp43 did for Part III. Preregistered in preregistration.md (this folder), committed alone before any
return in (c) was computed.

Nothing is searched again: the baskets (found and random) are exp45's, read from its results with the quantities
saved there (10 significant digits). The decisions q_t = mu_t - p_t are exp45's (Bloomberg closes, 21-day moving
average, taper over days 124-144). In (c) the decision of the close of t - 1 is executed at the open of t, marked at
the opens O_{j,d} = P_{j,d} Open^Y_{j,d} / Close^Y_{j,d} (Yahoo, auto_adjust=False, the data of exp42). On the days
the market was closed (the panel repeats the previous close) nothing is traded: x_t = x_{t-1}; the latest decision
is executed at the open of the next market day. P&L, costs and borrow are exp45's simulate(); the holding on closed
days and the liquidation executed on the next market day are added by simulate_hold() here.

Reused (loaded by path, main() never called): extra/exp45_moving_band/exp45_moving_band.py (oos_arrays, legs,
simulate, sharpe, newey_west, constants); src/data_io.load_prices; src/diagnostics.percentile_of. Everything this
script writes stays in extra/exp45b_open_execution/results/; files outside the folder are only read.

    python -I -B extra/exp45b_open_execution/exp45b_open_execution.py --check   # step 0: checks and timing
    python -I -B extra/exp45b_open_execution/exp45b_open_execution.py --run     # step 2: timing (c), tables, test
"""
import sys
sys.dont_write_bytecode = True                         # no __pycache__ in experiments/, src/ or the root

import os, pathlib, time, argparse, hashlib, subprocess, datetime, platform, importlib.util

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import scipy

import config as cfg
from src.data_io import load_prices
from src.diagnostics import percentile_of

E45 = ROOT / "extra" / "exp45_moving_band"
_spec = importlib.util.spec_from_file_location("exp45_moving_band", E45 / "exp45_moving_band.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)                            # constants and functions only: main() is not called

RES = HERE / "results"
TAG = "consegna-17-11"
E42 = ROOT / "extra" / "exp42_open_execution"
YAHOO = E42 / "data" / "yahoo_ohlc_2026-11-15.parquet"
EXPECTED_MD5 = {                                       # from exp45's log and exp42's log
    "data/prices.pkl": "2fb87fd16ef464d635b294966ded15e4",
    "extra/exp45_moving_band/results/baskets.csv": "e8fc6839837f004f591861622b104fce",
    "extra/exp45_moving_band/results/random_baskets.parquet": "4990bba97ab458cfa91534af5b6529da",
    "extra/exp45_moving_band/results/book_daily.parquet": "782fed6ff8245e07e2de8c32f33474e2",
    "extra/exp42_open_execution/data/yahoo_ohlc_2026-11-15.parquet": "6c8fe42cad550ba3f37ab147eb415fa7",
}
ALSO_READ = ["extra/exp45_moving_band/exp45_moving_band.py", "extra/exp45_moving_band/results/tests.csv",
             "extra/exp45_moving_band/results/posthoc_diff.csv", "extra/exp42_open_execution/results/data_check.csv",
             "extra/exp42_open_execution/results/summary.csv", "config.py"]

CHECK_FROM, CHECK_TO = "2006-12-29", "2025-10-30"     # the check window: the market day before exp45's first
                                                       # out-of-sample day, and its last day
E42_FROM, E42_TO = "2016-12-01", "2025-11-20"         # exp42's window, to reproduce its stock table
TOL, MIN_SHARE = 1e-3, 0.98                           # accepted if >= 98% of the market days are within 0.001
MAX_BAD_SHARE = 0.005                                 # stop: > 0.5% of the accepted stock-days replaced
                                                       # (exp42's limit of 17 stocks is not applied: Fede, 2026-11-19)
YAHOO16_MIN = 0.90                                     # c_yahoo16: the non-accepted stocks with share >= 0.90
REPRO_TOL = 1e-6                                       # max |diff| / sd of each book column, exp45 rebuilt
LOOP_TOL = 1e-10
MAX_HOURS = 2.0
N_SYNTH = 300

VARIANTS = [                                           # (tag, timing, bp per side, annual borrow fee)
    ("c_2bp_0.5", "c", 2.0, 0.005),                    # main
    ("c_gross", "c", 0.0, 0.0),
    ("c_5bp_0.5", "c", 5.0, 0.005),
    ("c_2bp_2.5", "c", 2.0, 0.025),
    ("a_2bp_0.5", "a", 2.0, 0.005),                    # (a) and (b): exp45's, rebuilt
    ("a_gross", "a", 0.0, 0.0),
    ("b_2bp_0.5", "b", 2.0, 0.005),
    ("b_gross", "b", 0.0, 0.0),
    ("c_yahoo16", "c16", 2.0, 0.005),                  # descriptive: Yahoo opens also for the 16 NASDAQ stocks
    ("b_closed_2bp_0.5", "bh", 2.0, 0.005),            # descriptive: (b) with no trade on the closed days
    ("b_closed_gross", "bh", 0.0, 0.0),
]
DESCRIPTIVE = ("c_yahoo16", "b_closed_2bp_0.5", "b_closed_gross")
AB = [v for v in VARIANTS if v[1] in ("a", "b")]
HOLD = ("c", "c16", "bh")                              # timings with no trade on the closed days
MAIN = "c_2bp_0.5"
BOOKS = E.BOOKS                                        # found, random, place_1 .. place_20
NB = len(BOOKS)
LIFE = E.LIFE


class Log:
    """print and append to results/log.txt."""
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a):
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


def git(*args):
    """Output of a read-only git command run in the repo root."""
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def header(log, mode):
    """Date, HEAD, tag, versions and the md5 of every file read; stops if the tag or an expected md5 is wrong."""
    head, tag = git("rev-parse", "HEAD"), git("rev-parse", "--verify", "--quiet", f"{TAG}^{{commit}}")
    log("=" * 100)
    log(f"exp45b --{mode}  {datetime.datetime.now().isoformat(timespec='seconds')}  ({platform.node()})")
    log(f"HEAD {head}; tag {TAG}: {'exists, ' + tag if tag else 'MISSING'}")
    if not tag:
        raise SystemExit(f"tag {TAG} not found: stop")
    log(f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}; "
        f"BLAS threads: default (OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}); cores {os.cpu_count()}")
    rows = []
    for rel, exp in EXPECTED_MD5.items():
        h = md5(ROOT / rel)
        rows.append(dict(file=rel, md5=h, expected=exp, ok=h == exp))
        log(f"md5 {rel}: {h} (expected {exp}: {h == exp})")
    for rel in ALSO_READ:
        h = md5(ROOT / rel)
        rows.append(dict(file=rel, md5=h, expected="", ok=True))
        log(f"md5 {rel}: {h}")
    tab = pd.DataFrame(rows)
    if not tab.ok.all():
        raise SystemExit("an md5 differs from the expected one: stop")
    return tab


# ---------------------------------------------------------------- opens
def stock_map(names):
    """Bloomberg and Yahoo ticker of each panel column, from exp42's stock table (built from the workbook by
    exp42's bloomberg_tickers); the column order must be the panel's."""
    t = pd.read_csv(E42 / "results" / "data_check.csv")
    assert list(t.name) == list(names), "exp42's stock table is not in the panel's order"
    return list(t.bloomberg), list(t.yahoo), t


def closed_days(L):
    """Panel days on which every price equals the previous day's: the days the US market was closed, which the file
    carries (exp32's trading_panel drops exactly these rows). The first day is never one."""
    return np.r_[False, (np.diff(L, axis=0) == 0).all(axis=1)]


def market_returns(L, closed, Cy):
    """Panel and Yahoo close-to-close returns on the market days, from the previous market day (NaN elsewhere)."""
    mk = np.flatnonzero(~closed)
    rP = np.full(L.shape, np.nan)
    rY = np.full(L.shape, np.nan)
    rP[mk[1:]] = np.expm1(L[mk[1:]] - L[mk[:-1]])                       # as exp32's trading_panel
    with np.errstate(divide="ignore", invalid="ignore"):
        rY[mk[1:]] = Cy[mk[1:]] / Cy[mk[:-1]] - 1
    return rP, rY


def stock_check(L, dates, closed, Cy, lo, hi):
    """exp42's rule on the market days of [lo, hi]: for each stock the share of days with |Yahoo close-to-close -
    panel close-to-close| < 0.001 (a missing Yahoo close counts as outside). Returns (share, days, Yahoo days with
    a close, the window mask on all panel days)."""
    rP, rY = market_returns(L, closed, Cy)
    win = (dates >= pd.Timestamp(lo)) & (dates <= pd.Timestamp(hi)) & ~closed
    within = np.abs(rY - rP) < TOL                                      # NaN -> False
    return within[win].mean(0), int(win.sum()), np.isfinite(Cy[win]).sum(0), win


def build_opens(P, L, Y, log, write=True):
    """The open levels on every panel day, the stock tables, the diagnostics by year and the stop rule. Nothing here
    is a strategy return.
    O: an accepted stock O = P Open^Y / Close^Y; on a market day with a missing, zero or non-positive Yahoo open or
    close O_d = P_{d-1}, counted; a stock not accepted (or absent from Yahoo) O = P (that leg is executed at the
    close of the day after the signal, as in (b)). On the closed days O_d = P_{d-1} = P_d (nothing is traded on
    them: it only marks the position).
    O16 (c_yahoo16, descriptive): the same, with the Yahoo opens also for the non-accepted stocks with share >= 0.90."""
    dates, X, N = P.index, P.values, P.shape[1]
    bbg, yahoo, t42 = stock_map(P.columns)
    yb = Y[["bbg", "yahoo"]].drop_duplicates()
    assert yb.bbg.is_unique and all(dict(zip(bbg, yahoo))[b] == y for b, y in zip(yb.bbg, yb.yahoo))
    Oy = Y.pivot(index="date", columns="bbg", values="Open").reindex(index=dates, columns=bbg).to_numpy(float)
    Cy = Y.pivot(index="date", columns="bbg", values="Close").reindex(index=dates, columns=bbg).to_numpy(float)
    closed = closed_days(L)
    ydates = pd.DatetimeIndex(Y.date.unique())
    same_set = bool(np.array_equal(closed, ~dates.isin(ydates)))
    yahoo_extra = [str(d.date()) for d in ydates.difference(dates)]

    # exp42's own window first: the same rule must give exp42's table
    s42, d42, _, _ = stock_check(L, dates, closed, Cy, E42_FROM, E42_TO)
    rep = dict(days=d42, exp42_days=int(t42.days.iloc[0]), max_abs_share_diff=float(np.abs(s42 - t42.share_within).max()),
               same_accepted=bool(np.array_equal(s42 >= MIN_SHARE, t42.accepted.to_numpy())))
    rep["ok"] = rep["days"] == rep["exp42_days"] and rep["same_accepted"] and rep["max_abs_share_diff"] < 1e-12

    share, ndays, ydays, win = stock_check(L, dates, closed, Cy, CHECK_FROM, CHECK_TO)
    accepted = share >= MIN_SHARE
    present = np.isfinite(Cy[win]).any(0)
    y16 = ~accepted & (share >= YAHOO16_MIN)
    bad = ~(np.isfinite(Oy) & (Oy > 0) & np.isfinite(Cy) & (Cy > 0))
    prev = np.vstack([X[:1], X[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        Oall = np.where(bad, prev, X * Oy / Cy)
    O, O16 = Oall.copy(), Oall.copy()
    O[:, ~accepted] = X[:, ~accepted]
    O16[:, ~(accepted | y16)] = X[:, ~(accepted | y16)]
    for M in (O, O16):
        assert np.isfinite(M).all() and (M > 0).all()
        assert np.array_equal(M[closed], X[closed])                     # closed day: O = P_{d-1} = P_d
    wall = (dates >= pd.Timestamp(CHECK_FROM)) & (dates <= pd.Timestamp(CHECK_TO))
    wclosed = wall & closed
    assert np.array_equal(win, wall & ~closed)
    repl = bad & win[:, None] & accepted[None, :]                       # market days of the window, accepted
    repl16 = bad & win[:, None] & y16[None, :]
    n_repl, n_cells = int(repl.sum()), int(accepted.sum()) * ndays
    repl_share = n_repl / n_cells
    n_rej = int((~accepted).sum())
    stop = repl_share > MAX_BAD_SHARE

    rP, rY = market_returns(L, closed, Cy)
    tab = pd.DataFrame(dict(bloomberg=bbg, name=list(P.columns), yahoo=yahoo, market_days=ndays,
                            yahoo_days=ydays, share_within=share, accepted=accepted, in_yahoo=present,
                            yahoo_opens_in_c_yahoo16=accepted | y16, opens_replaced=repl.sum(0) + repl16.sum(0),
                            closed_days=int(wclosed.sum()),
                            exp42_share_within=t42.share_within, exp42_accepted=t42.accepted))
    # where the non-accepted stocks present in Yahoo disagree
    years = dates.year.to_numpy()
    mk = np.flatnonzero(win)
    mrows = []
    for j in np.flatnonzero(~accepted & present):
        d = rY[mk, j] - rP[mk, j]
        mis = ~(np.abs(d) < TOL)
        yy = years[mk]
        opp = int(np.sum(mis[1:] & mis[:-1] & np.isfinite(d[1:]) & np.isfinite(d[:-1]) &
                         (np.sign(d[1:]) != np.sign(d[:-1]))))
        mrows.append(dict(bloomberg=bbg[j], exchange=bbg[j].split()[-2], share_within=share[j], mismatch_days=int(mis.sum()),
                          median_abs_diff_on_mismatch_days=float(np.nanmedian(np.abs(d[mis]))),
                          consecutive_opposite_sign_pairs=opp,
                          share_outside_2007_2013=float(mis[(yy >= 2007) & (yy <= 2013)].mean()),
                          share_outside_2014_2025=float(mis[yy >= 2014].mean()),
                          last_year_with_mismatch_share_above_1pct=int(max([y for y in range(2007, 2026)
                                                                            if mis[yy == y].mean() > 0.01] or [0])),
                          yahoo_opens_in_c_yahoo16=bool(y16[j]),
                          **{f"outside_{y}": float(mis[yy == y].mean()) for y in range(2007, 2026)}))
    mt = pd.DataFrame(mrows)
    exch = np.array([b.split()[-2] for b in bbg])
    erows = []
    for yr in range(2007, 2026):
        w = win & (years == yr)
        o = ~(np.abs(rY - rP) < TOL)
        for ex in ("UW", "UN"):
            sel = present & (exch == ex)
            erows.append(dict(year=yr, exchange=ex, stocks=int(sel.sum()), share_outside=float(o[w][:, sel].mean())))
    et = pd.DataFrame(erows)
    # diagnostics by year: accepted stocks, market days, valid Yahoo open and previous market close
    mkall = np.flatnonzero(~closed)
    Cprev = np.full(Cy.shape, np.nan)
    Cprev[mkall[1:]] = Cy[mkall[:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = Oy / Cprev - 1
    yrows = []
    for yr in range(int(years[win].min()), int(years[win].max()) + 1):
        m = win & (years == yr)
        Jm = jump[m][:, accepted]
        ok = np.isfinite(Jm) & ~bad[m][:, accepted] & (Cprev[m][:, accepted] > 0)
        eq = (Oy[m][:, accepted] == Cprev[m][:, accepted]) & ok
        yrows.append(dict(year=yr, market_days=int(m.sum()), closed_days=int((wclosed & (years == yr)).sum()),
                          stock_days=int(ok.sum()),
                          median_abs_overnight=float(np.median(np.abs(Jm[ok]))) if ok.any() else np.nan,
                          share_open_eq_prev_close=float(eq.sum() / ok.sum()) if ok.any() else np.nan,
                          share_abs_overnight_gt_20pct=float((np.abs(Jm[ok]) > 0.2).sum() / ok.sum()) if ok.any()
                          else np.nan,
                          opens_replaced=int(repl[m].sum())))
    yt = pd.DataFrame(yrows)
    if write:
        tab.to_csv(RES / "data_check.csv", index=False)
        yt.to_csv(RES / "data_check_years.csv", index=False)
        mt.to_csv(RES / "data_check_mismatch.csv", index=False)
        et.to_csv(RES / "data_check_exchange_years.csv", index=False)
    log(f"opens: closed-market days in the panel (every price unchanged) {int(closed.sum())}, of which in the window "
        f"{int(wclosed.sum())}; same set as the panel days without any Yahoo row: {same_set}; Yahoo days not in the "
        f"panel: {yahoo_extra}")
    log(f"  exp42's window {E42_FROM} .. {E42_TO} with this code: {d42} market days (exp42 {rep['exp42_days']}), "
        f"max |share - exp42's| {rep['max_abs_share_diff']:.1e}, same accepted stocks {rep['same_accepted']}")
    log(f"  window {CHECK_FROM} .. {CHECK_TO}: {ndays} market days + {int(wclosed.sum())} closed; stocks in Yahoo "
        f"{int(present.sum())} / {N}; accepted {int(accepted.sum())}, not accepted {n_rej} (exp42's limit of 17 not "
        f"applied); min share among accepted {share[accepted].min():.4f}")
    for r in tab[~tab.accepted].itertuples():
        log(f"    not accepted: {r.bloomberg} ({r.name}) -> {r.yahoo}: share {r.share_within:.4f}, Yahoo days "
            f"{r.yahoo_days}; exp42 share {r.exp42_share_within:.4f}; Yahoo opens in c_yahoo16 "
            f"{r.yahoo_opens_in_c_yahoo16}")
    log(f"  c_yahoo16: {int(y16.sum())} more stocks with Yahoo opens (share >= {YAHOO16_MIN}), exchanges "
        f"{sorted(set(exch[y16]))}; their opens replaced {int(repl16.sum())}")
    log(f"  opens replaced by the previous close (accepted stocks, market days): {n_repl} of {n_cells} "
        f"({100 * repl_share:.4f}%, limit {100 * MAX_BAD_SHARE:.1f}%); closed-market stock-days (no trade) "
        f"{int(wclosed.sum()) * N}")
    log("  by year: " + "; ".join(f"{int(r.year)}: median |overnight| {100 * r.median_abs_overnight:.2f}%, open = "
                                   f"previous close {100 * r.share_open_eq_prev_close:.2f}%, replaced "
                                   f"{r.opens_replaced}" for r in yt.itertuples()))
    log(f"  stop rule (opens replaced): {'STOP' if stop else 'passed'}")
    summary = dict(closed=closed, closed_days_panel=int(closed.sum()), closed_days_window=int(wclosed.sum()),
                   closed_equals_no_yahoo=same_set, market_days_window=ndays, stocks_in_yahoo=int(present.sum()),
                   accepted=accepted, n_accepted=int(accepted.sum()), not_accepted=n_rej, n_yahoo16=int(y16.sum()),
                   yahoo16_exchanges=sorted(set(exch[y16])), opens_replaced=n_repl, opens_replaced_share=repl_share,
                   stop=stop, exp42_window=rep)
    return O, O16, summary


# ---------------------------------------------------------------- baskets and trading
def load_baskets():
    """exp45's found and random baskets: keys, assets (column indices) and quantities (original units)."""
    fb = pd.read_csv(E45 / "results" / "baskets.csv", usecols=["date_i", "tau", "date", "basket", "n", "assets",
                                                               "quantities"])
    rb = pd.read_parquet(E45 / "results" / "random_baskets.parquet",
                         columns=["date_i", "tau", "date", "ref_basket", "slot", "n", "assets", "quantities"])
    for df in (fb, rb):
        df["J"] = [np.array(s.split(), dtype=int) for s in df.assets]
        df["qty"] = [np.array(s.split(), dtype=float) for s in df.quantities]
        assert all(len(j) == len(q) == n for j, q, n in zip(df.J, df.qty, df.n))
    return fb, rb


def hold_path(y, tradable):
    """Executed position: y_t on the tradable days, x_{t-1} on the others (x = 0 before the first tradable day)."""
    i = np.maximum.accumulate(np.where(tradable, np.arange(len(y)), -1))
    return np.where(i >= 0, y[np.maximum(i, 0)], 0.0)


def simulate_hold(y, tradable, p, G, Spos, Sneg, C0, bp, borrow):
    """exp45's simulate (P&L x_{t-1}(p_t - p_{t-1}), costs on |x_t - x_{t-1}|, borrow on x_t; its liquidation off)
    on the executed path hold_path(y, tradable). Liquidation as in exp45: if the NAV C0 + cumulative net falls below
    25% of C0 on day L (L before the last day), the decision is zero from L + 1, executed on the first tradable day.
    With every day tradable it is exp45's simulate. Returns (net, gross, x, liquidation day or -1)."""
    x = hold_path(y, tradable)
    net, gross, _, _ = E.simulate(x, p, G, Spos, Sneg, C0, bp, borrow, liquidate=False)
    liq = -1
    bad = np.flatnonzero(C0 + np.cumsum(net) < E.LIQ * C0)
    if bad.size and bad[0] < len(x) - 1:
        liq = int(bad[0])
        y = y.copy()
        y[liq + 1:] = 0.0
        x = hold_path(y, tradable)
        net, gross, _, _ = E.simulate(x, p, G, Spos, Sneg, C0, bp, borrow, liquidate=False)
    return net, gross, x, liq


def life_extension(market, tau):
    """Days added after day 145 when it is a closed day: up to the first market day, where the position (zero
    decision since day 144) is closed. 0 when day 145 is a market day."""
    ext = 0
    while not market[tau + LIFE - 1 + ext]:
        ext += 1
    return ext


def basket_trade(X, opens, market, tau, J, qty, variants):
    """One basket, every variant. (a) q on the closes and (b) x_t = q_{t-1} on the closes: exp45, days 0-145. The
    timings with no trade on the closed days, on days 0-145 (+ the extension): (c) the decisions y_t = q_{t-1} on
    the opens O, c16 on the opens O16, bh on the closes. C0 as in exp45. Returns (row of measures, {variant: daily
    net}, C0, extension days)."""
    p, mu, q, G, Spos, Sneg, C0 = E.oos_arrays(X, tau, J, qty)
    arr = {"a": (q, p, G, Spos, Sneg), "b": (np.r_[0.0, q[:-1]], p, G, Spos, Sneg)}
    ext = 0
    if any(v[1] in HOLD for v in variants):
        ext = life_extension(market, tau)
        n = LIFE + ext
        rows = slice(tau, tau + n)
        trad = market[rows]
        y = np.r_[0.0, q, np.zeros(ext)][:n]                            # y_t = q_{t-1}; q = 0 after day 145
        XJ = X[rows][:, J]
        arr["bh"] = (y, XJ @ qty, *E.legs(XJ, qty))
        for tim, M in (("c", opens.get("O")), ("c16", opens.get("O16"))):
            if M is not None:
                OJ = M[rows][:, J]
                arr[tim] = (y, OJ @ qty, *E.legs(OJ, qty))
    row, daily = dict(C0=C0, ext=ext), {}
    for tag, tim, bp, fee in variants:
        x0, pp, GG, Sp, Sn = arr[tim]
        if tim in HOLD:
            net, gross, x, liq = simulate_hold(x0, trad, pp, GG, Sp, Sn, C0, bp, fee)
            assert x[-1] == 0.0
        else:
            net, gross, x, liq = E.simulate(x0, pp, GG, Sp, Sn, C0, bp, fee)
        daily[tag] = net
        nz = np.flatnonzero(x != 0)
        row.update({f"{tag}_net_return": float(net.sum() / C0), f"{tag}_sharpe": E.sharpe(net / C0),
                    f"{tag}_liquidated": liq >= 0, f"{tag}_liq_day": liq,
                    f"{tag}_lev_entry": float(abs(x[nz[0]]) * GG[nz[0]] / C0) if nz.size else 0.0,
                    f"{tag}_turnover": float((np.abs(np.diff(np.r_[0.0, x])) * GG).sum() / C0)})
    return row, daily, C0, ext


def all_baskets(X, opens, market, fb, rb, variants, log=None):
    """Every found and random basket: per-basket rows, book net P&L and book C0 (variants, books, days); a basket
    enters a book on the days of its life in that variant (days 0-145, + the extension for the hold timings)."""
    V, D = len(variants), X.shape[0]
    net = np.zeros((V, NB, D))
    c0 = np.zeros((V, NB, D))
    f_rows, r_rows = [], []
    t0 = time.perf_counter()
    for kind, df in (("found", fb), ("random", rb)):
        for k, b in enumerate(df.itertuples(), 1):
            row, daily, C0, ext = basket_trade(X, opens, market, b.tau, b.J, b.qty, variants)
            books = [0] if kind == "found" else [1, 1 + b.slot]
            for v, (tag, *_r) in enumerate(variants):
                sl = slice(b.tau, b.tau + len(daily[tag]))
                for bk in books:
                    net[v, bk, sl] += daily[tag]
                    c0[v, bk, sl] += C0
            keys = (dict(basket=b.basket) if kind == "found" else dict(ref_basket=b.ref_basket, slot=b.slot))
            (f_rows if kind == "found" else r_rows).append(dict(date_i=b.date_i, tau=b.tau, date=b.date, **keys,
                                                                n=b.n, **row))
            if log and k % 5000 == 0:
                log(f"  {kind}: {k} / {len(df)} baskets, {time.perf_counter() - t0:.0f} s")
    return pd.DataFrame(f_rows), pd.DataFrame(r_rows), net, c0


def book_returns(net, c0, variants, dates, fb):
    """Book daily returns net / C0 on the days exp45's found book is active (exp45's book_daily.parquet). The hold
    timings must be active on exactly those days (their extensions fall inside them)."""
    tags = [t for t, *_r in variants]
    v_ref = tags.index("b_2bp_0.5")
    act = c0[v_ref, 0] > 0
    idx = np.flatnonzero(act)
    cols = {}
    for v, tag in enumerate(tags):
        assert (c0[v][:, idx] > 0).all() and (c0[v][:, ~act] == 0).all(), tag
        for b, name in enumerate(BOOKS):
            cols[f"{tag}|{name}"] = net[v, b, idx] / c0[v, b, idx]
    bd = pd.DataFrame(cols, index=pd.Index(dates[idx], name="date"))
    front = {"c0_found": c0[v_ref, 0, idx], "c0_random": c0[v_ref, 1, idx]}
    hold = [v for v, (t, tim, *_r) in enumerate(variants) if tim in HOLD]
    if hold:
        front.update(c0_found_hold=c0[hold[0], 0, idx], c0_random_hold=c0[hold[0], 1, idx])
    front["n_found_active"] = [int(((fb.tau <= t) & (fb.tau + LIFE > t)).sum()) for t in idx]
    for i, (k, v) in enumerate(front.items()):
        bd.insert(i, k, v)
    return bd


def periods(index):
    """all, 2007-2016, 2017-2025, on a DatetimeIndex."""
    y = index.year
    return {"all": np.ones(len(index), bool), "2007-2016": y < E.SPLIT_YEAR, "2017-2025": y >= E.SPLIT_YEAR}


# ---------------------------------------------------------------- step 0 checks
def exposure(P, fb, rb, accepted, log):
    """Composition only (no return): baskets with at least one non-accepted stock and the share of the gross
    notional sum |s_j| P_j,tau-1 in them, found and random, by period of the search date."""
    X = P.values
    rows = []
    for name, df in (("found", fb), ("random", rb)):
        g_all, g_rej, anyrej = [], [], []
        for b in df.itertuples():
            g = np.abs(b.qty) * X[b.tau - 1, b.J]
            rej = ~accepted[b.J]
            g_all.append(g.sum())
            g_rej.append(g[rej].sum())
            anyrej.append(rej.any())
        g_all, g_rej, anyrej = map(np.array, (g_all, g_rej, anyrej))
        yr = df.date.str[:4].astype(int).to_numpy()
        for per, m in (("all", yr > 0), ("2007-2013", yr <= 2013), ("2014-2025", yr >= 2014)):
            rows.append(dict(book=name, search_dates=per, baskets=int(m.sum()),
                             share_with_a_non_accepted_stock=float(anyrej[m].mean()),
                             share_of_gross_notional_in_non_accepted=float(g_rej[m].sum() / g_all[m].sum())))
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "check_exposure.csv", index=False)
    log("baskets and the non-accepted stocks (composition at tau - 1, no return):")
    log(tab.to_string(index=False))
    return tab


def check_reproduction(P, fb, rb, log):
    """(a) and (b), main costs and gross, every basket, rebuilt from the saved quantities, against exp45's
    book_daily.parquet, baskets.csv / random_baskets.parquet, tests.csv and posthoc_diff.csv."""
    t0 = time.perf_counter()
    f_rows, r_rows, net, c0 = all_baskets(P.values, {}, None, fb, rb, AB)
    sec = time.perf_counter() - t0
    bd = book_returns(net, c0, AB, P.index, fb)
    ref = pd.read_parquet(E45 / "results" / "book_daily.parquet")
    rows = []
    same_days = bool(bd.index.equals(ref.index))
    rows.append(dict(check="same book days as exp45", value=f"{len(bd)} vs {len(ref)}", ok=same_days))
    worst = 0.0
    for c in ["c0_found", "c0_random", "n_found_active"] + [f"{t}|{b}" for t, *_r in AB for b in BOOKS]:
        d = float(np.abs(bd[c].to_numpy() - ref[c].to_numpy()).max() / ref[c].std())
        if "|" in c:
            worst = max(worst, d)
        else:
            rows.append(dict(check=f"{c}: max |diff| / sd", value=f"{d:.2e}", ok=d < REPRO_TOL))
    rows.append(dict(check=f"{len(AB) * NB} book columns ((a), (b) x main, gross x {NB} books): worst max |diff| / sd",
                     value=f"{worst:.2e}", ok=worst < REPRO_TOL))
    fx = pd.read_csv(E45 / "results" / "baskets.csv")
    rx = pd.read_parquet(E45 / "results" / "random_baskets.parquet")
    for name, mine, theirs in (("found", f_rows, fx), ("random", r_rows, rx)):
        for t, *_r in AB:
            for m in ("sharpe", "net_return"):
                d = float(np.nanmax(np.abs(mine[f"{t}_{m}"].to_numpy() - theirs[f"{t}_{m}"].to_numpy())))
                rows.append(dict(check=f"per basket, {name}, {t}_{m}: max |diff|", value=f"{d:.2e}", ok=d < 1e-6))
            lq = int((mine[f"{t}_liquidated"].to_numpy() != theirs[f"{t}_liquidated"].to_numpy()).sum())
            rows.append(dict(check=f"per basket, {name}, {t}: liquidation flags that differ", value=lq, ok=lq == 0))
    tref = pd.read_csv(E45 / "results" / "tests.csv").iloc[0]
    mean, se, t, p = E.newey_west(bd["b_2bp_0.5|found"] - bd["b_2bp_0.5|random"])
    rows.append(dict(check="exp45 main test (b, 2 bp, 0.5%): mean, t, p", value=f"{mean:.6e}, {t:.6f}, {p:.6f} "
                     f"(exp45 {tref.mean_diff:.6e}, {tref.t:.6f}, {tref.value:.6f})",
                     ok=abs(t - tref.t) < 1e-4 and abs(p - tref.value) < 1e-4))
    ph = pd.read_csv(E45 / "results" / "posthoc_diff.csv")
    for per, m in periods(bd.index).items():
        r = ph[(ph.variant == "a_2bp_0.5") & (ph.period == per)].iloc[0]
        mean, se, t, p = E.newey_west((bd["a_2bp_0.5|found"] - bd["a_2bp_0.5|random"])[m])
        rows.append(dict(check=f"posthoc (a, 2 bp, 0.5%), {per}: t, p", value=f"{t:.6f}, {p:.6f} (posthoc {r.t:.6f}, "
                         f"{r.p:.6f})", ok=abs(t - r.t) < 1e-4 and abs(p - r.p) < 1e-4))
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "check_reproduction.csv", index=False)
    log("reproduction of exp45 ((a) and (b), main costs and gross, from the saved quantities):")
    log(tab.to_string(index=False))
    return tab, sec


def loop_hold(Pc, Pe, market, qty, bp, fee):
    """The hold timings written out day by day and stock by stock, independently of exp45's functions and of
    simulate_hold. Pc: closes from day -20 on, Pe: execution prices from day 0 on (the opens for (c), the closes
    for bh), market: market days from day 0 on. Decision q_t = (mean of p over t-20..t - p_t) x taper, zero after
    day 145; on a market day x_t = q_{t-1} (x_0 = 0, and 0 after a liquidation), on a closed day x_t = x_{t-1}; P&L
    of x_{t-1} dated t; costs and borrow at Pe_t on x_t; flat from the day after the NAV falls below 25% of C0 =
    0.5 sum |s_j| P_j,-1 (executed on the next market day). The life ends on the first market day >= 145."""
    k = len(qty)
    n = LIFE
    while not market[n - 1]:
        n += 1
    pc = [sum(qty[j] * Pc[i, j] for j in range(k)) for i in range(LIFE + 20)]
    q = []
    for t in range(LIFE):
        i = t + 20
        mu = sum(pc[i - 20:i + 1]) / 21.0
        mult = 1.0 if t < 124 else max((144 - t) / 21.0, 0.0)
        q.append((mu - pc[i]) * mult)
    C0 = 0.5 * sum(abs(qty[j]) * Pc[19, j] for j in range(k))
    net, nav, liq, x_prev = [], C0, -1, 0.0
    for t in range(n):
        if market[t]:
            x = 0.0 if (t == 0 or liq >= 0 or t - 1 >= LIFE) else q[t - 1]
        else:
            x = x_prev
        gross = x_prev * sum(qty[j] * (Pe[t, j] - Pe[t - 1, j]) for j in range(k)) if t > 0 else 0.0
        cost = bp / 1e4 * sum(abs((x - x_prev) * qty[j]) * Pe[t, j] for j in range(k))
        borrow = fee / 252.0 * sum(max(-x * qty[j], 0.0) * Pe[t, j] for j in range(k))
        net.append(gross - cost - borrow)
        nav += net[-1]
        if liq < 0 and nav < 0.25 * C0 and t < n - 1:
            liq = t
        x_prev = x
    assert x_prev == 0.0
    return np.array(net), liq


def check_loop(log):
    """basket_trade in (c) and bh against loop_hold on synthetic closes and opens with closed days (seed 0,
    unrelated to the data); with no closed day, bh must be exp45's (b)."""
    rng = np.random.default_rng(0)
    tau = 30
    D = tau + LIFE + 8
    rows = []
    hv = [v for v in VARIANTS if v[1] in ("c", "bh")]
    for case in range(N_SYNTH):
        k = int(rng.integers(1, 9))
        K = k + int(rng.integers(0, 4))                                   # the basket is a subset of K stocks
        vol = float(rng.choice([0.005, 0.02, 0.06]))
        drift = float(rng.choice([0.0, 0.003, -0.003]))
        kind = case % 5                       # 0: day 145 closed; 1: 144-145; 2: 145-146; 3: random only; 4: none
        market = rng.uniform(size=D) >= 0.05 if kind != 4 else np.ones(D, bool)
        market[0] = True
        if kind == 0:
            market[tau + 145] = False
        elif kind == 1:
            market[tau + 144:tau + 146] = False
        elif kind == 2:
            market[tau + 145:tau + 147] = False
        market[tau + 147:] = True                                         # lives end by day 147
        Xs = np.exp(np.log(rng.uniform(5, 300, K)) + np.cumsum(drift + vol * rng.standard_normal((D, K)), axis=0))
        Os = np.vstack([Xs[:1], Xs[:-1]]) * np.exp(0.5 * vol * rng.standard_normal((D, K)))
        stale = rng.uniform(size=(D, K)) < 0.03                           # some opens equal to the previous close
        Os[1:][stale[1:]] = Xs[:-1][stale[1:]]
        for d in range(1, D):                                             # closed: the previous close repeated
            if not market[d]:
                Xs[d] = Xs[d - 1]
                Os[d] = Xs[d - 1]
        J = np.sort(rng.choice(K, k, replace=False))
        qty = rng.standard_normal(k)
        qty *= rng.uniform(1, 40) / (0.5 * np.abs(qty) @ Xs[tau - 1, J])  # C0 in the range of the real baskets
        row, daily, C0, ext = basket_trade(Xs, {"O": Os}, market, tau, J, qty, hv + AB)
        for tag, tim, bp, fee in hv:
            Pe = (Os if tim == "c" else Xs)[tau:][:, J]
            ln, liq = loop_hold(Xs[tau - 20:][:, J], Pe, market[tau:], qty, bp, fee)
            same_len = len(ln) == len(daily[tag])
            d = float(np.abs(ln - daily[tag]).max()) if same_len else np.inf
            lq = row[f"{tag}_liq_day"]
            rows.append(dict(case=case, kind=kind, k=k, vol=vol, drift=drift, variant=tag, ext=ext, days=len(ln),
                             same_length=same_len, max_abs_diff=d, liq_loop=liq, liq_simulate_hold=lq,
                             same_liq=liq == lq, liq_then_closed=bool(liq >= 0 and not market[tau + liq + 1]),
                             C0=C0, scale=float(np.abs(ln).max()), rel_diff=d / float(np.abs(ln).max())))
        if kind == 4:                                                     # no closed day: bh is exp45's (b)
            for cost in ("2bp_0.5", "gross"):
                rows.append(dict(case=case, kind=kind, variant=f"b_closed_{cost} vs b_{cost}, no closed day",
                                 max_abs_diff=float(np.abs(daily[f"b_closed_{cost}"] - daily[f"b_{cost}"]).max()),
                                 same_length=True, same_liq=row[f"b_closed_{cost}_liq_day"] == row[f"b_{cost}_liq_day"]))
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "check_loop.csv", index=False)
    lp = tab[tab.variant.isin([t for t, *_r in hv])]
    worst = float(tab.max_abs_diff.max())
    n_liq = int((lp.liq_loop >= 0).sum())
    ok = (worst < LOOP_TOL and bool(tab.same_length.all()) and bool(tab.same_liq.all()) and 0 < n_liq < len(lp)
          and int(lp.liq_then_closed.sum()) > 0 and int((lp.ext > 0).sum()) > 0)
    res = dict(cases=N_SYNTH, runs=len(lp), worst=worst, liquidated=n_liq, liq_then_closed=int(lp.liq_then_closed.sum()),
               extended=int((lp.ext > 0).sum()), worst_rel=float(lp.rel_diff.max()), max_scale=float(lp.scale.max()),
               ok=ok)
    log(f"hold timings ((c) and b_closed) against the day-by-day loop: {len(lp)} synthetic basket-variants "
        f"({N_SYNTH} baskets x {len(hv)}, C0 1-40), largest daily |P&L| {res['max_scale']:.1f}, worst max |diff| "
        f"{worst:.2e} (limit {LOOP_TOL:.0e}; relative {res['worst_rel']:.1e}), including "
        f"b_closed = (b) with no closed day; liquidated {n_liq}, of which followed by a closed day "
        f"{res['liq_then_closed']}; lives extended {res['extended']}; same lengths and liquidation days "
        f"{bool(tab.same_length.all() and tab.same_liq.all())}; ok {ok}")
    return res


def step0(log):
    """--check: md5, opens and stop rule (before any strategy return), composition, reproduction of exp45 (a) and
    (b), loop, timing. No return in (c), c_yahoo16 or b_closed on the real data."""
    t_start = time.perf_counter()
    md = header(log, "check")
    md.to_csv(RES / "check_md5.csv", index=False)
    P, L = load_prices(log=False), load_prices()
    assert P.shape == (5449, 345) and list(P.columns) == list(L.columns)
    O, O16, ds = build_opens(P, L.values, pd.read_parquet(YAHOO), log)
    misc = [dict(check="md5 of the five expected files", value="all as expected", ok=True),
            dict(check="closed-market days = panel days without any Yahoo row", value=ds["closed_equals_no_yahoo"],
                 ok=ds["closed_equals_no_yahoo"]),
            dict(check="exp42's window: same days, same shares (< 1e-12), same accepted stocks",
                 value=str({k: v for k, v in ds["exp42_window"].items() if k != "ok"}), ok=ds["exp42_window"]["ok"]),
            dict(check="stocks not accepted (exp42's limit of 17 not applied)", value=ds["not_accepted"], ok=True),
            dict(check=f"c_yahoo16: non-accepted stocks with share >= {YAHOO16_MIN} are 16, all NASDAQ (UW)",
                 value=f"{ds['n_yahoo16']} {ds['yahoo16_exchanges']}",
                 ok=ds["n_yahoo16"] == 16 and ds["yahoo16_exchanges"] == ["UW"]),
            dict(check=f"opens replaced <= {100 * MAX_BAD_SHARE}% of the accepted stock-days",
                 value=f"{ds['opens_replaced']} ({100 * ds['opens_replaced_share']:.4f}%)",
                 ok=ds["opens_replaced_share"] <= MAX_BAD_SHARE)]

    def save_misc():
        pd.DataFrame(misc).to_csv(RES / "check_misc.csv", index=False)

    if ds["stop"] or not all(m["ok"] for m in misc):
        save_misc()
        raise SystemExit("the opens' check failed or the stop rule fired: stop before any strategy return")
    fb, rb = load_baskets()
    log(f"baskets: {len(fb)} found, {len(rb)} random")
    exposure(P, fb, rb, ds["accepted"], log)
    market = ~ds["closed"]
    ext = np.array([life_extension(market, t) for t in sorted(set(fb.tau))])
    misc.append(dict(check="search dates whose day 145 is a closed day (life extended to the next market day)",
                     value=f"{int((ext > 0).sum())} of {len(ext)}, extension {sorted(set(ext[ext > 0].tolist()))} days",
                     ok=True))
    rep, sec_ab = check_reproduction(P, fb, rb, log)
    misc.append(dict(check="reproduction of exp45 (check_reproduction.csv)", value=f"{int(rep.ok.sum())} / {len(rep)}",
                     ok=bool(rep.ok.all())))
    lr = check_loop(log)
    misc.append(dict(check=f"(c) and b_closed vs the day-by-day loop, < {LOOP_TOL:.0e}",
                     value=f"{lr['worst']:.2e}; {lr['runs']} runs, {lr['liquidated']} liquidated, "
                           f"{lr['liq_then_closed']} liquidated before a closed day, {lr['extended']} extended",
                     ok=lr["ok"]))
    pred_h = (11 / 4 * sec_ab * 1.5 + 120) / 3600       # 11 variants instead of 4, open arrays, summary
    misc.append(dict(check=f"predicted time of --run <= {MAX_HOURS} h", value=f"{pred_h:.3f} h ((a)+(b) on every basket "
                     f"{sec_ab:.0f} s)", ok=pred_h <= MAX_HOURS))
    save_misc()
    log(pd.DataFrame(misc).to_string(index=False))
    log(f"step 0: {time.perf_counter() - t_start:.0f} s")
    if not all(m["ok"] for m in misc):
        raise SystemExit("a check of step 0 failed: stop")
    log("step 0 passed")


# ---------------------------------------------------------------- step 2
def results(P, opens, market, fb, rb, log):
    """baskets_c.csv, random_baskets_c.parquet, book_daily.parquet, summary.csv, tests.csv."""
    t0 = time.perf_counter()
    f_rows, r_rows, net, c0 = all_baskets(P.values, opens, market, fb, rb, VARIANTS, log)
    log(f"every basket, {len(VARIANTS)} variants: {time.perf_counter() - t0:.0f} s")
    f_rows.to_csv(RES / "baskets_c.csv", index=False)
    r_rows.to_parquet(RES / "random_baskets_c.parquet", index=False)
    bd = book_returns(net, c0, VARIANTS, P.index, fb)
    bd.to_parquet(RES / "book_daily.parquet")
    ref = pd.read_parquet(E45 / "results" / "book_daily.parquet")
    worst = max(float(np.abs(bd[c] - ref[c]).max() / ref[c].std()) for c in ref.columns if c.split("|")[0] in
                [t for t, *_r in AB])
    log(f"(a) and (b) rebuilt vs exp45's book_daily.parquet: worst max |diff| / sd {worst:.2e}")
    per = periods(bd.index)
    rows = []

    def add(block, config, variant, period, measure, value):
        rows.append(dict(block=block, config=config, variant=variant, period=period, measure=measure,
                         value=float(value), descriptive_extra=variant in DESCRIPTIVE))

    R = {(t, b): bd[f"{t}|{b}"].to_numpy() for t, *_r in VARIANTS for b in BOOKS}
    for tag, *_r in VARIANTS:
        for pname, m in per.items():
            sh = {b: E.sharpe(R[tag, b][m]) for b in BOOKS}
            for b in ("found", "random"):
                mean, se, t, p = E.newey_west(R[tag, b][m])
                add("book", b, tag, pname, "Sharpe", sh[b])
                add("book", b, tag, pname, "mean daily return", mean)
                add("book", b, tag, pname, "Newey-West t of the mean", t)
                add("book", b, tag, pname, "days", m.sum())
            place = np.array([sh[f"place_{r + 1}"] for r in range(E.N_RANDOM)])
            add("book", "found", tag, pname, "percentile of the Sharpe among the 20 in-place random books",
                percentile_of(np.array([sh["found"]]), place))
            add("book", "place", tag, pname, "Sharpe of the 20 in-place random books, median", np.median(place))
            add("book", "place", tag, pname, "Sharpe of the 20 in-place random books, min", place.min())
            add("book", "place", tag, pname, "Sharpe of the 20 in-place random books, max", place.max())
            d = R[tag, "found"][m] - R[tag, "random"][m]
            mean, se, t, p = E.newey_west(d)
            add("difference", "found - random", tag, pname, "mean daily return difference", mean)
            add("difference", "found - random", tag, pname, "Newey-West se", se)
            add("difference", "found - random", tag, pname, "Newey-West t", t)
            add("difference", "found - random", tag, pname, "p, two-sided", p)
            add("difference", "found - random", tag, pname, "daily correlation of the two books",
                np.corrcoef(R[tag, "found"][m], R[tag, "random"][m])[0, 1])
    for cost, (tc, ta, tb) in (("main costs", ("c_2bp_0.5", "a_2bp_0.5", "b_2bp_0.5")),
                               ("gross", ("c_gross", "a_gross", "b_gross"))):
        for pname, m in per.items():
            for what in ("found", "random", "difference"):
                if what == "difference":
                    xs = [float((R[t, "found"][m] - R[t, "random"][m]).mean()) for t in (tc, ta, tb)]
                    lab = "mean daily return difference"
                else:
                    xs = [E.sharpe(R[t, what][m]) for t in (tc, ta, tb)]
                    lab = f"Sharpe of the {what} book"
                xc, xa, xb = xs
                add("recovery", what, cost, pname, f"{lab}: (X_c - X_b) / (X_a - X_b)", (xc - xb) / (xa - xb))
                add("recovery", what, cost, pname, f"{lab}: X_a", xa)
                add("recovery", what, cost, pname, f"{lab}: X_b", xb)
                add("recovery", what, cost, pname, f"{lab}: X_c", xc)
    for name, df in (("found", f_rows), ("random", r_rows)):
        add("baskets", name, "", "all", "baskets", len(df))
        add("baskets", name, "", "all", "baskets with the life extended (day 145 closed)", (df.ext > 0).sum())
        for tag, *_r in VARIANTS:
            add("baskets", name, tag, "all", "share with positive net profit", (df[f"{tag}_net_return"] > 0).mean())
            add("baskets", name, tag, "all", "mean Sharpe per basket", df[f"{tag}_sharpe"].mean())
            add("baskets", name, tag, "all", "median Sharpe per basket", df[f"{tag}_sharpe"].median())
            add("baskets", name, tag, "all", "share liquidated", df[f"{tag}_liquidated"].mean())
            add("baskets", name, tag, "all", "leverage at entry, median", df[f"{tag}_lev_entry"].median())
            add("baskets", name, tag, "all", "turnover over the life / C0, median", df[f"{tag}_turnover"].median())
    add("calendar", "book days", "", "all", "book days", len(bd))
    add("calendar", "book days", "", "all", "closed-market book days", (~market)[np.isin(P.index, bd.index)].sum())
    e42 = pd.read_csv(E42 / "results" / "summary.csv", dtype=str)
    for cname, seed, lab in (("cnncost", "mean", "CNN with costs (mean of the seeds)"),
                             ("rev20", "-", "residual reversal 20 days"), ("rev5", "-", "residual reversal 5 days")):
        v = e42[(e42.config == cname) & (e42.timing == "open") & (e42.seed == seed)]
        assert len(v) == 1, cname
        add("exp42 reference", lab, "c (exp42 'open')", "2017-2025", "net Sharpe at 2 bp", float(v.sharpe_net_two.iloc[0]))
    summ = pd.DataFrame(rows)
    summ.to_csv(RES / "summary.csv", index=False)

    def get(block, config, variant, period, measure):
        x = summ[(summ.block == block) & (summ.config == config) & (summ.variant == variant) &
                 (summ.period == period) & (summ.measure == measure)]
        assert len(x) == 1, (block, config, variant, period, measure)
        return float(x.value.iloc[0])

    d = R[MAIN, "found"] - R[MAIN, "random"]
    mean, se, t, p = E.newey_west(d)
    if p < 0.05:
        reading = ("p < 0.05, positive: the advantage of the choice of the assets survives the execution at the open"
                   if mean > 0 else "p < 0.05, negative: at the open the choice of the assets does worse than chance")
    else:
        reading = ("p >= 0.05: at the open the choice of the assets is not distinguishable from chance, and the "
                   "advantage seen in (a) cannot be executed")
    sh = {(t_, b): get("book", b, t_, "all", "Sharpe") for t_ in ("a_2bp_0.5", "b_2bp_0.5", "c_2bp_0.5")
          for b in ("found", "random")}

    def between(x, u, v):
        return bool(min(u, v) <= x <= max(u, v))

    p1f = between(sh["c_2bp_0.5", "found"], sh["b_2bp_0.5", "found"], sh["a_2bp_0.5", "found"])
    p1r = between(sh["c_2bp_0.5", "random"], sh["b_2bp_0.5", "random"], sh["a_2bp_0.5", "random"])
    da = get("difference", "found - random", "a_2bp_0.5", "all", "mean daily return difference")
    trows = [
        dict(item="main test: mean daily net return, found book minus random book, timing (c), 2 bp, 0.5% borrow, "
                  "Newey-West 21 lags, two-sided", value=p, mean_diff=mean, se=se, t=t, days=len(d), holds=np.nan),
        dict(item=f"reading rule: {reading}", value=np.nan),
        dict(item="prediction 1, found book: net Sharpe in (c) between (b) and (a)", value=sh["c_2bp_0.5", "found"],
             low=sh["b_2bp_0.5", "found"], high=sh["a_2bp_0.5", "found"], holds=p1f),
        dict(item="prediction 1, random book: net Sharpe in (c) between (b) and (a)", value=sh["c_2bp_0.5", "random"],
             low=sh["b_2bp_0.5", "random"], high=sh["a_2bp_0.5", "random"], holds=p1r),
        dict(item="prediction 1 (both books)", value=np.nan, holds=p1f and p1r),
        dict(item="prediction 2: mean difference in (c) between 0 and the one in (a)", value=mean, low=0.0, high=da,
             holds=between(mean, 0.0, da)),
        dict(item="prediction 3: main test p > 0.05", value=p, holds=bool(p > 0.05)),
    ]
    for tag in DESCRIPTIVE:
        for pname in per:
            trows.append(dict(item=f"descriptive, not a test: {tag}, found - random, {pname}",
                              value=get("difference", "found - random", tag, pname, "p, two-sided"),
                              mean_diff=get("difference", "found - random", tag, pname, "mean daily return difference"),
                              se=get("difference", "found - random", tag, pname, "Newey-West se"),
                              t=get("difference", "found - random", tag, pname, "Newey-West t"),
                              days=get("book", "found", tag, pname, "days"), holds=np.nan))
    tests = pd.DataFrame(trows)
    tests.to_csv(RES / "tests.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 110)
    log(summ.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log(tests.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


def step2(log):
    """--run: preregistration committed and unchanged, the opens again (same rule), then every variant."""
    header(log, "run")
    pre = HERE / "preregistration.md"
    rel = pre.relative_to(ROOT).as_posix()
    committed = git("log", "-1", "--format=%h %ad", "--date=iso", "--", rel)
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode != 0
    log(f"preregistration: last commit {committed or 'NONE'}; changed since: {dirty}")
    if not committed or dirty:
        raise SystemExit("preregistration.md is not committed or has changed since: stop")
    P, L = load_prices(log=False), load_prices()
    O, O16, ds = build_opens(P, L.values, pd.read_parquet(YAHOO), log)
    if ds["stop"] or not ds["exp42_window"]["ok"] or not ds["closed_equals_no_yahoo"] or ds["n_yahoo16"] != 16:
        raise SystemExit("the opens' check differs from step 0: stop")
    fb, rb = load_baskets()
    results(P, {"O": O, "O16": O16}, ~ds["closed"], fb, rb, log)
    for f in sorted(RES.iterdir()):
        if f.name != "log.txt":
            log(f"md5 results/{f.name}: {md5(f)} ({f.stat().st_size / 1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="step 0")
    g.add_argument("--run", action="store_true", help="step 2")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    log = Log(RES / "log.txt")
    t0 = time.perf_counter()
    try:
        step0(log) if a.check else step2(log)
    except SystemExit as e:
        log(f"STOP: {e}")
        raise
    except Exception as e:
        log(f"STOP: {type(e).__name__}: {e}")
        raise
    log(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
