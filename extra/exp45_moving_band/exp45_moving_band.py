"""exp45 (extra, post-thesis): moving-band statistical arbitrages (Johansson, Schmelzer and Boyd, Optimization and
Engineering 26, 2025; arXiv 2402.08108) on the thesis's price panel.

At every search date tau = 521, 542, ... (every 21 days, tau <= 5,449 - 146) the method looks, on the 521 days
before tau, for the quantities s of the 345 stocks that maximise the variation of the basket value p_t = P_t s,
f(s) = sum_t (p_t - p_{t-1})^2, while p stays within 1 of its 21-day moving average and the l1 leverage stays within
100 (prices scaled by their window mean). f is convex and is maximised by the convex-concave procedure: linearise at
the current point, solve a linear programme (scipy.optimize.linprog, HiGHS), at most 5 times. Small positions are
cleaned away and the procedure is repeated on the rest, as in the official code (cvxstatarb). 10 initialisations per
date; the distinct asset sets are the found baskets. Each is traded for 146 days with position mu_t - p_t (21-day
moving average), tapered to zero over days 124-144. The comparison: for every found basket, 20 random supports of
the same size, with the same problem solved on the fixed support and the same rule. Preregistered in
preregistration.md (this folder), committed alone before any out-of-sample result.

Reused (nothing copied or rewritten): src/data_io.load_prices, src/features.variance_ratio,
src/diagnostics.phi2, half_life, percentile_of. Everything this script writes stays in
extra/exp45_moving_band/results/; files outside the folder are only read.

    python -I -B extra/exp45_moving_band/exp45_moving_band.py --check   # step 0: checks, simulation, timing
    python -I -B extra/exp45_moving_band/exp45_moving_band.py --run     # step 2: every date, out of sample
"""
import sys
sys.dont_write_bytecode = True                         # no __pycache__ in experiments/, src/ or the root

import os
# BLAS threads left at their default (exp44); scipy's HiGHS dual simplex runs serially in each process

import pathlib, time, argparse, hashlib, subprocess, datetime, platform

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import multiprocessing as mp
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
from scipy import stats

import config as cfg
from src.data_io import load_prices
from src.features import variance_ratio
from src.diagnostics import phi2, half_life, percentile_of

RES = HERE / "results"
TAG = "consegna-17-11"
PRICES_MD5 = "2fb87fd16ef464d635b294966ded15e4"       # exp44's log
YAHOO = ROOT / "extra" / "exp42_open_execution" / "data" / "yahoo_ohlc_2026-11-15.parquet"
EXP34 = cfg.RESULTS / "exp34_summary.csv"

SEED = 45                                              # one stream: date seeds, then the simulation's
WIN, MEM, STEP = 521, 21, 21                           # estimation window (500 + 21), moving average, date spacing
LIFE, TAPER0, TAPER1 = 146, 124, 144                   # days 0-145 active; x (144 - t) / 21 on days 124-144
PERSIST_DAYS = 125                                     # days 0-124 for the variance ratios, phi^2, half-life
N_INIT, MAX_ITER, TOL_REL = 10, 5, 1e-3
BAND, LEV, KEEP = 1.0, 100.0, 0.05
N_RANDOM, MAX_REDRAW = 20, 1000
C0_FRAC, LIQ = 0.5, 0.25
YEAR, NW_LAGS = 252, 21
FEAS_TOL = 1e-6
N_PROC = 20
MAX_HOURS = 4.0
SPLIT_YEAR = 2017                                      # 2007-2016 and 2017-2025
VARIANTS = [                                           # (tag, timing, bp per side, annual borrow fee)
    ("b_2bp_0.5", "b", 2.0, 0.005),                    # main
    ("b_gross", "b", 0.0, 0.0),
    ("b_0bp_0.5", "b", 0.0, 0.005),
    ("b_5bp_0.5", "b", 5.0, 0.005),
    ("b_2bp_2.5", "b", 2.0, 0.025),
    ("a_2bp_0.5", "a", 2.0, 0.005),
    ("a_gross", "a", 0.0, 0.0),
    ("a_0bp_0.5", "a", 0.0, 0.005),
    ("a_5bp_0.5", "a", 5.0, 0.005),
    ("a_2bp_2.5", "a", 2.0, 0.025),
]
MAIN = "b_2bp_0.5"
BOOKS = ["found", "random"] + [f"place_{r + 1}" for r in range(N_RANDOM)]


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


def keep_awake():
    """Windows: keep the system out of sleep while this process runs (no setting is changed)."""
    if sys.platform == "win32":
        import ctypes
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001))
    return False


def header(log, mode):
    """Date, HEAD, tag, versions and md5 of the files read; stops if the tag or the price md5 is wrong."""
    head, tag = git("rev-parse", "HEAD"), git("rev-parse", "--verify", "--quiet", f"{TAG}^{{commit}}")
    log("=" * 100)
    log(f"exp45 --{mode}  {datetime.datetime.now().isoformat(timespec='seconds')}  ({platform.node()})")
    log(f"HEAD {head}; tag {TAG}: {'exists, ' + tag if tag else 'MISSING'}")
    if not tag:
        raise SystemExit(f"tag {TAG} not found: stop")
    log(f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}; "
        f"BLAS threads: default (OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}); cores {os.cpu_count()}")
    h = md5(cfg.PRICES_PKL)
    log(f"md5 data/prices.pkl: {h} (expected {PRICES_MD5}: {h == PRICES_MD5})")
    for p in (EXP34, ROOT / "config.py"):
        log(f"md5 {p.relative_to(ROOT).as_posix()}: {md5(p)}")
    if h != PRICES_MD5:
        raise SystemExit("md5 of data/prices.pkl differs from exp44's: stop")


def search_dates(n_days):
    """tau = 521, 542, ... with tau <= n_days - LIFE."""
    return list(range(WIN, n_days - LIFE + 1, STEP))


def date_seeds(n_dates):
    """The single stream default_rng(45): two seeds per date (initialisations, random supports), then the seed of
    the simulated check of step 0."""
    master = np.random.default_rng(SEED)
    seeds = master.integers(0, 2 ** 63 - 1, size=(n_dates, 2))
    return seeds, int(master.integers(0, 2 ** 63 - 1))


# ---------------------------------------------------------------- the problem on one window
class Window:
    """The 521 days before tau: prices divided by their window mean (Ps), the rows t = 21..520 (A), their 21-day
    moving average mu_t = mean of rows t-20..t (MA), D = A - MA (|D s| <= 1 is the band), Pbar = mean of A
    (the leverage weights). Row 0 enters nothing: mu_21 uses rows 1..21."""
    def __init__(self, W):
        W = np.asarray(W, float)
        assert W.shape[0] == WIN
        self.W = W
        self.m = W.mean(axis=0)
        Ps = W / self.m
        self.A = Ps[MEM:]                                               # (500, n)
        cs = np.vstack([np.zeros(Ps.shape[1]), np.cumsum(Ps, axis=0)])
        MA = (cs[MEM + 1:WIN + 1] - cs[1:WIN - MEM + 1]) / MEM           # t = 21..520: rows t-20..t
        self.D = self.A - MA
        self.Pbar = self.A.mean(axis=0)
        self.n = W.shape[1]


def f_value(A, s):
    """f(s) = sum_{t=22..520} (p_t - p_{t-1})^2 with p = A s on rows 21..520."""
    return float((np.diff(A @ s) ** 2).sum())


def gradient_p(p):
    """d f / d p on rows 21..520: 2(p_21 - p_22), 2(2p_t - p_{t-1} - p_{t+1}), 2(p_520 - p_519)."""
    d = np.diff(p)
    g = np.empty(len(p))
    g[0], g[-1] = -2 * d[0], 2 * d[-1]
    g[1:-1] = 2 * (d[:-1] - d[1:])
    return g


def ccp(win, J, s_start, keep_hist=False):
    """The convex-concave procedure on the assets J (indices) from s_start (scaled units): at most MAX_ITER linear
    programmes max g_k' p s.t. |D_J s| <= 1, Pbar_J |s| <= 100, with s = s+ - s-; stops when the optimal value
    (unscaled gradient) changes by less than TOL_REL in relative terms. The gradient is divided by its largest
    entry before the solve (the solution does not change). Returns (s, history, ok)."""
    D, A, Pb = win.D[:, J], win.A[:, J], win.Pbar[J]
    k = len(J)
    A_ub = np.block([[D, -D], [-D, D], [Pb[None, :], Pb[None, :]]])
    b_ub = np.r_[np.full(2 * D.shape[0], BAND), LEV]
    s = np.asarray(s_start, float)
    hist, v_prev = [], None
    for it in range(MAX_ITER):
        c = A.T @ gradient_p(A @ s)
        sc = float(np.abs(c).max())
        if not np.isfinite(sc) or sc == 0:
            return s, hist, False
        t0 = time.perf_counter()
        r = linprog(-np.r_[c, -c] / sc, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
        dt = time.perf_counter() - t0
        if r.status != 0 or r.x is None:
            hist.append(dict(iter=it + 1, n_assets=k, status=int(r.status), seconds=dt))
            return s, hist, False
        s = r.x[:k] - r.x[k:]
        v = float(c @ s)
        hist.append(dict(iter=it + 1, n_assets=k, status=0, seconds=dt, lp_value=v, f=f_value(A, s),
                         band_max=float(np.abs(D @ s).max()), leverage=float(Pb @ np.abs(s))))
        if v_prev is not None and abs(v - v_prev) <= TOL_REL * abs(v_prev):
            break
        v_prev = v
    return s, hist, True


def shares(win, J, s):
    """|s_j| Pbar_j as a share of the total."""
    w = np.abs(s) * win.Pbar[J]
    tot = w.sum()
    return w / tot if tot > 0 else np.zeros_like(w)


def search(win, s0):
    """One initialisation: CCP on every asset, then the official cleaning (keep |s_j| Pbar_j > 5% of the total; if
    some were dropped, CCP again on the rest from the remaining s, until none is dropped). Returns a dict (J, s in
    scaled units, quantities in original units, f, rounds) or None, and the list of rounds."""
    J = np.arange(win.n)
    s = np.asarray(s0, float)
    rounds = []
    while True:
        s, hist, ok = ccp(win, J, s)
        keep = shares(win, J, s) > KEEP if ok else np.zeros(len(J), bool)
        rounds.append(dict(n_in=len(J), n_keep=int(keep.sum()), ok=ok, hist=hist,
                           J_in=J.copy(), kept=J[keep].copy()))
        if not ok or not keep.any():
            return None, rounds
        if keep.all():
            break
        J, s = J[keep], s[keep]
    return dict(J=J, s=s, qty=s / win.m[J], f=f_value(win.A[:, J], s), n_rounds=len(rounds),
                n_lp=sum(len(r["hist"]) for r in rounds), leverage=float(win.Pbar[J] @ np.abs(s))), rounds


def random_basket(win, rng, n):
    """A random support of n assets (sorted), one initialisation uniform on [0, 1], CCP on the fixed support, no
    cleaning. Redrawn if an LP fails or fewer than min(2, n) assets have |s_j| Pbar_j > 5% of the total. Returns
    (basket dict, redraws)."""
    for redraws in range(MAX_REDRAW):
        J = np.sort(rng.choice(win.n, n, replace=False))
        s0 = rng.uniform(0, 1, n)
        s, hist, ok = ccp(win, J, s0)
        if ok and int((shares(win, J, s) > KEEP).sum()) >= min(2, n):
            return dict(J=J, s=s, qty=s / win.m[J], f=f_value(win.A[:, J], s), n_rounds=1, n_lp=len(hist),
                        leverage=float(win.Pbar[J] @ np.abs(s))), redraws
    raise RuntimeError(f"no valid random support of {n} assets in {MAX_REDRAW} draws")


# ---------------------------------------------------------------- trading
def simulate(x, p, G, Spos, Sneg, C0, bp, borrow, liquidate=True):
    """Daily net P&L of the position x_t (basket units held after the close of t): gross x_{t-1}(p_t - p_{t-1}),
    trading cost bp/1e4 |x_t - x_{t-1}| sum_j |s_j| P_jt, borrow fee borrow/252 sum_j max(-x_t s_j, 0) P_jt. With
    liquidate, the position is zero from the day after the NAV (C0 + cumulative net) falls below 25% of C0.
    Returns (net, gross, x, liquidation day or -1)."""
    def pnl(x):
        dx = np.diff(np.r_[0.0, x])
        trade = bp / 1e4 * np.abs(dx) * G
        fee = borrow / YEAR * np.where(x > 0, x * Sneg, -x * Spos)
        gross = np.r_[0.0, x[:-1] * np.diff(p)]
        return gross - trade - fee, gross
    net, gross = pnl(x)
    liq = -1
    if liquidate:
        bad = np.flatnonzero(C0 + np.cumsum(net) < LIQ * C0)
        if bad.size and bad[0] < len(x) - 1:
            liq = int(bad[0])
            x = x.copy()
            x[liq + 1:] = 0.0
            net, gross = pnl(x)
    return net, gross, x, liq


def sharpe(r):
    """Annualised Sharpe of a daily series; NaN if flat."""
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(YEAR)) if sd > 0 else np.nan


def legs(P, qty):
    """Per day: gross notional sum |s_j| P_j, long notional, short notional of one basket unit."""
    return P @ np.abs(qty), P @ np.maximum(qty, 0), P @ np.maximum(-qty, 0)


def oos_arrays(X, tau, J, qty):
    """Days 0-145 from tau: basket value p, its 21-day moving average mu (days -20.. enter the first ones), the
    tapered position q = (mu - p) x multiplier, the per-unit notionals and C0 = 0.5 sum_j |s_j| P_j,tau-1."""
    J = np.asarray(J)
    blk = X[tau - MEM + 1:tau + LIFE][:, J]                             # days -20 .. 145
    pa = blk @ qty
    c = np.cumsum(np.r_[0.0, pa])
    mu = (c[MEM:] - c[:-MEM]) / MEM                                     # mu_t, t = 0..145
    p = pa[MEM - 1:]
    t = np.arange(LIFE)
    mult = np.ones(LIFE)
    mult[TAPER0:] = np.clip((TAPER1 - t[TAPER0:]) / MEM, 0, None)
    q = (mu - p) * mult
    G, Spos, Sneg = legs(blk[MEM - 1:], qty)
    C0 = C0_FRAC * float(np.abs(qty) @ X[tau - 1, J])
    return p, mu, q, G, Spos, Sneg, C0


def evaluate(X, tau, J, qty, in_sample):
    """Out of sample (days 0-145 from tau) for every variant; the persistence of p over days 0-124; with in_sample
    the same rule on the estimation window (days 21-520, no taper, no liquidation, flat on the last day).
    Returns (row of measures, {variant: daily net (146,)}, C0)."""
    J = np.asarray(J)
    p, mu, q, G, Spos, Sneg, C0 = oos_arrays(X, tau, J, qty)
    pos = {"a": q, "b": np.r_[0.0, q[:-1]]}
    row = dict(C0=C0, band_oos_max=float(np.abs(mu - p)[:TAPER0].max()))
    daily = {}
    for tag, tim, bp, fee in VARIANTS:
        net, gross, x, liq = simulate(pos[tim], p, G, Spos, Sneg, C0, bp, fee)
        daily[tag] = net
        nz = np.flatnonzero(x != 0)
        row.update({f"{tag}_net_return": float(net.sum() / C0), f"{tag}_sharpe": sharpe(net / C0),
                    f"{tag}_liquidated": liq >= 0, f"{tag}_liq_day": liq,
                    f"{tag}_lev_entry": float(abs(x[nz[0]]) * G[nz[0]] / C0) if nz.size else 0.0,
                    f"{tag}_turnover": float((np.abs(np.diff(np.r_[0.0, x])) * G).sum() / C0)})
    pp = p[:PERSIST_DAYS]
    for k in (5, 10, 20):
        row[f"oos_vr{k}"] = float(variance_ratio(pp[None, :], k)[0])
    row["oos_phi2"] = phi2(pp)
    row["oos_half_life"] = half_life(row["oos_phi2"]) if np.isfinite(row["oos_phi2"]) else np.nan
    if in_sample:
        Wj = X[tau - WIN:tau][:, J]
        pw = Wj @ qty
        cw = np.cumsum(np.r_[0.0, pw])
        muw = (cw[MEM:] - cw[:-MEM]) / MEM                              # t = 20..520
        qi = muw[1:] - pw[MEM:]                                         # t = 21..520
        row["band_is_max"] = float(np.abs(qi).max())
        Gi, Spi, Sni = legs(Wj[MEM:], qty)
        for tim in ("a", "b"):
            x = qi.copy() if tim == "a" else np.r_[0.0, qi[:-1]]
            x[-1] = 0.0
            for tag, bp, fee in (("2bp_0.5", 2.0, 0.005), ("gross", 0.0, 0.0)):
                net, _, _, _ = simulate(x, pw[MEM:], Gi, Spi, Sni, C0, bp, fee, liquidate=False)
                row[f"is_{tim}_{tag}_sharpe"] = sharpe(net / C0)
                row[f"is_{tim}_{tag}_net_return"] = float(net.sum() / C0)
    return row, daily, C0


# ---------------------------------------------------------------- one date (worker)
_X = None
_NAMES = None
_LOG = None


def _init_worker(log_path):
    global _X, _NAMES, _LOG
    P = load_prices(log=False)
    _X, _NAMES = P.values, list(P.columns)
    _LOG = log_path


def _wlog(s):
    with open(_LOG, "a", encoding="utf-8") as fh:
        fh.write(s + "\n")


def basket_row(b, win):
    """Scalar description of a basket."""
    J = np.asarray(b["J"])
    return dict(n=len(J), assets=" ".join(map(str, J)), names=" | ".join(_NAMES[j] for j in J),
                quantities=" ".join(f"{v:.10g}" for v in b["qty"]), f=b["f"], leverage_scaled=b["leverage"],
                n_rounds=b["n_rounds"], n_lp=b["n_lp"],
                n_effective=int((shares(win, J, b["s"]) > KEEP).sum()))


def do_date(args):
    """Every initialisation of one date, the found baskets (distinct asset sets, first kept), their 20 random
    supports each; with mode "run" also the in-sample and out-of-sample measures and the book contributions.
    mode "check": search only (no trading at all), with the LP history of every initialisation."""
    i, tau, seeds, mode = args
    t_start = time.perf_counter()
    X = _X
    win = Window(X[tau - WIN:tau])
    S0 = np.random.default_rng(int(seeds[0])).uniform(0, 1, (N_INIT, win.n))
    found, seen, inits, lp_rows = [], set(), [], []
    for k in range(N_INIT):
        t0 = time.perf_counter()
        b, rounds = search(win, S0[k])
        sec = time.perf_counter() - t0
        key = frozenset(b["J"].tolist()) if b else None
        dup = bool(b) and key in seen
        if b and not dup:
            seen.add(key)
            found.append(b)
        inits.append(dict(date_i=i, tau=tau, init=k + 1, ok=b is not None, duplicate=dup,
                          n=len(b["J"]) if b else 0, f=b["f"] if b else np.nan, rounds=len(rounds),
                          lp=sum(len(r["hist"]) for r in rounds), seconds=sec))
        if mode == "check":
            for rr, r in enumerate(rounds, 1):
                prev_kept = rounds[rr - 2]["kept"] if rr > 1 else None
                for h in r["hist"]:
                    lp_rows.append(dict(date_i=i, tau=tau, init=k + 1, round=rr, n_in=r["n_in"], n_keep=r["n_keep"],
                                        round_ok=r["ok"],
                                        J_is_prev_kept=bool(prev_kept is None or np.array_equal(r["J_in"],
                                                                                                 prev_kept)),
                                        **h))
            if b:                                                       # the final basket passes the threshold
                inits[-1]["final_all_above_threshold"] = bool((shares(win, b["J"], b["s"]) > KEEP).all())
    t_found = time.perf_counter() - t_start
    rng_r = np.random.default_rng(int(seeds[1]))
    randoms = []
    for bi, b in enumerate(found):
        for r in range(N_RANDOM):
            rb, redraws = random_basket(win, rng_r, len(b["J"]))
            randoms.append((bi, r, rb, redraws))
    t_rand = time.perf_counter() - t_start - t_found
    out = dict(i=i, tau=tau, inits=inits, lp_rows=lp_rows, n_found=len(found), n_random=len(randoms),
               redraws=sum(r[3] for r in randoms), sec_found=t_found, sec_random=t_rand)
    if mode == "check":
        out["seconds"] = time.perf_counter() - t_start
        out["found_n"] = [len(b["J"]) for b in found]
        out["random_f"] = [r[2]["f"] for r in randoms]
        _wlog(f"  [worker] date {i + 1} tau {tau}: {len(found)} found, {len(randoms)} random "
              f"({out['redraws']} redraws), {out['seconds']:.0f} s")
        return out

    # ---- run: measures and book contributions
    V = len(VARIANTS)
    book_net = np.zeros((V, len(BOOKS), LIFE))
    book_c0 = np.zeros(len(BOOKS))
    f_rows, r_rows = [], []
    for bi, b in enumerate(found):
        row, daily, C0 = evaluate(X, tau, b["J"], b["qty"], True)
        f_rows.append(dict(date_i=i, tau=tau, basket=bi + 1, **basket_row(b, win), **row))
        for v, (tag, *_rest) in enumerate(VARIANTS):
            book_net[v, 0] += daily[tag]
        book_c0[0] += C0
    for bi, r, rb, redraws in randoms:
        row, daily, C0 = evaluate(X, tau, rb["J"], rb["qty"], True)
        r_rows.append(dict(date_i=i, tau=tau, ref_basket=bi + 1, slot=r + 1, redraws=redraws,
                           **basket_row(rb, win), **row))
        for v, (tag, *_rest) in enumerate(VARIANTS):
            book_net[v, 1] += daily[tag]
            book_net[v, 2 + r] += daily[tag]
        book_c0[1] += C0
        book_c0[2 + r] += C0
    out.update(found_rows=f_rows, random_rows=r_rows, book_net=book_net, book_c0=book_c0,
               seconds=time.perf_counter() - t_start)
    _wlog(f"  [worker] date {i + 1} tau {tau}: {len(found)} found, {len(randoms)} random "
          f"({out['redraws']} redraws), {out['seconds']:.0f} s")
    return out


def run_dates(jobs, n_proc, log):
    """do_date on every job, n_proc processes, results in job order."""
    ctx = mp.get_context("spawn")
    out = []
    with ctx.Pool(n_proc, initializer=_init_worker, initargs=(str(log.path),)) as pool:
        for k, r in enumerate(pool.imap(do_date, jobs), 1):
            out.append(r)
            if k % 20 == 0 or k == len(jobs):
                log(f"  {k}/{len(jobs)} dates done")
    return out


# ---------------------------------------------------------------- statistics
def newey_west(x, lags=NW_LAGS):
    """Mean of x, its Newey-West standard error (Bartlett weights 1 - l/(lags + 1), autocovariances divided by T,
    no small-sample correction), t and the two-sided p from Student's t with T - 1 degrees of freedom."""
    x = np.asarray(x, float)
    T = len(x)
    e = x - x.mean()
    s = e @ e / T
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / T
    se = np.sqrt(s / T)
    t = x.mean() / se
    return float(x.mean()), float(se), float(t), float(2 * stats.t.sf(abs(t), T - 1))


# ---------------------------------------------------------------- step 0
def check_data(log):
    """md5 (in header), shapes, levels = exp(log prices), dates."""
    P, L = load_prices(log=False), load_prices()
    rel = float(np.max(np.abs(np.exp(L.values) / P.values - 1)))
    taus = search_dates(len(P))
    rows = [dict(check="shape of load_prices(log=False)", value=str(P.shape), ok=P.shape == (5449, 345)),
            dict(check="same columns as load_prices()", value=str(list(P.columns) == list(L.columns)),
                 ok=list(P.columns) == list(L.columns)),
            dict(check="max |exp(load_prices()) / load_prices(log=False) - 1|", value=f"{rel:.2e}", ok=rel < 1e-12),
            dict(check="all prices > 0", value=str(bool((P.values > 0).all())), ok=bool((P.values > 0).all())),
            dict(check="search dates", value=f"{len(taus)}: tau {taus[0]} .. {taus[-1]}", ok=len(taus) == 228),
            dict(check="first out-of-sample day, last", value=f"{P.index[taus[0]].date()} .. "
                 f"{P.index[taus[-1] + LIFE - 1].date()}", ok=True)]
    return pd.DataFrame(rows), P, taus


def check_lps(res, log):
    """First date: every LP solution within the band and the leverage (1e-6), f non-decreasing over the LP iterates
    of each CCP run, the cleaning as described. All three dates: no LP failure."""
    lp = pd.DataFrame([r for d in res for r in d["lp_rows"]])
    first = lp[lp.date_i == res[0]["i"]]
    ok_lp = first[first.status == 0]
    feas_band = float(ok_lp.band_max.max())
    feas_lev = float(ok_lp.leverage.max())
    mono = []
    for (_, k, rr), g in ok_lp.groupby(["tau", "init", "round"]):
        f = g.sort_values("iter").f.to_numpy()
        mono.append(float(np.min(np.diff(f) / np.abs(f[:-1]))) if len(f) > 1 else 0.0)
    inits = pd.DataFrame([r for d in res for r in d["inits"]])
    i0 = inits[inits.date_i == res[0]["i"]]
    rows = [dict(check="first date: LP solutions", value=len(ok_lp), ok=True),
            dict(check="first date: LP failures (status != 0)", value=int((first.status != 0).sum()),
                 ok=bool((first.status == 0).all())),
            dict(check="first date: max |p_t - mu_t| over the LP solutions (<= 1 + 1e-6)", value=feas_band,
                 ok=feas_band <= BAND + FEAS_TOL),
            dict(check="first date: max leverage over the LP solutions (<= 100 + 1e-6)", value=feas_lev,
                 ok=feas_lev <= LEV + FEAS_TOL),
            dict(check="first date: smallest relative change of f between consecutive LP iterates (>= -1e-9)",
                 value=min(mono), ok=min(mono) >= -1e-9),
            dict(check="first date: each cleaning round runs on the assets kept by the previous one",
                 value=bool(first.J_is_prev_kept.all()), ok=bool(first.J_is_prev_kept.all())),
            dict(check="first date: every final basket has all assets above 5% of the leverage",
                 value=bool(i0[i0.ok].final_all_above_threshold.all()),
                 ok=bool(i0[i0.ok].final_all_above_threshold.all())),
            dict(check="first date: initialisations giving a basket", value=int(i0.ok.sum()), ok=True),
            dict(check="first date: distinct baskets", value=res[0]["n_found"], ok=True),
            dict(check="first date: assets per basket (each initialisation)",
                 value=" ".join(map(str, i0.n.tolist())), ok=True),
            dict(check="first date: seconds per initialisation, median (min-max)",
                 value=f"{i0.seconds.median():.1f} ({i0.seconds.min():.1f}-{i0.seconds.max():.1f})", ok=True),
            dict(check="first date: cleaning rounds per initialisation", value=" ".join(map(str, i0.rounds)),
                 ok=True),
            dict(check="first date: LPs per initialisation", value=" ".join(map(str, i0.lp)), ok=True),
            dict(check="three dates: LP failures in the search", value=int((lp.status != 0).sum()), ok=True),
            dict(check="three dates: random supports drawn again", value=sum(d["redraws"] for d in res), ok=True)]
    for d in res:
        rows.append(dict(check=f"date tau {d['tau']}: found baskets, sizes, random baskets, seconds",
                         value=f"{d['n_found']}, {d['found_n']}, {d['n_random']}, {d['seconds']:.0f}", ok=True))
    return pd.DataFrame(rows), lp, inits


def simulated_panel(rng, half_life_days):
    """100 geometric random walks in levels (start 100, daily volatility 1.5%), 521 days; assets 0-2 random walks,
    asset 3 built so that (P_0 + P_1 + P_2) / 3 + P_3 = 200 + u_t, u an AR(1) with the given half-life and
    innovations of standard deviation 1.5 (the walks' daily move at 100)."""
    n, T, vol = 100, WIN, 0.015
    P = 100 * np.exp(np.cumsum(rng.normal(0, vol, (T, n)), axis=0))
    phi = 0.5 ** (1 / half_life_days)
    u = np.empty(T)
    u[0] = rng.normal(0, 1.5 / np.sqrt(1 - phi ** 2))
    for t in range(1, T):
        u[t] = phi * u[t - 1] + rng.normal(0, 1.5)
    P[:, 3] = 200 + u - P[:, :3].mean(axis=1)
    return P, u


def check_simulation(sim_seed, log):
    """Step 0, item 3: the planted basket, half-lives 5 and 20, 10 initialisations each."""
    rows, summ = [], []
    ss = np.random.SeedSequence(sim_seed).spawn(2)
    for hl, s in zip((5, 20), ss):
        rng = np.random.default_rng(s)
        P, u = simulated_panel(rng, hl)
        assert (P > 0).all(), "a simulated price is not positive"
        win = Window(P)
        S0 = rng.uniform(0, 1, (N_INIT, win.n))
        hits = 0
        for k in range(N_INIT):
            b, rounds = search(win, S0[k])
            J = set(b["J"].tolist()) if b else set()
            hit = {0, 1, 2, 3} <= J
            hits += hit
            rows.append(dict(half_life=hl, init=k + 1, ok=b is not None, n=len(J), contains_planted=hit,
                             planted_in=len(J & {0, 1, 2, 3}), others=len(J - {0, 1, 2, 3}),
                             assets=" ".join(map(str, sorted(J))), f=b["f"] if b else np.nan))
        summ.append(dict(half_life=hl, inits_with_planted=hits, min_price=float(P.min()),
                         u_sd=float(u.std()), planted_f_scale=float(np.diff(u).var())))
        log(f"simulation, half-life {hl}: planted basket found in {hits} of {N_INIT} initialisations; "
            f"min simulated price {P.min():.1f}")
    return pd.DataFrame(rows), pd.DataFrame(summ)


def diagnose_simulation(sim_seed, log):
    """After the stop of step 0 (half-life 5 never found): on the same simulated panels, is the planted basket the
    optimum the method looks for? For each half-life: f of the planted weights (1/3, 1/3, 1/3, 1) scaled to the band
    and the leverage; f of CCP on the planted support from one uniform initialisation; CCP with cleaning on all 100
    assets warm-started from the planted solution (does it stay?); f of the baskets found from the 10 uniform
    initialisations. Half-lives 1 and 2 added as a positive control (new children of the same seed: the panels of
    5 and 20 are those of step 0). Simulated data only."""
    rows = []
    ss = np.random.SeedSequence(sim_seed).spawn(4)
    for hl, s in zip((5, 20, 1, 2), ss):
        rng = np.random.default_rng(s)
        P, u = simulated_panel(rng, hl)
        win = Window(P)
        S0 = rng.uniform(0, 1, (N_INIT, win.n))                       # step 0's draws for 5 and 20
        Jp = np.arange(4)
        w = np.array([1 / 3, 1 / 3, 1 / 3, 1.0]) * win.m[Jp]            # planted weights in scaled units
        k = min(BAND / np.abs(win.D[:, Jp] @ w).max(), LEV / (win.Pbar[Jp] @ np.abs(w)))
        f_exact = f_value(win.A[:, Jp], k * w)
        s_fix, _, ok_fix = ccp(win, Jp, np.random.default_rng(0).uniform(0, 1, 4))
        f_fix = f_value(win.A[:, Jp], s_fix) if ok_fix else np.nan
        s_warm = np.zeros(win.n)
        s_warm[Jp] = k * w
        b_warm, _ = search(win, s_warm)
        found = []
        for i in range(N_INIT):
            b, _ = search(win, S0[i])
            found.append(b)
        fs = np.array([b["f"] for b in found if b])
        hits = sum(1 for b in found if b and {0, 1, 2, 3} <= set(b["J"].tolist()))
        rows.append(dict(half_life=hl, f_planted_exact_weights=f_exact, planted_binding="band" if
                         k == BAND / np.abs(win.D[:, Jp] @ w).max() else "leverage",
                         f_ccp_planted_support=f_fix,
                         warm_start_keeps_planted=bool(b_warm and {0, 1, 2, 3} <= set(b_warm["J"].tolist())),
                         warm_start_assets=" ".join(map(str, b_warm["J"])) if b_warm else "",
                         warm_start_f=b_warm["f"] if b_warm else np.nan,
                         f_found_median=float(np.median(fs)), f_found_min=float(fs.min()),
                         f_found_max=float(fs.max()), inits_with_planted=hits))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "check_sim_diagnosis.csv", index=False)
    pd.set_option("display.width", 250)
    log("diagnosis of the simulated check (results/check_sim_diagnosis.csv):")
    log(d.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


BAND_SIM_WINDOWS = 20000
FEDE_BAND = {"random walk": (7.4, np.nan), "AR(1), half-life 1": (3.1, 5.7), "AR(1), half-life 2": (3.9, 3.6),
             "AR(1), half-life 5": (5.3, 2.0), "AR(1), half-life 20": (6.7, 1.2)}


def band_distance_sim(sim_seed, log):
    """Fede's count (made by him on a separate simulation), checked here on simulated series only. On the 500 band
    rows t = 21..520 of a 521-day window: the largest |u_t - mu_t| (mu_t the mean of rows t-20..t), in daily moves.
    Daily move = the RMS of the 499 daily changes of the same rows, which is what f sums: with the band binding the
    scale is 1 / max|u - mu| and f = 499 / ratio^2, so in f a basket that is an AR(1) is worth
    (ratio of a random walk / ratio of the AR(1))^2 times a random walk. Also reported with the theoretical sd of the
    daily change, sqrt(2 / (1 + phi)), and with the innovations' sd (1). A random walk and AR(1)s with half-lives 1,
    2, 5 and 20 days driven by the same N(0, 1) innovations: one series of BAND_SIM_WINDOWS x 521 days per process
    (the AR(1)s start from their stationary law), cut into consecutive windows. Seed: the fifth child of the
    simulation seed (the first four are the panels of --diagnose-sim). Writes results/check_band_sim.csv."""
    from scipy.signal import lfilter
    nw = BAND_SIM_WINDOWS
    rng = np.random.default_rng(np.random.SeedSequence(sim_seed).spawn(5)[4])
    eps = rng.normal(0, 1, nw * WIN)
    rows = []
    for name, hl in (("random walk", None), ("AR(1), half-life 1", 1), ("AR(1), half-life 2", 2),
                     ("AR(1), half-life 5", 5), ("AR(1), half-life 20", 20)):
        if hl is None:
            phi, u = 1.0, np.cumsum(eps)
        else:
            phi = 0.5 ** (1 / hl)
            e = eps.copy()
            e[0] /= np.sqrt(1 - phi ** 2)
            u = lfilter([1.0], [1.0, -phi], e)
        U = u.reshape(nw, WIN)
        U = U - U[:, :1]                                                # level shift per window: nothing changes
        cs = np.concatenate([np.zeros((nw, 1)), np.cumsum(U, axis=1)], axis=1)
        MA = (cs[:, MEM + 1:WIN + 1] - cs[:, 1:WIN - MEM + 1]) / MEM     # t = 21..520: rows t-20..t
        A = U[:, MEM:]
        M = np.abs(A - MA).max(axis=1)
        rms = np.sqrt((np.diff(A, axis=1) ** 2).mean(axis=1))
        R = M / rms
        rows.append(dict(process=name, half_life=hl if hl else np.inf, phi=phi, windows=nw,
                         ratio_mean=float(R.mean()), ratio_median=float(np.median(R)),
                         ratio_p05=float(np.quantile(R, 0.05)), ratio_p95=float(np.quantile(R, 0.95)),
                         ratio_theoretical_sd_mean=float((M / (1.0 if hl is None else np.sqrt(2 / (1 + phi)))).mean()),
                         ratio_innovation_sd_mean=float(M.mean()),
                         f_mean=float((499 / R ** 2).mean()),               # f with the band binding
                         fede_ratio=FEDE_BAND[name][0], fede_f_vs_rw=FEDE_BAND[name][1]))
    d = pd.DataFrame(rows)
    d["f_vs_rw_from_ratio_means"] = (d.ratio_mean.iloc[0] / d.ratio_mean) ** 2
    d["f_vs_rw_from_f_means"] = d.f_mean / d.f_mean.iloc[0]
    d.to_csv(RES / "check_band_sim.csv", index=False)
    pd.set_option("display.width", 250)
    log("largest distance from the 21-day moving average over 500 days, in daily moves (results/check_band_sim.csv):")
    log(d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def check_yahoo(log):
    """Item 5: does exp42's Yahoo table have dividend-adjusted closes? (reported only)"""
    y = pd.read_parquet(YAHOO, columns=["date", "yahoo", "Close", "Adj Close"])
    y = y.dropna(subset=["Close", "Adj Close"])
    y = y[y.Close > 0]
    y["ratio"] = y["Adj Close"] / y["Close"]
    g = y.groupby("yahoo").ratio
    spread = (g.max() / g.min() - 1)
    first = y.sort_values("date").groupby("yahoo").ratio.first()
    last = y.sort_values("date").groupby("yahoo").ratio.last()
    return [dict(check="Yahoo (exp42): md5", value=md5(YAHOO), ok=True),
            dict(check="Yahoo (exp42): columns", value="Close and Adj Close (auto_adjust=False)", ok=True),
            dict(check="Yahoo (exp42): tickers; share with Adj Close / Close varying by more than 1%",
                 value=f"{g.ngroups}; {float((spread > 0.01).mean()):.3f}", ok=True),
            dict(check="Yahoo (exp42): Adj Close / Close, median over tickers, first day and last day",
                 value=f"{float(first.median()):.4f}, {float(last.median()):.4f}", ok=True)]


def check_trading():
    """The trading layer against an independent day-by-day loop, on synthetic prices only (no real data): positions,
    taper, the one-day lag of (b), trading cost per asset, borrow fee per asset, liquidation (forced with a small
    C0). Largest gap in dollars per day, and whether the forced liquidation happened."""
    rng = np.random.default_rng(1)
    X = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, (WIN + LIFE, 6)), axis=0))
    tau, J, qty = WIN, np.array([0, 2, 4]), np.array([1.0, -0.6, 0.3])
    p, mu, q, G, Spos, Sneg, C0 = oos_arrays(X, tau, J, qty)
    pf = X[:, J] @ qty
    gap, liq_seen = 0.0, False
    for tim in ("a", "b"):
        for bp, fee, c0 in ((2.0, 0.005, C0), (5.0, 0.025, C0), (2.0, 0.005, 0.02 * C0)):
            # independent loop
            qq = []
            for t in range(LIFE):
                m = 1.0 if t < TAPER0 else max(0.0, (TAPER1 - t) / MEM)
                qq.append((pf[tau + t - MEM + 1:tau + t + 1].mean() - pf[tau + t]) * m)
            x_plan = qq if tim == "a" else [0.0] + qq[:-1]
            nav, prev, liq_from, nets = c0, 0.0, None, []
            for t in range(LIFE):
                xt = 0.0 if liq_from is not None and t > liq_from else x_plan[t]
                gross = prev * (pf[tau + t] - pf[tau + t - 1]) if t > 0 else 0.0
                trade = sum(bp / 1e4 * abs((xt - prev) * qty[k]) * X[tau + t, J[k]] for k in range(len(J)))
                borrow = sum(fee / YEAR * max(-xt * qty[k], 0.0) * X[tau + t, J[k]] for k in range(len(J)))
                net = gross - trade - borrow
                nav += net
                nets.append(net)
                if liq_from is None and nav < LIQ * c0:
                    liq_from = t
                prev = xt
            x = q if tim == "a" else np.r_[0.0, q[:-1]]
            net, _, _, liq = simulate(x, p, G, Spos, Sneg, c0, bp, fee)
            gap = max(gap, float(np.max(np.abs(net - np.array(nets)))))
            if c0 < C0:
                liq_seen = liq_seen or (liq >= 0 and liq_from is not None and liq == liq_from)
    return [dict(check="trading layer vs an independent day-by-day loop (synthetic prices): largest gap in $ per "
                       "day; forced liquidation reproduced", value=f"{gap:.2e}; {liq_seen}",
                 ok=bool(gap < 1e-9 and liq_seen))]


def check_nw():
    """Item (statistics): newey_west against statsmodels (HAC, Bartlett, maxlags 21, no correction, t)."""
    import statsmodels.api as sm
    rng = np.random.default_rng(0)
    e = rng.normal(0, 1, 4900)
    x = np.empty(4900)
    x[0] = e[0]
    for t in range(1, 4900):
        x[t] = 0.3 * x[t - 1] + e[t]
    x = 1e-4 * x + 2e-5
    m, se, t, p = newey_west(x)
    fit = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS, "use_correction": False},
                                         use_t=True)
    d = max(abs(se / fit.bse[0] - 1), abs(t / fit.tvalues[0] - 1), abs(p - fit.pvalues[0]))
    return [dict(check="Newey-West: here vs statsmodels HAC (21 lags), largest relative gap in se, t; gap in p",
                 value=f"{d:.2e} (t {t:.4f}, p {p:.4f})", ok=bool(d < 1e-8))]


def step0(log):
    """--check. Stops at the first failure; no trading at all."""
    data, P, taus = check_data(log)
    log(data.to_string(index=False))
    data.to_csv(RES / "check_data.csv", index=False)
    if not data.ok.all():
        raise SystemExit("a data check failed: stop")
    seeds, sim_seed = date_seeds(len(taus))

    # items 2 and 6: three dates (start, middle, end), one process each
    pick = [0, len(taus) // 2, len(taus) - 1]
    t0 = time.perf_counter()
    res = run_dates([(i, taus[i], seeds[i], "check") for i in pick], 3, log)
    wall = time.perf_counter() - t0
    lpc, lp, inits = check_lps(res, log)
    lp.to_csv(RES / "check_lp.csv", index=False)
    inits.to_csv(RES / "check_inits.csv", index=False)

    # item 3: simulation
    sim, sim_s = check_simulation(sim_seed, log)
    sim.to_csv(RES / "check_sim.csv", index=False)

    # items 4, 5, statistics, timing
    misc = [dict(check="cvxpy / clarabel", value="not installed: comparison skipped (nothing installed)", ok=True)]
    misc += check_yahoo(log)
    misc += check_nw()
    misc += check_trading()
    secs = np.array([d["seconds"] for d in res])
    est = max(secs.mean() * len(taus) / N_PROC, secs.max() * np.ceil(len(taus) / N_PROC)) / 3600
    misc.append(dict(check=f"timing: seconds per date at the three dates (3 processes); wall {wall:.0f} s",
                     value=" ".join(f"{s:.0f}" for s in secs), ok=True))
    misc.append(dict(check=f"timing: forecast for --run, hours with {N_PROC} processes "
                           f"(max of mean x {len(taus)} / {N_PROC} and max x {int(np.ceil(len(taus) / N_PROC))})",
                     value=f"{est:.2f}", ok=bool(est <= MAX_HOURS)))
    misc.append(dict(check="simulation: half-life 5 found in at least one initialisation",
                     value=int(sim_s.loc[sim_s.half_life == 5, "inits_with_planted"].iloc[0]),
                     ok=bool(sim_s.loc[sim_s.half_life == 5, "inits_with_planted"].iloc[0] >= 1)))
    misc.append(dict(check="simulation: half-life 20, initialisations with the planted basket",
                     value=int(sim_s.loc[sim_s.half_life == 20, "inits_with_planted"].iloc[0]), ok=True))
    checks = pd.concat([lpc, pd.DataFrame(misc)], ignore_index=True)
    checks.to_csv(RES / "check_misc.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    log(checks.to_string(index=False))
    log(sim.to_string(index=False))
    if not checks.ok.all():
        raise SystemExit("a check of step 0 failed: stop")
    log("step 0 passed")


# ---------------------------------------------------------------- step 2
def book_series(res, n_days):
    """Calendar arrays: book net P&L (V, books, days) and C0 (books, days), from the per-date contributions."""
    V = len(VARIANTS)
    net = np.zeros((V, len(BOOKS), n_days))
    c0 = np.zeros((len(BOOKS), n_days))
    for d in res:
        sl = slice(d["tau"], d["tau"] + LIFE)
        net[:, :, sl] += d["book_net"]
        c0[:, sl] += d["book_c0"][:, None]
    return net, c0


def results(res, P, taus, log):
    """baskets.csv, random_baskets.parquet, book_daily.parquet, summary.csv, tests.csv."""
    dates = P.index
    fb = pd.DataFrame([r for d in res for r in d["found_rows"]])
    rb = pd.DataFrame([r for d in res for r in d["random_rows"]])
    for df in (fb, rb):
        df.insert(2, "date", [str(dates[t].date()) for t in df.tau])
    fb.to_csv(RES / "baskets.csv", index=False)
    rb.to_parquet(RES / "random_baskets.parquet", index=False)
    inits = pd.DataFrame([r for d in res for r in d["inits"]])
    inits.to_csv(RES / "inits.csv", index=False)

    net, c0 = book_series(res, len(dates))
    active = c0[0] > 0
    idx = np.flatnonzero(active)
    R = np.full(net.shape, np.nan)
    for b in range(len(BOOKS)):
        ok = c0[b] > 0
        R[:, b, ok] = net[:, b, ok] / c0[b, ok]
    cols = {}
    for v, (tag, *_r) in enumerate(VARIANTS):
        for b, name in enumerate(BOOKS):
            cols[f"{tag}|{name}"] = R[v, b, idx]
    bd = pd.DataFrame(cols, index=pd.Index(dates[idx], name="date"))
    bd.insert(0, "c0_found", c0[0, idx])
    bd.insert(1, "c0_random", c0[1, idx])
    bd.insert(2, "n_found_active", [int(((fb.tau <= t) & (fb.tau + LIFE > t)).sum()) for t in idx])
    bd.to_parquet(RES / "book_daily.parquet")
    years = dates[idx].year
    periods = {"all": np.ones(len(idx), bool), "2007-2016": years < SPLIT_YEAR, "2017-2025": years >= SPLIT_YEAR}

    rows = []

    def add(block, config, variant, period, measure, value):
        rows.append(dict(block=block, config=config, variant=variant, period=period, measure=measure,
                         value=float(value)))

    vi = {tag: v for v, (tag, *_r) in enumerate(VARIANTS)}
    # ---- books: Sharpe, mean, NW t, percentile among the 20 in-place books
    for tag in vi:
        for per, m in periods.items():
            sh = {b: sharpe(R[vi[tag], k, idx][m]) for k, b in enumerate(BOOKS)}
            for k, b in enumerate(BOOKS[:2]):
                r = R[vi[tag], k, idx][m]
                mean, se, t, p = newey_west(r)
                add("book", b, tag, per, "Sharpe", sh[b])
                add("book", b, tag, per, "mean daily return", mean)
                add("book", b, tag, per, "Newey-West t of the mean", t)
                add("book", b, tag, per, "days", len(r))
            place = np.array([sh[f"place_{r + 1}"] for r in range(N_RANDOM)])
            add("book", "found", tag, per, "percentile of the Sharpe among the 20 in-place random books",
                percentile_of(np.array([sh["found"]]), place))
            add("book", "place", tag, per, "Sharpe of the 20 in-place random books, median", np.median(place))
            add("book", "place", tag, per, "Sharpe of the 20 in-place random books, min", place.min())
            add("book", "place", tag, per, "Sharpe of the 20 in-place random books, max", place.max())

    # ---- per basket: the article's numbers, in vs out of sample, persistence, liquidation, leverage, turnover
    for name, df in (("found", fb), ("random", rb)):
        add("baskets", name, "", "all", "baskets", len(df))
        add("baskets", name, "", "all", "assets per basket, median", df.n.median())
        add("baskets", name, "", "all", "assets per basket, min", df.n.min())
        add("baskets", name, "", "all", "assets per basket, max", df.n.max())
        add("baskets", name, "", "all", "assets above 5% of the leverage, median", df.n_effective.median())
        for tag in vi:
            add("baskets", name, tag, "all", "share with positive net profit", (df[f"{tag}_net_return"] > 0).mean())
            add("baskets", name, tag, "all", "mean Sharpe per basket", df[f"{tag}_sharpe"].mean())
            add("baskets", name, tag, "all", "median Sharpe per basket", df[f"{tag}_sharpe"].median())
            add("baskets", name, tag, "all", "share liquidated", df[f"{tag}_liquidated"].mean())
            add("baskets", name, tag, "all", "leverage at entry, median", df[f"{tag}_lev_entry"].median())
            add("baskets", name, tag, "all", "turnover over the life / C0, median", df[f"{tag}_turnover"].median())
        for tim in ("a", "b"):
            add("in vs out", name, f"{tim}_2bp_0.5", "all", "median Sharpe per basket in sample (days 21-520)",
                df[f"is_{tim}_2bp_0.5_sharpe"].median())
            add("in vs out", name, f"{tim}_gross", "all", "median Sharpe per basket in sample (days 21-520)",
                df[f"is_{tim}_gross_sharpe"].median())
            add("in vs out", name, f"{tim}_2bp_0.5", "all", "median Sharpe per basket out of sample",
                df[f"{tim}_2bp_0.5_sharpe"].median())
        for c in ("oos_vr5", "oos_vr10", "oos_vr20", "oos_phi2", "oos_half_life"):
            add("persistence", name, "", "all", f"median {c} (days 0-124)", df[c].median())
        add("persistence", name, "", "all", "share with oos_phi2 > 1", (df.oos_phi2 > 1).mean())
        add("band", name, "", "all", "max |p - mu| in sample (<= 1 by construction)", df.band_is_max.max())
        add("band", name, "", "all", "median of max |p - mu| out of sample, days 0-123", df.band_oos_max.median())
    add("search", "found", "", "all", "dates", len(taus))
    add("search", "found", "", "all", "dates with no found basket", sum(d["n_found"] == 0 for d in res))
    add("search", "found", "", "all", "initialisations giving no basket", int((~inits.ok).sum()))
    add("search", "found", "", "all", "duplicate initialisations", int(inits.duplicate.sum()))
    add("search", "random", "", "all", "random supports drawn again", sum(d["redraws"] for d in res))
    ref = pd.read_csv(EXP34, dtype=str)
    for cfgname, seed, lab in (("rev20", "-", "residual reversal 20 days"), ("cnncost", "mean", "CNN with costs")):
        for tim, tl in (("paper", "a"), ("delay", "b")):
            v = ref[(ref.config == cfgname) & (ref.timing == tim) & (ref.seed == seed) & (ref.cost_bp == "2.0")]
            assert len(v) == 1, (cfgname, tim)
            add("exp34 reference", lab, f"{tl} (exp34 '{tim}')", "2017-2025", "net Sharpe at 2 bp",
                float(v.sharpe.iloc[0]))
    summ = pd.DataFrame(rows)
    summ.to_csv(RES / "summary.csv", index=False)

    # ---- the main test and the predictions
    d = R[vi[MAIN], 0, idx] - R[vi[MAIN], 1, idx]
    mean, se, t, p = newey_west(d)

    def get(block, config, variant, period, measure):
        x = summ[(summ.block == block) & (summ.config == config) & (summ.variant == variant) &
                 (summ.period == period) & (summ.measure == measure)]
        return float(x.value.iloc[0])

    med_n = get("baskets", "found", "", "all", "assets per basket, median")
    pos = get("baskets", "found", MAIN, "all", "share with positive net profit")
    shb = get("book", "found", MAIN, "all", "Sharpe")
    is_b = get("in vs out", "found", "b_2bp_0.5", "all", "median Sharpe per basket in sample (days 21-520)")
    vr_f = get("persistence", "found", "", "all", "median oos_vr20 (days 0-124)")
    vr_r = get("persistence", "random", "", "all", "median oos_vr20 (days 0-124)")
    shr = get("book", "random", MAIN, "all", "Sharpe")
    if p < 0.05:
        reading = ("p < 0.05, positive: on our data the method finds structure that random supports built the same "
                   "way do not have" if mean > 0 else "p < 0.05, negative: the method does worse than random")
    else:
        reading = "p >= 0.05: the choice of the assets is not distinguishable from chance"
    tests = pd.DataFrame([
        dict(item="main test: mean daily net return, found book minus random book (b, 2 bp, 0.5% borrow), "
                  "Newey-West 21 lags, two-sided", value=p, mean_diff=mean, se=se, t=t, days=len(d), holds=np.nan),
        dict(item=f"reading rule: {reading}", value=np.nan),
        dict(item="reading rule, no test: net Sharpe of the found book / of the random book (the rule itself)",
             value=shb, mean_diff=shr),
        dict(item="prediction 1: median assets per basket in [3, 8]", value=med_n, holds=bool(3 <= med_n <= 8)),
        dict(item="prediction 2: share of baskets with positive net profit (b, main costs) in [0.45, 0.65]",
             value=pos, holds=bool(0.45 <= pos <= 0.65)),
        dict(item="prediction 3: net Sharpe of the found book (b, main costs) in [-0.5, +0.8]", value=shb,
             holds=bool(-0.5 <= shb <= 0.8)),
        dict(item="prediction 4: main test p > 0.05", value=p, holds=bool(p > 0.05)),
        dict(item="prediction 5: median in-sample Sharpe per basket above 2 (b, main costs)", value=is_b,
             holds=bool(is_b > 2)),
        dict(item="prediction 6: median out-of-sample VR(20) of the found baskets in [0.80, 1.00] and within 0.05 "
                  "of the random ones", value=vr_f, mean_diff=vr_f - vr_r,
             holds=bool(0.80 <= vr_f <= 1.00 and abs(vr_f - vr_r) < 0.05)),
    ])
    tests.to_csv(RES / "tests.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 110)
    log(summ.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log(tests.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


def step2(log):
    """--run: preregistration committed and unchanged, then every date."""
    pre = HERE / "preregistration.md"
    rel = pre.relative_to(ROOT).as_posix()
    committed = git("log", "-1", "--format=%h %ad", "--date=iso", "--", rel)
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode != 0
    log(f"preregistration: last commit {committed or 'NONE'}; changed since: {dirty}")
    if not committed or dirty:
        raise SystemExit("preregistration.md is not committed or has changed since: stop")
    data, P, taus = check_data(log)
    if not data.ok.all():
        raise SystemExit("a data check failed: stop")
    seeds, _ = date_seeds(len(taus))
    t0 = time.perf_counter()
    res = run_dates([(i, taus[i], seeds[i], "run") for i in range(len(taus))], N_PROC, log)
    log(f"all dates: {(time.perf_counter() - t0) / 60:.1f} min; seconds per date: median "
        f"{np.median([d['seconds'] for d in res]):.0f}, max {max(d['seconds'] for d in res):.0f}")
    results(res, P, taus, log)
    for f in sorted(RES.iterdir()):
        if f.name != "log.txt":
            log(f"md5 results/{f.name}: {md5(f)} ({f.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="step 0")
    g.add_argument("--run", action="store_true", help="step 2")
    g.add_argument("--diagnose-sim", action="store_true", help="after the stop of step 0: the simulated panels")
    g.add_argument("--band-sim", action="store_true", help="after the stop of step 0: Fede's count on simulated series")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    log = Log(RES / "log.txt")
    keep_awake()
    t0 = time.perf_counter()
    header(log, "check" if a.check else "run" if a.run else "diagnose-sim" if a.diagnose_sim else "band-sim")
    try:
        if a.diagnose_sim:
            diagnose_simulation(date_seeds(228)[1], log)
        elif a.band_sim:
            band_distance_sim(date_seeds(228)[1], log)
        else:
            step0(log) if a.check else step2(log)
    except SystemExit as e:
        log(f"STOP: {e}")
        raise
    except Exception as e:                                              # e.g. no valid random support in 1,000 draws
        log(f"STOP: {type(e).__name__}: {e}")
        raise
    log(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
