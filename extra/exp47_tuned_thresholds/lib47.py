"""exp47: shared pieces (constants, windows of the two panels, the workers of the enumeration and of the trading).

Reused as they are: experiments/exp04_walkforward.py (trade, sharpe; loaded by its path, main never called),
src/data_io.load_prices, src/estimation (fit_var1, covariance, predictability_matrix), src/selection
(all_subsets, enumerate_subsets, nu_weights), src/backtest.run, src/diagnostics (phi2, half_life, basket_series).
The parametrised rule is rule47.run_rule. Nothing here writes outside extra/exp47_tuned_thresholds/.
"""
import sys
sys.dont_write_bytecode = True

import pathlib, time, hashlib, subprocess, importlib.util

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd

import config as cfg
from src.data_io import load_prices
from src.estimation import fit_var1, covariance, predictability_matrix
from src.selection import all_subsets, enumerate_subsets, nu_weights
from src.backtest import run
from src.diagnostics import phi2, half_life, basket_series
from rule47 import run_rule


def load_module(path, name):
    """A script executed by its path (its main is never called)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


EXP04 = load_module(ROOT / "experiments" / "exp04_walkforward.py", "exp04_walkforward")

RES = HERE / "results"
TAG = "consegna-17-11"
VAL_END = pd.Timestamp("2013-12-31")     # validation: the steps whose test window ends on or before this day
MAX_HOURS = 2.0                          # stop rule of step 0
N_WORKERS = cfg.WF_UNIVERSES             # one process per universe, as exp44
TOL = 1e-10
THESIS_RULE = (20, 2.0, 4.0)
# The 24 rules in the order of the tie-break: (L, e, s) increasing, s = None (no stop) after 4
RULES = [(L, e, s) for L in (10, 20, 60) for e in (1.0, 1.5, 2.0, 2.5) for s in (4.0, None)]
assert len(RULES) == 24 and THESIS_RULE in RULES
assert (cfg.Z_LOOKBACK, cfg.Z_ENTRY, cfg.Z_STOP, cfg.Z_EXIT) == (20, 2.0, 4.0, 0.0)


def rule_name(r):
    L, e, s = r[:3]
    return f"L{L}_e{e:.1f}_s{'none' if s is None else f'{s:g}'}"


class Log:
    """print and append to a log file."""
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")


def wlog(path, s):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(s + "\n")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


# ---------------------------------------------------------------- the walk-forward of exp04 and its windows
def design(prices):
    """exp04's universes (first WF_UNIVERSES draws of the WF_SEED stream), decision days and the rng, which
    continues with the random supports step by step."""
    rng = np.random.default_rng(cfg.WF_SEED)
    universes = [rng.choice(prices.columns, cfg.N_ASSETS, replace=False) for _ in range(cfg.WF_UNIVERSES)]
    starts = list(range(cfg.T_IN, len(prices) - cfg.T_OUT + 1, cfg.T_OUT))
    return universes, starts, rng


def window_rows(t, closed, clean):
    """Panel rows of the estimation window (T_IN rows before t) and of the test window (T_OUT rows from t);
    with clean the closed days are dropped from both."""
    r_in, r_out = np.arange(t - cfg.T_IN, t), np.arange(t, t + cfg.T_OUT)
    if clean:
        r_in, r_out = r_in[~closed[r_in]], r_out[~closed[r_out]]
    return r_in, r_out


# ---------------------------------------------------------------- phase 1: enumeration (one process per universe)
def enum_worker(args):
    """Every step of one universe on one panel: the thesis's enumerate_subsets on the estimation window. Returns
    one dict per step (invalid supports, the minimum, its nu and weights, seconds)."""
    tag, u, cols, closed, clean, log_path = args
    prices = load_prices()
    X = prices[list(cols)].values
    subsets = all_subsets()
    starts = list(range(cfg.T_IN, len(prices) - cfg.T_OUT + 1, cfg.T_OUT))
    out = []
    for s, t in enumerate(starts):
        r_in, _ = window_rows(t, closed, clean)
        S_in = X[r_in]
        A, G = fit_var1(S_in), covariance(S_in)
        t0 = time.perf_counter()
        nu, W, _ = enumerate_subsets(A, G, subsets)
        sec = time.perf_counter() - t0
        valid = np.isfinite(nu)
        best = int(np.argmin(np.where(valid, nu, np.inf)))
        out.append(dict(tag=tag, u=u, s=s, t=t, invalid=np.flatnonzero(~valid), best=best, nu_best=float(nu[best]),
                        W_best=W[best].copy(), sec=sec))
        if (s + 1) % 10 == 0 or s + 1 == len(starts):
            wlog(log_path, f"  [enum {tag}] universe {u + 1} step {s + 1}/{len(starts)}  {sec:.1f} s")
    return out


def draw_picks(rng, enum, U, n_steps):
    """exp04's draws: at each step (universes outer, steps inner) the minimum plus WF_RANDOM supports drawn
    among the valid ones, with the stream continued after the universes."""
    picks = {}
    n_sub = len(all_subsets())
    for u in range(U):
        for s in range(n_steps):
            e = enum[(u, s)]
            valid = np.ones(n_sub, bool)
            valid[e["invalid"]] = False
            picks[(u, s)] = [e["best"]] + [int(i) for i in rng.choice(np.flatnonzero(valid), cfg.WF_RANDOM,
                                                                        replace=False)]
    return picks


# ---------------------------------------------------------------- phase 2: the thesis panel with the thesis rule
EXEC_KINDS = ("open", "exit", "stop", "final")


def exec_kinds(res, n):
    """(day, kind) of every execution in a backtest result: entries, exits back at z = 0, stops, and the
    liquidation at the last close (an exit on the last day that is not a stop)."""
    out = []
    for tr in res["trades"]:
        out.append((tr["entry"], "open"))
        k = "stop" if tr["stop"] else ("final" if tr["exit"] == n - 1 else "exit")
        out.append((tr["exit"], k))
    return out


def thesis_worker(args):
    """One universe of exp04 on the thesis panel: the minimum and the random supports with exp04's trade (in
    sample after the Z_LOOKBACK warm-up, out of sample with the estimation tail); backtest.run again for the
    trade log (executions on closed days); rule47.run_rule with (20, 2, 4) against backtest.run."""
    u, cols, picks_u, closed, log_path = args
    prices = load_prices()
    X = prices[list(cols)].values
    dates = prices.index
    subsets = all_subsets()
    starts = list(range(cfg.T_IN, len(prices) - cfg.T_OUT + 1, cfg.T_OUT))
    Lz = cfg.Z_LOOKBACK
    labels = ["best"] + [f"random_{j}" for j in range(1, cfg.WF_RANDOM + 1)]
    rows, prev = [], None
    daily_best = np.zeros(len(starts) * cfg.T_OUT)
    daily_rand = np.zeros((cfg.WF_RANDOM, len(starts) * cfg.T_OUT))
    cnt = {}                                   # (part, basket, kind) -> [executions, on a closed day]
    par = dict(daily=0.0, net=0.0, trades_same=True, n=0)
    for s, t in enumerate(starts):
        r_in, r_out = window_rows(t, closed, False)
        S_in, S_out = X[r_in], X[r_out]
        A, G = fit_var1(S_in), covariance(S_in)
        M = predictability_matrix(A, G)
        days = slice(s * cfg.T_OUT, (s + 1) * cfg.T_OUT)
        for j, (name, i) in enumerate(zip(labels, picks_u[s])):
            idx = subsets[i]
            nu_i, w = nu_weights(A, G, idx, M=M)
            m_is, _ = EXP04.trade("is", S_in[:Lz], S_in[Lz:], idx, w)
            m_oos, d = EXP04.trade("oos", S_in, S_out, idx, w)
            if j == 0:
                daily_best[days] = d
            else:
                daily_rand[j - 1, days] = d
            common = len(set(idx) & set(prev)) if j == 0 and prev is not None else np.nan
            rows.append(dict(universe=u + 1, step=s + 1, oos_start=str(dates[t].date()), basket=name,
                             assets=" ".join(map(str, idx)), nu=nu_i, common_prev=common, **m_is, **m_oos))
            kind = "best" if j == 0 else "random"
            for part, Sw, Str, rows_tr in (("is", S_in[:Lz], S_in[Lz:], r_in[Lz:]), ("oos", S_in, S_out, r_out)):
                ref = run(Sw, Str, idx, w)
                mine = run_rule(Sw, Str, idx, w, *THESIS_RULE)
                par["daily"] = max(par["daily"], float(np.max(np.abs(mine["daily_net_pnl"] - ref["daily_net_pnl"]))))
                par["net"] = max(par["net"], abs(mine["net_pnl"] - ref["net_pnl"]))
                same = ([(a["entry"], a["exit"], a["side"], a["stop"]) for a in mine["trades"]]
                        == [(a["entry"], a["exit"], a["side"], a["stop"]) for a in ref["trades"]])
                par["trades_same"] &= same
                par["n"] += 1
                if part == "oos":
                    assert np.max(np.abs(ref["daily_net_pnl"] - d)) == 0.0
                for day, k in exec_kinds(ref, len(Str)):
                    c = cnt.setdefault((part, kind, k), [0, 0])
                    c[0] += 1
                    c[1] += int(closed[rows_tr[day]])
        prev = subsets[picks_u[s][0]]
        if (s + 1) % 10 == 0 or s + 1 == len(starts):
            wlog(log_path, f"  [thesis] universe {u + 1} step {s + 1}/{len(starts)} traded")
    return dict(u=u, rows=rows, daily_best=daily_best, daily_rand=daily_rand, cnt=cnt, par=par)


# ---------------------------------------------------------------- step 2: the clean panel, the 24 rules
def grid_worker(args):
    """One universe on the clean panel. The minimum of the clean estimation window (enumeration of phase 1) and
    the thesis's random supports, with the weights of the clean window. With with_is, exp04's trade with the
    thesis rule (Table 4.1 on the clean panel). For each configuration (L, e, s, delay, bps, fixed) and each
    strategy: per step net return, Sharpe, round trips, stops, days in market; the Sharpe of the chained
    validation days and of the chained test days; the chained daily P&L of the minimum."""
    u, cols, picks_u, enum_c, closed, configs, is_val, with_is, log_path = args
    prices = load_prices()
    X = prices[list(cols)].values
    dates = prices.index
    subsets = all_subsets()
    starts = list(range(cfg.T_IN, len(prices) - cfg.T_OUT + 1, cfg.T_OUT))
    n_st, R1 = len(starts), cfg.WF_RANDOM + 1
    Lz = cfg.Z_LOOKBACK
    labels = ["best"] + [f"random_{j}" for j in range(1, cfg.WF_RANDOM + 1)]
    t0 = time.perf_counter()

    # windows and weights, once
    win, rows, prev, wdiff, invalid = [], [], None, 0.0, 0
    for s, t in enumerate(starts):
        r_in, r_out = window_rows(t, closed, True)
        S_in, S_out = X[r_in], X[r_out]
        A, G = fit_var1(S_in), covariance(S_in)
        M = predictability_matrix(A, G)
        sup = [enum_c[s]["best"]] + list(picks_u[s][1:])
        W = []
        for j, i in enumerate(sup):
            try:
                nu_i, w = nu_weights(A, G, subsets[i], M=M)
                ok = bool(np.isfinite(nu_i) and np.all(np.isfinite(w)))
            except Exception:
                nu_i, w, ok = np.nan, np.full(cfg.K, np.nan), False
            if j == 0:
                wdiff = max(wdiff, abs(nu_i - enum_c[s]["nu_best"]), float(np.max(np.abs(w - enum_c[s]["W_best"]))))
            invalid += int(not ok)
            W.append((subsets[i], w, ok, nu_i))
        win.append(dict(S_in=S_in, S_out=S_out, W=W, n=len(r_out), t=t))
        if with_is:
            for j, (name, (idx, w, ok, nu_i)) in enumerate(zip(labels, W)):
                if not ok:
                    continue
                m_is, _ = EXP04.trade("is", S_in[:Lz], S_in[Lz:], idx, w)
                m_oos, _ = EXP04.trade("oos", S_in, S_out, idx, w)
                common = len(set(idx) & set(prev)) if j == 0 and prev is not None else np.nan
                rows.append(dict(universe=u + 1, step=s + 1, oos_start=str(dates[t].date()), basket=name,
                                 assets=" ".join(map(str, idx)), nu=nu_i, common_prev=common,
                                 n_in=len(r_in), n_out=len(r_out), **m_is, **m_oos))
            prev = W[0][0]
    n_days = np.array([w_["n"] for w_ in win])
    off = np.r_[0, np.cumsum(n_days)]
    val_days = np.concatenate([np.arange(off[s], off[s + 1]) for s in range(n_st) if is_val[s]])
    test_days = np.concatenate([np.arange(off[s], off[s + 1]) for s in range(n_st) if not is_val[s]])

    out = []
    for c in configs:
        st = np.full((n_st, R1, 5), np.nan)            # net_return, sharpe, n_trades, n_stops, days_in_market
        daily = np.zeros((R1, off[-1]))
        bad = np.zeros(R1, bool)
        for s, w_ in enumerate(win):
            for j, (idx, w, ok, _) in enumerate(w_["W"]):
                if not ok:
                    bad[j] = True
                    continue
                r = run_rule(w_["S_in"], w_["S_out"], idx, w, c["L"], c["e"], c["s"], delay=c["delay"],
                             cost_bps=c["bps"], cost_fixed=c["fixed"])
                d = r["daily_net_pnl"]
                daily[j, off[s]:off[s + 1]] = d
                st[s, j] = (r["net_return"], EXP04.sharpe(d), r["n_trades"], r["n_stops"], r["days_in_market"])
        sh_val = np.array([np.nan if bad[j] else EXP04.sharpe(daily[j, val_days]) for j in range(R1)])
        sh_test = np.array([np.nan if bad[j] else EXP04.sharpe(daily[j, test_days]) for j in range(R1)])
        sh_all = np.array([np.nan if bad[j] else EXP04.sharpe(daily[j]) for j in range(R1)])
        out.append(dict(config=c, steps=st, sh_val=sh_val, sh_test=sh_test, sh_all=sh_all, best_daily=daily[0].copy()))
    wlog(log_path, f"  [grid] universe {u + 1}: {len(configs)} configurations, {(time.perf_counter() - t0) / 60:.1f} min")
    return dict(u=u, rows=rows, out=out, n_days=n_days, val_days=val_days, test_days=test_days, wdiff=wdiff,
                invalid=invalid)
