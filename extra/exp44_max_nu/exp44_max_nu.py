"""exp44 (extra, post-thesis): the maximum-nu basket on exp04's walk-forward.

The thesis picks, among the C(30, 5) = 142,506 supports, the smallest generalised
eigenvalue of M_SS v = nu (Gamma_0)_SS v (M = A Gamma_0 A' of the whole universe):
the least predictable basket. Racz and Fogarasi (2024, 2025) take the largest one.
This script trades the largest one on exp04's walk-forward, with exp04's rule,
costs, execution, universes and random supports (same seed, same stream), next to
exp04's minimum-nu basket and 100 random supports, which it recomputes and checks
row by row against results/exp04_walkforward.csv. Preregistered in
preregistration.md (this folder), committed alone before any result of the
maximum-nu basket.

Reused as they are (nothing is copied or rewritten):
    experiments/exp04_walkforward.py   trade, sharpe (loaded by its path; main is never called)
    src/data_io.py                     load_prices
    src/estimation.py                  fit_var1, covariance, predictability_matrix, test_convention
    src/selection.py                   all_subsets, enumerate_subsets, nu_weights, _numerator
    src/diagnostics.py                 percentile_of (phi2, half_life, basket_series through exp04.trade)
    src/backtest.py                    run, self_test
    src/features.py                    support_nu (independent check of the minimum only)
New here: nu_extremes (both ends of the spectrum, scipy.linalg.eigh) and
run_inverted (the same entry and exit days with the opposite position).

Everything this script writes stays in extra/exp44_max_nu/results/; files outside
the folder are only read. It never calls exp04's main, Numbers or save_figure.

    python -I -B extra/exp44_max_nu/exp44_max_nu.py --check   # step 0: checks, reproduction of Table 4.1, timing
    python -I -B extra/exp44_max_nu/exp44_max_nu.py --run     # step 2: the walk-forward with the maximum-nu basket
"""
import sys
sys.dont_write_bytecode = True                         # no __pycache__ in experiments/, src/ or the root

import os
# BLAS threads left at their default, as when exp04 ran: the first --check pinned them to 1 and fit_var1 / covariance
# then differed from exp04 by ~1e-13, which the half-lives near phi = 1 amplify to ~1e-9 relative (log.txt)

import pathlib, time, argparse, hashlib, importlib.util, subprocess, datetime, platform

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import multiprocessing as mp
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import eigh, solve_discrete_lyapunov
from scipy.stats import wilcoxon


def _load(name):
    """experiments/<name>.py executed by its path (its main is never called)."""
    path = ROOT / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


EXP04 = _load("exp04_walkforward")                     # trade, sharpe
cfg = EXP04.cfg
from src.data_io import load_prices
from src.estimation import fit_var1, covariance, predictability_matrix, test_convention
from src.selection import all_subsets, enumerate_subsets, nu_weights, _numerator
from src.diagnostics import percentile_of
from src.backtest import run, self_test
from src.features import support_nu

RES = HERE / "results"
EXP04_CSV = cfg.RESULTS / "exp04_walkforward.csv"
TAG = "consegna-17-11"
MAX_HOURS = 2.0                                        # stop rule of step 0
N_WORKERS = cfg.WF_UNIVERSES                           # one process per universe
TOL = 1e-10                                            # |a - b| <= TOL * max(1, |b|)
CHANCE_COMMON = cfg.K * cfg.K / cfg.N_ASSETS           # assets shared by two random K-supports of N: K^2 / N = 0.83

# Table 4.1 (tab:wf) and the numbers under it, as printed in the thesis (check of step 0)
PRINTED = {
    "Sharpe, min nu, in sample": ("1.81", 2), "Sharpe, min nu, out of sample": ("-0.21", 2),
    "Sharpe, random, in sample": ("1.35", 2), "Sharpe, random, out of sample": ("-0.13", 2),
    "Half-life, min nu, in sample": ("1.6", 1), "Half-life, min nu, out of sample": ("16.9", 1),
    "Half-life, random, in sample": ("4.7", 1), "Half-life, random, out of sample": ("17.2", 1),
    "steps where min nu beats the median random (%)": ("46", 0),
    "whole-period Sharpe of min nu, median over universes": ("-0.14", 2),
    "whole-period percentile of min nu among random, median": ("54", 0),
    "whole-period percentile, lowest universe": ("0", 0),
    "whole-period percentile, highest universe": ("98", 0),
    "assets in common with the previous step, min nu (mean)": ("0.97", 2),
    "assets in common expected for two random supports": ("0.83", 2),
}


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
    """Date, HEAD, tag, versions and md5 of the files read."""
    head, tag = git("rev-parse", "HEAD"), git("rev-parse", "--verify", "--quiet", f"{TAG}^{{commit}}")
    log("=" * 100)
    log(f"exp44 --{mode}  {datetime.datetime.now().isoformat(timespec='seconds')}  ({platform.node()})")
    log(f"HEAD {head}; tag {TAG}: {'exists, ' + tag if tag else 'MISSING'}")
    if not tag:
        raise SystemExit(f"tag {TAG} not found: stop")
    log(f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}; "
        f"BLAS threads: default (OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}, "
        f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS')}), cores {os.cpu_count()}")
    for p in (cfg.PRICES_PKL, EXP04_CSV, ROOT / "experiments" / "exp04_walkforward.py", ROOT / "config.py"):
        log(f"md5 {p.relative_to(ROOT).as_posix()}: {md5(p)}")
    return head


# ---------------------------------------------------------------- both ends of the spectrum
def nu_extremes(A, G, subsets):
    """The generalised problem of selection.nu_weights, M_SS v = nu (Gamma_0)_SS v, on every support, with all K
    eigenpairs from scipy.linalg.eigh instead of the smallest only. Same numerator (selection._numerator with
    M = A Gamma_0 A' of the whole universe, as enumerate_subsets passes it), same symmetrised Gamma_0 block, weights
    rescaled to unit L2 norm. Returns nu_min, nu_max (m,) and W_min, W_max (m, K); NaN where eigh fails, as in
    enumerate_subsets."""
    M = predictability_matrix(A, G)
    m, k = len(subsets), len(subsets[0])
    lo, hi = np.full(m, np.nan), np.full(m, np.nan)
    W_lo, W_hi = np.full((m, k), np.nan), np.full((m, k), np.nan)
    for i, idx in enumerate(subsets):
        try:
            Gs = G[np.ix_(idx, idx)]
            Gs = (Gs + Gs.T) / 2
            w, V = eigh(_numerator(A, G, idx, M), Gs)      # ascending; V' Gs V = I
        except Exception:
            continue
        lo[i], hi[i] = w[0], w[-1]
        W_lo[i], W_hi[i] = V[:, 0] / np.linalg.norm(V[:, 0]), V[:, -1] / np.linalg.norm(V[:, -1])
    return lo, hi, W_lo, W_hi


def extremes_cholesky(M, G, supports):
    """Independent path for the check: smallest and largest eigenvalue of L^-1 M_SS L^-T, G_SS = L L', vectorised
    over the supports with numpy (no scipy)."""
    S = np.asarray(supports)
    Mss = M[S[:, :, None], S[:, None, :]]
    Gss = G[S[:, :, None], S[:, None, :]]
    Li = np.linalg.inv(np.linalg.cholesky((Gss + Gss.transpose(0, 2, 1)) / 2))
    C = Li @ Mss @ Li.transpose(0, 2, 1)
    v = np.linalg.eigvalsh((C + C.transpose(0, 2, 1)) / 2)
    return v[:, 0], v[:, -1]


# ---------------------------------------------------------------- the rule with the opposite position
def run_inverted(S_warm, S_trade, idx, w):
    """The frozen rule of backtest.run with the opposite position: the entry and exit days of run()'s trade log, the
    shares of the opposite sign, the same costs (they depend on |shares|). Day-by-day costs are rebuilt from the
    trade log as backtest._accounting_error does, and checked against run()'s total cost and gross P&L. Flipping
    the sign of w would not do it: the rule is symmetric in z, so run(-w) gives the same trades as run(w).
    Returns ({net_return, sharpe, n_trades}, daily net P&L)."""
    assert cfg.USE_LOG_PRICES
    r = run(S_warm, S_trade, idx, w)
    w = np.asarray(w, float)
    P = np.exp(np.asarray(S_trade, float)[:, list(idx)])
    unit = cfg.CAPITAL * w / np.abs(w).sum()
    rate, legs = cfg.COST_BPS / 1e4, np.count_nonzero(w)
    cost_t = np.zeros(len(P))
    for tr in r["trades"]:
        sh = tr["side"] * unit / P[tr["entry"]]
        for day in (tr["entry"], tr["exit"]):
            cost_t[day] += rate * np.abs(sh * P[day]).sum() + legs * cfg.COST_FIXED_LEG
    gross_t = r["daily_net_pnl"] + cost_t
    assert abs(cost_t.sum() - r["costs"]) < 1e-8 and abs(gross_t.sum() - r["gross_pnl"]) < 1e-8
    inv = -gross_t - cost_t
    net = -r["gross_pnl"] - r["costs"]
    return dict(net_return=net / cfg.CAPITAL, sharpe=EXP04.sharpe(inv), n_trades=r["n_trades"]), inv


# ---------------------------------------------------------------- phase 1: enumeration, one process per universe
def _wlog(path, s):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(s + "\n")


def enumerate_universe(args):
    """Worker: every step of one universe. The thesis's enumerate_subsets (minimum, as exp04) and, with with_max,
    nu_extremes on the same A and Gamma_0. Returns one dict per step."""
    u, cols, with_max, log_path = args
    prices = load_prices()
    X = prices[list(cols)].values
    subsets = all_subsets()
    starts = list(range(cfg.T_IN, len(prices) - cfg.T_OUT + 1, cfg.T_OUT))
    out = []
    for s, t in enumerate(starts):
        S_in = X[t - cfg.T_IN:t]
        A, G = fit_var1(S_in), covariance(S_in)
        t0 = time.perf_counter()
        nu, W, _ = enumerate_subsets(A, G, subsets)
        t1 = time.perf_counter()
        valid = np.isfinite(nu)
        best = int(np.argmin(np.where(valid, nu, np.inf)))
        rec = dict(u=u, s=s, t=t, invalid=np.flatnonzero(~valid), best=best, nu_best=float(nu[best]),
                   W_best=W[best].copy(), sec_thesis=t1 - t0)
        if with_max:
            lo, hi, W_lo, W_hi = nu_extremes(A, G, subsets)
            ok = np.isfinite(hi) & np.isfinite(lo)
            both = ok & valid
            order = np.argsort(np.where(both, hi, -np.inf))
            imax, i2 = int(order[-1]), int(order[-2])
            rec.update(sec_mine=time.perf_counter() - t1, same_valid=bool(np.array_equal(ok, valid)),
                       dmin=float(np.max(np.abs(lo[both] - nu[both]))),
                       argmin_same=bool(int(np.argmin(np.where(both, lo, np.inf))) == best),
                       imax=imax, nu_max=float(hi[imax]), max_gap=float(hi[imax] - hi[i2]),
                       W_max=W_hi[imax].copy(), n_max_ge_1=int((hi[both] >= 1).sum()))
        out.append(rec)
        if (s + 1) % 10 == 0 or s + 1 == len(starts):
            _wlog(log_path, f"  [worker] universe {u + 1} step {s + 1}/{len(starts)}  "
                            f"{rec['sec_thesis']:.1f} s thesis" + (f", {rec['sec_mine']:.1f} s eigh" if with_max else ""))
    return out


def phase1(universes, with_max, log):
    """enumerate_universe on every universe, in parallel; {(u, s): record}."""
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    jobs = [(u, list(cols), with_max, str(log.path)) for u, cols in enumerate(universes)]
    with ctx.Pool(N_WORKERS) as pool:
        res = pool.map(enumerate_universe, jobs)
    log(f"phase 1 (enumeration, {N_WORKERS} processes): {(time.perf_counter() - t0) / 60:.1f} min")
    return {(r["u"], r["s"]): r for out in res for r in out}


# ---------------------------------------------------------------- phase 2-3: exp04's draws and trades
def walk(prices, universes, rng, enum, with_max, log):
    """exp04's loop with its rng stream (continued after the universes): the minimum-nu basket and the R random
    supports, plus with_max the maximum-nu basket and the inverted rule on it. Returns the long rows (exp04's
    columns; basket in best, random_j, max, max_inv) and the chained daily out-of-sample net P&L."""
    t0 = time.perf_counter()
    subsets = all_subsets()
    starts = list(range(cfg.T_IN, len(prices) - cfg.T_OUT + 1, cfg.T_OUT))
    n_steps, L, U, R = len(starts), cfg.Z_LOOKBACK, cfg.WF_UNIVERSES, cfg.WF_RANDOM
    n_days = n_steps * cfg.T_OUT
    daily = {"best": np.zeros((U, n_days)), "random": np.zeros((U, R, n_days))}
    if with_max:
        daily["max"], daily["max_inv"] = np.zeros((U, n_days)), np.zeros((U, n_days))
    labels = ["best"] + [f"random_{j}" for j in range(1, R + 1)]
    rows, dw = [], 0.0
    for u, cols in enumerate(universes):
        X = prices[cols].values
        prev = prev_max = None
        for s, t in enumerate(starts):
            e = enum[(u, s)]
            assert e["t"] == t
            S_in, S_out = X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
            A, G = fit_var1(S_in), covariance(S_in)
            M = predictability_matrix(A, G)               # what enumerate_subsets passes to nu_weights
            valid = np.ones(len(subsets), bool)
            valid[e["invalid"]] = False
            best = e["best"]
            picks = [best] + list(rng.choice(np.flatnonzero(valid), R, replace=False))
            days = slice(s * cfg.T_OUT, (s + 1) * cfg.T_OUT)
            oos_start = str(prices.index[t].date())
            for j, (name, i) in enumerate(zip(labels, picks)):
                idx = subsets[i]
                nu_i, w = nu_weights(A, G, idx, M=M)      # = enumerate_subsets' nu[i], W[i]
                if j == 0:
                    dw = max(dw, abs(nu_i - e["nu_best"]), float(np.max(np.abs(w - e["W_best"]))))
                m_is, _ = EXP04.trade("is", S_in[:L], S_in[L:], idx, w)
                m_oos, d = EXP04.trade("oos", S_in, S_out, idx, w)
                if j == 0:
                    daily["best"][u, days] = d
                else:
                    daily["random"][u, j - 1, days] = d
                common = len(set(idx) & set(prev)) if j == 0 and prev is not None else np.nan
                rows.append(dict(universe=u + 1, step=s + 1, oos_start=oos_start, basket=name,
                                 assets=" ".join(map(str, idx)), nu=nu_i, common_prev=common, **m_is, **m_oos))
            prev = subsets[best]
            if with_max:
                idx, w = subsets[e["imax"]], e["W_max"]
                m_is, _ = EXP04.trade("is", S_in[:L], S_in[L:], idx, w)
                m_oos, d = EXP04.trade("oos", S_in, S_out, idx, w)
                daily["max"][u, days] = d
                common = len(set(idx) & set(prev_max)) if prev_max is not None else np.nan
                base = dict(universe=u + 1, step=s + 1, oos_start=oos_start, assets=" ".join(map(str, idx)),
                            nu=e["nu_max"])
                rows.append(dict(base, basket="max", common_prev=common, max_gap=e["max_gap"], **m_is, **m_oos))
                i_is, _ = run_inverted(S_in[:L], S_in[L:], idx, w)
                i_oos, d = run_inverted(S_in, S_out, idx, w)
                daily["max_inv"][u, days] = d
                rows.append(dict(base, basket="max_inv", **{f"is_{k}": v for k, v in i_is.items()},
                                 **{f"oos_{k}": v for k, v in i_oos.items()}))
                prev_max = idx
        log(f"  universe {u + 1}/{U} traded ({(time.perf_counter() - t0) / 60:.1f} min)")
    log(f"phases 2-3 (exp04's draws, trading): {(time.perf_counter() - t0) / 60:.1f} min; minimum-nu weights "
        f"recomputed in the main process vs the workers: max difference {dw:.1e}")
    return pd.DataFrame(rows), daily, starts


def compare_exp04(df, log):
    """Row by row against results/exp04_walkforward.csv: same rows, same supports, every number within TOL
    (relative above 1). Returns the table of the check (one row per column)."""
    ref = pd.read_csv(EXP04_CSV)
    mine = df[df.basket.str.match(r"^(best|random_\d+)$")].reset_index(drop=True)
    keys = ["universe", "step", "basket"]
    out = [dict(column="rows", n=len(ref), max_abs=np.nan, max_rel=np.nan, nan_same=True,
                ok=bool(len(ref) == len(mine)))]
    m = ref.merge(mine, on=keys, how="outer", suffixes=("_ref", "_new"), indicator=True)
    both = bool((m["_merge"] == "both").all())
    out.append(dict(column="(universe, step, basket) keys", n=len(m), max_abs=np.nan, max_rel=np.nan,
                    nan_same=True, ok=both))
    for c in ("oos_start", "assets"):
        out.append(dict(column=c, n=len(m), max_abs=np.nan, max_rel=np.nan, nan_same=True,
                        ok=bool((m[f"{c}_ref"].astype(str) == m[f"{c}_new"].astype(str)).all())))
    for c in [c for c in ref.columns if c not in keys + ["oos_start", "assets"]]:
        a, b = m[f"{c}_new"].to_numpy(float), m[f"{c}_ref"].to_numpy(float)
        na, nb = np.isnan(a), np.isnan(b)
        f = ~na & ~nb
        ab = np.abs(a[f] - b[f])
        rel = ab / np.maximum(1.0, np.abs(b[f]))
        out.append(dict(column=c, n=int(f.sum()), max_abs=float(ab.max()) if f.any() else 0.0,
                        max_rel=float(rel.max()) if f.any() else 0.0, nan_same=bool(np.array_equal(na, nb)),
                        ok=bool(np.array_equal(na, nb) and (rel <= TOL).all())))
    chk = pd.DataFrame(out)
    log("row-by-row check against results/exp04_walkforward.csv "
        f"({len(ref)} rows; |a - b| <= {TOL:g} max(1, |b|), NaN in the same places):")
    log(chk.to_string(index=False, float_format=lambda x: f"{x:.2e}"))
    return chk


def table41(df, daily, log):
    """Table 4.1 and the numbers under it, with exp04's definitions, against the printed digits."""
    best, rnd = df[df.basket == "best"], df[df.basket.str.startswith("random_")]
    U, R = daily["random"].shape[:2]
    rnd_med = rnd.groupby(["universe", "step"]).oos_sharpe.median()
    beats = best.set_index(["universe", "step"]).oos_sharpe > rnd_med
    sh_b = np.array([EXP04.sharpe(daily["best"][u]) for u in range(U)])
    sh_r = np.array([[EXP04.sharpe(daily["random"][u, j]) for j in range(R)] for u in range(U)])
    pct = np.array([percentile_of(sh_b[u:u + 1], sh_r[u]) for u in range(U)])
    val = {
        "Sharpe, min nu, in sample": best.is_sharpe.median(), "Sharpe, min nu, out of sample": best.oos_sharpe.median(),
        "Sharpe, random, in sample": rnd.is_sharpe.median(), "Sharpe, random, out of sample": rnd.oos_sharpe.median(),
        "Half-life, min nu, in sample": best.is_half_life.median(),
        "Half-life, min nu, out of sample": best.oos_half_life.median(),
        "Half-life, random, in sample": rnd.is_half_life.median(),
        "Half-life, random, out of sample": rnd.oos_half_life.median(),
        "steps where min nu beats the median random (%)": 100 * beats.mean(),
        "whole-period Sharpe of min nu, median over universes": np.median(sh_b),
        "whole-period percentile of min nu among random, median": np.median(pct),
        "whole-period percentile, lowest universe": pct.min(),
        "whole-period percentile, highest universe": pct.max(),
        "assets in common with the previous step, min nu (mean)": best.common_prev.mean(),
        "assets in common expected for two random supports": CHANCE_COMMON,
    }
    rows = []
    for k, (txt, dec) in PRINTED.items():
        v = float(val[k])
        got = f"{v:.{dec}f}"
        if got == "-0" or got == "-0." + "0" * dec:
            got = got[1:]
        rows.append(dict(quantity=k, value=v, rounded=got, printed=txt, ok=got == txt))
    t = pd.DataFrame(rows)
    log("Table 4.1 and the numbers under it (exp04's definitions) vs the printed digits:")
    log(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return t


# ---------------------------------------------------------------- step 0
def check_eigen_window(prices, universes, log):
    """nu_extremes against the thesis on every support of one window (universe 1, step 1): the minimum against
    enumerate_subsets and features.support_nu, the maximum against an independent numpy path; residuals of the
    eigen-equation; the Rayleigh quotient of random directions between the two ends. No basket is chosen or traded."""
    subsets = all_subsets()
    X = prices[universes[0]].values
    S_in = X[:cfg.T_IN]
    A, G = fit_var1(S_in), covariance(S_in)
    M = predictability_matrix(A, G)
    t0 = time.perf_counter()
    nu, W, _ = enumerate_subsets(A, G, subsets)
    t1 = time.perf_counter()
    lo, hi, W_lo, W_hi = nu_extremes(A, G, subsets)
    t2 = time.perf_counter()
    nu_v, _ = support_nu(A, G, np.array(subsets))
    c_lo, c_hi = extremes_cholesky(M, G, subsets)
    valid = np.isfinite(nu)
    S = np.array(subsets)[valid]
    Mss, Gss = M[S[:, :, None], S[:, None, :]], G[S[:, :, None], S[:, None, :]]
    Gss = (Gss + Gss.transpose(0, 2, 1)) / 2

    def resid(W_, lam):
        """Largest ||M w - nu G w|| / ||M w|| over the valid supports."""
        r = np.einsum("mij,mj->mi", Mss, W_) - lam[:, None] * np.einsum("mij,mj->mi", Gss, W_)
        return float(np.max(np.linalg.norm(r, axis=1) / np.linalg.norm(np.einsum("mij,mj->mi", Mss, W_), axis=1)))

    def rayleigh(W_):
        """w' M w / w' G w on the valid supports."""
        return np.einsum("mi,mij,mj->m", W_, Mss, W_) / np.einsum("mi,mij,mj->m", W_, Gss, W_)

    # Random directions on 2,000 valid supports: the quotient must lie in [nu_min, nu_max]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(S), 2000, replace=False)
    x = rng.normal(size=(2000, 200, cfg.K))
    q = np.einsum("pdi,pij,pdj->pd", x, Mss[pick], x) / np.einsum("pdi,pij,pdj->pd", x, Gss[pick], x)
    lo_v, hi_v = lo[valid], hi[valid]
    viol = float(max((lo_v[pick, None] - q).max(), (q - hi_v[pick, None]).max()))
    cos = np.abs(np.einsum("mi,mi->m", W[valid], W_lo[valid]))
    rows = [
        ("supports", len(subsets), len(subsets), True),
        ("same NaN pattern: nu_extremes vs enumerate_subsets", int((~valid).sum()),
         int((~np.isfinite(lo)).sum()), bool(np.array_equal(valid, np.isfinite(lo)))),
        ("max |nu_min(nu_extremes) - nu(enumerate_subsets)|", float(np.max(np.abs(lo[valid] - nu[valid]))), TOL,
         bool(np.max(np.abs(lo[valid] - nu[valid])) < TOL)),
        ("same argmin", int(np.nanargmin(nu)), int(np.nanargmin(lo)), bool(np.nanargmin(nu) == np.nanargmin(lo))),
        ("max |nu_min(nu_extremes) - features.support_nu|", float(np.max(np.abs(lo[valid] - nu_v[valid]))), TOL,
         bool(np.max(np.abs(lo[valid] - nu_v[valid])) < TOL)),
        ("max 1 - |cos| between the minimum-nu weights (thesis vs here)", float(np.max(1 - cos)), 1e-8,
         bool(np.max(1 - cos) < 1e-8)),
        ("max |nu_max(nu_extremes) - numpy Cholesky path|", float(np.max(np.abs(hi[valid] - c_hi[valid]))), TOL,
         bool(np.max(np.abs(hi[valid] - c_hi[valid])) < TOL)),
        ("max |nu_min(nu_extremes) - numpy Cholesky path|", float(np.max(np.abs(lo[valid] - c_lo[valid]))), TOL,
         bool(np.max(np.abs(lo[valid] - c_lo[valid])) < TOL)),
        ("max relative residual ||M w - nu G w||, maximum", resid(W_hi[valid], hi[valid]), 1e-8, None),
        ("max relative residual ||M w - nu G w||, minimum", resid(W_lo[valid], lo[valid]), 1e-8, None),
        ("max |Rayleigh quotient(W_max) - nu_max|", float(np.max(np.abs(rayleigh(W_hi[valid]) - hi[valid]))), TOL,
         None),
        ("random directions outside [nu_min, nu_max] (max excess)", viol, 1e-12, bool(viol <= 1e-12)),
        ("seconds: enumerate_subsets / nu_extremes", t1 - t0, t2 - t1, True),
    ]
    out = []
    for name, a, b, ok in rows:
        if ok is None:
            ok = bool(a < b)
        out.append(dict(check=f"window U1 step 1: {name}", value=a, threshold_or_ref=b, ok=ok))
    return pd.DataFrame(out), t1 - t0, t2 - t1


def check_simulated_var(log):
    """The simulated VAR(1) with A known of estimation.test_convention (same seed 0, n = 4, 200,000 days, spectral
    radius 1/1.2, unit shocks, 1,000 days of burn-in), replayed here because test_convention returns only True.
    The true Gamma_0 solves Gamma_0 = A Gamma_0 A' + I. On the whole universe and on every support of 3 assets:
    (a) nu_extremes with the true A and Gamma_0 against the true extremes (numpy Cholesky path);
    (b) the empirical predictability var(x' A s_t) / var(x' s_t) of the maximum-nu weights against nu_max
        (tolerance 0.02 as test_convention), true A and sample Gamma_0;
    (c) nu_max estimated from the path (fit_var1, covariance) against the true one, relative 0.02;
    and the minimum against selection.nu_weights in (a)."""
    rng = np.random.default_rng(0)
    n, t = 4, 200_000
    A = rng.normal(0, 0.4, (n, n))
    A /= abs(np.linalg.eigvals(A)).max() * 1.2
    s = np.zeros((t, n))
    for i in range(t - 1):
        s[i + 1] = A @ s[i] + rng.normal(0, 1, n)
    s = s[1000:]
    G_true = solve_discrete_lyapunov(A, np.eye(n))
    G_hat, A_hat = covariance(s), fit_var1(s)
    supports = [list(range(n))] + all_subsets(n, 3)
    M_true = predictability_matrix(A, G_true)
    t_hi = [float(extremes_cholesky(M_true, G_true, [idx])[1][0]) for idx in supports]
    out = []
    for idx in supports:
        tag = "all 4 assets" if len(idx) == n else f"support {idx}"
        lo, hi, W_lo, W_hi = nu_extremes(A, G_true, [idx])
        nu_t, _ = nu_weights(A, G_true, idx)
        lo_s, hi_s, _, W_hs = nu_extremes(A, G_hat, [idx])
        x = np.zeros(n)
        x[idx] = W_hs[0]
        emp = float(((s[:-1] @ A.T) @ x).var() / (s @ x).var())
        lo_e, hi_e, _, _ = nu_extremes(A_hat, G_hat, [idx])
        k = supports.index(idx)
        out += [
            dict(check=f"simulated VAR, {tag}: nu_max(nu_extremes, true A, Gamma_0) vs truth", value=float(hi[0]),
                 threshold_or_ref=float(t_hi[k]), ok=bool(abs(hi[0] - t_hi[k]) < TOL)),
            dict(check=f"simulated VAR, {tag}: nu_min(nu_extremes) vs selection.nu_weights, true A, Gamma_0",
                 value=float(lo[0]), threshold_or_ref=float(nu_t), ok=bool(abs(lo[0] - nu_t) < TOL)),
            dict(check=f"simulated VAR, {tag}: empirical var(x'A s)/var(x's) of the max weights vs nu_max (0.02)",
                 value=emp, threshold_or_ref=float(hi_s[0]), ok=bool(abs(emp / hi_s[0] - 1) < 0.02)),
            dict(check=f"simulated VAR, {tag}: nu_max estimated (fit_var1, covariance) vs truth (0.02)",
                 value=float(hi_e[0]), threshold_or_ref=float(t_hi[k]), ok=bool(abs(hi_e[0] / t_hi[k] - 1) < 0.02)),
        ]
    return pd.DataFrame(out)


def timing(prices, universes, sec_thesis, sec_mine, log):
    """Trading time of one step (universe 1, step 1): the minimum-nu basket and 100 supports drawn here (not exp04's
    stream), each traded twice, plus the minimum-nu basket four more times as a stand-in for the maximum-nu basket
    and the inverted rule (no maximum-nu basket is traded in step 0)."""
    subsets = all_subsets()
    X = prices[universes[0]].values
    S_in, S_out = X[:cfg.T_IN], X[cfg.T_IN:cfg.T_IN + cfg.T_OUT]
    A, G = fit_var1(S_in), covariance(S_in)
    M = predictability_matrix(A, G)
    rng = np.random.default_rng(1)
    picks = rng.choice(len(subsets), cfg.WF_RANDOM + 1, replace=False)
    L = cfg.Z_LOOKBACK
    t0 = time.perf_counter()
    for i in picks:
        nu_i, w = nu_weights(A, G, subsets[i], M=M)
        EXP04.trade("is", S_in[:L], S_in[L:], subsets[i], w)
        EXP04.trade("oos", S_in, S_out, subsets[i], w)
    idx0 = subsets[picks[0]]
    w0 = nu_weights(A, G, idx0, M=M)[1]
    EXP04.trade("is", S_in[:L], S_in[L:], idx0, w0)
    EXP04.trade("oos", S_in, S_out, idx0, w0)
    run_inverted(S_in[:L], S_in[L:], idx0, w0)
    run_inverted(S_in, S_out, idx0, w0)
    sec_trade = time.perf_counter() - t0
    n_steps = len(range(cfg.T_IN, len(prices) - cfg.T_OUT + 1, cfg.T_OUT))
    seq = cfg.WF_UNIVERSES * n_steps * (sec_thesis + sec_mine + sec_trade) / 3600
    wall = (n_steps * (sec_thesis + sec_mine) + cfg.WF_UNIVERSES * n_steps * sec_trade) / 3600
    log(f"timing, one step of one universe: enumerate_subsets {sec_thesis:.1f} s, nu_extremes {sec_mine:.1f} s, "
        f"trading {sec_trade:.2f} s; {cfg.WF_UNIVERSES} x {n_steps} steps: {seq:.2f} h in one process, "
        f"{wall:.2f} h of wall time with {N_WORKERS} processes (enumeration in parallel, trading in one)")
    return pd.DataFrame([dict(check="timing: forecast for --run, hours of wall time", value=wall,
                              threshold_or_ref=MAX_HOURS, ok=bool(wall <= MAX_HOURS)),
                         dict(check="timing: forecast for --run, hours in one process", value=seq,
                              threshold_or_ref=MAX_HOURS, ok=bool(seq <= MAX_HOURS))])


def setup(log):
    """The thesis's own checks (as exp04's main), the panel and exp04's universes (its stream, first draws)."""
    assert test_convention(), "VAR convention check failed"
    st = self_test(cfg.SEED)
    assert all(v for k, v in st.items() if k.endswith("_ok")), st
    log("estimation.test_convention and backtest.self_test: passed")
    prices = load_prices()
    rng = np.random.default_rng(cfg.WF_SEED)
    universes = [list(rng.choice(prices.columns, cfg.N_ASSETS, replace=False)) for _ in range(cfg.WF_UNIVERSES)]
    return prices, rng, universes


def step0(log):
    """--check: the eigen checks, the timing, then exp04 rerun with the thesis's functions (minimum only) and
    compared row by row and with the printed Table 4.1. Stops at the first failure."""
    prices, rng, universes = setup(log)
    eig, sec_thesis, sec_mine = check_eigen_window(prices, universes, log)
    sim = check_simulated_var(log)
    tim = timing(prices, universes, sec_thesis, sec_mine, log)
    checks = pd.concat([eig, sim, tim], ignore_index=True)
    checks.to_csv(RES / "check_eigen.csv", index=False)
    log("eigenvalue checks and timing (results/check_eigen.csv):")
    log(checks.to_string(index=False, float_format=lambda x: f"{x:.3e}"))
    if not checks.ok.all():
        raise SystemExit("a check of the eigenproblem or the timing failed: stop")
    enum = phase1(universes, False, log)
    df, daily, _ = walk(prices, universes, rng, enum, False, log)
    chk = compare_exp04(df, log)
    t41 = table41(df, daily, log)
    pd.concat([chk.assign(part="row-by-row vs exp04_walkforward.csv"),
               t41.assign(part="Table 4.1 vs printed")], ignore_index=True).to_csv(RES / "check_repro.csv",
                                                                                  index=False)
    if not (chk.ok.all() and t41.ok.all()):
        raise SystemExit("exp04 is not reproduced: stop")
    log("step 0 passed: exp04 reproduced row by row and Table 4.1 at the printed digits")


# ---------------------------------------------------------------- step 2
def summaries(df, daily, starts, prices, log):
    """steps.csv (wide), random_rows.parquet, summary.csv, test_input.csv, tests.csv."""
    U, R = daily["random"].shape[:2]
    key = ["universe", "step"]
    best, mx, inv = (df[df.basket == b].set_index(key) for b in ("best", "max", "max_inv"))
    rnd = df[df.basket.str.startswith("random_")]
    rmed = rnd.groupby(key).median(numeric_only=True)
    metr = ["net_return", "sharpe", "n_trades", "stop_share", "phi2", "half_life"]
    cols = ["nu", "common_prev"] + [f"{p}_{m}" for p in ("is", "oos") for m in metr]

    st = pd.DataFrame(index=best.index)
    st["oos_start"] = best.oos_start
    for tag, d in (("max", mx), ("min", best)):
        st[f"{tag}_assets"] = d.assets
        for c in cols + (["max_gap"] if tag == "max" else []):
            st[f"{tag}_{c}"] = d[c]
    for c in ["nu"] + [f"{p}_{m}" for p in ("is", "oos") for m in metr]:
        st[f"rnd_med_{c}"] = rmed[c]
    for p in ("is", "oos"):
        for m in ("net_return", "sharpe", "n_trades"):
            st[f"inv_{p}_{m}"] = inv[f"{p}_{m}"]
    st["diff_max_minus_rnd_oos_net_return"] = st.max_oos_net_return - st.rnd_med_oos_net_return
    st["diff_min_minus_rnd_oos_net_return"] = st.min_oos_net_return - st.rnd_med_oos_net_return
    st["diff_max_minus_min_oos_net_return"] = st.max_oos_net_return - st.min_oos_net_return
    st = st.reset_index()
    st.to_csv(RES / "steps.csv", index=False)
    rnd.drop(columns=["max_gap"], errors="ignore").to_parquet(RES / "random_rows.parquet", index=False)

    # ---- main test: per step, mean over the universes of (max - median random), Wilcoxon two-sided
    d = st.groupby("step").diff_max_minus_rnd_oos_net_return.mean()
    d_min = st.groupby("step").diff_min_minus_rnd_oos_net_return.mean()
    pd.DataFrame({"step": d.index, "oos_start": st.groupby("step").oos_start.first().values,
                  "max_minus_rnd_median_net_return": d.values,
                  "min_minus_rnd_median_net_return (descriptive)": d_min.values}).to_csv(RES / "test_input.csv",
                                                                                         index=False)
    w = wilcoxon(d.values, alternative="two-sided")
    p = float(w.pvalue)
    n_zero, n_tie = int((d.values == 0).sum()), int(len(d) - len(np.unique(np.abs(d.values))))

    # ---- descriptive measures, exp04's definitions
    rows = []

    def add(block, config, measure, value):
        rows.append(dict(block=block, config=config, measure=measure, value=float(value)))

    sets = {"max": df[df.basket == "max"], "min": df[df.basket == "best"], "random": rnd,
            "max_inv": df[df.basket == "max_inv"]}
    for c, g in sets.items():
        for col in ("is_sharpe", "oos_sharpe", "is_half_life", "oos_half_life", "is_phi2", "oos_phi2",
                    "is_net_return", "oos_net_return", "is_n_trades", "oos_n_trades", "nu"):
            if c == "max_inv" and col in ("is_half_life", "oos_half_life", "is_phi2", "oos_phi2", "nu"):
                continue
            add("medians (random: over every random row, as Table 4.1)", c, f"median {col}", g[col].median())
        add("means", c, "mean oos_net_return", g.oos_net_return.mean())
        add("means", c, "mean is_net_return", g.is_net_return.mean())
        add("counts", c, "rows", len(g))
        add("counts", c, "rows with NaN oos_sharpe (no trade)", g.oos_sharpe.isna().sum())
        if c != "max_inv":
            add("persistence", c, "share of rows with oos_phi2 > 1", (g.oos_phi2 > 1).mean())
            add("persistence", c, "share of rows with is_phi2 > 1", (g.is_phi2 > 1).mean())
    rnd_sh = rnd.groupby(key).oos_sharpe.median()
    for c in ("max", "min", "max_inv"):
        g = sets[c].set_index(key)
        add("steps", c, "share of steps with oos_sharpe > median random oos_sharpe (exp04's rule)",
            (g.oos_sharpe > rnd_sh).mean())
        add("steps", c, "share of steps with oos_net_return > median random oos_net_return",
            (g.oos_net_return > rmed.oos_net_return).mean())
    for c in ("max", "min"):
        g = sets[c]
        add("stability", c, "mean assets in common with the previous step", g.common_prev.mean())
        add("stability", c, "median assets in common with the previous step", g.common_prev.median())
    add("stability", "random", "expected assets in common, two random supports (K^2/N)", CHANCE_COMMON)
    add("stability", "max", "median gap between the largest and second-largest nu_max of the step",
        sets["max"].max_gap.median())
    add("stability", "max", "min gap between the largest and second-largest nu_max of the step",
        sets["max"].max_gap.min())

    sh_r = np.array([[EXP04.sharpe(daily["random"][u, j]) for j in range(R)] for u in range(U)])
    per_u = []
    for c, key_d in (("max", "max"), ("min", "best"), ("max_inv", "max_inv")):
        sh = np.array([EXP04.sharpe(daily[key_d][u]) for u in range(U)])
        pct = np.array([percentile_of(sh[u:u + 1], sh_r[u]) for u in range(U)])
        ann = 100 * daily[key_d].mean(axis=1) * EXP04.DAYS_PER_YEAR / cfg.CAPITAL
        tot = daily[key_d].sum(axis=1)
        for u in range(U):
            per_u.append(dict(universe=u + 1, config=c, sharpe_full=sh[u], pct_among_random=pct[u],
                              ann_return_pct=ann[u], total_net_pnl=tot[u]))
        add("whole period", c, "Sharpe of the chained daily P&L, median over universes", np.median(sh))
        add("whole period", c, "percentile among the random slots, median over universes", np.median(pct))
        add("whole period", c, "percentile among the random slots, lowest universe", pct.min())
        add("whole period", c, "percentile among the random slots, highest universe", pct.max())
        add("whole period", c, "annual net return % of capital, median over universes", np.median(ann))
        add("whole period", c, "total net P&L $, sum over universes", tot.sum())
        add("whole period", c, "universes with a negative total net P&L", (tot < 0).sum())
    add("whole period", "random", "Sharpe of the chained daily P&L, median over universes and slots",
        np.nanmedian(sh_r))
    for u in range(U):
        per_u.append(dict(universe=u + 1, config="random (median of the slots)", sharpe_full=np.nanmedian(sh_r[u]),
                          pct_among_random=np.nan,
                          ann_return_pct=np.median(100 * daily["random"][u].mean(axis=1) * EXP04.DAYS_PER_YEAR
                                                   / cfg.CAPITAL),
                          total_net_pnl=np.median(daily["random"][u].sum(axis=1))))
    add("max vs min", "max - min", "median per-step oos_net_return difference",
        st.diff_max_minus_min_oos_net_return.median())
    add("max vs min", "max - min", "share of rows with max oos_net_return > min oos_net_return",
        (st.diff_max_minus_min_oos_net_return > 0).mean())
    add("max vs min", "max - min", "steps where the max and the min support coincide",
        (st.max_assets == st.min_assets).sum())
    add("main test, descriptive twin", "min", "median over steps of (min - median random) oos_net_return, "
        "mean over universes (no test)", d_min.median())
    summ = pd.DataFrame(rows)
    pu = pd.DataFrame(per_u)
    summ.to_csv(RES / "summary.csv", index=False)
    pu.to_csv(RES / "summary_per_universe.csv", index=False)

    # ---- tests.csv: the main test, the predictions, the reading rule
    def get(c, m):
        return float(summ[(summ.config == c) & (summ.measure == m)].value.iloc[0])

    med_d = float(np.median(d.values))
    hl_oos, sh_oos = get("max", "median oos_half_life"), get("max", "median oos_sharpe")
    hl_is, sh_is = get("max", "median is_half_life"), get("max", "median is_sharpe")
    common = get("max", "mean assets in common with the previous step")
    inv_mean = get("max_inv", "mean oos_net_return")
    if p < 0.05:
        reading = ("p < 0.05, positive difference: the maximum-nu basket is closer to a tradable basket than random"
                   if med_d > 0 else "p < 0.05, negative difference: the maximum-nu basket is farther from a "
                   "tradable basket than random")
    else:
        reading = "p >= 0.05: neither end of the spectrum differs from chance out of sample"
    tests = pd.DataFrame([
        dict(item="main test: Wilcoxon signed-rank, two-sided, alpha 0.05",
             detail=f"41 steps; per step the mean over the 5 universes of the out-of-sample net return of the "
                    f"maximum-nu basket minus the median of the 100 random; scipy {scipy.__version__} defaults "
                    f"(zero_method wilcox, method auto); zeros {n_zero}, tied |d| {n_tie}",
             value=p, statistic=float(w.statistic), n=len(d), median_diff=med_d, mean_diff=float(d.mean()),
             share_positive=float((d > 0).mean()), holds=np.nan),
        dict(item="reading rule", detail=reading, value=np.nan, statistic=np.nan, n=np.nan, median_diff=med_d,
             mean_diff=np.nan, share_positive=np.nan, holds=np.nan),
        dict(item="prediction: out-of-sample median half-life of the max in [15, 20] days", detail="",
             value=hl_oos, holds=bool(15 <= hl_oos <= 20)),
        dict(item="prediction: out-of-sample median Sharpe of the max in [-0.40, +0.10]", detail="",
             value=sh_oos, holds=bool(-0.40 <= sh_oos <= 0.10)),
        dict(item="prediction: main test p > 0.05", detail="", value=p, holds=bool(p > 0.05)),
        dict(item="prediction: in-sample median half-life of the max above 4.7 days", detail="",
             value=hl_is, holds=bool(hl_is > 4.7)),
        dict(item="prediction: in-sample median Sharpe of the max below 1.35", detail="",
             value=sh_is, holds=bool(sh_is < 1.35)),
        dict(item="prediction: mean assets in common with the previous step below 1.5 of 5", detail="",
             value=common, holds=bool(common < 1.5)),
        dict(item="prediction: the inverted rule loses net (mean out-of-sample net return per step < 0, "
                  "5 universes x 41 steps)", detail="", value=inv_mean, holds=bool(inv_mean < 0)),
    ])
    tests.to_csv(RES / "tests.csv", index=False)
    log("\nsteps.csv, random_rows.parquet, summary.csv, summary_per_universe.csv, test_input.csv, tests.csv written")
    show = summ[summ.block.str.startswith("medians")].pivot(index="measure", columns="config", values="value")
    log(show[["max", "min", "random", "max_inv"]].to_string(float_format=lambda x: f"{x:.3f}"))
    log(summ[~summ.block.str.startswith("medians")].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log(pu.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    log(tests.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def step2(log):
    """--run: preregistration committed and unchanged, then the walk-forward with the maximum-nu basket; the minimum
    and the random supports checked again row by row against exp04."""
    pre = HERE / "preregistration.md"
    rel = pre.relative_to(ROOT).as_posix()
    committed = git("log", "-1", "--format=%h %ad", "--date=iso", "--", rel)
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode != 0
    log(f"preregistration: last commit {committed or 'NONE'}; changed since: {dirty}")
    if not committed or dirty:
        raise SystemExit("preregistration.md is not committed or has changed since: stop")
    t0 = time.perf_counter()
    prices, rng, universes = setup(log)
    enum = phase1(universes, True, log)
    e = list(enum.values())
    log(f"nu_extremes vs enumerate_subsets on every support of every step ({len(e)} steps): max |nu_min diff| "
        f"{max(r['dmin'] for r in e):.2e}; same NaN pattern in {sum(r['same_valid'] for r in e)}; same argmin in "
        f"{sum(r['argmin_same'] for r in e)}; supports with nu_max >= 1: {sum(r['n_max_ge_1'] for r in e)}; "
        f"enumeration seconds per step: thesis {np.mean([r['sec_thesis'] for r in e]):.1f}, "
        f"eigh {np.mean([r['sec_mine'] for r in e]):.1f}")
    if not (max(r["dmin"] for r in e) < TOL and all(r["same_valid"] and r["argmin_same"] for r in e)):
        raise SystemExit("nu_extremes does not match the thesis's minimum on some step: stop")
    df, daily, starts = walk(prices, universes, rng, enum, True, log)
    chk = compare_exp04(df, log)
    if not chk.ok.all():
        raise SystemExit("the minimum-nu basket or the random supports differ from exp04: stop")
    chk.to_csv(RES / "check_repro_run.csv", index=False)
    summaries(df, daily, starts, prices, log)
    log(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")
    for f in sorted(RES.iterdir()):
        if f.name != "log.txt":
            log(f"md5 results/{f.name}: {md5(f)}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="step 0")
    g.add_argument("--run", action="store_true", help="step 2")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    log = Log(RES / "log.txt")
    keep_awake()
    t0 = time.perf_counter()
    header(log, "check" if a.check else "run")
    try:
        step0(log) if a.check else step2(log)
    except SystemExit as e:
        log(f"STOP: {e}")
        raise
    log(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
