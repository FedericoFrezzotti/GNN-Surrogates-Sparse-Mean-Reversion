"""Learned pre-selection: the pilot of an amortised support search.

Preregistered in results/exp30_preregistration.md (commit 392e5fb), with the
author's decisions taken before it: Ledoit-Wolf precision in place of the
smallest eigenvectors, SA budgets as fixed numbers of moves (AMORT_SA_MOVES,
measured by --trial), the long SA as 3 restarts of the 60 s moves, the stopping
rule of nu at N = 60, out of sample for every objective in test A, ties as half
a win.

Here the surrogate imitates a computation, the in-sample search of the best
support of K assets. A LightGBM ranker scores every asset, the AMORT_KEEP best
are kept and the search is exact on C(AMORT_KEEP, K). Objectives, all minimised
on the estimation window:
    gmv     global minimum variance of the daily log returns with the budget
            constraint, v(S) = 1 / (1' Sigma_S^-1 1)
    spread  smallest eigenvalue of Gamma_0 (log prices) on the support (exp26)
    nu      the predictability of part one, full numerator; N <= 60 only
Training: AMORT_TRAIN_UNIVERSES universes of N_ASSETS assets (exp04's and new
ones) on exp04's steps AMORT_TRAIN_STEPS, every support enumerated. Test A:
AMORT_A_WINDOWS windows of the test steps with AMORT_A_N assets, every support
enumerated. Test B: the test steps on all the assets, gmv and spread, against
greedy, SA and a long SA.

--trial times the pieces and measures SA's moves per second (the numbers for
AMORT_SA_MOVES); it writes nothing.
"""
import sys, pathlib, time, argparse, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations, chain
from math import ceil, comb
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import rankdata, spearmanr
from sklearn.covariance import LedoitWolf

import config as cfg
from src.data_io import load_prices
from src.estimation import fit_var1, covariance, predictability_matrix
from src.features import support_nu
from src.selection import nu_weights
from src.graph import eg_tstats
from src.diagnostics import phi2, sign_test
from src.reporting import Numbers, p_value


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """The module experiments/<name>.py, executed once (its main does not run)."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP10 = _load("exp10_baselines")             # quintiles: exp10's relevance grades for lambdarank
K = cfg.K
OBJECTIVES = ("gmv", "spread", "nu")
# The 9 preregistered node features; each also as its percentile rank inside the universe (18 inputs)
BASE_FEATS = ("vol", "phi_own", "corr_max", "corr_mean", "pca_resid", "eg_best", "prec_levels", "prec_returns",
              "gmv_lw")
FEATS = [*BASE_FEATS, *(f"{f}_rank" for f in BASE_FEATS)]
CLASSICAL = {"gmv": "gmv_lw", "spread": "prec_levels"}      # nu has no classical pre-selection (greedy and SA are)
PRESEL = ("learned", "single", "classical", "corr")
# Codes of the random streams: default_rng((AMORT_SEED, code, ...)) does not depend on the order of the loops
NEW_UNIVERSES, TEST_A_DRAW, RANDOM_PRESEL, SA_STREAM, RANDOM_SUPPORTS, LONG_SA = range(6)
SUBS = {}


# Every K-subset of n assets, int16, built once per n (C(60, 5) = 5,461,512 rows)
def subsets(n):
    """(C(n, K), K) int16 array of the K-subsets of range(n), lexicographic order, cached in SUBS."""
    if n not in SUBS:
        m = comb(n, K)
        SUBS[n] = np.fromiter(chain.from_iterable(combinations(range(n), K)), dtype=np.int16,
                              count=m * K).reshape(m, K)
    return SUBS[n]


# ---------------------------------------------------------------- objectives
def gmv_eval(Sig, sup, weights=False):
    """v(S) = 1 / (1' Sigma_S^-1 1) on every support (rows of sup), and the
    budget-constrained weights Sigma_S^-1 1 / (1' Sigma_S^-1 1).

    Sig: (N, N) sample covariance of the daily log returns; sup: (m, K).
    Returns v (m,), and with weights=True also the weights (m, K), summing to 1."""
    B = Sig[sup[:, :, None], sup[:, None, :]]
    # x = Sigma_S^-1 1 for every support at once; its sum is 1' Sigma_S^-1 1
    x = np.linalg.solve(B, np.ones(sup.shape + (1,)))[..., 0]
    den = x.sum(axis=1)
    return (1.0 / den, x / den[:, None]) if weights else 1.0 / den


def spread_eval(G, sup, weights=False):
    """Smallest eigenvalue of Gamma_0 on every support and its unit eigenvector.

    G: (N, N) covariance of the log prices; sup: (m, K). Returns lambda_min (m,),
    and with weights=True also the eigenvectors (m, K)."""
    B = G[sup[:, :, None], sup[:, None, :]]
    B = (B + B.transpose(0, 2, 1)) / 2
    if weights:
        v, V = np.linalg.eigh(B)
        return v[:, 0], V[:, :, 0]
    return np.linalg.eigvalsh(B)[:, 0]


def evaluate(obj, c, sup, weights=False):
    """Objective (and weights) of every support in the window's context c.

    obj: "gmv", "spread" or "nu" (nu needs c["A"], present only when N <= AMORT_A_N)."""
    if obj == "gmv":
        return gmv_eval(c["Sig"], sup, weights)
    if obj == "spread":
        return spread_eval(c["G"], sup, weights)
    nu, W = support_nu(c["A"], c["G"], sup)            # full numerator, NaN where Gamma_0[S,S] is not PD
    return (nu, W) if weights else nu


# Every support in blocks of CARD_BLOCK; non-finite values become +inf (never the minimum)
def enumerate_all(obj, c, sup):
    """Objective of every row of sup (m, K) in context c: (m,), +inf where not finite."""
    out = np.empty(len(sup))
    for a in range(0, len(sup), cfg.CARD_BLOCK):
        out[a:a + cfg.CARD_BLOCK] = evaluate(obj, c, sup[a:a + cfg.CARD_BLOCK])
    return np.where(np.isfinite(out), out, np.inf)


# ---------------------------------------------------------------- windows and features
def tstep(s):
    """Decision day of exp04's step s (row of the panel): t = T_IN + (s - 1) T_OUT."""
    return cfg.T_IN + (s - 1) * cfg.T_OUT


def context(X, cols, s):
    """Estimation and verification blocks of one universe at exp04's step s,
    with the matrices of the three objectives (the VAR only when N <= AMORT_A_N).

    X: (days, all assets) log prices; cols: the universe's columns. Returns a dict:
    t, s, n, S_in (T_IN, n), S_out (T_OUT, n), R (T_IN - 1, n) daily log returns,
    Sig (their covariance, ddof 1), G = Gamma_0 of the levels, and A when n <= AMORT_A_N."""
    t = tstep(s)
    # Estimation: the T_IN days before t (rows t - T_IN .. t - 1); verification: the T_OUT days from t
    S_in, S_out = X[t - cfg.T_IN:t][:, cols], X[t:t + cfg.T_OUT][:, cols]
    R = np.diff(S_in, axis=0)
    c = dict(t=t, s=s, n=len(cols), S_in=S_in, S_out=S_out, R=R, Sig=np.cov(R.T), G=covariance(S_in))
    if len(cols) <= cfg.AMORT_A_N:
        c["A"] = fit_var1(S_in)
    return c


def eg_blocked(S, block=None):
    """src.graph.eg_tstats computed a block of rows at a time, to bound memory
    at N = 345 (the (N, N, T) residuals of eg_tstats take gigabytes).

    S: (T, N) log prices. Returns t (N, N): t[i, j] the ADF t-statistic (one
    lag, no constant) of the residual of y_i regressed on y_j with a constant,
    NaN on the diagonal. block: rows per block, by default about 5e6 / (N T)."""
    Y = np.asarray(S, float)
    Yc = Y - Y.mean(axis=0)
    C = Yc.T @ Yc
    b = C / np.diag(C)[None, :]                      # b[i, j]: slope of y_i on y_j
    n = Y.shape[1]
    block = block or max(1, int(5e6 // (n * Y.shape[0])))
    t = np.empty((n, n))
    for a in range(0, n, block):
        r = slice(a, min(a + block, n))
        # Residuals of y_i on y_j for the rows of the block, then the ADF regression with one lag, no constant
        e = Yc.T[r, None, :] - b[r, :, None] * Yc.T[None, :, :]
        de = np.diff(e, axis=-1)
        y, x0, x1 = de[..., 1:], e[..., 1:-1], de[..., :-1]
        s00, s01, s11 = (x0 * x0).sum(-1), (x0 * x1).sum(-1), (x1 * x1).sum(-1)
        s0y, s1y = (x0 * y).sum(-1), (x1 * y).sum(-1)
        # OLS of de_t on (e_{t-1}, de_{t-1}) by the 2 x 2 normal equations; t of the coefficient g on e_{t-1}
        with np.errstate(divide="ignore", invalid="ignore"):
            det = s00 * s11 - s01 ** 2
            g = (s11 * s0y - s01 * s1y) / det
            d = (s00 * s1y - s01 * s0y) / det
            rss = ((y - g[..., None] * x0 - d[..., None] * x1) ** 2).sum(-1)
            t[r] = g / np.sqrt(rss / (y.shape[-1] - 2) * s11 / det)
    np.fill_diagonal(t, np.nan)
    return t


def node_features(c):
    """The preregistered node features of the universe on its estimation
    window, raw and as percentile ranks inside the universe: (N, 18)."""
    S, R, n = c["S_in"], c["R"], c["n"]
    f = {"vol": R.std(axis=0, ddof=1)}
    # phi of the asset's own log price: lag-1 OLS slope after demeaning (diagnostics.phi2, not squared)
    p = S - S.mean(axis=0)
    f["phi_own"] = (p[:-1] * p[1:]).sum(axis=0) / (p[:-1] ** 2).sum(axis=0)
    Cr = np.corrcoef(R.T)
    ab = np.abs(Cr)
    np.fill_diagonal(ab, np.nan)
    f["corr_max"], f["corr_mean"] = np.nanmax(ab, axis=1), np.nanmean(ab, axis=1)
    # Standardised returns: unit variance = sum_k lambda_k v_ik^2; the first 3 components removed
    lam, V = np.linalg.eigh(Cr)
    f["pca_resid"] = 1.0 - (V[:, -3:] ** 2 * lam[-3:]).sum(axis=1)
    t = eg_blocked(S)
    # eg_best: max over j of -min(t_ij, t_ji), the more cointegrated direction of each pair
    coint = -np.fmin(t, t.T)
    np.fill_diagonal(coint, -np.inf)
    f["eg_best"] = coint.max(axis=1)
    # Ledoit-Wolf precision times variance = 1 / (1 - R^2) of the asset on the others (levels, then returns)
    lw = LedoitWolf().fit(S)
    f["prec_levels"] = np.diag(lw.covariance_) * np.diag(lw.precision_)
    Z = (R - R.mean(axis=0)) / R.std(axis=0)
    lw = LedoitWolf().fit(Z)
    f["prec_returns"] = np.diag(lw.covariance_) * np.diag(lw.precision_)
    # |weight| in the Ledoit-Wolf global minimum-variance portfolio of the whole universe
    P = LedoitWolf().fit(R).precision_
    f["gmv_lw"] = np.abs(P.sum(axis=1) / P.sum())
    F = np.column_stack([f[k] for k in BASE_FEATS])
    # Percentile ranks inside the universe (rank / N, ties averaged): comparable across N
    ranks = np.column_stack([rankdata(F[:, j]) / n for j in range(F.shape[1])])
    return np.column_stack([F, ranks])


# Node labels of one query: share of the best 1% of the supports holding each asset, plus 1 in the optimum
def node_labels(vals, sup, n):
    """vals (m,) objective of every support sup (m, K) of n assets; returns (y (n,), row of the optimum).

    y_i = f_i + o_i: f_i the share of the ceil(AMORT_TOP_SHARE m) lowest-valued
    supports that hold asset i, o_i = 1 if i is in the optimal support."""
    k = ceil(cfg.AMORT_TOP_SHARE * len(vals))
    top = np.argpartition(vals, k - 1)[:k]
    f = np.bincount(sup[top].ravel().astype(np.int64), minlength=n) / k
    best = int(np.argmin(vals))
    o = np.zeros(n)
    o[sup[best]] = 1.0
    return f + o, best


# ---------------------------------------------------------------- models
def fit_model(Fs, ys):
    """LightGBM lambdarank with exp10's fixed parameters, one query per universe
    and step, relevance = quintile of the label inside the query.

    Fs: (N, 18) node features per query; ys: the node labels (N,) per query."""
    X, y = np.vstack(Fs), np.concatenate(ys)
    sizes = np.array([len(v) for v in ys])
    ds = lgb.Dataset(X, label=EXP10.quintiles(y, sizes), group=sizes, feature_name=FEATS)
    return lgb.train(cfg.LGBM_PARAMS, ds, num_boost_round=cfg.LGBM_ROUNDS)


def best_single(Fs, ys):
    """The input with the largest mean within-query Spearman (absolute) with the
    label over the training queries, and its sign (first in list order on ties).

    Returns (column index in FEATS, sign +-1, mean Spearman)."""
    sp = np.array([[spearmanr(F[:, j], y).statistic for j in range(F.shape[1])] for F, y in zip(Fs, ys)])
    m = np.nanmean(sp, axis=0)
    # Rounded to 12 decimals so that equal means are a tie, broken by list order
    j = int(np.nanargmax(np.round(np.abs(m), 12)))
    return j, float(np.sign(m[j])), float(m[j])


def orderings(obj, F, model, single):
    """Asset orderings of the pre-selection methods (best first).

    F: (N, 18) node features; model: the objective's LightGBM; single: best_single's
    output. Returns method -> (N,) asset indices; "classical" only for gmv and spread."""
    out = {"learned": np.argsort(-model.predict(F), kind="stable"),
           "single": np.argsort(-single[1] * F[:, single[0]], kind="stable"),
           "corr": np.argsort(-F[:, FEATS.index("corr_max")], kind="stable")}
    if obj in CLASSICAL:
        out["classical"] = np.argsort(-F[:, FEATS.index(CLASSICAL[obj])], kind="stable")
    return out


def preselect(obj, c, order):
    """Keep the first AMORT_KEEP assets of the ordering and search C(AMORT_KEEP, K) exactly.

    Returns (best support (K,) in the universe's indices, its objective value)."""
    keep = np.sort(order[:cfg.AMORT_KEEP]).astype(np.int16)
    # Positions in keep mapped back to the universe's asset indices (rows stay sorted)
    sup = keep[subsets(len(keep))]
    vals = enumerate_all(obj, c, sup)
    i = int(np.argmin(vals))
    return sup[i].astype(np.int64), float(vals[i])


# ---------------------------------------------------------------- search on the whole universe
def greedy(obj, c):
    """exp24's forward selection with the objective in place of nu.

    Returns the K-support (K,) reached by adding, K times, the asset that gives
    the lowest objective together with the assets already chosen."""
    sup = []
    for _ in range(K):
        cand = np.array([sorted(sup + [j]) for j in range(c["n"]) if j not in sup], dtype=np.int16)
        v = evaluate(obj, c, cand)
        v = np.where(np.isfinite(v), v, np.inf)
        b = int(np.argmin(v))
        sup = list(cand[b])
    return np.array(sup, dtype=np.int64)


def energy_fn(obj, c):
    """SA's energy of one support: log v for gmv, log lambda_min for spread
    (scale-free, so exp24's temperatures apply), nu as in exp24.

    Returns e(s): s a sorted K-support (int64), e(s) a float, +inf where the
    support is not admissible (v or lambda_min not positive, nu_weights raising)."""
    if obj == "gmv":
        Sig, one = c["Sig"], np.ones(K)

        def e(s):
            """log v(S) of one support."""
            v = 1.0 / np.linalg.solve(Sig[np.ix_(s, s)], one).sum()
            return np.log(v) if v > 0 else np.inf
    elif obj == "spread":
        G = c["G"]

        def e(s):
            """log lambda_min of Gamma_0 on one support."""
            lam = np.linalg.eigvalsh(G[np.ix_(s, s)])[0]
            return np.log(lam) if lam > 0 else np.inf
    else:
        A, G = c["A"], c["G"]
        M = predictability_matrix(A, G)

        def e(s):
            """nu of one support (selection.nu_weights with the precomputed numerator M)."""
            try:
                return nu_weights(A, G, list(s), M=M)[0]
            except Exception:
                return np.inf
    return e


def anneal(energy, start, n, moves, rng):
    """exp24's annealing: swap one asset in and one out, Metropolis, geometric
    temperature FINAL_SA_T0 -> FINAL_SA_T1 over `moves`; the best support visited.

    energy: energy_fn's e; start: K-support; n: assets in the universe; rng: the
    run's own stream (proposals and acceptances). Returns the best support (K,)."""
    # Temperature of each move: T0 (T1 / T0)^(i / (moves - 1)), i = 0 .. moves - 1
    T = cfg.FINAL_SA_T0 * (cfg.FINAL_SA_T1 / cfg.FINAL_SA_T0) ** (np.arange(moves) / max(moves - 1, 1))
    cur = np.sort(np.asarray(start, dtype=np.int64))
    e_cur = energy(cur)
    best, e_best = cur.copy(), e_cur
    every = np.arange(n)
    with np.errstate(over="ignore", invalid="ignore"):
        for temp in T:
            # One random position of the support takes a random asset outside it
            prop = cur.copy()
            prop[rng.integers(len(prop))] = rng.choice(np.setdiff1d(every, cur))
            prop.sort()
            e = energy(prop)
            # Metropolis: always downhill, uphill with probability exp(-(e - e_cur) / temp)
            if e < e_cur or rng.random() < np.exp(-(e - e_cur) / temp):
                cur, e_cur = prop, e
                if e < e_best:
                    best, e_best = prop.copy(), e
    return best


def sa_moves(obj, n):
    """(moves in 9 s, moves in 60 s) of SA for objective obj at N = n, from AMORT_SA_MOVES."""
    moves = cfg.AMORT_SA_MOVES.get((obj, n))
    if moves is None:
        raise SystemExit(f"AMORT_SA_MOVES has no entry for ({obj!r}, {n}): run --trial and fill config first")
    return moves


# ---------------------------------------------------------------- measures
def oos_measure(obj, c, sup, w):
    """Out of sample, weights frozen: realised variance of the portfolio's daily
    log returns (gmv), of the spread's daily changes (spread), phi2 of the spread (nu).

    Only the T_OUT days from the decision day enter; for gmv and spread the last
    in-sample close is the level the first daily change starts from (T_OUT changes)."""
    # The spread w's_t on the last estimation day and the T_OUT verification days
    P = np.vstack([c["S_in"][-1:], c["S_out"]])[:, sup] @ w
    if obj == "gmv":
        return float(np.var(np.diff(np.vstack([c["S_in"][-1:], c["S_out"]]), axis=0)[:, sup] @ w, ddof=1))
    if obj == "spread":
        return float(np.var(np.diff(P), ddof=1))
    return float(phi2(c["S_out"][:, sup] @ w))


def weights_of(obj, c, sup):
    """In-sample weights (K,) of one support under the objective."""
    return evaluate(obj, c, np.asarray(sup, dtype=np.int16)[None], weights=True)[1][0]


def value_of(obj, c, sup):
    """In-sample objective of one support, +inf where not finite."""
    v = evaluate(obj, c, np.asarray(sup, dtype=np.int16)[None])[0]
    return float(v) if np.isfinite(v) else np.inf


def random_supports(n, m, rng):
    """m distinct random K-subsets of n assets (sorted rows)."""
    seen, out = set(), []
    while len(out) < m:
        s = tuple(sorted(rng.choice(n, K, replace=False).tolist()))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return np.array(out, dtype=np.int16)


# A tie (same support, or the same value within AMORT_TIE) is half a win
def beats(f_a, f_b, sup_a, sup_b):
    """1 if method a reaches a lower objective than b, 0 if higher, 0.5 on a tie."""
    if set(sup_a) == set(sup_b) or abs(f_a - f_b) <= cfg.AMORT_TIE:
        return 0.5
    return float(f_a < f_b)


# ---------------------------------------------------------------- checks
def direct_check(c, rng, objs=("gmv", "spread")):
    """Vectorised gmv and spread against a direct computation, support by
    support (inverse and eigenvalues of each K x K block): largest relative gap.

    Returns objective -> largest |vectorised - direct| / |direct| over AMORT_CHECK_N supports."""
    sup = random_supports(c["n"], cfg.AMORT_CHECK_N, rng)
    gap = {}
    for obj in objs:
        v = evaluate(obj, c, sup)
        if obj == "gmv":
            d = np.array([1.0 / np.linalg.inv(c["Sig"][np.ix_(s, s)]).sum() for s in sup.astype(np.int64)])
        else:
            d = np.array([np.linalg.eigvalsh(c["G"][np.ix_(s, s)])[0] for s in sup.astype(np.int64)])
        gap[obj] = float(np.max(np.abs(v - d) / np.abs(d)))
    return gap


def self_test(seed=0):
    """On a small simulated universe (N = 12, every support known): the
    vectorised objectives against the direct computation, SA reaching the exact
    optimum, a pre-selection of all the assets giving it back, eg_blocked equal
    to src.graph.eg_tstats.

    Returns check name -> bool (all must be True)."""
    rng = np.random.default_rng(seed)
    n = 12
    X = np.cumsum(rng.normal(0, 0.01, (cfg.T_IN + cfg.T_OUT, n)), axis=0)
    X[:, 1] = X[:, 0] + rng.normal(0, 0.002, len(X))            # a pair with a small spread
    c = context(X, np.arange(n), 1)
    out = {}
    gaps = direct_check(c, rng)
    out["direct_ok"] = all(g <= 1e-12 for g in gaps.values())
    sub = subsets(n)
    for obj in OBJECTIVES:
        vals = enumerate_all(obj, c, sub)
        exact = sub[int(np.argmin(vals))].astype(np.int64)
        sa = anneal(energy_fn(obj, c), greedy(obj, c), n, 20_000, rng)
        # n < AMORT_KEEP: the pre-selection keeps every asset, whatever the order
        allkeep = preselect(obj, c, np.arange(n)[::-1])[0]
        out[f"sa_{obj}_ok"] = bool(np.array_equal(np.sort(sa), exact))
        out[f"keep_all_{obj}_ok"] = bool(np.array_equal(allkeep, exact))
    t1, t2 = eg_tstats(c["S_in"]), eg_blocked(c["S_in"], block=5)
    out["eg_ok"] = bool(np.allclose(t1, t2, rtol=0, atol=1e-12, equal_nan=True))
    return out


# ---------------------------------------------------------------- the pieces of the run
def universes(prices):
    """Training universes: exp04's (the first WF_UNIVERSES draws of WF_SEED, in
    their column order) and new ones from AMORT_SEED, as column indices."""
    names = list(prices.columns)
    # exp04's draws replayed from WF_SEED; then the new universes from their own AMORT_SEED stream
    rng = np.random.default_rng(cfg.WF_SEED)
    unis = [np.array([names.index(x) for x in rng.choice(prices.columns, cfg.N_ASSETS, replace=False)])
            for _ in range(cfg.WF_UNIVERSES)]
    rng = np.random.default_rng((cfg.AMORT_SEED, NEW_UNIVERSES))
    unis += [rng.choice(len(names), cfg.N_ASSETS, replace=False) for _ in range(cfg.AMORT_TRAIN_UNIVERSES - len(unis))]
    return unis


def training(X, unis, steps, log=print):
    """Labels of every training query and objective by exact enumeration; nu
    checked against exp04 on its universes. Returns features, labels, records.

    Fs: (N_ASSETS, 18) node features per query (universe, step); ys: objective ->
    node labels per query, same order; records: the optimum of every query and
    objective; gap04: the largest |nu - exp04's nu| on exp04's universes."""
    wf = pd.read_csv(cfg.RESULTS / "exp04_walkforward.csv")
    wf = wf[wf.basket == "best"].set_index(["universe", "step"])
    Fs, ys, recs, gap04 = [], {o: [] for o in OBJECTIVES}, [], 0.0
    sub = subsets(cfg.N_ASSETS)
    t0 = time.perf_counter()
    for u, cols in enumerate(unis):
        for s in steps:
            c = context(X, cols, s)
            Fs.append(node_features(c))
            for obj in OBJECTIVES:
                vals = enumerate_all(obj, c, sub)
                y, b = node_labels(vals, sub, c["n"])
                ys[obj].append(y)
                recs.append(dict(part="train", universe=u + 1, step=s, objective=obj, best=" ".join(map(str, sub[b])),
                                 value=vals[b]))
                # exp04's universes: the minimum-nu support and its nu must be exp04's
                if obj == "nu" and u < cfg.WF_UNIVERSES:
                    r = wf.loc[(u + 1, s)]
                    if r.assets != " ".join(map(str, sub[b])):
                        raise SystemExit(f"nu check: universe {u + 1} step {s}: {sub[b]} vs exp04's {r.assets}")
                    gap04 = max(gap04, abs(vals[b] - r.nu))
        log(f"  training universe {u + 1}/{len(unis)} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    return Fs, ys, pd.DataFrame(recs), gap04


def run_methods(obj, c, F, models, singles, rng_rand, rng_sa, n_moves, search=True):
    """Every pre-selection and search method on one window and objective:
    support, objective value, times, the asset orderings for the recalls.

    rng_rand draws the AMORT_RANDOM_SEEDS random orderings, rng_sa drives both SA
    runs; n_moves = (moves of sa9, moves of sa60). Both SA runs start from greedy,
    so their time includes greedy's. search=False skips greedy and SA. Returns
    (method -> dict support, value, time_search; orderings; random pre-selections)."""
    out, orders = {}, {}
    t = time.perf_counter()
    scores = models[obj].predict(F)
    t_pred = time.perf_counter() - t
    orders = orderings(obj, F, models[obj], singles[obj])
    for name, order in orders.items():
        t = time.perf_counter()
        sup, val = preselect(obj, c, order)
        out[name] = dict(support=sup, value=val, time_search=time.perf_counter() - t)
    out["learned"]["time_predict"] = t_pred
    # Random pre-selections: a random permutation of the assets per seed, then the same exact search
    rand = []
    for k in range(cfg.AMORT_RANDOM_SEEDS):
        order = rng_rand.permutation(c["n"])
        t = time.perf_counter()
        sup, val = preselect(obj, c, order)
        rand.append(dict(order=order, support=sup, value=val, time_search=time.perf_counter() - t))
    if search:
        t = time.perf_counter()
        g = greedy(obj, c)
        t_g = time.perf_counter() - t
        out["greedy"] = dict(support=g, value=value_of(obj, c, g), time_search=t_g)
        en = energy_fn(obj, c)
        for name, m in zip(("sa9", "sa60"), n_moves):
            t = time.perf_counter()
            sup = anneal(en, g, c["n"], m, rng_sa)
            out[name] = dict(support=np.sort(sup), value=value_of(obj, c, sup), time_search=t_g + time.perf_counter() - t,
                             moves=m)
    return out, orders, rand


def summary_rows(test, obj, rows):
    """Per method: recalls, median regret and rank, wins against SA, time,
    median out-of-sample measure over the windows of a test.

    Recalls and beats are shares (means over the rows: windows, and seeds for
    random); regret, rank, time (s) and oos are medians."""
    R = pd.DataFrame(rows)
    out = []
    for m, g in R.groupby("method", sort=False):
        out.append(dict(part="summary", test=test, objective=obj, method=m, windows=g.window.nunique(),
                        recall30=g.recall30.mean() if "recall30" in g else np.nan,
                        recall15=g.recall15.mean() if "recall15" in g else np.nan,
                        regret=g.regret.median(), rank=g["rank"].median() if "rank" in g else np.nan,
                        beats_sa9=g.beats_sa9.mean(), beats_sa60=g.beats_sa60.mean(),
                        time=g.time.median(), oos=g.oos.median(), oos_random=g.oos_random.median()))
    return out


def window_rows(test, obj, w, c, res, rand, orders, opt, f_ref, med, vals_all, oos_rand, t_feat):
    """One row per method for one window and objective (random: one row per seed).

    f_ref is the reference objective f*: the exact optimum in test A, the best
    known in test B; med is f_med, the median objective over every support (A)
    or over AMORT_B_RANDOM random supports (B). Normalised regret
    (f - f*) / (f_med - f*): 0 at f*, 1 at the median. opt (test A only) is the
    optimal support, for the recalls; vals_all (test A only) every support's
    value, for the rank; oos_rand the median out-of-sample measure of the
    random supports; t_feat the time of the node features (s)."""
    rows = []
    sa9, sa60 = res.get("sa9"), res.get("sa60")
    entries = [(m, r, orders.get(m)) for m, r in res.items()]
    entries += [(f"random_{k + 1}", r, r["order"]) for k, r in enumerate(rand)]
    for name, r, order in entries:
        sup, f = r["support"], r["value"]
        row = dict(part=f"{test}_method", test=test, objective=obj, window=w, step=c["s"], n=c["n"],
                   method="random" if name.startswith("random") else name, seed=name if name.startswith("random") else "",
                   support=" ".join(map(str, sup)), value=f, regret=(f - f_ref) / (med - f_ref),
                   oos=oos_measure(obj, c, sup, weights_of(obj, c, sup)), oos_random=oos_rand)
        # Rank among all supports: 1 + the number with a strictly lower value (1 = the optimum)
        if vals_all is not None:
            row["rank"] = int(np.sum(vals_all < f)) + 1
        # Recall@k: the optimum's K assets all among the first k of the method's ordering
        if order is not None:
            row["recall30"] = float(set(opt) <= set(order[:cfg.AMORT_KEEP].tolist())) if opt is not None else np.nan
            row["recall15"] = float(set(opt) <= set(order[:15].tolist())) if opt is not None else np.nan
        if sa9 is not None:
            row["beats_sa9"] = beats(f, sa9["value"], sup, sa9["support"])
            row["beats_sa60"] = beats(f, sa60["value"], sup, sa60["support"])
        # Time: the learned method pays features, model scoring and enumeration; the other pre-selections
        # features and enumeration; the searches their own time
        extra = t_feat + r.get("time_predict", 0.0) if name in PRESEL else 0.0
        row["time"] = r["time_search"] + extra
        rows.append(row)
    return rows


# ---------------------------------------------------------------- trial
def trial(prices):
    """Time features, enumeration and SA at N = 30, 60 and 345 on the first test step; print
    the SA moves per second, the AMORT_SA_MOVES line for config and the estimated minutes."""
    X, n_all = prices.values, prices.shape[1]
    est = {}
    rng = np.random.default_rng(0)
    for n in (cfg.N_ASSETS, cfg.AMORT_A_N, n_all):
        cols = np.sort(rng.choice(n_all, n, replace=False))
        c = context(X, cols, cfg.AMORT_TEST_STEPS[0])
        t = time.perf_counter()
        node_features(c)
        est[("features", n)] = time.perf_counter() - t
        for obj in OBJECTIVES:
            if obj == "nu" and n > cfg.AMORT_A_N:
                continue
            # Enumeration: the whole C(n, K) at N_ASSETS, one block (scaled) at N = 60; C(30, K) at N = 345
            sub = subsets(cfg.N_ASSETS) if n != cfg.AMORT_A_N else subsets(n)[:cfg.CARD_BLOCK]
            if n == n_all:
                sub = np.sort(rng.choice(n, cfg.AMORT_KEEP, replace=False)).astype(np.int16)[subsets(cfg.AMORT_KEEP)]
            t = time.perf_counter()
            enumerate_all(obj, c, sub)
            dt = time.perf_counter() - t
            est[("enum", obj, n)] = dt * (comb(n, K) / len(sub) if n == cfg.AMORT_A_N else 1)
            # SA: moves per second from a fixed number of moves after the greedy start
            g = greedy(obj, c)
            m = 3000 if obj == "nu" else 20_000
            t = time.perf_counter()
            anneal(energy_fn(obj, c), g, n, m, np.random.default_rng(1))
            rate = m / (time.perf_counter() - t)
            est[("sa_rate", obj, n)] = rate
    print("\ntimes (s): " + "; ".join(f"{k}: {v:.2f}" for k, v in est.items() if k[0] != "sa_rate"))
    moves = {(k[1], k[2]): tuple(int(round(s * v)) for s in cfg.AMORT_SA_SECONDS)
             for k, v in est.items() if k[0] == "sa_rate"}
    print("SA moves per second: " + "; ".join(f"{k[1]} N={k[2]} {v:,.0f}" for k, v in est.items() if k[0] == "sa_rate"))
    print("AMORT_SA_MOVES = {" + ", ".join(f"({o!r}, {n}): ({a}, {b})" for (o, n), (a, b) in moves.items()) + "}")
    # Estimates in seconds: training (features + enumeration per query), test A (enumeration at N = 60,
    # pre-selections at C(30, K), SA budgets), test B (pre-selections, SA budgets and the long SA)
    n30, n60 = cfg.N_ASSETS, cfg.AMORT_A_N
    train = (cfg.AMORT_TRAIN_UNIVERSES * (cfg.AMORT_TRAIN_STEPS[1] - cfg.AMORT_TRAIN_STEPS[0] + 1)
             * (est[("features", n30)] + sum(est[("enum", o, n30)] for o in OBJECTIVES)))
    sa_total = sum(cfg.AMORT_SA_SECONDS)
    a = cfg.AMORT_A_WINDOWS * (est[("features", n60)] + sum(est[("enum", o, n60)] for o in OBJECTIVES)
                               + sum((len(PRESEL) + cfg.AMORT_RANDOM_SEEDS) * est[("enum", o, n30)] + sa_total
                                     for o in OBJECTIVES))
    nb = cfg.AMORT_TEST_STEPS[1] - cfg.AMORT_TEST_STEPS[0] + 1
    b = nb * (est[("features", n_all)] + sum((len(PRESEL) + cfg.AMORT_RANDOM_SEEDS) * est[("enum", o, n_all)]
                                             + sa_total + cfg.AMORT_SA_LONG_RESTARTS * cfg.AMORT_SA_SECONDS[1]
                                             for o in ("gmv", "spread")))
    print(f"estimate (min): training {train / 60:.0f}, test A {a / 60:.0f}, test B {b / 60:.0f}, "
          f"total {(train + a + b) / 60:.0f} per run (plus LightGBM fits and the checks)")


# ---------------------------------------------------------------- the whole experiment
def main():
    """self_test, training, test A, test B, then report() (CSV and amort_* macros)."""
    t0 = time.perf_counter()
    numbers = Numbers()
    st = self_test()
    print("self_test: " + ", ".join(f"{k} {v}" for k, v in st.items()))
    assert all(st.values()), st
    prices = load_prices()
    X, n_all = prices.values, prices.shape[1]
    # exp04's steps: decision day t = T_IN + (s - 1) T_OUT (tstep); training 1-20, test 22-41 (21 a buffer)
    steps_train = list(range(cfg.AMORT_TRAIN_STEPS[0], cfg.AMORT_TRAIN_STEPS[1] + 1))
    steps_test = list(range(cfg.AMORT_TEST_STEPS[0], cfg.AMORT_TEST_STEPS[1] + 1))
    for obj in OBJECTIVES:                                  # every SA budget must be in config before the run
        sa_moves(obj, cfg.AMORT_A_N)
        if obj != "nu":
            sa_moves(obj, n_all)

    # ---- training: exact labels at N = 30, one model and one single feature per objective
    print(f"=================== training: {cfg.AMORT_TRAIN_UNIVERSES} universes x steps {steps_train[0]}-"
          f"{steps_train[-1]}, every support enumerated", flush=True)
    unis = universes(prices)
    Fs, ys, T, gap04 = training(X, unis, steps_train)
    print(f"  nu check against exp04 (its {cfg.WF_UNIVERSES} universes, {len(steps_train)} steps): same support at "
          f"every query, largest nu gap {gap04:.1e}")
    assert gap04 < 1e-9
    models, singles = {}, {}
    for obj in OBJECTIVES:
        models[obj] = fit_model(Fs, ys[obj])
        singles[obj] = best_single(Fs, ys[obj])
        gain = pd.Series(models[obj].feature_importance("gain"), index=FEATS)
        print(f"  {obj}: single feature {FEATS[singles[obj][0]]} (sign {singles[obj][1]:+.0f}, mean Spearman "
              f"{singles[obj][2]:+.3f}); LightGBM gain, top 4: "
              + ", ".join(f"{k} {100 * v / gain.sum():.0f}%" for k, v in gain.sort_values(ascending=False).head(4).items()))
        numbers.set(f"amort_{obj}_single_name", FEATS[singles[obj][0]].replace("_", r"\_"))
    # Checks: direct computation, and at N = 30 every pre-selection keeps the universe and gives back the optimum
    c = context(X, unis[0], steps_train[0])
    gaps = direct_check(c, np.random.default_rng((cfg.AMORT_SEED, 99)))
    same30 = True
    for s in steps_train[:3]:
        c = context(X, unis[0], s)
        F = node_features(c)
        for obj in OBJECTIVES:
            exact = T[(T.universe == 1) & (T.step == s) & (T.objective == obj)].best.iloc[0]
            for name, order in orderings(obj, F, models[obj], singles[obj]).items():
                same30 &= " ".join(map(str, preselect(obj, c, order)[0])) == exact
    print(f"  direct computation, largest relative gap: gmv {gaps['gmv']:.1e}, spread {gaps['spread']:.1e}; at "
          f"N = {cfg.N_ASSETS} every pre-selection gives back the exact optimum: {same30}")
    assert max(gaps.values()) <= 1e-12 and same30
    print(f"  ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    # ---- test A: N = 60, every support enumerated
    print(f"\n=================== test A: {cfg.AMORT_A_WINDOWS} windows, N = {cfg.AMORT_A_N}", flush=True)
    # The steps (without replacement among the test steps) and a 60-asset universe for each, from one stream
    rngA = np.random.default_rng((cfg.AMORT_SEED, TEST_A_DRAW))
    stepsA = rngA.choice(steps_test, cfg.AMORT_A_WINDOWS, replace=False)
    unisA = [np.sort(rngA.choice(n_all, cfg.AMORT_A_N, replace=False)) for _ in range(cfg.AMORT_A_WINDOWS)]
    subA = subsets(cfg.AMORT_A_N)
    rows_A, spear = [], []
    for w, (s, cols) in enumerate(zip(stepsA, unisA), start=1):
        t1 = time.perf_counter()
        c = context(X, cols, int(s))
        t = time.perf_counter()
        F = node_features(c)
        t_feat = time.perf_counter() - t
        # Streams keyed (AMORT_SEED, code, test 1 = A / 2 = B, window[, objective]); the random supports and
        # the random orderings are the same for every objective of the window
        rnd = random_supports(c["n"], cfg.AMORT_OOS_RANDOM, np.random.default_rng((cfg.AMORT_SEED, RANDOM_SUPPORTS, 1, w)))
        for obj in OBJECTIVES:
            t = time.perf_counter()
            vals = enumerate_all(obj, c, subA)
            t_exact = time.perf_counter() - t
            # f* = the exact optimum over all C(60, K) supports, f_med = their median (finite values)
            b = int(np.argmin(vals))
            opt, f_ex = subA[b].astype(np.int64), float(vals[b])
            med = float(np.median(vals[np.isfinite(vals)]))
            res, orders, rand = run_methods(obj, c, F, models, singles,
                                            np.random.default_rng((cfg.AMORT_SEED, RANDOM_PRESEL, 1, w)),
                                            np.random.default_rng((cfg.AMORT_SEED, SA_STREAM, 1, w, OBJECTIVES.index(obj))),
                                            sa_moves(obj, c["n"]))
            oos_r = [oos_measure(obj, c, r.astype(np.int64), weights_of(obj, c, r)) for r in rnd]
            rows = window_rows("A", obj, w, c, res, rand, orders, opt, f_ex, med, vals, float(np.median(oos_r)), t_feat)
            # The exact optimum as one more method row (time: the full enumeration)
            rows.append(dict(part="A_method", test="A", objective=obj, window=w, step=int(s), n=c["n"], method="exact",
                             support=" ".join(map(str, opt)), value=f_ex, regret=0.0, rank=1, time=t_exact,
                             oos=oos_measure(obj, c, opt, weights_of(obj, c, opt)), oos_random=float(np.median(oos_r)),
                             beats_sa9=np.nan, beats_sa60=np.nan))
            rows_A += rows
            # Prediction 4: in-sample objective vs out-of-sample measure over the random supports and the optimum
            f_in = np.concatenate([evaluate(obj, c, rnd), [f_ex]])
            o_out = np.array(oos_r + [rows[-1]["oos"]])
            spear.append(dict(part="spearman", test="A", objective=obj, window=w,
                              rho=spearmanr(f_in, o_out, nan_policy="omit").statistic))
        print(f"  window {w}/{cfg.AMORT_A_WINDOWS} (step {s}): {(time.perf_counter() - t1) / 60:.1f} min", flush=True)

    # ---- test B: N = 345, gmv and spread
    print(f"\n=================== test B: steps {steps_test[0]}-{steps_test[-1]}, N = {n_all}", flush=True)
    cols_all = np.arange(n_all)
    rows_B, gapsB = [], {}
    for w, s in enumerate(steps_test, start=1):
        t1 = time.perf_counter()
        c = context(X, cols_all, s)
        if w == 1:
            gapsB = direct_check(c, np.random.default_rng((cfg.AMORT_SEED, 98)))
        t = time.perf_counter()
        F = node_features(c)
        t_feat = time.perf_counter() - t
        # AMORT_B_RANDOM random supports for f_med; the first AMORT_OOS_RANDOM of them for the out-of-sample reference
        rnd_all = random_supports(n_all, cfg.AMORT_B_RANDOM, np.random.default_rng((cfg.AMORT_SEED, RANDOM_SUPPORTS, 2, w)))
        rnd = rnd_all[:cfg.AMORT_OOS_RANDOM]
        for k, obj in enumerate(("gmv", "spread")):
            res, orders, rand = run_methods(obj, c, F, models, singles,
                                            np.random.default_rng((cfg.AMORT_SEED, RANDOM_PRESEL, 2, w)),
                                            np.random.default_rng((cfg.AMORT_SEED, SA_STREAM, 2, w, k)),
                                            sa_moves(obj, n_all))
            # Best known: every method and a long SA, restarts from greedy and from two random supports
            rng_l = np.random.default_rng((cfg.AMORT_SEED, LONG_SA, w, k))
            en = energy_fn(obj, c)
            starts = [res["greedy"]["support"]] + [np.sort(rng_l.choice(n_all, K, replace=False))
                                                   for _ in range(cfg.AMORT_SA_LONG_RESTARTS - 1)]
            t = time.perf_counter()
            longs = [anneal(en, st0, n_all, sa_moves(obj, n_all)[1], rng_l) for st0 in starts]
            t_long = time.perf_counter() - t
            # f* = the lowest value among every method, the random pre-selections and the long SA runs
            cands = [r["support"] for r in res.values()] + [r["support"] for r in rand] + [np.sort(l) for l in longs]
            cvals = [value_of(obj, c, sp) for sp in cands]
            i = int(np.argmin(cvals))
            best_sup, f_best = np.sort(cands[i]), cvals[i]
            vals_r = evaluate(obj, c, rnd_all)
            med = float(np.median(vals_r[np.isfinite(vals_r)]))
            oos_r = [oos_measure(obj, c, r.astype(np.int64), weights_of(obj, c, r)) for r in rnd]
            rows = window_rows("B", obj, w, c, res, rand, orders, None, f_best, med, None, float(np.median(oos_r)), t_feat)
            long_val = min(value_of(obj, c, l) for l in longs)
            # The best known as one more row; best_from = "long_sa" if one of the long runs found it
            rows.append(dict(part="B_method", test="B", objective=obj, window=w, step=s, n=n_all, method="best",
                             support=" ".join(map(str, best_sup)), value=f_best, regret=0.0, time=t_long,
                             long_sa_value=long_val, best_from=("long_sa" if i >= len(cands) - len(longs) else "method"),
                             oos=oos_measure(obj, c, best_sup, weights_of(obj, c, best_sup)),
                             oos_random=float(np.median(oos_r)), beats_sa9=np.nan, beats_sa60=np.nan))
            rows_B += rows
            # Prediction 4: as in test A, with the best known in place of the optimum
            f_in = np.concatenate([vals_r[:cfg.AMORT_OOS_RANDOM], [f_best]])
            o_out = np.array(oos_r + [rows[-1]["oos"]])
            spear.append(dict(part="spearman", test="B", objective=obj, window=w,
                              rho=spearmanr(f_in, o_out, nan_policy="omit").statistic))
        print(f"  window {w}/{len(steps_test)} (step {s}): {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
    print(f"  direct computation at N = {n_all}, largest relative gap: gmv {gapsB['gmv']:.1e}, spread {gapsB['spread']:.1e}")
    assert max(gapsB.values()) <= 1e-12

    report(T, rows_A, rows_B, spear, numbers, t0)


def report(T, rows_A, rows_B, spear, numbers, t0):
    """Summary tables, the preregistered stopping rule and prediction 4; write
    results/exp30_amortisation.csv and the amort_* macros. T: training records."""
    A, B, Sp = pd.DataFrame(rows_A), pd.DataFrame(rows_B), pd.DataFrame(spear)
    summ = []
    for test, D in (("A", A), ("B", B)):
        for obj in D.objective.unique():
            g = D[D.objective == obj]
            summ += summary_rows(test, obj, g.to_dict("records"))
    S = pd.DataFrame(summ)
    cols = ["method", "windows", "recall30", "recall15", "regret", "rank", "beats_sa9", "beats_sa60", "time", "oos",
            "oos_random"]
    for (test, obj), g in S.groupby(["test", "objective"], sort=False):
        print(f"\n({test}) {obj}: recall = share of windows whose exact optimum is among the first 30 / 15 assets "
              f"(random: over seeds and windows); regret and rank: medians over windows; beats = share of windows "
              f"below SA (ties 0.5); time: median s; oos: median out-of-sample measure (random: median of "
              f"{cfg.AMORT_OOS_RANDOM} supports)")
        print(g[cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    # Stopping rule, per objective
    stop = []
    for obj in OBJECTIVES:
        a = S[(S.test == "A") & (S.objective == obj)].set_index("method")
        ra = a.loc["learned", "recall30"]
        # nu (no test B): (a) recall@30 >= 30% at N = 60, (b) beats SA 9 s in >= 55% of test A's windows,
        # (c) median regret not above greedy's; gmv and spread: (b) on test B, (c) against the better of
        # classical and corr in both tests
        if obj == "nu":
            pb = a.loc["learned", "beats_sa9"]
            pc = a.loc["learned", "regret"] <= a.loc["greedy", "regret"]
            cond = dict(a=ra >= 0.30, b=pb >= 0.55, c=bool(pc))
            detail = (f"recall@30 {ra:.0%}; beats SA 9 s at N = {cfg.AMORT_A_N} {pb:.0%}; regret {a.loc['learned', 'regret']:.3g} "
                      f"vs greedy {a.loc['greedy', 'regret']:.3g}")
        else:
            b = S[(S.test == "B") & (S.objective == obj)].set_index("method")
            pb = b.loc["learned", "beats_sa9"]
            ca = min(a.loc["classical", "regret"], a.loc["corr", "regret"])
            cb = min(b.loc["classical", "regret"], b.loc["corr", "regret"])
            cond = dict(a=ra >= 0.30, b=pb >= 0.55,
                        c=bool(a.loc["learned", "regret"] <= ca and b.loc["learned", "regret"] <= cb))
            detail = (f"recall@30 {ra:.0%}; beats SA 9 s at N = 345 {pb:.0%}; regret A {a.loc['learned', 'regret']:.3g} "
                      f"vs classical {ca:.3g}, B {b.loc['learned', 'regret']:.3g} vs {cb:.3g}")
        stop.append(dict(part="stop", objective=obj, **{f"cond_{k}": v for k, v in cond.items()},
                         passes=all(cond.values()), detail=detail))
        print(f"\nstopping rule, {obj}: (a) {cond['a']}, (b) {cond['b']}, (c) {cond['c']} -> "
              f"{'continue' if all(cond.values()) else 'stop'}  [{detail}]")
        key = f"amort_stop_{obj}"
        numbers.set(f"{key}_a", "yes" if cond["a"] else "no").set(f"{key}_b", "yes" if cond["b"] else "no")
        numbers.set(f"{key}_c", "yes" if cond["c"] else "no").set(f"{key}_pass", "yes" if all(cond.values()) else "no")
    # Prediction 4: sign test on the per-window Spearman of in-sample objective and out-of-sample measure
    for (test, obj), g in Sp.groupby(["test", "objective"], sort=False):
        share, p = sign_test(g.rho)
        print(f"  prediction 4, ({test}) {obj}: Spearman in-sample objective vs out-of-sample measure, median "
              f"{g.rho.median():+.3f}, positive in {100 * share:.0f}% of {len(g)} windows, sign test p = {p:.4f}")
        key = f"amort_{test.lower()}_{obj}_spearman"
        numbers.set(f"{key}", g.rho.median(), 3).set(f"{key}_positive", 100 * share, 0).set(f"{key}_p", p_value(p))
    # Macros of the summary tables
    tags = {"learned": "learned", "single": "single", "classical": "classical", "corr": "corr", "random": "random",
            "greedy": "greedy", "sa9": "sanine", "sa60": "sasixty", "exact": "exact", "best": "best"}
    for r in S.itertuples():
        key = f"amort_{r.test.lower()}_{r.objective}_{tags[r.method]}"
        for k, d in (("recall30", 0), ("recall15", 0)):
            if np.isfinite(getattr(r, k)):
                numbers.set(f"{key}_{k.replace('30', 'thirty').replace('15', 'fifteen')}", 100 * getattr(r, k), d)
        numbers.set(f"{key}_regret", r.regret, 3).set(f"{key}_time", r.time, 1).set(f"{key}_oos", r.oos, 6)
        if np.isfinite(r.rank):
            numbers.set(f"{key}_rank", r.rank, 0)
        for k in ("beats_sa9", "beats_sa60"):
            if np.isfinite(getattr(r, k)):
                numbers.set(f"{key}_{k.replace('_', '').replace('sa9', 'sanine').replace('sa60', 'sasixty')}",
                            100 * getattr(r, k), 0)
    out = pd.concat([T, A, B, Sp, S, pd.DataFrame(stop)], ignore_index=True)
    lead = ["part", "test", "objective", "method", "window", "step"]
    out = out[[c for c in lead if c in out] + [c for c in out.columns if c not in lead]]
    out.to_csv(cfg.RESULTS / "exp30_amortisation.csv", index=False)
    numbers.write()
    print("\nnumbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time the pieces and measure SA's moves per second; writes nothing")
    ap.add_argument("--self-test", action="store_true", help="run self_test only")
    a = ap.parse_args()
    if a.self_test:
        print(self_test())
    elif a.trial:
        print("self_test:", self_test())
        trial(load_prices())
    else:
        main()
