"""exp40, pilot: the surrogate for the sparse minimum-variance portfolio, at the same time.

Preregistered in results/exp40_preregistration.md. exp30's gmv objective (v(S) = 1 / (1' Sigma_S^-1 1), Sigma the
sample covariance of the 249 daily log returns of the window, the budget constraint only) on the 345 S&P 500
survivors, exp30's steps (training 1-20, test 22-41), K = 10 primary and K = 20 secondary. Every run has a budget in
seconds of wall clock (BUDGETS) that includes everything: features, scores, search. Methods:

    C1   pre-selection by |w| of the Ledoit-Wolf minimum-variance portfolio (exp30's classical), greedy + SA in it
    C2   truncation: the K largest |w| of that portfolio, re-optimised (its P-largest variant is C1)
    C3   pre-selection by the lowest volatility, greedy + SA in it
    C4   greedy forward selection on all N
    C5r  SA from a random support on all N        C5g  SA from the greedy on all N
    L1   pre-selection by exp30's LightGBM asset ranker (16 of its node features: the Engle-Granger pair left out)
    L2   the same with exp38b's GraphSAGE asset ranker

Stages (cache in results/exp40_cache/<tag>):
    --trial        the times on one training window and the estimate; writes a log only
    --smoke        every stage at a small size on training windows (tag smoke, output discarded)
    --references   the long SA of the best known (fixed moves, parallel) and the random medians [--tag, --steps]
    --train        labels, L1 and L2 (fitted on 1-16 for the tuning, refitted on 1-20), the tuning on 17-20
    --test         the timed runs on the test windows, and the runs at a fixed number of evaluations on 22-24
    --report       tables, the rule, realised volatility, macros (prefix Sparsegmv)
    --compare      the tag repro (steps 22-24) against main
"""
import os, sys, pathlib, time, argparse, pickle, hashlib, importlib.util, types
# One thread for every library before any of them loads: the seconds are the budget of this experiment
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
# As in exp38: on this machine torch fails to load once numpy's MKL has run, so it is imported first
import torch  # noqa: E402

from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import rankdata, spearmanr, wilcoxon
from sklearn.covariance import LedoitWolf

import config as cfg
from src import guided_search as gs
from src.data_io import load_prices
from src.reporting import Numbers, p_value


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """Import experiments/<name>.py as a module and return it."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP38B = _load("exp38b_robustness")          # the GraphSAGE asset ranker (ranker_class, fit_ranker, ranker_scores)
EXP38 = EXP38B.EXP38                         # ranker_labels, merge_tops, graph_batch, holm, wilcox
EXP30 = EXP38.EXP30                          # gmv_eval, node_features, the classical ordering, LightGBM parameters
EXP10 = EXP30.EXP10                          # quintiles: the relevance grades of exp30's lambdarank

# ---------------------------------------------------------------- parameters of exp40
SEED40 = cfg.SEED + 35                       # 108, the first free stream after exp39's SEED + 34
KS, K_MAIN = (10, 20), 10
BUDGETS, B_RULE = (0.1, 0.3, 1.0, 3.0), 1.0  # seconds of wall clock per run, everything included
TRAIN_STEPS = tuple(range(cfg.AMORT_TRAIN_STEPS[0], cfg.AMORT_TRAIN_STEPS[1] + 1))   # exp30's 1-20
FIT_STEPS, VAL_STEPS = TRAIN_STEPS[:-4], TRAIN_STEPS[-4:]                            # 1-16 models, 17-20 tuning
TEST_STEPS = tuple(range(cfg.AMORT_TEST_STEPS[0], cfg.AMORT_TEST_STEPS[1] + 1))      # 22-41
SEEDS_TEST, SEEDS_TUNE = 3, 3               # test: 5 in the plan, 3 by the rule of the times (trial 4.1 h > 4 h)
GRID_P, GRID_CHI0 = (30, 60, 120), (0.05, 0.3, 0.8)    # exp38's pre-selection sizes and Ben-Ameur targets
GNN_K = (10, 30)                             # exp38's k of the asset graph, chosen on validation (model level)
LONG_RESTARTS, LONG_SECONDS, LONG_CHI0 = 5, 60, 0.3
LONG_MOVES = {10: 1_342_000, 20: 1_591_000}  # moves of 60 s of SA on one thread with the top supports kept (--trial)
TOP_SUPPORTS, MEDIAN_RANDOM = 1000, 1000
EVAL_CHECK = 20_000                          # the fixed number of evaluations of the double run's check
REPRO_STEPS = (22, 23, 24)
METHODS = ("C1", "C2", "C3", "C4", "C5r", "C5g", "L1", "L2")
CLASSICAL, LEARNED, PRESEL = METHODS[:6], ("L1", "L2"), ("C1", "C3", "L1", "L2")
DETERMINISTIC = ("C2", "C4")                 # one run per window: no random draw
FEATS16 = [f for f in EXP30.FEATS if not f.startswith("eg_best")]   # exp30's node features but the Engle-Granger pair
I16 = np.array([EXP30.FEATS.index(f) for f in FEATS16])
WORKERS = EXP38.WORKERS
TAGS = {"C1": "lw", "C2": "trunc", "C3": "lowvol", "C4": "greedy", "C5r": "sarandom", "C5g": "sagreedy",
        "L1": "lgbm", "L2": "sage"}
BTAG = {0.1: "tenth", 0.3: "third", 1.0: "one", 3.0: "three"}
KTAG = {10: "ten", 20: "twenty"}
# Codes of the random streams: default_rng([SEED40, code, ...]) does not depend on the order of the loops
S_LONG, S_MEDIAN, S_TUNE, S_TEST, S_GNN, S_CHECK = range(6)
CODE = {m: i + 1 for i, m in enumerate(METHODS)}


def seed(*parts):
    """Seed of a random stream, [SEED40, code, ...]; a float part (a budget in seconds) enters as round(10 x)."""
    return [SEED40, *(int(round(x * 10)) if isinstance(x, float) else int(x) for x in parts)]


def configs(method):
    """Every configuration of a method: (cfg id, dict). The same maximum (9) for every method."""
    if method in PRESEL:
        return [(f"P{P}_chi{x}", dict(P=P, chi0=x)) for P in GRID_P for x in GRID_CHI0]
    if method in ("C5r", "C5g"):
        return [(f"chi{x}", dict(chi0=x)) for x in GRID_CHI0]
    return [("-", {})]


def out_dir(tag):
    """Directory of the CSV outputs: results/ for the tag main, results/exp40_<tag>/ otherwise (created)."""
    d = cfg.RESULTS if tag == "main" else cfg.RESULTS / f"exp40_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(tag):
    """Directory of the cached stage outputs, results/exp40_cache/<tag>/ (created)."""
    d = cfg.RESULTS / "exp40_cache" / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(tag, name, obj):
    """Pickle obj to the cache of the tag as <name>.pkl."""
    with open(cache_dir(tag) / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load(tag, name):
    """Read <name>.pkl back from the cache of the tag."""
    with open(cache_dir(tag) / f"{name}.pkl", "rb") as fh:
        return pickle.load(fh)


# the (T, 345) log prices of window(), loaded once per process
_X = {}


def window(s):
    """exp30's step s on the whole universe: log prices before and after, daily returns, their covariance."""
    if "X" not in _X:
        _X["X"] = load_prices().values
    X = _X["X"]
    t = EXP30.tstep(s)
    S_in, S_out = X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
    R = np.diff(S_in, axis=0)
    return dict(s=s, S_in=S_in, S_out=S_out, R=R, Sig=np.cov(R.T), n=S_in.shape[1])


# ---------------------------------------------------------------- the objective and the asset scores
def gmv_one(Sig, s, one):
    """v(S) of one support (exp30's gmv_eval for a single row, without the batch)."""
    v = 1.0 / np.linalg.solve(Sig[np.ix_(s, s)], one).sum()
    return v if np.isfinite(v) and v > 0 else np.inf


def gmv_batch(Sig, sup):
    """v(S) of every row of sup (m, K) by exp30's gmv_eval; +inf where it is not finite and positive."""
    v = EXP30.gmv_eval(Sig, sup)
    return np.where(np.isfinite(v) & (v > 0), v, np.inf)


def gmv_weights(Sig, s):
    """Budget-constrained minimum-variance weights Sigma_S^-1 1 / (1' Sigma_S^-1 1) on the support s, (K,)."""
    return EXP30.gmv_eval(Sig, np.asarray(s)[None], weights=True)[1][0]


def lw_gmv(R):
    """|w| of the Ledoit-Wolf minimum-variance portfolio of the whole universe: exp30's feature gmv_lw."""
    P = LedoitWolf().fit(R).precision_
    return np.abs(P.sum(axis=1) / P.sum())


def features16(c):
    """exp30's node_features without the Engle-Granger pair (eg_best and its rank): the same lines, the same
    ranks inside the universe; 1.4 of its 1.5 s at N = 345 are the Engle-Granger statistics. Also returns the
    correlation of the returns (L2's graph)."""
    S, R, n = c["S_in"], c["R"], c["n"]
    f = {"vol": R.std(axis=0, ddof=1)}
    # phi_own: lag-1 autoregression coefficient of each demeaned log price
    p = S - S.mean(axis=0)
    f["phi_own"] = (p[:-1] * p[1:]).sum(axis=0) / (p[:-1] ** 2).sum(axis=0)
    Cr = np.corrcoef(R.T)
    ab = np.abs(Cr)
    np.fill_diagonal(ab, np.nan)
    f["corr_max"], f["corr_mean"] = np.nanmax(ab, axis=1), np.nanmean(ab, axis=1)
    # pca_resid: the share of each asset's standardised variance outside the first 3 principal components
    lam, V = np.linalg.eigh(Cr)
    f["pca_resid"] = 1.0 - (V[:, -3:] ** 2 * lam[-3:]).sum(axis=1)
    # prec_levels, prec_returns: Ledoit-Wolf diag(Sigma) diag(Sigma^-1) of the levels and of the standardised returns
    lw = LedoitWolf().fit(S)
    f["prec_levels"] = np.diag(lw.covariance_) * np.diag(lw.precision_)
    Z = (R - R.mean(axis=0)) / R.std(axis=0)
    lw = LedoitWolf().fit(Z)
    f["prec_returns"] = np.diag(lw.covariance_) * np.diag(lw.precision_)
    P = LedoitWolf().fit(R).precision_
    f["gmv_lw"] = np.abs(P.sum(axis=1) / P.sum())
    # the 8 base features in exp30's order, then their ranks inside the universe divided by n
    base = [b for b in EXP30.BASE_FEATS if b != "eg_best"]
    F = np.column_stack([f[k] for k in base])
    ranks = np.column_stack([rankdata(F[:, j]) / n for j in range(F.shape[1])])
    return np.column_stack([F, ranks]), Cr


class Models:
    """The trained asset rankers of one stage, warm (one call made) before any timed run."""

    def __init__(self, store, K, stage):
        """L1 and L2 of the given K and stage (tune: fitted on 1-16; final: on 1-20) from the training store."""
        self.l1 = lgb.Booster(model_str=store["l1"][(K, stage)])
        g = store["l2"][(K, stage)]
        self.l2 = EXP38B.ranker_class()(len(FEATS16))
        self.l2.load_state_dict(g["state"])
        self.l2.eval()
        self.k, self.stats = g["k"], g["stats"]

    def score(self, method, X, Cr):
        """Scores (N,) of the assets, higher = kept first: L1's LightGBM on the 16 features X, or L2's GraphSAGE on
        X and the k-NN graph of the correlation Cr of the returns."""
        if method == "L1":
            return self.l1.predict(X, num_threads=1)
        # exp38b's ranker_scores reads one window from dicts: a placeholder key, a context with the correlation only
        key = ("spx", 0)
        ctx = types.SimpleNamespace(absCr=np.abs(Cr), Cr=Cr)
        return EXP38B.ranker_scores(self.l2, {key: X}, {key: ctx}, key, self.k, self.stats)


# ---------------------------------------------------------------- the search, on a clock of seconds or evaluations
class Clock:
    """The budget of one run: seconds of wall clock from the start of the run (everything included) or a number
    of exact evaluations (the double run's check)."""

    def __init__(self, mode, budget):
        """mode "time" (budget in seconds, counted from now) or "evals" (budget in exact evaluations)."""
        self.mode, self.budget, self.t0, self.n = mode, budget, time.perf_counter(), 0

    def used(self):
        """Seconds since the start of the run, or the evaluations counted so far (n)."""
        return time.perf_counter() - self.t0 if self.mode == "time" else self.n

    def over(self, need=0):
        """True when the budget is spent: in seconds, now; in evaluations, if `need` more would exceed it."""
        return self.used() >= self.budget if self.mode == "time" else self.n + need > self.budget


class Best:
    """The best complete K-support of a run, and (long SA) the TOP_SUPPORTS best distinct ones."""

    def __init__(self, top=None):
        """top: a gs.TopSet to keep the best distinct supports too (the long SA), or None."""
        self.f, self.s, self.top = np.inf, None, top

    def add(self, s, v):
        """Record the support s (asset indices, any order) of value v."""
        if v < self.f:
            self.f, self.s = float(v), np.sort(s)
        if self.top is not None:
            self.top.add(np.sort(s)[None], np.array([v]))


def greedy_in(Sig, K, group, clock, best):
    """Forward selection in `group`: at each addition every candidate evaluated (one batch); None if the clock
    ends before the K-th addition."""
    cur = np.empty(0, dtype=np.int64)
    for _ in range(K):
        cand = group[~np.isin(group, cur)]
        # the clock checked before each addition: in evaluations its whole batch must fit in the budget
        if clock.over(len(cand)):
            return None
        sup = np.column_stack([np.broadcast_to(cur, (len(cand), len(cur))), cand])
        v = gmv_batch(Sig, sup)
        clock.n += len(cand)
        i = int(np.argmin(v))
        cur = sup[i]
    best.add(cur, v[i])
    return cur, float(v[i])


def anneal_in(Sig, K, group, start, f0, clock, rng, chi0, best):
    """SA in `group` from `start` (energy log v): one asset out, one in; Ben-Ameur's temperature on gs.N_CAL
    proposals (counted), geometric cooling to gs.COOL_RATIO of it over what is left of the budget (seconds or
    evaluations); the best support ever evaluated is kept in `best`."""
    n_all = Sig.shape[0]
    if len(group) <= K:
        return
    one = np.ones(K)
    s = np.array(start, dtype=np.int64)
    inS = np.zeros(n_all, dtype=bool)
    inS[s] = True
    E = np.log(f0)

    def propose():
        """A swap: the position p of the asset out and an asset j of the group not in the support."""
        p = int(rng.integers(K))
        while True:
            j = int(group[rng.integers(len(group))])
            if not inS[j]:
                return p, j

    # the calibration: N_CAL proposals from start, never accepted, each one counted and offered to best
    dE = []
    for _ in range(gs.N_CAL):
        if clock.over(1):
            return
        p, j = propose()
        t = s.copy()
        t[p] = j
        v = gmv_one(Sig, t, one)
        clock.n += 1
        best.add(t, v)
        dE.append(np.log(v) - E)
    T0 = gs.ben_ameur(np.array(dE), chi0) or gs.T_FLAT
    # T = T0 COOL_RATIO^x, x the share of the remaining budget used (seconds or evaluations); Metropolis on log v
    u0 = clock.used()
    span = max(clock.budget - u0, 1e-12)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        while not clock.over(1):
            T = T0 * gs.COOL_RATIO ** min(1.0, (clock.used() - u0) / span)
            p, j = propose()
            t = s.copy()
            t[p] = j
            v = gmv_one(Sig, t, one)
            clock.n += 1
            best.add(t, v)
            e = np.log(v)
            if e <= E or rng.random() < np.exp(-(e - E) / T):
                inS[s[p]] = False
                inS[j] = True
                s, E = t, e


def run(method, conf, c, K, mode, budget, rng, models):
    """One run of a method: its score of the assets, its group, greedy and SA, all on the run's clock."""
    clock = Clock(mode, budget)
    Sig, n = c["Sig"], c["n"]
    best = Best()
    allg = np.arange(n)
    # C2: the K largest |w| of the Ledoit-Wolf portfolio, re-optimised: one evaluation
    if method == "C2":
        w = lw_gmv(c["R"])
        s = np.sort(np.argsort(-w, kind="stable")[:K])
        clock.n += 1
        best.add(s, gmv_one(Sig, s, np.ones(K)))
    elif method == "C4":
        greedy_in(Sig, K, allg, clock, best)
    # C5r, C5g: SA on all N from a random support or from the greedy (none if the greedy misses the deadline)
    elif method in ("C5r", "C5g"):
        if method == "C5g":
            g = greedy_in(Sig, K, allg, clock, best)
        else:
            s0 = np.sort(rng.choice(n, K, replace=False))
            clock.n += 1
            g = (s0, gmv_one(Sig, s0, np.ones(K)))
            best.add(*g)
        if g is not None:
            anneal_in(Sig, K, allg, g[0], g[1], clock, rng, conf["chi0"], best)
    # the pre-selections C1, C3, L1, L2: the P assets of highest score, then greedy + SA among them; the score
    # (and L1's and L2's features) computed on the run's clock
    else:
        if method == "C1":
            score = lw_gmv(c["R"])
        elif method == "C3":
            score = -c["R"].std(axis=0, ddof=1)
        else:
            X, Cr = features16(c)
            score = models.score(method, X, Cr)
        group = np.sort(np.argsort(-score, kind="stable")[:conf["P"]])
        g = greedy_in(Sig, K, group, clock, best)
        if g is not None:
            anneal_in(Sig, K, group, g[0], g[1], clock, rng, conf["chi0"], best)
    return dict(support=None if best.s is None else " ".join(map(str, best.s)), f=best.f, evals=clock.n,
                seconds=time.perf_counter() - clock.t0, complete=best.s is not None)


# ---------------------------------------------------------------- the long SA (fixed moves, in parallel)
def long_task(task):
    """One restart of the long SA: from the greedy (restart 0) or a random support, LONG_MOVES[K] evaluations,
    the TOP_SUPPORTS best distinct supports kept."""
    c = window(task["step"])
    K, rng = task["K"], np.random.default_rng(task["seed"])
    best = Best(gs.TopSet(TOP_SUPPORTS))
    # restart 0 from the greedy on all N (a clock that never ends), the others from a random support
    if task["r"] == 0:
        s0, f0 = greedy_in(c["Sig"], K, np.arange(c["n"]), Clock("evals", 10 ** 12), best)
    else:
        s0 = np.sort(rng.choice(c["n"], K, replace=False))
        f0 = gmv_one(c["Sig"], s0, np.ones(K))
        best.add(s0, f0)
    anneal_in(c["Sig"], K, np.arange(c["n"]), s0, f0, Clock("evals", task["moves"]), rng, LONG_CHI0, best)
    return dict(id=task["id"], f=best.f, support=best.s, top=best.top.items())


def pool_map(fn, tasks, workers, log, label):
    """fn on every task on `workers` processes; the results in the order of the tasks (progress logged by tenths)."""
    t0, out = time.perf_counter(), {}
    with ProcessPoolExecutor(min(workers, len(tasks))) as ex:
        futs = {ex.submit(fn, t): t["id"] for t in tasks}
        step = max(1, len(tasks) // 10)
        for i, f in enumerate(as_completed(futs), start=1):
            out[futs[f]] = f.result()
            if i % step == 0 or i == len(tasks):
                log(f"    {label}: {i}/{len(tasks)} tasks, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return [out[t["id"]] for t in tasks]


def stage_references(tag, steps, workers, log=print):
    """The best known of every window and K: the long SA (LONG_RESTARTS restarts of LONG_MOVES[K] moves, the
    first from the greedy), the median of MEDIAN_RANDOM random supports, the best supports seen (labels)."""
    t_all = time.perf_counter()
    log(f"\n=================== references: steps {steps[0]}-{steps[-1]}, K {KS}, {LONG_RESTARTS} x "
        f"{LONG_MOVES} moves", flush=True)
    tasks = [dict(id=(s, K, r), step=s, K=K, r=r, moves=LONG_MOVES[K], seed=seed(S_LONG, s, K, r)) for s in steps for K in KS
             for r in range(LONG_RESTARTS)]
    res = pool_map(long_task, tasks, workers, log, "long SA")
    ref = {}
    for t, r in zip(tasks, res):
        d = ref.setdefault((t["step"], t["K"]), dict(long=[], tops=[]))
        d["long"].append((r["f"], r["support"]))
        d["tops"].append(r["top"])
    # per (step, K): the best restart, the TOP_SUPPORTS best distinct supports of all restarts (the labels), the
    # median of the finite values of MEDIAN_RANDOM random supports (regret 1)
    for (s, K), d in ref.items():
        c = window(s)
        i = int(np.argmin([f for f, _ in d["long"]]))
        d["long_f"], d["long_s"] = d["long"][i]
        d["top_s"], _ = EXP38.merge_tops(d["tops"], TOP_SUPPORTS)
        del d["tops"]
        v = gmv_batch(c["Sig"], gs.random_supports(c["n"], K, MEDIAN_RANDOM, np.random.default_rng(seed(S_MEDIAN, s, K))))
        d["median"] = float(np.median(v[np.isfinite(v)]))
    save(tag, "references", ref)
    rows = [dict(step=s, K=K, long_f=d["long_f"], long_s=" ".join(map(str, d["long_s"])), median=d["median"],
                 restarts=" ".join(f"{f:.10g}" for f, _ in d["long"])) for (s, K), d in sorted(ref.items())]
    pd.DataFrame(rows).to_csv(out_dir(tag) / "exp40_references.csv", index=False)
    log(f"  references: {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)
    return ref


# ---------------------------------------------------------------- timed runs
def timed_runs(stage, steps, methods_cfgs, n_seeds, store, modes, log, label):
    """Every (window, K, method, cfg, seed, budget) run, one after the other on this process. methods_cfgs:
    {(method, K): [(cfg id, conf)]}; modes: [("time", b) ...] or [("evals", EVAL_CHECK)]."""
    rows, t0 = [], time.perf_counter()
    n_win = len(steps)
    # The models built once and warmed (one untimed run of every method) before any timed run
    models = {K: Models(store, K, stage) for K in KS}
    c0 = window(TRAIN_STEPS[0])
    for K in KS:
        for m in METHODS:
            run(m, configs(m)[0][1], c0, K, "time", 0.05, np.random.default_rng(0), models[K])
    for wi, s in enumerate(steps):
        c = window(s)
        for K in KS:
            for m in METHODS:
                for c_id, conf in methods_cfgs[(m, K)]:
                    # one run per window for C2 and C4; each run's stream: stage, step, K, method, budget, seed
                    for sd in range(1 if m in DETERMINISTIC else n_seeds):
                        for mode, b in modes:
                            rng = np.random.default_rng(seed(S_TUNE if stage == "tune" else S_TEST, s, K, CODE[m], b, sd))
                            r = run(m, conf, c, K, mode, b, rng, models[K])
                            rows.append(dict(step=s, K=K, method=m, cfg=c_id, seed=sd, mode=mode, budget=b, **r))
        log(f"    {label}: window {wi + 1}/{n_win} (step {s}), {len(rows)} runs, {(time.perf_counter() - t0) / 60:.1f} min",
            flush=True)
    return pd.DataFrame(rows)


def with_regret(D, ref, extra=()):
    """Regret (f - f*) / (median - f*), f* the long SA and every run of the window and K (also `extra`);
    a run without a complete support by its deadline counts as regret 1 (the median of random supports)."""
    fstar = {k: d["long_f"] for k, d in ref.items()}
    for X in (D, *extra):
        for (s, K), g in X.groupby(["step", "K"]):
            fstar[(s, K)] = min(fstar[(s, K)], g.f.min())
    D = D.copy()
    D["f_star"] = [fstar[(s, K)] for s, K in zip(D.step, D.K)]
    D["median"] = [ref[(s, K)]["median"] for s, K in zip(D.step, D.K)]
    D["regret"] = np.where(D.complete, (D.f - D.f_star) / (D["median"] - D.f_star), 1.0)
    return D, fstar


# ---------------------------------------------------------------- stage: labels, models, tuning
def asset_data(steps):
    """exp30's 16 node features (and the correlation of the returns) of the given steps."""
    nodes, ctxs = {}, {}
    for s in steps:
        X, Cr = features16(window(s))
        nodes[("spx", s)] = X
        ctxs[("spx", s)] = types.SimpleNamespace(absCr=np.abs(Cr), Cr=Cr)
    return nodes, ctxs


def fit_lgbm(Fs, ys):
    """exp30's fit_model with the 16 features: lambdarank, exp10's fixed parameters, one query per window,
    relevance = quintile of the label inside the window."""
    X, y = np.vstack(Fs), np.concatenate(ys)
    sizes = np.array([len(v) for v in ys])
    ds = lgb.Dataset(X, label=EXP10.quintiles(y, sizes), group=sizes, feature_name=list(FEATS16))
    return lgb.train(cfg.LGBM_PARAMS, ds, num_boost_round=cfg.LGBM_ROUNDS)


def recall(order, best, P):
    """Share of the assets of the support best that are among the first P of the ordering."""
    return len(set(np.asarray(best).tolist()) & set(order[:P].tolist())) / len(best)


def stage_train(tag, log=print):
    """Training stage, per K: labels from the references, L1 and L2 (fitted on 1-16 for the tuning, on 1-20 final),
    the recall check on 17-20; then the tuning of every method on 17-20 at each timed budget, the best classical and
    the best learned per (K, budget). Cached as train; writes the tuning runs and times CSVs."""
    t_all = time.perf_counter()
    ref = load("main" if tag == "main" else tag, "references")
    nodes, ctxs = asset_data(TRAIN_STEPS)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    store, diag, t_models = dict(l1={}, l2={}), [], {}
    for K in KS:
        # exp38's label of an asset: its share of the best distinct supports of the long SA, plus 1 in the best one
        labels = {("spx", s): EXP38.ranker_labels(ref[(s, K)]["top_s"], ref[(s, K)]["long_s"], 345) for s in TRAIN_STEPS}
        # L1 on 1-16 (the tuning) and 1-20 (the final model); the 18-feature model of exp30 for the check
        t0 = time.perf_counter()
        for stage, steps in (("tune", FIT_STEPS), ("final", TRAIN_STEPS)):
            store["l1"][(K, stage)] = fit_lgbm([nodes[("spx", s)] for s in steps], [labels[("spx", s)] for s in steps]).model_to_string()
        t_models[("L1", K)] = time.perf_counter() - t0
        full = EXP30.fit_model([EXP30.node_features(dict(S_in=window(s)["S_in"], R=window(s)["R"], n=345)) for s in FIT_STEPS],
                               [labels[("spx", s)] for s in FIT_STEPS])
        # L2: exp38b's ranker, fitted on 1-16 with early stopping on 17-20 for each k, the k with the lower
        # validation loss; refitted on 1-20 for its best epoch count
        t0 = time.perf_counter()
        st1, st2 = EXP38B.node_stats(nodes, FIT_STEPS), EXP38B.node_stats(nodes, TRAIN_STEPS)
        fits = {}
        for k in GNN_K:
            sd = int(np.random.SeedSequence(seed(S_GNN, K, k, 1)).generate_state(1)[0])
            m1, lg = EXP38B.fit_ranker(EXP38B.ranker_data(FIT_STEPS, nodes, ctxs, labels, k, st1),
                                       EXP38B.ranker_data(VAL_STEPS, nodes, ctxs, labels, k, st1), sd)
            fits[k] = (m1, lg)
            log(f"  K = {K}: GraphSAGE ranker k = {k}: best epoch {lg['best_epoch']} (stop {lg['stop_epoch']}), validation "
                f"ListNet loss {lg['val_loss']:.4f}", flush=True)
        k = min(GNN_K, key=lambda x: (fits[x][1]["val_loss"], x))
        m1, lg = fits[k]
        sd = int(np.random.SeedSequence(seed(S_GNN, K, k, 2)).generate_state(1)[0])
        m2, _ = EXP38B.fit_ranker(EXP38B.ranker_data(TRAIN_STEPS, nodes, ctxs, labels, k, st2), None, sd,
                                  epochs=max(1, lg["best_epoch"]))
        store["l2"][(K, "tune")] = dict(state=m1.state_dict(), k=k, stats=st1)
        store["l2"][(K, "final")] = dict(state=m2.state_dict(), k=k, stats=st2)
        t_models[("L2", K)] = time.perf_counter() - t0
        # Model-level check on 17-20 (models of 1-16): recall of the best known support in the P kept
        l1 = lgb.Booster(model_str=store["l1"][(K, "tune")])
        for s in VAL_STEPS:
            c, key = window(s), ("spx", s)
            Ffull = EXP30.node_features(dict(S_in=c["S_in"], R=c["R"], n=345))
            orders = {"L1": np.argsort(-l1.predict(nodes[key]), kind="stable"),
                      "L1, 18 features": np.argsort(-full.predict(Ffull), kind="stable"),
                      "L2": np.argsort(-EXP38B.ranker_scores(m1, nodes, ctxs, key, k, st1), kind="stable"),
                      "C1": np.argsort(-lw_gmv(c["R"]), kind="stable"), "C3": np.argsort(c["R"].std(axis=0, ddof=1), kind="stable")}
            for name, o in orders.items():
                for P in GRID_P:
                    diag.append(dict(K=K, step=s, order=name, P=P, recall=recall(o, ref[(s, K)]["long_s"], P)))
    Dg = pd.DataFrame(diag)
    log("  validation (17-20, models of 1-16): recall of the best known support in the P kept\n"
        + Dg.pivot_table(index="order", columns=["K", "P"], values="recall", sort=False).to_string(float_format=lambda x: f"{x:.3f}"))
    log("  model training (s): " + ", ".join(f"{m} K = {K} {v:.0f}" for (m, K), v in t_models.items()), flush=True)
    # The tuning on 17-20: every configuration of every method, the timed budgets, SEEDS_TUNE seeds
    torch.set_num_threads(1)
    log(f"\n=================== tuning on steps {VAL_STEPS[0]}-{VAL_STEPS[-1]}, {SEEDS_TUNE} seeds, budgets {BUDGETS} s", flush=True)
    D = timed_runs("tune", VAL_STEPS, {(m, K): configs(m) for m in METHODS for K in KS}, SEEDS_TUNE, store,
                   [("time", b) for b in BUDGETS], log, "tuning")
    D, _ = with_regret(D, ref)
    # per (method, K, budget) the configuration of lowest mean validation regret; ties: grid order
    chosen, sel = {}, []
    for (m, K, b), g in D.groupby(["method", "K", "budget"], sort=False):
        T = pd.DataFrame([dict(method=m, K=K, budget=b, cfg=c_id, pos=i, regret=g[g.cfg == c_id].regret.mean(),
                               missing=int((~g[g.cfg == c_id].complete).sum())) for i, (c_id, _) in enumerate(configs(m))])
        T = T.sort_values(["regret", "pos"], kind="stable")
        chosen[(m, K, b)] = T.cfg.iloc[0]
        sel.append(T.assign(chosen=T.cfg == T.cfg.iloc[0]))
    Sel = pd.concat(sel, ignore_index=True)
    ch = Sel[Sel.chosen].set_index(["method", "K", "budget"])
    # the best classical (C1-C5g) and the best learned (L1, L2) by that regret; ties: the order of METHODS
    best_c = {(K, b): sorted((ch.regret[(m, K, b)], i, m) for i, m in enumerate(CLASSICAL))[0][2] for K in KS for b in BUDGETS}
    best_l = {(K, b): sorted((ch.regret[(m, K, b)], i, m) for i, m in enumerate(LEARNED))[0][2] for K in KS for b in BUDGETS}
    log("  validation mean regret at the chosen configurations:\n"
        + ch.regret.unstack(["K", "budget"]).to_string(float_format=lambda x: f"{x:.4f}"))
    log(f"  best classical (validation): {best_c}\n  best learned (validation): {best_l}", flush=True)
    D.drop(columns=["seconds"]).to_csv(out_dir(tag) / "exp40_tuning_runs.csv", index=False)
    D[["step", "K", "method", "cfg", "seed", "budget", "seconds", "evals"]].to_csv(out_dir(tag) / "exp40_tuning_times.csv", index=False)
    save(tag, "train", dict(store=store, chosen=chosen, Sel=Sel, best_c=best_c, best_l=best_l, D=D, diag=Dg, t_models=t_models))
    log(f"  training stage: {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- stage: the test windows
def stage_test(tag, steps, n_seeds, log=print):
    """Test stage on `steps`, n_seeds seeds: the timed runs of every method at each budget with the configuration
    chosen for that budget; on the steps of REPRO_STEPS also the runs at EVAL_CHECK evaluations. The tags main and
    repro use main's training. Cached as test; writes the runs, times and fixed-evaluation runs CSVs."""
    t_all = time.perf_counter()
    tr = load("main" if tag in ("main", "repro") else tag, "train")
    torch.set_num_threads(1)
    # the configurations chosen at B_RULE (1 s): those of the runs at a fixed number of evaluations
    mc = {(m, K): [(c_id, conf) for c_id, conf in configs(m) if c_id == tr["chosen"][(m, K, B_RULE)]] for m in METHODS for K in KS}
    log(f"\n=================== test: steps {steps[0]}-{steps[-1]}, {n_seeds} seeds, budgets {BUDGETS} s", flush=True)
    rows = []
    for b in BUDGETS:
        mcb = {(m, K): [(c_id, conf) for c_id, conf in configs(m) if c_id == tr["chosen"][(m, K, b)]] for m in METHODS for K in KS}
        rows.append(timed_runs("final", steps, mcb, n_seeds, tr["store"], [("time", b)], log, f"budget {b} s"))
    D = pd.concat(rows, ignore_index=True)
    # The check of the double run: the same runs at a fixed number of evaluations (the configurations of 1 s)
    chk = [s for s in steps if s in REPRO_STEPS]
    E = timed_runs("final", chk, mc, n_seeds, tr["store"], [("evals", EVAL_CHECK)], log, f"{EVAL_CHECK} evaluations") if chk else None
    save(tag, "test", dict(D=D, E=E))
    W = D.drop(columns=["seconds"]).sort_values(["step", "K", "method", "budget", "seed"], kind="stable")
    W.to_csv(out_dir(tag) / "exp40_runs.csv", index=False)
    D[["step", "K", "method", "cfg", "seed", "budget", "seconds", "evals"]].to_csv(out_dir(tag) / "exp40_times.csv", index=False)
    if E is not None:
        E.drop(columns=["seconds"]).sort_values(["step", "K", "method", "seed"], kind="stable").to_csv(
            out_dir(tag) / "exp40_runs_evals.csv", index=False)
    log(f"  test stage: {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- report
def realised_vol(D, c_of):
    """Annualised volatility (%) of the daily returns over the T_OUT days after the window of each run's
    portfolio (exp30's gmv out-of-sample measure: the in-sample weights, the last in-sample day included)."""
    out = []
    for r in D.itertuples():
        if not r.complete:
            out.append(np.nan)
            continue
        c = c_of(r.step)
        s = np.array(list(map(int, r.support.split())))
        w = gmv_weights(c["Sig"], s)
        out.append(100 * np.sqrt(252 * EXP30.oos_measure("gmv", c, s, w)))
    return np.array(out)


def report(tag="main", log=print):
    """Regret tables, the preregistered rule (K = 10, 1 s) and every cell, the realised volatility at 1 s, the runs
    at a fixed number of evaluations, the predictions; one CSV, and the macros (prefix Sparsegmv) for the tag main."""
    pd.set_option("display.width", 220)
    fmt = lambda x: f"{x:.4g}"
    tr, te, ref = load("main" if tag in ("main", "repro") else tag, "train"), load(tag, "test"), load(tag, "references")
    # f* also lowered by the runs at a fixed number of evaluations; W: per window the mean regret over the seeds
    D, fstar = with_regret(te["D"], ref, (te["E"],) if te["E"] is not None else ())
    W = D.groupby(["method", "K", "budget", "step"]).regret.mean()
    # The table of the regrets
    # Per window the mean over the seeds (exp38), then the median and the mean over the windows
    Wd = (D.groupby(["method", "K", "budget", "step"]).agg(regret=("regret", "mean"), seconds=("seconds", "mean"),
                                                           evals=("evals", "mean"), missing=("complete", lambda x: int((~x).sum())))
          .reset_index())
    S = (Wd.groupby(["method", "K", "budget"]).agg(regret=("regret", "median"), regret_mean=("regret", "mean"),
                                                    missing=("missing", "sum"), seconds=("seconds", "median"),
                                                    evals=("evals", "median")).reset_index())
    S["cfg"] = [tr["chosen"][(m, K, b)] for m, K, b in zip(S.method, S.K, S.budget)]
    log(f"=================== regret on the test steps {D.step.min()}-{D.step.max()}: median over windows of the mean over "
        f"seeds; configurations chosen on 17-20; a run with no portfolio at its deadline counts as regret 1")
    log(S.pivot_table(index="method", columns=["K", "budget"], values="regret", sort=False).to_string(float_format=fmt))
    log(S.to_string(index=False, float_format=fmt))
    log(f"  best classical (validation): {tr['best_c']}")
    # The rule and every cell: L1 and L2 - the best classical, Wilcoxon, Holm on the 2 models
    rows = []
    for K in KS:
        for b in BUDGETS:
            c_m = tr["best_c"][(K, b)]
            pr = []
            for m in LEARNED:
                d = W.loc[(m, K, b)] - W.loc[(c_m, K, b)]
                pr.append(dict(K=K, budget=b, model=m, classical=c_m, regret_model=W.loc[(m, K, b)].median(),
                               regret_classical=W.loc[(c_m, K, b)].median(), median_diff=d.median(),
                               model_better=int((d < 0).sum()), classical_better=int((d > 0).sum()), p=EXP38.wilcox(d.to_numpy())))
            hp = EXP38.holm([x["p"] for x in pr])
            for x, h in zip(pr, hp):
                rows.append(dict(x, p_holm=h, beats=bool(x["median_diff"] < 0 and h <= 0.05),
                                 loses=bool(x["median_diff"] > 0 and h <= 0.05)))
    T = pd.DataFrame(rows)
    r = T[(T.K == K_MAIN) & (T.budget == B_RULE)]
    rule = bool(r.beats.any())
    log(f"\n=================== the rule (K = {K_MAIN}, {B_RULE} s) and every cell: learned - the best classical chosen on "
        f"17-20, Wilcoxon on the windows (mean over seeds), Holm on the 2 models")
    log(T.to_string(index=False, float_format=fmt))
    log(f"  -> {'the surrogate beats the classical methods at the same time' if rule else 'the surrogate does not beat the classical methods at the same time'}")
    # Realised volatility at 1 s
    cs = {}
    c_of = lambda s: cs.setdefault(s, window(s))
    V = D[D.budget == B_RULE].copy()
    V["vol"] = realised_vol(V, c_of)
    # per window the mean over the seeds with a portfolio (NaN skipped); a window with none drops out of the Wilcoxon
    Vw = V.groupby(["method", "K", "step"]).vol.mean()
    vol_rows = []
    for K in KS:
        c_m, l_m = tr["best_c"][(K, B_RULE)], tr["best_l"][(K, B_RULE)]
        d = Vw.loc[(l_m, K)] - Vw.loc[(c_m, K)]
        vol_rows.append(dict(K=K, learned=l_m, classical=c_m, vol_learned=Vw.loc[(l_m, K)].median(),
                             vol_classical=Vw.loc[(c_m, K)].median(), median_diff=d.median(), learned_lower=int((d < 0).sum()),
                             classical_lower=int((d > 0).sum()), p=EXP38.wilcox(d.dropna().to_numpy())))
    Tv = pd.DataFrame(vol_rows)
    Vm = Vw.groupby(level=["method", "K"]).median().unstack("K")
    log(f"\n=================== realised volatility (annualised %, the {cfg.T_OUT} days after the window) of the portfolios "
        f"found at {B_RULE} s: median over windows of the mean over seeds; descriptive")
    log(Vm.to_string(float_format=lambda x: f"{x:.2f}"))
    log("  the best learned against the best classical (both chosen on 17-20), Wilcoxon:\n" + Tv.to_string(index=False, float_format=fmt))
    # The double run's check is in --compare; the runs at a fixed number of evaluations here
    if te["E"] is not None:
        Ee, _ = with_regret(te["E"], ref, (te["D"],))
        log(f"\n  runs at {EVAL_CHECK} evaluations (steps {sorted(set(Ee.step))}): median regret by method\n"
            + Ee.groupby(["method", "K"]).regret.median().unstack("K").to_string(float_format=fmt))
    # the preregistered predictions: 1 the rule; 2 C2 the best classical at 1 s; 3 the best learned with a lower
    # realised volatility than the best classical at K = 10 (Wilcoxon p <= 0.05)
    pred = dict(p1=rule, p2=tr["best_c"][(K_MAIN, B_RULE)] == "C2",
                p3=bool(Tv[Tv.K == K_MAIN].iloc[0].median_diff < 0 and Tv[Tv.K == K_MAIN].iloc[0].p <= 0.05))
    log(f"\npredictions, outcomes: {pred}")
    out = pd.concat([S.assign(part="summary"), T.assign(part="cells"), Tv.assign(part="vol"),
                     Vm.reset_index().assign(part="vol_by_method"), tr["Sel"].assign(part="tuning"), tr["diag"].assign(part="recall"),
                     pd.DataFrame([dict(part="prediction", name=k, outcome=v) for k, v in pred.items()])], ignore_index=True)
    out[["part"] + [c for c in out.columns if c != "part"]].to_csv(out_dir(tag) / "exp40_sparse_gmv.csv", index=False)
    if tag == "main":
        n = Numbers()
        for x in S.itertuples():
            k = f"sparsegmv_{KTAG[x.K]}_{BTAG[x.budget]}_{TAGS[x.method]}"
            n.set(f"{k}_regret", x.regret, 3).set(f"{k}_missing", x.missing, 0)
        for x in T.itertuples():
            k = f"sparsegmv_cell_{KTAG[x.K]}_{BTAG[x.budget]}_{TAGS[x.model]}"
            n.set(f"{k}_diff", x.median_diff, 3).set(f"{k}_p", p_value(x.p_holm))
        for (K, b), m in tr["best_c"].items():
            n.set(f"sparsegmv_best_classical_{KTAG[K]}_{BTAG[b]}", TAGS[m])
        n.set("sparsegmv_rule", "yes" if rule else "no")
        for (m, K), v in Vm.stack().items():
            n.set(f"sparsegmv_vol_{KTAG[K]}_{TAGS[m]}", v, 2)
        for x in Tv.itertuples():
            n.set(f"sparsegmv_vol_{KTAG[x.K]}_diff", x.median_diff, 2).set(f"sparsegmv_vol_{KTAG[x.K]}_p", p_value(x.p))
        for k, v in pred.items():
            n.set(f"sparsegmv_prediction_{['one', 'two', 'three'][int(k[1]) - 1]}", "yes" if v else "no")
        for (m, K), v in tr["t_models"].items():
            n.set(f"sparsegmv_train_seconds_{TAGS[m]}_{KTAG[K]}", v, 0)
        n.write()
    return dict(S=S, T=T, rule=rule, pred=pred)


def compare(log=print):
    """The tag repro (steps 22-24) against main: the references and the runs at a fixed number of evaluations byte
    for byte (times excluded); the timed runs: the share of identical solutions (they depend on the clock)."""
    lines, same = [], True
    md5 = lambda L: hashlib.md5("\n".join(L).encode()).hexdigest()
    for name in ("exp40_references.csv", "exp40_runs_evals.csv"):
        a = (out_dir("main") / name).read_text().splitlines()
        b = (out_dir("repro") / name).read_text().splitlines()
        steps = {x.split(",", 1)[0] for x in b[1:]}
        a = [a[0]] + [x for x in a[1:] if x.split(",", 1)[0] in steps]
        ok = md5(a) == md5(b) and len(a) == len(b)
        same &= ok
        lines.append(f"{name} steps {sorted(map(int, steps))}: {len(a) - 1} rows of main, {len(b) - 1} of repro; md5 {md5(a)} vs "
                     f"{md5(b)} {'same' if ok else 'DIFFERENT'}")
        log("  " + lines[-1])
    # the timed runs stop on the clock and cool with it: only the share of identical supports is reported
    A = pd.read_csv(out_dir("main") / "exp40_runs.csv")
    B = pd.read_csv(out_dir("repro") / "exp40_runs.csv")
    M = A[A.step.isin(set(B.step))].merge(B, on=["step", "K", "method", "cfg", "seed", "mode", "budget"], suffixes=("_a", "_b"))
    M["same"] = M.support_a == M.support_b
    tab = M.groupby(["method", "budget"]).same.mean().unstack("budget")
    lines.append("timed runs, share of identical solutions (they stop on the clock):\n" + tab.to_string(float_format=lambda x: f"{x:.2f}"))
    log("  " + lines[-1])
    log(f"reproducibility at a fixed number of evaluations: {'identical' if same else 'NOT identical'}")
    (cfg.RESULTS / "exp40_repro_md5.txt").write_text("\n".join(lines) + f"\n{'identical' if same else 'NOT identical'}\n")
    Numbers().set("sparsegmv_repro", "yes" if same else "no").set("sparsegmv_repro_timed_same", 100 * float(M.same.mean()), 0).write()
    return same


# ---------------------------------------------------------------- checks and the trial
def self_test(log=print):
    """gmv_one and greedy against exp30 (its greedy at its K = 5), features16 and lw_gmv against exp30's node_features."""
    c = window(TRAIN_STEPS[0])
    rng = np.random.default_rng(0)
    sup = gs.random_supports(c["n"], 10, 50, rng)
    v = EXP30.gmv_eval(c["Sig"], sup)
    gap = max(abs(gmv_one(c["Sig"], s, np.ones(10)) - x) / x for s, x in zip(sup, v))
    best = Best()
    g = greedy_in(c["Sig"], cfg.K, np.arange(c["n"]), Clock("evals", 10 ** 9), best)
    same_greedy = np.array_equal(np.sort(g[0]), EXP30.greedy("gmv", c))
    X, _ = features16(c)
    F = EXP30.node_features(dict(S_in=c["S_in"], R=c["R"], n=c["n"]))
    # Equal up to rounding (MKL's results inside Ledoit-Wolf depend on the memory layout; gmv_lw divides by a sum of
    # signed terms, so its gaps reach 1e-12), the ranks and C1's ordering exactly
    rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
    same_feat = rel(X, F[:, I16]) < 1e-9 and np.array_equal(X[:, len(I16) // 2:], F[:, I16][:, len(I16) // 2:])
    w, w30 = lw_gmv(c["R"]), F[:, EXP30.FEATS.index("gmv_lw")]
    same_lw = rel(w, w30) < 1e-9 and np.array_equal(np.argsort(-w, kind="stable"), np.argsort(-w30, kind="stable"))
    out = dict(gmv_one_ok=gap < 1e-12, greedy_ok=same_greedy, features_ok=same_feat, lw_ok=same_lw)
    log("self_test: " + ", ".join(f"{k} {v}" for k, v in out.items()))
    return out


def trial(log=print):
    """Times on training window 1 and the estimate of every stage."""
    t_all = time.perf_counter()
    assert all(self_test(log).values())
    c = window(TRAIN_STEPS[0])
    tm = {}
    for name, f in (("features16", lambda: features16(c)), ("features18", lambda: EXP30.node_features(dict(S_in=c["S_in"], R=c["R"], n=c["n"]))),
                    ("lw", lambda: lw_gmv(c["R"])), ("vol", lambda: c["R"].std(axis=0, ddof=1))):
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t0)
        tm[name] = min(ts)
    # SA's evaluations per second over 2 s: on all N from the greedy (the top supports kept, as the long SA) and in
    # a group of the first 60 assets
    rates = {}
    for K in KS:
        t0 = time.perf_counter()
        g = greedy_in(c["Sig"], K, np.arange(c["n"]), Clock("evals", 10 ** 9), Best())
        tm[f"greedy K={K}"] = time.perf_counter() - t0
        for grp, name in ((np.arange(c["n"]), "all"), (np.arange(60), "group of 60")):
            clock = Clock("time", 2.0)
            anneal_in(c["Sig"], K, grp, g[0] if name == "all" else np.arange(K), g[1] if name == "all" else gmv_one(c["Sig"], np.arange(K), np.ones(K)),
                      clock, np.random.default_rng(1), 0.3, Best(gs.TopSet(TOP_SUPPORTS)) if name == "all" else Best())
            rates[(K, name)] = clock.n / 2.0
    log("pieces (s): " + ", ".join(f"{k} {v:.4f}" for k, v in tm.items()))
    log("SA evaluations per second: " + ", ".join(f"K = {K} {g} {v:,.0f}" for (K, g), v in rates.items()))
    long_moves = {K: int(round(LONG_SECONDS * rates[(K, "all")], -3)) for K in KS}
    log(f"long SA: {LONG_SECONDS} s = {long_moves} moves (with the top supports kept)")
    # estimates in seconds: the runs one after the other at the sum of the budgets; the references on WORKERS processes
    n_tune = sum(len(configs(m)) * (1 if m in DETERMINISTIC else SEEDS_TUNE) for m in METHODS if m not in DETERMINISTIC)
    n_test = sum(1 if m in DETERMINISTIC else SEEDS_TEST for m in METHODS if m not in DETERMINISTIC)
    est = {"references (14 workers, x2 under load)": 2 * LONG_RESTARTS * LONG_SECONDS * len(KS) * (len(TRAIN_STEPS) + len(TEST_STEPS)) / WORKERS,
           "tuning": n_tune * sum(BUDGETS) * len(VAL_STEPS) * len(KS),
           "test": n_test * sum(BUDGETS) * len(TEST_STEPS) * len(KS),
           "second run (references, timed runs, evaluations)": 2 * LONG_RESTARTS * LONG_SECONDS * len(KS) * 3 / WORKERS
           + n_test * sum(BUDGETS) * 3 * len(KS) + 2 * n_test * 3 * len(KS) * EVAL_CHECK / rates[(10, "all")],
           "features and models": 60 * tm["features18"] + 120}
    log("estimates (minutes): " + "; ".join(f"{k} {v / 60:.0f}" for k, v in est.items())
        + f"; together {sum(est.values()) / 3600:.2f} h (rule: above 4 h, 3 seeds, then no K = 20)")
    log(f"trial: {(time.perf_counter() - t_all) / 60:.1f} min")


# ---------------------------------------------------------------- command line
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for f in ("trial", "smoke", "references", "train", "test", "report", "compare"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--first", type=int, default=None, help="--references and --test on the first n test steps only")
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.trial:
        trial()
    if a.smoke:
        # A dry run of the code paths on training windows only (B = budgets / 10, 1 seed, short long SA)
        LONG_MOVES = {10: 20_000, 20: 20_000}
        BUDGETS, B_RULE, EVAL_CHECK = (0.05, 0.1), 0.1, 2_000
        SEEDS_TUNE, SEEDS_TEST = 1, 1
        VAL_STEPS, TEST_STEPS, REPRO_STEPS = (17, 18), (19, 20), (19,)
        stage_references("smoke", TRAIN_STEPS, a.workers)
        stage_train("smoke")
        stage_test("smoke", TEST_STEPS, SEEDS_TEST)
        report("smoke")
    # --first n: the first n test steps (the double run, tag repro); the references of main also cover 1-20
    steps = TEST_STEPS if a.first is None else TEST_STEPS[:a.first]
    if a.references:
        stage_references(a.tag, (TRAIN_STEPS if a.tag == "main" else ()) + steps, a.workers)
    if a.train:
        stage_train(a.tag)
    if a.test:
        stage_test(a.tag, steps, SEEDS_TEST)
    if a.report:
        report(a.tag)
    if a.compare:
        compare()
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")
