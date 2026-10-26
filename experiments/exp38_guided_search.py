"""Surrogate-guided support search at the same budget of exact evaluations (M4).

Preregistered in results/exp38_preregistration.md. The unit of cost is one
exact evaluation of the objective on a support; a filter's score is free in
evaluations, its time is measured. On the 345 S&P 500 survivors, exp30's steps
(training 1-20, step 21 a buffer, test 22-41), K = 10, two objectives
minimised on the estimation window (src/guided_search.py): the local nu of
Racz and Fogarasi (VAR(1) with drift of the K assets only) and the spread
(smallest eigenvalue of Gamma_0 on the support).

Methods, every one on the same skeleton of src/guided_search.search:
    1 random            B random supports
    2 sa_random         SA from a random support
    3 greedy_sa         greedy, then SA (Fogarasi-Levendovszky; temperature by
                        Ben-Ameur and weights from the Rayleigh quotient, Racz-Fogarasi)
    4 sa_elm            3 with exp24's ELM: SA only if it calls greedy "far"
    5 warm              3 started from its own best support of the date before
    6 filter_an         3 with the analytical filter (optimum in the 2- or 3-dim subspace)
    7 filter_lgbm       3 with a LightGBM filter on the move features
    8 filter_sage       3 with a GraphSAGE filter (move features + node embeddings
                        of the date's k-nearest-neighbour correlation graph)
    9 presel            exp30's learned pre-selection: greedy and SA among the P
                        assets its LightGBM ranker scores highest
    secondary: filter_gcn, filter_gat; control: filter_perm (8 trained on gains
    permuted within each date)

Stages (each caches its output in results/exp38_cache/<tag>):
    --trial       steps 1-2: times every piece, writes nothing but a log
    --train       references and training records on steps 1-20, models,
                  tuning on steps 17-20 (models fitted on 1-16), final models on 1-20
    --test        steps 22-41 (21 only to start method 5's chain)
    --planted     the planted-basket control
    --secondary   K = 5 and K = 15, descriptive
    --report      tables, tests, figures, macros (tag main only)
    --compare     md5 of the CSVs of the tags main and repro
"""
import sys, pathlib, time, argparse, os, pickle, hashlib, importlib.util, copy, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    # The main process only (the pool's workers never use torch): on this machine torch fails to load
    # (fbgemm.dll) once numpy's MKL has run a linear-algebra call, so it is imported first
    import torch  # noqa: F401

from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr, wilcoxon, skew, kurtosis

import config as cfg
from src import guided_search as gs
from src import backtest
from src.data_io import load_prices
from src.estimation import fit_var1, covariance
from src.features import support_nu
from src.diagnostics import sign_test
from src.simulate import planted_universe
from src.reporting import Numbers, p_value, use_thesis_style, save_figure, ACCENT, CLOUD, INK, MUTED


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """Execute experiments/<name>.py as a module and return it."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP30 = _load("exp30_amortisation")          # node_features, fit_model (the pre-selection), oos_measure
EXP10 = EXP30.EXP10                          # quintiles: the relevance grades of lambdarank

# ---------------------------------------------------------------- parameters of exp38
# Kept here, not in config.py: for this experiment the author asked that no existing file be changed.
SEED38 = cfg.SEED + 33                       # 106, the first free stream after exp36's SEED + 32
# Basket size K (10 primary, 5 and 15 secondary), the two objectives, the budgets B in exact evaluations (each
# budget a separate run; the anytime curves and the evaluations to the hit come from the B_MAX runs)
K_MAIN = 10
K_SECONDARY = (5, 15)
OBJS = ("nu", "spread")
BUDGETS = (1000, 4000, 16000)
B_MAX = BUDGETS[-1]
# exp30's steps: decision day t = T_IN + (s - 1) T_OUT, estimation window the T_IN days before t, out-of-sample
# window the T_OUT days from t; training steps 1-20, step 21 a buffer (the windows overlap), test steps 22-41
TRAIN_STEPS = tuple(range(cfg.AMORT_TRAIN_STEPS[0], cfg.AMORT_TRAIN_STEPS[1] + 1))   # exp30's 1-20
FIT_STEPS = TRAIN_STEPS[:-4]                 # 1-16: models of the tuning
VAL_STEPS = TRAIN_STEPS[-4:]                 # 17-20: the internal validation
TEST_STEPS = tuple(range(cfg.AMORT_TEST_STEPS[0], cfg.AMORT_TEST_STEPS[1] + 1))      # exp30's 22-41
# Seeds per (window, method, configuration, budget): 5 on the test, 3 in the tuning
SEEDS_TEST, SEEDS_TUNE = 5, 3
# Normalised regret r = (f - f*) / (f_med - f*): f* the best known of the window (the long SA, every run on it and,
# on a training window, its records), f_med the median of MEDIAN_RANDOM random supports; 0 at the best known, 1 at
# the median random support
HIT = 0.01                                   # "hit": normalised regret <= 1%
LONG_RESTARTS, LONG_BUDGET, LONG_CHI0 = 5, 200_000, 0.3   # the long SA of the best known
MEDIAN_RANDOM = 1000                         # random supports of the regret's median
GRID_PHI = (0.01, 0.1, 0.4)                  # share of the budget for the greedy phase
GRID_PHI_WARM = (0.0, 0.01, 0.1, 0.4)        # method 5: 0 = no greedy, the previous best only
GRID_CHI0 = (0.05, 0.3, 0.8)                 # Ben-Ameur's target acceptance of the worse moves
GRID_M = (4, 16, 64)                         # proposals per evaluation of the filtered methods
GRID_KEEP = (30, 60, 120)                    # method 9: assets kept
# The two variants of each filter, chosen at the model level on validation: d of the analytical filter, the
# loss of LightGBM, k of the GraphSAGE graph
FILTER_VARIANTS = {"filter_an": (2, 3), "filter_lgbm": ("lambdarank", "regression"), "filter_sage": (10, 30)}
REC_SA_MOVES, REC_EVERY, REC_GROUP = 4000, 25, 32   # training records: SA moves, a group every 25, of 32 swaps
TOP_SUPPORTS = 1000                          # method 9's label: the best 1000 distinct supports
# Method 7's LightGBM: fixed parameters, no tuning
LGBM_FILTER = dict(num_leaves=31, learning_rate=0.05, min_child_samples=100, feature_fraction=0.8,
                   bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=SEED38, deterministic=True,
                   force_col_wise=True, num_threads=8, verbose=-1)
LGBM_FILTER_ROUNDS = cfg.LGBM_ROUNDS         # 300, as exp10
GNN_BATCH = 16384                            # records per gradient step
TORCH_THREADS = 8
# Evaluation counts of the anytime curves: about 60 integers log-spaced from 1 to B_MAX
GRID_LOG = np.unique(np.round(np.logspace(0, np.log10(B_MAX), 60)).astype(int))   # anytime curves
# Worker processes of the pool (the results do not depend on their number)
WORKERS = 14
# Planted control: N assets, half-life of the planted basket (days), universes, seeds per universe
PLANTED_N, PLANTED_HALF_LIFE, PLANTED_UNIVERSES = 30, 0.5, 5
PLANTED_SEEDS = 5
# The 12 methods in exp38's numbering (CODE: 1-12, part of the seeds); CLASSICAL: the candidates for S1's competitor;
# LEARNED: the two filters of S1 and S2; GNN_ARCH: the layers of each GNN filter
METHODS = ("random", "sa_random", "greedy_sa", "sa_elm", "warm", "filter_an", "filter_lgbm", "filter_sage", "presel",
           "filter_gcn", "filter_gat", "filter_perm")
CODE = {m: i + 1 for i, m in enumerate(METHODS)}
CLASSICAL = ("greedy_sa", "sa_elm", "warm", "filter_an")    # S1's competitors
LEARNED = ("filter_lgbm", "filter_sage")
GNN_ARCH = {"filter_sage": "sage", "filter_gcn": "gcn", "filter_gat": "gat", "filter_perm": "sage"}
# Letters-only names of the methods and budgets in the macros
TAGS = {"random": "random", "sa_random": "sarandom", "greedy_sa": "greedysa", "sa_elm": "saelm", "warm": "warm",
        "filter_an": "analytic", "filter_lgbm": "lgbm", "filter_sage": "sage", "presel": "presel",
        "filter_gcn": "gcn", "filter_gat": "gat", "filter_perm": "perm"}
BTAG = {1000: "one", 4000: "four", 16000: "sixteen"}
# Codes of the random streams: default_rng([SEED38, code, ...]) does not depend on the order of the loops
S_LONG, S_MEDIAN, S_RECORDS, S_TUNE, S_TEST, S_ELM, S_GNN, S_PERM, S_PLANTED, S_SECONDARY = range(10)


def seed(*parts):
    """The entropy of a random stream, [SEED38, *parts] for np.random.default_rng: a stream is named by its codes
    (stream, window, objective, ...), so it does not depend on the order of the loops or on the workers."""
    return [SEED38, *(int(x) for x in parts)]


def kcode(key):
    """Integer code of a window in the seeds: the step s of ("spx", s), 1000 + i for a simulated universe i."""
    return key[1] if key[0] == "spx" else 1000 + key[1]


def tstep(s):
    """Decision day of exp30's step s, a row index of the price panel: t = T_IN + (s - 1) T_OUT."""
    return cfg.T_IN + (s - 1) * cfg.T_OUT


def windows(X, s):
    """Step s's estimation window (the T_IN rows before the decision day) and out-of-sample window (the T_OUT
    rows from it) of the (T, N) panel X."""
    t = tstep(s)
    return X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]


def out_dir(tag):
    """Directory of the CSVs of a tag (created): results/ for main, results/exp38_<tag>/ otherwise."""
    d = cfg.RESULTS if tag == "main" else cfg.RESULTS / f"exp38_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(tag):
    """Directory of the cached stages of a tag (created): results/exp38_cache/<tag>/."""
    d = cfg.RESULTS / "exp38_cache" / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(tag, name, obj):
    """Pickle obj as <name>.pkl in the tag's cache."""
    with open(cache_dir(tag) / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load(tag, name):
    """The object cached as <name>.pkl in the tag's cache."""
    with open(cache_dir(tag) / f"{name}.pkl", "rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------- the process pool
def pool_run(tasks, shared, workers, log, label):
    """Run the tasks on `workers` processes (single-threaded BLAS); results in
    the order of the tasks, so nothing depends on the scheduling."""
    # One BLAS thread per worker: set in the environment the workers inherit, restored at the end
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    t0, out = time.perf_counter(), {}
    try:
        # shared (the payload: node features, models, embeddings, orders, simulated windows) is sent once per worker
        with ProcessPoolExecutor(workers, initializer=gs.worker_init, initargs=(shared,)) as ex:
            futs = {ex.submit(gs.run_task, t): t["id"] for t in tasks}
            step = max(1, len(tasks) // 10)
            for i, f in enumerate(as_completed(futs), start=1):
                out[futs[f]] = f.result()
                if i % step == 0 or i == len(tasks):
                    log(f"    {label}: {i}/{len(tasks)} tasks, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return [out[t["id"]] for t in tasks]


# ---------------------------------------------------------------- node features, graphs, references
def node_table(S_in):
    """exp30's 18 node features (9 raw, 9 percentile ranks) and their time."""
    t0 = time.perf_counter()
    F = EXP30.node_features(dict(S_in=S_in, R=np.diff(S_in, axis=0), n=S_in.shape[1]))
    return F, time.perf_counter() - t0


def reference_tasks(keys, K, top, label=""):
    """The long SA (LONG_RESTARTS restarts of LONG_BUDGET evaluations, the first
    from the full greedy, the others from random supports) and the median of
    MEDIAN_RANDOM random supports, per window and objective."""
    # Streams S_LONG (window, objective, K, restart) and S_MEDIAN (window, objective, K); top: keep the best `top`
    # distinct supports seen (the label of method 9), None on the windows that need no label
    tasks = []
    for key in keys:
        for o, obj in enumerate(OBJS):
            for r in range(LONG_RESTARTS):
                tasks.append(dict(id=("long", key, obj, K, r), kind="long", key=key, obj=obj, K=K, budget=LONG_BUDGET,
                                  start="greedy" if r == 0 else "random", chi0=LONG_CHI0, top=top,
                                  seed=seed(S_LONG, kcode(key), o, K, r)))
            tasks.append(dict(id=("median", key, obj, K), kind="median", key=key, obj=obj, K=K, n=MEDIAN_RANDOM,
                              seed=seed(S_MEDIAN, kcode(key), o, K)))
    return tasks


def collect_references(tasks, res):
    """Per (key, objective, K): the long SA's best and its runs, the median, the top supports."""
    ref = {}
    for t, r in zip(tasks, res):
        d = ref.setdefault((t["key"], t["obj"], t["K"]), dict(long=[], tops=[]))
        if t["kind"] == "median":
            d["median"] = r["median"]
        elif t["kind"] == "long":
            d["long"].append(dict(f=r["f"], support=r["support"], evals=r["evals"], seconds=r["seconds"]))
            if "top" in r:
                d["tops"].append(r["top"])
    # The best of the restarts (the first in their order if tied)
    for d in ref.values():
        i = int(np.argmin([x["f"] for x in d["long"]]))
        d["long_f"], d["long_s"] = d["long"][i]["f"], d["long"][i]["support"]
    return ref


def merge_tops(tops, size):
    """The `size` best distinct supports of several (supports, values) lists."""
    seen = {}
    for S, v in tops:
        for s, f in zip(S, v):
            k = tuple(s.tolist())
            if k not in seen or f < seen[k]:
                seen[k] = f
    # By value, ties by the support itself: a deterministic order
    items = sorted(seen.items(), key=lambda x: (x[1], x[0]))[:size]
    return np.array([k for k, _ in items], dtype=np.int64), np.array([f for _, f in items])


# ---------------------------------------------------------------- training records and the models
def stack_records(rec, steps, obj):
    """The records of the given steps for one objective as one table, groups
    renumbered so that they stay contiguous."""
    X, gain, grp, date, j_in, j_out, sup, gdate = [], [], [], [], [], [], [], []
    # Per move: features X, gain, group, date, asset in, asset out (-1 for an addition); per group: the support of
    # its state (sup, padded with -1 to one width) and its date (gdate); the group ids offset by the groups before
    off = 0
    for s in steps:
        r = rec[(("spx", s), obj)]
        X.append(r["X"]); gain.append(r["gain"]); grp.append(r["group"] + off)
        date.append(np.full(len(r["gain"]), s)); j_in.append(r["j_in"]); j_out.append(r["j_out"])
        sup.append(r["supports"]); gdate.append(np.full(len(r["supports"]), s))
        off += len(r["supports"])
    width = max(x.shape[1] for x in sup)
    sup = [np.pad(x, ((0, 0), (0, width - x.shape[1])), constant_values=-1) for x in sup]
    return dict(X=np.vstack(X), gain=np.concatenate(gain), group=np.concatenate(grp), date=np.concatenate(date),
                j_in=np.concatenate(j_in), j_out=np.concatenate(j_out), sup=np.vstack(sup), gdate=np.concatenate(gdate))


def subset(R, dates, perm_rng=None):
    """Rows of the given dates (group ids renumbered from 0); with perm_rng the
    gains are permuted within each date (the permutation control)."""
    keep = np.isin(R["date"], dates)
    gkeep = np.isin(R["gdate"], dates)
    # new[g]: the id of group g among the groups kept
    new = np.cumsum(gkeep) - 1
    out = dict(X=R["X"][keep], gain=R["gain"][keep].copy(), group=new[R["group"][keep]], date=R["date"][keep],
               j_in=R["j_in"][keep], j_out=R["j_out"][keep], sup=R["sup"][gkeep], gdate=R["gdate"][gkeep])
    if perm_rng is not None:
        for d in dates:
            i = np.flatnonzero(out["date"] == d)
            out["gain"][i] = out["gain"][perm_rng.permutation(i)]
    return out


def group_sizes(group):
    """Lengths of the runs of equal consecutive ids of `group` (the groups are contiguous), in order."""
    return np.diff(np.flatnonzero(np.r_[True, group[1:] != group[:-1], True]))


def group_spearman(score, gain, group, min_size=5):
    """Mean within-group Spearman between a filter's score and the realised gain
    (groups of at least min_size moves proposed at the same state): the model-level
    metric that picks each filter's variant."""
    # Rows a..b-1 of each contiguous group; a group where the gain or the score is constant has no Spearman
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    ends = np.r_[starts[1:], len(group)]
    rho = []
    for a, b in zip(starts, ends):
        if b - a >= min_size and np.ptp(gain[a:b]) > 0 and np.ptp(score[a:b]) > 0:
            rho.append(spearmanr(score[a:b], gain[a:b]).statistic)
    return float(np.mean(rho)) if rho else np.nan


def fit_lgbm_filter(R, loss):
    """LightGBM on the move features: lambdarank (relevance = quintile of the gain
    within the group of moves proposed together, exp10's quintiles) or L2
    regression on the gain. Fixed parameters (LGBM_FILTER)."""
    if loss == "regression":
        ds = lgb.Dataset(R["X"], R["gain"], feature_name=list(gs.FEATURE_NAMES))
        params = dict(LGBM_FILTER, objective="regression")
    else:
        sizes = group_sizes(R["group"])
        ds = lgb.Dataset(R["X"], EXP10.quintiles(R["gain"], sizes), group=sizes, feature_name=list(gs.FEATURE_NAMES))
        params = dict(LGBM_FILTER, objective="lambdarank")
    return lgb.train(params, ds, num_boost_round=LGBM_FILTER_ROUNDS)


def elm_data(refs, rec, steps, obj, K):
    """exp24's ELM inputs (greedy value, N, K) and target (greedy 'far': its regret
    against the best known above HIT), one row per training date."""
    X, y = [], []
    # The full greedy of each training window's records: its value, N = 345, K; far = normalised regret above HIT
    for s in steps:
        r, d = rec[(("spx", s), obj)], refs[(("spx", s), obj, K)]
        f_star, med = d["f_star"], d["median"]
        X.append([r["greedy_f"], 345.0, float(K)])
        y.append(float((r["greedy_f"] - f_star) / (med - f_star) > HIT))
    return np.array(X), np.array(y)


def ranker_labels(top_s, best_s, n):
    """exp30's node label with the best TOP_SUPPORTS distinct supports seen in place
    of the best 1% of an enumeration: share holding the asset, plus 1 in the best known."""
    y = np.bincount(top_s.ravel(), minlength=n) / len(top_s)
    y[np.asarray(best_s)] += 1.0
    return y


# ---------------------------------------------------------------- GNN filters (torch, main process only)
_GNN = {}


def gnn_classes():
    """MoveGNN and the masked GAT, built once (exp18's layers imported)."""
    # torch is imported here, in the main process only; the classes are cached in _GNN
    if _GNN:
        return _GNN
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    EXP18 = _load("exp18_gnn")
    P = cfg.GNN_PARAMS

    class MaskedGAT(EXP18.EdgeGAT):
        """exp18's edge-feature attention restricted to the graph's edges (and the node itself)."""

        def forward(self, H, b):
            """H (B, N, d) -> (B, N, heads x dh): per head, attention logits a_src.Wh_i + a_dst.Wh_j + We(edge_ij),
            leaky ReLU, -inf off the graph (b["mask"]), softmax over the neighbours j."""
            B, N, _ = H.shape
            Wh = self.W(H).view(B, N, self.h, self.dh)
            e = ((Wh * self.a_src).sum(-1)[:, :, None, :] + (Wh * self.a_dst).sum(-1)[:, None, :, :]
                 + self.We(b["edge"]))
            e = F.leaky_relu(e, 0.2).masked_fill(~b["mask"][..., None], float("-inf"))
            alpha = torch.softmax(e, dim=2)
            return torch.einsum("bijh,bjhd->bihd", alpha, Wh).reshape(B, N, -1)

    class MoveGNN(nn.Module):
        """Node embeddings by exp18's GCN / GraphSAGE layers (one relation) or the
        masked GAT; move score = MLP([h_in, h_out, mean of h over S_m, scalars])."""

        def __init__(self, arch, d_node, n_scalar):
            """arch "gcn", "sage" or "gat"; d_node node inputs (18); n_scalar move features (N_FEATURES).
            cfg.GNN_PARAMS: layers, hidden units, heads, dropout."""
            super().__init__()
            h, self.arch = P["hidden"], arch
            dims = [d_node] + [h] * P["layers"]
            self.layers = nn.ModuleList([MaskedGAT(dims[i], h, P["heads"], edge_dim=1) if arch == "gat"
                                         else EXP18.Relational(arch, dims[i], h, n_rel=1) for i in range(P["layers"])])
            self.drop = nn.Dropout(P["dropout"])
            self.head = nn.Sequential(nn.Linear(3 * h + n_scalar, h), nn.ReLU(), nn.Dropout(P["dropout"]), nn.Linear(h, 1))

        def embed(self, b):
            """(N, hidden) node embeddings of one window (b holds a batch of one graph): each layer, ReLU (ELU
            for the GAT), dropout."""
            H = b["nodes"]
            for layer in self.layers:
                H = self.drop(F.elu(layer(H, b)) if self.arch == "gat" else F.relu(layer(H, b)))
            return H[0]

        def score(self, H, j_in, j_out, hsum, k, X):
            """Score of each move: the head on [h of the asset in, h of the asset out (0 for an addition, j_out = -1),
            mean of h over the support without the asset out, the move's scalars X]; hsum, k: the sum of h over
            each move's support and its size."""
            swap = (j_out >= 0).float()
            h_out = H[j_out.clamp(min=0)] * swap[:, None]
            pool = (hsum - h_out) / (k - swap)[:, None]
            return self.head(torch.cat([H[j_in], h_out, pool, X], dim=1))[:, 0]

    _GNN.update(torch=torch, MoveGNN=MoveGNN)
    return _GNN


def knn_graph(absC, k):
    """Each asset joined to its k neighbours by |correlation| of the daily returns,
    symmetrised (an edge if either end chose it); weights |corr|."""
    # The node itself excluded (-inf on the diagonal); stable sort, so ties go to the lower index
    A = absC.copy()
    np.fill_diagonal(A, -np.inf)
    nb = np.argsort(-A, axis=1, kind="stable")[:, :k]
    M = np.zeros_like(absC, dtype=bool)
    M[np.arange(len(A))[:, None], nb] = True
    return M | M.T


def graph_batch(F18, absC, Cr, k, stats):
    """exp18's tensors for one date, one relation: GCN (symmetric normalisation
    with self loops), SAGE (row-normalised weights), GAT (mask with self loops,
    signed correlation as the edge feature)."""
    torch = gnn_classes()["torch"]
    M = knn_graph(absC, k)
    W = np.where(M, absC, 0.0)
    n = len(W)
    Wl = W + np.eye(n)
    d = 1 / np.sqrt(Wl.sum(-1))
    rs = W.sum(-1, keepdims=True)
    # float32 tensors with a batch axis of one (and a relation axis for gcn and sage); node inputs standardised
    t = lambda x: torch.tensor(x, dtype=torch.float32)
    return dict(nodes=t((F18 - stats["n_mu"]) / stats["n_sd"])[None],
                gcn=t(d[:, None] * Wl * d[None, :])[None, None],
                sage=t(np.divide(W, rs, out=np.zeros_like(W), where=rs > 0))[None, None],
                edge=t(np.where(M, Cr, 0.0)[..., None])[None],
                mask=torch.tensor(M | np.eye(n, dtype=bool))[None])


def gnn_data(R, nodes, ctxs, k, stats, loss):
    """Per date: the graph tensors, the standardised scalars, the target and
    the groups of the ranking loss (padded, sizes >= 2)."""
    torch = gnn_classes()["torch"]
    out = {}
    for d in np.unique(R["date"]):
        i = np.flatnonzero(R["date"] == d)
        key = ("spx", int(d))
        c = ctxs[key]
        # Standardised scalars (missing values to 0), the date's groups renumbered from 0 (loc) and their supports
        X = np.nan_to_num((R["X"][i] - stats["x_mu"]) / stats["x_sd"])
        g = R["group"][i]
        gi = np.flatnonzero(R["gdate"] == d)
        sup = R["sup"][gi]
        loc = g - gi[0]
        y = R["gain"][i]
        # The padding of the supports (-1) points to row N, a zero row appended to the embeddings, so it adds
        # nothing to the sums of h; k = the true size of each support
        item = dict(b=graph_batch(nodes[key], c.absCr, c.Cr, k, stats), X=torch.tensor(X, dtype=torch.float32),
                    j_in=torch.tensor(R["j_in"][i]), j_out=torch.tensor(R["j_out"][i]), grp=torch.tensor(loc),
                    sup=torch.tensor(np.where(sup >= 0, sup, len(c.Gd))), k=torch.tensor((sup >= 0).sum(1), dtype=torch.float32),
                    y=torch.tensor((y - stats["y_mu"]) / stats["y_sd"], dtype=torch.float32))
        if loss == "lambdarank":
            # ListNet's targets: the relevance grades of lambdarank (quintile of the gain within its group, exp10)
            sizes = group_sizes(loc)
            starts = np.r_[0, np.cumsum(sizes)[:-1]]
            rel = EXP10.quintiles(y, sizes).astype(float)
            ranked = [(a, n) for a, n in zip(starts, sizes) if n >= 2]
            # Groups sorted by size, cut into chunks of about GNN_BATCH moves, padded inside a chunk
            ranked.sort(key=lambda x: (x[1], x[0]))
            chunks, cur, tot = [], [], 0
            for a, n in ranked:
                cur.append((a, n)); tot += n
                if tot >= GNN_BATCH:
                    chunks.append(cur); cur, tot = [], 0
            if cur:
                chunks.append(cur)
            item["rank_chunks"] = []
            # One chunk: (rows of the moves (groups, L), mask of the real entries, relevance grades), padding at 0
            for ch in chunks:
                L = max(n for _, n in ch)
                idx = np.full((len(ch), L), -1)
                for r, (a, n) in enumerate(ch):
                    idx[r, :n] = np.arange(a, a + n)
                item["rank_chunks"].append((torch.tensor(np.where(idx >= 0, idx, 0)), torch.tensor(idx >= 0),
                                            torch.tensor(np.where(idx >= 0, rel[np.where(idx >= 0, idx, 0)], 0.0),
                                                         dtype=torch.float32)))
        out[int(d)] = item
    return out


def gnn_loss(model, item, loss, rng=None):
    """Mean loss over the batches of one date (one gradient step each if rng is given)."""
    torch = gnn_classes()["torch"]
    # Batches: regression, GNN_BATCH moves (shuffled when training); ListNet, the chunks of groups (in shuffled order)
    if loss == "regression":
        n = len(item["y"])
        order = rng.permutation(n) if rng is not None else np.arange(n)
        batches = [torch.tensor(order[a:a + GNN_BATCH]) for a in range(0, n, GNN_BATCH)]
    else:
        batches = list(range(len(item["rank_chunks"])))
        if rng is not None:
            batches = [batches[i] for i in rng.permutation(len(batches))]
    losses = []
    # The embeddings are recomputed for every batch: each batch is one gradient step through the whole graph
    for bi in batches:
        H = model.embed(item["b"])
        hsum = torch.cat([H, torch.zeros(1, H.shape[1])])[item["sup"]].sum(1)
        if loss == "regression":
            sc = model.score(H, item["j_in"][bi], item["j_out"][bi], hsum[item["grp"][bi]], item["k"][item["grp"][bi]],
                             item["X"][bi])
            L = ((sc - item["y"][bi]) ** 2).mean()
        else:
            idx, mask, rel = item["rank_chunks"][bi]
            flat = idx[mask]
            sc_flat = model.score(H, item["j_in"][flat], item["j_out"][flat], hsum[item["grp"][flat]],
                                  item["k"][item["grp"][flat]], item["X"][flat])
            sc = torch.full(idx.shape, float("-inf"))
            sc[mask] = sc_flat
            # ListNet: cross-entropy of the score's softmax against the softmax of the relevance grades
            target = torch.softmax(rel.masked_fill(~mask, float("-inf")), dim=1)
            logp = torch.log_softmax(sc, dim=1).masked_fill(~mask, 0.0)
            L = -(target * logp).sum(1).mean()
        # Training if rng is given; otherwise the loss is only evaluated (validation)
        if rng is not None:
            model.opt.zero_grad()
            L.backward()
            model.opt.step()
        losses.append(L.item())
    return float(np.mean(losses))


def fit_gnn(arch, data_fit, data_val, loss, sd, epochs=None, log=print):
    """Adam, exp18's hyperparameters (GNN_PARAMS); early stopping on data_val
    (patience) unless a fixed number of epochs is given; the best state restored."""
    G = gnn_classes()
    torch, P = G["torch"], cfg.GNN_PARAMS
    # sd seeds torch (initialisation, dropout) and the order of the dates and batches in each epoch
    torch.manual_seed(sd)
    rng = np.random.default_rng(sd)
    any_item = next(iter(data_fit.values()))
    model = G["MoveGNN"](arch, any_item["b"]["nodes"].shape[-1], any_item["X"].shape[1])
    model.opt = torch.optim.Adam(model.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    best, state, wait, best_epoch = np.inf, None, 0, 0
    n_epochs = epochs or P["max_epochs"]
    for epoch in range(1, n_epochs + 1):
        model.train()
        for d in rng.permutation(sorted(data_fit)):
            gnn_loss(model, data_fit[int(d)], loss, rng)
        # A fixed number of epochs (the final refit): no validation, the last state kept
        if epochs is not None:
            continue
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([gnn_loss(model, it, loss) for it in data_val.values()]))
        if vl < best:
            best, wait, best_epoch, state = vl, 0, epoch, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= P["patience"]:
                break
    if state is not None:
        model.load_state_dict(state)
    model.eval()
    return model, dict(best_epoch=best_epoch if epochs is None else epochs, val_loss=best, stop_epoch=epoch)


def gnn_scores(model, item):
    """Scores of a date's records by the torch model (the model-level metric, the numpy check)."""
    torch = gnn_classes()["torch"]
    with torch.no_grad():
        H = model.embed(item["b"])
        hsum = torch.cat([H, torch.zeros(1, H.shape[1])])[item["sup"]].sum(1)
        return model.score(H, item["j_in"], item["j_out"], hsum[item["grp"]], item["k"][item["grp"]], item["X"]).numpy()


def export_gnn(model, stats):
    """The head as numpy arrays (gs.GNNFilter) plus the scalar standardisation."""
    lin1, lin2 = model.head[0], model.head[3]
    f = lambda x: x.detach().numpy().astype(np.float64)
    return dict(W1=f(lin1.weight), b1=f(lin1.bias), W2=f(lin2.weight), b2=f(lin2.bias),
                mu=stats["x_mu"], sd=stats["x_sd"])


def gnn_embed(model, F18, c, k, stats):
    """(N, hidden) node embeddings of one window and their time."""
    torch = gnn_classes()["torch"]
    t0 = time.perf_counter()
    with torch.no_grad():
        H = model.embed(graph_batch(F18, c.absCr, c.Cr, k, stats)).numpy().astype(np.float64)
    return H, time.perf_counter() - t0


def gnn_stats(R, nodes, dates):
    """Standardisation of the node inputs, the move features and the gain: training dates only."""
    Fn = np.vstack([nodes[("spx", d)] for d in dates])
    x_mu, x_sd = np.nanmean(R["X"], 0), np.nanstd(R["X"], 0)
    x_sd = np.where(np.isfinite(x_sd) & (x_sd > 0), x_sd, 1.0)
    x_mu = np.where(np.isfinite(x_mu), x_mu, 0.0)
    n_sd = Fn.std(0)
    return dict(n_mu=Fn.mean(0), n_sd=np.where(n_sd > 0, n_sd, 1.0), x_mu=x_mu, x_sd=x_sd,
                y_mu=R["gain"].mean(), y_sd=R["gain"].std())


def train_gnn(arch, R_all, nodes, ctxs, k, loss, stage_seed, log, perm=False):
    """Fit on FIT_STEPS with early stopping on VAL_STEPS; then, for the final
    model, refit on every training step for the best epoch count."""
    torch = gnn_classes()["torch"]
    torch.set_num_threads(TORCH_THREADS)
    torch.use_deterministic_algorithms(True)
    # The permutation control: the gains permuted within each date (stream S_PERM), on the fit and validation sets
    prng = np.random.default_rng(seed(S_PERM, stage_seed)) if perm else None
    R_fit = subset(R_all, FIT_STEPS, prng)
    R_val = subset(R_all, VAL_STEPS, prng)
    # Standardisation from the fitting dates only; the torch seed drawn from the stream S_GNN (stage_seed, 1)
    stats = gnn_stats(R_fit, nodes, FIT_STEPS)
    t0 = time.perf_counter()
    m1, lg1 = fit_gnn(arch, gnn_data(R_fit, nodes, ctxs, k, stats, loss), gnn_data(R_val, nodes, ctxs, k, stats, loss),
                      loss, int(np.random.SeedSequence(seed(S_GNN, stage_seed, 1)).generate_state(1)[0]))
    t1 = time.perf_counter() - t0
    return m1, lg1, stats, R_val, t1


def refit_gnn(arch, R_all, nodes, ctxs, k, loss, epochs, stage_seed, perm=False):
    """The final GNN: refitted on every training step (TRAIN_STEPS) for a fixed number of epochs (train_gnn's best
    epoch), standardisation from those steps, torch seed from the stream S_GNN (stage_seed, 2); perm as train_gnn.
    Returns the model, its standardisation and its seconds."""
    torch = gnn_classes()["torch"]
    torch.set_num_threads(TORCH_THREADS)
    prng = np.random.default_rng(seed(S_PERM, stage_seed)) if perm else None
    R = subset(R_all, TRAIN_STEPS, prng)
    stats = gnn_stats(R, nodes, TRAIN_STEPS)
    t0 = time.perf_counter()
    m, lg = fit_gnn(arch, gnn_data(R, nodes, ctxs, k, stats, loss), None, loss,
                    int(np.random.SeedSequence(seed(S_GNN, stage_seed, 2)).generate_state(1)[0]), epochs=epochs)
    return m, stats, time.perf_counter() - t0


# ---------------------------------------------------------------- method specs and runs
def specs(method, obj, budget, chi_star, models):
    """Every configuration of a method at one budget: list of (cfg id, spec).
    models: the keys of the stage's models (strings in the worker payload)."""
    stage = models["stage"]
    if method == "random":
        return [("-", dict(method="random"))]
    if method == "sa_random":
        return [(f"chi{x}", dict(method=method, phi=0.0, chi0=x)) for x in GRID_CHI0]
    if method == "greedy_sa":
        return [(f"phi{p}_chi{x}", dict(method=method, phi=p, chi0=x)) for p in GRID_PHI for x in GRID_CHI0]
    # Methods 4-12: the chi0 chosen for method 3 at the same objective and budget
    chi = chi_star[(obj, budget)]
    if method == "sa_elm":
        return [(f"phi{p}", dict(method=method, phi=p, chi0=chi, elm=("elm", obj, stage))) for p in GRID_PHI]
    if method == "warm":
        return [(f"phi{p}", dict(method=method, phi=p, chi0=chi)) for p in GRID_PHI_WARM]
    if method == "presel":
        return [(f"keep{P}_phi{p}", dict(method=method, phi=p, chi0=chi, keep=P, ranker=("ranker", obj, stage)))
                for P in GRID_KEEP for p in GRID_PHI]
    # The filter: the analytical one with the d chosen, or the key of the stage's model in the worker payload
    filt = {"filter_an": ("an", models["an_d"][obj]),
            "filter_lgbm": ("lgbm", ("lgbm", obj, stage)),
            "filter_sage": ("gnn", ("sage", obj, stage)), "filter_gcn": ("gnn", ("gcn", obj, stage)),
            "filter_gat": ("gnn", ("gat", obj, stage)), "filter_perm": ("gnn", ("perm", obj, stage))}[method]
    return [(f"m{m}_phi{p}", dict(method=method, phi=p, m=m, chi0=chi, filter=filt)) for m in GRID_M for p in GRID_PHI]


def run_tasks(stage, keys, methods, budgets, n_seeds, K, chi_star, models, stream, chosen=None, chain_steps=None):
    """Tasks for the pool: one per (window, objective, method, cfg) with every
    budget and seed; method 5 as chains over consecutive windows. chosen: the
    cfg per (method, objective, budget) (else every cfg of the grid)."""
    # Seeds: default_rng([SEED38, stream, window, objective, K, method code, budget index, seed index]); they do not
    # depend on the configuration, so every configuration of a method sees the same random streams
    tasks = []
    for o, obj in enumerate(OBJS):
        for method in methods:
            for b_i, budget in enumerate(budgets):
                cfgs = specs(method, obj, budget, chi_star, models)
                if chosen is not None:
                    # GCN, GAT and the permutation control take GraphSAGE's chosen configuration
                    src = "filter_sage" if method in ("filter_gcn", "filter_gat", "filter_perm") else method
                    want = chosen[(src, obj, budget)]
                    cfgs = [(c_id, sp) for c_id, sp in cfgs if c_id == want]
                for c_i, (c_id, sp) in enumerate(cfgs):
                    for sd_i in range(n_seeds):
                        # Method 5: one task per (cfg, budget, seed), a chain over chain_steps, each step started
                        # from the previous step's best support and run with its own seed
                        if method == "warm":
                            tasks.append(dict(
                                id=(stage, "chain", obj, K, method, c_id, budget, sd_i), kind="chain", key=None,
                                obj=obj, K=K, spec=sp, budget=budget, steps=chain_steps,
                                seed_of={s: seed(stream, s, o, K, CODE[method], b_i, sd_i) for s in chain_steps},
                                meta=dict(method=method, cfg=c_id, budget=budget, seed=sd_i)))
                            continue
                        for key in keys:
                            tid = (stage, key, obj, K, method, c_id)
                            tasks.append(dict(id=tid + (budget, sd_i), kind="runs", key=key, obj=obj, K=K,
                                              runs=[(sp, budget, seed(stream, kcode(key), o, K, CODE[method], b_i, sd_i))],
                                              meta=dict(method=method, cfg=c_id, budget=budget, seed=sd_i)))
    return merge_run_tasks(tasks)


def merge_run_tasks(tasks):
    """Joins the single runs of one (window, objective, method, cfg) into one task."""
    # id[:6] = (stage, key, obj, K, method, cfg): every budget and seed of one cell in one task, in their order
    out, idx = [], {}
    for t in tasks:
        if t["kind"] != "runs":
            out.append(t)
            continue
        k = t["id"][:6]
        if k not in idx:
            idx[k] = len(out)
            out.append(dict(t, id=k, runs=[], metas=[]))
        out[idx[k]]["runs"] += t["runs"]
        out[idx[k]]["metas"].append(t["meta"])
    return out


def longest_first(tasks):
    """Chains, then the filtered methods, then the rest (a stable sort): the slowest tasks start first."""
    def rank(t):
        """0 for a chain, 1 for a filtered method, 2 for the rest."""
        m = t["meta"]["method"] if t["kind"] == "chain" else t["metas"][0]["method"]
        return 0 if t["kind"] == "chain" else (1 if m.startswith("filter_") else 2)
    return sorted(tasks, key=rank)


def run_rows(tasks, res, keep_first=None):
    """One row per run (and its improvement events), from the pool's results."""
    rows, events = [], []
    for t, r in zip(tasks, res):
        if t["kind"] == "chain":
            # keep_first: the steps of a chain before it (its cold start) are not scored
            for x in r["runs"]:
                if keep_first is not None and x["step"] < keep_first:
                    continue
                rows.append(dict(key=("spx", x["step"]), obj=t["obj"], K=t["K"], **t["meta"],
                                 **{k: x[k] for k in ("f", "evals", "seconds", "launched", "start_f")},
                                 support=" ".join(map(str, x["support"]))))
                events.append(x["events"])
        elif t["kind"] == "runs":
            for meta, x in zip(t["metas"], r["runs"]):
                rows.append(dict(key=t["key"], obj=t["obj"], K=t["K"], **meta,
                                 **{k: x[k] for k in ("f", "evals", "seconds", "launched", "start_f")},
                                 support=" ".join(map(str, x["support"]))))
                events.append(x["events"])
    return rows, events


def score_runs(rows, events, refs):
    """Best known per window and objective (the long SA and every run), the
    normalised regret of each run, the evaluations and seconds to the first hit
    (censored at the budget), the anytime regret on GRID_LOG."""
    budget_max = B_MAX
    D = pd.DataFrame(rows)
    # f* of each (window, objective, K): every run given here, the long SA and, on a training window, the records
    fstar = {}
    for (key, obj, K), g in D.groupby(["key", "obj", "K"], sort=False):
        d = refs[(key, obj, K)]
        fstar[(key, obj, K)] = min(g.f.min(), d["long_f"], d.get("records_best", np.inf))
    D["f_star"] = [fstar[(k, o, K)] for k, o, K in zip(D.key, D.obj, D.K)]
    D["median"] = [refs[(k, o, K)]["median"] for k, o, K in zip(D.key, D.obj, D.K)]
    D["regret"] = (D.f - D.f_star) / (D["median"] - D.f_star)
    # The hit: the first improvement event (evaluation index, best value so far, seconds) with r <= HIT
    thr = D.f_star + HIT * (D["median"] - D.f_star)
    e_hit, s_hit, grid = [], [], []
    for ev, t, B, f in zip(events, thr, D.budget, D.f_star):
        ok = np.flatnonzero(ev[:, 1] <= t) if len(ev) else np.array([], int)
        e_hit.append(ev[ok[0], 0] if len(ok) else np.nan)
        s_hit.append(ev[ok[0], 2] if len(ok) else np.nan)
        if B == budget_max:
            # best-so-far after each evaluation count of the grid
            pos = np.searchsorted(ev[:, 0], GRID_LOG, side="right") - 1 if len(ev) else np.full(len(GRID_LOG), -1)
            grid.append(np.where(pos >= 0, ev[np.maximum(pos, 0), 1] if len(ev) else np.inf, np.inf))
        else:
            grid.append(None)
    D["evals_hit"], D["seconds_hit"] = e_hit, s_hit
    # A run never hit counts its budget (evaluations) and its whole time (seconds)
    D["hit"] = np.isfinite(D.evals_hit)
    D["evals_hit_c"] = np.where(D.hit, D.evals_hit, D.budget)          # censored at the budget
    D["seconds_hit_c"] = np.where(D.hit, D.seconds_hit, D.seconds)
    return D, grid, fstar


def choose_configs(D):
    """Per (method, objective, budget): B < B_MAX, lowest mean regret over the
    validation windows and seeds; B_MAX, lowest median (over windows) of the
    median over seeds of the evaluations to the hit, censored; ties: lower mean
    regret, then the first in the grid."""
    chosen, table = {}, []
    for (method, obj, budget), g in D.groupby(["method", "obj", "budget"], sort=False):
        # The configurations in the order of the grid (grid_pos breaks the last ties)
        order = list(dict.fromkeys(g.cfg))
        rows = []
        for i, c_id in enumerate(order):
            h = g[g.cfg == c_id]
            # Per window the median over seeds of the censored evaluations to the hit, then the median over windows
            med_hit = h.groupby("key").evals_hit_c.median().median()
            rows.append(dict(method=method, obj=obj, budget=budget, cfg=c_id, grid_pos=i, regret=h.regret.mean(),
                             evals_hit=med_hit, hit_share=h.hit.mean()))
        T = pd.DataFrame(rows)
        if budget < B_MAX:
            T = T.sort_values(["regret", "grid_pos"], kind="stable")
        else:
            T = T.sort_values(["evals_hit", "regret", "grid_pos"], kind="stable")
        chosen[(method, obj, budget)] = T.cfg.iloc[0]
        T["chosen"] = T.cfg == T.cfg.iloc[0]
        table.append(T)
    return chosen, pd.concat(table, ignore_index=True)


def per_date(D, method, obj, budget, col, how="median"):
    """Per window: the median (or mean) over the seeds of one column."""
    g = D[(D.method == method) & (D.obj == obj) & (D.budget == budget)]
    s = g.groupby("key", sort=True)[col]
    return s.median() if how == "median" else s.mean()


def only_chosen(D, chosen):
    """The runs of the chosen configuration of each (method, objective, budget)."""
    # GCN, GAT and the permutation control are run at GraphSAGE's chosen configuration
    keep = [chosen.get(("filter_sage" if m in ("filter_gcn", "filter_gat", "filter_perm") else m, o, b)) == c
            for m, o, b, c in zip(D.method, D.obj, D.budget, D.cfg)]
    return D[np.array(keep, dtype=bool)]


def best_classical(D, chosen):
    """S1's competitor: among CLASSICAL at B_MAX (chosen configurations), the lowest
    median over windows of the median over seeds of the evaluations to the hit (ties: mean regret)."""
    D = only_chosen(D, chosen)
    out = {}
    for obj in OBJS:
        rows = []
        for m in CLASSICAL:
            e = per_date(D, m, obj, B_MAX, "evals_hit_c").median()
            r = D[(D.method == m) & (D.obj == obj) & (D.budget == B_MAX)].regret.mean()
            rows.append((e, r, CLASSICAL.index(m), m))
        # Sorted by evaluations to the hit, then mean regret, then the order of CLASSICAL
        out[obj] = sorted(rows)[0][3]
    return out


# ---------------------------------------------------------------- stage: training dates
def stage_train(tag, workers, log=print):
    """The training stage, steps 1-20 only (no test window is touched): references (long SA, median of random
    supports) and training records; the tuning models fitted on 1-16 and the filter variants chosen on 17-20;
    the tuning of every method's configuration on 17-20; the final models on 1-20. Caches train and final_models,
    writes exp38_tuning.csv and exp38_tuning_runs.csv; returns the cached dict."""
    t_all = time.perf_counter()
    X = load_prices().values
    K = K_MAIN
    keys = [("spx", s) for s in TRAIN_STEPS]
    nodes, t_node, ctxs = {}, {}, {}
    # Per window: exp30's 18 node features; the context of the move features takes the 9 percentile ranks (9-17)
    for key in keys:
        S_in, _ = windows(X, key[1])
        nodes[key], t_node[key] = node_table(S_in)
        ctxs[key] = gs.Context(S_in, "nu", nodes[key][:, 9:])
    log(f"  node features of {len(keys)} training windows: median {np.median(list(t_node.values())):.2f} s", flush=True)
    sp = local_nu_check()
    log(f"  local nu vs part one's nu (N = {cfg.N_ASSETS}, K = {cfg.K}, exp04's universe 1, steps 1-20, "
        f"{LOCAL_CHECK_N} random supports each): Spearman median {np.median(sp):+.3f} [{np.min(sp):+.3f}, {np.max(sp):+.3f}]")
    # The workers' payload: node features per window, then the stage's models, embeddings and pre-selection orders
    shared = dict(node={k: v[:, 9:] for k, v in nodes.items()}, models={}, emb={}, order={}, sim={})

    # ---- references and records on the training windows
    log(f"\n=================== references and training records, steps {TRAIN_STEPS[0]}-{TRAIN_STEPS[-1]}", flush=True)
    rtasks = reference_tasks(keys, K, TOP_SUPPORTS)
    # Records (gs.record_runs): per window and objective a full greedy and two classical SA runs, whose evaluated
    # moves (features, gain) train the learned filters; stream S_RECORDS (step, objective)
    ctasks = [dict(id=("records", key, obj), kind="records", key=key, obj=obj, K=K, chi0=LONG_CHI0, sa_moves=REC_SA_MOVES,
                   every=REC_EVERY, group=REC_GROUP, top=TOP_SUPPORTS, seed=seed(S_RECORDS, key[1], o))
              for key in keys for o, obj in enumerate(OBJS)]
    res = pool_run(rtasks + ctasks, shared, workers, log, "references + records")
    refs = collect_references(rtasks, res[:len(rtasks)])
    rec = {(t["key"], t["obj"]): r for t, r in zip(ctasks, res[len(rtasks):])}
    # f* of a training window before the tuning: the lower of the long SA and the records; best_s its support;
    # top_s the best TOP_SUPPORTS distinct supports of both (method 9's label)
    for (key, obj), r in rec.items():
        d = refs[(key, obj, K)]
        d["records_best"], d["records_evals"] = r["best"], r["evals"]
        d["f_star"] = min(d["long_f"], r["best"])
        d["best_s"] = d["long_s"] if d["long_f"] <= r["best"] else r["best_s"].tolist()
        d["top_s"], _ = merge_tops(d["tops"] + [r["top"]], TOP_SUPPORTS)
    # Moves and evaluations of the records: the amortised cost of methods 7 and 8 (the payback)
    n_rec = {obj: sum(len(rec[(k, obj)]["gain"]) for k in keys) for obj in OBJS}
    e_rec = {obj: sum(rec[(k, obj)]["evals"] for k in keys) for obj in OBJS}
    log("  records: " + "; ".join(f"{o} {n_rec[o]:,} moves, {e_rec[o]:,} evaluations" for o in OBJS))

    # ---- models of the tuning (fitted on FIT_STEPS) and the filter variants
    log(f"\n=================== models of the tuning: fitted on {FIT_STEPS[0]}-{FIT_STEPS[-1]}, "
        f"validation {VAL_STEPS[0]}-{VAL_STEPS[-1]}", flush=True)
    R_all = {obj: stack_records(rec, TRAIN_STEPS, obj) for obj in OBJS}
    tune = dict(stage="tune", an_d={})
    variant_rows, model_times = [], []
    for obj in OBJS:
        R_fit, R_val = subset(R_all[obj], FIT_STEPS), subset(R_all[obj], VAL_STEPS)
        Fi = {n: i for i, n in enumerate(gs.FEATURE_NAMES)}
        # Method 6: d = 2 or 3, from the stored analytical estimates of the validation moves
        for d in FILTER_VARIANTS["filter_an"]:
            rho = group_spearman(-R_val["X"][:, Fi[f"est{d}"]], R_val["gain"], R_val["group"])
            variant_rows.append(dict(obj=obj, method="filter_an", variant=d, spearman=rho))
        # Method 7: lambdarank or regression
        for loss in FILTER_VARIANTS["filter_lgbm"]:
            t0 = time.perf_counter()
            mdl = fit_lgbm_filter(R_fit, loss)
            model_times.append(dict(stage="tune", model=f"lgbm_{loss}", obj=obj, seconds=time.perf_counter() - t0))
            rho = group_spearman(mdl.predict(R_val["X"]), R_val["gain"], R_val["group"])
            variant_rows.append(dict(obj=obj, method="filter_lgbm", variant=loss, spearman=rho))
            tune.setdefault("lgbm_models", {})[(obj, loss)] = mdl.model_to_string()
    V = pd.DataFrame(variant_rows)
    # The variant with the highest validation Spearman (stable sort: ties to the first of FILTER_VARIANTS)
    pick = lambda m, o: V[(V.method == m) & (V.obj == o)].sort_values("spearman", ascending=False, kind="stable").variant.iloc[0]
    tune["an_d"] = {o: int(pick("filter_an", o)) for o in OBJS}
    tune["loss"] = {o: pick("filter_lgbm", o) for o in OBJS}
    for obj in OBJS:
        shared["models"][("lgbm", obj, "tune")] = tune["lgbm_models"][(obj, tune["loss"][obj])]
    # Method 8: k of the graph, with method 7's loss
    # (stage seed of each fit: 100 x method code + k + 10 x objective index)
    gnn_tune = {}
    for obj in OBJS:
        for k in FILTER_VARIANTS["filter_sage"]:
            m1, lg1, stats, R_val, t1 = train_gnn("sage", R_all[obj], nodes, ctxs, k, tune["loss"][obj], CODE["filter_sage"] * 100 + k + 10 * OBJS.index(obj), log)
            data_val = gnn_data(R_val, nodes, ctxs, k, stats, tune["loss"][obj])
            sc = np.concatenate([gnn_scores(m1, data_val[d]) for d in sorted(data_val)])
            rho = group_spearman(sc, R_val["gain"], R_val["group"])
            variant_rows.append(dict(obj=obj, method="filter_sage", variant=k, spearman=rho, **lg1))
            model_times.append(dict(stage="tune", model=f"sage_k{k}", obj=obj, seconds=t1))
            gnn_tune[(obj, k)] = (m1, lg1, stats)
            log(f"  {obj}: GraphSAGE k = {k}: best epoch {lg1['best_epoch']} (stop {lg1['stop_epoch']}), "
                f"validation Spearman {rho:+.3f}, {t1:.0f} s", flush=True)
    V = pd.DataFrame(variant_rows)
    tune["k"] = {o: int(pick("filter_sage", o)) for o in OBJS}
    # The chosen GraphSAGE of the tuning in the payload: its numpy head and the embeddings of every training window
    for obj in OBJS:
        m1, lg1, stats = gnn_tune[(obj, tune["k"][obj])]
        shared["models"][("sage", obj, "tune")] = export_gnn(m1, stats)
        for key in [("spx", s) for s in TRAIN_STEPS]:
            shared["emb"][(("sage", obj, "tune"), key)] = gnn_embed(m1, nodes[key], ctxs[key], tune["k"][obj], stats)[0]
    # numpy head against torch on validation moves
    # (the first 500 moves of the first validation date; ps = position of the asset out in the support, -1 to add)
    gap = 0.0
    for obj in OBJS:
        m1, lg1, stats = gnn_tune[(obj, tune["k"][obj])]
        R_val = subset(R_all[obj], VAL_STEPS)
        dv = gnn_data(R_val, nodes, ctxs, tune["k"][obj], stats, tune["loss"][obj])
        d0 = sorted(dv)[0]
        i = np.flatnonzero(R_val["date"] == d0)[:500]
        head = shared["models"][("sage", obj, "tune")]
        emb = shared["emb"][(("sage", obj, "tune"), ("spx", d0))]
        tor = gnn_scores(m1, dv[d0])[:500]
        num = []
        for r in i:
            g = R_val["group"][r]
            s = R_val["sup"][g]
            s = s[s >= 0]
            jo = R_val["j_out"][r]
            ps = np.array([int(np.flatnonzero(s == jo)[0]) if jo >= 0 else -1])
            Xr = np.nan_to_num((R_val["X"][r:r + 1] - head["mu"]) / head["sd"])
            num.append(gs.gnn_head_scores(emb, s, R_val["j_in"][r:r + 1], ps, Xr,
                                          (head["W1"], head["b1"], head["W2"], head["b2"]), emb[s].sum(0))[0])
        gap = max(gap, float(np.max(np.abs(np.array(num) - tor)) / max(1e-12, np.abs(tor).max())))
    log(f"  GNN head in numpy against torch, 500 validation moves per objective: largest relative gap {gap:.1e}")
    assert gap < 1e-4
    log("  filter variants (validation Spearman of score and gain within the groups of proposed moves):")
    for r in V.itertuples():
        log(f"    {r.obj:<7}{r.method:<13}{str(r.variant):<12}{r.spearman:+.3f}")
    log(f"  chosen: analytical d {tune['an_d']}, LightGBM loss {tune['loss']}, GNN k {tune['k']}")
    # ELM (method 4) and ranker (method 9) on FIT_STEPS
    EXP24 = _load("exp24_final_comparison")
    # The ELM port must predict as exp24.elm_fit with the same stream (S_ELM, objective, 1); the ranker: exp30's
    # LightGBM lambdarank on the node features, labels ranker_labels; its order of the assets per training window
    for obj in OBJS:
        Xe, ye = elm_data(refs, rec, FIT_STEPS, obj, K)
        P = gs.elm_fit(Xe, ye, np.random.default_rng(seed(S_ELM, OBJS.index(obj), 1)), cfg.FINAL_ELM_HIDDEN, cfg.FINAL_ELM_RIDGE)
        ref_fn = EXP24.elm_fit(Xe, ye, np.random.default_rng(seed(S_ELM, OBJS.index(obj), 1)))
        assert np.allclose(gs.elm_predict(P, Xe), ref_fn(Xe), rtol=0, atol=1e-12), "ELM port differs from exp24.elm_fit"
        shared["models"][("elm", obj, "tune")] = P
        tune.setdefault("elm_far", {})[obj] = (int(ye.sum()), len(ye))
        mdl = EXP30.fit_model([nodes[("spx", s)] for s in FIT_STEPS],
                              [ranker_labels(refs[(("spx", s), obj, K)]["top_s"], refs[(("spx", s), obj, K)]["best_s"], 345)
                               for s in FIT_STEPS])
        for key in keys:
            shared["order"][(("ranker", obj, "tune"), key)] = np.argsort(-mdl.predict(nodes[key]), kind="stable")
    log(f"  ELM (exp24's, checked equal to exp24.elm_fit): 'far' in {tune['elm_far']} training windows")

    # ---- tuning on VAL_STEPS: methods 1-3 first (chi0 of greedy_sa), then the others
    vkeys = [("spx", s) for s in VAL_STEPS]
    log(f"\n=================== tuning on steps {VAL_STEPS[0]}-{VAL_STEPS[-1]}, {SEEDS_TUNE} seeds, budgets {BUDGETS}", flush=True)
    t1 = longest_first(run_tasks("tune1", vkeys, ("random", "sa_random", "greedy_sa"), BUDGETS, SEEDS_TUNE, K, None,
                                 tune, S_TUNE))
    res1 = pool_run(t1, shared, workers, log, "tuning, methods 1-3")
    rows1, ev1 = run_rows(t1, res1)
    D1, _, _ = score_runs(rows1, ev1, refs)
    ch1, _ = choose_configs(D1)
    # chi0 of method 3's chosen configuration ("phi<p>_chi<x>") per (objective, budget)
    chi_star = {(obj, b): float(ch1[("greedy_sa", obj, b)].split("_chi")[1]) for obj in OBJS for b in BUDGETS}
    log(f"  chi0 of greedy_sa (used by methods 4-12): {chi_star}")
    others = ("sa_elm", "warm", "filter_an", "filter_lgbm", "filter_sage", "presel")
    # Method 5's chain starts on step 16 (a cold start, not scored: keep_first); the selection of every method is
    # scored against the validation's best known (long SA, records and every tuning run)
    t2 = longest_first(run_tasks("tune2", vkeys, others, BUDGETS, SEEDS_TUNE, K, chi_star, tune, S_TUNE,
                                 chain_steps=(FIT_STEPS[-1],) + VAL_STEPS))
    res2 = pool_run(t2, shared, workers, log, "tuning, methods 4-9")
    rows2, ev2 = run_rows(t2, res2, keep_first=VAL_STEPS[0])
    D, _, fstar_val = score_runs(rows1 + rows2, ev1 + ev2, refs)
    chosen, Tsel = choose_configs(D)
    classical = best_classical(D, chosen)
    log("  chosen configurations (budget 1000 / 4000 / 16000):")
    for obj in OBJS:
        for m in METHODS[:9]:
            log(f"    {obj:<7}{m:<13}" + " / ".join(chosen[(m, obj, b)] for b in BUDGETS))
    log(f"  S1's classical competitor (validation, evaluations to the hit at {B_MAX}): {classical}")
    tune_evals = int(D.evals.sum())

    # ---- final models on every training step
    log(f"\n=================== final models, steps {TRAIN_STEPS[0]}-{TRAIN_STEPS[-1]}", flush=True)
    final = dict(stage="final", an_d=tune["an_d"], loss=tune["loss"], k=tune["k"])
    fshared = dict(models={}, gnn={}, stats={}, orders={})
    gnn_logs = []
    for obj in OBJS:
        R = subset(R_all[obj], TRAIN_STEPS)
        t0 = time.perf_counter()
        mdl = fit_lgbm_filter(R, tune["loss"][obj])
        model_times.append(dict(stage="final", model="lgbm", obj=obj, seconds=time.perf_counter() - t0))
        fshared["models"][("lgbm", obj, "final")] = mdl.model_to_string()
        k, loss = tune["k"][obj], tune["loss"][obj]
        # Every GNN with GraphSAGE's k and method 7's loss; stage seeds 1000 + 100 x model index + objective index.
        # The best epoch: GraphSAGE's from its tuning fit, each other model's from its own fit on 1-16 with early
        # stopping on 17-20; then each model is refitted on 1-20 for that many epochs
        for name, arch, perm in (("sage", "sage", False), ("gcn", "gcn", False), ("gat", "gat", False), ("perm", "sage", True)):
            ss = 1000 + 100 * ["sage", "gcn", "gat", "perm"].index(name) + OBJS.index(obj)
            if name == "sage":
                m1, lg1, _ = gnn_tune[(obj, k)]
                t_first = [x for x in model_times if x["model"] == f"sage_k{k}" and x["obj"] == obj][0]["seconds"]
            else:
                m1, lg1, _, _, t_first = train_gnn(arch, R_all[obj], nodes, ctxs, k, loss, ss, log, perm=perm)
            m2, stats2, t2s = refit_gnn(arch, R_all[obj], nodes, ctxs, k, loss, max(1, lg1["best_epoch"]), ss, perm=perm)
            fshared["gnn"][(name, obj)] = m2
            fshared["stats"][(name, obj)] = stats2
            fshared["models"][(name, obj, "final")] = export_gnn(m2, stats2)
            gnn_logs.append(dict(obj=obj, model=name, k=k, loss=loss, **lg1))
            model_times.append(dict(stage="final", model=name, obj=obj, seconds=t_first + t2s))
            log(f"  {obj}: {name}: best epoch {lg1['best_epoch']} on {FIT_STEPS[0]}-{FIT_STEPS[-1]}, refit on "
                f"{TRAIN_STEPS[0]}-{TRAIN_STEPS[-1]} ({t_first + t2s:.0f} s)", flush=True)
        # The final ELM (stream S_ELM, objective, 2) and ranker on every training window
        Xe, ye = elm_data(refs, rec, TRAIN_STEPS, obj, K)
        fshared["models"][("elm", obj, "final")] = gs.elm_fit(Xe, ye, np.random.default_rng(seed(S_ELM, OBJS.index(obj), 2)),
                                                              cfg.FINAL_ELM_HIDDEN, cfg.FINAL_ELM_RIDGE)
        final.setdefault("elm_far", {})[obj] = (int(ye.sum()), len(ye))
        t0 = time.perf_counter()
        fshared["orders"][obj] = EXP30.fit_model(
            [nodes[("spx", s)] for s in TRAIN_STEPS],
            [ranker_labels(refs[(("spx", s), obj, K)]["top_s"], refs[(("spx", s), obj, K)]["best_s"], 345) for s in TRAIN_STEPS])
        model_times.append(dict(stage="final", model="ranker", obj=obj, seconds=time.perf_counter() - t0))
    # The cache of the stage: references (without the restarts' top supports), tuning runs and choices, models' logs
    out = dict(refs={k: {kk: vv for kk, vv in v.items() if kk not in ("tops",)} for k, v in refs.items()},
               D_tune=D, chosen=chosen, chi_star=chi_star, classical=classical, Tsel=Tsel, variants=V, tune_models=tune,
               final=final, n_rec=n_rec, e_rec=e_rec, tune_evals=tune_evals, model_times=model_times, gnn_logs=gnn_logs,
               fstar_val=fstar_val, t_node=t_node, local_spearman=sp)
    save(tag, "train", out)
    # The final models: LightGBM strings, numpy heads, torch GNNs, ELM, rankers
    save(tag, "final_models", dict(models=fshared["models"], gnn={k: v.state_dict() for k, v in fshared["gnn"].items()},
                                   stats=fshared["stats"], rankers={o: m.model_to_string() for o, m in fshared["orders"].items()}))
    Tsel.assign(part="tuning").to_csv(out_dir(tag) / "exp38_tuning.csv", index=False)
    D.drop(columns=["seconds", "seconds_hit", "seconds_hit_c"]).assign(key=D.key.map(lambda k: k[1])).to_csv(
        out_dir(tag) / "exp38_tuning_runs.csv", index=False)
    log(f"  training stage: {(time.perf_counter() - t_all) / 60:.1f} min")
    return out


def final_payload(tag, keys, nodes, ctxs, log=print):
    """The worker payload of the final models on the given windows, with the
    preparation times per window (node features, graph and embeddings, ranking)."""
    tr, fm = load(tag, "train"), load(tag, "final_models")
    G = gnn_classes()
    shared = dict(node={k: v[:, 9:] for k, v in nodes.items()}, models=dict(fm["models"]), emb={}, order={}, sim={})
    prep = {}
    # The final GNNs rebuilt from their state dicts (18 node inputs); embeddings once per window, timed; then the
    # final ranker's order of the assets per window, timed
    for obj in OBJS:
        k = tr["final"]["k"][obj]
        for name in ("sage", "gcn", "gat", "perm"):
            arch = "sage" if name == "perm" else name
            m = G["MoveGNN"](arch, 18, gs.N_FEATURES)
            m.load_state_dict(fm["gnn"][(name, obj)])
            m.eval()
            for key in keys:
                t0 = time.perf_counter()
                H, _ = gnn_embed(m, nodes[key], ctxs[key], k, fm["stats"][(name, obj)])
                prep[(key, obj, f"filter_{name}")] = time.perf_counter() - t0
                shared["emb"][((name, obj, "final"), key)] = H
        rk = lgb.Booster(model_str=fm["rankers"][obj])
        for key in keys:
            t0 = time.perf_counter()
            shared["order"][(("ranker", obj, "final"), key)] = np.argsort(-rk.predict(nodes[key]), kind="stable")
            prep[(key, obj, "presel")] = time.perf_counter() - t0
    return shared, prep, tr


def stage_test(tag, workers, log=print, first=None):
    """The single run on the test windows (first: only the first `first` of them)."""
    t_all = time.perf_counter()
    X = load_prices().values
    K = K_MAIN
    steps = TEST_STEPS if first is None else TEST_STEPS[:first]
    keys = [("spx", s) for s in steps]
    nodes, t_node, ctxs = {}, {}, {}
    for key in keys:
        S_in, _ = windows(X, key[1])
        nodes[key], t_node[key] = node_table(S_in)
        ctxs[key] = gs.Context(S_in, "nu", nodes[key][:, 9:])
    shared, prep, tr = final_payload(tag, keys, nodes, ctxs, log)
    final = dict(tr["final"])
    log(f"\n=================== test: steps {steps[0]}-{steps[-1]}, {SEEDS_TEST} seeds, budgets {BUDGETS}", flush=True)
    # One pool for the references of the test windows and every run: each method at the configuration chosen on
    # validation; method 5's chain starts on step 21, the buffer (a cold start, not scored)
    rt = reference_tasks(keys, K, None)
    tt = run_tasks("test", keys, METHODS, BUDGETS, SEEDS_TEST, K, tr["chi_star"], final, S_TEST, chosen=tr["chosen"],
                   chain_steps=(TEST_STEPS[0] - 1,) + steps)
    tt = longest_first(tt)
    res = pool_run(rt + tt, shared, workers, log, "test")
    refs = collect_references(rt, res[:len(rt)])
    rows, ev = run_rows(tt, res[len(rt):], keep_first=steps[0])
    D, grid, fstar = score_runs(rows, ev, refs)
    out = dict(D=D, grid=grid, refs=refs, prep=prep, t_node=t_node, fstar=fstar)
    save(tag, "test" if first is None else f"test_first{first}", out)
    write_runs(tag, D, grid, "" if first is None else f"_first{first}")
    log(f"  test stage: {(time.perf_counter() - t_all) / 60:.1f} min")
    return out


def write_runs(tag, D, grid, suffix=""):
    """The per-run CSV (no times), the anytime grid, and the times apart."""
    d = out_dir(tag)
    D = D.assign(key=D.key.map(lambda k: k[1]))
    D.drop(columns=["seconds", "seconds_hit", "seconds_hit_c"]).to_csv(d / f"exp38_runs{suffix}.csv", index=False)
    D[["key", "obj", "K", "method", "cfg", "budget", "seed", "seconds", "seconds_hit", "seconds_hit_c"]].to_csv(
        d / f"exp38_times{suffix}.csv", index=False)
    # Anytime grid of the B_MAX runs: the best value after each evaluation count of GRID_LOG (inf before the first)
    G = [(r.key, r.obj, r.K, r.method, r.seed, *g) for r, g in zip(D.itertuples(), grid) if g is not None]
    pd.DataFrame(G, columns=["key", "obj", "K", "method", "seed", *[f"e{x}" for x in GRID_LOG]]).to_csv(
        d / f"exp38_anytime{suffix}.csv", index=False)


# ---------------------------------------------------------------- planted control and secondary K
def stage_planted(tag, workers, log=print):
    """A basket of K = 10 planted by src.simulate.planted_universe (PLANTED_N
    assets, half-life PLANTED_HALF_LIFE days, T_IN days), the guided methods with
    the final models at B_MAX; found = the best support is the planted one."""
    tr = load(tag, "train")
    K, keys, sim, planted, nodes, ctxs = K_MAIN, [], {}, {}, {}, {}
    # Universe i from the stream (S_PLANTED, i): log prices Xp (T_IN, PLANTED_N), planted support S, its weights w
    for i in range(PLANTED_UNIVERSES):
        key = ("planted", i)
        Xp, S, w = planted_universe(PLANTED_N, K, cfg.T_IN, PLANTED_HALF_LIFE, np.random.default_rng(seed(S_PLANTED, i)))
        sim[key], planted[key] = Xp, S
        nodes[key], _ = node_table(Xp)
        ctxs[key] = gs.Context(Xp, "nu", nodes[key][:, 9:])
        keys.append(key)
    shared, _, _ = final_payload(tag, keys, nodes, ctxs, log)
    shared["sim"] = sim
    # Every method but 5 (warm start needs consecutive windows), at its chosen configuration, budget B_MAX
    methods = ("random", "sa_random", "greedy_sa", "sa_elm", "filter_an", "filter_lgbm", "filter_sage", "presel",
               "filter_gcn", "filter_gat", "filter_perm")
    log(f"\n=================== planted control: {PLANTED_UNIVERSES} universes of {PLANTED_N} assets, K = {K}, "
        f"half-life {PLANTED_HALF_LIFE} d, budget {B_MAX}, {PLANTED_SEEDS} seeds", flush=True)
    rt = reference_tasks(keys, K, None)
    tt = run_tasks("planted", keys, methods, (B_MAX,), PLANTED_SEEDS, K, tr["chi_star"], tr["final"], S_PLANTED,
                   chosen=tr["chosen"])
    res = pool_run(rt + tt, shared, workers, log, "planted")
    refs = collect_references(rt, res[:len(rt)])
    rows, ev = run_rows(tt, res[len(rt):])
    D, _, _ = score_runs(rows, ev, refs)
    # The planted support's value; found = a run's best support is the planted one; at_least = its value is at
    # most the planted one's (relative tolerance 1e-12)
    pv = {}
    for key in keys:
        for obj in OBJS:
            pv[(key, obj)] = float(gs.evaluate(gs.Context(sim[key], obj), planted[key][None])[0][0])
    D["planted_f"] = [pv[(k, o)] for k, o in zip(D.key, D.obj)]
    D["found"] = [set(map(int, s.split())) == set(planted[k].tolist()) for s, k in zip(D.support, D.key)]
    D["at_least"] = D.f <= D.planted_f * (1 + 1e-12)
    # The long SA below the planted value: there the planted basket is not the optimum
    long_below = {(k, o): refs[(k, o, K)]["long_f"] < pv[(k, o)] * (1 - 1e-9) for k in keys for o in OBJS}
    out = dict(D=D, planted={k: v.tolist() for k, v in planted.items()}, planted_f=pv, long_below=long_below, refs=refs)
    save(tag, "planted", out)
    D.assign(key=D.key.map(lambda k: k[1])).drop(columns=["seconds", "seconds_hit", "seconds_hit_c"]).to_csv(
        out_dir(tag) / "exp38_planted.csv", index=False)
    return out


def stage_secondary(tag, workers, log=print, n_seeds=3):
    """K = 5 and K = 15 on the test windows: the configurations and models of K = 10, descriptive."""
    tr = load(tag, "train")
    X = load_prices().values
    keys = [("spx", s) for s in TEST_STEPS]
    nodes, ctxs = {}, {}
    for key in keys:
        S_in, _ = windows(X, key[1])
        nodes[key], _ = node_table(S_in)
        ctxs[key] = gs.Context(S_in, "nu", nodes[key][:, 9:])
    shared, _, _ = final_payload(tag, keys, nodes, ctxs, log)
    out = {}
    # Each K: its own references and runs (stream S_SECONDARY), chi0 and configurations chosen at K = 10
    for K in K_SECONDARY:
        log(f"\n=================== secondary: K = {K}, {n_seeds} seeds", flush=True)
        rt = reference_tasks(keys, K, None)
        tt = run_tasks(f"secondary{K}", keys, METHODS, BUDGETS, n_seeds, K, tr["chi_star"], tr["final"], S_SECONDARY,
                       chosen=tr["chosen"], chain_steps=(TEST_STEPS[0] - 1,) + TEST_STEPS)
        res = pool_run(rt + tt, shared, workers, log, f"K = {K}")
        refs = collect_references(rt, res[:len(rt)])
        rows, ev = run_rows(tt, res[len(rt):], keep_first=TEST_STEPS[0])
        D, grid, _ = score_runs(rows, ev, refs)
        out[K] = dict(D=D, refs=refs)
        write_runs(tag, D, grid, f"_k{K}")
    save(tag, "secondary", out)
    return out


# ---------------------------------------------------------------- checks
# Random supports per training step in the check of the local nu
LOCAL_CHECK_N = 2000


def local_nu_check():
    """Spearman between the local nu (VAR of the K assets only) and part one's nu
    (VAR of the whole universe, full numerator) on LOCAL_CHECK_N random supports,
    N = 30, K = 5, exp04's first universe at the training steps. Reported, not a criterion."""
    prices = load_prices()
    # exp04's first universe (cfg.N_ASSETS columns); a stream of its own, code 99 outside the S_* codes
    cols = EXP30.universes(prices)[0]
    X = prices.values[:, cols]
    rng = np.random.default_rng(seed(99, 1))
    out = []
    # The same supports, cfg.K assets each: the local nu (VAR on the support) and part one's (VAR on all N)
    for s in TRAIN_STEPS:
        S_in, _ = windows(X, s)
        sup = gs.random_supports(len(cols), cfg.K, LOCAL_CHECK_N, rng)
        loc = gs.evaluate(gs.Context(S_in, "nu"), sup)[0]
        part1 = support_nu(fit_var1(S_in), covariance(S_in), sup)[0]
        ok = np.isfinite(loc) & np.isfinite(part1)
        out.append(spearmanr(loc[ok], part1[ok]).statistic)
    return np.array(out)


def self_test(log=print):
    """On a training window and on a small simulated universe: the local nu
    against fit_var1 + scipy, the spread against eigvalsh, the analytical filter
    exact on an addition to one asset and an upper bound of the spread on swaps,
    Ben-Ameur's temperature, the move features against direct regressions, the
    budget, the exact optimum found on N = 12, two identical runs."""
    from scipy.linalg import eigh
    from itertools import combinations
    out = {}
    X = load_prices().values
    S_in, _ = windows(X, 1)
    rng = np.random.default_rng(0)
    cn, cs = gs.Context(S_in, "nu"), gs.Context(S_in, "spread")
    sup = gs.random_supports(345, K_MAIN, 50, rng)
    # Local nu of 50 random supports of step 1: fit_var1 on the subsystem, then scipy's generalised eigenproblem
    # A G A' x = nu G x (smallest eigenvalue), against gs.evaluate
    gap = 0.0
    for s in sup:
        A, G = fit_var1(S_in[:, s]), covariance(S_in[:, s])
        M = A @ G @ A.T
        v = eigh((M + M.T) / 2, G, eigvals_only=True)[0]
        gap = max(gap, abs(v - gs.evaluate(cn, s[None])[0][0]) / abs(v))
    out["local_nu_ok"] = bool(gap < 1e-9)
    # The spread: the smallest eigenvalue of Gamma_0 on the support by numpy's eigvalsh
    d = np.array([np.linalg.eigvalsh(covariance(S_in[:, s]))[0] for s in sup])
    out["spread_ok"] = bool(np.max(np.abs(gs.evaluate(cs, sup)[0] - d) / d) < 1e-10)
    # The analytical filter: exact for an addition to a single asset; an upper bound of lambda on swaps
    ex = 0.0
    for c in (cn, cs):
        f1, W1 = gs.evaluate(c, np.array([[7]]))
        st = gs.State(c, [7], f1[0], W1[0])
        js = np.array([3, 50, 200, 344])
        est = gs.estimate(c, st, js, np.full(4, -1), 2)
        true = gs.energy(c.obj, gs.evaluate(c, np.sort(np.column_stack([np.full(4, 7), js]), axis=1))[0])
        ex = max(ex, float(np.max(np.abs(est - true))))
    out["filter_exact_ok"] = bool(ex < 1e-8)
    # 500 random swaps of a 10-asset support: exp(estimate), the Rayleigh-Ritz lambda, is never below the true one
    f0, W0 = gs.evaluate(cs, sup[:1])
    st = gs.State(cs, sup[0], f0[0], W0[0])
    ps, js = gs._propose(st, np.arange(345), 500, K_MAIN, rng)
    true = gs.evaluate(cs, np.array([gs._swap(st.s, p, j) for p, j in zip(ps, js)]))[0]
    out["filter_bound_ok"] = bool(all(np.all(np.exp(gs.estimate(cs, st, js, ps, d)) >= true * (1 - 1e-9)) for d in (2, 3)))
    # The analytical filter against its definition: the basis written out in asset space, fit_var1 and scipy
    gap = 0.0
    for c in (cn, cs):
        for k_s in (1, 4, K_MAIN):
            s0 = np.sort(rng.choice(345, k_s, replace=False))
            f0, W0 = gs.evaluate(c, s0[None])
            st = gs.State(c, s0, f0[0], W0[0])
            ps, js = gs._propose(st, np.arange(345), 6, k_s, rng)
            ps[:2 if k_s > 1 else 6] = -1                    # additions and swaps (one asset: additions only)
            for d in (2, 3):
                e = gs.estimate(c, st, js, ps, d)
                # Basis Bs (N, r + 1): the first r eigenvector portfolios with the asset out zeroed, then the asset in;
                # spread: log of the smallest generalised eigenvalue of (Bs' G Bs, Bs' Bs); nu: the VAR(1) of S_in Bs
                for i, (p, j) in enumerate(zip(ps, js)):
                    r = min(d - 1, st.W.shape[1])
                    U = st.W[:, :r].copy()
                    if p >= 0:
                        U[p] = 0.0
                    Bs = np.zeros((345, r + 1))
                    Bs[st.s, :r] = U
                    Bs[j, r] = 1.0
                    if c.obj == "spread":
                        v = np.log(eigh(Bs.T @ c.G @ Bs, Bs.T @ Bs, eigvals_only=True)[0])
                    else:
                        Y = S_in @ Bs
                        A, Gy = fit_var1(Y), covariance(Y)
                        v = eigh((A @ Gy @ A.T + (A @ Gy @ A.T).T) / 2, Gy, eigvals_only=True)[0]
                    gap = max(gap, abs(e[i] - v) / max(1.0, abs(v)))
    out["filter_definition_ok"] = bool(gap < 1e-7)
    # Ben-Ameur: at the temperature found, the mean acceptance exp(-dE / T) of 200 positive moves is chi0 = 0.3
    dE = np.abs(rng.normal(0, 0.1, 200))
    out["ben_ameur_ok"] = bool(abs(np.mean(np.exp(-dE / gs.ben_ameur(dE, 0.3))) - 0.3) < 1e-3)
    # Move features against direct regressions and correlations
    f0, W0 = gs.evaluate(cn, sup[1:2])
    st = gs.State(cn, sup[1], f0[0], W0[0])
    # Random node features (only the relational features are checked); 5 random swaps: R^2 of the asset in on the
    # members without the asset out, its correlation with their portfolio in levels and in daily changes
    cn.node = rng.random((345, 9))
    ps, js = gs._propose(st, np.arange(345), 5, K_MAIN, rng)
    Fm = gs.move_features(cn, st, js, ps)
    Fi = {n: i for i, n in enumerate(gs.FEATURE_NAMES)}
    gap = 0.0
    for i, (p, j) in enumerate(zip(ps, js)):
        sm = np.delete(st.s, p)
        Z = np.column_stack([np.ones(len(S_in)), S_in[:, sm]])
        e = S_in[:, j] - Z @ np.linalg.lstsq(Z, S_in[:, j], rcond=None)[0]
        wm = np.delete(st.W[:, 0], p)
        gap = max(gap, abs(1 - e.var() / S_in[:, j].var() - Fm[i, Fi["r2_levels"]]),
                  abs(np.corrcoef(S_in[:, sm] @ wm, S_in[:, j])[0, 1] - Fm[i, Fi["corr_spread_levels"]]),
                  abs(np.corrcoef(np.diff(S_in[:, sm] @ wm), np.diff(S_in[:, j]))[0, 1] - Fm[i, Fi["corr_spread_returns"]]))
    out["features_ok"] = bool(gap < 1e-8)
    # Budget, the exact optimum on N = 12 (every support enumerated), two identical runs
    rs = np.random.default_rng(5)
    # 12 random walks, asset 1 close to asset 0; K = 4: the 495 supports enumerated give the exact optimum; three
    # skeletons (greedy + SA, SA from random, greedy + SA with the analytical filter), each run twice with one seed
    Xs = np.cumsum(rs.normal(0, 0.01, (cfg.T_IN, 12)), axis=0)
    Xs[:, 1] = Xs[:, 0] + rs.normal(0, 0.003, cfg.T_IN)
    allsup = np.array(list(combinations(range(12), 4)))
    budget_ok, opt_ok, same = True, True, True
    for obj in OBJS:
        c = gs.Context(Xs, obj, rs.random((12, 9)))
        vals = gs.evaluate(c, allsup)[0]
        best = set(allsup[int(np.argmin(vals))].tolist())
        for kw in (dict(phi=0.4), dict(phi=0.0), dict(phi=0.1, m=8, scorer=gs.Analytic(3))):
            r = gs.search(c, 4, 3000, np.random.default_rng(1), chi0=0.3, **kw)
            r2 = gs.search(c, 4, 3000, np.random.default_rng(1), chi0=0.3, **kw)
            budget_ok &= r["evals"] == 3000
            opt_ok &= set(r["support"].tolist()) == best
            same &= r["f"] == r2["f"] and np.array_equal(r["events"][:, :2], r2["events"][:, :2])
    out["budget_ok"], out["optimum_ok"], out["repeat_ok"] = bool(budget_ok), bool(opt_ok), bool(same)
    log("self_test: " + ", ".join(f"{k} {v}" for k, v in out.items()))
    return out


# ---------------------------------------------------------------- trial (steps 1-2: the times)
def trial(workers, log=print):
    """Times every piece on steps 1-2 (training windows) and estimates each stage."""
    t_all = time.perf_counter()
    X = load_prices().values
    K = K_MAIN
    keys = [("spx", 1), ("spx", 2)]
    nodes, t_node, ctxs = {}, {}, {}
    for key in keys:
        S_in, _ = windows(X, key[1])
        nodes[key], t_node[key] = node_table(S_in)
        ctxs[key] = gs.Context(S_in, "nu", nodes[key][:, 9:])
    log(f"node features: {np.mean(list(t_node.values())):.2f} s per window")
    shared = dict(node={k: v[:, 9:] for k, v in nodes.items()}, models={}, emb={}, order={}, sim={})
    # A shorter long SA (20,000 evaluations, two restarts) and the records; streams of their own (codes 77, 78, and
    # 79 for the runs below), outside the S_* codes
    short = 20_000
    rt = [dict(id=("long", key, obj, r), kind="long", key=key, obj=obj, K=K, budget=short, start=st, chi0=LONG_CHI0,
               top=TOP_SUPPORTS, seed=seed(77, kcode(key), o, r))
          for key in keys for o, obj in enumerate(OBJS) for r, st in enumerate(("greedy", "random"))]
    ct = [dict(id=("records", key, obj), kind="records", key=key, obj=obj, K=K, chi0=LONG_CHI0, sa_moves=REC_SA_MOVES,
               every=REC_EVERY, group=REC_GROUP, top=TOP_SUPPORTS, seed=seed(78, key[1], o))
          for key in keys for o, obj in enumerate(OBJS)]
    t0 = time.perf_counter()
    res = pool_run(rt + ct, shared, min(workers, len(rt) + len(ct)), log, "trial references + records")
    log(f"references + records on 2 windows: {time.perf_counter() - t0:.0f} s wall")
    long_rate = {obj: np.mean([r["seconds"] / r["evals"] for t, r in zip(rt, res) if t["obj"] == obj]) for obj in OBJS}
    rec = {(t["key"], t["obj"]): r for t, r in zip(ct, res[len(rt):])}
    rec_sec = {obj: np.mean([r["seconds"] for (k, o), r in rec.items() if o == obj]) for obj in OBJS}
    log("long SA, seconds per evaluation: " + ", ".join(f"{o} {1e6 * v:.0f} us" for o, v in long_rate.items())
        + "; records per window: " + ", ".join(f"{o} {v:.0f} s ({np.mean([r['evals'] for (k, oo), r in rec.items() if oo == o]):,.0f} "
                                                f"evaluations)" for o, v in rec_sec.items()))
    # models on step 1, scored on step 2
    # (tm: fitting seconds per move, and per move and epoch for the GNNs; the trial payload: analytical d = 3, the
    # LightGBM regression, a GraphSAGE after 3 epochs, an ELM on two windows, an order by the first node feature)
    tm = {}
    tmodels = dict(stage="trial", an_d={o: 3 for o in OBJS})
    torch = gnn_classes()["torch"]
    torch.set_num_threads(TORCH_THREADS)
    Fi = {n: i for i, n in enumerate(gs.FEATURE_NAMES)}
    for obj in OBJS:
        R = stack_records(rec, (1, 2), obj)
        R1, R2 = subset(R, (1,)), subset(R, (2,))
        for loss in ("lambdarank", "regression"):
            t0 = time.perf_counter()
            mdl = fit_lgbm_filter(R1, loss)
            tm[("lgbm", loss, obj)] = (time.perf_counter() - t0) / len(R1["gain"])
            log(f"  {obj} LightGBM {loss}: fit {time.perf_counter() - t0:.1f} s on {len(R1['gain']):,} moves; "
                f"step-2 Spearman {group_spearman(mdl.predict(R2['X']), R2['gain'], R2['group']):+.3f}")
            if loss == "regression":
                shared["models"][("lgbm", obj, "trial")] = mdl.model_to_string()
        for d in (2, 3):
            log(f"  {obj} analytical d = {d}: step-2 Spearman "
                f"{group_spearman(-R2['X'][:, Fi[f'est{d}']], R2['gain'], R2['group']):+.3f}")
        stats = gnn_stats(R1, nodes, (1,))
        d1 = gnn_data(R1, nodes, ctxs, 10, stats, "regression")
        t0 = time.perf_counter()
        m, _ = fit_gnn("sage", d1, None, "regression", 1, epochs=3)
        tm[("gnn_epoch", obj)] = (time.perf_counter() - t0) / 3 / len(R1["gain"])
        d1r = gnn_data(R1, nodes, ctxs, 10, stats, "lambdarank")
        t0 = time.perf_counter()
        fit_gnn("gat", d1r, None, "lambdarank", 1, epochs=2)
        tm[("gat_epoch", obj)] = (time.perf_counter() - t0) / 2 / len(R1["gain"])
        sc = gnn_scores(m, gnn_data(R2, nodes, ctxs, 10, stats, "regression")[2])
        log(f"  {obj} GNN epoch: sage regression {tm[('gnn_epoch', obj)] * 1e6:.0f} us per move, gat ListNet "
            f"{tm[('gat_epoch', obj)] * 1e6:.0f} us per move; sage after 3 epochs, step-2 Spearman "
            f"{group_spearman(sc, R2['gain'], R2['group']):+.3f}")
        shared["models"][("sage", obj, "trial")] = export_gnn(m, stats)
        for key in keys:
            shared["emb"][(("sage", obj, "trial"), key)] = gnn_embed(m, nodes[key], ctxs[key], 10, stats)[0]
        Xe = np.array([[rec[(k, obj)]["greedy_f"], 345.0, 10.0] for k in keys])
        shared["models"][("elm", obj, "trial")] = gs.elm_fit(Xe, np.array([1.0, 0.0]), np.random.default_rng(0), 20, 1e-3)
        for key in keys:
            shared["order"][(("ranker", obj, "trial"), key)] = np.argsort(-nodes[key][:, 0], kind="stable")
    # One run per method and budget on step 2, the slowest configurations of the grids
    chi = {(o, b): 0.3 for o in OBJS for b in BUDGETS}
    want = {"random": ("-",), "sa_random": ("chi0.3",), "greedy_sa": ("phi0.1_chi0.3",), "sa_elm": ("phi0.1",),
            "warm": ("phi0.1",), "presel": ("keep60_phi0.1",)}
    tasks = []
    for o, obj in enumerate(OBJS):
        for m in ("random", "sa_random", "greedy_sa", "sa_elm", "warm", "filter_an", "filter_lgbm", "filter_sage", "presel"):
            for b in BUDGETS:
                for c_id, sp in specs(m, obj, b, chi, tmodels):
                    if c_id in want.get(m, ("m4_phi0.01", "m64_phi0.01")):
                        tasks.append(dict(id=("trial", obj, m, c_id, b), kind="runs", key=("spx", 2), obj=obj, K=K,
                                          runs=[(sp, b, seed(79, o, CODE[m], b))],
                                          metas=[dict(method=m, cfg=c_id, budget=b, seed=0)]))
    t0 = time.perf_counter()
    res = pool_run(tasks, shared, workers, log, "trial runs")
    wall = time.perf_counter() - t0
    T = pd.DataFrame([dict(obj=t["obj"], **t["metas"][0], run_seconds=r["runs"][0]["seconds"], evals=r["runs"][0]["evals"])
                      for t, r in zip(tasks, res)])
    log(f"\nruns on step 2 ({len(tasks)} runs on {workers} workers, {wall:.0f} s wall): seconds per run")
    log(T.pivot_table(index=["method", "cfg"], columns=["obj", "budget"], values="run_seconds").round(2).to_string())
    # ---- estimates: CPU seconds, then wall with the workers
    def per_cfg(m, o):                       # one seed at the three budgets; filters: the mean of m = 4 and m = 64
        """Seconds of one configuration of method m on objective o: the trial runs' mean at each budget, summed."""
        return T[(T.method == m) & (T.obj == o)].groupby("budget").run_seconds.mean().sum()
    n_val, n_test = len(VAL_STEPS), len(TEST_STEPS)
    # Configurations of each method's tuning grid (method 5: 4, its chain one window longer); the references on the
    # training and test windows, the records on the training windows, the tuning runs at SEEDS_TUNE seeds
    n_cfg = {"random": 1, "sa_random": 3, "greedy_sa": 9, "sa_elm": 3, "warm": 4 * (n_val + 1) / n_val, "filter_an": 9,
             "filter_lgbm": 9, "filter_sage": 9, "presel": 9}
    est = {"references": sum(LONG_RESTARTS * LONG_BUDGET * long_rate[o] for o in OBJS) * (len(TRAIN_STEPS) + n_test),
           "records": sum(rec_sec.values()) * len(TRAIN_STEPS),
           "tuning runs": sum(n_cfg[m] * per_cfg(m, o) * n_val * SEEDS_TUNE for m in n_cfg for o in OBJS)}
    # The test: one configuration per method at SEEDS_TEST seeds, plus GCN, GAT and the control at GraphSAGE's cost
    n_test_m = {m: 1.0 for m in n_cfg}
    n_test_m["warm"] = (n_test + 1) / n_test
    est["test runs"] = sum(n_test_m[m] * per_cfg(m, o) * n_test * SEEDS_TEST for m in n_cfg for o in OBJS) \
        + 3 * sum(per_cfg("filter_sage", o) * n_test * SEEDS_TEST for o in OBJS)          # gcn, gat, perm
    # The model fits of the main process: the two LightGBM losses and the GNN fits, at the measured seconds per
    # move (and epoch), on the moves of FIT_STEPS and TRAIN_STEPS windows, an assumed `epochs` per GNN fit
    n_moves = {o: np.mean([len(r["gain"]) for (k, oo), r in rec.items() if oo == o]) for o in OBJS}
    epochs = 40
    est["models (main process)"] = sum(
        sum(tm[("lgbm", l, o)] for l in ("lambdarank", "regression")) * n_moves[o] * (len(FIT_STEPS) + len(TRAIN_STEPS))
        + (tm[("gnn_epoch", o)] * 2 + tm[("gnn_epoch", o)] * 4 + tm[("gat_epoch", o)] * 2) * n_moves[o] * epochs
        * (len(FIT_STEPS) + len(TRAIN_STEPS)) / 2 for o in OBJS)
    # Wall time: the pool's CPU seconds over workers x an assumed efficiency; the references split equally between
    # the two stages (20 windows each); the model fits run in the main process, not in parallel
    eff = 0.8
    log("\nestimates: " + "; ".join(f"{k} {v / 3600:.1f} CPU h" for k, v in est.items())
        + f" (GNN fits: {epochs} epochs each)")
    train_wall = (est["references"] / 2 + est["records"] + est["tuning runs"]) / (workers * eff) + est["models (main process)"]
    test_wall = (est["references"] / 2 + est["test runs"]) / (workers * eff)
    log(f"wall with {workers} workers (efficiency {eff}): training stage {train_wall / 3600:.1f} h, test stage "
        f"{test_wall / 3600:.1f} h (the primary run: K = 10, 2 objectives, 20 dates, 5 seeds), together "
        f"{(train_wall + test_wall) / 3600:.1f} h, twice {2 * (train_wall + test_wall) / 3600:.1f} h")
    log(f"trial: {(time.perf_counter() - t_all) / 60:.1f} min")
    return dict(est=est, train_wall=train_wall, test_wall=test_wall, T=T, long_rate=long_rate, t_node=t_node)


# ---------------------------------------------------------------- report
def holm(p):
    """Holm's step-down adjustment of a list of p-values."""
    p = np.asarray(p, float)
    # The r-th smallest p (r from 0) times n - r, made monotone by the running maximum, capped at 1
    order = np.argsort(p, kind="stable")
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def signs(x):
    """diagnostics.sign_test with the case of no nonzero difference (p = 1)."""
    x = np.asarray(x, float)
    if not np.any(np.isfinite(x) & (x != 0)):
        return np.nan, 1.0
    return sign_test(x)


def wilcox(d):
    """Two-sided Wilcoxon signed-rank p of the paired differences d (scipy's default zero handling); 1 if every
    difference is zero."""
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def add_prep(D, te):
    """Seconds to the hit with the per-window preparation of the learned methods:
    node features (LightGBM, GNN, pre-selection), graph and embeddings (GNN), ranking (pre-selection)."""
    t_node, prep = te["t_node"], te["prep"]

    def f(key, obj, m):
        """Preparation seconds of method m on one window and objective (0 for the methods without a model)."""
        if m == "filter_lgbm":
            return t_node[key]
        if m in GNN_ARCH or m == "presel":
            return t_node[key] + prep[(key, obj, m)]
        return 0.0
    D = D.copy()
    D["prep"] = [f(k, o, m) for k, o, m in zip(D.key, D.obj, D.method)]
    D["seconds_hit_p"] = D.seconds_hit_c + D.prep
    return D


def summary_table(D, methods=METHODS):
    """The main table, per objective and method (the runs given: the chosen configurations): regret at B = 1,000 and
    4,000 (median and mean over windows of the per-window mean over seeds); evaluations and seconds to the hit at
    B_MAX (median over windows of the per-window median over seeds, censored; seconds with the preparation, if
    add_prep was applied); share of B_MAX runs hit; median seconds and evaluations used by a B_MAX run."""
    rows = []
    for obj in OBJS:
        for m in methods:
            g = D[(D.method == m) & (D.obj == obj) & (D.budget == B_MAX)]
            if not len(g):
                continue
            r1, r4 = per_date(D, m, obj, BUDGETS[0], "regret", "mean"), per_date(D, m, obj, BUDGETS[1], "regret", "mean")
            rows.append(dict(obj=obj, method=m, cfg_1000=D[(D.method == m) & (D.obj == obj) & (D.budget == BUDGETS[0])].cfg.iloc[0],
                             cfg_16000=g.cfg.iloc[0], regret_1000=r1.median(), regret_1000_mean=r1.mean(),
                             regret_4000=r4.median(), regret_4000_mean=r4.mean(),
                             evals_hit=per_date(D, m, obj, B_MAX, "evals_hit_c").median(), hit_share=g.hit.mean(),
                             seconds_hit=per_date(D, m, obj, B_MAX, "seconds_hit_p").median() if "seconds_hit_p" in D else np.nan,
                             seconds_run=g.seconds.median(), evals_used=g.evals.median()))
    return pd.DataFrame(rows)


def s1_table(D, classical):
    """S1: evaluations to the hit (median over seeds per window, censored at B_MAX)
    of each learned filter against the classical competitor chosen on validation."""
    rows = []
    for obj in OBJS:
        cls = classical[obj]
        e_c = per_date(D, cls, obj, B_MAX, "evals_hit_c")
        for m in LEARNED:
            e_m = per_date(D, m, obj, B_MAX, "evals_hit_c")
            share, p = signs((e_c - e_m).to_numpy())
            rows.append(dict(obj=obj, model=m, classical=cls, evals_model=e_m.median(), evals_classical=e_c.median(),
                             ratio=e_m.median() / e_c.median(), faster=int((e_m < e_c).sum()), slower=int((e_m > e_c).sum()),
                             p=p))
    T = pd.DataFrame(rows)
    # S1 for one (model, objective): (i) at most half the competitor's evaluations; (ii) the sign test, Holm on the
    # 4 comparisons, p <= 0.05 with more windows faster than slower
    T["p_holm"] = holm(T.p)
    T["half"] = T.ratio <= 0.5
    T["sign"] = (T.p_holm <= 0.05) & (T.faster > T.slower)
    T["passes"] = T.half & T.sign
    return T


def s2_table(D):
    """S2: GraphSAGE against LightGBM, regret at B = 1000 (mean over seeds per window), Wilcoxon, Holm on the 2 objectives."""
    rows = []
    for obj in OBJS:
        d = per_date(D, "filter_sage", obj, BUDGETS[0], "regret", "mean") - per_date(D, "filter_lgbm", obj, BUDGETS[0], "regret", "mean")
        rows.append(dict(obj=obj, median_diff=d.median(), mean_diff=d.mean(), sage_better=int((d < 0).sum()),
                         lgbm_better=int((d > 0).sum()), p=wilcox(d)))
    T = pd.DataFrame(rows)
    # better: GraphSAGE's regret lower (median difference < 0) with Holm p <= 0.05; worse: higher with the
    # unadjusted p <= 0.05 (S2's two conditions)
    T["p_holm"] = holm(T.p)
    T["better"] = (T.median_diff < 0) & (T.p_holm <= 0.05)
    T["worse"] = (T.median_diff > 0) & (T.p <= 0.05)
    return T


def oos_trading(D, X, log=print):
    """Descriptive: the supports at B = 4000 out of sample (exp30's measure: phi2
    of the basket for nu, variance of the spread's daily changes for the spread)
    and traded with the frozen rule (backtest.run) over the next T_OUT days."""
    EXP32 = _load("exp32_residual_ltr")
    B4 = D[D.budget == BUDGETS[1]]
    ctx, rows, daily = {}, [], {}
    # Per run: the support's weights (first eigenvector) re-evaluated in sample, exp30's out-of-sample measure, and
    # the frozen rule traded over the T_OUT days after the decision day (only data up to it fix the basket)
    for r in B4.itertuples():
        s = r.key[1]
        if s not in ctx:
            S_in, S_out = windows(X, s)
            ctx[s] = (gs.Context(S_in, "nu"), S_in, S_out)
        c, S_in, S_out = ctx[s]
        sup = np.array(list(map(int, r.support.split())))
        f, W = gs.evaluate(c.with_obj(r.obj), sup[None])
        w = W[0, :, 0]
        res = backtest.run(S_in, S_out, sup, w)
        rows.append(dict(key=s, obj=r.obj, method=r.method, seed=r.seed, f_in=f[0],
                         oos=EXP30.oos_measure(r.obj, dict(S_in=S_in, S_out=S_out), sup, w),
                         net=res["net_pnl"], trades=res["n_trades"], costs=res["costs"]))
        daily[(r.method, r.obj, r.seed, s)] = res["daily_net_pnl"]
    O = pd.DataFrame(rows)
    # The test windows joined: 20 x T_OUT trading days
    years = len(TEST_STEPS) * cfg.T_OUT / 252
    series, out = {}, []
    for (m, obj), g in O.groupby(["method", "obj"], sort=False):
        seeds_ = sorted(g.seed.unique())
        per_seed = [np.concatenate([daily[(m, obj, sd, s)] for s in TEST_STEPS]) for sd in seeds_]
        series[(m, obj)] = np.mean(per_seed, axis=0) / cfg.CAPITAL          # the seeds side by side, equal capital
        out.append(dict(method=m, obj=obj, spearman=spearmanr(g.f_in, g.oos).statistic,
                        oos_median=g.oos.median(), round_trips_year=g.groupby("seed").trades.sum().mean() / years))
    T = pd.DataFrame(out)
    # Daily Sharpe of each (method, objective) series; the DSR deflates it against all the series (the trials);
    # drawdown: the largest fall of the cumulative return from its running peak (fraction of the capital)
    sr = {k: v.mean() / v.std(ddof=1) for k, v in series.items()}
    trials = np.array(list(sr.values()))
    dsr, mdd = [], []
    for r in T.itertuples():
        v = series[(r.method, r.obj)]
        dsr.append(EXP32.deflated_sharpe(sr[(r.method, r.obj)], trials, len(v), skew(v), kurtosis(v, fisher=False))[0])
        cum = np.cumsum(v)
        mdd.append(float((np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:] - cum).max()))
    # Annualised Sharpe; turnover a year: two trades per round trip
    T["sharpe"] = [sr[(m, o)] * np.sqrt(252) for m, o in zip(T.method, T.obj)]
    T["dsr"], T["max_drawdown"], T["turnover_year"] = dsr, mdd, 2 * T.round_trips_year
    T["trials"] = len(trials)
    return T, O


def figures(D, grid, S):
    """Anytime curves (median regret and share of runs hit against the evaluations,
    log x), the evaluations to the hit per window, seconds against evaluations."""
    import matplotlib.pyplot as plt
    use_thesis_style()
    style = {"random": (CLOUD, "-"), "sa_random": (MUTED, "--"), "greedy_sa": (INK, "-"), "warm": (INK, ":"),
             "filter_an": ("#1baf7a", "-"), "filter_lgbm": (ACCENT, "-"), "filter_sage": ("#eb6834", "-")}
    names = {"random": "random", "sa_random": "SA, random start", "greedy_sa": "greedy + SA", "warm": "warm start",
             "filter_an": "analytical filter", "filter_lgbm": "LightGBM filter", "filter_sage": "GraphSAGE filter",
             "sa_elm": "SA + ELM", "presel": "pre-selection", "filter_gcn": "GCN", "filter_gat": "GAT",
             "filter_perm": "GraphSAGE, permuted"}
    # The normalised regret of every B_MAX run's best-so-far at each count of GRID_LOG (rows in the order of D);
    # top: median regret (floored at 1e-3 for the log scale), bottom: share of runs with r <= HIT
    G = D[D.budget == B_MAX].reset_index(drop=True)
    Rg = np.array([g for g in grid if g is not None])
    Rg = (Rg - G.f_star.to_numpy()[:, None]) / (G["median"] - G.f_star).to_numpy()[:, None]
    fig, axes = plt.subplots(2, 2, figsize=(5.4, 5.0), sharex=True)
    for j, obj in enumerate(OBJS):
        for m, (col, ls) in style.items():
            i = np.flatnonzero((G.method == m) & (G.obj == obj))
            med = np.median(Rg[i], axis=0)
            axes[0, j].plot(GRID_LOG, np.clip(med, 1e-3, None), color=col, ls=ls, lw=1.2, label=names[m])
            axes[1, j].plot(GRID_LOG, (Rg[i] <= HIT).mean(axis=0), color=col, ls=ls, lw=1.2)
        axes[0, j].set_xscale("log")
        axes[0, j].set_yscale("log")
        axes[0, j].axhline(HIT, color=MUTED, lw=0.6, ls=":")
        axes[0, j].set_title({"nu": r"local $\nu$", "spread": "spread"}[obj])
        axes[1, j].set_xlabel("exact evaluations")
    axes[0, 0].set_ylabel("median regret (floor $10^{-3}$)")
    axes[1, 0].set_ylabel("share of runs hit ($r \\leq 0.01$)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    p1 = save_figure(fig, "search_anytime")
    # Evaluations to the hit per window (median over seeds), censored at B_MAX
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.4), sharey=True)
    order = [m for m in METHODS if m in set(D.method)]
    for ax, obj in zip(axes, OBJS):
        data = [per_date(D, m, obj, B_MAX, "evals_hit_c").to_numpy() for m in order]
        ax.boxplot(data, vert=True, widths=0.6, medianprops=dict(color=ACCENT, lw=1.2), flierprops=dict(markersize=3),
                   boxprops=dict(lw=0.7), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
        ax.set_yscale("log")
        ax.axhline(B_MAX, color=MUTED, lw=0.6, ls=":")
        ax.set_xticks(range(1, len(order) + 1), [names[m] for m in order], rotation=90, fontsize=6.5)
        ax.set_title({"nu": r"local $\nu$", "spread": "spread"}[obj])
    axes[0].set_ylabel("evaluations to the hit")
    fig.tight_layout()
    p2 = save_figure(fig, "search_hits")
    # Cost of one evaluation with the filter's work included: median over the 16,000 runs of seconds / evaluations
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.2), sharey=True)
    for ax, obj in zip(axes, OBJS):
        g = D[(D.obj == obj) & (D.budget == B_MAX)]
        us = [1e6 * (g[g.method == m].seconds / g[g.method == m].evals).median() for m in order]
        ax.barh(range(len(order)), us, color=[style.get(m, (CLOUD, "-"))[0] for m in order], edgecolor=INK,
                linewidth=0.4, height=0.7)
        for i, v in enumerate(us):
            ax.annotate(f"{v:,.0f}", (v, i), fontsize=6, xytext=(2, 0), textcoords="offset points", va="center")
        ax.set_xscale("log")
        ax.set_xlim(right=max(us) * 4)
        ax.invert_yaxis()
        ax.set_xlabel("microseconds per evaluation")
        ax.set_title({"nu": r"local $\nu$", "spread": "spread"}[obj])
    axes[0].set_yticks(range(len(order)), [names[m] for m in order], fontsize=7)
    fig.tight_layout()
    p3 = save_figure(fig, "search_times")
    return p1, p2, p3


def report(tag="main", log=print):
    """exp38's report from the tag's cached stages: the main table; S1 (and, as robustness, with the classical
    competitor chosen on the test windows), S2, S3; the controls (permutation, planted basket); the out-of-sample
    measures and trading; the payback of the training records; the secondary K; the predictions; the figures;
    exp38_guided_search.csv; the macros (tag main only). Returns the tables and the predictions."""
    tr, te = load(tag, "train"), load(tag, "test")
    D = add_prep(te["D"], te)
    X = load_prices().values
    S = summary_table(D)
    pd.set_option("display.width", 200)
    log("\n=================== main table (test windows 22-41): regret = median over windows of the mean over seeds; "
        "evaluations and seconds to the hit = median over windows of the median over seeds, censored at 16,000; "
        "hit share = runs hit at 16,000")
    for obj in OBJS:
        log(f"\n{obj}")
        log(S[S.obj == obj].drop(columns="obj").to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    S1 = s1_table(D, tr["classical"])
    # S1's robustness: the classical competitor with the fewest evaluations to the hit on the test windows
    post = {}
    for obj in OBJS:
        post[obj] = min(CLASSICAL, key=lambda m: (per_date(D, m, obj, B_MAX, "evals_hit_c").median(), CLASSICAL.index(m)))
    S1p = s1_table(D, post)
    S2 = s2_table(D)
    # S1: some (model, objective) passes; S2: GraphSAGE better on one objective and not worse on the other
    s1 = bool(S1.passes.any())
    s2 = bool(any(S2.better.iloc[i] and not S2.worse.iloc[1 - i] for i in range(2)))
    log(f"\nS1 (classical competitor chosen on validation: {tr['classical']}):")
    log(S1.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log(f"S1 {'holds' if s1 else 'does not hold'}; with the best classical chosen on the test windows ({post}):")
    log(S1p.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log("\nS2 (GraphSAGE - LightGBM, regret at 1000):")
    log(S2.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log(f"S2 {'holds' if s2 else 'does not hold'}")
    # S3 per (model, objective): S1 passes and the seconds to the hit (preparation and inference included, training
    # excluded) do not exceed the competitor's; not applicable if S1 fails everywhere
    S3 = []
    for r in S1.itertuples():
        t_m = per_date(D, r.model, r.obj, B_MAX, "seconds_hit_p").median()
        t_c = per_date(D, r.classical, r.obj, B_MAX, "seconds_hit_p").median()
        S3.append(dict(obj=r.obj, model=r.model, classical=r.classical, s1=r.passes, seconds_model=t_m, seconds_classical=t_c,
                       holds=bool(r.passes and t_m <= t_c)))
    S3 = pd.DataFrame(S3)
    s3 = bool(S3.holds.any()) if s1 else None
    log("\nS3 (seconds to the hit, the model's preparation and inference included, training excluded):")
    log(S3.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    log(f"S3: {'not applicable (S1 does not hold)' if s3 is None else ('holds' if s3 else 'does not hold')}")
    # Controls: (a) permutation
    perm = []
    for obj in OBJS:
        d = per_date(D, "filter_perm", obj, BUDGETS[0], "regret", "mean") - per_date(D, "greedy_sa", obj, BUDGETS[0], "regret", "mean")
        e = per_date(D, "greedy_sa", obj, B_MAX, "evals_hit_c") - per_date(D, "filter_perm", obj, B_MAX, "evals_hit_c")
        share, pe = signs(e.to_numpy())
        ds = per_date(D, "filter_perm", obj, BUDGETS[0], "regret", "mean") - per_date(D, "filter_sage", obj, BUDGETS[0], "regret", "mean")
        perm.append(dict(obj=obj, regret_diff_vs3=d.median(), p_regret=wilcox(d), faster_vs3=int((e > 0).sum()),
                         slower_vs3=int((e < 0).sum()), p_evals=pe, regret_diff_vs_sage=ds.median(), p_vs_sage=wilcox(ds)))
    perm = pd.DataFrame(perm)
    # Back to method 3's level unless better than it with p <= 0.05 on the regret at 1,000 (Wilcoxon) or on the
    # evaluations to the hit (sign test)
    perm["back_to_3"] = ~(((perm.regret_diff_vs3 < 0) & (perm.p_regret <= 0.05))
                          | ((perm.faster_vs3 > perm.slower_vs3) & (perm.p_evals <= 0.05)))
    log("\ncontrol (a), GraphSAGE trained on permuted gains against greedy + SA (method 3) and against GraphSAGE:")
    log(perm.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    # (b) planted
    pl = None
    try:
        P = load(tag, "planted")
        Pd = P["D"]
        pl = Pd.groupby(["obj", "method"], sort=False).agg(found=("found", "mean"), at_least=("at_least", "mean"),
                                                          regret=("regret", "median")).reset_index()
        log(f"\ncontrol (b), planted basket (N = {PLANTED_N}, K = {K_MAIN}, half-life {PLANTED_HALF_LIFE} d, "
            f"{PLANTED_UNIVERSES} universes x {PLANTED_SEEDS} seeds, budget {B_MAX}); long SA below the planted value: "
            + ", ".join(f"{o} {sum(v for (k, oo), v in P['long_below'].items() if oo == o)}/{PLANTED_UNIVERSES}" for o in OBJS))
        log(pl.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
        # found and at_least are shares of the runs: the rule asks methods 6-8 for 1, every run
        guided = pl[pl.method.isin(("filter_an", "filter_lgbm", "filter_sage"))]
        planted_pass = dict(nu=bool((guided[guided.obj == "nu"].found == 1).all()),
                            spread=bool((guided[guided.obj == "spread"].at_least == 1).all()))
        log(f"  rule (every run of 6, 7, 8: nu the planted support, spread a value at most the planted one): {planted_pass}")
    except FileNotFoundError:
        log("\ncontrol (b): not run")
        planted_pass = None
    # Out of sample and trading, descriptive
    T, O = oos_trading(D, X)
    log("\nout of sample (B = 4000), descriptive: Spearman in-sample value vs out-of-sample measure over windows x seeds; "
        "net Sharpe of the seeds traded side by side; DSR with the trials below; drawdown in % of the capital")
    log(T.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    # Costs of the training data and payback
    # (payback in test windows: the records' evaluations over the median evaluations saved per window; never if
    # nothing is saved)
    pay = []
    for r in S1.itertuples():
        e_c = per_date(D, r.classical, r.obj, B_MAX, "evals_hit_c")
        e_m = per_date(D, r.model, r.obj, B_MAX, "evals_hit_c")
        saving = float((e_c - e_m).median())
        pay.append(dict(obj=r.obj, model=r.model, records_evals=tr["e_rec"][r.obj], saving_per_date=saving,
                        payback_dates=tr["e_rec"][r.obj] / saving if saving > 0 else np.inf))
    pay = pd.DataFrame(pay)
    log(f"\ntraining data: records {tr['e_rec']} evaluations ({tr['n_rec']} moves); tuning runs {tr['tune_evals']:,} "
        f"evaluations (every method); payback against S1's classical competitor:")
    log(pay.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    MT = pd.DataFrame(tr["model_times"])
    fin = MT[MT.stage == "final"].groupby(["obj", "model"]).seconds.sum()
    log("training of the final models (seconds; excluded from the times to the hit), and per test window over "
        f"{len(TEST_STEPS)} windows: " + "; ".join(f"{o} {m} {v:.0f} s ({v / len(TEST_STEPS):.1f} s)" for (o, m), v in fin.items()))
    try:
        sec = load(tag, "secondary")
        for K, d in sec.items():
            Sk = summary_table(add_prep(d["D"], dict(t_node=te["t_node"], prep=te["prep"])))
            log(f"\nsecondary, K = {K} (configurations and models of K = 10; descriptive):")
            for obj in OBJS:
                log(f"{obj}\n" + Sk[Sk.obj == obj][["method", "regret_1000", "regret_4000", "evals_hit", "hit_share",
                                                    "seconds_hit"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
            Sk.assign(part=f"secondary_k{K}").to_csv(out_dir(tag) / f"exp38_secondary_k{K}.csv", index=False)
    except FileNotFoundError:
        log("\nsecondary K: not run")
    # The preregistered predictions: p1 both learned filters better than SA from random at 1,000 on both
    # objectives (median difference < 0, Wilcoxon p <= 0.05); p2-p4 S1-S3; p5 some net Sharpe above 0.3
    pred = dict(
        p1=bool(all((lambda d: d.median() < 0 and wilcox(d) <= 0.05)(
            per_date(D, m, o, BUDGETS[0], "regret", "mean") - per_date(D, "sa_random", o, BUDGETS[0], "regret", "mean"))
            for m in LEARNED for o in OBJS)),
        p2=s1, p3=s2, p4=s3, p5=bool((T.sharpe > 0.3).any()))
    log(f"\npredictions, outcomes: {pred}")
    paths = figures(D, te["grid"], S)
    log("figures: " + ", ".join(str(p) for p in paths))
    # One CSV of the summaries
    parts = [S.assign(part="summary"), S1.assign(part="s1"), S1p.assign(part="s1_posterior"), S2.assign(part="s2"),
             S3.assign(part="s3"), perm.assign(part="permutation"), T.assign(part="oos_trading"), pay.assign(part="payback"),
             tr["variants"].assign(part="filter_variants"),
             pd.DataFrame([dict(part="prediction", name=k, outcome=v) for k, v in pred.items()])]
    if pl is not None:
        parts.append(pl.assign(part="planted"))
    out = pd.concat(parts, ignore_index=True)
    out = out[["part"] + [c for c in out.columns if c != "part"]]
    out.to_csv(out_dir(tag) / "exp38_guided_search.csv", index=False)
    # With the planted control, its rule appended and the CSV written again
    if pl is not None:
        out = pd.concat([out, pd.DataFrame([dict(part="planted_rule", name=k, outcome=v) for k, v in planted_pass.items()])],
                        ignore_index=True)
        out.to_csv(out_dir(tag) / "exp38_guided_search.csv", index=False)
    if tag == "main":
        write_macros(tr, S, S1, S2, S3, perm, pl, T, pay, pred, s1, s2, s3)
        if planted_pass is not None:
            Numbers().set("search_planted_nu_pass", "yes" if planted_pass["nu"] else "no").set(
                "search_planted_spread_pass", "yes" if planted_pass["spread"] else "no").write()
    return dict(S=S, S1=S1, S2=S2, S3=S3, perm=perm, planted=pl, oos=T, payback=pay, pred=pred)


def write_macros(tr, S, S1, S2, S3, perm, pl, T, pay, pred, s1, s2, s3):
    """Macros with the prefix Search (letters only); the store is read just before writing."""
    # n.set(name, value, decimals): snake_case names, the macro numSearch... in numbers.tex
    n = Numbers()
    yn = lambda x: "yes" if x else "no"
    for r in S.itertuples():
        k = f"search_{r.obj}_{TAGS[r.method]}"
        (n.set(f"{k}_regret_one", r.regret_1000, 3).set(f"{k}_regret_four", r.regret_4000, 3)
         .set(f"{k}_hit_evals", float(r.evals_hit), 0).set(f"{k}_hit_share", 100 * r.hit_share, 0)
         .set(f"{k}_hit_seconds", r.seconds_hit, 2))
    for r in S1.itertuples():
        k = f"search_sone_{r.obj}_{TAGS[r.model]}"
        (n.set(f"{k}_ratio", r.ratio, 2).set(f"{k}_p", p_value(r.p_holm)).set(f"{k}_faster", r.faster, 0)
         .set(f"{k}_slower", r.slower, 0).set(f"{k}_pass", yn(r.passes)))
        n.set(f"search_sone_{r.obj}_classical", TAGS[r.classical])
    n.set("search_sone", yn(s1)).set("search_stwo", yn(s2))
    n.set("search_sthree", "n/a" if s3 is None else yn(s3))
    for r in S2.itertuples():
        n.set(f"search_stwo_{r.obj}_diff", r.median_diff, 3).set(f"search_stwo_{r.obj}_p", p_value(r.p_holm))
    for r in S3.itertuples():
        k = f"search_sthree_{r.obj}_{TAGS[r.model]}"
        n.set(f"{k}_seconds", r.seconds_model, 2).set(f"{k}_classical", r.seconds_classical, 2)
    for r in perm.itertuples():
        n.set(f"search_perm_{r.obj}_p", p_value(r.p_regret)).set(f"search_perm_{r.obj}_back", yn(r.back_to_3))
    if pl is not None:
        for r in pl.itertuples():
            n.set(f"search_planted_{r.obj}_{TAGS[r.method]}_found", 100 * r.found, 0)
            n.set(f"search_planted_{r.obj}_{TAGS[r.method]}_atleast", 100 * r.at_least, 0)
    for r in T.itertuples():
        k = f"search_oos_{r.obj}_{TAGS[r.method]}"
        (n.set(f"{k}_sharpe", r.sharpe, 2).set(f"{k}_dsr", r.dsr, 3).set(f"{k}_spearman", r.spearman, 3)
         .set(f"{k}_drawdown", 100 * r.max_drawdown, 1).set(f"{k}_turnover", r.turnover_year, 1))
    n.set("search_oos_trials", int(T.trials.iloc[0]), 0)
    for r in pay.itertuples():
        n.set(f"search_payback_{r.obj}_{TAGS[r.model]}", "never" if not np.isfinite(r.payback_dates) else r.payback_dates, 0)
    for o in OBJS:
        n.set(f"search_records_{o}_evals", int(tr["e_rec"][o]), 0).set(f"search_records_{o}_moves", int(tr["n_rec"][o]), 0)
    n.set("search_tuning_evals", int(tr["tune_evals"]), 0)
    n.set("search_local_spearman", float(np.median(tr["local_spearman"])), 3)
    n.set("search_configs", len(GRID_M) * len(GRID_PHI) + 2, 0)
    for k, v in pred.items():
        n.set(f"search_prediction_{['one', 'two', 'three', 'four', 'five'][int(k[1]) - 1]}",
              "n/a" if v is None else yn(v))
    n.write()


def compare(log=print):
    """md5 of the CSVs (times excluded) of the tags main and repro; a repro of the
    first n test windows is compared with the same rows of main."""
    a, b = out_dir("main"), out_dir("repro")
    md5 = lambda txt: hashlib.md5(txt.encode()).hexdigest()
    same = True
    # The tuning is always complete in both tags; the runs and anytime curves whole if repro ran every test window,
    # else main's rows of repro's windows against repro's file
    for name in ("exp38_tuning.csv", "exp38_tuning_runs.csv"):
        x, y = md5((a / name).read_text()), md5((b / name).read_text())
        log(f"  {name}: {x} vs {y} {'same' if x == y else 'DIFFERENT'}")
        same &= x == y
    full = (b / "exp38_runs.csv").exists()
    for name in ("exp38_runs", "exp38_anytime"):
        if full:
            x, y = md5((a / f"{name}.csv").read_text()), md5((b / f"{name}.csv").read_text())
        else:
            f = sorted(b.glob(f"{name}_first*.csv"))[0]
            y_txt = f.read_text()
            keys = set(pd.read_csv(f).key)
            M = pd.read_csv(a / f"{name}.csv")
            x, y = md5(M[M.key.isin(keys)].to_csv(index=False)), md5(y_txt)
        log(f"  {name}: {x} vs {y} {'same' if x == y else 'DIFFERENT'}")
        same &= x == y
    log(f"reproducibility: {'identical' if same else 'NOT identical'}")
    n = Numbers()
    n.set("search_repro", "yes" if same else "no").write()
    return same


# ---------------------------------------------------------------- command line
# The stages run in the order below, whatever the order of the flags; --train runs self_test first
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--trial", action="store_true", help="steps 1-2: time every piece and estimate the stages")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--first", type=int, default=None, help="--test on the first n test windows only")
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--secondary", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--smoke", action="store_true",
                    help="every stage at a small size on training steps only (1-9; the 'test' on 8-9), tag smoke")
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.smoke:
        # A dry run of the code paths: nothing here touches the test steps
        TRAIN_STEPS, FIT_STEPS, VAL_STEPS, TEST_STEPS = (1, 2, 3, 4, 5, 6), (1, 2, 3, 4), (5, 6), (8, 9)
        BUDGETS, LONG_BUDGET, LONG_RESTARTS, REC_SA_MOVES = (200, 400, 800), 3000, 2, 300
        B_MAX = BUDGETS[-1]
        GRID_LOG = np.unique(np.round(np.logspace(0, np.log10(B_MAX), 30)).astype(int))
        SEEDS_TUNE, SEEDS_TEST, PLANTED_UNIVERSES, PLANTED_SEEDS = 1, 2, 1, 1
        cfg.GNN_PARAMS = dict(cfg.GNN_PARAMS, max_epochs=2, patience=1)      # in memory only
        a.tag = "smoke"
    if a.self_test:
        assert all(self_test().values())
    if a.trial:
        trial(a.workers)
    if a.train:
        assert all(self_test().values())
        stage_train(a.tag, a.workers)
    if a.test:
        stage_test(a.tag, a.workers, first=a.first)
    if a.planted:
        stage_planted(a.tag, a.workers)
    if a.secondary:
        stage_secondary(a.tag, a.workers)
    if a.report:
        report(a.tag)
    if a.compare:
        compare()
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")
