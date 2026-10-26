"""exp39, pilot: the surrogate for an expensive objective, the bootstrap-robust nu.

Preregistered in results/exp39_preregistration.md. exp38 lost in seconds because one exact evaluation (20-60 us)
costs as much as a model's inference. Here the objective is expensive and is the one that would be needed:

    nu_boot(S)  80th percentile, over B_BOOT stationary-bootstrap resamplings (Politis-Romano, mean block BLOCK days)
                of the daily changes of the N log prices resampled together (levels rebuilt as in exp27), of part
                one's nu of the support: VAR(1) with drift of the whole N-asset universe (fit_var1, covariance,
                support_nu with the full numerator), A and Gamma_0 fitted once per resampling.

Part one's universes and steps (exp04: N = 30, K = 5, 250-day windows, 5 universes x 41 steps); 10 training
windows on steps 1-20 and 20 test windows on steps 22-41 (fixed rule, WINDOWS). Truth: nu_boot on all 142,506
supports. Every method scores every support cheaply, evaluates nu_boot exactly on the b best (b in BUDGETS) and
returns the best of them:

    P0  nu (point estimate)               P3  nu_boot with B_CHEAP resamplings (its own stream)
    P1  nu with exp25's variance floor    L1  LightGBM on the support's features, label the rank of nu_boot
    P2  max of nu on the two halves       L2  exp18's GraphSAGE (+ the same features), same labels and data
    R   b random supports (control)

Stages (one process, every library on one thread: the seconds are a metric; cache in results/exp39_cache/<tag>):
    --trial      times on one training window, estimate of the run; writes a log only
    --train      training windows: truth, scores, features; L1 and L2; the best classical per b
    --test       test windows: first the truth of every window and the gate, then the methods [--first n, --tag]
    --report     tables, the rule, out of sample, macros (prefix Robust)
    --compare    the rows of the tag repro (first REPRO_FIRST test windows) against main, byte for byte
"""
import os, sys, pathlib, time, argparse, pickle, hashlib, importlib.util, copy
# One thread for every library before any of them loads: the seconds of the methods are a metric
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
# As in exp38: on this machine torch fails to load once numpy's MKL has run, so it is imported first
import torch  # noqa: E402

from itertools import combinations
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import rankdata, wilcoxon

import config as cfg
from src.data_io import load_prices
from src.estimation import fit_var1, covariance
from src.features import support_nu
from src.graph import edges, node_features
from src.diagnostics import phi2, half_life, sign_test
from src.reporting import Numbers, p_value


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """Import experiments/<name>.py as a module and return it."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP18 = _load("exp18_gnn")                   # Relational (GraphSAGE layer), COINT_CENTER: the GNN of part one
EXP38 = _load("exp38_guided_search")         # LGBM_FILTER (LightGBM regression), holm

# ---------------------------------------------------------------- parameters of exp39
SEED39 = cfg.SEED + 34                       # 107, the first free stream after exp38's SEED + 33
N, K = cfg.N_ASSETS, cfg.K                   # 30, 5
B_BOOT, B_CHEAP, BLOCK, QUANT = 100, 5, 10, 80   # resamplings, P3's resamplings, mean block (days), percentile
BUDGETS = (713, 2850)                        # 0.5% and 2% of the 142,506 supports
FLOOR_Q = cfg.DENOISE_PLANTED_FLOOR_Q        # P1: exp25's floor, the median of the in-sample variance (its part B)
GATE_MAX = 17                                # the gate fails if the argmins coincide in more test windows
N_OOS_RANDOM = 100                           # random supports of the out-of-sample reference
METHODS = ("P0", "P1", "P2", "P3", "L1", "L2", "R")
CLASSICAL, LEARNED = ("P0", "P1", "P2", "P3"), ("L1", "L2")
# the double run: the test stage again on the first 3 test windows (tag repro, the main run's models)
REPRO_FIRST = 3
LGBM = dict(EXP38.LGBM_FILTER, objective="regression", seed=SEED39, num_threads=8)
LGBM_ROUNDS = EXP38.LGBM_FILTER_ROUNDS       # 300
GNN_P = cfg.GNN_PARAMS                       # exp18's: 2 layers, 64 units, dropout 0.1, Adam 1e-3, wd 1e-4, 100 epochs, patience 10, 3 seeds
GNN_CHUNK = 16384                            # candidates per gradient step (exp38's batch of moves)
TRAIN_THREADS = 8                            # LightGBM and torch while training (excluded from the seconds)
TAGS = {"P0": "pzero", "P1": "pone", "P2": "ptwo", "P3": "pthree", "L1": "lone", "L2": "ltwo", "R": "random"}
BTAG = {713: "small", 2850: "large"}
# Codes of the random streams: default_rng([SEED39, code, ...]) does not depend on the order of the loops
S_BOOT, S_CHEAP, S_RANDOM, S_OOS, S_GNN = range(5)
SUB = np.array(list(combinations(range(N), K)), dtype=np.int64)       # the 142,506 supports, sorted rows
PAIRS = np.array(list(combinations(range(K), 2)))                      # the 10 pairs inside a support
FEATS = ("nu", "nu_rank", "p1", "var", "var_rank", "p2", "p2_rank", "log_cond", "corr_mean", "corr_max",
         "vol_mean", "vol_max", "beta_mean", "beta_max", "avgcorr_mean", "avgcorr_max")


def windows():
    """The fixed rule: training on steps 2, 4, ..., 20, test on steps 22, ..., 41; the universes in turn
    (1, 2, ..., 5, 1, ...), so 2 training and 4 test windows per universe, equispaced. (universe, step)."""
    train = [(1 + i % 5, 2 * (i + 1)) for i in range(10)]
    test = [(1 + i % 5, 22 + i) for i in range(20)]
    return train, test


def seed(*parts):
    """Seed of a random stream, [SEED39, code, ...]: independent of the order of the loops."""
    return [SEED39, *(int(x) for x in parts)]


def out_dir(tag):
    """Directory of the CSV outputs: results/ for the tag main, results/exp39_<tag>/ otherwise (created)."""
    d = cfg.RESULTS if tag == "main" else cfg.RESULTS / f"exp39_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(tag):
    """Directory of the cached stage outputs, results/exp39_cache/<tag>/ (created)."""
    d = cfg.RESULTS / "exp39_cache" / tag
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


# the universes of panel(), built once per process
_PANEL = {}


def panel():
    """exp04's universes (its seed, drawn first) as (T, N) log-price arrays."""
    if not _PANEL:
        prices = load_prices()
        rng = np.random.default_rng(cfg.WF_SEED)
        cols = [rng.choice(prices.columns, cfg.N_ASSETS, replace=False) for _ in range(cfg.WF_UNIVERSES)]
        _PANEL.update({u + 1: prices[c].values for u, c in enumerate(cols)})
    return _PANEL


def window(u, s):
    """exp04's step s of universe u: the T_IN days before t and the T_OUT days after."""
    X = panel()[u]
    t = cfg.T_IN + (s - 1) * cfg.T_OUT
    return X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]


# ---------------------------------------------------------------- the expensive objective
def boot_indices(n, rng, mean_block=BLOCK):
    """Politis and Romano's (1994) stationary bootstrap of n days: a block starts at a uniform day, each next day
    continues the block (circularly) with probability 1 - 1/mean_block, else a new block starts."""
    new, start = rng.random(n) < 1.0 / mean_block, rng.integers(0, n, n)
    idx = np.empty(n, dtype=np.int64)
    idx[0] = start[0]
    for t in range(1, n):
        idx[t] = start[t] if new[t] else (idx[t - 1] + 1) % n
    return idx


def resample_fits(S_in, n_res, rng):
    """(A, Gamma_0) of n_res resamplings: the daily changes of the N series resampled together, the levels
    rebuilt from the first day (exp27's convention), part one's VAR(1) with drift and covariance of the levels."""
    dX = np.diff(S_in, axis=0)
    out = []
    for _ in range(n_res):
        Xs = np.vstack([S_in[:1], S_in[0] + np.cumsum(dX[boot_indices(len(dX), rng)], axis=0)])
        out.append((fit_var1(Xs), covariance(Xs)))
    return out


def nu_boot(fits, sup, q=QUANT):
    """The q-th percentile over the resamplings of nu on each support; an undefined nu counts as +inf."""
    V = np.empty((len(fits), len(sup)))
    for r, (A, G) in enumerate(fits):
        V[r] = support_nu(A, G, sup)[0]
    with np.errstate(invalid="ignore"):
        p = np.percentile(np.where(np.isfinite(V), V, np.inf), q, axis=0)
    return np.where(np.isnan(p), np.inf, p)


def truth(u, s, S_in):
    """nu_boot on every support (the exact enumeration), timed: the resamplings and the enumeration."""
    t0 = time.perf_counter()
    fits = resample_fits(S_in, B_BOOT, np.random.default_rng(seed(S_BOOT, u, s)))
    t_setup = time.perf_counter() - t0
    t0 = time.perf_counter()
    f = nu_boot(fits, SUB)
    t_enum = time.perf_counter() - t0
    # the window's references: the argmin, the 10 best, f_min and the median of the finite values (regret 0 and 1)
    order = np.argsort(f, kind="stable")
    return dict(f=f, argmin=int(order[0]), top10=order[:10].copy(), f_min=float(f[order[0]]),
                f_med=float(np.median(f[np.isfinite(f)])), t_setup=t_setup, t_enum=t_enum)


# ---------------------------------------------------------------- cheap scores and features (lower = better)
def pct(x):
    """Percentile rank inside the window, NaN and +inf last."""
    x = np.where(np.isfinite(x), x, np.inf)
    return rankdata(x, method="average") / len(x)


def scores_and_features(S_in, u, s):
    """Every cheap score and L1's features of the 142,506 supports, each piece timed:
    nu (P0), the variance w' G_SS w of the unit-norm minimum-nu weights and exp25's floor (P1), the two halves
    (P2), nu_boot with B_CHEAP resamplings (P3), the rest of the features (condition number, |correlation| of
    the returns inside the support, exp18's node features aggregated over the support)."""
    t = {}
    # P0: nu of every support from one VAR(1) with drift and one Gamma_0 of the window
    t0 = time.perf_counter()
    A, G = fit_var1(S_in), covariance(S_in)
    nu, W = support_nu(A, G, SUB)
    t["nu"] = time.perf_counter() - t0
    # the in-sample variance w' G_SS w of each support's unit-norm minimum-nu weights
    t0 = time.perf_counter()
    Gss = G[SUB[:, :, None], SUB[:, None, :]]
    var = np.einsum("mi,mij,mj->m", W, Gss, W)
    t["var"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ok = np.isfinite(nu) & np.isfinite(var)
    keep = ok & (var >= np.quantile(var[ok], FLOOR_Q))         # exp25's selection rule, as a score
    p1 = np.where(keep, nu, np.inf)
    t["floor"] = time.perf_counter() - t0
    # P2: the larger of nu on the first and on the second half of the window (a VAR on each)
    t0 = time.perf_counter()
    h = len(S_in) // 2
    halves = [support_nu(fit_var1(Y), covariance(Y), SUB)[0] for Y in (S_in[:h], S_in[h:])]
    p2 = np.maximum(*[np.where(np.isfinite(x), x, np.inf) for x in halves])
    t["halves"] = time.perf_counter() - t0
    # P3: nu_boot with B_CHEAP resamplings of its own stream (not the truth's)
    t0 = time.perf_counter()
    p3 = nu_boot(resample_fits(S_in, B_CHEAP, np.random.default_rng(seed(S_CHEAP, u, s))), SUB)
    t["cheap"] = time.perf_counter() - t0
    # the other features: log10 condition number of G_SS, |correlation| of the daily changes over the support's 10
    # pairs, exp18's node features aggregated over the support; non-finite values become NaN (LightGBM's missing)
    t0 = time.perf_counter()
    ev = np.linalg.eigvalsh((Gss + Gss.transpose(0, 2, 1)) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_cond = np.log10(ev[:, -1] / ev[:, 0])
    R = np.diff(S_in, axis=0)
    C = np.abs(np.corrcoef(R.T))
    pc = C[SUB[:, PAIRS[:, 0]], SUB[:, PAIRS[:, 1]]]
    nf = node_features(S_in)
    F = dict(nu=nu, nu_rank=pct(nu), p1=np.where(keep, nu, np.nan), var=var, var_rank=pct(-var), p2=p2,
             p2_rank=pct(p2), log_cond=log_cond, corr_mean=pc.mean(1), corr_max=pc.max(1))
    for name, key in (("vol", "vol"), ("beta", "beta"), ("avgcorr", "avg_corr")):
        v = nf[key][SUB]
        F[f"{name}_mean"], F[f"{name}_max"] = v.mean(1), v.max(1)
    X = np.column_stack([F[f] for f in FEATS]).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    t["features"] = time.perf_counter() - t0
    return dict(P0=nu, P1=p1, P2=p2, P3=p3, X=X), t, (A, G)


def graph_inputs(S_in):
    """exp18's graph of the window: node features vol, beta, avg_corr; edges corr, pcorr, coint (signed)."""
    E, Fn = edges(S_in), node_features(S_in)
    return np.column_stack([Fn["vol"], Fn["beta"], Fn["avg_corr"]]), np.nan_to_num(np.stack([E["corr"], E["pcorr"], E["coint"]], axis=-1))


# ---------------------------------------------------------------- L2: exp18's GraphSAGE as a score of the supports
class SupportGNN(torch.nn.Module):
    """exp18's GNN (GraphSAGE, '+feat'): node embeddings by its Relational layers on the three relations, a
    support's K embeddings pooled by sum and max, its standardised features concatenated, a 2-layer MLP."""

    def __init__(self, n_feat):
        """n_feat: the number of support features concatenated to the pooled embeddings (L1's 16)."""
        super().__init__()
        nn = torch.nn
        h = GNN_P["hidden"]
        dims = [3] + [h] * GNN_P["layers"]
        self.layers = nn.ModuleList([EXP18.Relational("sage", dims[i], h) for i in range(GNN_P["layers"])])
        self.drop = nn.Dropout(GNN_P["dropout"])
        self.head = nn.Sequential(nn.Linear(2 * h + n_feat, h), nn.ReLU(), nn.Dropout(GNN_P["dropout"]), nn.Linear(h, 1))

    def forward(self, q, idx):
        """Scores (len(idx),) of the supports SUB[idx] of the window q (gnn_tensors' output); higher = better label."""
        # node embeddings of the window's graph (a batch of one), SAGE's row-normalised weights as the relation
        H = q["t_nodes"][None]
        b = {"sage": q["t_sage"][None]}
        for layer in self.layers:
            H = self.drop(torch.relu(layer(H, b)))
        Z = H[0][q["t_cand"][idx]]                                 # (n, K, h)
        return self.head(torch.cat([Z.sum(1), Z.max(1).values, q["t_feat"][idx]], dim=-1))[:, 0]


def gnn_stats(qs):
    """exp18's standardise: node, edge and feature statistics of the training queries only."""
    off = ~np.eye(N, dtype=bool)
    nodes = np.concatenate([q["nodes"] for q in qs])
    fe = np.concatenate([q["X"] for q in qs]).astype(np.float64)
    f_sd = np.nanstd(fe, 0)
    return dict(n_mu=nodes.mean(0), n_sd=nodes.std(0), f_mu=np.nanmean(fe, 0), f_sd=np.where(f_sd > 0, f_sd, 1.0))


def gnn_tensors(q, st):
    """exp18's standardise for one query: |corr|, |pcorr| and the logistic of the Engle-Granger -t as SAGE's
    row-normalised weights (no self edges), standardised nodes and features, the label."""
    c = q["signed"]
    eye = np.eye(N, dtype=bool)
    W = np.stack([np.abs(c[..., 0]), np.abs(c[..., 1]),
                  1 / (1 + np.exp(-(c[..., 2] - EXP18.COINT_CENTER) / cfg.GNN_COINT_SCALE))])
    W[:, eye] = 0.0
    rs = W.sum(-1, keepdims=True)
    out = dict(t_nodes=torch.tensor((q["nodes"] - st["n_mu"]) / st["n_sd"], dtype=torch.float32),
               t_sage=torch.tensor(np.divide(W, rs, out=np.zeros_like(W), where=rs > 0), dtype=torch.float32),
               t_cand=torch.tensor(SUB), t_feat=torch.tensor(np.nan_to_num((q["X"] - st["f_mu"]) / st["f_sd"]), dtype=torch.float32))
    if "label" in q:
        out["t_label"] = torch.tensor(q["label"], dtype=torch.float32)
    return out


def gnn_mse(model, q):
    """Mean squared error of the model on every support of the window q, in chunks of GNN_CHUNK, no gradient."""
    with torch.no_grad():
        n = len(q["t_label"])
        return float(sum(((model(q, torch.arange(a, min(a + GNN_CHUNK, n))) - q["t_label"][a:a + GNN_CHUNK]) ** 2).sum()
                         for a in range(0, n, GNN_CHUNK)) / n)


def fit_gnn(fit_q, val_q, sd, epochs=None):
    """exp18's training (Adam, its hyperparameters) in mini-batches of GNN_CHUNK supports of one window, MSE on
    the label standardised inside the window (exp18's 'realized' loss); early stopping on val_q unless a fixed
    number of epochs is given; the best state restored."""
    torch.manual_seed(sd)
    rng = np.random.default_rng(sd)
    model = SupportGNN(fit_q[0]["t_feat"].shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=GNN_P["lr"], weight_decay=GNN_P["weight_decay"])
    best, state, wait, best_epoch = np.inf, None, 0, 0
    for epoch in range(1, (epochs or GNN_P["max_epochs"]) + 1):
        model.train()
        # one epoch: the fitting windows in random order, each window's supports in random mini-batches
        for qi in rng.permutation(len(fit_q)):
            q = fit_q[qi]
            order = rng.permutation(len(q["t_label"]))
            for a in range(0, len(order), GNN_CHUNK):
                idx = torch.tensor(order[a:a + GNN_CHUNK])
                loss = ((model(q, idx) - q["t_label"][idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        # a fixed number of epochs (the trial): no validation, the last state kept
        if epochs is not None:
            continue
        model.eval()
        vl = float(np.mean([gnn_mse(model, q) for q in val_q]))
        if vl < best:
            best, wait, best_epoch, state = vl, 0, epoch, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= GNN_P["patience"]:
                break
    if state is not None:
        model.load_state_dict(state)
    model.eval()
    return model, dict(best_epoch=best_epoch if epochs is None else epochs, val_loss=best, stop_epoch=epoch)


def gnn_score(models, q):
    """Mean over the seeds' models of the score of every support; lower = better (the sign flipped)."""
    with torch.no_grad():
        n = len(SUB)
        s = sum(torch.cat([m(q, torch.arange(a, min(a + GNN_CHUNK, n))) for a in range(0, n, GNN_CHUNK)]).numpy()
                for m in models) / len(models)
    return -s.astype(np.float64)


# ---------------------------------------------------------------- a method on one window
def pick(score, b):
    """Indices of the b supports with the lowest score (ties: index order)."""
    return np.argsort(score, kind="stable")[:b]


def evaluate(fits, top, T):
    """nu_boot exactly on the supports top (timed); the best of them and the window's metrics."""
    t0 = time.perf_counter()
    f = nu_boot(fits, SUB[top])
    t_eval = time.perf_counter() - t0
    i = int(top[int(np.argmin(f))])
    # regret (f - f_min) / (f_med - f_min); same: the exact values equal the truth's (the same resamplings)
    return dict(found=i, f_found=float(T["f"][i]), hit=i == T["argmin"],
                regret=(T["f"][i] - T["f_min"]) / (T["f_med"] - T["f_min"]),
                recall10=len(set(top.tolist()) & set(T["top10"].tolist())) / 10,
                t_eval=t_eval, same=bool(np.array_equal(f, T["f"][top])))


def metrics_from_truth(score, b, T):
    """The same metrics on a training window from the truth (no new evaluation, nothing timed)."""
    top = pick(score, b)
    i = int(top[int(np.argmin(T["f"][top]))])
    return dict(found=i, hit=i == T["argmin"], regret=(T["f"][i] - T["f_min"]) / (T["f_med"] - T["f_min"]),
                recall10=len(set(top.tolist()) & set(T["top10"].tolist())) / 10)


def choose_classical(rows):
    """Per b: the classical method with most training windows hit; ties: lower median regret, lower mean regret,
    the order P0, P1, P2, P3."""
    D = pd.DataFrame(rows)
    best = {}
    for b in BUDGETS:
        g = D[(D.b == b) & D.method.isin(CLASSICAL)]
        T = g.groupby("method").agg(hits=("hit", "sum"), med=("regret", "median"), mean=("regret", "mean")).reset_index()
        T["pos"] = [CLASSICAL.index(m) for m in T.method]
        T = T.sort_values(["hits", "med", "mean", "pos"], ascending=[False, True, True, True], kind="stable")
        best[b] = T.method.iloc[0]
    return best


# ---------------------------------------------------------------- stage: training windows and the models
def stage_train(tag, log=print):
    """Training stage on the 10 training windows: the truth, the cheap scores and features, the best classical per b
    (from the truth), L1 and L2 fitted, their in-sample metrics. Cached as train; writes exp39_train_runs.csv."""
    t_all = time.perf_counter()
    train, _ = windows()
    torch.set_num_threads(1)
    log(f"\n=================== training windows {train}: truth (B = {B_BOOT}), scores, features", flush=True)
    W = {}
    for u, s in train:
        S_in, _ = window(u, s)
        T = truth(u, s, S_in)
        sc, t, _ = scores_and_features(S_in, u, s)
        nodes, signed = graph_inputs(S_in)
        W[(u, s)] = dict(T=T, sc=sc, t=t, nodes=nodes, signed=signed)
        log(f"  universe {u} step {s:2d}: truth {T['t_setup'] + T['t_enum']:.0f} s, argmin {SUB[T['argmin']].tolist()} "
            f"nu_boot {T['f_min']:.4f} (median {T['f_med']:.4f}); argmin of nu {SUB[int(np.nanargmin(sc['P0']))].tolist()}", flush=True)
    # The classical methods on the training windows (from the truth) and the best of them per b
    rows = []
    for (u, s), w in W.items():
        for m in CLASSICAL:
            for b in BUDGETS:
                rows.append(dict(universe=u, step=s, method=m, b=b, **metrics_from_truth(w["sc"][m], b, w["T"])))
    best_c = choose_classical(rows)
    Tr = pd.DataFrame(rows)
    log("  classical methods on the training windows (hits of 10, median regret):\n"
        + Tr.groupby(["method", "b"]).agg(hits=("hit", "sum"), regret=("regret", "median"), recall10=("recall10", "mean"))
        .unstack("b").to_string(float_format=lambda x: f"{x:.4f}") + f"\n  best classical per b: {best_c}")
    # L1: LightGBM regression on the rank of nu_boot inside the window (fitted twice: deterministic)
    X = np.vstack([w["sc"]["X"] for w in W.values()])
    y = np.concatenate([pct(w["T"]["f"]) for w in W.values()])
    t0 = time.perf_counter()
    l1 = lgb.train(LGBM, lgb.Dataset(X, y, feature_name=list(FEATS)), num_boost_round=LGBM_ROUNDS).model_to_string()
    t_l1 = time.perf_counter() - t0
    same_l1 = l1 == lgb.train(LGBM, lgb.Dataset(X, y, feature_name=list(FEATS)), num_boost_round=LGBM_ROUNDS).model_to_string()
    log(f"  L1: LightGBM on {len(y):,} supports of {len(W)} windows, {t_l1:.0f} s; fitted twice, identical: {same_l1}", flush=True)
    # L2: exp18's protocol, early stopping on the last training universe's windows (universe 5), the early-stopped
    # model of each seed kept (no refit), the score the mean of the seeds
    torch.set_num_threads(TRAIN_THREADS)
    torch.use_deterministic_algorithms(True)
    # the label: the percentile rank of nu_boot standardised inside the window, sign flipped (higher = better)
    qs = {k: dict(nodes=w["nodes"], signed=w["signed"], X=w["sc"]["X"],
                  label=(lambda r: -(r - r.mean()) / r.std())(pct(w["T"]["f"]))) for k, w in W.items()}
    val_k = [k for k in qs if k[0] == 5]
    fit_k = [k for k in qs if k[0] != 5]
    st = gnn_stats([qs[k] for k in fit_k])
    fit_t, val_t = [gnn_tensors(qs[k], st) for k in fit_k], [gnn_tensors(qs[k], st) for k in val_k]
    t0 = time.perf_counter()
    models, glogs = [], []
    for i in range(GNN_P["seeds"]):
        # seed i's torch and numpy seed: one integer drawn from the stream [SEED39, S_GNN, i]
        sd = int(np.random.SeedSequence(seed(S_GNN, i)).generate_state(1)[0])
        m, lg = fit_gnn(fit_t, val_t, sd)
        models.append(m.state_dict())
        glogs.append(lg)
        log(f"  L2 seed {i}: best epoch {lg['best_epoch']} (stop {lg['stop_epoch']}), validation MSE {lg['val_loss']:.4f}", flush=True)
    t_l2 = time.perf_counter() - t0
    torch.set_num_threads(1)
    log(f"  L2: exp18's GraphSAGE (+feat), {GNN_P['seeds']} seeds, {t_l2:.0f} s")
    # L1 and L2 on the training windows (in sample, for the record)
    l1b = lgb.Booster(model_str=l1)
    gm = [SupportGNN(len(FEATS)) for _ in models]
    for m, sdict in zip(gm, models):
        m.load_state_dict(sdict)
        m.eval()
    for (u, s), w in W.items():
        for name, score in (("L1", l1b.predict(w["sc"]["X"], num_threads=1)), ("L2", gnn_score(gm, gnn_tensors(qs[(u, s)], st)))):
            for b in BUDGETS:
                rows.append(dict(universe=u, step=s, method=name, b=b, **metrics_from_truth(score, b, w["T"])))
    Tr = pd.DataFrame(rows)
    Tr.to_csv(out_dir(tag) / "exp39_train_runs.csv", index=False)
    save(tag, "train", dict(windows={k: dict(T={kk: v for kk, v in w["T"].items() if kk != "f"}, t=w["t"]) for k, w in W.items()},
                            truth_f={k: w["T"]["f"] for k, w in W.items()}, best_c=best_c, rows=Tr, l1=l1, same_l1=same_l1,
                            gnn=models, gnn_stats=st, gnn_logs=glogs, t_l1=t_l1, t_l2=t_l2))
    log(f"  training stage: {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- stage: test windows (gate first, then the methods)
def stage_test(tag, first=None, log=print, models_tag="main"):
    """Test stage on the 20 test windows (the first `first` only, if given). Pass 1: the truth of every window and
    the gate; pass 2 (if the gate passes, or always with first): every method at each b, timed, and the out of
    sample. The models are those of models_tag. Cached as test_truth and test; writes the truth, runs, times and
    out-of-sample CSVs."""
    t_all = time.perf_counter()
    _, test = windows()
    test = test if first is None else test[:first]
    torch.set_num_threads(1)
    # Pass 1: the truth of every test window (the exact enumeration, timed) and the gate
    log(f"\n=================== test windows {test[0]}..{test[-1]}: pass 1, the truth (B = {B_BOOT}) and the gate", flush=True)
    truths, gate_rows = {}, []
    for u, s in test:
        S_in, _ = window(u, s)
        T = truth(u, s, S_in)
        nu = support_nu(fit_var1(S_in), covariance(S_in), SUB)[0]
        a_nu = int(np.argmin(np.where(np.isfinite(nu), nu, np.inf)))
        truths[(u, s)] = T
        gate_rows.append(dict(universe=u, step=s, argmin_boot=" ".join(map(str, SUB[T["argmin"]])),
                              argmin_nu=" ".join(map(str, SUB[a_nu])), same=a_nu == T["argmin"], f_min=T["f_min"],
                              f_med=T["f_med"], f_of_argmin_nu=float(T["f"][a_nu]), rank_of_argmin_nu=int((T["f"] < T["f"][a_nu]).sum()) + 1,
                              top10=" ".join(map(str, T["top10"])), t_setup=T["t_setup"], t_enum=T["t_enum"]))
        log(f"  universe {u} step {s:2d}: exact enumeration {T['t_setup'] + T['t_enum']:.0f} s; argmin of nu_boot "
            f"{SUB[T['argmin']].tolist()}, of nu {SUB[a_nu].tolist()} (rank {gate_rows[-1]['rank_of_argmin_nu']} in nu_boot)", flush=True)
    G = pd.DataFrame(gate_rows)
    G.drop(columns=["t_setup", "t_enum"]).to_csv(out_dir(tag) / "exp39_truth.csv", index=False)
    G[["universe", "step", "t_setup", "t_enum"]].to_csv(out_dir(tag) / "exp39_truth_times.csv", index=False)
    n_same = int(G.same.sum())
    gate = n_same <= GATE_MAX
    log(f"  gate: the argmins coincide in {n_same} of {len(G)} test windows -> "
        f"{'passes' if gate else 'FAILS: the expensive objective adds nothing, stop here'}", flush=True)
    save(tag, "test_truth", dict(G=G, gate=gate, n_same=n_same))
    if not gate and first is None:
        return
    # Pass 2: the methods, every piece timed, then the out of sample of the window (not timed)
    tr = load(models_tag, "train")
    l1 = lgb.Booster(model_str=tr["l1"])
    gm = [SupportGNN(len(FEATS)) for _ in tr["gnn"]]
    for m, sdict in zip(gm, tr["gnn"]):
        m.load_state_dict(sdict)
        m.eval()
    log(f"\n=================== pass 2: the methods, b in {BUDGETS}", flush=True)
    rows, times, oos = [], [], []
    for u, s in test:
        S_in, S_out = window(u, s)
        T = truths[(u, s)]
        # the methods' B_BOOT resamplings, from the truth's stream (their exact values equal the truth's), timed
        t0 = time.perf_counter()
        fits = resample_fits(S_in, B_BOOT, np.random.default_rng(seed(S_BOOT, u, s)))
        t_setup = time.perf_counter() - t0
        sc, t, (A, G0) = scores_and_features(S_in, u, s)
        t0 = time.perf_counter()
        sc["L1"] = l1.predict(sc["X"], num_threads=1)
        t["lgbm"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        nodes, signed = graph_inputs(S_in)
        q = gnn_tensors(dict(nodes=nodes, signed=signed, X=sc["X"]), tr["gnn_stats"])
        t["graph"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        sc["L2"] = gnn_score(gm, q)
        t["gnn"] = time.perf_counter() - t0
        # seconds of the score charged to each method: every piece it needs (preregistered); R needs none
        score_t = {"P0": t["nu"], "P1": t["nu"] + t["var"] + t["floor"], "P2": t["halves"], "P3": t["cheap"],
                   "L1": t["nu"] + t["var"] + t["halves"] + t["features"] + t["lgbm"],
                   "L2": t["nu"] + t["var"] + t["halves"] + t["features"] + t["graph"] + t["gnn"], "R": 0.0}
        for m in METHODS:
            for b in BUDGETS:
                # R: b random supports of its own stream; the others: their b lowest scores
                top = (np.sort(np.random.default_rng(seed(S_RANDOM, u, s, b)).choice(len(SUB), b, replace=False))
                       if m == "R" else pick(sc[m], b))
                r = evaluate(fits, top, T)
                rows.append(dict(universe=u, step=s, method=m, b=b, found=" ".join(map(str, SUB[r["found"]])),
                                 f_found=r["f_found"], hit=r["hit"], regret=r["regret"], recall10=r["recall10"], same=r["same"]))
                times.append(dict(universe=u, step=s, method=m, b=b, score=score_t[m], setup=t_setup, eval=r["t_eval"],
                                  total=score_t[m] + t_setup + r["t_eval"]))
        # the exact enumeration as a reference: the truth's fits and nu_boot on every support
        times.append(dict(universe=u, step=s, method="exact", b=len(SUB), score=0.0, setup=T["t_setup"], eval=T["t_enum"],
                          total=T["t_setup"] + T["t_enum"]))
        # Out of sample (descriptive): part one's labels over the next T_OUT days, minimum-nu weights in sample
        a_nu = int(np.argmin(np.where(np.isfinite(sc["P0"]), sc["P0"], np.inf)))
        rnd = np.random.default_rng(seed(S_OOS, u, s)).choice(len(SUB), N_OOS_RANDOM, replace=False)
        for kind, idx in [("argmin_boot", [T["argmin"]]), ("argmin_nu", [a_nu]), ("random", rnd)]:
            nu_i, w_i = support_nu(A, G0, SUB[idx])
            for j, i in enumerate(idx):
                p2 = phi2(S_out[:, SUB[i]] @ w_i[j])
                oos.append(dict(universe=u, step=s, kind=kind, support=" ".join(map(str, SUB[i])), phi2=p2, half_life=half_life(p2)))
        g = pd.DataFrame(rows[-len(METHODS) * len(BUDGETS):])
        log(f"  universe {u} step {s:2d}: hits at {BUDGETS[0]} " + " ".join(f"{m}{'+' if h else '-'}"
            for m, h in zip(g[g.b == BUDGETS[0]].method, g[g.b == BUDGETS[0]].hit))
            + f"; scores (s): P0 {score_t['P0']:.2f}, P3 {score_t['P3']:.2f}, L1 {score_t['L1']:.2f}, L2 {score_t['L2']:.2f}; "
            f"exact {T['t_setup'] + T['t_enum']:.0f} s", flush=True)
    R = pd.DataFrame(rows)
    R.drop(columns=["same"]).to_csv(out_dir(tag) / "exp39_runs.csv", index=False)
    pd.DataFrame(times).to_csv(out_dir(tag) / "exp39_times.csv", index=False)
    pd.DataFrame(oos).to_csv(out_dir(tag) / "exp39_oos.csv", index=False)
    log(f"  exact evaluations of the methods equal to the truth: {int(R.same.sum())}/{len(R)}")
    save(tag, "test", dict(R=R, times=pd.DataFrame(times), oos=pd.DataFrame(oos)))
    log(f"  test stage: {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- report
def report(tag="main", log=print):
    """The gate, the methods per b (hits, regret, recall, seconds), the preregistered rule at the first b, the out of
    sample, the predictions; one CSV, and the macros (prefix Robust) for the tag main. The tag repro uses main's
    training stage. Stops after the gate if it fails."""
    pd.set_option("display.width", 220)
    fmt = lambda x: f"{x:.4g}"
    tr, tt = load("main" if tag == "repro" else tag, "train"), load(tag, "test_truth")
    log(f"gate: the argmin of nu_boot coincides with the argmin of nu in {tt['n_same']} of {len(tt['G'])} test windows "
        f"(rule: more than {GATE_MAX} -> stop): {'passes' if tt['gate'] else 'FAILS'}")
    log("  rank of nu's argmin in nu_boot, per window: " + " ".join(map(str, tt["G"].rank_of_argmin_nu)))
    n = Numbers() if tag == "main" else None
    if n is not None:
        n.set("robust_gate", "yes" if tt["gate"] else "no").set("robust_gate_same", tt["n_same"], 0)
        n.set("robust_gate_rank_median", float(tt["G"].rank_of_argmin_nu.median()), 0)
    if not tt["gate"]:
        if n is not None:
            n.write()
        return
    te = load(tag, "test")
    R, Tm, O = te["R"], te["times"], te["oos"]
    best_c = tr["best_c"]
    # per method and b: hits, median and mean regret, recall of the 10 best; median seconds per window
    S = (R.groupby(["method", "b"]).agg(hits=("hit", "sum"), regret_median=("regret", "median"), regret_mean=("regret", "mean"),
                                         recall10=("recall10", "mean")).reset_index()
         .merge(Tm[Tm.method != "exact"].groupby(["method", "b"]).agg(seconds=("total", "median"), score=("score", "median"),
                                                                   setup=("setup", "median"), eval=("eval", "median")).reset_index()))
    S["pos"] = [METHODS.index(m) for m in S.method]
    S = S.sort_values(["b", "pos"]).drop(columns="pos")
    ex = Tm[Tm.method == "exact"]
    log(f"\n=================== the methods on the {R.groupby(['universe', 'step']).ngroups} test windows: hits (argmin "
        f"recovered), regret (0 = argmin, 1 = median of the supports), recall of the 10 best, seconds per window "
        f"(median: score + the {B_BOOT} resampled fits + the b exact evaluations); exact enumeration: median "
        f"{ex.total.median():.1f} s (range {ex.total.min():.1f}-{ex.total.max():.1f})")
    log(S.to_string(index=False, float_format=fmt))
    log(f"  best classical chosen on the training windows: {best_c}; exact evaluations equal to the truth: {int(R.same.sum())}/{len(R)}")
    # The rule, at the first b
    b = BUDGETS[0]
    rc = R[(R.method == best_c[b]) & (R.b == b)].set_index(["universe", "step"])
    rule_rows = []
    for m in LEARNED:
        rm = R[(R.method == m) & (R.b == b)].set_index(["universe", "step"])
        # d > 0: the model's regret below the classical's on the window
        d = (rc.regret - rm.regret).to_numpy()
        _, p = EXP38.signs(d)
        rule_rows.append(dict(model=m, classical=best_c[b], hits_model=int(rm.hit.sum()), hits_classical=int(rc.hit.sum()),
                              regret_model=rm.regret.median(), regret_classical=rc.regret.median(),
                              model_better=int((d > 0).sum()), classical_better=int((d < 0).sum()), p=p))
    T1 = pd.DataFrame(rule_rows)
    T1["p_holm"] = EXP38.holm(T1.p)
    # (i) more windows hit; (ii) a lower median regret, more windows better than worse, Holm p <= 0.05
    T1["holds"] = ((T1.hits_model > T1.hits_classical) & (T1.regret_model < T1.regret_classical)
                   & (T1.model_better > T1.classical_better) & (T1.p_holm <= 0.05))
    rule = bool(T1.holds.any())
    log(f"\n=================== the rule (b = {b}): the best learned against the best classical chosen in training "
        f"({best_c[b]}); sign test on the regret over the windows (ties dropped), Holm on the 2 models")
    log(T1.to_string(index=False, float_format=fmt))
    log(f"  -> {'the learned surrogate beats the classical filter' if rule else 'the saving comes from a classical filter'}")
    # Out of sample, descriptive
    Ow = O[O.kind != "random"].pivot_table(index=["universe", "step"], columns="kind", values=["phi2", "half_life"])
    rnd = O[O.kind == "random"].groupby(["universe", "step"]).phi2.median()
    pr = O[O.kind == "random"].groupby(["universe", "step"]).phi2.apply(np.array)
    # per window the share (%) of the random supports with a lower phi2 than the argmin of the given kind
    pct_of = lambda kind: [100 * float(np.mean(pr[k] < Ow.loc[k, ("phi2", kind)])) for k in Ow.index]
    d = (Ow[("phi2", "argmin_boot")] - Ow[("phi2", "argmin_nu")]).to_numpy()
    p_oos = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    oos = dict(phi2_boot=Ow[("phi2", "argmin_boot")].median(), phi2_nu=Ow[("phi2", "argmin_nu")].median(), phi2_random=rnd.median(),
               hl_boot=Ow[("half_life", "argmin_boot")].median(), hl_nu=Ow[("half_life", "argmin_nu")].median(),
               hl_random=O[O.kind == "random"].groupby(["universe", "step"]).half_life.median().median(),
               pct_boot=float(np.median(pct_of("argmin_boot"))), pct_nu=float(np.median(pct_of("argmin_nu"))),
               diff_median=float(np.median(d)), boot_better=int((d < 0).sum()), nu_better=int((d > 0).sum()), p=p_oos)
    log("\n=================== out of sample (descriptive): part one's labels over the next 125 days, minimum-nu weights "
        "in sample; medians over the test windows; percentile = share of the 100 random supports with a lower phi2")
    log("  " + ", ".join(f"{k} {v:.4g}" for k, v in oos.items()))
    # the preregistered predictions: 1 the gate passes (argmins differ in >= 3 windows), 2 P0 hits in >= 16 windows at
    # the larger b, 3 the rule, 4 the argmin of nu_boot more persistent out of sample (Wilcoxon on phi2)
    pred = dict(p1=bool(tt["gate"] and len(tt["G"]) - tt["n_same"] >= 3),
                p2=bool(int(R[(R.method == "P0") & (R.b == BUDGETS[1])].hit.sum()) >= 16), p3=rule,
                p4=bool(oos["diff_median"] < 0 and oos["p"] <= 0.05))
    log(f"\npredictions, outcomes: {pred}")
    out = pd.concat([S.assign(part="summary"), T1.assign(part="rule"), pd.DataFrame([dict(part="oos", **oos)]),
                     tr["rows"].assign(part="training_windows"),
                     pd.DataFrame([dict(part="prediction", name=k, outcome=v) for k, v in pred.items()])], ignore_index=True)
    out[["part"] + [c for c in out.columns if c != "part"]].to_csv(out_dir(tag) / "exp39_robust_objective.csv", index=False)
    if n is not None:
        for r in S.itertuples():
            k = f"robust_{TAGS[r.method]}_{BTAG[r.b]}"
            (n.set(f"{k}_hits", int(r.hits), 0).set(f"{k}_regret", r.regret_median, 3).set(f"{k}_recall", r.recall10, 2)
             .set(f"{k}_seconds", r.seconds, 2))
        n.set("robust_exact_seconds", float(ex.total.median()), 1)
        for b_, m in best_c.items():
            n.set(f"robust_best_classical_{BTAG[b_]}", TAGS[m])
        for r in T1.itertuples():
            n.set(f"robust_rule_{TAGS[r.model]}_p", p_value(r.p_holm)).set(f"robust_rule_{TAGS[r.model]}_holds", "yes" if r.holds else "no")
        n.set("robust_rule", "learned" if rule else "classical")
        for k, v in oos.items():
            name = f"robust_oos_{k.replace('phi2', 'phisq').replace('_', '')}"
            n.set(name, p_value(v) if k == "p" else v, 0 if k.endswith("better") else 3)
        for k, v in pred.items():
            n.set(f"robust_prediction_{['one', 'two', 'three', 'four'][int(k[1]) - 1]}", "yes" if v else "no")
        n.set("robust_resamplings", B_BOOT, 0).set("robust_test_windows", len(tt["G"]), 0)
        n.write()


def compare(log=print):
    """The truth and the methods' rows of the tag repro (first REPRO_FIRST test windows) against the same rows
    of main, byte for byte (the times are in their own CSVs)."""
    same, lines = True, []
    for name in ("exp39_truth.csv", "exp39_runs.csv", "exp39_oos.csv"):
        a = (out_dir("main") / name).read_text().splitlines()
        b = (out_dir("repro") / name).read_text().splitlines()
        # the windows of repro, as the first two columns (universe, step); main's rows restricted to them
        keys = {",".join(x.split(",", 2)[:2]) for x in b[1:]}
        a = [a[0]] + [x for x in a[1:] if ",".join(x.split(",", 2)[:2]) in keys]
        md5 = lambda L: hashlib.md5("\n".join(L).encode()).hexdigest()
        ok = md5(a) == md5(b) and len(a) == len(b)
        same &= ok
        lines.append(f"{name} windows {sorted(keys)}: {len(a) - 1} rows of main, {len(b) - 1} of repro; md5 {md5(a)} vs {md5(b)} "
                     f"{'same' if ok else 'DIFFERENT'}")
        log("  " + lines[-1])
    log(f"reproducibility: {'identical' if same else 'NOT identical'}")
    (cfg.RESULTS / "exp39_repro_md5.txt").write_text("\n".join(lines) + f"\n{'identical' if same else 'NOT identical'}\n")
    Numbers().set("robust_repro", "yes" if same else "no").write()
    return same


# ---------------------------------------------------------------- trial: the times
def trial(log=print):
    """Times every piece on the first training window and estimates the stages."""
    t_all = time.perf_counter()
    train, test = windows()
    u, s = train[0]
    S_in, _ = window(u, s)
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    fits = resample_fits(S_in, B_BOOT, np.random.default_rng(seed(S_BOOT, u, s)))
    t_setup = time.perf_counter() - t0
    t0 = time.perf_counter()
    nu_boot(fits[:5], SUB)
    t_enum5 = time.perf_counter() - t0
    sc, t, _ = scores_and_features(S_in, u, s)
    t0 = time.perf_counter()
    nodes, signed = graph_inputs(S_in)
    t_graph = time.perf_counter() - t0
    t_eval = {}
    # the enumeration timed on 5 resamplings and scaled to B_BOOT; the b exact evaluations on P0's best
    for b in BUDGETS:
        t0 = time.perf_counter()
        nu_boot(fits, SUB[pick(sc["P0"], b)])
        t_eval[b] = time.perf_counter() - t0
    log(f"window {u}/{s}: {B_BOOT} resampled fits {t_setup:.2f} s; one enumeration of nu on {len(SUB):,} supports "
        f"{t_enum5 / 5:.2f} s -> exact nu_boot {t_setup + 20 * t_enum5:.0f} s; pieces: "
        + ", ".join(f"{k} {v:.2f} s" for k, v in t.items()) + f", graph {t_graph:.2f} s; b exact evaluations: "
        + ", ".join(f"{b}: {v:.2f} s" for b, v in t_eval.items()))
    # Models: LightGBM on one window's supports (x 10 for the estimate), one GNN epoch on one window
    y = pct(nu_boot(fits[:5], SUB))
    t0 = time.perf_counter()
    lgb.train(LGBM, lgb.Dataset(sc["X"], y), num_boost_round=LGBM_ROUNDS)
    t_lgbm = time.perf_counter() - t0
    torch.set_num_threads(TRAIN_THREADS)
    q = dict(nodes=nodes, signed=signed, X=sc["X"], label=-(y - y.mean()) / y.std())
    qt = gnn_tensors(q, gnn_stats([q]))
    t0 = time.perf_counter()
    fit_gnn([qt], None, 1, epochs=2)
    t_epoch = (time.perf_counter() - t0) / 2
    # estimates in seconds: a training window (truth, scores, graph); a test window adds the methods' fits, scores
    # and exact evaluations; models: LightGBM twice on 10 windows, GNN 40 epochs on 8 windows per seed
    per_window = t_setup + B_BOOT / 5 * t_enum5 + sum(t.values()) + t_graph
    per_test = per_window + t_setup + sum(t.values()) + t_graph + len(METHODS) * sum(t_eval.values())
    t_models = 2 * t_lgbm * 10 + GNN_P["seeds"] * 40 * 8 * t_epoch
    est = {"training windows": len(train) * per_window, "models": t_models, "test windows": len(test) * per_test,
           "second run": REPRO_FIRST * per_test}
    log(f"LightGBM on one window {t_lgbm:.0f} s; GNN epoch on one window {t_epoch:.1f} s (estimate: 40 epochs on the 8 "
        f"fitting windows per seed)")
    log("estimates (minutes): " + "; ".join(f"{k} {v / 60:.0f}" for k, v in est.items())
        + f"; together {sum(est.values()) / 3600:.2f} h (rule: above 5 h, B = 50, then fewer windows)")
    log(f"trial: {(time.perf_counter() - t_all) / 60:.1f} min")


# ---------------------------------------------------------------- command line
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--first", type=int, default=None, help="--test on the first n test windows only")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--smoke", action="store_true",
                    help="every stage at a small size on training windows only (B = 10, 2 GNN epochs), tag smoke")
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.smoke:
        # A dry run of the code paths: nothing here touches the test windows
        B_BOOT, B_CHEAP = 10, 3
        GNN_P = dict(GNN_P, max_epochs=2, seeds=1)
        windows = lambda: ([(1, 2), (2, 4), (5, 10)], [(3, 6), (4, 8), (1, 12)])
        stage_train("smoke")
        stage_test("smoke", models_tag="smoke")
        report("smoke")
    if a.trial:
        trial()
    if a.train:
        stage_train(a.tag)
    if a.test:
        stage_test(a.tag, first=a.first, models_tag="main")
    if a.report:
        report(a.tag)
    if a.compare:
        compare()
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")
