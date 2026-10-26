"""GNNs on the exp17 simulator.

In exp17 no model trained on the realized phi2 beats nu375; LightGBM trained
on the truth (is_planted) does. Does a GNN, which sees the graph of the
market, do better than LightGBM on the truth and than nu375? And does it fail
too on the realized label?

Same universes, steps, candidates and train/test split as exp17: the
universes are regenerated from their seeds (exp17.regenerate), the candidates
read from exp17's parquet; nu on T_IN days must match the stored one in float32.
For every query (universe, step) the graph of the T_IN-day estimation window
(src.graph): node features vol, beta, avg_corr; edges corr, pcorr, coint.
GCN and GraphSAGE take non-negative weights, one propagation per relation:
|corr|, |pcorr|, and the Engle-Granger -t mapped to [0, 1] by a fixed
logistic centred on the 5% critical value. GAT takes the three signed values,
standardised, as edge features in the attention.

A candidate's score: the embeddings of its K nodes, summed and maxed
(order-invariant), then a 2-layer MLP; "+feat" also concatenates the
standardised candidate features of exp17 (the ones LightGBM uses). Targets:
the truth (softmax cross-entropy over the candidates, the planted support the
only positive) or the realized phi2 over T_OUT days (MSE on the label
standardised inside the query, sign so that higher score = lower phi2).
Hyperparameters GNN_PARAMS, fixed in advance; validation = the last
val_universes training universes; the evaluated score is the mean of the seeds.

Permutation test first: GCN +feat on the truth at the permanent level, but the
"planted" support of every training query is a random candidate. It must rank
the true planted support near the middle; otherwise information leaks and the
run stops. --trial times a small run (2 + 1 universes, 1 test, 5 epochs) and
writes nothing.
"""
import sys, pathlib, time, argparse, copy, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

import config as cfg
from src.estimation import fit_var1, covariance
from src.features import support_nu
from src.graph import edges, node_features, eg_critical
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, CLOUD, INK, MUTED


# Load a sibling experiment script by file path, to reuse its functions and constants
def _load(name):
    """Import experiments/<name>.py as a module; its __main__ block does not run."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP17 = _load("exp17_sim_surrogate")         # regenerate, query_metrics, DATA, level tags
FEATS = EXP17.PRED                           # the candidate features LightGBM uses in exp17
P = cfg.GNN_PARAMS
# Architectures; spec names are "<arch>_<graph|feat>_<truth|realized>"
ARCHS = ("gcn", "sage", "gat")
# Nine specs: each architecture x (graph only, truth), (+feat, truth), (+feat, realized)
SPECS = [(f"{a}_{f}_{t}", a, f == "feat", t) for a in ARCHS
         for f, t in (("graph", "truth"), ("feat", "truth"), ("feat", "realized"))]
# exp17's models shown next to the GNNs, and the three references of the Wilcoxon tests (p-value columns)
REFS = ("nu", "nu375", "ridge_truth", "lgbm_truth")
COMPARE = (("nu", "vs_nu_p"), ("nu375", "vs_nu375_p"), ("lgbm_truth", "vs_lgbm_truth_p"))
PERM_OK = 0.15                               # permutation: median rank within 50% +- this of the candidates
COINT_CENTER = -eg_critical(cfg.T_IN)        # |EG 5% critical value|


# ---------------------------------------------------------------- data
def raw_queries(lvl, unis):
    """Per query: graph of the in-sample window, candidates, targets, metric rows.

    lvl is an exp17 level name, unis maps (split, universe) to the regenerated (T, N)
    log prices. Returns (list of query dicts, largest float32 gap of the recomputed
    nu to exp17's, number of NaN edge values, number of queries with any).
    """
    cols = list(dict.fromkeys(["split", "universe", "step", "assets", "origin", "is_planted",
                               "planted_rank_all", "nu", "oos_phi2", *FEATS]))   # nu is also a feature
    D = pq.read_table(EXP17.DATA, columns=cols, filters=[("level", "=", lvl)]).to_pandas()
    out, dev32, nan_edges, nan_queries = [], 0.0, 0, 0
    for (split, u, s), g in D.groupby(["split", "universe", "step"], sort=True):
        if (split, u) not in unis:
            continue
        X = unis[(split, u)]
        # Estimation window: the T_IN days before the step's decision day t
        t = cfg.T_IN + (s - 1) * cfg.T_OUT
        S_in = X[t - cfg.T_IN:t]
        sup = np.array(g.assets.str.split(" ", expand=True).astype(np.int64))
        # Recompute nu on the regenerated window; track its largest gap to exp17's nu
        nu = support_nu(fit_var1(S_in), covariance(S_in), sup)[0]
        dev32 = max(dev32, float(np.nanmax(np.abs(nu.astype(np.float32) - g.nu.to_numpy()))))
        # Graph of the window: three signed edge channels; NaN edges counted, then set to 0
        E, Fn = edges(S_in), node_features(S_in)
        signed = np.stack([E["corr"], E["pcorr"], E["coint"]], axis=-1)
        n_nan = int(np.isnan(signed[np.triu_indices(cfg.N_ASSETS, 1)]).sum())
        nan_edges += n_nan
        nan_queries += n_nan > 0
        # Metric rows kept only for the test queries from step 2, the ones exp17 evaluates
        y = g.oos_phi2.to_numpy()
        out.append(dict(split=split, universe=u, step=s, cand=sup,
                        nodes=np.column_stack([Fn["vol"], Fn["beta"], Fn["avg_corr"]]),
                        signed=np.nan_to_num(signed), feats=g[FEATS].to_numpy(np.float64),
                        planted=int(np.flatnonzero(g.is_planted.to_numpy())[0]),
                        label=-(y - y.mean()) / y.std(),             # higher = lower phi2
                        g=g if split == "test" and s >= 2 else None))
    return out, dev32, nan_edges, nan_queries


def standardise(queries):
    """Statistics from the training universes only; tensors for torch.

    Adds to every query dict, in place: t_nodes (N, 3), t_gcn and t_sage (3, N, N),
    t_edge (N, N, 3), t_cand (M, K), t_feat (M, features), t_label (M,). Returns the list.
    """
    tr = [q for q in queries if q["split"] == "train"]
    # Edge statistics on the off-diagonal entries only (the diagonal is not an edge)
    off = ~np.eye(cfg.N_ASSETS, dtype=bool)
    nodes = np.concatenate([q["nodes"] for q in tr])
    n_mu, n_sd = nodes.mean(0), nodes.std(0)
    sig = np.concatenate([q["signed"][off] for q in tr])
    e_mu, e_sd = sig.mean(0), sig.std(0)
    fe = np.concatenate([q["feats"] for q in tr])
    f_mu, f_sd = np.nanmean(fe, 0), np.nanstd(fe, 0)
    f_sd = np.where(f_sd > 0, f_sd, 1.0)
    eye = np.eye(cfg.N_ASSETS)
    for q in queries:
        # Non-negative weights: |corr|, |pcorr|, logistic of the EG -t; no self edges
        c = q["signed"]
        W = np.stack([np.abs(c[..., 0]), np.abs(c[..., 1]),
                      1 / (1 + np.exp(-(c[..., 2] - COINT_CENTER) / cfg.GNN_COINT_SCALE))])
        W[:, eye.astype(bool)] = 0.0
        Wl = W + eye                                         # GCN: self loops, symmetric normalisation
        # d = D^(-1/2) per relation, D the row sums of W + I: the GCN operator is D^(-1/2) (W + I) D^(-1/2)
        d = 1 / np.sqrt(Wl.sum(-1))
        rs = W.sum(-1, keepdims=True)                        # SAGE: weighted mean of the neighbours
        # GAT edge features: the signed values standardised with the training statistics
        Eg = (c - e_mu) / e_sd
        Eg[eye.astype(bool)] = 0.0
        q.update(t_nodes=torch.tensor((q["nodes"] - n_mu) / n_sd, dtype=torch.float32),
                 t_gcn=torch.tensor(d[:, :, None] * Wl * d[:, None, :], dtype=torch.float32),
                 t_sage=torch.tensor(np.divide(W, rs, out=np.zeros_like(W), where=rs > 0), dtype=torch.float32),
                 t_edge=torch.tensor(Eg, dtype=torch.float32),
                 t_cand=torch.tensor(q["cand"], dtype=torch.long),
                 t_feat=torch.tensor(np.nan_to_num((q["feats"] - f_mu) / f_sd), dtype=torch.float32),
                 t_label=torch.tensor(q["label"], dtype=torch.float32))
    return queries


# Batch of queries as padded tensors; mask marks real candidates (perm: random target)
def collate(qs, perm=False):
    """Dict of tensors for the B queries qs, candidates padded to the largest count M:
    nodes (B, N, 3), gcn and sage (B, 3, N, N), edge (B, N, N, 3), cand (B, M, K),
    feat (B, M, features), mask and label (B, M), planted (B,) index of the positive."""
    B, M = len(qs), max(len(q["cand"]) for q in qs)
    b = dict(nodes=torch.stack([q["t_nodes"] for q in qs]), gcn=torch.stack([q["t_gcn"] for q in qs]),
             sage=torch.stack([q["t_sage"] for q in qs]), edge=torch.stack([q["t_edge"] for q in qs]),
             cand=torch.zeros(B, M, cfg.K, dtype=torch.long), feat=torch.zeros(B, M, len(FEATS)),
             mask=torch.zeros(B, M, dtype=torch.bool), label=torch.zeros(B, M),
             planted=torch.tensor([q["perm"] if perm else q["planted"] for q in qs]))
    for i, q in enumerate(qs):
        m = len(q["cand"])
        b["cand"][i, :m], b["feat"][i, :m], b["label"][i, :m] = q["t_cand"], q["t_feat"], q["t_label"]
        b["mask"][i, :m] = True
    return b


# ---------------------------------------------------------------- models
class Relational(nn.Module):
    """GCN or GraphSAGE (mean): one propagation per edge channel, then a mix."""
    def __init__(self, kind, d_in, d_out, n_rel=3):
        """kind 'gcn' or 'sage' (the key of the propagation matrices in the batch); d_in, d_out
        the embedding sizes; n_rel edge channels, each with its own linear map."""
        super().__init__()
        self.kind = kind
        self.rel = nn.ModuleList([nn.Linear(d_in, d_out, bias=False) for _ in range(n_rel)])
        self.own = nn.Linear(d_in, d_out) if kind == "sage" else None
        self.mix = nn.Linear((n_rel + (kind == "sage")) * d_out, d_out)

    # Propagate H along each relation, concatenate (SAGE: plus the node's own term), mix
    def forward(self, H, b):
        """H (B, N, d_in) node embeddings, b a collate() batch; returns (B, N, d_out)."""
        A = b[self.kind]                                     # (B, R, N, N)
        parts = [A[:, r] @ lin(H) for r, lin in enumerate(self.rel)]
        if self.own is not None:
            parts = [self.own(H)] + parts
        return self.mix(torch.cat(parts, dim=-1))


class EdgeGAT(nn.Module):
    """Dense multi-head attention over all pairs, edge features in the score."""
    def __init__(self, d_in, d_out, heads, edge_dim=3):
        """d_out split over `heads` heads of d_out // heads each; edge_dim signed edge features."""
        super().__init__()
        self.h, self.dh = heads, d_out // heads
        self.W = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Parameter(0.1 * torch.randn(heads, self.dh))
        self.a_dst = nn.Parameter(0.1 * torch.randn(heads, self.dh))
        self.We = nn.Linear(edge_dim, heads, bias=False)

    # Attention logit per pair and head: source term + target term + projected edge features
    def forward(self, H, b):
        """H (B, N, d_in) node embeddings, b a collate() batch; returns (B, N, d_out), heads concatenated."""
        B, N, _ = H.shape
        Wh = self.W(H).view(B, N, self.h, self.dh)
        e = ((Wh * self.a_src).sum(-1)[:, :, None, :] + (Wh * self.a_dst).sum(-1)[:, None, :, :]
             + self.We(b["edge"]))                          # (B, N, N, heads)
        alpha = torch.softmax(F.leaky_relu(e, 0.2), dim=2)  # over the neighbours j
        return torch.einsum("bijh,bjhd->bihd", alpha, Wh).reshape(B, N, -1)


# Full model: node layers (GCN, SAGE or GAT), then an MLP head scoring each candidate
class GNN(nn.Module):
    """P['layers'] node layers of size P['hidden'] and a 2-layer MLP head on the pooled candidate."""
    def __init__(self, arch, use_feat):
        """arch 'gcn', 'sage' or 'gat'; use_feat adds the candidate features to the head's input."""
        super().__init__()
        h, self.arch, self.use_feat = P["hidden"], arch, use_feat
        dims = [3] + [h] * P["layers"]
        self.layers = nn.ModuleList([EdgeGAT(dims[i], h, P["heads"]) if arch == "gat"
                                     else Relational(arch, dims[i], h) for i in range(P["layers"])])
        self.drop = nn.Dropout(P["dropout"])
        self.head = nn.Sequential(nn.Linear(2 * h + (len(FEATS) if use_feat else 0), h), nn.ReLU(),
                                  nn.Dropout(P["dropout"]), nn.Linear(h, 1))

    # Embed the nodes, pool each candidate's K embeddings by sum and max, score: (B, M)
    def forward(self, b):
        """Scores (B, M) of the candidates of a collate() batch (padding included: mask them)."""
        H = b["nodes"]
        for layer in self.layers:
            H = self.drop(F.elu(layer(H, b)) if self.arch == "gat" else F.relu(layer(H, b)))
        B = H.shape[0]
        Z = H[torch.arange(B)[:, None, None], b["cand"]]     # (B, M, K, h)
        R = torch.cat([Z.sum(2), Z.max(2).values], dim=-1)
        if self.use_feat:
            R = torch.cat([R, b["feat"]], dim=-1)
        return self.head(R).squeeze(-1)                     # (B, M)


# Truth: cross-entropy of the planted one over the query's candidates; realized: masked MSE
def loss_fn(out, b, target):
    """Mean loss of the scores out (B, M) on batch b; target 'truth' or 'realized'."""
    # Padding gets -inf before the softmax, so it takes no probability
    if target == "truth":
        logp = torch.log_softmax(out.masked_fill(~b["mask"], float("-inf")), dim=1)
        return -logp.gather(1, b["planted"][:, None]).mean()
    err = (out - b["label"]) ** 2 * b["mask"]
    return err.sum() / b["mask"].sum()


# Train one model (Adam, shuffled batches), early stopping on the validation loss;
# returns the model at its best epoch and a training log
def fit(arch, use_feat, target, train_q, val_q, seed, epochs, perm=False):
    """Fit one GNN on the queries train_q, early-stopped on val_q, for at most `epochs` epochs.

    perm=True trains on the random "planted" of the permutation test. Returns the
    model (eval mode, best state) and a dict best_epoch, train_loss, val_loss, stop_epoch.
    """
    # One seed for the initialisation and dropout (torch) and for the batch order (numpy)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GNN(arch, use_feat)
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    val_batches = [collate(val_q[i:i + P["batch"]], perm) for i in range(0, len(val_q), P["batch"])]
    best, state, wait, log = np.inf, None, 0, {}
    for epoch in range(1, epochs + 1):
        model.train()
        order, losses = rng.permutation(len(train_q)), []
        for i in range(0, len(order), P["batch"]):
            b = collate([train_q[j] for j in order[i:i + P["batch"]]], perm)
            loss = loss_fn(model(b), b, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        # Keep the best state; stop after `patience` epochs without a lower validation loss
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_fn(model(b), b, target).item() for b in val_batches]))
        if vl < best:
            best, wait = vl, 0
            state = copy.deepcopy(model.state_dict())
            log = dict(best_epoch=epoch, train_loss=float(np.mean(losses)), val_loss=vl)
        else:
            wait += 1
            if wait >= P["patience"]:
                break
    model.load_state_dict(state)
    model.eval()
    log["stop_epoch"] = epoch
    return model, log


# Scores of each test query's candidates, one query per batch
def scores(model, test_q):
    """List of (M_q,) numpy arrays, the model's scores of each query's candidates."""
    with torch.no_grad():
        return [model(collate([q]))[0, :len(q["cand"])].numpy() for q in test_q]


# exp17's per-query metrics (planted rank, top 1 / 10, phi2 of the first) for one model
def metrics(lvl, name, test_q, sc):
    """One dict per test query: level, model name, universe, step and exp17.query_metrics."""
    return [dict(level=lvl, model=name, universe=q["universe"], step=q["step"],
                 **EXP17.query_metrics(s, q["g"])) for q, s in zip(test_q, sc)]


# ---------------------------------------------------------------- run
# Queries of one level: regenerate exp17's universes, build the graphs, split into
# fitting, validation and test queries; also the NaN-edge counts
def level_queries(lvl, trial):
    """(fitting, validation, test queries, (NaN edges, queries with NaN, queries)) of level lvl.

    Stops the run if the regenerated universes do not give back exp17's nu in float32.
    """
    # --trial: 3 training universes (2 to fit, 1 to validate) and 1 test universe
    n_tr = 3 if trial else cfg.SIMSUR_TRAIN
    n_te = 1 if trial else cfg.SIMSUR_TEST
    unis = {}
    for split, n in (("train", n_tr), ("test", n_te)):
        for (l, u), (hl, X, regime, S_day) in EXP17.regenerate(split).items():
            if l == lvl and u <= n:
                unis[(split, u)] = X
    q, dev32, nan_e, nan_q = raw_queries(lvl, unis)
    if dev32 > 0:
        raise SystemExit(f"level {lvl}: regenerated universes do not reproduce nu (max float32 gap {dev32:.1e})")
    q = standardise(q)
    # Validation = the last n_val training universes; test = queries with metric rows
    n_val = 1 if trial else P["val_universes"]
    fit_q = [x for x in q if x["split"] == "train" and x["universe"] <= n_tr - n_val]
    val_q = [x for x in q if x["split"] == "train" and x["universe"] > n_tr - n_val]
    test_q = [x for x in q if x["g"] is not None]
    return fit_q, val_q, test_q, (nan_e, nan_q, len(q))


def lambdarank_grades():
    """exp17: relevance grades lambdarank built from the continuous labels.

    Returns, per label column, (column, grades seen, median / min / max number of
    candidates in the top grade per training query, number of queries).
    """
    lab = pd.read_parquet(EXP17.LABELS_LONG)
    D = pq.read_table(EXP17.DATA, columns=["level", "split", "universe", "step", "assets", "oos_phi2"],
                      filters=[("split", "=", "train")]).to_pandas()
    D = D.merge(lab[lab.split == "train"].drop(columns="split"), on=["level", "universe", "step", "assets"])
    rows = []
    for col in ("oos_phi2", *(f"oos_phi2_{H}" for H in cfg.SIMSUR_LONG_HORIZONS)):
        top, grades = [], set()
        for _, g in D.groupby(["level", "universe", "step"]):
            y = -g[col].to_numpy()
            y = y[np.isfinite(y)]
            if len(y) == 0:
                continue
            r = EXP17.EXP10.quintiles(y, [len(y)])
            grades |= set(np.unique(r).tolist())
            top.append(int((r == 4).sum()))
        rows.append((col, sorted(grades), np.median(top), min(top), max(top), len(top)))
    return rows


# Permutation test, then every spec at every level; CSVs, tables, macros and the figure
def main(trial=False):
    """Run the permutation test, then every spec at every level; trial=True stops before writing."""
    t0 = time.perf_counter()
    torch.set_num_threads(8)
    # Seeds of the fits (the evaluated score is their mean); trial: one seed, 5 epochs
    seeds = [int(x) for x in np.random.SeedSequence(cfg.GNN_SEED).generate_state(1 if trial else P["seeds"])]
    epochs = 5 if trial else P["max_epochs"]
    levels = ["none"] if trial else [EXP17.level_name(L) for L in cfg.SIMSUR_LEVELS]
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads; seeds {seeds}")

    # permutation test first: GCN +feat on the truth at the permanent level, random "planted"
    none_data = level_queries("none", trial)
    fit_q, val_q, test_q, nan_info = none_data
    # Fake target for every training / validation query: a random candidate
    # (own stream, [GNN_SEED, 99], apart from the training seeds)
    prng = np.random.default_rng([cfg.GNN_SEED, 99])
    for q in fit_q + val_q:
        q["perm"] = int(prng.integers(len(q["cand"])))
    t_p = time.perf_counter()
    perm_scores, perm_logs = [], []
    for sd in seeds:
        m, log = fit("gcn", True, "truth", fit_q, val_q, sd, epochs, perm=True)
        perm_scores.append(scores(m, test_q))
        perm_logs.append(log)
    # Mean over the seeds, then where the true planted support ranks on the test queries
    sc = [np.mean(s, axis=0) for s in zip(*perm_scores)]
    pm = pd.DataFrame(metrics("none", "gcn_feat_truth_permuted", test_q, sc))
    half = pm.candidates.median() / 2
    print(f"\npermutation test (GCN +feat, truth, level none, random 'planted' in training): median rank "
          f"{pm['rank'].median():.0f} of {pm.candidates.median():.0f} candidates, top 1 {100 * pm.top1.mean():.0f}%, "
          f"top 10 {100 * pm.top10.mean():.0f}%; stop epochs {[l['stop_epoch'] for l in perm_logs]}; "
          f"{(time.perf_counter() - t_p) / 60:.1f} min")
    # Median rank as a share of the candidates must lie in 0.5 +- PERM_OK
    if abs(pm["rank"].median() / pm.candidates.median() - 0.5) > PERM_OK:
        raise SystemExit("permutation test failed: the planted support is found without information. Stopping.")

    # Main runs: per level, every spec fitted once per seed; per-seed metrics go to the log
    res, logs, nan_tot = [pm], [dict(level="none", model="gcn_feat_truth_permuted", seed=s, **l)
                                 for s, l in zip(seeds, perm_logs)], {}
    for lvl in levels:
        # The permanent level's queries are reused (the permutation test only added the "perm" key)
        fit_q, val_q, test_q, nan_info = none_data if lvl == "none" else level_queries(lvl, trial)
        nan_tot[lvl] = nan_info
        print(f"\nlevel {lvl}: {len(fit_q)} training, {len(val_q)} validation, {len(test_q)} test queries; "
              f"NaN edges {nan_info[0]} in {nan_info[1]} of {nan_info[2]} queries", flush=True)
        for name, arch, use_feat, target in SPECS:
            t_m = time.perf_counter()
            per_seed = []
            for sd in seeds:
                m, log = fit(arch, use_feat, target, fit_q, val_q, sd, epochs)
                s = scores(m, test_q)
                per_seed.append(s)
                ms = pd.DataFrame(metrics(lvl, name, test_q, s))
                logs.append(dict(level=lvl, model=name, seed=sd, **log, top1=ms.top1.mean(),
                                 top10=ms.top10.mean(), rank=ms["rank"].median()))
            sc = [np.mean(s, axis=0) for s in zip(*per_seed)]
            r = pd.DataFrame(metrics(lvl, name, test_q, sc))
            res.append(r)
            print(f"  {name:<19} top1 {100 * r.top1.mean():4.0f}%  top10 {100 * r.top10.mean():4.0f}%  "
                  f"median rank {r['rank'].median():5.0f}   epochs "
                  f"{[l['stop_epoch'] for l in logs[-len(seeds):]]}   {time.perf_counter() - t_m:.0f} s", flush=True)
    if trial:
        print(f"\ntrial: {(time.perf_counter() - t0) / 60:.1f} min")
        return

    # Join exp17's reference rows (nu, nu375, ridge and LightGBM on the truth) for the tests
    res = pd.concat(res, ignore_index=True)
    logs = pd.DataFrame(logs)
    ref = pd.read_csv(cfg.RESULTS / "exp17_sim_surrogate.csv")
    ref = ref[ref.model.isin(REFS)]
    allr = pd.concat([res, ref[res.columns.intersection(ref.columns)]], ignore_index=True)
    for base, col in COMPARE:                             # Wilcoxon on the planted rank, paired by query
        pv = {}
        for (lvl, m), g in allr.groupby(["level", "model"], sort=False):
            if m == base:
                continue
            b = allr[(allr.level == lvl) & (allr.model == base)].set_index(["universe", "step"])["rank"]
            d = (g.set_index(["universe", "step"])["rank"] - b).dropna()
            pv[(lvl, m)] = wilcoxon(d).pvalue if len(d) and (d != 0).any() else np.nan
        allr[col] = [pv.get((l, m), np.nan) for l, m in zip(allr.level, allr.model)]
    # The CSV keeps only this experiment's models; the reference rows stay in exp17's
    allr[allr.model.isin([n for n, *_ in SPECS] + ["gcn_feat_truth_permuted"])].to_csv(
        cfg.RESULTS / "exp18_gnn.csv", index=False)
    logs.to_csv(cfg.RESULTS / "exp18_gnn_training.csv", index=False)

    # Per-level table; LaTeX macros for the GNN specs only (references are printed)
    numbers = Numbers()
    order = list(REFS) + [n for n, *_ in SPECS]
    print("\nper level (184 test queries): planted ranked first / top 10, median rank, phi2 of the first "
          "candidate; Wilcoxon on the planted rank against nu, nu375, lgbm_truth (exp17 rows, not recomputed)")
    for lvl in levels:
        print(f"\n  level {lvl}")
        print(f"  {'model':<19}{'top1':>6}{'top10':>7}{'rank':>7}{'phi2 1st':>9}{'vs nu':>8}{'vs nu375':>9}{'vs lgbm_t':>10}")
        for m in order:
            g = allr[(allr.level == lvl) & (allr.model == m)]
            r = dict(top1=g.top1.mean(), top10=g.top10.mean(), rank=g["rank"].median(), first=g.first_phi2.median(),
                     **{c: g[c].iloc[0] for _, c in COMPARE})
            print(f"  {m:<19}{100 * r['top1']:5.0f}%{100 * r['top10']:6.0f}%{r['rank']:7.0f}{r['first']:9.3f}"
                  f"{r['vs_nu_p']:8.4f}{r['vs_nu375_p']:9.4f}{r['vs_lgbm_truth_p']:10.4f}")
            if m in REFS:
                continue
            # Macro names take letters only: the underscores of the spec name are dropped
            key = f"gnn_{EXP17.LEVEL_TAGS[lvl]}_{m.replace('_', '')}"
            (numbers.set(f"{key}_topone", 100 * r["top1"], 0).set(f"{key}_topten", 100 * r["top10"], 0)
             .set(f"{key}_rank", r["rank"], 0).set(f"{key}_first_phi", r["first"], 3)
             .set(f"{key}_vs_nu_p", p_value(r["vs_nu_p"])).set(f"{key}_vs_nulong_p", p_value(r["vs_nu375_p"]))
             .set(f"{key}_vs_lgbmtruth_p", p_value(r["vs_lgbm_truth_p"])))
    numbers.set("gnn_permutation_rank", pm["rank"].median(), 0)
    numbers.set("gnn_permutation_candidates", pm.candidates.median(), 0)

    # Diagnostics: training logs per seed, NaN edges, exp17's lambdarank relevance grades
    print("\ntraining: stop epoch, loss at the best epoch (train / validation), top 1 per seed")
    for (lvl, m), g in logs.groupby(["level", "model"], sort=False):
        print(f"  {lvl:<5}{m:<24} stop {list(g.stop_epoch)}  best {list(g.best_epoch)}  "
              f"train {g.train_loss.mean():.4f}  val {g.val_loss.mean():.4f}  "
              f"top1 per seed {[f'{100 * x:.0f}%' for x in g.top1]}  (sd {100 * g.top1.std():.1f} pts)")
    print("\nNaN edge values (set to 0): " + ", ".join(f"level {l}: {e} in {q} of {n} queries"
                                                    for l, (e, q, n) in nan_tot.items()))
    print("\nexp17 lambdarank relevance grades (EXP10.quintiles on the training labels):")
    for col, grades, med, lo, hi, n in lambdarank_grades():
        print(f"  {col:<14} grades {grades}; candidates per query in the top grade: median {med:.0f} "
              f"(min {lo}, max {hi}) over {n} queries")
    numbers.write()

    print("\nfigure:", figure(allr, levels))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


def figure(allr, levels):
    """Median rank of the planted support per model, with nu, nu375 and
    lgbm_truth (exp17) as references."""
    use_thesis_style()
    fig, axes = plt.subplots(1, len(levels), figsize=(5.4, 3.3), sharey=True)
    names = [n for n, *_ in SPECS]
    colors = {"truth_graph": CLOUD, "truth_feat": ACCENT, "realized": MUTED}
    for ax, lvl in zip(axes, levels):
        # Median planted rank of model m at this level
        med = lambda m: allr[(allr.level == lvl) & (allr.model == m)]["rank"].median()
        for i, n in enumerate(names):
            kind = "realized" if n.endswith("realized") else ("truth_feat" if "_feat_" in n else "truth_graph")
            ax.scatter(i, med(n), color=colors[kind], edgecolor=INK, linewidth=0.4, s=22,
                       marker={"gcn": "o", "sage": "s", "gat": "D"}[n.split("_")[0]], zorder=3)
        # Reference lines: median planted rank of nu375, LightGBM on the truth and nu
        for m, ls, c, lab in (("nu375", "--", INK, "$\\nu$ (375 days)"), ("lgbm_truth", "-.", ACCENT, "LightGBM on the truth"),
                              ("nu", ":", MUTED, "$\\nu$ (250 days)")):
            ax.axhline(med(m), color=c, ls=ls, lw=0.9, label=lab)
        ax.set_yscale("log")
        ax.set_ylim(10, 1300)
        ax.set_xticks(range(len(names)), [n.split("_")[0].upper() + ("+f" if "_feat_" in n else "") +
                                          (" R" if n.endswith("realized") else "") for n in names],
                      rotation=90, fontsize=6.5)
        ax.set_title({"250": "regime 250 d", "1000": "regime 1000 d", "none": "whole sample"}[lvl], fontsize=8.5)
    axes[0].set_ylabel("planted rank (median)")
    # One legend: the reference lines plus a colour key for input and target
    handles = axes[0].get_legend_handles_labels()[0] + [
        plt.Line2D([], [], ls="", marker="o", mfc=colors["truth_graph"], mec=INK, label="truth, graph only"),
        plt.Line2D([], [], ls="", marker="o", mfc=colors["truth_feat"], mec=INK, label="truth, +feat"),
        plt.Line2D([], [], ls="", marker="o", mfc=colors["realized"], mec=INK, label="realized $\\varphi^2$ (R)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    return save_figure(fig, "gnn_sim")


def plot_only():
    """Redraw the figure from results/exp18_gnn.csv and exp17's reference rows."""
    res = pd.read_csv(cfg.RESULTS / "exp18_gnn.csv")
    ref = pd.read_csv(cfg.RESULTS / "exp17_sim_surrogate.csv")
    allr = pd.concat([res, ref[ref.model.isin(REFS)][res.columns.intersection(ref.columns)]], ignore_index=True)
    print("figure:", figure(allr, [EXP17.level_name(L) for L in cfg.SIMSUR_LEVELS]))


if __name__ == "__main__":
    # --plot-only redraws the figure from the CSVs; otherwise the full run (or --trial)
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time a small run; writes nothing")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from the csv files")
    args = ap.parse_args()
    plot_only() if args.plot_only else main(args.trial)
