"""The final comparison: every selector on the same out-of-sample layer.

At every test step each selector picks K assets using data up to t - 1 only;
the weights are always the minimum-nu eigenvector on the support; the basket is
traded over the next T_OUT days with the frozen rule and its costs
(backtest.run). No selector is judged in sample.

Data and steps: exp08's universes (5 S&P 500 universes, 5 sector sheets) and
candidates; test steps from BASE_FIRST_TEST_STEP, training on every earlier
step (growing window), as exp10. exp08's labels are used for its candidates;
a support outside them (greedy, SA) gets its features and labels from the
same functions (features.candidate_features, backtest.run), checked on
FINAL_CHECK_N candidates recomputed from scratch.

Selectors:
    nu_min        exhaustive minimum nu (exp04's basket on the S&P 500 universes)
    greedy        forward selection on nu, one asset at a time (d'Aspremont 2011)
    sa_elm        Racz & Fogarasi (2024) with OUR objective, minimum nu: an ELM
                  (inputs: greedy nu, N, K) predicts whether greedy is more than
                  FINAL_ELM_GAP above the exhaustive minimum, trained on the steps
                  before BASE_FIRST_TEST_STEP of both families; if "far",
                  simulated annealing from the greedy support (swap one asset,
                  geometric temperature FINAL_SA_T0 -> FINAL_SA_T1 over
                  FINAL_SA_ITERS moves), else greedy
    random        the median of the randomly drawn candidates of the step (as
                  exp10); for the contiguous equity, WF_RANDOM random series
    ridge_*, lgbm_*   exp10's ridge and LightGBM, on the phi2 and on the Sharpe
                  label, rebuilt with its code and checked against its CSV
    gcn, sage, gat    exp18's "+feat" architectures and hyperparameters, on the
                  realized phi2 (MSE inside the query), exp10's temporal split,
                  retrained every FINAL_GNN_EVERY test steps; validation = the
                  last FINAL_GNN_VAL training steps; graph of the estimation window
    transfer      exp19's restricted model (simulator truth), applied as it is
Per selector and step: support, in-sample half-life and variance of the basket
(unit-norm weights; also over the median of the random candidates), nu, and out
of sample phi2, half-life, net return, Sharpe, round trips, costs over gross.

Variance check (d): the in-sample variance of exp01's top 100 by nu and of
exp04's minimum-nu basket over the median of their random supports, with the
numerator "full" and, for comparison, "block".

--trial times every piece and writes nothing; --reuse loads the cached picks of
the costly selectors (results/exp24_cache) when they exist.
"""
import sys, pathlib, time, argparse, copy, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

import config as cfg
from src import backtest
from src.data_io import load_prices, draw_window
from src.estimation import fit_var1, covariance, predictability_matrix
from src.selection import nu_weights
from src.features import candidate_features, support_nu, basket, phi2_rows, half_life_rows
from src.graph import edges, node_features
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, CLOUD, INK, MUTED


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """Import experiments/<name>.py as a module (its main does not run)."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Earlier experiments whose code is reused (the comment says what is taken from each)
EXP08 = _load("exp08_dataset")               # universes, sharpe
EXP10 = _load("exp10_baselines")             # PREDICTORS, OBJECTIVES, fit_ridge, fit_lgbm, query_metrics
EXP18 = _load("exp18_gnn")                   # GNN, loss_fn, COINT_CENTER
EXP19 = _load("exp19_transfer")              # sim_frame, within_query, SIM_KEYS
EXP20 = _load("exp20_robustness")            # enumerate_nu, phi2_all (blocks)
EXP17 = EXP19.EXP17
# exp10's predictor columns: the inputs of ridge, LightGBM and the GNNs' candidate features
PRED = EXP10.PREDICTORS
FAMILIES = ("spx", "sector")
FAM_NAMES = {"spx": "S&P 500 universes", "sector": "sector sheets"}
# Every selector of the table, then their letters-only tags for the macro names
SELECTORS = ("nu_min", "greedy", "sa_elm", "random", "ridge_phi", "ridge_sharpe", "lgbm_phi", "lgbm_sharpe",
             "gcn", "sage", "gat", "transfer")
TAGS = {"nu_min": "numin", "greedy": "greedy", "sa_elm": "saelm", "random": "random", "ridge_phi": "ridgephi",
        "ridge_sharpe": "ridgesharpe", "lgbm_phi": "lgbmphi", "lgbm_sharpe": "lgbmsharpe", "gcn": "gcn",
        "sage": "sage", "gat": "gat", "transfer": "transfer"}
# The selectors that pick one of exp08's stored candidates (an exp08 row), not a support of their own
SURROGATES = ("ridge_phi", "ridge_sharpe", "lgbm_phi", "lgbm_sharpe", "gcn", "sage", "gat", "transfer")
ARCHS = ("gcn", "sage", "gat")
# Sources of the variance check (d), spelled in letters for the macro names: \numFinalVarPremiseFull, ...
VAR_TAGS = {"exp01": "premise", "exp04": "wf"}
# Shorthands: GNN hyperparameters, first test step, random series traded, cache folder
P = cfg.GNN_PARAMS
TEST = cfg.BASE_FIRST_TEST_STEP
R = cfg.WF_RANDOM
CACHE = cfg.RESULTS / "exp24_cache"
LABELS = ("oos_phi2", "oos_half_life", "oos_net_return", "oos_sharpe")


# Index of the decision date of step s: T_IN days of history, then T_OUT days per step
def tstep(s):
    """Row index t of the decision day of step s (from 1): T_IN + (s - 1) T_OUT."""
    return cfg.T_IN + (s - 1) * cfg.T_OUT


# A support stored as space-separated asset indices -> int64 array
def parse(assets):
    """Support string such as "0 4 7 12 25" -> array of the asset (column) indices."""
    return np.array(assets.split(), dtype=np.int64)


# ---------------------------------------------------------------- data
def load_family(family):
    """exp08's rows of one family in exp10's order (step, universe) and types
    (predictors float32), plus assets and the stored float64 nu."""
    cols = list(dict.fromkeys(["universe", "step", "decision_date", "assets", "origin", "nu", *PRED,
                               "half_life_is", *LABELS]))
    D = pq.read_table(cfg.RESULTS / "exp08_dataset.parquet", columns=cols,
                      filters=[("family", "=", family)]).to_pandas()
    # exp10's row order, so the growing-window refits see exactly its training rows
    D = D.sort_values(["step", "universe"], kind="stable").reset_index(drop=True)
    D["nu64"] = D.nu.astype(np.float64)
    D[PRED] = D[PRED].astype(np.float32)
    # Drawn = the random candidates (origin random or random+top), not the top-by-nu ones
    D["drawn"] = D.origin != "top"
    return D


def contexts(D, prices):
    """Per query (universe, step): rows, decision date t, windows, VAR, Gamma_0."""
    out = {}
    for (u, s), idx in D.groupby(["universe", "step"], sort=False).indices.items():
        X, t = prices[u].values, tstep(s)
        # The rebuilt decision date must match the one stored by exp08
        assert str(prices[u].index[t].date()) == D.decision_date.iloc[idx[0]], (u, s)
        # In-sample window ends at t - 1; the VAR(1) and Gamma_0 are fitted on it only
        S_in, S_out = X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
        out[(u, s)] = dict(rows=idx, X=X, t=t, S_in=S_in, S_out=S_out, A=fit_var1(S_in), G=covariance(S_in),
                           n=X.shape[1])
    return out


# ---------------------------------------------------------------- nu-based selectors
def greedy_support(A, G, n, K):
    """Forward selection on nu: the best single asset, then the asset that
    gives the lowest nu when added, until K."""
    sup = []
    for _ in range(K):
        # Current support plus each unused asset; keep the extension with the lowest nu
        cand = np.array([sorted(sup + [j]) for j in range(n) if j not in sup])
        nu = support_nu(A, G, cand)[0]
        b = int(np.nanargmin(nu))
        sup = list(cand[b])
    return np.array(sup), float(nu[b])


def anneal(A, G, start, n, rng):
    """Simulated annealing on nu over K-supports, from `start`: move = swap one
    asset of the support for one outside; geometric temperature."""
    # Predictability matrix computed once and reused by every energy evaluation
    M = predictability_matrix(A, G)

    # Energy = minimum nu of the support; a failed eigenproblem counts as +inf
    def energy(s):
        """Minimum nu of the support s (asset indices), +inf if the eigenproblem fails."""
        try:
            return nu_weights(A, G, list(s), M=M)[0]
        except Exception:
            return np.inf
    # Geometric cooling from FINAL_SA_T0 to FINAL_SA_T1 over FINAL_SA_ITERS moves
    T = cfg.FINAL_SA_T0 * (cfg.FINAL_SA_T1 / cfg.FINAL_SA_T0) ** (np.arange(cfg.FINAL_SA_ITERS) / (cfg.FINAL_SA_ITERS - 1))
    cur = np.sort(start)
    e_cur = energy(cur)
    best, e_best = cur.copy(), e_cur
    for temp in T:
        # Proposal: swap a random asset of the support for a random one outside it
        prop = cur.copy()
        prop[rng.integers(len(prop))] = rng.choice(np.setdiff1d(np.arange(n), cur))
        prop.sort()
        e = energy(prop)
        # Metropolis acceptance; the best support ever visited is what is returned
        if e < e_cur or rng.random() < np.exp(-(e - e_cur) / temp):
            cur, e_cur = prop, e
            if e < e_best:
                best, e_best = prop.copy(), e
    return best, e_best


def elm_fit(Xf, y, rng):
    """Extreme learning machine: fixed random sigmoid layer, ridge output."""
    # Inputs standardised with the training statistics (constant columns not rescaled)
    mu, sd = Xf.mean(0), Xf.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Win, b = rng.normal(size=(Xf.shape[1], cfg.FINAL_ELM_HIDDEN)), rng.normal(size=cfg.FINAL_ELM_HIDDEN)
    # hidden(Z): (rows, FINAL_ELM_HIDDEN) sigmoid activations of the standardised inputs
    hidden = lambda Z: 1 / (1 + np.exp(-(((Z - mu) / sd) @ Win + b)))
    Hm = hidden(Xf)
    # Only the output weights are fitted: ridge regression on the hidden activations
    beta = np.linalg.solve(Hm.T @ Hm + cfg.FINAL_ELM_RIDGE * np.eye(Hm.shape[1]), Hm.T @ y)
    # The fitted ELM: a function of the raw inputs, returning one score per row
    return lambda Z: hidden(Z) @ beta


def nu_selectors(D_by, ctx_by, rng_sa, rng_elm, log=print):
    """Exhaustive minimum, greedy for every query; the ELM on the steps before
    TEST of both families; SA where the ELM says "far". Returns per query the
    supports and the ELM log."""
    rows = []
    for fam in FAMILIES:
        D = D_by[fam]
        for (u, s), c in ctx_by[fam].items():
            idx = c["rows"]
            # Exhaustive minimum: the lowest-nu stored candidate (exp08 keeps the best by nu)
            e = idx[int(np.argmin(D.nu64.to_numpy()[idx]))]
            gs, g_nu = greedy_support(c["A"], c["G"], c["n"], cfg.K)
            rows.append(dict(family=fam, universe=u, step=s, n=c["n"], exh_row=int(e), exh_nu=D.nu64.iloc[e],
                             exh_assets=D.assets.iloc[e], greedy=" ".join(map(str, gs)), greedy_nu=g_nu))
    Q = pd.DataFrame(rows)
    # ELM target: greedy is 'far' when it exceeds the exhaustive nu by more than FINAL_ELM_GAP
    Q["gap_greedy"] = Q.greedy_nu - Q.exh_nu
    Q["far"] = Q.gap_greedy > cfg.FINAL_ELM_GAP
    # ELM fitted on the pre-test steps only (inputs greedy nu, N, K), then applied to all
    tr = Q[Q.step < TEST]
    # feats(d): the ELM's inputs per query (greedy nu, N, K); target 1 if far, 0 otherwise; "far" if score > 0.5
    feats = lambda d: np.column_stack([d.greedy_nu, d.n, np.full(len(d), cfg.K)]).astype(float)
    elm = elm_fit(feats(tr), tr.far.to_numpy(float), rng_elm)
    Q["elm_far"] = elm(feats(Q)) > 0.5
    # SA from the greedy support only on test queries the ELM calls 'far'; elsewhere greedy
    sa, sa_nu = [], []
    t0 = time.perf_counter()
    for r in Q.itertuples():
        if r.step >= TEST and r.elm_far:
            c = ctx_by[r.family][(r.universe, r.step)]
            b, e = anneal(c["A"], c["G"], parse(r.greedy), c["n"], rng_sa)
            sa.append(" ".join(map(str, b)))
            sa_nu.append(support_nu(c["A"], c["G"], b[None])[0][0])
        else:
            sa.append(r.greedy)
            sa_nu.append(r.greedy_nu)
    Q["sa_elm"], Q["sa_elm_nu"] = sa, sa_nu
    Q["gap_sa_elm"] = Q.sa_elm_nu - Q.exh_nu
    log(f"  greedy and exhaustive on {len(Q)} queries; ELM trained on {len(tr)} (steps < {TEST}, "
        f"{int(tr.far.sum())} 'far'); SA {int(Q[Q.step >= TEST].elm_far.sum())} times ({time.perf_counter() - t0:.0f} s)")
    return Q


# ---------------------------------------------------------------- exp10's models
def exp10_picks(fam, D, log=print):
    """exp10's ridge and LightGBM, refitted step by step with its code: the
    first candidate of every test query, and the largest gap from exp10's CSV."""
    # exp10's stored per-query metrics: the refit must reproduce them
    ex = pd.read_csv(cfg.RESULTS / "exp10_baselines.csv")
    ex = ex[(ex.family == fam) & ex.model.isin(["ridge", "lgbm"])].set_index(["objective", "model", "universe", "step"])
    cmp = ["first_phi2", "first_sharpe", "top10_phi2", "top10_sharpe", "spearman", "kendall", "p_at_k", "n"]
    steps = D.step.to_numpy()
    # Query id of every row (step|universe): the query groups of exp10's LightGBM
    keys = (D.step.astype(str) + "|" + D.universe).to_numpy()
    X = D[PRED].to_numpy()
    picks, dev, nan_mismatch = [], 0.0, 0
    # Growing window: rows are sorted by step, so the first n_tr rows are the steps before s
    for s in range(TEST, steps.max() + 1):
        t_s = time.perf_counter()
        n_tr = int(np.searchsorted(steps, s))
        te = np.flatnonzero(steps == s)
        test = D.iloc[te]
        for obj, (label, sign) in EXP10.OBJECTIVES.items():
            # One ridge and one LightGBM per objective; rows with a NaN label left out
            # (sign: -1 for phi2, +1 for the Sharpe, so that a higher score is always better)
            y = sign * D[label].to_numpy()[:n_tr]
            ok = np.isfinite(y)
            booster = EXP10.fit_lgbm(X[:n_tr][ok], y[ok], keys[:n_tr][ok])
            sc = {"ridge": EXP10.fit_ridge(X[:n_tr][ok], y[ok])(X[te]), "lgbm": booster.predict(X[te])}
            for u, idx in test.groupby("universe", sort=True).indices.items():
                g = test.iloc[idx]
                for m, v in sc.items():
                    met = EXP10.query_metrics(v[idx], g, label, sign)
                    ref = ex.loc[(obj, m, u, s)]
                    # Against exp10's CSV: largest absolute gap and NaN disagreements
                    for k in cmp:
                        a, b = float(met[k]), float(ref[k])
                        if np.isnan(a) != np.isnan(b):
                            nan_mismatch += 1
                        elif not np.isnan(a):
                            dev = max(dev, abs(a - b))
                    # The pick: the candidate with the highest finite score in the query
                    v_q = np.where(np.isfinite(v[idx]), v[idx], -np.inf)
                    row = int(te[idx][int(np.argmax(v_q))])
                    picks.append(dict(family=fam, selector=f"{m}_{obj}", universe=u, step=s, row=row,
                                      assets=D.assets.iloc[row]))
        log(f"    exp10 {fam} step {s}: {n_tr} training rows, {time.perf_counter() - t_s:.0f} s")
    return pd.DataFrame(picks), dev, nan_mismatch


# ---------------------------------------------------------------- exp19's restricted transfer model
# exp19's restricted transfer model refitted: LightGBM lambdarank on the simulator queries
def transfer_model():
    """exp19's restricted transfer model: LightGBM (lambdarank) on the within-query ranks of the
    simulator's predictors, trained to put the planted support first. Returns the fitted model."""
    D = EXP19.sim_frame()
    # Restricted variant: only the random draws and the planted support of each query
    keep = (D.origin.isin(EXP17.DRAWN) | D.is_planted).to_numpy()
    Dr = D[keep].reset_index(drop=True)
    # Predictors as ranks inside each query; the target is the planted support
    Xr = EXP19.within_query(Dr, EXP19.SIM_KEYS, "rank")
    keys = Dr.groupby(EXP19.SIM_KEYS, sort=False).ngroup().to_numpy()
    return EXP17.fit_lgbm_truth(Xr, Dr.is_planted.to_numpy(), keys, "lambdarank")


def transfer_picks(fam, D, model):
    """Ranks inside the query (exp19), the first candidate; checked against
    exp19's rows of the restricted variant (every step)."""
    # Same rank features on the real queries, scored by the simulator-trained model
    X = EXP19.within_query(D, ["universe", "step"], "rank")
    sc = model.predict(X)
    # Reference: exp19's rows for this family, restricted model, every step
    ref = pd.read_csv(cfg.RESULTS / "exp19_transfer.csv", dtype={"universe": str})
    ref = ref[(ref.dataset == fam) & (ref["sample"] == "all") & (ref.model == "transfer_restricted")]
    ref = ref.set_index(["universe", "step"])
    picks, dev = [], 0.0
    for (u, s), idx in D.groupby(["universe", "step"], sort=False).indices.items():
        g = D.iloc[idx]
        # exp19 reports the transfer model on the phi2 objective (lower phi2 = better)
        m = EXP10.query_metrics(sc[idx], g, "oos_phi2", -1.0)
        r = ref.loc[(u, s)]
        dev = max(dev, abs(m["spearman"] - r.spearman), abs(m["first_phi2"] - r.first_phi2))
        # Every step is checked, but only the test steps give picks
        if s >= TEST:
            row = int(idx[int(np.argmax(np.where(np.isfinite(sc[idx]), sc[idx], -np.inf)))])
            picks.append(dict(family=fam, selector="transfer", universe=u, step=s, row=row, assets=D.assets.iloc[row]))
    return pd.DataFrame(picks), dev


# ---------------------------------------------------------------- GNNs on the real data
def gnn_queries(D, ctx):
    """exp18's inputs for every query: graph of the estimation window, the
    candidates, their predictors, the realized label standardised inside the
    query (higher = lower phi2)."""
    out = []
    for (u, s), c in ctx.items():
        idx = c["rows"]
        g = D.iloc[idx]
        # Graph and node features from the in-sample window only
        E, Fn = edges(c["S_in"]), node_features(c["S_in"])
        # Label: minus the phi2 z-score among the finite candidates; the NaN ones masked
        y = g.oos_phi2.to_numpy()
        ok = np.isfinite(y)
        lab = np.zeros(len(y))
        lab[ok] = -(y[ok] - y[ok].mean()) / y[ok].std()
        # nodes (N, 3); signed (N, N, 3) edge matrices corr, pcorr, coint (NaN -> 0); cand (M, K); feats (M, predictors)
        out.append(dict(universe=u, step=s, rows=idx, cand=np.stack([parse(a) for a in g.assets]),
                        nodes=np.column_stack([Fn["vol"], Fn["beta"], Fn["avg_corr"]]),
                        signed=np.nan_to_num(np.stack([E["corr"], E["pcorr"], E["coint"]], axis=-1)),
                        feats=g[PRED].to_numpy(np.float64), label=lab, ok=ok))
    return out


def gnn_tensors(train_q, qs):
    """exp18.standardise with the statistics of train_q, any N."""
    # Standardisation statistics from train_q only, so nothing leaks from the test steps
    nodes = np.concatenate([q["nodes"] for q in train_q])
    n_mu, n_sd = nodes.mean(0), nodes.std(0)
    # Edge statistics over the off-diagonal entries only
    sig = np.concatenate([q["signed"][~np.eye(len(q["nodes"]), dtype=bool)] for q in train_q])
    e_mu, e_sd = sig.mean(0), sig.std(0)
    fe = np.concatenate([q["feats"] for q in train_q])
    f_mu, f_sd = np.nanmean(fe, 0), np.nanstd(fe, 0)
    f_sd = np.where(f_sd > 0, f_sd, 1.0)
    # Edge weights per query: |corr|, |pcorr|, sigmoid of the coint score; no self loops
    for q in qs:
        n = len(q["nodes"])
        eye = np.eye(n, dtype=bool)
        c = q["signed"]
        W = np.stack([np.abs(c[..., 0]), np.abs(c[..., 1]),
                      1 / (1 + np.exp(-(c[..., 2] - EXP18.COINT_CENTER) / cfg.GNN_COINT_SCALE))])
        W[:, eye] = 0.0
        # GCN: symmetric normalisation with self loops; SAGE: row-normalised weights
        Wl = W + np.eye(n)
        d = 1 / np.sqrt(Wl.sum(-1))
        rs = W.sum(-1, keepdims=True)
        # Signed edge attributes standardised, diagonal zeroed (the GAT's edge input)
        Eg = (c - e_mu) / e_sd
        Eg[eye] = 0.0
        # Tensors stored in the query dict itself (t_*), read by collate
        q.update(t_nodes=torch.tensor((q["nodes"] - n_mu) / n_sd, dtype=torch.float32),
                 t_gcn=torch.tensor(d[:, :, None] * Wl * d[:, None, :], dtype=torch.float32),
                 t_sage=torch.tensor(np.divide(W, rs, out=np.zeros_like(W), where=rs > 0), dtype=torch.float32),
                 t_edge=torch.tensor(Eg, dtype=torch.float32),
                 t_cand=torch.tensor(q["cand"], dtype=torch.long),
                 t_feat=torch.tensor(np.nan_to_num((q["feats"] - f_mu) / f_sd), dtype=torch.float32),
                 t_label=torch.tensor(q["label"], dtype=torch.float32),
                 t_ok=torch.tensor(q["ok"]))


def collate(qs):
    """exp18.collate for queries of the same universe (same N); the mask keeps
    the candidates with a finite label."""
    B, M = len(qs), max(len(q["cand"]) for q in qs)
    b = dict(nodes=torch.stack([q["t_nodes"] for q in qs]), gcn=torch.stack([q["t_gcn"] for q in qs]),
             sage=torch.stack([q["t_sage"] for q in qs]), edge=torch.stack([q["t_edge"] for q in qs]),
             cand=torch.zeros(B, M, cfg.K, dtype=torch.long), feat=torch.zeros(B, M, len(PRED)),
             mask=torch.zeros(B, M, dtype=torch.bool), label=torch.zeros(B, M))
    # Pad every query to M candidates; the padded slots stay masked out
    for i, q in enumerate(qs):
        m = len(q["cand"])
        b["cand"][i, :m], b["feat"][i, :m], b["label"][i, :m], b["mask"][i, :m] = (
            q["t_cand"], q["t_feat"], q["t_label"], q["t_ok"])
    return b


def batches(qs, rng=None):
    """Batches of P['batch'] queries inside the same universe, shuffled if rng."""
    order = rng.permutation(len(qs)) if rng is not None else np.arange(len(qs))
    # Group by universe (same N, so the tensors stack), then cut; batch order shuffled if rng
    by = {}
    for i in order:
        by.setdefault(qs[i]["universe"], []).append(qs[i])
    out = [lst[i:i + P["batch"]] for lst in by.values() for i in range(0, len(lst), P["batch"])]
    return [out[i] for i in rng.permutation(len(out))] if rng is not None else out


def fit_gnn(arch, fit_q, val_q, seed, max_epochs=None):
    """exp18.fit, with batches inside a universe: Adam, early stopping on the
    validation steps, best state restored."""
    # One seed for the network's initialisation and dropout (torch) and the batch order (numpy)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # exp18's GNN with the candidates' predictors as extra inputs ("+feat")
    model = EXP18.GNN(arch, True)
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    val_b = [collate(b) for b in batches(val_q)]
    best, state, wait, log = np.inf, None, 0, {}
    for epoch in range(1, (max_epochs or P["max_epochs"]) + 1):
        # One epoch on the training batches: masked MSE on the realized label
        model.train()
        for bq in batches(fit_q, rng):
            b = collate(bq)
            loss = EXP18.loss_fn(model(b), b, "realized")
            opt.zero_grad()
            loss.backward()
            opt.step()
        # Early stopping on the validation loss; the best state is kept
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([EXP18.loss_fn(model(b), b, "realized").item() for b in val_b]))
        if vl < best:
            best, wait, state = vl, 0, copy.deepcopy(model.state_dict())
            log = dict(best_epoch=epoch, val_loss=vl)
        else:
            wait += 1
            if wait >= P["patience"]:
                break
    model.load_state_dict(state)
    model.eval()
    log["stop_epoch"] = epoch
    return model, log


def gnn_picks(fam, Q, seeds, every, log=print):
    """Retrain at test steps TEST, TEST + every, ...; each model scores the
    test steps until the next retraining. Mean score over the seeds."""
    last = max(q["step"] for q in Q)
    retrain = list(range(TEST, last + 1, every))
    picks, logs = [], []
    for r in retrain:
        t_r = time.perf_counter()
        # Fit up to step r - 1 - FINAL_GNN_VAL, validate on the FINAL_GNN_VAL steps before r,
        # test on the steps from r to the next retraining
        fit_q = [q for q in Q if q["step"] <= r - 1 - cfg.FINAL_GNN_VAL]
        val_q = [q for q in Q if r - 1 - cfg.FINAL_GNN_VAL < q["step"] <= r - 1]
        test_q = [q for q in Q if r <= q["step"] < r + every]
        # Tensors of all three sets, standardised with the fit + validation statistics
        gnn_tensors(fit_q + val_q, fit_q + val_q + test_q)
        for arch in ARCHS:
            sc = [np.zeros(len(q["cand"])) for q in test_q]
            for sd in seeds:
                model, lg = fit_gnn(arch, fit_q, val_q, sd)
                logs.append(dict(family=fam, retrain=r, arch=arch, seed=sd, **lg))
                # Each seed's model adds its share to the mean score of the test candidates
                with torch.no_grad():
                    for i, q in enumerate(test_q):
                        sc[i] += model(collate([q]))[0, :len(q["cand"])].numpy() / len(seeds)
            # Pick per test query: the candidate with the highest mean score
            for q, s in zip(test_q, sc):
                row = int(q["rows"][int(np.argmax(s))])
                picks.append(dict(family=fam, selector=arch, universe=q["universe"], step=q["step"], row=row))
        log(f"    GNN {fam} retrain at step {r}: {len(fit_q)} + {len(val_q)} training queries, "
            f"{len(test_q)} test, {time.perf_counter() - t_r:.0f} s", flush=True)
    return pd.DataFrame(picks), pd.DataFrame(logs)


# ---------------------------------------------------------------- the common layer
def trade(c, sup):
    """Minimum-nu weights on the support, frozen rule out of sample, and the
    in-sample / out-of-sample basket description."""
    # Weights from the in-sample VAR and Gamma_0, traded out of sample with the frozen rule
    nu, W = support_nu(c["A"], c["G"], sup[None])
    w = W[0]
    r = backtest.run(c["S_in"], c["S_out"], sup, w)
    # Basket series in and out of sample: phi2, half-life and variance of each
    b_in, b_out = basket(c["S_in"], sup[None], W)[0], basket(c["S_out"], sup[None], W)[0]
    p_in, p_out = phi2_rows(b_in[None])[0], phi2_rows(b_out[None])[0]
    return dict(nu=nu[0], half_life_is=half_life_rows(np.array([p_in]))[0], var_is=np.var(b_in, ddof=1),
                var_oos=np.var(b_out, ddof=1), oos_phi2=p_out, oos_half_life=half_life_rows(np.array([p_out]))[0],
                oos_net_return=r["net_return"], oos_sharpe=EXP08.sharpe(r["daily_net_pnl"]), n_trades=r["n_trades"],
                gross_pnl=r["gross_pnl"], costs=r["costs"]), r["daily_net_pnl"]


def drawn_reference(D, c, rng):
    """The random candidates of the query: medians of the stored labels and of
    the in-sample / out-of-sample variance, and R random series traded."""
    idx = c["rows"]
    g = D.iloc[idx]
    # Only the randomly drawn candidates, each with its minimum-nu weights
    d = np.flatnonzero(g.drawn.to_numpy())
    sup = np.stack([parse(a) for a in g.assets.iloc[d]])
    nu, W = support_nu(c["A"], c["G"], sup)
    # Sample variance of each basket's value, in sample and out of sample (unit-norm weights)
    v_in = np.var(basket(c["S_in"], sup, W), axis=1, ddof=1)
    v_out = np.var(basket(c["S_out"], sup, W), axis=1, ddof=1)
    med = dict(nu=np.nanmedian(nu), half_life_is=np.nanmedian(g.half_life_is.iloc[d]), var_is=np.nanmedian(v_in),
               var_oos=np.nanmedian(v_out), **{k: np.nanmedian(g[k].iloc[d]) for k in LABELS})
    # R of them traded in full: their daily P&L builds the random equity band
    pick = rng.choice(len(d), R, replace=False)
    daily, trades, costs, gross = [], [], [], []
    for i in pick:
        r = backtest.run(c["S_in"], c["S_out"], sup[i], W[i])
        daily.append(r["daily_net_pnl"])
        trades.append(r["n_trades"])
        costs.append(r["costs"])
        gross.append(r["gross_pnl"])
    med.update(n_trades=np.median(trades), costs=np.median(costs), gross_pnl=np.median(gross))
    return med, np.array(daily)


def check_candidates(D, ctx, rng, n):
    """n exp08 candidates of test queries recomputed from scratch: features
    (candidate_features; nu and half_life_is against the stored float64, the
    other predictors against exp10's float32) and labels (backtest.run, phi2).
    Returns the largest gaps and the float32 mismatches."""
    # Random test queries, one random stored candidate from each
    keys = [k for k in ctx if k[1] >= TEST]
    dev_f, dev_l, mism = 0.0, 0.0, 0
    for j in rng.choice(len(keys), n, replace=False):
        c = ctx[keys[j]]
        row = int(rng.choice(c["rows"]))
        sup = parse(D.assets.iloc[row])
        # Features from the prices up to t - 1 only, as exp08 computed them
        f, _ = candidate_features(c["X"][:c["t"]], sup[None])
        dev_f = max(dev_f, abs(f["nu"][0] - D.nu64.iloc[row]), abs(f["half_life_is"][0] - D.half_life_is.iloc[row]))
        # The predictors must equal exp08's stored float32 values exactly
        for k in PRED:
            a, b = np.float32(f[k][0]), D[k].iloc[row]
            mism += int(not (a == b or (np.isnan(a) and np.isnan(b))))
        # Labels re-traded through the common layer
        m, _ = trade(c, sup)
        dev_l = max(dev_l, *(abs(m[k] - D[k].iloc[row]) for k in LABELS))
    return dev_f, dev_l, mism


# ---------------------------------------------------------------- (d) near-zero variance
def variance_check(log=print):
    """exp01's 40 windows (top 100 by nu vs its 100 random supports) and exp04's
    minimum-nu basket (vs its 100 random supports): in-sample variance of the
    basket with unit-norm weights over the median of the random ones, with the
    numerator 'full' and 'block'."""
    prices = load_prices()
    # Every K-subset of the N_ASSETS-stock universe, enumerated as in exp01
    subsets = np.array(list(combinations(range(cfg.N_ASSETS), cfg.K)))
    ex01 = pd.read_csv(cfg.RESULTS / "exp01_premise.csv")
    # Same seed and draw order as exp01, so its windows and random supports come back
    rng = np.random.default_rng(cfg.SEED)
    # var(S, idx, W): sample variance over the days of S of the baskets subsets[idx] with weights W[idx]
    var = lambda S, idx, W: np.var(basket(S, subsets[idx], W[idx]), axis=1, ddof=1)
    rows = []
    # cfg.NU_NUMERATOR is switched below; the finally block restores it
    mode = cfg.NU_NUMERATOR
    try:
        for w in range(cfg.N_WINDOWS):
            S_in, S_out, _, start = draw_window(prices, rng)
            assert str(start.date()) == ex01.start.iloc[w]
            # 'full': exp01's top 100 by nu against its 100 random supports
            cfg.NU_NUMERATOR = "full"
            nu, W = EXP20.enumerate_nu(S_in, subsets)
            f2 = EXP20.phi2_all(S_out, subsets, W)
            ok = np.isfinite(nu) & np.isfinite(f2)
            top = np.argsort(np.where(ok, nu, np.inf))[:EXP20.EXP01.N_TOP]
            rand = rng.choice(np.flatnonzero(ok), EXP20.EXP01.N_TOP, False)      # exp01's draw
            vr = np.median(var(S_in, rand, W))
            rows.append(dict(part="variance_check", source="exp01", numerator="full", window=w + 1,
                             top100_ratio=np.median(var(S_in, top, W)) / vr, best_ratio=var(S_in, top[:1], W)[0] / vr))
            # 'block': same window and random supports, its own top 100 and weights
            cfg.NU_NUMERATOR = "block"
            nub, Wb = EXP20.enumerate_nu(S_in, subsets)
            topb = np.argsort(np.where(np.isfinite(nub), nub, np.inf))[:EXP20.EXP01.N_TOP]
            vrb = np.median(var(S_in, rand, Wb))
            rows.append(dict(part="variance_check", source="exp01", numerator="block", window=w + 1,
                             top100_ratio=np.median(var(S_in, topb, Wb)) / vrb, best_ratio=var(S_in, topb[:1], Wb)[0] / vrb))
        log(f"    exp01: {cfg.N_WINDOWS} windows", flush=True)
        # exp04: same universes (WF_SEED draws) and steps; best basket vs its random ones
        wf = pd.read_csv(cfg.RESULTS / "exp04_walkforward.csv")
        rng4 = np.random.default_rng(cfg.WF_SEED)
        unis = [rng4.choice(prices.columns, cfg.N_ASSETS, replace=False) for _ in range(cfg.WF_UNIVERSES)]
        # Support (sorted tuple of indices) -> its position in subsets
        pos = {tuple(r): i for i, r in enumerate(subsets.tolist())}
        for u, cols in enumerate(unis, 1):
            X = prices[cols].values
            for s, g in wf[wf.universe == u].groupby("step"):
                t = tstep(s)
                S_in = X[t - cfg.T_IN:t]
                assert str(prices.index[t].date()) == g.oos_start.iloc[0]
                best = pos[tuple(parse(g[g.basket == "best"].assets.iloc[0]).tolist())]
                rnd = np.array([pos[tuple(parse(a).tolist())] for a in g[g.basket != "best"].assets])
                # 'full' uses exp04's best support; 'block' takes its own minimum-nu support
                for mode_ in ("full", "block"):
                    cfg.NU_NUMERATOR = mode_
                    if mode_ == "full":
                        # Weights only for exp04's best and random supports; the other rows of W stay zero
                        sel = np.concatenate([[best], rnd])
                        W = np.zeros((len(subsets), cfg.K))
                        W[sel] = support_nu(fit_var1(S_in), covariance(S_in), subsets[sel])[1]
                        b = best
                    else:
                        nub, W = EXP20.enumerate_nu(S_in, subsets)
                        b = int(np.argmin(np.where(np.isfinite(nub), nub, np.inf)))
                    rows.append(dict(part="variance_check", source="exp04", numerator=mode_, universe=u, step=s,
                                     best_ratio=var(S_in, [b], W)[0] / np.median(var(S_in, rnd, W))))
            log(f"    exp04 universe {u} done", flush=True)
    finally:
        cfg.NU_NUMERATOR = mode
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- summaries
# T: the family's per-query rows; daily[(selector, universe)]: the contiguous daily net P&L (dollars) over the
# test steps; rnd_daily[universe]: (R, days) of the random series. Totals in % of CAPITAL.
def summary_rows(T, daily, rnd_daily):
    """Table (a) for one family: one row per selector."""
    # Per-query net returns of nu_min and random: the references of the paired tests
    nu = T[T.selector == "nu_min"].set_index(["universe", "step"]).oos_net_return
    rd = T[T.selector == "random"].set_index(["universe", "step"]).oos_net_return
    out = []
    for sel in SELECTORS:
        g = T[T.selector == sel].set_index(["universe", "step"])
        # Random: median over its R series per universe; the others: their one series
        if sel == "random":
            tot = np.mean([np.median(rnd_daily[u].sum(axis=1)) / cfg.CAPITAL for u in rnd_daily])
            sh = np.median([np.median([EXP08.sharpe(x) for x in rnd_daily[u]]) for u in rnd_daily])
        else:
            tot = np.mean([daily[(sel, u)].sum() / cfg.CAPITAL for u in g.index.unique(0)])
            sh = np.median([EXP08.sharpe(daily[(sel, u)]) for u in g.index.unique(0)])
        # Paired Wilcoxon on the per-query net return (p = 1 when every difference is 0)
        p = lambda ref: (lambda d: wilcoxon(d).pvalue if (d != 0).any() else 1.0)((g.oos_net_return - ref).dropna())
        out.append(dict(selector=sel, hl_is=g.half_life_is.median(), var_is_rel=g.var_is_rel.median(),
                        phi2_oos=g.oos_phi2.median(), hl_oos=g.oos_half_life.median(),
                        var_oos_rel=g.var_oos_rel.median(), net_total=100 * tot, sharpe=sh,
                        profit_share=float((g.oos_net_return > 0).mean()),
                        gross_total=100 * g.groupby(level=0).gross_pnl.sum().mean() / cfg.CAPITAL,
                        costs_total=100 * g.groupby(level=0).costs.sum().mean() / cfg.CAPITAL,
                        trades=g.n_trades.median(),
                        vs_numin_p=p(nu) if sel != "nu_min" else np.nan, vs_random_p=p(rd) if sel != "random" else np.nan))
    return pd.DataFrame(out)


# Cumulative net equity of every selector, one panel per family, over the random band
def figure(eq, rnd_eq, dates):
    """Figure final_equity. Per family: eq[fam][selector] cumulative net return (% of capital, mean over
    the universes), rnd_eq[fam] the same for the R random series (R, days), dates[fam] the days.
    Returns the path of the saved figure."""
    use_thesis_style()
    # Colour and line style per selector: nu-based in ink, exp10's models in blues, GNNs in orange
    style = {"nu_min": (INK, "-"), "greedy": (INK, "--"), "sa_elm": (INK, ":"),
             "ridge_phi": (ACCENT, "-"), "ridge_sharpe": (ACCENT, "--"), "lgbm_phi": ("#16407a", "-"),
             "lgbm_sharpe": ("#16407a", "--"), "gcn": ("#c8742c", "-"), "sage": ("#c8742c", "--"),
             "gat": ("#c8742c", ":"), "transfer": ("#3d8a5a", "-")}
    names = {"nu_min": r"$\nu$ min (exhaustive)", "greedy": r"greedy $\nu$", "sa_elm": "SA + ELM",
             "ridge_phi": r"ridge, $\varphi^2$", "ridge_sharpe": "ridge, Sharpe", "lgbm_phi": r"LightGBM, $\varphi^2$",
             "lgbm_sharpe": "LightGBM, Sharpe", "gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT",
             "transfer": "transferred (exp19)"}
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 6.6), sharex=True)
    for ax, fam in zip(axes, FAMILIES):
        # Random series: 5th-95th percentile band and median across the R series
        lo, mid, hi = np.percentile(rnd_eq[fam], [5, 50, 95], axis=0)
        ax.fill_between(dates[fam], lo, hi, color=CLOUD, lw=0, label="random, 5th-95th percentile")
        ax.plot(dates[fam], mid, color=MUTED, lw=0.9, ls="-.", label="random, median")
        for sel, (col, ls) in style.items():
            ax.plot(dates[fam], eq[fam][sel], color=col, ls=ls, lw=1.6 if sel == "nu_min" else 0.9, label=names[sel])
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_title(f"{FAM_NAMES[fam]}, mean over the universes")
        ax.set_ylabel("cumulative net return (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return save_figure(fig, "final_equity")


# ---------------------------------------------------------------- run
# With reuse, load CACHE/<name>.parquet if present; else build and save it. -> (frame, hit)
def cached(name, reuse, build):
    """CACHE/<name>.parquet if reuse and it exists, else build() saved there. Returns (DataFrame, loaded)."""
    path = CACHE / f"{name}.parquet"
    if reuse and path.exists():
        return pd.read_parquet(path), True
    out = build()
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out, False


def trial():
    """Time every piece on small samples and print an estimate."""
    torch.set_num_threads(8)
    est = {}
    t0 = time.perf_counter()
    prices = {name: px for _, name, px in EXP08.universes()}
    D = {f: load_family(f) for f in FAMILIES}
    ctx = {f: contexts(D[f], prices) for f in FAMILIES}
    print(f"data and contexts: {time.perf_counter() - t0:.0f} s", flush=True)
    # One S&P 500 query to time greedy and SA
    c = ctx["spx"][("spx1", 20)]
    t1 = time.perf_counter()
    gs, gnu = greedy_support(c["A"], c["G"], c["n"], cfg.K)
    t_g = time.perf_counter() - t1
    t1 = time.perf_counter()
    anneal(c["A"], c["G"], gs, c["n"], np.random.default_rng(0))
    t_sa = time.perf_counter() - t1
    # Scaled to rough counts of queries (820) and SA runs (300), in minutes
    est["greedy + SA"] = (820 * t_g + 300 * t_sa) / 60
    print(f"greedy {t_g:.2f} s, SA {t_sa:.2f} s per query", flush=True)
    for fam in FAMILIES:                                   # exp10: one LightGBM + ridge at the largest training set
        Dm = D[fam]
        steps = Dm.step.to_numpy()
        n_last = int(np.searchsorted(steps, steps.max()))
        X = Dm[PRED].to_numpy()
        y = -Dm.oos_phi2.to_numpy()[:n_last]
        ok = np.isfinite(y)
        keys = (Dm.step.astype(str) + "|" + Dm.universe).to_numpy()
        t1 = time.perf_counter()
        EXP10.fit_lgbm(X[:n_last][ok], y[ok], keys[:n_last][ok])
        EXP10.fit_ridge(X[:n_last][ok], y[ok])
        t_fit = time.perf_counter() - t1
        tot_rows = sum(int(np.searchsorted(steps, s)) for s in range(TEST, steps.max() + 1))
        est[f"exp10 {fam}"] = 2 * t_fit * tot_rows / n_last / 60
        print(f"exp10 {fam}: one fit on {n_last} rows {t_fit:.0f} s", flush=True)
    # Transfer model rebuilt once
    t1 = time.perf_counter()
    transfer_model()
    est["transfer"] = (time.perf_counter() - t1) / 60
    print(f"transfer model rebuilt: {time.perf_counter() - t1:.0f} s", flush=True)
    # GNN: one gcn and one gat fit at the first test step and at step 41 (the last)
    seeds = [int(x) for x in np.random.SeedSequence([cfg.FINAL_SEED, 1]).generate_state(P["seeds"])]
    for fam in FAMILIES:
        t1 = time.perf_counter()
        Q = gnn_queries(D[fam], ctx[fam])
        print(f"GNN queries {fam}: {time.perf_counter() - t1:.0f} s", flush=True)
        per_r = {}
        for r in (TEST, 41):
            fit_q = [q for q in Q if q["step"] <= r - 1 - cfg.FINAL_GNN_VAL]
            val_q = [q for q in Q if r - 1 - cfg.FINAL_GNN_VAL < q["step"] <= r - 1]
            gnn_tensors(fit_q + val_q, fit_q + val_q)
            tt = {}
            for arch in ("gcn", "gat"):
                t1 = time.perf_counter()
                _, lg = fit_gnn(arch, fit_q, val_q, seeds[0])
                tt[arch] = time.perf_counter() - t1
                print(f"  {fam} retrain at {r}, {arch}: stop epoch {lg['stop_epoch']} (best {lg['best_epoch']}), "
                      f"{tt[arch]:.0f} s", flush=True)
            per_r[r] = (2 * tt["gcn"] + tt["gat"]) * len(seeds)       # sage ~ gcn
        est[f"GNN {fam} per retrain (3 archs x {len(seeds)} seeds)"] = (per_r[TEST] + per_r[41]) / 2 / 60
    # Common layer: one random reference and one trade
    t1 = time.perf_counter()
    rng = np.random.default_rng(0)
    drawn_reference(D["spx"], c, rng)
    trade(c, gs)
    # Scaled to the test queries: 31 test steps (11-41) x 10 universes
    est["layer"] = (time.perf_counter() - t1) * 310 / 60
    print(f"common layer: {time.perf_counter() - t1:.1f} s per query", flush=True)
    # Variance check: one exp01 window enumerated
    t1 = time.perf_counter()
    prices_all = load_prices()
    subsets = np.array(list(combinations(range(cfg.N_ASSETS), cfg.K)))
    S_in, S_out, _, _ = draw_window(prices_all, np.random.default_rng(cfg.SEED))
    EXP20.enumerate_nu(S_in, subsets)
    EXP20.phi2_all(S_out, subsets, EXP20.enumerate_nu(S_in, subsets)[1])
    t_w = time.perf_counter() - t1
    # Rough scaling: exp01's 40 windows and exp04's 205 steps (5 universes x 41), with the code's allowances
    est["variance check"] = (40 * t_w * 1.4 + 205 * t_w / 2) / 60
    print(f"variance check: one exp01 window {t_w:.1f} s", flush=True)
    # Totals for GNN retraining every 1, 5 or 10 test steps
    base = sum(v for k, v in est.items() if not k.startswith("GNN"))
    per = sum(v for k, v in est.items() if k.startswith("GNN"))
    print("\nestimates (min): " + "; ".join(f"{k} {v:.1f}" for k, v in est.items()))
    for e in (1, 5, 10):
        n_r = len(range(TEST, 42, e))
        print(f"  GNN retrained every {e:2d} steps ({n_r} retrains per family): GNN {per * n_r:.0f} min, "
              f"total {base + per * n_r:.0f} min")


def main(reuse=False):
    """Run every selector on the test steps of both families, trade the picks on the common layer, run
    the checks and the variance check (d); print the tables and write results/exp24_final_comparison.csv,
    the macros and the figure final_equity. With reuse, the cached picks of exp10's models, the transfer
    model and the GNNs are loaded from CACHE when present."""
    t0 = time.perf_counter()
    torch.set_num_threads(8)
    numbers = Numbers()
    # Independent random streams: random series, SA, ELM, GNN seeds, candidate checks
    s_rand, s_sa, s_elm, s_gnn, s_chk = np.random.SeedSequence(cfg.FINAL_SEED).spawn(5)
    prices = {name: px for _, name, px in EXP08.universes()}
    D = {f: load_family(f) for f in FAMILIES}
    ctx = {f: contexts(D[f], prices) for f in FAMILIES}
    print(f"data: {', '.join(f'{f} {len(D[f])} rows, {len(ctx[f])} queries' for f in FAMILIES)}", flush=True)

    # ---- nu-based selectors
    t1 = time.perf_counter()
    print("\n=================== nu: exhaustive, greedy, SA + ELM", flush=True)
    Q = nu_selectors(D, ctx, np.random.default_rng(s_sa), np.random.default_rng(s_elm))
    te = Q[Q.step >= TEST]
    # The exhaustive minimum on the S&P 500 universes must be exp04's best basket
    wf = pd.read_csv(cfg.RESULTS / "exp04_walkforward.csv")
    best = wf[wf.basket == "best"].assign(universe=lambda d: "spx" + d.universe.astype(str)).set_index(["universe", "step"])
    q_spx = Q[Q.family == "spx"].set_index(["universe", "step"])
    same04 = float((q_spx.exh_assets == best.assets.reindex(q_spx.index)).mean())
    print(f"  exhaustive minimum = exp04's best basket in {100 * same04:.0f}% of the {len(q_spx)} S&P 500 queries")
    assert same04 == 1.0
    # ELM check: does its 'far' call agree with the true gap on the test queries?
    tr = Q[Q.step < TEST]
    acc = float((te.elm_far == te.far).mean())
    print(f"  ELM training: {len(tr)} queries, greedy 'far' (> {cfg.FINAL_ELM_GAP}) in {int(tr.far.sum())}; on the test "
          f"queries: 'far' in {int(te.far.sum())} of {len(te)}, ELM says 'far' in {int(te.elm_far.sum())} (SA launched), "
          f"agreement {100 * acc:.0f}%")
    # Per family: gaps of greedy and SA+ELM from the exhaustive nu, and the thesis macros
    for fam, g in te.groupby("family", sort=False):
        print(f"  {fam}: gap from the exhaustive nu, median [90th pct]: greedy {g.gap_greedy.median():.4f} "
              f"[{g.gap_greedy.quantile(0.9):.4f}], exact {100 * (g.gap_greedy < 1e-12).mean():.0f}%; SA+ELM "
              f"{g.gap_sa_elm.median():.4f} [{g.gap_sa_elm.quantile(0.9):.4f}], exact {100 * (g.gap_sa_elm < 1e-12).mean():.0f}%; "
              f"SA launched {int(g.elm_far.sum())} of {len(g)}")
        key = f"final_{fam}"
        (numbers.set(f"{key}_sa_launched", int(g.elm_far.sum()), 0).set(f"{key}_sa_queries", len(g), 0)
         .set(f"{key}_gap_greedy", g.gap_greedy.median(), 4).set(f"{key}_gap_saelm", g.gap_sa_elm.median(), 4)
         .set(f"{key}_exact_greedy", 100 * (g.gap_greedy < 1e-12).mean(), 0)
         .set(f"{key}_exact_saelm", 100 * (g.gap_sa_elm < 1e-12).mean(), 0)
         .set(f"{key}_far_greedy", int(g.far.sum()), 0))
    numbers.set("final_elm_train", len(tr), 0).set("final_elm_train_far", int(tr.far.sum()), 0)
    numbers.set("final_elm_agreement", 100 * acc, 0)
    print(f"  ({time.perf_counter() - t1:.0f} s)", flush=True)

    # ---- exp10's models, transfer, GNNs (cached)
    t1 = time.perf_counter()
    print("\n=================== exp10's ridge and LightGBM, refitted", flush=True)
    devs = {}

    # Refit exp10's models per family; the gaps against its CSV go into devs
    def build10():
        """exp10's picks of both families; the gaps from its CSV go into devs."""
        parts = []
        for fam in FAMILIES:
            p, devs[fam], devs[fam + "_nan"] = exp10_picks(fam, D[fam])
            parts.append(p)
        return pd.concat(parts, ignore_index=True)
    P10, hit = cached("exp10_picks", reuse, build10)
    if hit:
        print("  loaded from the cache (checked when built)")
    else:
        print("  against exp10's CSV (first phi2 and Sharpe, top 10, Spearman, Kendall, precision@100): " + "; ".join(
            f"{f} max |diff| {devs[f]:.1e}, NaN mismatches {devs[f + '_nan']}" for f in FAMILIES))
        assert all(devs[f] < 1e-9 and devs[f + "_nan"] == 0 for f in FAMILIES)
    print(f"  ({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)

    t1 = time.perf_counter()
    print("\n=================== exp19's restricted transfer model", flush=True)
    tdev = {}

    # Rebuild the transfer model once, pick on both families, keep the gaps vs exp19
    def build_tr():
        """The transfer model's picks of both families; the gaps from exp19's CSV go into tdev."""
        model = transfer_model()
        parts = []
        for fam in FAMILIES:
            p, tdev[fam] = transfer_picks(fam, D[fam], model)
            parts.append(p)
        return pd.concat(parts, ignore_index=True)
    PT, hit = cached("transfer_picks", reuse, build_tr)
    if not hit:
        print("  against exp19's CSV (Spearman and first phi2 per query, every step): " +
              "; ".join(f"{f} max |diff| {tdev[f]:.1e}" for f in FAMILIES))
        assert all(v < 1e-9 for v in tdev.values())
    print(f"  ({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)

    t1 = time.perf_counter()
    print(f"\n=================== GNNs, retrained every {cfg.FINAL_GNN_EVERY} test steps", flush=True)
    # P['seeds'] GNN seeds from their own stream, shared by every retraining
    seeds = [int(x) for x in s_gnn.generate_state(P["seeds"])]
    glogs = []

    # GNN picks per family; the fit logs are collected in glogs
    def build_gnn():
        """The picks of the three GNNs on both families; the fit logs go into glogs."""
        parts = []
        for fam in FAMILIES:
            Qg = gnn_queries(D[fam], ctx[fam])
            p, lg = gnn_picks(fam, Qg, seeds, cfg.FINAL_GNN_EVERY)
            parts.append(p)
            glogs.append(lg)
        return pd.concat(parts, ignore_index=True)
    PG, hit = cached(f"gnn_picks_every{cfg.FINAL_GNN_EVERY}", reuse, build_gnn)
    # Fit logs: saved next to freshly built picks, read back with cached ones
    if not hit:
        L = pd.concat(glogs, ignore_index=True)
        L.to_parquet(CACHE / f"gnn_logs_every{cfg.FINAL_GNN_EVERY}.parquet", index=False)
    else:
        L = pd.read_parquet(CACHE / f"gnn_logs_every{cfg.FINAL_GNN_EVERY}.parquet")
    print(f"  seeds {seeds}; stop epoch median {L.stop_epoch.median():.0f}, best epoch median {L.best_epoch.median():.0f}, "
          f"validation MSE median {L.val_loss.median():.3f} ({len(L)} fits)")
    print(f"  ({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)

    # ---- the common layer
    t1 = time.perf_counter()
    print("\n=================== the common out-of-sample layer", flush=True)
    rng_r = np.random.default_rng(s_rand)
    # Surrogate picks are exp08 rows; the nu-based supports come from Q
    picks = pd.concat([P10, PT, PG], ignore_index=True)
    # daily[(family, selector, universe)] and rnd_daily[family][universe]: one block of T_OUT days per test step
    rows, daily, rnd_daily, dev_lab, dev04 = [], {}, {}, 0.0, 0.0
    for fam in FAMILIES:
        Dm = D[fam]
        pk = picks[picks.family == fam].set_index(["selector", "universe", "step"]).row
        qf = Q[Q.family == fam].set_index(["universe", "step"])
        for (u, s), c in ctx[fam].items():
            if s < TEST:
                continue
            # Only test steps are traded; the random reference also scales every variance
            ref, rd = drawn_reference(Dm, c, rng_r)
            rnd_daily.setdefault(fam, {}).setdefault(u, []).append(rd)
            rows.append(dict(family=fam, selector="random", universe=u, step=s, assets="", in_candidates=True,
                             var_is_rel=1.0, var_oos_rel=1.0, **ref))
            # The support of every selector for this query
            q = qf.loc[(u, s)]
            sel_sup = {"nu_min": parse(q.exh_assets), "greedy": parse(q.greedy), "sa_elm": parse(q.sa_elm)}
            sel_sup.update({k: parse(Dm.assets.iloc[pk.loc[(k, u, s)]]) for k in SURROGATES})
            # Support string -> exp08 row, to find a selected support among the candidates
            pos = {a: i for i, a in zip(c["rows"], Dm.assets.iloc[c["rows"]])}
            for sel, sup in sel_sup.items():
                a = " ".join(map(str, sup))
                m, d = trade(c, sup)
                row = pos.get(a)
                if row is not None:                         # an exp08 candidate: its stored labels
                    dev_lab = max(dev_lab, *(abs(m[k] - Dm[k].iloc[row]) for k in LABELS))
                    m.update({k: Dm[k].iloc[row] for k in LABELS}, half_life_is=Dm.half_life_is.iloc[row],
                             nu=Dm.nu64.iloc[row])
                else:                                       # outside: features from candidate_features
                    f, _ = candidate_features(c["X"][:c["t"]], sup[None])
                    m.update(half_life_is=f["half_life_is"][0], nu=f["nu"][0])
                # nu_min on the S&P 500 must reproduce exp04's out-of-sample results
                if fam == "spx" and sel == "nu_min":
                    b = best.loc[(u, s)]
                    dev04 = max(dev04, abs(m["oos_net_return"] - b.oos_net_return), abs(m["oos_sharpe"] - b.oos_sharpe))
                rows.append(dict(family=fam, selector=sel, universe=u, step=s, assets=a, in_candidates=row is not None,
                                 var_is_rel=m["var_is"] / ref["var_is"], var_oos_rel=m["var_oos"] / ref["var_oos"], **m))
                daily.setdefault((fam, sel, u), []).append(d)
    T = pd.DataFrame(rows)
    # Costs over the absolute gross P&L of the query
    T["cost_share"] = T.costs / T.gross_pnl.abs()
    # The test steps' daily P&L joined into one contiguous walk-forward series
    daily = {k: np.concatenate(v) for k, v in daily.items()}
    rnd_daily = {f: {u: np.concatenate(v, axis=1) for u, v in d.items()} for f, d in rnd_daily.items()}
    # FINAL_CHECK_N candidates recomputed from scratch, half per family
    rng_c = np.random.default_rng(s_chk)
    dev_f, dev_l, mm = check_candidates(D["spx"], ctx["spx"], rng_c, cfg.FINAL_CHECK_N // 2)
    dev_f2, dev_l2, mm2 = check_candidates(D["sector"], ctx["sector"], rng_c, cfg.FINAL_CHECK_N // 2)
    print(f"  {cfg.FINAL_CHECK_N} exp08 candidates recomputed from scratch: nu and half_life_is max gap "
          f"{max(dev_f, dev_f2):.1e}; the {len(PRED)} predictors in float32: {mm + mm2} mismatches; labels max gap "
          f"{max(dev_l, dev_l2):.1e}")
    print(f"  every selected exp08 candidate: labels recomputed with backtest.run, max gap {dev_lab:.1e}; "
          f"nu_min on the S&P 500 vs exp04's out-of-sample net return and Sharpe: max gap {dev04:.1e}")
    # Share of the greedy and SA+ELM supports that are not exp08 candidates
    out_share = T[T.selector.isin(["greedy", "sa_elm"])].groupby("selector").in_candidates.apply(lambda x: 1 - x.mean())
    print(f"  supports outside exp08's candidates: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in out_share.items()))
    assert max(dev_f, dev_f2) < 1e-9 and mm + mm2 == 0 and max(dev_l, dev_l2, dev_lab, dev04) < 1e-9
    (numbers.set("final_check_features", max(dev_f, dev_f2), 1).set("final_check_labels", max(dev_l, dev_l2, dev_lab), 1))
    print(f"  ({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)

    # ---- summaries
    # Per family: table (a), the noise-filter table (c) and the equity curves
    eq, rnd_eq, dates, summ = {}, {}, {}, []
    for fam in FAMILIES:
        Tf = T[T.family == fam]
        unis = sorted(Tf.universe.unique())
        dl = {(sel, u): daily[(fam, sel, u)] for sel in SELECTORS if sel != "random" for u in unis}
        S = summary_rows(Tf, dl, rnd_daily[fam]).assign(family=fam)
        summ.append(S)
        print(f"\n(a) {FAM_NAMES[fam]}, test steps {TEST}-{Tf.step.max()} ({Tf.step.nunique()} steps x {len(unis)} "
              f"universes); medians over the queries; net = total over the contiguous walk-forward, mean over the "
              f"universes (gross and costs likewise, % of capital); Sharpe = whole period, median over the universes; "
              f"p = Wilcoxon per query on the net return")
        print(f"  {'selector':<13}{'hl in':>7}{'var in':>8}{'phi2 out':>9}{'hl out':>8}{'net %':>8}{'gross %':>8}"
              f"{'costs %':>8}{'Sharpe':>8}{'> 0':>6}{'p vs nu min':>12}{'p vs random':>12}")
        for r in S.itertuples():
            # A p-value in 12 characters, a dash where the test does not apply
            fmt = lambda x: "           -" if np.isnan(x) else f"{x:12.4f}"
            print(f"  {r.selector:<13}{r.hl_is:7.2f}{r.var_is_rel:8.2f}{r.phi2_oos:9.3f}{r.hl_oos:8.1f}{r.net_total:+8.1f}"
                  f"{r.gross_total:+8.1f}{r.costs_total:8.1f}{r.sharpe:+8.2f}{100 * r.profit_share:5.0f}%"
                  f"{fmt(r.vs_numin_p)}{fmt(r.vs_random_p)}")
            # LaTeX macros for this selector's row
            key = f"final_{fam}_{TAGS[r.selector]}"
            (numbers.set(f"{key}_hl_is", r.hl_is, 2).set(f"{key}_var_rel", r.var_is_rel, 2)
             .set(f"{key}_phi_oos", r.phi2_oos, 3).set(f"{key}_hl_oos", r.hl_oos, 1)
             .set(f"{key}_var_oos_rel", r.var_oos_rel, 2).set(f"{key}_net", r.net_total, 1)
             .set(f"{key}_gross", r.gross_total, 1).set(f"{key}_costs", r.costs_total, 1)
             .set(f"{key}_sharpe", r.sharpe, 2).set(f"{key}_profit", 100 * r.profit_share, 0))
            for k, t in (("vs_numin_p", "vs_numin_p"), ("vs_random_p", "vs_random_p")):
                if np.isfinite(getattr(r, k)):
                    numbers.set(f"{key}_{t}", p_value(getattr(r, k)))
        print(f"\n(c) {FAM_NAMES[fam]}, the noise filter: in sample -> out of sample (medians over the queries); "
              f"variance over the median of the random candidates of the query")
        print(f"  {'selector':<13}{'half-life':>18}{'out/in':>8}{'variance (rel.)':>20}")
        for sel in ("nu_min", *SURROGATES):
            g = Tf[Tf.selector == sel]
            print(f"  {sel:<13}{g.half_life_is.median():7.2f} -> {g.oos_half_life.median():6.1f}"
                  f"{(g.oos_half_life / g.half_life_is).median():8.1f}{g.var_is_rel.median():9.2f} -> {g.var_oos_rel.median():6.2f}")
        # Equity: mean daily P&L over the universes, cumulated, in % of capital
        # (the test steps are contiguous: the dates run from the decision day of step TEST)
        first = tstep(TEST)
        dates[fam] = prices[unis[0]].index[first:first + Tf.step.nunique() * cfg.T_OUT]
        eq[fam] = {sel: 100 * np.cumsum(np.mean([dl[(sel, u)] for u in unis], axis=0)) / cfg.CAPITAL
                   for sel in SELECTORS if sel != "random"}
        rnd_eq[fam] = 100 * np.cumsum(np.mean([rnd_daily[fam][u] for u in unis], axis=0), axis=1) / cfg.CAPITAL

    # ---- (d)
    t1 = time.perf_counter()
    print("\n=================== (d) near-zero variance", flush=True)
    V = variance_check()
    # Median variance ratio per source and numerator, with the share below 1
    for (src, num), g in V.groupby(["source", "numerator"], sort=False):
        col = "top100_ratio" if src == "exp01" else "best_ratio"
        extra = f"; best alone {g.best_ratio.median():.2f}" if src == "exp01" else ""
        print(f"  {src} {num:<5}: in-sample variance of the {'top 100 by nu' if src == 'exp01' else 'minimum-nu basket'} "
              f"over the median of the random supports, median {g[col].median():.2f} [{g[col].quantile(0.25):.2f}, "
              f"{g[col].quantile(0.75):.2f}]{extra}; below 1 in {100 * (g[col] < 1).mean():.0f}%")
    variance_macros(V, numbers)
    print(f"  ({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)

    numbers.set("final_gnn_every", cfg.FINAL_GNN_EVERY, 0)
    # One CSV with the per-query rows, the summaries and the variance check
    out = pd.concat([T.assign(part="selection"), pd.concat(summ).assign(part="summary"), V], ignore_index=True)
    lead = ["part", "family", "selector", "universe", "step"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out.to_csv(cfg.RESULTS / "exp24_final_comparison.csv", index=False)
    numbers.write()
    print("\nfigure:", figure(eq, rnd_eq, dates))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


# Macros of (d): median variance ratio per source and numerator (exp01: also the best basket alone)
def variance_macros(V, numbers):
    """Set the macros of (d) in numbers from the variance-check rows V."""
    for (src, num), g in V.groupby(["source", "numerator"], sort=False):
        col = "top100_ratio" if src == "exp01" else "best_ratio"
        numbers.set(f"final_var_{VAR_TAGS[src]}_{num}", g[col].median(), 2)
        if src == "exp01":
            numbers.set(f"final_var_{VAR_TAGS[src]}_{num}_best", g.best_ratio.median(), 2)


# --variance-macros: only the macros of (d), from the stored CSV, under their letters-only names; the old names
# (with the digits of exp01 / exp04, which broke the LaTeX build) are dropped. Every value must stay the same.
def rewrite_variance_macros():
    """Rename the macros of (d) to letters-only names, recomputed from the stored CSV; asserts that every
    value is unchanged, then rewrites numbers.tex."""
    out = pd.read_csv(cfg.RESULTS / "exp24_final_comparison.csv", low_memory=False)
    V = out[out.part == "variance_check"]
    numbers = Numbers()
    # (old name, new name); the "_best" macro exists for exp01 only
    pairs = [(f"final_var_{s}_{n}{b}", f"final_var_{t}_{n}{b}") for s, t in VAR_TAGS.items()
             for n in ("full", "block") for b in ("", "_best") if b == "" or s == "exp01"]
    before = {old: numbers.get(old) for old, _ in pairs}
    numbers.drop(*before)
    variance_macros(V, numbers)
    after = {new: numbers.get(new) for _, new in pairs}
    for (old, new) in pairs:
        print(f"  {old} -> {new}: {before[old]} -> {after[new]}")
    assert all(before[old] == after[new] for old, new in pairs), "a value changed"
    numbers.write()
    print("numbers:", cfg.NUMBERS_TEX)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time every piece, write nothing")
    ap.add_argument("--reuse", action="store_true", help="load the cached picks of exp10, transfer and GNNs")
    ap.add_argument("--variance-macros", action="store_true",
                    help="rewrite only the macros of (d) from the CSV, under letters-only names")
    a = ap.parse_args()
    if a.variance_macros:
        rewrite_variance_macros()
    else:
        trial() if a.trial else main(a.reuse)
