"""Dual-class pairs as real planted baskets: the two share classes of the same
company, with equal or almost equal economic rights and different votes,
whose prices are tied by construction. Does the classical criterion find them?
Does a learned surrogate (LightGBM, GNNs) find them where nu does not, on pairs
never seen in training? The first test in which the graph can matter.

Preregistered in results/exp28_preregistration.md (committed alone before any
computation on the pairs): pairs, design, measures, the assignment of the pairs
to the windows and the predictions. This script rebuilds exp01's windows and the
assignment and checks them against that table.

Data: data_io.load_dual_class (Yahoo Finance, "Adj Close", adjusted for splits
and dividends; --download fetches the CSVs with yfinance). exp01's 40 windows,
same dates and titles; in each, 2 of the 30 titles replaced by the two classes
of the assigned pair (N = 30, 142,506 supports). Windows sorted by date: the
first 20 train (pairs DUAL_TRAIN_PAIRS), the last 20 test (DUAL_TEST_PAIRS).

(a) recovery over all supports: minimum nu and minimum variance; rank of the best
    support that holds the pair (chance 2.30%); the simple reference (minimum nu
    among the supports holding the most cointegrated pair of the universe).
(b) persistence out of sample of the pair's spread and of the chosen baskets
    against the random candidates; trading with the frozen rule, exp03's costs.
(c) surrogate on DUAL_CANDIDATES random supports per window: exp08's predictors
    plus the smallest variance of a pair spread inside the support; label = holds
    the pair. LightGBM lambdarank, GCN / GraphSAGE / GAT "+feat" (exp18), the best
    single feature; train on windows 1-20, test on 21-40; permutation test.
"""
import sys, pathlib, time, argparse, copy, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

import config as cfg
from src import backtest
from src.data_io import load_prices, draw_window, load_dual_class
from src.estimation import fit_var1, covariance
from src.features import candidate_features, support_nu, basket, phi2_rows, half_life_rows
from src.graph import edges, node_features, eg_tstats
from src.reporting import Numbers, p_value


# Import a sibling experiment script as a module, to reuse its functions
def _load(name):
    """The module experiments/<name>.py, executed once (its main does not run)."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Earlier experiments reused; predictors: exp10's plus the smallest pair-spread variance
EXP18 = _load("exp18_gnn")                   # Relational, EdgeGAT, COINT_CENTER
EXP20 = _load("exp20_robustness")            # enumerate_nu, phi2_all, EXP01 (N_TOP)
EXP08 = _load("exp08_dataset")               # sharpe
PRED = list(_load("exp10_baselines").PREDICTORS)
FEATS = PRED + ["spread_var_min"]
P = cfg.GNN_PARAMS
ARCHS = ("gcn", "sage", "gat")
# Common split ratios, to label the large jumps of the adjusted prices in data_checks
SPLITS = {"2": 2, "3": 3, "4": 4, "5": 5, "7": 7, "10": 10, "20": 20, "3/2": 1.5,
          "1/2": 1 / 2, "1/3": 1 / 3, "1/5": 1 / 5, "1/10": 1 / 10, "1/20": 1 / 20}
PREREG = cfg.RESULTS / "exp28_preregistration.md"
# All K-subsets of the N_ASSETS positions, the same for every window
SUBSETS = np.array(list(combinations(range(cfg.N_ASSETS), cfg.K)))
SCORERS = ("lgbm", "gcn", "sage", "gat", "single", "nu", "min_var", "lgbm_perm", "gcn_perm")


# --download: both classes of every pair from Yahoo, one CSV per ticker in DUAL_DIR
def download():
    """Write DUAL_DIR/<ticker>.csv for both classes of every pair of DUAL_PAIRS (daily rows)."""
    import yfinance as yf
    cfg.DUAL_DIR.mkdir(parents=True, exist_ok=True)
    for a, b, _ in cfg.DUAL_PAIRS.values():
        for t in (a, b):
            # auto_adjust=False keeps both Close (splits only) and Adj Close (splits and dividends)
            d = yf.download(t, start="2000-01-01", end="2026-10-19", auto_adjust=False, progress=False, actions=True)
            # One ticker per call: keep only the field level of yfinance's (field, ticker) columns
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d.to_csv(cfg.DUAL_DIR / f"{t}.csv")
            print(f"  {t:<6} {len(d)} rows, {d.index[0].date()} -> {d.index[-1].date()}")


# ---------------------------------------------------------------- data checks
# Yahoo series on the panel's days: jumps vs splits, missing days, per-pair spread stats.
# Returns the log Adj Close prices and the table of the checks.
def data_checks(px, numbers):
    """Load the dual-class series on the days of the panel px and print the checks.

    Returns (log Adj Close, one column per ticker, NaN where load_dual_class has
    no price; table of the jumps, missing days and per-pair statistics). The
    dual_data_* macros go into numbers."""
    days = px.index
    adj, rep = load_dual_class(days)
    close, _ = load_dual_class(days, "Close")
    print(f"Yahoo series on the panel's days; US holidays (absent from Yahoo, the panel repeats the price) "
          f"filled with the last price: {min(rep.values())}-{max(rep.values())} days per series")
    rows = []
    # Per series: log jumps over 0.2 (a split ratio within 2%? does the level stay?)
    for t in adj:
        lp = np.log(adj[t])
        d = lp.diff()
        first = lp.first_valid_index()
        missing = int(lp.loc[first:].isna().sum()) if first is not None else len(lp)
        for i in np.flatnonzero(np.abs(d.to_numpy()) > 0.2):
            # Ratio of the price before to the price after (2 for a 2-for-1 split), nearest split ratio
            ratio = float(np.exp(-d.iloc[i]))
            near = min(SPLITS, key=lambda k: abs(ratio / SPLITS[k] - 1))
            # The jump "stays" if over the next 5 days the level moves less than half the jump
            after = lp.to_numpy()[i + 1:i + 6] - lp.to_numpy()[i]
            rows.append(dict(part="jumps", series=t, date=str(lp.index[i].date()), jump=d.iloc[i], ratio=ratio,
                             split=near if abs(ratio / SPLITS[near] - 1) <= 0.02 else "",
                             stays=bool(len(after) == 5 and np.all(np.abs(after) < abs(d.iloc[i]) / 2))))
        rows.append(dict(part="missing", series=t, missing=missing, first=str(first.date()) if first is not None else ""))
    J = pd.DataFrame(rows)
    jumps = J[J.part == "jumps"]
    print(f"\njumps |d log p| > 0.2 on the adjusted prices: {len(jumps)}; near a split ratio (2%): "
          f"{int((jumps.split != '').sum())}")
    for r in jumps.itertuples():
        print(f"  {r.series:<6} {r.date} {r.jump:+.3f} ratio {r.ratio:.3f} {('split ' + r.split) if r.split else '':<10} "
              f"stays {r.stays}")
    miss = J[J.part == "missing"]
    print("missing days on the panel (market open, no price), from the first day: " +
          ", ".join(f"{r.series} {int(r.missing)}" for r in miss.itertuples()))
    print("\nper pair over its period: correlation of daily log returns, sd of the spread log P_A - log P_B (level "
          "and daily change, bp), half-life of the spread level; Adj Close / Close on the first day (the "
          "dividend adjustment: 1 = no dividends since)")
    pr = []
    for pair, (a, b, _) in cfg.DUAL_PAIRS.items():
        x = np.log(adj[[a, b]]).dropna()
        r = x.diff().dropna()
        sp = x[a] - x[b]
        p2 = phi2_rows(sp.to_numpy()[None])[0]
        # Adj Close / Close on the first day: below 1 when dividends were paid since
        f_a = (adj[a] / close[a]).loc[x.index[0]]
        f_b = (adj[b] / close[b]).loc[x.index[0]]
        pr.append(dict(part="pairs", pair=pair, first=str(x.index[0].date()), last=str(x.index[-1].date()), days=len(x),
                       corr=r[a].corr(r[b]), spread_sd_bp=1e4 * sp.std(), spread_change_sd_bp=1e4 * sp.diff().std(),
                       half_life=half_life_rows(np.array([p2]))[0], adj_factor_a=f_a, adj_factor_b=f_b))
        print(f"  {pair:<5}{a:>6}/{b:<6} {x.index[0].date()} -> {x.index[-1].date()} ({len(x):5d} days)  corr "
              f"{pr[-1]['corr']:.3f}  spread sd {pr[-1]['spread_sd_bp']:7.0f} bp, daily {pr[-1]['spread_change_sd_bp']:6.1f} bp"
              f"  half-life {pr[-1]['half_life']:8.1f} d  Adj/Close {f_a:.3f} / {f_b:.3f}")
        key = f"dual_data_{pair.lower()}"
        (numbers.set(f"{key}_corr", pr[-1]["corr"], 3).set(f"{key}_sd", pr[-1]["spread_sd_bp"], 0)
         .set(f"{key}_sd_daily", pr[-1]["spread_change_sd_bp"], 1).set(f"{key}_hl", pr[-1]["half_life"], 1))
    print("  Yahoo's Adj Close adjusts for dividends as well as splits (factors below 1 on the first day): the "
          "different dividends of the two Greif classes enter as total return")
    return np.log(adj), pd.concat([J, pd.DataFrame(pr)], ignore_index=True)


# ---------------------------------------------------------------- windows and assignment
def exp01_windows(px):
    """exp01's 40 windows replayed (its draw after each window included).

    Returns per window: number (1-40), first day, its row i0 in px, the 30 titles."""
    ex01 = pd.read_csv(cfg.RESULTS / "exp01_premise.csv")
    rng = np.random.default_rng(cfg.SEED)
    out = []
    for w in range(cfg.N_WINDOWS):
        S_in, S_out, cols, start = draw_window(px, rng)
        assert str(start.date()) == ex01.start.iloc[w]
        # Redo exp01's draw of N_TOP supports, only to move the generator as exp01 did
        nu, W = EXP20.enumerate_nu(S_in, SUBSETS)
        f2 = EXP20.phi2_all(S_out, SUBSETS, W)
        ok = np.isfinite(nu) & np.isfinite(f2)
        rng.choice(np.flatnonzero(ok), EXP20.EXP01.N_TOP, False)
        out.append(dict(window=w + 1, start=str(start.date()), i0=int(px.index.get_loc(start)), cols=list(cols)))
    return out


def assign(wins, logadj, px):
    """The preregistered rule: windows by date, the first 20 train; among the
    split's pairs available on all the window's days, the least used so far,
    ties by a seeded order; classes already in the universe replaced first; 2
    titles drawn to make room.

    Returns one row per window, in date order, with the pair, the positions
    pos_a, pos_b of its classes and the 30 titles after the replacement."""
    # Window length: T_IN days in sample plus T_OUT out of sample
    L = cfg.T_IN + cfg.T_OUT
    # Days on which both classes of each pair have a price
    avail = {p: (logadj[a].notna() & logadj[b].notna()).to_numpy() for p, (a, b, _) in cfg.DUAL_PAIRS.items()}
    dual_names = {n for v in cfg.DUAL_IN_PANEL.values() for n in v}
    rng = np.random.default_rng(np.random.SeedSequence(cfg.DUAL_SEED).spawn(4)[0])
    uses, rows = {}, []
    for k, w in enumerate(sorted(wins, key=lambda d: (d["start"], d["window"]))):
        split = "train" if k < cfg.N_WINDOWS // 2 else "test"
        # The split's pairs with both classes priced on every day of the window
        pool = [p for p in (cfg.DUAL_TRAIN_PAIRS if split == "train" else cfg.DUAL_TEST_PAIRS)
                if avail[p][w["i0"]:w["i0"] + L].all()]
        # Least-used pair so far; min keeps the first of a seeded permutation on ties
        pair = min(list(rng.permutation(pool)), key=lambda p: uses.get(p, 0))
        uses[pair] = uses.get(pair, 0) + 1
        cols, swapped = list(w["cols"]), []
        # A class already in the universe is first swapped for another panel title
        for name in cfg.DUAL_IN_PANEL[pair]:
            if name in cols:
                pool_t = [c for c in px.columns if c not in cols and c not in dual_names]
                new = pool_t[int(rng.integers(len(pool_t)))]
                swapped.append(f"{name} -> {new}")
                cols[cols.index(name)] = new
        # Two random positions receive the two classes of the pair
        pos = sorted(rng.choice(len(cols), 2, replace=False).tolist())
        removed = [cols[i] for i in pos]
        a, b, _ = cfg.DUAL_PAIRS[pair]
        cols[pos[0]], cols[pos[1]] = a, b
        rows.append(dict(order=k + 1, window=w["window"], start=w["start"], i0=w["i0"], split=split, pair=pair,
                         pos_a=pos[0], pos_b=pos[1], removed=", ".join(removed), swapped="; ".join(swapped), cols=cols))
    return rows


def check_prereg(rows):
    """The assignment must be the preregistered table."""
    # Table rows of the preregistration (they start with the order number), cell by cell
    lines = [l for l in PREREG.read_text(encoding="utf-8").splitlines() if l.startswith("| ") and l[2].isdigit()]
    ref = [[c.strip() for c in l.strip("|").split("|")] for l in lines]
    mine = [[str(r["order"]), str(r["window"]), r["start"], r["split"], r["pair"], r["removed"], r["swapped"]] for r in rows]
    return len(ref) == len(mine) and all(a == b for a, b in zip(ref, mine))


# ---------------------------------------------------------------- one window
# Smallest eigenvalue of Gamma_0 on every support and its unit eigenvector, in blocks
def min_variance_all(G):
    """G = Gamma_0 (N, N); returns lam (m,) and the eigenvectors W (m, K) over SUBSETS."""
    lam, W = np.empty(len(SUBSETS)), np.empty(SUBSETS.shape)
    for a in range(0, len(SUBSETS), cfg.CARD_BLOCK):
        S = SUBSETS[a:a + cfg.CARD_BLOCK]
        Gs = G[S[:, :, None], S[:, None, :]]
        v, V = np.linalg.eigh((Gs + Gs.transpose(0, 2, 1)) / 2)
        lam[a:a + cfg.CARD_BLOCK], W[a:a + cfg.CARD_BLOCK] = v[:, 0], V[:, :, 0]
    return lam, W


# phi2 and half-life of a basket in sample and out of sample
def describe(S_in, S_out, sup, w):
    """Support sup (K,) with weights w (K,) on the two windows of log prices; half-lives in days."""
    b_in, b_out = basket(S_in, sup[None], w[None])[0], basket(S_out, sup[None], w[None])[0]
    p_in, p_out = phi2_rows(b_in[None])[0], phi2_rows(b_out[None])[0]
    return dict(phi2_is=p_in, hl_is=half_life_rows(np.array([p_in]))[0], phi2_oos=p_out,
                hl_oos=half_life_rows(np.array([p_out]))[0])


# Frozen-rule backtest of one basket: net, gross, costs, trades, Sharpe of the daily net
def trade(S_in, S_out, sup, w):
    """backtest.run on S_out (S_in warms up z); dollars, Sharpe annualised (exp08's)."""
    r = backtest.run(S_in, S_out, sup, w)
    return dict(net=r["net_pnl"], gross=r["gross_pnl"], costs=r["costs"], trades=r["n_trades"],
                sharpe=EXP08.sharpe(r["daily_net_pnl"]))


def analyse_window(px, logadj, a, rng):
    """(a), the pair's spread, the candidates of (c) and the references of (b).

    a is one row of assign(); rng draws the DUAL_CANDIDATES candidates. Returns
    (recovery row of (a), dict selector -> basket description and trading of
    (b), query of (c) with candidates, features, labels and the graph)."""
    cols = a["cols"]
    i0 = a["i0"]
    L = cfg.T_IN + cfg.T_OUT
    # Levels: Yahoo's log Adj Close for the dual-class tickers, the panel's for the others
    X = np.column_stack([logadj[c].to_numpy()[i0:i0 + L] if c in logadj else px[c].to_numpy()[i0:i0 + L] for c in cols])
    assert np.isfinite(X).all()
    S_in, S_out = X[:cfg.T_IN], X[cfg.T_IN:]
    ia, ib = a["pos_a"], a["pos_b"]
    # (a) every support scored by nu and by min variance; has = holds both classes
    A, G = fit_var1(S_in), covariance(S_in)
    nu, Wn = EXP20.enumerate_nu(S_in, SUBSETS)
    lam, Wv = min_variance_all(G)
    has = (SUBSETS == ia).any(axis=1) & (SUBSETS == ib).any(axis=1)
    i_nu = int(np.nanargmin(np.where(np.isfinite(nu), nu, np.inf)))
    i_var = int(np.argmin(lam))
    # Reference: most cointegrated pair (most negative EG t), min nu among its supports
    T = eg_tstats(S_in)
    # Per pair the more negative t of the two regression directions, sign flipped: larger = more cointegrated
    co = -np.fmin(T, T.T)
    np.fill_diagonal(co, -np.inf)
    p, q = np.unravel_index(int(np.argmax(co)), co.shape)
    hold = (SUBSETS == p).any(axis=1) & (SUBSETS == q).any(axis=1)
    i_ref = int(np.flatnonzero(hold)[np.nanargmin(np.where(np.isfinite(nu[hold]), nu[hold], np.inf))])
    # The pair's own spread, in sample and out of sample
    sp_in, sp_out = S_in[:, ia] - S_in[:, ib], S_out[:, ia] - S_out[:, ib]
    sp = {"phi2_is": phi2_rows(sp_in[None])[0], "phi2_oos": phi2_rows(sp_out[None])[0]}
    sp.update(hl_is=half_life_rows(np.array([sp["phi2_is"]]))[0], hl_oos=half_life_rows(np.array([sp["phi2_oos"]]))[0])
    # Ranks: 1 + supports strictly better than the best one holding the pair (by nu; by variance)
    rec = dict(window=a["window"], order=a["order"], split=a["split"], pair=a["pair"], start=a["start"],
               nu_has=bool(has[i_nu]), var_has=bool(has[i_var]), ref_has=bool(has[i_ref]),
               most_coint_is_pair={int(p), int(q)} == {ia, ib},
               rank_nu=int(1 + np.sum(nu < np.nanmin(nu[has]))), rank_var=int(1 + np.sum(lam < lam[has].min())),
               nu_min=float(nu[i_nu]), nu_pair=float(np.nanmin(nu[has])), var_pair_rel=float(lam[has].min() / np.median(lam)),
               **{f"spread_{k}": v for k, v in sp.items()})
    sel = {"nu_min": (SUBSETS[i_nu], Wn[i_nu]), "min_var": (SUBSETS[i_var], Wv[i_var]), "reference": (SUBSETS[i_ref], Wn[i_ref])}
    # candidates of (c)
    cand = rng.choice(len(SUBSETS), cfg.DUAL_CANDIDATES, replace=False)     # random order: the first 100 are random
    f, Wc = candidate_features(S_in, SUBSETS[cand])
    Vp = np.diag(G)[:, None] + np.diag(G)[None, :] - 2 * G            # variance of s_i - s_j
    # The K(K-1)/2 pairs of positions inside a support: the smallest spread variance among them
    i, j = np.triu_indices(cfg.K, k=1)
    sc = SUBSETS[cand]
    f["spread_var_min"] = Vp[sc[:, i], sc[:, j]].min(axis=1)
    Xf = np.column_stack([f[k] for k in FEATS]).astype(np.float32)
    # Random reference of (b): the first WF_RANDOM candidates; phi2 OOS over all of them
    ref = [describe(S_in, S_out, SUBSETS[c], Wc[k]) for k, c in enumerate(cand[:cfg.WF_RANDOM])]
    rnd_phi = phi2_rows(basket(S_out, SUBSETS[cand], Wc))
    rnd_tr = [trade(S_in, S_out, SUBSETS[c], Wc[k]) for k, c in enumerate(cand[:cfg.WF_RANDOM])]
    # Query of (c): candidates, features, labels, graph (node features, signed edges)
    E, Fn = edges(S_in), node_features(S_in)
    q_ = dict(window=a["window"], split=a["split"], cand=SUBSETS[cand], feats=Xf.astype(np.float64),
              label=has[cand].astype(float), nodes=np.column_stack([Fn["vol"], Fn["beta"], Fn["avg_corr"]]),
              signed=np.nan_to_num(np.stack([E["corr"], E["pcorr"], E["coint"]], axis=-1)),
              nu=nu[cand], lam=lam[cand], Wc=Wc, S_in=S_in, S_out=S_out)
    rec.update(candidates_with_pair=int(has[cand].sum()), random_phi2_oos=float(np.nanmedian(rnd_phi)),
               random_hl_oos=float(np.nanmedian(half_life_rows(rnd_phi))))
    # (b) the chosen baskets, the spread and the random medians, in and out of sample
    out = {name: {**describe(S_in, S_out, s, w), **trade(S_in, S_out, s, w), "assets": " ".join(cols[k] for k in s),
                  "has": bool(ia in s and ib in s)} for name, (s, w) in sel.items()}
    out["spread"] = {**sp, "has": True}
    out["random"] = {"phi2_oos": float(np.nanmedian(rnd_phi)), "hl_oos": float(np.nanmedian(half_life_rows(rnd_phi))),
                     "phi2_is": float(np.median([d["phi2_is"] for d in ref])), "hl_is": float(np.median([d["hl_is"] for d in ref])),
                     **{k: float(np.median([d[k] for d in rnd_tr])) for k in rnd_tr[0]}}
    return rec, out, q_


# ---------------------------------------------------------------- surrogate
# LightGBM ranker (LGBM_PARAMS, lambdarank), one query group per window; perm_rng, if
# given, shuffles the labels inside each window
def fit_lgbm(qs, perm_rng=None):
    """Train on the queries qs (features FEATS, label 1 = holds the pair); returns the booster."""
    X = np.vstack([q["feats"] for q in qs]).astype(np.float32)
    y = np.concatenate([perm_rng.permutation(q["label"]) if perm_rng is not None else q["label"] for q in qs]).astype(int)
    ds = lgb.Dataset(X, label=y, group=[len(q["label"]) for q in qs], feature_name=FEATS)
    return lgb.train(cfg.LGBM_PARAMS, ds, num_boost_round=cfg.LGBM_ROUNDS)


def best_single(qs):
    """The feature and sign with the largest mean ROC-AUC over the training windows.

    Returns (name, sign, mean AUC of the raw feature): sign -1 when low values
    point to the pair (AUC below 0.5); the AUC furthest from 0.5 wins."""
    # Start from no feature at chance level (AUC 0.5)
    best = (None, 1, 0.5)
    for k, name in enumerate(FEATS):
        aucs = []
        for q in qs:
            v, y = q["feats"][:, k], q["label"]
            ok = np.isfinite(v)                             # a candidate with no value is left out
            if ok.sum() < 2 or np.ptp(v[ok]) == 0 or len(np.unique(y[ok])) < 2:
                continue
            aucs.append(roc_auc_score(y[ok], v[ok]))
        if aucs:
            m = float(np.mean(aucs))
            if abs(m - 0.5) > abs(best[2] - 0.5):
                best = (name, 1 if m > 0.5 else -1, m)
    return best


class DualGNN(nn.Module):
    """exp18's GNN "+feat" (its layers), with this experiment's predictors."""
    def __init__(self, arch):
        """arch: "gcn", "sage" or "gat"; sizes from GNN_PARAMS, 3 node features in."""
        super().__init__()
        h, self.arch = P["hidden"], arch
        dims = [3] + [h] * P["layers"]
        self.layers = nn.ModuleList([EXP18.EdgeGAT(dims[i], h, P["heads"]) if arch == "gat"
                                     else EXP18.Relational(arch, dims[i], h) for i in range(P["layers"])])
        self.drop = nn.Dropout(P["dropout"])
        self.head = nn.Sequential(nn.Linear(2 * h + len(FEATS), h), nn.ReLU(), nn.Dropout(P["dropout"]), nn.Linear(h, 1))

    # Message passing over the assets, then each candidate scored from the embeddings of
    # its K assets (sum and max) and its own features
    def forward(self, b):
        """b: a batch from collate(); returns the scores (windows, candidates)."""
        H = b["nodes"]
        for layer in self.layers:
            H = self.drop(F.elu(layer(H, b)) if self.arch == "gat" else F.relu(layer(H, b)))
        B = H.shape[0]
        # Embeddings of each candidate's assets: (windows, candidates, K, hidden)
        Z = H[torch.arange(B)[:, None, None], b["cand"]]
        R = torch.cat([Z.sum(2), Z.max(2).values, b["feat"]], dim=-1)
        return self.head(R).squeeze(-1)


def gnn_tensors(train_q, qs):
    """exp18.standardise with the training windows' statistics.

    Node, edge and candidate features of every query in qs are standardised
    with the means and stds of train_q only (no test window enters them); the
    torch tensors t_* are stored in each query in place."""
    # Edge statistics over the off-diagonal entries only
    off = ~np.eye(cfg.N_ASSETS, dtype=bool)
    nodes = np.concatenate([q["nodes"] for q in train_q])
    n_mu, n_sd = nodes.mean(0), nodes.std(0)
    sig = np.concatenate([q["signed"][off] for q in train_q])
    e_mu, e_sd = sig.mean(0), sig.std(0)
    fe = np.concatenate([q["feats"] for q in train_q])
    f_mu, f_sd = np.nanmean(fe, 0), np.nanstd(fe, 0)
    # All-NaN mean -> 0, zero or NaN std -> 1; missing values become 0 once standardised
    f_mu, f_sd = np.nan_to_num(f_mu), np.where(np.isfinite(f_sd) & (f_sd > 0), f_sd, 1.0)
    eye = np.eye(cfg.N_ASSETS)
    # Per window: edge weights |corr|, |pcorr|, sigmoid of cointegration; no self-loops
    for q in qs:
        c = q["signed"]
        W = np.stack([np.abs(c[..., 0]), np.abs(c[..., 1]),
                      1 / (1 + np.exp(-(c[..., 2] - EXP18.COINT_CENTER) / cfg.GNN_COINT_SCALE))])
        W[:, eye.astype(bool)] = 0.0
        # GCN: symmetric normalisation with self-loops; SAGE: row-normalised weights
        Wl = W + eye
        d = 1 / np.sqrt(Wl.sum(-1))
        rs = W.sum(-1, keepdims=True)
        Eg = (c - e_mu) / e_sd
        Eg[eye.astype(bool)] = 0.0
        q.update(t_nodes=torch.tensor((q["nodes"] - n_mu) / n_sd, dtype=torch.float32),
                 t_gcn=torch.tensor(d[:, :, None] * Wl * d[:, None, :], dtype=torch.float32),
                 t_sage=torch.tensor(np.divide(W, rs, out=np.zeros_like(W), where=rs > 0), dtype=torch.float32),
                 t_edge=torch.tensor(Eg, dtype=torch.float32), t_cand=torch.tensor(q["cand"], dtype=torch.long),
                 t_feat=torch.tensor(np.nan_to_num((q["feats"] - f_mu) / f_sd), dtype=torch.float32))


# Stack the windows' tensors into one batch; pos marks the candidates that hold the pair
def collate(qs, labels):
    """Batch dict: nodes, gcn, sage, edge, cand, feat, pos, each stacked over the windows."""
    return dict(nodes=torch.stack([q["t_nodes"] for q in qs]), gcn=torch.stack([q["t_gcn"] for q in qs]),
                sage=torch.stack([q["t_sage"] for q in qs]), edge=torch.stack([q["t_edge"] for q in qs]),
                cand=torch.stack([q["t_cand"] for q in qs]), feat=torch.stack([q["t_feat"] for q in qs]),
                pos=torch.stack([torch.tensor(lab, dtype=torch.bool) for lab in labels]))


def loss_fn(out, b):
    """-log of the softmax mass on the positive candidates (exp18's loss with
    several positives)."""
    logp = torch.log_softmax(out, dim=1)
    return -torch.logsumexp(logp.masked_fill(~b["pos"], float("-inf")), dim=1).mean()


# Train one GNN (Adam, early stopping on the validation loss), returned at its best epoch
def fit_gnn(arch, fit_q, val_q, labels, seed, max_epochs=None):
    """Fit on fit_q, stop on val_q; labels maps window -> 0/1 per candidate.

    seed fixes both the torch initialisation and the order of the batches.
    Returns (model in eval mode, dict best_epoch, val_loss, stop_epoch)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DualGNN(arch)
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    vb = collate(val_q, [labels[q["window"]] for q in val_q])
    best, state, wait, log = np.inf, None, 0, {}
    for epoch in range(1, (max_epochs or P["max_epochs"]) + 1):
        model.train()
        order = rng.permutation(len(fit_q))
        for k in range(0, len(order), P["batch"]):
            qs = [fit_q[i] for i in order[k:k + P["batch"]]]
            b = collate(qs, [labels[q["window"]] for q in qs])
            loss = loss_fn(model(b), b)
            opt.zero_grad()
            loss.backward()
            opt.step()
        # Keep the best weights on validation; stop after `patience` epochs with no gain
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model(vb), vb))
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


# Test-window scores of one architecture, mean over the seeds; the last DUAL_VAL_WINDOWS
# training windows are held out for early stopping
def gnn_scores(arch, train_q, test_q, labels, seeds, max_epochs=None):
    """Returns (dict test window -> scores of its candidates, the fit logs of the seeds)."""
    if len(train_q) > cfg.DUAL_VAL_WINDOWS:
        fit_q, val_q = train_q[:-cfg.DUAL_VAL_WINDOWS], train_q[-cfg.DUAL_VAL_WINDOWS:]
    else:                                                    # --trial: too few windows to hold some out
        fit_q = val_q = train_q
    sc, logs = {q["window"]: np.zeros(len(q["label"])) for q in test_q}, []
    for sd in seeds:
        model, lg = fit_gnn(arch, fit_q, val_q, labels, sd, max_epochs)
        logs.append(lg)
        with torch.no_grad():
            for q in test_q:
                sc[q["window"]] += model(collate([q], [q["label"]]))[0].numpy() / len(seeds)
    return sc, logs


def ranking(score, label):
    """First candidate holds the pair; rank of the first candidate that does;
    precision in the first 10."""
    # Highest score first, NaN scores last, ties kept in candidate order
    order = np.argsort(-np.where(np.isfinite(score), score, -np.inf), kind="stable")
    lab = label[order]
    return dict(top1=bool(lab[0]), first_rank=int(np.argmax(lab) + 1) if lab.any() else np.nan, p_at_10=float(lab[:10].mean()))


# The whole experiment; trial=True runs two windows with 2-epoch GNNs and writes nothing
def main(trial=False):
    """Data checks, assignment, (a)-(c); write results/exp28_dual_class.csv and the dual_* macros."""
    t0 = time.perf_counter()
    torch.set_num_threads(8)
    numbers = Numbers()
    px = load_prices()
    print("=================== data", flush=True)
    logadj, checks = data_checks(px, numbers)
    # exp01's windows and the pair assignment, which must equal the preregistered table
    t1 = time.perf_counter()
    wins = exp01_windows(px)
    rows = assign(wins, logadj, px)
    ok = check_prereg(rows)
    print(f"\nexp01's windows replayed ({time.perf_counter() - t1:.0f} s); assignment equal to the preregistered table: {ok}")
    assert ok
    for r in rows:
        print(f"  {r['order']:2d} window {r['window']:2d} {r['start']} {r['split']:<5} {r['pair']:<4} replaces "
              f"{r['removed']}{(' (first ' + r['swapped'] + ')') if r['swapped'] else ''}")
    if trial:
        rows = [rows[0], rows[-1]]
    # Seeds: candidates, GNN seeds, permutations (child 0 of DUAL_SEED went to assign)
    s_cand, s_gnn, s_perm = np.random.SeedSequence(cfg.DUAL_SEED).spawn(4)[1:]
    rng_c = np.random.default_rng(s_cand)
    t1 = time.perf_counter()
    recs, sels, qs = [], [], []
    # Per window: recovery (a), the baskets of (b) and the candidate query of (c)
    for r in rows:
        t_w = time.perf_counter()
        rec, out, q = analyse_window(px, logadj, r, rng_c)
        recs.append(rec)
        sels += [dict(window=r["window"], order=r["order"], split=r["split"], pair=r["pair"], selector=k, **v)
                 for k, v in out.items()]
        qs.append(q)
        print(f"  window {r['order']:2d} ({r['pair']}): {time.perf_counter() - t_w:.0f} s", flush=True)
    W = pd.DataFrame(recs)
    t_win = time.perf_counter() - t1
    print(f"windows: {t_win / 60:.1f} min", flush=True)
    # (c) fit the surrogates on the training windows, score the test windows' candidates
    train_q, test_q = [q for q in qs if q["split"] == "train"], [q for q in qs if q["split"] == "test"]
    labels = {q["window"]: q["label"] for q in qs}
    # GNN_PARAMS["seeds"] integer seeds from the GNN child; every architecture uses the same ones
    seeds = [int(x) for x in s_gnn.generate_state(P["seeds"])]
    t1 = time.perf_counter()
    scores = {}
    lg = fit_lgbm(train_q)
    scores["lgbm"] = {q["window"]: lg.predict(q["feats"].astype(np.float32)) for q in test_q}
    gain = pd.Series(lg.feature_importance("gain"), index=FEATS)
    name, sign, auc = best_single(train_q)
    scores["single"] = {q["window"]: sign * q["feats"][:, FEATS.index(name)] for q in test_q}
    # Classical scorers on the same candidates: lowest nu or lowest variance ranks first
    scores["nu"] = {q["window"]: -q["nu"] for q in test_q}
    scores["min_var"] = {q["window"]: -q["lam"] for q in test_q}
    gnn_logs = {}
    gnn_tensors(train_q, qs)
    for arch in ARCHS:
        scores[arch], gnn_logs[arch] = gnn_scores(arch, train_q, test_q, labels, seeds, 2 if trial else None)
        print(f"  {arch}: stop epochs {[l['stop_epoch'] for l in gnn_logs[arch]]}, best {[l['best_epoch'] for l in gnn_logs[arch]]} "
              f"({time.perf_counter() - t1:.0f} s)", flush=True)
    # Permutation test: LightGBM, GCN refit on labels shuffled within each training window
    rng_p = np.random.default_rng(s_perm)
    # Only the training windows are shuffled; the test windows keep their true labels
    perm_labels = {**labels, **{q["window"]: rng_p.permutation(q["label"]) for q in train_q}}
    lgp = fit_lgbm([dict(q, label=perm_labels[q["window"]]) for q in train_q])
    scores["lgbm_perm"] = {q["window"]: lgp.predict(q["feats"].astype(np.float32)) for q in test_q}
    scores["gcn_perm"], gnn_logs["gcn_perm"] = gnn_scores("gcn", train_q, test_q, perm_labels, seeds, 2 if trial else None)
    print(f"surrogates: {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
    # Trial: extrapolate the full run time from the two windows, then stop
    if trial:
        t_s = time.perf_counter() - t1
        print(f"\ntrial: windows {t_win:.0f} s for 2, surrogates {t_s:.0f} s with 2-epoch GNNs on 1 training window; "
              f"estimate: 40 windows {40 / 2 * t_win / 60:.0f} min, surrogates on 20 training windows with early "
              f"stopping (about 20 epochs) at most {t_s * 20 * 10 / 60:.0f} min")
        return
    # Ranking measures of every scorer on every test window
    M = []
    for q in test_q:
        for sc in SCORERS:
            M.append(dict(window=q["window"], scorer=sc, **ranking(scores[sc][q["window"]], q["label"].astype(bool))))
    M = pd.DataFrame(M)
    # the first candidate of the surrogates, out of sample (test windows)
    for q in test_q:
        r = next(x for x in rows if x["window"] == q["window"])
        for sc in ("lgbm", *ARCHS):
            k = int(np.argmax(scores[sc][q["window"]]))
            sup, w = q["cand"][k], q["Wc"][k]
            sels.append(dict(window=q["window"], order=r["order"], split="test", pair=r["pair"], selector=sc,
                             **describe(q["S_in"], q["S_out"], sup, w), **trade(q["S_in"], q["S_out"], sup, w),
                             assets=" ".join(r["cols"][j] for j in sup), has=bool(q["label"][k])))
    Sx = pd.DataFrame(sels)
    # Print the report, then one CSV with every part and the LaTeX macros
    report(W, Sx, M, gain, (name, sign, auc), gnn_logs, numbers)
    out = pd.concat([checks, W.assign(part="windows"), Sx.assign(part="selection"), M.assign(part="ranking")],
                    ignore_index=True)
    out.to_csv(cfg.RESULTS / "exp28_dual_class.csv", index=False)
    numbers.write()
    print("\nnumbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


# Print the tables of (a), (b) and (c) and store their numbers as LaTeX macros
def report(W, Sx, M, gain, single, gnn_logs, numbers):
    """W: recovery rows of (a); Sx: baskets of (b); M: ranking rows of (c); gain: LightGBM
    gain per feature; single: best_single's (name, sign, AUC); gnn_logs: fit logs per architecture."""
    print(f"\n(a) recovery over all {len(SUBSETS):,} supports: share of windows whose chosen support holds the pair "
          f"(chance 2.30%), median rank of the best support holding it; reference = minimum nu among the supports "
          f"holding the most cointegrated pair of the universe")
    print(f"  {'windows':<12}{'n':>3}{'nu min':>8}{'min var':>9}{'reference':>10}{'most coint = pair':>19}"
          f"{'rank nu':>9}{'rank var':>9}{'spread hl in':>13}")
    for lab, g in (("train", W[W.split == "train"]), ("test", W[W.split == "test"]), ("all", W),
                   ("hl in < 3 d", W[W.spread_hl_is < 3]), ("hl in >= 3 d", W[W.spread_hl_is >= 3])):
        print(f"  {lab:<12}{len(g):>3}{100 * g.nu_has.mean():7.0f}%{100 * g.var_has.mean():8.0f}%{100 * g.ref_has.mean():9.0f}%"
              f"{100 * g.most_coint_is_pair.mean():18.0f}%{g.rank_nu.median():9.0f}{g.rank_var.median():9.0f}"
              f"{g.spread_hl_is.median():13.1f}")
        key = "dual_a_" + {"train": "train", "test": "test", "all": "all", "hl in < 3 d": "fast", "hl in >= 3 d": "slow"}[lab]
        (numbers.set(f"{key}_windows", len(g), 0).set(f"{key}_nu", 100 * g.nu_has.mean(), 0)
         .set(f"{key}_var", 100 * g.var_has.mean(), 0).set(f"{key}_ref", 100 * g.ref_has.mean(), 0)
         .set(f"{key}_coint", 100 * g.most_coint_is_pair.mean(), 0).set(f"{key}_rank_nu", g.rank_nu.median(), 0)
         .set(f"{key}_rank_var", g.rank_var.median(), 0))
    print("  per pair (windows): nu min holds it / min var holds it / in-sample half-life of the spread (median)")
    for pair, g in W.groupby("pair", sort=False):
        print(f"    {pair:<5}{len(g)} windows: {int(g.nu_has.sum())} / {int(g.var_has.sum())} / {g.spread_hl_is.median():.1f} d"
              f"; rank nu {g.rank_nu.median():.0f}, rank var {g.rank_var.median():.0f}")
    print(f"\n(b) persistence out of sample (medians over windows); 'below random' = share of windows with phi2 out of "
          f"sample below the median of the random candidates; trading with the frozen rule and exp03's costs, totals "
          f"over the windows in % of capital")
    print(f"  {'basket':<11}{'windows':>8}{'phi2 in':>8}{'phi2 out':>9}{'hl in':>7}{'hl out':>7}{'below random':>13}"
          f"{'net %':>8}{'gross %':>8}{'costs %':>8}")
    # Each basket's OOS phi2 against the random candidates' median, window by window
    rnd = Sx[Sx.selector == "random"].set_index("window").phi2_oos
    for sel in ("spread", "nu_min", "min_var", "reference", "lgbm", *ARCHS, "random"):
        g = Sx[Sx.selector == sel]
        below = float((g.set_index("window").phi2_oos < rnd.reindex(g.window)).mean()) if sel != "random" else np.nan
        tr = "" if sel == "spread" else (f"{100 * g.net.sum() / cfg.CAPITAL:+8.1f}"
                                         f"{100 * g.gross.sum() / cfg.CAPITAL:+8.1f}{100 * g.costs.sum() / cfg.CAPITAL:8.1f}")
        print(f"  {sel:<11}{len(g):>8}{g.phi2_is.median():8.3f}{g.phi2_oos.median():9.3f}{g.hl_is.median():7.1f}"
              f"{g.hl_oos.median():7.1f}{('' if np.isnan(below) else f'{100 * below:12.0f}%'):>13}{tr}")
        key = f"dual_b_{sel.replace('_', '')}"
        numbers.set(f"{key}_phi_oos", g.phi2_oos.median(), 3).set(f"{key}_hl_oos", g.hl_oos.median(), 1)
        if not np.isnan(below):
            numbers.set(f"{key}_below", 100 * below, 0)
        if sel != "spread":
            numbers.set(f"{key}_net", 100 * g.net.sum() / cfg.CAPITAL, 1)
    print("  (spread = log P_A - log P_B; lgbm and the GNNs only on the 20 test windows)")
    print(f"\n(c) surrogate, test windows 21-40 (pairs never seen in training); {cfg.DUAL_CANDIDATES:,} random candidates "
          f"per window, about 2.3% hold the pair; first = share of windows whose first candidate holds it; rank = median "
          f"rank of the first candidate that holds it; p@10 = precision in the first 10 (mean); p = Wilcoxon per window "
          f"on that rank against minimum variance")
    print(f"  {'scorer':<11}{'first':>7}{'rank':>7}{'p@10':>7}{'p vs min var':>14}")
    # Paired Wilcoxon on the first-hit rank: each scorer against minimum variance
    mv = M[M.scorer == "min_var"].set_index("window").first_rank
    for sc in SCORERS:
        g = M[M.scorer == sc].set_index("window")
        d = (g.first_rank - mv).dropna()
        p = wilcoxon(d).pvalue if sc != "min_var" and (d != 0).any() else np.nan
        print(f"  {sc:<11}{100 * g.top1.mean():6.0f}%{g.first_rank.median():7.0f}{100 * g.p_at_10.mean():6.0f}%"
              f"{('' if np.isnan(p) else f'{p:14.4f}')}")
        key = f"dual_c_{sc.replace('_', '')}"
        (numbers.set(f"{key}_first", 100 * g.top1.mean(), 0).set(f"{key}_rank", g.first_rank.median(), 0)
         .set(f"{key}_pten", 100 * g.p_at_10.mean(), 0))
        if not np.isnan(p):
            numbers.set(f"{key}_vs_minvar_p", p_value(p))
    name, sign, auc = single
    print(f"  best single feature on the training windows: {name} (sign {sign:+d}, mean ROC-AUC {auc:.3f})")
    print("  LightGBM gain, top 5: " + ", ".join(f"{k} {100 * v / gain.sum():.1f}%" for k, v in gain.sort_values(ascending=False).head(5).items()))
    for arch, logs in gnn_logs.items():
        print(f"  {arch}: stop epochs {[l['stop_epoch'] for l in logs]}, best epochs {[l['best_epoch'] for l in logs]}, "
              f"validation loss {np.mean([l['val_loss'] for l in logs]):.3f}")
    numbers.set("dual_single_name", name.replace("_", r"\_")).set("dual_single_auc", auc, 3)
    print(f"  permutation (labels shuffled inside each training window): see lgbm_perm and gcn_perm above; chance = "
          f"first {100 * 0.023:.1f}%, p@10 2.3%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch the Yahoo CSVs with yfinance, then stop")
    ap.add_argument("--trial", action="store_true", help="two windows, 2-epoch GNNs, write nothing")
    a = ap.parse_args()
    download() if a.download else main(a.trial)
