# Lancio: python build_XY.py [--all] [--out CARTELLA]; senza --all due query di esempio (spx1 passo 1, SX6E_last passo 2) in out/, con --all le 410 query di exp08 in out_all/ (.csv.gz).
# Richiede numpy, pandas, scipy, statsmodels, openpyxl; legge l'Excel accanto allo script (o ../data/), verifica con ../results/exp08_dataset.parquet (pyarrow) se presente.
import argparse
import gzip
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import linalg
from scipy.stats import rankdata
from statsmodels.tsa.adfvalues import mackinnoncrit

# parametri (config.py)
HERE = Path(__file__).resolve().parent
XLSX_NAME = "bloomberg_prices.xlsx"
XLSX = HERE / XLSX_NAME if (HERE / XLSX_NAME).exists() else HERE.parent / "data" / XLSX_NAME
PARQUET = HERE.parent / "results" / "exp08_dataset.parquet"
SEED = 73
WF_SEED = SEED + 4
DATASET_SEED = SEED + 8
SPX_SHEET = "SPX_last"
SECTOR_SHEETS = ("SX6E_last", "SX7E_last", "SX8E_last", "SXEE_last", "SXNE_last")
WF_UNIVERSES = 5
N_ASSETS = 30
K = 5
T_IN = 250
T_OUT = 125
STALE_RUN = 10
DATASET_MAX_ALL = 6000
DATASET_RANDOM = 5000
DATASET_TOP = 500
Z_LOOKBACK = 20
Z_ENTRY = 2.0
Z_EXIT = 0.0
Z_STOP = 4.0
EXEC_DELAY = 1
CAPITAL = 10_000.0
COST_BPS = 5.0
COST_FIXED_LEG = 1.0
GNN_COINT_SCALE = 1.0
DAYS_PER_YEAR = 252
DEFAULT_QUERIES = (("spx1", 1), ("SX6E_last", 2))
FEATURES = (
    "nu", "phi2_is", "half_life_is", "df_t", "vr5", "vr20", "basket_vol",
    "w_conc", "net_exposure", "cond_gamma",
    "corr_mean", "corr_min", "corr_max", "pcorr_mean", "pcorr_min", "pcorr_max",
    "coint_mean", "coint_min", "coint_max",
    "node_vol_mean", "node_vol_std", "node_beta_mean", "node_beta_std",
    "node_avg_corr_mean", "node_avg_corr_std",
    "prev_nu", "prev_oos_phi2",
)
LABELS = ("oos_phi2", "oos_half_life", "oos_net_return", "oos_sharpe")
GRADES = ("rel_phi", "rel_sharpe")
IDS = ["query", "family", "universe", "step", "decision_date", "origin", "assets",
       *(f"ticker{k}" for k in range(1, K + 1))]


# a. prezzi: file Excel, serie complete, regola dei prezzi fermi, log-prezzi
def read_sheets(path, sheets):
    raw = pd.read_excel(path, sheet_name=list(sheets), header=3)
    out = {}
    for name, df in raw.items():
        df = df.rename(columns={df.columns[0]: "date"})
        df["date"] = pd.to_datetime(df["date"])
        out[name] = df.set_index("date").apply(pd.to_numeric, errors="coerce")
    return out


def flat_runs(px):
    z = (np.diff(px.values, axis=0) == 0)
    rows = []
    for j in range(z.shape[1]):
        edges = np.diff(np.concatenate([[0], z[:, j].astype(int), [0]]))
        a, b = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        if len(a) == 0:
            rows.append(0)
            continue
        k = int(np.argmax(b - a))
        rows.append(int(b[k] - a[k]))
    return pd.Series(rows, index=px.columns)


def complete_prices(px):
    px = px.dropna(axis=1)
    px = px.loc[:, flat_runs(px) < STALE_RUN]
    return px.loc[:, (px > 0).all(axis=0)]


# b. universi (S&P 500 di exp04, fogli settoriali) e passi del walk-forward
def universes(panel):
    spx = complete_prices(panel[SPX_SHEET])
    rng = np.random.default_rng(WF_SEED)
    out = [("spx", f"spx{u}", spx[rng.choice(spx.columns, N_ASSETS, replace=False)])
           for u in range(1, WF_UNIVERSES + 1)]
    out += [("sector", sheet, complete_prices(panel[sheet])) for sheet in SECTOR_SHEETS if sheet in panel]
    return out


def steps(n_days):
    return list(range(T_IN, n_days - T_OUT + 1, T_OUT))


# c. candidati per query
def candidates(nu_all, rng):
    valid = np.flatnonzero(np.isfinite(nu_all))
    if len(nu_all) <= DATASET_MAX_ALL:
        return valid, np.full(len(valid), "all")
    rand = rng.choice(valid, DATASET_RANDOM, replace=False)
    top = valid[np.argsort(nu_all[valid], kind="stable")[:DATASET_TOP]]
    cand = np.union1d(rand, top)
    in_r, in_t = np.isin(cand, rand), np.isin(cand, top)
    return cand, np.where(in_r & in_t, "random+top", np.where(in_r, "random", "top"))


# d. pesi di Box-Tiao e nu
def fit_var1(S):
    X, Y = S[:-1], S[1:]
    X = np.column_stack([np.ones(len(X)), X])
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    return B[1:].T


def covariance(S):
    return np.cov(S.T)


def predictability_matrix(A, G):
    M = A @ G @ A.T
    return (M + M.T) / 2


def _blocks(M, supports):
    S = np.asarray(supports)
    return M[S[:, :, None], S[:, None, :]]


def support_nu(A, G, supports):
    Mss = _blocks(predictability_matrix(A, G), supports)
    Gss = _blocks(G, supports)
    Gss = (Gss + Gss.transpose(0, 2, 1)) / 2
    ev = np.linalg.eigvalsh(Gss)
    ok = ev[:, 0] > 1e-14 * np.abs(ev[:, -1])
    Gss[~ok] = np.eye(Gss.shape[1])
    Li = np.linalg.inv(np.linalg.cholesky(Gss))
    C = Li @ Mss @ Li.transpose(0, 2, 1)
    vals, vecs = np.linalg.eigh((C + C.transpose(0, 2, 1)) / 2)
    W = (Li.transpose(0, 2, 1) @ vecs[:, :, :1])[:, :, 0]
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    nu = vals[:, 0].copy()
    nu[~ok], W[~ok] = np.nan, np.nan
    return nu, W


def basket(X, supports, W):
    return np.einsum("tmk,mk->mt", np.asarray(X)[:, supports], W)


# e. le 27 feature (X)
def phi2_rows(B):
    p = B - B.mean(axis=1, keepdims=True)
    a, b = p[:, :-1], p[:, 1:]
    den = (a * a).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, ((a * b).sum(axis=1) / den) ** 2, np.nan)


def half_life_rows(p2):
    phi = np.sqrt(np.clip(p2, 1e-12, 1 - 1e-12))
    return np.log(2) / np.abs(np.log(phi))


def df_tstat(B):
    db = np.diff(B, axis=1)
    y, x0, x1 = db[:, 1:], B[:, 1:-1], db[:, :-1]
    y, x0, x1 = (v - v.mean(axis=1, keepdims=True) for v in (y, x0, x1))
    s00, s01, s11 = (x0 * x0).sum(1), (x0 * x1).sum(1), (x1 * x1).sum(1)
    s0y, s1y = (x0 * y).sum(1), (x1 * y).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        det = s00 * s11 - s01 ** 2
        g = (s11 * s0y - s01 * s1y) / det
        d = (s00 * s1y - s01 * s0y) / det
        rss = ((y - g[:, None] * x0 - d[:, None] * x1) ** 2).sum(1)
        return g / np.sqrt(rss / (y.shape[1] - 3) * s11 / det)


def variance_ratio(B, q):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (B[:, q:] - B[:, :-q]).var(axis=1, ddof=1) / (q * np.diff(B, axis=1).var(axis=1, ddof=1))


def returns(S):
    return np.diff(np.asarray(S, float), axis=0)


def node_features(S):
    R = returns(S)
    m = R.mean(axis=1)
    Rc, mc = R - R.mean(axis=0), m - m.mean()
    C = np.corrcoef(R.T)
    n = C.shape[0]
    return {
        "vol": R.std(axis=0, ddof=1) * np.sqrt(DAYS_PER_YEAR),
        "beta": (Rc.T @ mc) / (mc @ mc),
        "avg_corr": (C.sum(axis=1) - 1) / (n - 1),
    }


def eg_tstats(S):
    Y = np.asarray(S, float)
    Yc = Y - Y.mean(axis=0)
    C = Yc.T @ Yc
    b = C / np.diag(C)[None, :]
    e = Yc.T[:, None, :] - b[:, :, None] * Yc.T[None, :, :]
    de = np.diff(e, axis=-1)
    y, x0, x1 = de[..., 1:], e[..., 1:-1], de[..., :-1]
    s00, s01, s11 = (x0 * x0).sum(-1), (x0 * x1).sum(-1), (x1 * x1).sum(-1)
    s0y, s1y = (x0 * y).sum(-1), (x1 * y).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        det = s00 * s11 - s01 ** 2
        g = (s11 * s0y - s01 * s1y) / det
        d = (s00 * s1y - s01 * s0y) / det
        rss = ((y - g[..., None] * x0 - d[..., None] * x1) ** 2).sum(-1)
        s2 = rss / (y.shape[-1] - 2)
        t = g / np.sqrt(s2 * s11 / det)
    np.fill_diagonal(t, np.nan)
    return t


def ledoit_wolf_precision(R):
    X = R - R.mean(0)
    n_samples, n_features = X.shape
    X2 = X ** 2
    emp_cov_trace = np.sum(X2, axis=0) / n_samples
    mu = np.sum(emp_cov_trace) / n_features
    delta_ = np.sum(np.dot(X.T, X) ** 2) / n_samples ** 2
    beta_ = np.sum(np.dot(X2.T, X2))
    beta = 1.0 / (n_features * n_samples) * (beta_ / n_samples - delta_)
    delta = (delta_ - 2.0 * mu * emp_cov_trace.sum() + n_features * mu ** 2) / n_features
    beta = min(beta, delta)
    shrinkage = 0 if beta == 0 else beta / delta
    emp_cov = np.dot(X.T, X) / n_samples
    mu = np.sum(np.trace(emp_cov)) / n_features
    shrunk_cov = (1.0 - shrinkage) * emp_cov
    shrunk_cov.flat[:: n_features + 1] += shrinkage * mu
    return linalg.pinvh(shrunk_cov, check_finite=False)


def edges(S):
    R = returns(S)
    corr = np.corrcoef(R.T)
    P = ledoit_wolf_precision(R)
    dP = np.sqrt(np.diag(P))
    pcorr = -P / np.outer(dP, dP)
    t = eg_tstats(S)
    coint = -np.fmin(t, t.T)
    out = {"corr": corr, "pcorr": pcorr, "coint": coint}
    for M in out.values():
        np.fill_diagonal(M, 0.0)
    return out


def candidate_features(X_past, supports):
    X_past = np.asarray(X_past, float)
    sup = np.asarray(supports)
    S = X_past[-T_IN:]
    A, G = fit_var1(S), covariance(S)
    nu, W = support_nu(A, G, sup)
    B = basket(S, sup, W)
    absw = np.abs(W)
    f = {"nu": nu, "phi2_is": phi2_rows(B)}
    f["half_life_is"] = half_life_rows(f["phi2_is"])
    f["df_t"] = df_tstat(B)
    f["vr5"], f["vr20"] = variance_ratio(B, 5), variance_ratio(B, 20)
    f["basket_vol"] = np.diff(B, axis=1).std(axis=1, ddof=1)
    f["w_conc"] = absw.max(axis=1) / absw.sum(axis=1)
    f["net_exposure"] = np.abs(W.sum(axis=1)) / absw.sum(axis=1)
    f["cond_gamma"] = np.linalg.cond(_blocks(G, sup))
    E, F = edges(S), node_features(S)
    i, j = np.triu_indices(sup.shape[1], k=1)
    for k in ("corr", "pcorr", "coint"):
        P = E[k][sup[:, i], sup[:, j]]
        f[f"{k}_mean"], f[f"{k}_min"], f[f"{k}_max"] = P.mean(1), P.min(1), P.max(1)
    for k in ("vol", "beta", "avg_corr"):
        V = F[k][sup]
        f[f"node_{k}_mean"], f[f"node_{k}_std"] = V.mean(1), V.std(1)
    if len(X_past) >= T_IN + T_OUT:
        S_prev, O_prev = X_past[-(T_IN + T_OUT):-T_OUT], X_past[-T_OUT:]
        f["prev_nu"], W_prev = support_nu(fit_var1(S_prev), covariance(S_prev), sup)
        f["prev_oos_phi2"] = phi2_rows(basket(O_prev, sup, W_prev))
    else:
        f["prev_nu"] = f["prev_oos_phi2"] = np.full(len(sup), np.nan)
    assert tuple(f) == FEATURES
    return f, W


# f. etichette (y) sui 125 giorni dopo e rilevanza in quintili dentro la query
def zscore(values, lookback):
    x = np.asarray(values, float)
    z = np.full(len(x), np.nan)
    if len(x) <= lookback:
        return z
    win = sliding_window_view(x[:-1], lookback)
    m, s = win.mean(axis=1), win.std(axis=1)
    ok = s > 1e-12 * np.maximum(1.0, np.abs(m))
    tail = z[lookback:]
    tail[ok] = (x[lookback:][ok] - m[ok]) / s[ok]
    return z


def _signal_states(z, z_entry, z_exit, z_stop):
    state, blocked = 0, 0
    out = np.zeros(len(z), int)
    stop = np.zeros(len(z), bool)
    for t, zt in enumerate(z.tolist()):
        if zt != zt:
            out[t] = state
            continue
        if blocked and abs(zt) < z_entry:
            blocked = 0
        if state == 0:
            if -z_stop <= zt < -z_entry and blocked != 1:
                state = 1
            elif z_entry < zt <= z_stop and blocked != -1:
                state = -1
        elif state == 1:
            if zt >= -z_exit:
                state = 0
            elif zt < -z_stop:
                state, blocked, stop[t] = 0, 1, True
        else:
            if zt <= z_exit:
                state = 0
            elif zt > z_stop:
                state, blocked, stop[t] = 0, -1, True
        out[t] = state
    return out, stop


def run(S_in, S_out, idx, weights):
    L, D = Z_LOOKBACK, EXEC_DELAY
    S_in, S_out = np.asarray(S_in, float), np.asarray(S_out, float)
    idx = list(idx)
    w = np.asarray(weights, float)
    n = len(S_out)
    block = np.vstack([S_in[-L:], S_out])[:, idx]
    z = zscore(block @ w, L)[L:]
    P = np.exp(block[L:])
    signal, _ = _signal_states(z, Z_ENTRY, Z_EXIT, Z_STOP)
    held = np.zeros(n, int)
    if D < n:
        held[D:] = signal[:n - D]
    if n:
        held[-1] = 0
    unit = CAPITAL * w / np.abs(w).sum()
    rate, fixed = COST_BPS / 1e4, COST_FIXED_LEG
    legs = np.count_nonzero(w)
    daily = np.zeros(n)
    cost_t = np.zeros(n)
    shares = np.zeros(len(w))
    gross, prev, entry = 0.0, 0, 0
    for t in range(n):
        if t > 0:
            daily[t] = shares @ (P[t] - P[t - 1])
        if held[t] == prev:
            continue
        if prev != 0:
            gross += shares @ (P[t] - P[entry])
            cost_t[t] += rate * np.abs(shares * P[t]).sum() + legs * fixed
            shares = np.zeros(len(w))
        if held[t] != 0:
            shares = held[t] * unit / P[t]
            cost_t[t] += rate * np.abs(shares * P[t]).sum() + legs * fixed
            entry = t
        prev = held[t]
    costs = float(cost_t.sum())
    return daily - cost_t, float((gross - costs) / CAPITAL)


def sharpe(daily):
    sd = np.std(daily, ddof=1)
    return float(np.mean(daily) / sd * np.sqrt(DAYS_PER_YEAR)) if sd > 0 else np.nan


def quintiles(y):
    out = np.full(len(y), np.nan)
    ok = np.isfinite(y)
    r = rankdata(y[ok])
    out[ok] = np.minimum(((r - 1) * 5 / ok.sum()).astype(np.int32), 4)
    return out


def labels(S_in, S_out, sup, W):
    lab = {"oos_phi2": phi2_rows(basket(S_out, sup, W))}
    lab["oos_half_life"] = half_life_rows(lab["oos_phi2"])
    lab["oos_net_return"], lab["oos_sharpe"] = np.empty(len(sup)), np.empty(len(sup))
    for i in range(len(sup)):
        daily_net, lab["oos_net_return"][i] = run(S_in, S_out, sup[i], W[i])
        lab["oos_sharpe"][i] = sharpe(daily_net)
    lab["rel_phi"] = quintiles(-lab["oos_phi2"])
    lab["rel_sharpe"] = quintiles(lab["oos_sharpe"])
    y, ok = lab["oos_phi2"], np.isfinite(lab["oos_phi2"])
    lab["gnn_target"] = np.full(len(y), np.nan)
    lab["gnn_target"][ok] = -(y[ok] - y[ok].mean()) / y[ok].std()
    return lab


# g. input delle reti su grafo: nodi (titoli e loro feature) e archi (corr, pcorr, coint)
COINT_CENTER = -float(mackinnoncrit(N=2, regression="c", nobs=T_IN - 1)[1])


def graph_tables(qid, S_in, tickers):
    E, Fn = edges(S_in), node_features(S_in)
    n = len(tickers)
    nodes = pd.DataFrame({"query": qid, "node": np.arange(n), "ticker": tickers,
                          "vol": Fn["vol"], "beta": Fn["beta"], "avg_corr": Fn["avg_corr"]})
    c = np.nan_to_num(np.stack([E["corr"], E["pcorr"], E["coint"]], axis=-1))
    W = np.stack([np.abs(c[..., 0]), np.abs(c[..., 1]),
                  1 / (1 + np.exp(-(c[..., 2] - COINT_CENTER) / GNN_COINT_SCALE))])
    W[:, np.eye(n, dtype=bool)] = 0.0
    i, j = np.triu_indices(n, k=1)
    links = pd.DataFrame({"query": qid, "i": i, "j": j, "ticker_i": tickers[i], "ticker_j": tickers[j],
                          "corr": c[i, j, 0], "pcorr": c[i, j, 1], "coint": c[i, j, 2],
                          "w_corr": W[0, i, j], "w_pcorr": W[1, i, j], "w_coint": W[2, i, j]})
    return nodes, links


# query: candidati, X, y, grafo, prezzi che entrano
def build_query(family, name, px, s, t, subsets, rng):
    X, cols = np.log(px).values, np.array(px.columns)
    qid = f"{name}_s{s:02d}"
    S_in, S_out = X[t - T_IN:t], X[t:t + T_OUT]
    nu_all, _ = support_nu(fit_var1(S_in), covariance(S_in), subsets)
    cand, origin = candidates(nu_all, rng)
    sup = subsets[cand]
    f, W = candidate_features(X[:t], sup)
    lab = labels(S_in, S_out, sup, W)
    ids = pd.DataFrame({"query": qid, "family": family, "universe": name, "step": s,
                        "decision_date": str(px.index[t].date()), "origin": origin,
                        "assets": [" ".join(map(str, r)) for r in sup],
                        **{f"ticker{k + 1}": cols[sup[:, k]] for k in range(K)}})
    Xq = pd.concat([ids, pd.DataFrame(f)], axis=1)
    yq = pd.concat([ids, pd.DataFrame(lab)], axis=1)
    for g in GRADES:
        yq[g] = yq[g].astype("Int64")
    nodes, links = graph_tables(qid, S_in, cols)
    return Xq, yq, nodes, links


def price_rows(px, lo, hi):
    block = px.iloc[lo:hi]
    long = block.reset_index(names="date").melt(id_vars="date", var_name="ticker", value_name="price")
    long["asset"] = np.repeat(np.arange(px.shape[1]), len(block))
    long["date"] = long["date"].dt.date.astype(str)
    return long[["date", "asset", "ticker", "price"]]


# verifica con results/exp08_dataset.parquet
def verify_query(name, s, Xq, yq):
    ref = pd.read_parquet(PARQUET, filters=[("universe", "==", name), ("step", "==", s)])
    names = Xq[[f"ticker{k}" for k in range(1, K + 1)]].astype(str).agg(" | ".join, axis=1)
    same = (len(ref) == len(Xq) == len(yq) and (ref.assets.values == Xq.assets.values).all()
            and (ref.origin.values == Xq.origin.values).all() and (ref.names.values == names.values).all()
            and (ref.decision_date.values == Xq.decision_date.values).all())
    d = {}
    for group, cols, mine in (("feature", FEATURES, Xq), ("etichette", LABELS, yq)):
        a, b = mine[list(cols)].to_numpy(float), ref[list(cols)].to_numpy(float)
        nan_same = a.shape == b.shape and bool((np.isnan(a) == np.isnan(b)).all())
        d[group] = (float(np.nanmax(np.abs(a - b))) if nan_same else np.inf, nan_same)
    q_same = same and all(
        np.array_equal(quintiles(sign * ref[col].to_numpy()), yq[g].to_numpy(dtype=float, na_value=np.nan),
                       equal_nan=True)
        for g, col, sign in (("rel_phi", "oos_phi2", -1), ("rel_sharpe", "oos_sharpe", 1)))
    ok = same and q_same and all(v[0] <= 1e-10 and v[1] for v in d.values())
    print(f"    verifica {name} passo {s}: {len(ref)} righe nel parquet, stessi candidati {same}, "
          f"max |diff| feature {d['feature'][0]:.1e} (NaN uguali {d['feature'][1]}), "
          f"max |diff| etichette {d['etichette'][0]:.1e} (NaN uguali {d['etichette'][1]}), "
          f"quintili uguali {q_same} -> {'OK' if ok else 'NON COINCIDE'}", flush=True)
    return ok, d["feature"][0], d["etichette"][0]


def verify_csv(out, queries):
    rd = dict(float_precision="round_trip", keep_default_na=False, na_values=[""])
    Xc, yc = pd.read_csv(out / "X.csv", **rd), pd.read_csv(out / "y.csv", **rd)
    return [verify_query(name, s, Xc[Xc["query"] == f"{name}_s{s:02d}"].reset_index(drop=True),
                         yc[yc["query"] == f"{name}_s{s:02d}"].reset_index(drop=True)) for name, s in queries]


# esecuzione
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    t0 = time.perf_counter()
    out = args.out or HERE / ("out_all" if args.all else "out")
    out.mkdir(parents=True, exist_ok=True)
    ext = "csv.gz" if args.all else "csv"
    sheets = (SPX_SHEET, *SECTOR_SHEETS) if args.all else (SPX_SHEET, DEFAULT_QUERIES[1][0])
    panel = read_sheets(XLSX, sheets)
    print(f"Excel letto: {XLSX.name}, fogli {', '.join(sheets)} ({time.perf_counter() - t0:.0f} s)")
    files = {k: (gzip.open if args.all else open)(out / f"{k}.{ext}", "wt", newline="", encoding="utf-8")
             for k in ("prices_input", "X", "y", "graph_nodes", "graph_edges")}
    first = dict.fromkeys(files, True)

    def write(key, df):
        df.to_csv(files[key], header=first[key], index=False)
        first[key] = False

    check = PARQUET.exists()
    rng = np.random.default_rng(DATASET_SEED)
    skipped_draw, done, checks = False, [], []
    for family, name, px in universes(panel):
        subsets = np.array(list(combinations(range(px.shape[1]), K)))
        starts = steps(len(px))
        if args.all:
            p = price_rows(px, 0, len(px))
            p.insert(0, "universe", name)
            write("prices_input", p)
        for s, t in enumerate(starts, 1):
            if not args.all and (name, s) not in DEFAULT_QUERIES:
                skipped_draw |= len(subsets) > DATASET_MAX_ALL
                continue
            assert not (skipped_draw and len(subsets) > DATASET_MAX_ALL)
            t_q = time.perf_counter()
            Xq, yq, nodes, links = build_query(family, name, px, s, t, subsets, rng)
            if not args.all:
                lo = max(0, t - T_IN - T_OUT)
                p = price_rows(px, lo, t + T_OUT)
                p.insert(0, "part", np.where(p["date"] < str(px.index[t].date()), "before_t", "from_t"))
                p.insert(0, "query", Xq["query"].iloc[0])
                write("prices_input", p)
            for key, df in (("X", Xq), ("y", yq), ("graph_nodes", nodes), ("graph_edges", links)):
                write(key, df)
            done.append((name, s))
            print(f"  {name} passo {s} ({Xq.decision_date.iloc[0]}): {px.shape[1]} titoli, "
                  f"{len(subsets)} supporti, {len(Xq)} candidati, {time.perf_counter() - t_q:.1f} s", flush=True)
            if check and args.all:
                checks.append(verify_query(name, s, Xq, yq))
    for fh in files.values():
        fh.close()
    print(f"scritto in {out}")
    if check and not args.all:
        print(f"verifica con {PARQUET.name} (rilettura di X.csv e y.csv):")
        checks = verify_csv(out, done)
    if check:
        ok = all(c[0] for c in checks)
        print(f"ESITO VERIFICA: {'OK' if ok else 'NON COINCIDE'} su {len(checks)} query; "
              f"max |diff| feature {max(c[1] for c in checks):.1e}, etichette {max(c[2] for c in checks):.1e}")
    else:
        print(f"verifica saltata: {PARQUET} non trovato")
    print(f"tempo totale: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
