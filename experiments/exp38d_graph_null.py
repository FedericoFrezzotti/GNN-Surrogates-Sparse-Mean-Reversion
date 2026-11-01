"""exp38d: does exp38's GraphSAGE filter use its graph?

A post hoc diagnostic addendum to exp38, decided after the results of exp38, exp38b and exp38c; it does not change
exp38's preregistered outcomes. Preregistered in results/exp38d_preregistration.md. The trained GraphSAGE filter of
exp38 (final model, not retrained) is given a wrong graph and the guided search is run again with the same seeds: a
permutation importance of the graph (one input shuffled, everything else fixed). It is not a DeepSets baseline, which
would ask whether a network trained without the graph does as well; here the question is whether the network trained
with the graph uses it. It imports exp38 (experiments/exp38_guided_search.py) and src/guided_search.py and changes
neither.

    Part 0  the true graph: exp38's GraphSAGE and LightGBM filters at their chosen configurations on the test steps
            22-41, B = 1,000, both objectives, 5 seeds, exp38's random streams; the runs must equal exp38's
    Part 1  two wrong graphs for the same network, R draws each per window and objective:
              null A  the true graph rewired at random by double-edge swaps: every asset keeps its number of
                      neighbours (so the graph keeps its number of edges), the neighbours are random
              null B  the true graph (same k) of another test date, drawn among the other 19
            nodes, node features, move features and the network's weights unchanged; the edge weights are the current
            window's |correlation| of the pair each edge joins
    Part 2  true graph against each null: regret at B = 1,000 (mean over seeds, and over the draws for a null, per
            window), paired Wilcoxon on the 20 windows, Holm on the 4 comparisons (2 nulls x 2 objectives); the
            nulls against LightGBM (descriptive); the dispersion over the draws

Stages (outputs cached in results/exp38d_cache/<tag>):
    --trial      times on training steps 17-18 (1 seed, 2 draws), the estimate of the run; tag trial
    --run        Parts 0 and 1 [--tag repro --first 5: the second run]
    --compare    the runs of the tag repro (steps 22-26) against the same rows of main, byte for byte (md5)
    --report     Part 2, the readings, the predictions, exp38d_graph_null.csv, macros (prefix Graphnull)
"""
import sys, pathlib, time, argparse, os, pickle, hashlib, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    # As in exp38: on this machine torch fails to load once numpy's MKL has run, so the main process imports it first
    import torch  # noqa: F401

import numpy as np
import pandas as pd

import config as cfg
from src import guided_search as gs
from src.data_io import load_prices
from src.reporting import Numbers, p_value


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """Execute experiments/<name>.py as a module and return it."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP38 = _load("exp38_guided_search")

# ---------------------------------------------------------------- parameters of exp38d
SEED38D = cfg.SEED + 37                      # 110, the first free stream after exp41's SEED + 36
S_NULLA, S_NULLB = 0, 1                      # streams of the two nulls
K = EXP38.K_MAIN                             # exp38's K = 10
OBJS = EXP38.OBJS                            # ("nu", "spread")
TEST_STEPS, TRAIN_STEPS = EXP38.TEST_STEPS, EXP38.TRAIN_STEPS
B_ONE = EXP38.BUDGETS[0]                     # 1,000 exact evaluations
SEEDS = EXP38.SEEDS_TEST                     # 5, exp38's test seeds
FILTERS = ("filter_sage", "filter_lgbm")
NULLS = ("a", "b")
R_DRAWS = 10                                 # draws of each null per window and objective (5 if the estimate > 90 min)
SWAPS_PER_EDGE = 10                          # null A: successful double-edge swaps = 10 x the edges of the true graph
REPRO_FIRST = 5                              # the second run: test steps 22-26
WORKERS = EXP38.WORKERS


def out_dir(tag):
    """Directory of the CSVs of a tag (created): results/ for main, results/exp38d_<tag>/ otherwise."""
    d = cfg.RESULTS if tag == "main" else cfg.RESULTS / f"exp38d_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(tag):
    """Directory of the cached stages of a tag (created): results/exp38d_cache/<tag>/."""
    d = cfg.RESULTS / "exp38d_cache" / tag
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


# ---------------------------------------------------------------- graphs
def rewired(M, rng, n_swaps):
    """Null A: the symmetric graph M rewired by n_swaps successful double-edge swaps (a-b, c-d -> a-d, c-b, refused
    if it would make a self loop or an existing edge): every node keeps its degree, so the graph its number of edges."""
    n = len(M)
    nb = [set(np.flatnonzero(M[i]).tolist()) for i in range(n)]
    E = [(i, j) for i in range(n) for j in nb[i] if i < j]
    done = 0
    while done < n_swaps:
        # Random numbers in batches (as Python ints): two edges and an orientation per attempt
        xs = rng.integers(0, len(E), size=(8192, 2)).tolist()
        fl = (rng.random(8192) < 0.5).tolist()
        for (x, y), f in zip(xs, fl):
            if x == y:
                continue
            a, b = E[x]
            c, d = E[y] if f else E[y][::-1]
            if len({a, b, c, d}) < 4 or d in nb[a] or b in nb[c]:
                continue
            nb[a].remove(b); nb[b].remove(a); nb[c].remove(d); nb[d].remove(c)
            nb[a].add(d); nb[d].add(a); nb[c].add(b); nb[b].add(c)
            E[x], E[y] = (a, d), (c, b)
            done += 1
            if done == n_swaps:
                break
    A = np.zeros_like(M, dtype=bool)
    for i in range(n):
        A[i, list(nb[i])] = True
    return A


def null_b_dates(o, step, pool, n_draws):
    """Null B's other dates for (objective index o, step): n_draws distinct dates of the pool other than the step,
    drawn without replacement from the stream [SEED38D, S_NULLB, o, step]; draw r uses the r-th."""
    rng = np.random.default_rng([SEED38D, S_NULLB, o, step])
    others = [s for s in pool if s != step]
    return [int(s) for s in rng.choice(others, size=n_draws, replace=False)]


def graph_check(M, N0):
    """Edges of the true graph M and of a null N0, the share of M's edges kept by N0, and that share expected for a
    random graph with M's degrees (configuration model: sum over M's edges of d_i d_j / 2E, over E)."""
    E = M.sum() // 2
    deg = M.sum(1)
    iu = np.triu(M, 1)
    i, j = np.nonzero(iu)
    return dict(edges_true=int(E), edges_null=int(N0.sum() // 2), same_degrees=bool((N0.sum(1) == deg).all()),
                overlap=float((N0 & iu).sum() / E), overlap_chance=float(np.minimum(1, deg[i] * deg[j] / (2 * E)).sum() / E),
                identical=bool((N0 == M).all()))


def graph_batch_on(F18, absC, Cr, M, stats):
    """exp38's graph_batch with the edges M given (exp38 builds M = knn_graph(absC, k)): the same tensors, with the
    current window's |correlation| as the weights of M's edges (and its signed correlation as GAT's edge value)."""
    torch = EXP38.gnn_classes()["torch"]
    W = np.where(M, absC, 0.0)
    n = len(W)
    Wl = W + np.eye(n)
    d = 1 / np.sqrt(Wl.sum(-1))
    rs = W.sum(-1, keepdims=True)
    t = lambda x: torch.tensor(x, dtype=torch.float32)
    return dict(nodes=t((F18 - stats["n_mu"]) / stats["n_sd"])[None],
                gcn=t(d[:, None] * Wl * d[None, :])[None, None],
                sage=t(np.divide(W, rs, out=np.zeros_like(W), where=rs > 0))[None, None],
                edge=t(np.where(M, Cr, 0.0)[..., None])[None],
                mask=torch.tensor(M | np.eye(n, dtype=bool))[None])


def embed_on(model, F18, c, M, stats):
    """(N, hidden) node embeddings of one window on the graph M (float64, as exp38's gnn_embed)."""
    torch = EXP38.gnn_classes()["torch"]
    with torch.no_grad():
        return model.embed(graph_batch_on(F18, c.absCr, c.Cr, M, stats)).numpy().astype(np.float64)


# ---------------------------------------------------------------- the runs
def inputs(steps, pool):
    """Node features of the run's steps; contexts of the run's steps and of the null B pool."""
    X = load_prices().values
    nodes, ctxs = {}, {}
    for s in sorted(set(steps) | set(pool)):
        key = ("spx", s)
        S_in, _ = EXP38.windows(X, s)
        F, _ = EXP38.node_table(S_in)
        nodes[key] = F
        ctxs[key] = gs.Context(S_in, "nu", F[:, 9:])
    return nodes, ctxs


def null_tasks(sage_tasks, null, r):
    """The tasks of the true-graph GraphSAGE runs with the filter's model key replaced by the null's: the same window,
    configuration, budget and seeds; meta null and draw added."""
    out = []
    for t in sage_tasks:
        obj = t["obj"]
        mk = (f"sage_null{null}{r}", obj, "final")
        out.append(dict(t, id=t["id"] + (null, r),
                        runs=[(dict(sp, filter=("gnn", mk)), b, sd) for sp, b, sd in t["runs"]],
                        metas=[dict(m, null=null, draw=r) for m in t["metas"]]))
    return out


def run(tag, steps, n_seeds, n_draws, pool, workers, log=print):
    """Parts 0 and 1 on the given steps; pool: the dates of null B (exp38's 20 test steps on the test)."""
    t_all = time.perf_counter()
    keys = [("spx", s) for s in steps]
    nodes, ctxs = inputs(steps, pool)
    tr, fm = EXP38.load("main", "train"), EXP38.load("main", "final_models")
    G = EXP38.gnn_classes()
    final, chosen = tr["final"], tr["chosen"]
    log(f"exp38d, tag {tag}: steps {steps[0]}-{steps[-1]}, {n_seeds} seeds, {n_draws} draws per null, B = {B_ONE}; "
        f"GraphSAGE k = {final['k']}, configurations: " + ", ".join(f"{m} {o} {chosen[(m, o, B_ONE)]}" for m in FILTERS for o in OBJS),
        flush=True)
    models, emb, checks, H_true = {}, {}, [], {}
    for o, obj in enumerate(OBJS):
        k = final["k"][obj]
        m = G["MoveGNN"]("sage", 18, gs.N_FEATURES)
        m.load_state_dict(fm["gnn"][("sage", obj)])
        m.eval()
        st = fm["stats"][("sage", obj)]
        Mt = {s: EXP38.knn_graph(ctxs[("spx", s)].absCr, k) for s in sorted(set(steps) | set(pool))}
        for key in keys:
            s = key[1]
            # The embeddings on the true graph by this script's function must equal exp38's
            H = embed_on(m, nodes[key], ctxs[key], Mt[s], st)
            H38, _ = EXP38.gnn_embed(m, nodes[key], ctxs[key], k, st)
            assert np.array_equal(H, H38), f"embeddings differ from exp38's on {key} {obj}"
            H_true[(obj, key)] = H
            dates_b = null_b_dates(o, s, pool, n_draws)
            for r in range(n_draws):
                A = rewired(Mt[s], np.random.default_rng([SEED38D, S_NULLA, o, s, r]), SWAPS_PER_EDGE * int(Mt[s].sum() // 2))
                B = Mt[dates_b[r]]
                for null, N0, other in (("a", A, None), ("b", B, dates_b[r])):
                    checks.append(dict(obj=obj, step=s, null=null, draw=r, other_date=other, **graph_check(Mt[s], N0)))
                    emb[((f"sage_null{null}{r}", obj, "final"), key)] = embed_on(m, nodes[key], ctxs[key], N0, st)
        log(f"  {obj}: true graphs, {n_draws} draws of each null on {len(keys)} windows, {(time.perf_counter() - t_all) / 60:.1f} min",
            flush=True)
    C = pd.DataFrame(checks)
    for (obj, null), g in C.groupby(["obj", "null"]):
        log(f"  null {null.upper()}, {obj}: edges {g.edges_null.mean():.0f} (true {g.edges_true.mean():.0f}; equal in "
            f"{int((g.edges_null == g.edges_true).sum())}/{len(g)}), same degrees {int(g.same_degrees.sum())}/{len(g)}, "
            f"overlap with the true graph {g.overlap.mean():.3f} (expected for random graphs with these degrees "
            f"{g.overlap_chance.mean():.3f}), identical to the true graph {int(g.identical.sum())}/{len(g)}", flush=True)
    # The tasks: exp38's run_tasks at the chosen configurations and with exp38's seeds (stream S_TEST)
    base = dict(node={k: v[:, 9:] for k, v in nodes.items() if k in keys}, order={}, sim={})
    tt = EXP38.longest_first(EXP38.run_tasks("test", keys, FILTERS, (B_ONE,), n_seeds, K, tr["chi_star"], final, EXP38.S_TEST,
                                             chosen=chosen))
    shared0 = dict(base, models={mk: fm["models"][mk] for o in OBJS for mk in (("sage", o, "final"), ("lgbm", o, "final"))},
                   emb={(("sage", obj, "final"), key): H for (obj, key), H in H_true.items()})
    t0 = time.perf_counter()
    res = EXP38.pool_run(tt, shared0, workers, log, "part 0, true graph")
    rows, _ = EXP38.run_rows(tt, res)
    D = pd.DataFrame(rows).assign(null="none", draw=-1)
    minutes = {"part 0": (time.perf_counter() - t0) / 60}
    if set(steps) <= set(TEST_STEPS):
        n_same, n = same_as_exp38(D)
        log(f"  part 0: runs identical to exp38's (value, support, evaluations): {n_same}/{n}", flush=True)
        if n_same != n:
            save(tag, "part0", dict(D=D, checks=C))
            raise SystemExit("part 0 does not reproduce exp38: stopped")
    sage = [t for t in tt if t["metas"][0]["method"] == "filter_sage"]
    parts = [D]
    for null in NULLS:
        for obj in OBJS:
            t0 = time.perf_counter()
            mk = [(f"sage_null{null}{r}", obj, "final") for r in range(n_draws)]
            shared = dict(base, models={x: fm["models"][("sage", obj, "final")] for x in mk},
                          emb={kk: v for kk, v in emb.items() if kk[0] in mk})
            tasks = [t for r in range(n_draws) for t in null_tasks([t for t in sage if t["obj"] == obj], null, r)]
            res = EXP38.pool_run(tasks, shared, workers, log, f"null {null.upper()}, {obj}")
            rows, _ = EXP38.run_rows(tasks, res)
            parts.append(pd.DataFrame(rows))
            minutes[f"null {null}, {obj}"] = (time.perf_counter() - t0) / 60
    D = pd.concat(parts, ignore_index=True)
    minutes["all"] = (time.perf_counter() - t_all) / 60
    save(tag, "runs", dict(D=D, checks=C, minutes=minutes, steps=list(steps), n_seeds=n_seeds, n_draws=n_draws))
    # The runs in a fixed order and without times (compared byte for byte by --compare); the times apart
    W = D.assign(key=D.key.map(lambda k: k[1])).sort_values(["obj", "method", "null", "draw", "key", "seed"], kind="stable")
    W.drop(columns=["seconds"]).to_csv(out_dir(tag) / "exp38d_runs.csv", index=False)
    W[["key", "obj", "method", "null", "draw", "seed", "seconds"]].to_csv(out_dir(tag) / "exp38d_times.csv", index=False)
    C.to_csv(out_dir(tag) / "exp38d_graph_checks.csv", index=False)
    log("  minutes: " + "; ".join(f"{k} {v:.1f}" for k, v in minutes.items()), flush=True)
    return D


def same_as_exp38(D):
    """Part 0's runs against the same runs of exp38's test stage: identical value, support and evaluations."""
    E = EXP38.load("main", "test")["D"]
    E = E[(E.budget == B_ONE) & E.method.isin(FILTERS) & E.key.isin(set(D.key))]
    E = EXP38.only_chosen(E, EXP38.load("main", "train")["chosen"])
    M = E.merge(D, on=["key", "obj", "method", "cfg", "seed"], suffixes=("_38", ""))
    same = (M.f_38 == M.f) & (M.support_38 == M.support) & (M.evals_38 == M.evals)
    return int(same.sum()), len(E)


# ---------------------------------------------------------------- Part 2: comparisons
def report(tag="main", log=print):
    """Part 2 from the cached runs: regret with exp38's best known (lowered by an exp38d run where one is lower) and
    median of random supports; per window the mean over seeds (and draws); Wilcoxon, Holm on the 4 comparisons."""
    pd.set_option("display.width", 220)
    fmt = lambda x: f"{x:.4g}"
    R = load(tag, "runs")
    D, C = R["D"], R["checks"]
    te = EXP38.load("main", "test")
    fs = {(key, obj): v for (key, obj, _), v in te["fstar"].items()}
    med = {(key, obj): te["refs"][(key, obj, k)]["median"] for (key, obj, k) in te["fstar"]}
    low = D.groupby(["key", "obj"]).f.min()
    upd = [(k, o) for (k, o), v in low.items() if v < fs[(k, o)]]
    for (k, o), v in low.items():
        fs[(k, o)] = min(fs[(k, o)], v)
    D = D.assign(regret=[(f - fs[(k, o)]) / (med[(k, o)] - fs[(k, o)]) for f, k, o in zip(D.f, D.key, D.obj)])
    log(f"exp38d report, tag {tag}: {D.key.nunique()} windows, {R['n_seeds']} seeds, {R['n_draws']} draws per null; best known: "
        f"exp38's, lowered by an exp38d run in {len(upd)} of {D.key.nunique() * len(OBJS)} (window, objective) pairs"
        + (f": {upd}" if upd else ""))
    # Per window: the mean over seeds (true graph, LightGBM) or over draws and seeds (a null)
    W = {}
    for obj in OBJS:
        g = D[D.obj == obj]
        W[(obj, "true")] = g[(g.method == "filter_sage") & (g.null == "none")].groupby("key").regret.mean()
        W[(obj, "lgbm")] = g[g.method == "filter_lgbm"].groupby("key").regret.mean()
        for null in NULLS:
            W[(obj, null)] = g[g.null == null].groupby("key").regret.mean()
    rows = []
    for obj in OBJS:
        for null in NULLS:
            d = W[(obj, null)] - W[(obj, "true")]
            dl = W[(obj, null)] - W[(obj, "lgbm")]
            # Dispersion over the draws: per draw, the median over windows of the mean over seeds
            g = D[(D.obj == obj) & (D.null == null)]
            per_draw = g.groupby(["draw", "key"]).regret.mean().groupby("draw").median()
            rows.append(dict(obj=obj, null=null, true=W[(obj, "true")].median(), null_regret=W[(obj, null)].median(),
                             lgbm=W[(obj, "lgbm")].median(), median_diff=d.median(), mean_diff=d.mean(),
                             worse=int((d > 0).sum()), better=int((d < 0).sum()), p=EXP38.wilcox(d.to_numpy()),
                             vs_lgbm_diff=dl.median(), vs_lgbm_lower=int((dl < 0).sum()), vs_lgbm_p=EXP38.wilcox(dl.to_numpy()),
                             draws_p10=per_draw.quantile(0.1), draws_p90=per_draw.quantile(0.9), draws_min=per_draw.min(),
                             draws_max=per_draw.max()))
    T = pd.DataFrame(rows)
    T["p_holm"] = EXP38.holm(T.p)
    T["worsens"] = (T.median_diff > 0) & (T.p_holm <= 0.05)
    # True graph against LightGBM, as exp38's S2 (with exp38d's best known), for reference
    S2 = [dict(obj=obj, sage=W[(obj, "true")].median(), lgbm=W[(obj, "lgbm")].median(),
               median_diff=(W[(obj, "true")] - W[(obj, "lgbm")]).median(),
               sage_lower=int(((W[(obj, "true")] - W[(obj, "lgbm")]) < 0).sum()),
               p=EXP38.wilcox((W[(obj, "true")] - W[(obj, "lgbm")]).to_numpy())) for obj in OBJS]
    S2 = pd.DataFrame(S2)
    S2["p_holm"] = EXP38.holm(S2.p)
    log("\n=================== part 2: regret at B = 1,000, median over the windows of the per-window mean (over seeds; over "
        "draws and seeds for a null); diff = null - true graph; Wilcoxon on the windows, Holm on the 4 comparisons; "
        "vs_lgbm = null - LightGBM (descriptive, no Holm); draws = per draw the median over windows (P10, P90, min, max)")
    log(T.to_string(index=False, float_format=fmt))
    log("\ntrue graph against LightGBM (exp38's S2 with exp38d's best known), Holm on the 2 objectives:")
    log(S2.to_string(index=False, float_format=fmt))
    # The readings, written before the runs
    read = {}
    for obj in OBJS:
        w = T[T.obj == obj].set_index("null").worsens
        read[obj] = ("uses the graph" if w["a"] and w["b"] else "uses the structure, not the current correlations" if w["a"]
                     else "does not use the graph measurably" if not w["b"] else "worse with null B only (no reading)")
    log(f"\nreadings: spread: {read['spread']}; nu (reported apart): {read['nu']}")
    # The predictions
    t = T.set_index(["obj", "null"])
    pred = dict(p1=bool(t.loc[("spread", "a"), "worsens"]), p2=bool(t.loc[("spread", "b"), "worsens"]),
                p3=read["spread"] == "uses the graph", p4=int(t.loc[("spread", "a"), "vs_lgbm_lower"]) >= 12,
                p5=bool(t.loc["nu"].worsens.any()))
    log(f"predictions, outcomes: {pred}")
    # The graphs
    G = C.groupby(["obj", "null"]).agg(edges_true=("edges_true", "mean"), edges_null=("edges_null", "mean"),
                                       edges_equal=("edges_null", lambda x: int((x == C.loc[x.index, "edges_true"]).all())),
                                       same_degrees=("same_degrees", "mean"), overlap=("overlap", "mean"),
                                       overlap_chance=("overlap_chance", "mean"), identical=("identical", "sum")).reset_index()
    log("\nnull graphs (means over windows and draws): edges, overlap = share of the true graph's edges kept; overlap_chance = "
        "expected for a random graph with the true degrees")
    log(G.to_string(index=False, float_format=fmt))
    out = pd.concat([T.assign(part="null_vs_true"), S2.assign(part="true_vs_lgbm"), G.assign(part="graphs"),
                     pd.DataFrame([dict(part="reading", obj=o, outcome=v) for o, v in read.items()]),
                     pd.DataFrame([dict(part="prediction", name=k, outcome=v) for k, v in pred.items()])], ignore_index=True)
    out[["part"] + [c for c in out.columns if c != "part"]].to_csv(out_dir(tag) / "exp38d_graph_null.csv", index=False)
    if tag == "main":
        write_macros(T, S2, G, read, pred, len(upd), R)
    return dict(T=T, S2=S2, G=G, read=read, pred=pred)


def write_macros(T, S2, G, read, pred, n_upd, R):
    """Macros with the prefix Graphnull (letters only); the store is read just before writing."""
    n = Numbers()
    for r in T.itertuples():
        k = f"graphnull_{r.obj}_null{r.null}"
        (n.set(f"{k}_regret", r.null_regret, 3).set(f"{k}_diff", r.median_diff, 3).set(f"{k}_worse", r.worse, 0)
         .set(f"{k}_p", p_value(r.p)).set(f"{k}_pholm", p_value(r.p_holm)).set(f"{k}_lgbmdiff", r.vs_lgbm_diff, 3)
         .set(f"{k}_lgbmlower", r.vs_lgbm_lower, 0).set(f"{k}_lgbmp", p_value(r.vs_lgbm_p))
         .set(f"{k}_drawlow", r.draws_p10, 3).set(f"{k}_drawhigh", r.draws_p90, 3))
    for r in S2.itertuples():
        (n.set(f"graphnull_{r.obj}_true_regret", r.sage, 3).set(f"graphnull_{r.obj}_lgbm_regret", r.lgbm, 3)
         .set(f"graphnull_{r.obj}_true_lgbmdiff", r.median_diff, 3).set(f"graphnull_{r.obj}_true_lgbmlower", r.sage_lower, 0)
         .set(f"graphnull_{r.obj}_true_lgbmp", p_value(r.p_holm)))
    for r in G.itertuples():
        k = f"graphnull_{r.obj}_null{r.null}"
        n.set(f"{k}_edges", r.edges_null, 0).set(f"{k}_overlap", 100 * r.overlap, 1).set(f"{k}_overlapchance", 100 * r.overlap_chance, 1)
        n.set(f"graphnull_{r.obj}_true_edges", r.edges_true, 0)
    for obj, v in read.items():
        n.set(f"graphnull_{obj}_reading", v)
    for k, v in pred.items():
        n.set(f"graphnull_prediction_{['one', 'two', 'three', 'four', 'five'][int(k[1]) - 1]}", "yes" if v else "no")
    n.set("graphnull_draws", R["n_draws"], 0).set("graphnull_seeds", R["n_seeds"], 0).set("graphnull_fstar_updated", n_upd, 0)
    n.set("graphnull_minutes", R["minutes"]["all"], 0)
    n.write()


# ---------------------------------------------------------------- double run
def compare(log=print):
    """The runs of the tag repro (the first REPRO_FIRST test steps) against the same rows of main, byte for byte
    (times excluded: they are in their own CSV)."""
    a = (out_dir("main") / "exp38d_runs.csv").read_text().splitlines()
    b = (out_dir("repro") / "exp38d_runs.csv").read_text().splitlines()
    # The first field of a row is its step: main's header and its rows of repro's steps, in main's order
    steps = {x.split(",", 1)[0] for x in b[1:]}
    a = [a[0]] + [x for x in a[1:] if x.split(",", 1)[0] in steps]
    md5 = lambda lines: hashlib.md5("\n".join(lines).encode()).hexdigest()
    x, y = md5(a), md5(b)
    same = x == y and len(a) == len(b)
    log(f"exp38d_runs.csv, steps {sorted(map(int, steps))}: {len(a) - 1} rows of main, {len(b) - 1} of repro; md5 {x} vs {y}; "
        f"reproducibility: {'identical' if same else 'NOT identical'}")
    (cfg.RESULTS / "exp38d_repro_md5.txt").write_text(f"exp38d_runs.csv steps {sorted(map(int, steps))}\nmain  {x}\nrepro {y}\n"
                                                      f"{'identical' if same else 'NOT identical'}\n")
    Numbers().set("graphnull_repro", "yes" if same else "no").write()
    return same


# ---------------------------------------------------------------- trial (training windows only)
def trial(workers, log=print):
    """Parts 0 and 1 on training steps 17-18 with 1 seed and 2 draws (null B's dates among the training steps), then
    the estimate of the run (main and the second run) from the CPU seconds of the trial's runs."""
    t_all = time.perf_counter()
    D = run("trial", (17, 18), 1, 2, TRAIN_STEPS, workers, log)
    eff = 0.8
    # CPU seconds per run: the true graph's two filters, and the null runs
    s0 = D[D.null == "none"].seconds.sum() / 2 * len(TEST_STEPS) * SEEDS
    s1 = D[D.null != "none"].seconds.sum() / (2 * 2) * len(TEST_STEPS) * SEEDS * R_DRAWS
    graphs = load("trial", "runs")["minutes"]
    est = (s0 + s1) / (workers * eff) / 60
    est_all = est * (1 + REPRO_FIRST / len(TEST_STEPS))
    log(f"\nestimate (wall, minutes): main {est:.1f} (part 0 {s0 / (workers * eff) / 60:.1f}, nulls {s1 / (workers * eff) / 60:.1f}, "
        f"R = {R_DRAWS}); with the second run {est_all:.1f}; plus the graphs and embeddings (trial: "
        f"{graphs['all'] - sum(v for k, v in graphs.items() if k != 'all'):.1f} min for 2 windows x 2 draws); rule: above 90 "
        f"minutes, R = 5")
    log(f"trial: {(time.perf_counter() - t_all) / 60:.1f} min")


# ---------------------------------------------------------------- command line
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--first", type=int, default=None, help="--run on the first n test steps only")
    ap.add_argument("--draws", type=int, default=R_DRAWS)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.trial:
        trial(a.workers)
    if a.run:
        run(a.tag, TEST_STEPS if a.first is None else TEST_STEPS[:a.first], SEEDS, a.draws, TEST_STEPS, a.workers)
    if a.compare:
        compare()
    if a.report:
        report(a.tag)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")
