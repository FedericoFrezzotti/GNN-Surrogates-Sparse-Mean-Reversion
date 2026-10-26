"""exp38c: the learned pre-selection against classical pre-selections.

Preregistered in results/exp38c_preregistration.md. In exp38b (part 4) exp38's LightGBM pre-selection beat every
classical search method on the spread at B = 1,000, but no classical pre-selection was among them. Every
pre-selection here keeps P assets and runs exp38's greedy + SA among them (exp38's method 9 with another ordering of
the assets), on method 9's grid P x phi:

    L1  exp38's LightGBM pre-selection, as it is (its final ranker and configurations; its test runs repeated)
    L2  exp38b's GraphSAGE pre-selection, as it is (part 3's final ranker and configurations; test runs repeated)
    C1  exp30's correlation rule: the largest max |correlation| of the daily returns with another asset
    C2  exp30's classical rule of the spread: the largest Ledoit-Wolf precision of the levels, G_ii (G^-1)_ii
    C3  best companion: per asset the best objective over its pairs (i, j); spread: smallest eigenvalue of Gamma_0
        of the pair (raw, or divided by the asset's variance: chosen on steps 1-20); nu: the local nu of the pair
    C4  P assets at random (a control)

Stages (outputs cached in results/exp38c_cache/<tag>):
    --trial      every code path at a small size on training windows, tag trial (output discarded)
    --run        scores, tuning on 17-20, test runs [--tag repro --first 5: the second run]
    --report     tables, tests, the rule, macros (prefix Searchpresel)
    --compare    the tuning and test rows of the tags main and repro, md5
"""
import sys, pathlib, time, argparse, pickle, hashlib, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    # As in exp38: on this machine torch fails to load once numpy's MKL has run, so the main process imports it first
    import torch  # noqa: F401

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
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


EXP38B = _load("exp38b_robustness")
EXP38 = EXP38B.EXP38
EXP30 = EXP38.EXP30

# ---------------------------------------------------------------- parameters of exp38c
# exp38's design: K = 10, the objectives local nu and spread (both minimised on the estimation window); exp30's steps,
# step s with decision day t = T_IN + (s - 1) T_OUT: training 1-20 (validation 17-20), step 21 a buffer, test 22-41
K, OBJS = EXP38.K_MAIN, EXP38.OBJS
TRAIN_STEPS, VAL_STEPS, TEST_STEPS = EXP38.TRAIN_STEPS, EXP38.VAL_STEPS, EXP38.TEST_STEPS
# budgets in exact evaluations of the objective (the unit of cost of exp38), not in seconds
BUDGETS = EXP38.BUDGETS[:2]                  # 1,000 and 4,000
KEEPS = EXP38B.KEEPS                         # method 9's grid P x phi, in its order
# seeds per window: 5 on the test, exp38's 3 on the tuning; the double run repeats the first 5 test steps
SEEDS, TUNE_SEEDS, REPRO_FIRST = 5, EXP38.SEEDS_TUNE, 5
RULES = {"presel_corr": 14, "presel_lw": 15, "presel_pair": 16, "presel_random": 17}   # method -> code (exp38: 1-12, exp38b: 13)
CLASSIC = ("presel_corr", "presel_lw", "presel_pair")                                   # candidates of the best classical
LEARNED = {"presel": EXP38.CODE["presel"], "presel_sage": EXP38B.CODE_RSAGE}
PRESELS = ("presel", "presel_sage", *RULES)
NOPRESEL = ("random", "sa_random", "greedy_sa", "sa_elm", "warm", "filter_an", "filter_lgbm", "filter_sage")  # exp38's 1-8
NOPRESEL_ALL = NOPRESEL + ("filter_gcn", "filter_gat")                                  # prediction 2 (no control)
S_RANDOM = 21                                # stream of C4's random assets (exp38: 0-9, exp38b: 20)
NAME = {"presel": "L1", "presel_sage": "L2", "presel_corr": "C1", "presel_lw": "C2", "presel_pair": "C3",
        "presel_random": "C4"}
TAGS = {"presel": "learnedlgbm", "presel_sage": "learnedsage", "presel_corr": "corr", "presel_lw": "lw",
        "presel_pair": "pair", "presel_random": "random", **{m: EXP38.TAGS[m] for m in NOPRESEL_ALL}}
WORKERS = EXP38.WORKERS


def out_dir(tag):
    """Directory of the CSV outputs: results/ for the tag main, results/exp38c_<tag>/ otherwise (created)."""
    d = cfg.RESULTS if tag == "main" else cfg.RESULTS / f"exp38c_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(tag):
    """Directory of the cached stage outputs, results/exp38c_cache/<tag>/ (created)."""
    d = cfg.RESULTS / "exp38c_cache" / tag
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


# ---------------------------------------------------------------- the scores of the assets
class _NoModel:
    """exp30's orderings() also ranks by its learned model; only its correlation and classical orderings are used here."""

    def predict(self, F):
        """Zero scores for the rows of F: the learned ordering they give is discarded."""
        return np.zeros(len(F))


def exp30_orders(F):
    """C1 and C2 by exp30's own orderings(): corr_max, and the spread's classical rule (prec_levels; exp30 had no
    classical pre-selection for nu, so the spread's rule is used for both objectives)."""
    o = EXP30.orderings("spread", F, _NoModel(), (0, 1.0, 0.0))
    return o["corr"], o["classical"]


def corr_score(S_in):
    """exp30's corr_max alone (the lines of node_features), to time C1's score."""
    ab = np.abs(np.corrcoef(np.diff(S_in, axis=0).T))
    np.fill_diagonal(ab, np.nan)
    return np.nanmax(ab, axis=1)


def lw_score(S_in):
    """exp30's prec_levels alone, to time C2's score."""
    lw = LedoitWolf().fit(S_in)
    return np.diag(lw.covariance_) * np.diag(lw.precision_)


def pair_score(c, obj, normalise=False):
    """C3: per asset the best objective over its pairs with every other asset (lower is better). spread: smallest
    eigenvalue of Gamma_0 of the pair in closed form (divided by the asset's variance if normalise); nu: the local
    nu of the pair (VAR(1) with drift of the two series), gs.evaluate on every pair. Not counted as evaluations."""
    n = c.n
    if obj == "spread":
        # smallest eigenvalue of the 2 x 2 block [[G_ii, G_ij], [G_ij, G_jj]] of Gamma_0, every pair at once
        a, d = c.Gd[:, None], c.Gd[None, :]
        lam = (a + d) / 2 - np.sqrt(((a - d) / 2) ** 2 + c.G ** 2)
        np.fill_diagonal(lam, np.inf)
        s = lam.min(axis=1)
        return s / c.Gd if normalise else s
    # nu: every pair i < j evaluated once, the values mirrored, the diagonal left at +inf
    i, j = np.triu_indices(n, 1)
    f = gs.evaluate(c.with_obj("nu"), np.column_stack([i, j]))[0]
    M = np.full((n, n), np.inf)
    M[i, j], M[j, i] = f, f
    return M.min(axis=1)


def recall(order, best, P):
    """Share of the K assets of the best known support that are among the first P of the ordering."""
    return len(set(np.asarray(best).tolist()) & set(order[:P].tolist())) / K


def ranker_key(method, obj, stage, sd_i):
    """The key of a method's ordering in the workers' payload (exp38's run_spec reads order[(key, window)])."""
    return {"presel": ("ranker", obj, "final"), "presel_sage": ("rsage", obj, "final"), "presel_corr": ("corr",),
            "presel_lw": ("lw",), "presel_pair": ("pair", obj), "presel_random": ("random", stage, sd_i)}[method]


def scores(steps, nodes, ctxs, t_node, tr, P3, log=print):
    """Every ordering (best first) on the given windows and the seconds of its score per window: L1 and L2 the node
    features plus the model; C1, C2 their feature alone (checked equal to exp30's node_features); C3 the pairs."""
    # L1: exp38's final LightGBM rankers; L2: exp38b's final GraphSAGE rankers, inputs standardised on steps 1-20
    fm = EXP38.load("main", "final_models")
    rk = {o: lgb.Booster(model_str=fm["rankers"][o]) for o in OBJS}
    st2 = EXP38B.node_stats(nodes, TRAIN_STEPS)
    sage = {}
    for obj in OBJS:
        m = EXP38B.ranker_class()(18)
        m.load_state_dict(P3["state"][obj]["final"])
        m.eval()
        sage[obj] = m
    order, secs, pv = {}, {}, {}
    for s in steps:
        key = ("spx", s)
        F, c = nodes[key], ctxs[key]
        # C1, C2: the orderings by exp30's code; each score recomputed alone to time it, asserted equal to the feature
        oc, ol = exp30_orders(F)
        t0 = time.perf_counter()
        v = corr_score(c.S_in)
        tc = time.perf_counter() - t0
        assert np.array_equal(v, F[:, EXP30.FEATS.index("corr_max")])
        t0 = time.perf_counter()
        v = lw_score(c.S_in)
        tl = time.perf_counter() - t0
        assert np.array_equal(v, F[:, EXP30.FEATS.index("prec_levels")])
        order[(("corr",), key)], order[(("lw",), key)] = oc, ol
        for obj in OBJS:
            secs[(key, obj, "presel_corr")], secs[(key, obj, "presel_lw")] = tc, tl
            # L1 and L2: the seconds include those of the window's node features (t_node), as in exp38
            t0 = time.perf_counter()
            order[(("ranker", obj, "final"), key)] = np.argsort(-rk[obj].predict(F), kind="stable")
            secs[(key, obj, "presel")] = t_node[key] + time.perf_counter() - t0
            t0 = time.perf_counter()
            sc = EXP38B.ranker_scores(sage[obj], nodes, ctxs, key, tr["final"]["k"][obj], st2)
            order[(("rsage", obj, "final"), key)] = np.argsort(-sc, kind="stable")
            secs[(key, obj, "presel_sage")] = t_node[key] + time.perf_counter() - t0
            # C3: both versions on the spread (raw and normalised; one is chosen in run()), one on nu; ascending
            for normalise in ((False, True) if obj == "spread" else (False,)):
                t0 = time.perf_counter()
                v = pair_score(c, obj, normalise)
                pv[(key, obj, normalise)] = (np.argsort(v, kind="stable"), time.perf_counter() - t0)
    return order, secs, pv


def pair_check(c, rng):
    """C3's closed form against gs.evaluate on random pairs (spread), relative gap."""
    # each asset i paired with (i + a random shift in 1..n-1) mod n, so never with itself; rows sorted
    sup = np.sort(np.column_stack([np.arange(c.n), (np.arange(c.n) + rng.integers(1, c.n, c.n)) % c.n]), axis=1)
    f = gs.evaluate(c.with_obj("spread"), sup)[0]
    a, d, b = c.Gd[sup[:, 0]], c.Gd[sup[:, 1]], c.G[sup[:, 0], sup[:, 1]]
    lam = (a + d) / 2 - np.sqrt(((a - d) / 2) ** 2 + b ** 2)
    ok = np.isfinite(f)
    return float(np.max(np.abs(lam[ok] - f[ok]) / f[ok]))


def tasks_for(method, stage, keys, budgets, n_seeds, chi_star, stream, chosen=None):
    """exp38's method 9 with the given ordering: grid P x phi, chi0 of method 3, exp38's seed layout with the
    method's code (L1 and L2: exp38's and exp38b's, so their test runs repeat); chosen: the cfg per (objective, budget)."""
    # the method's code enters the seed of each run: L1 and L2 keep exp38's and exp38b's codes, hence their seeds
    code = RULES.get(method) or LEARNED[method]
    tasks = []
    for o, obj in enumerate(OBJS):
        for budget in budgets:
            b_i = EXP38.BUDGETS.index(budget)
            for P in EXP38.GRID_KEEP:
                for p in EXP38.GRID_PHI:
                    c_id = f"keep{P}_phi{p}"
                    if chosen is not None and chosen[(obj, budget)] != c_id:
                        continue
                    for sd_i in range(n_seeds):
                        sp = dict(method=method, phi=p, chi0=chi_star[(obj, budget)], keep=P,
                                  ranker=ranker_key(method, obj, stage, sd_i))
                        # one task per run; exp38's merge_run_tasks joins those of a (window, objective, method, cfg)
                        for key in keys:
                            tasks.append(dict(
                                id=(stage, key, obj, K, method, c_id, budget, sd_i), kind="runs", key=key, obj=obj, K=K,
                                runs=[(sp, budget, EXP38.seed(stream, EXP38.kcode(key), o, K, code, b_i, sd_i))],
                                meta=dict(method=method, cfg=c_id, budget=budget, seed=sd_i)))
    return EXP38.merge_run_tasks(tasks)


def run_frame(tasks, res):
    """One row per run from the pool's results (exp38's run_rows; the improvement events dropped)."""
    rows, _ = EXP38.run_rows(tasks, res)
    return pd.DataFrame(rows)


def write_runs(D, path):
    """Write the runs to CSV in a fixed order, the window as its step number, without the seconds (their own CSV)."""
    W = D.assign(key=D.key.map(lambda k: k[1])).sort_values(["obj", "method", "cfg", "budget", "key", "seed"], kind="stable")
    W = W[["key", "obj", "K", "method", "cfg", "budget", "seed", "f", "evals", "launched", "start_f", "support"]]
    W.to_csv(path, index=False)


def same_runs(D, E):
    """(identical, total): runs of D against the same runs (key, objective, method, cfg, budget, seed) of E."""
    M = E.merge(D, on=["key", "obj", "method", "cfg", "budget", "seed"], suffixes=("_ref", ""))
    return int(((M.f_ref == M.f) & (M.support_ref == M.support) & (M.evals_ref == M.evals)).sum()), len(M)


# ---------------------------------------------------------------- the run: scores, tuning, test
def run(tag, workers, tune_steps, test_steps, tune_seeds, test_seeds, log=print):
    """The whole run of exp38c, cached under tag: the scores of every pre-selection, C3's version, the tuning of C1-C4
    on tune_steps, the test runs of C1-C4, L1 and L2 on test_steps (exp30's step numbers), with tune_seeds and
    test_seeds seeds per window, on `workers` processes. Writes the tuning, test and times CSVs."""
    t_all = time.perf_counter()
    tr, te = EXP38.load("main", "train"), EXP38.load("main", "test")
    P3 = EXP38B.load("main", "part3")
    # torch only for L2's GraphSAGE ranker: exp38's threads, deterministic algorithms (the double run compares bytes)
    torch = EXP38.gnn_classes()["torch"]
    torch.set_num_threads(EXP38.TORCH_THREADS)
    torch.use_deterministic_algorithms(True)
    # scores on every window used: training 1-20 (C3's version), tuning and test
    steps = sorted(set(TRAIN_STEPS) | set(tune_steps) | set(test_steps))
    log(f"\n=================== exp38c: scores on steps {steps[0]}-{steps[-1]}; tuning on {list(tune_steps)}, {tune_seeds} "
        f"seeds; test steps {test_steps[0]}-{test_steps[-1]}, {test_seeds} seeds; budgets {BUDGETS}", flush=True)
    nodes, ctxs, t_node = EXP38B.window_inputs(steps)
    order, secs, pv = scores(steps, nodes, ctxs, t_node, tr, P3, log)
    gap = max(pair_check(ctxs[("spx", s)], np.random.default_rng(s)) for s in steps)
    log(f"  C1 and C2 scores equal to exp30's node features (asserted); C3's closed form against gs.evaluate on 345 random "
        f"pairs per window: largest relative gap {gap:.1e}")
    assert gap < 1e-9
    # C3's version (spread): recall of the best known support of the training windows in the P kept, mean over 1-20 and P
    rec = []
    for s in TRAIN_STEPS:
        key = ("spx", s)
        for obj in OBJS:
            best = tr["refs"][(key, obj, K)]["best_s"]
            for P in EXP38.GRID_KEEP:
                row = dict(key=s, obj=obj, P=P, presel_corr=recall(order[(("corr",), key)], best, P),
                           presel_lw=recall(order[(("lw",), key)], best, P),
                           pair_raw=recall(pv[(key, obj, False)][0], best, P))
                if obj == "spread":
                    row["pair_normalised"] = recall(pv[(key, obj, True)][0], best, P)
                rec.append(row)
    Rec = pd.DataFrame(rec)
    mean_rec = Rec.groupby("obj")[["presel_corr", "presel_lw", "pair_raw", "pair_normalised"]].mean()
    # the normalised version only if its mean recall is strictly higher (a tie keeps the raw one)
    norm = {"nu": False, "spread": bool(mean_rec.loc["spread", "pair_normalised"] > mean_rec.loc["spread", "pair_raw"])}
    log("  recall of the best known support in the P kept, training windows 1-20, mean over windows and P in "
        f"{EXP38.GRID_KEEP} (C3's version chosen here; nu has one version, its objective is scale-free):\n"
        + mean_rec.to_string(float_format=lambda x: f"{x:.3f}") + f"\n  C3 on the spread: {'normalised' if norm['spread'] else 'raw'}")
    for s in steps:
        key = ("spx", s)
        for obj in OBJS:
            order[(("pair", obj), key)], secs[(key, obj, "presel_pair")] = pv[(key, obj, norm[obj])]
    # C4: a random ordering per window and seed, its own streams for the tuning (0) and the test (1)
    for stage, keys, n in (("tune", tune_steps, tune_seeds), ("final", test_steps, test_seeds)):
        for s in keys:
            key = ("spx", s)
            for sd_i in range(n):
                t0 = time.perf_counter()
                rng = np.random.default_rng(EXP38.seed(S_RANDOM, 0 if stage == "tune" else 1, EXP38.kcode(key), sd_i))
                order[(("random", stage, sd_i), key)] = rng.permutation(345)
                for obj in OBJS:
                    secs[(key, obj, "presel_random", sd_i)] = time.perf_counter() - t0
    # the payload of the pool's workers: the 9 node features of exp38's contexts (columns 9-17) and every ordering
    shared = dict(node={k: v[:, 9:] for k, v in nodes.items()}, models={}, emb={}, sim={}, order=order)
    # Tuning of C1-C4 on the validation windows, as exp38's method 9 (and exp38b's L2): lowest mean regret
    tkeys = [("spx", s) for s in tune_steps]
    tt = [t for m in RULES for t in tasks_for(m, "tune", tkeys, BUDGETS, tune_seeds, tr["chi_star"], EXP38.S_TUNE)]
    Dt = run_frame(tt, EXP38.pool_run(tt, shared, workers, log, "tuning"))
    # validation best known f*: exp38's, lowered by any tuning run of exp38b (part 3) or exp38c on the window;
    # normalised regret (f - f*) / (f_med - f*), f_med the median over random supports
    fs, med = EXP38B.references()
    fval = dict(fs)
    for X in (Dt, P3["D_tune"]):
        for (key, obj), g in X.groupby(["key", "obj"]):
            fval[(key, obj)] = min(fval[(key, obj)], g.f.min())
    Dt = EXP38B.with_regret(Dt, fval, med)
    # per (method, objective, budget) the configuration of lowest mean validation regret; ties: grid order
    chosen, sel = {}, []
    for m in RULES:
        for obj in OBJS:
            for b in BUDGETS:
                g = Dt[(Dt.method == m) & (Dt.obj == obj) & (Dt.budget == b)]
                T = pd.DataFrame([dict(method=m, obj=obj, budget=b, cfg=c, grid_pos=i, regret=g[g.cfg == c].regret.mean())
                                  for i, c in enumerate(KEEPS)]).sort_values(["regret", "grid_pos"], kind="stable")
                chosen[(m, obj, b)] = T.cfg.iloc[0]
                sel.append(T.assign(chosen=T.cfg == T.cfg.iloc[0]))
    Sel = pd.concat(sel, ignore_index=True)
    ch = Sel[Sel.chosen].set_index(["method", "obj", "budget"]).regret
    # the best classical among C1-C3: lowest validation regret at its chosen configuration; ties: C1, C2, C3
    best_c = {(o, b): sorted((ch[(m, o, b)], i, m) for i, m in enumerate(CLASSIC))[0][2] for o in OBJS for b in BUDGETS}
    # The best search method without pre-selection: exp38's methods 1-8 at their chosen configurations, validation
    V = EXP38.only_chosen(tr["D_tune"], tr["chosen"])
    V = EXP38B.with_regret(V[V.method.isin(NOPRESEL) & V.budget.isin(BUDGETS)], fval, med)
    vm = V.groupby(["method", "obj", "budget"]).regret.mean()
    best_np = {(o, b): sorted((vm[(m, o, b)], i, m) for i, m in enumerate(NOPRESEL))[0][2] for o in OBJS for b in BUDGETS}
    log("  chosen configurations (validation, lowest mean regret): "
        + "; ".join(f"{NAME[m]} {o} {b} {chosen[(m, o, b)]}" for m in RULES for o in OBJS for b in BUDGETS))
    log("  validation mean regret at the chosen configurations:\n" + ch.unstack(["obj", "budget"]).to_string(float_format=lambda x: f"{x:.4f}"))
    log(f"  best classical (C1-C3, validation): {best_c}; best search method without pre-selection (exp38's 1-8, "
        f"validation): {best_np}", flush=True)
    # Test: C1-C4 at their chosen configurations; L1 and L2 at theirs, with their seeds (their runs repeated)
    xkeys = [("spx", s) for s in test_steps]
    xt = [t for m in RULES for t in tasks_for(m, "final", xkeys, BUDGETS, test_seeds, tr["chi_star"], EXP38.S_TEST,
                                               {(o, b): chosen[(m, o, b)] for o in OBJS for b in BUDGETS})]
    xt += tasks_for("presel", "final", xkeys, BUDGETS, test_seeds, tr["chi_star"], EXP38.S_TEST,
                    {(o, b): tr["chosen"][("presel", o, b)] for o in OBJS for b in BUDGETS})
    xt += tasks_for("presel_sage", "final", xkeys, BUDGETS, test_seeds, tr["chi_star"], EXP38.S_TEST, P3["chosen"])
    Dx = run_frame(xt, EXP38.pool_run(xt, shared, workers, log, "test"))
    # L1 and L2 must repeat exp38's and exp38b's test runs exactly: same seeds, same orderings (not in the trial)
    checks = {}
    if set(test_steps) <= set(TEST_STEPS):
        E = te["D"]
        checks["L1"] = same_runs(Dx[Dx.method == "presel"], E[(E.method == "presel") & E.budget.isin(BUDGETS) & E.key.isin(xkeys)])
        E = P3["D_test"]
        checks["L2"] = same_runs(Dx[Dx.method == "presel_sage"], E[E.key.isin(xkeys)])
        log(f"  L1 and L2 test runs against exp38's and exp38b's (value, support, evaluations): {checks}")
    minutes = (time.perf_counter() - t_all) / 60
    save(tag, "run", dict(D_tune=Dt, D_test=Dx, chosen=chosen, Sel=Sel, best_c=best_c, best_np=best_np, norm=norm,
                          recall=Rec, secs=secs, t_node=t_node, checks=checks, fval=fval, minutes=minutes))
    write_runs(Dt, out_dir(tag) / "exp38c_tuning_runs.csv")
    write_runs(Dx, out_dir(tag) / "exp38c_runs.csv")
    Dx.assign(key=Dx.key.map(lambda k: k[1]))[["key", "obj", "method", "cfg", "budget", "seed", "seconds"]].to_csv(
        out_dir(tag) / "exp38c_times.csv", index=False)
    log(f"  run: {minutes:.1f} min", flush=True)


# ---------------------------------------------------------------- report
def compare_pair(W, a, b, obj, budget):
    """a - b, per window (mean over seeds), paired Wilcoxon."""
    d = W.loc[(a, obj, budget)] - W.loc[(b, obj, budget)]
    return dict(obj=obj, budget=budget, a=NAME.get(a, a), b=NAME.get(b, b), a_regret=W.loc[(a, obj, budget)].median(),
                b_regret=W.loc[(b, obj, budget)].median(), median_diff=d.median(), mean_diff=d.mean(),
                a_better=int((d < 0).sum()), b_better=int((d > 0).sum()), p=EXP38.wilcox(d.to_numpy()))


def holm_table(rows):
    """The comparisons as a table, Holm's adjustment over its rows; a_beats (b_beats): median difference below (above)
    0 with Holm p <= 0.05."""
    T = pd.DataFrame(rows)
    T["p_holm"] = EXP38.holm(T.p)
    T["a_beats"] = (T.median_diff < 0) & (T.p_holm <= 0.05)
    T["b_beats"] = (T.median_diff > 0) & (T.p_holm <= 0.05)
    return T


def report(tag="main", log=print):
    """Tables of the test regrets, the preregistered rule, the descriptive comparisons, the seconds per run, the
    spread out of sample and the predictions; one CSV, and the macros for the tag main. Returns the main tables."""
    pd.set_option("display.width", 220)
    fmt = lambda x: f"{x:.4g}"
    tr, te = EXP38.load("main", "train"), EXP38.load("main", "test")
    R = load(tag, "run")
    Dx = R["D_test"]
    keys = sorted(set(Dx.key))
    fs, med = EXP38B.references()
    # The best known: exp38's, lowered by any run of exp38b or exp38c on the window
    f38c = dict(fs)
    extra = [Dx]
    if tag == "main":
        extra += [EXP38B.load("main", "part1")["D"], EXP38B.load("main", "part3")["D_test"]]
    for X in extra:
        for (key, obj), g in X.groupby(["key", "obj"]):
            f38c[(key, obj)] = min(f38c[(key, obj)], g.f.min())
    upd = [(k, o) for k in keys for o in OBJS if f38c[(k, o)] < fs[(k, o)]]
    log(f"best known: exp38's, lowered by a run of exp38b or exp38c in {len(upd)} of {len(keys) * len(OBJS)} pairs"
        + (f": {upd}" if upd else ""))
    # exp38's runs of the methods without pre-selection (and GCN, GAT) at their chosen configurations, same windows
    E = EXP38B.exp38_runs(tr, te, set(keys))
    E = E[E.method.isin(NOPRESEL_ALL) & E.budget.isin(BUDGETS)]
    A = EXP38B.with_regret(pd.concat([Dx, E], ignore_index=True), f38c, med)
    # per window the mean regret over the seeds (exp38's convention); the tests pair the windows
    W = A.groupby(["method", "obj", "budget", "key"]).regret.mean()
    # The table of the regrets
    rows = []
    for m in (*PRESELS, "best_np"):
        for obj in OBJS:
            for b in BUDGETS:
                mm = R["best_np"][(obj, b)] if m == "best_np" else m
                w = W.loc[(mm, obj, b)]
                rows.append(dict(method=NAME.get(m, "best without pre-selection"), name=mm, obj=obj, budget=b,
                                 cfg=A[(A.method == mm) & (A.obj == obj) & (A.budget == b)].cfg.iloc[0],
                                 regret=w.median(), regret_mean=w.mean()))
    T = pd.DataFrame(rows)
    log(f"\n=================== regret at the test steps {keys[0][1]}-{keys[-1][1]}: median over windows of the mean over "
        f"{Dx.seed.nunique()} seeds (and the mean); configurations chosen on validation; C3 on the spread "
        f"{'normalised' if R['norm']['spread'] else 'raw'}")
    log(T.pivot_table(index="method", columns=["obj", "budget"], values="regret", sort=False).to_string(float_format=fmt))
    log(T.to_string(index=False, float_format=fmt))
    log(f"  L1 and L2 test runs repeated identically: {R['checks']}")
    # The rule: L1 - the best classical chosen on validation, Holm on the 4
    T1 = holm_table([compare_pair(W, "presel", R["best_c"][(o, b)], o, b) for o in OBJS for b in BUDGETS])
    r = T1[(T1.obj == "spread") & (T1.budget == BUDGETS[0])].iloc[0]
    rule = bool(r.a_beats)
    log("\n=================== the rule (preregistered): L1 - the best classical (C1-C3, chosen on validation), "
        "Wilcoxon on the windows, Holm on the 4")
    log(T1.to_string(index=False, float_format=fmt))
    log(f"  -> {'the learned pre-selection beats the classical one' if rule else 'the advantage of the pre-selection is that of a simple rule'}"
        f" (spread, B = {BUDGETS[0]}: L1 {r.a_regret:.4f} vs {r.b} {r.b_regret:.4f}, median diff {r.median_diff:+.4f}, "
        f"Holm p = {r.p_holm:.3g})")
    T2 = holm_table([compare_pair(W, "presel", m, o, b) for m in RULES for o in OBJS for b in BUDGETS])
    log("\nL1 - each classical pre-selection, Holm on the 16:")
    log(T2.to_string(index=False, float_format=fmt))
    T3 = holm_table([compare_pair(W, "presel_sage", "presel", o, b) for o in OBJS for b in BUDGETS])
    log("\nL2 - L1, Holm on the 4:")
    log(T3.to_string(index=False, float_format=fmt))
    T4 = holm_table([compare_pair(W, m, R["best_np"][(o, b)], o, b) for m in PRESELS for o in OBJS for b in BUDGETS])
    log("\nevery pre-selection - the best search method without pre-selection (exp38's 1-8, chosen on validation), Holm on the 24:")
    log(T4.to_string(index=False, float_format=fmt))
    T5 = holm_table([compare_pair(W, "presel_corr", m, "spread", BUDGETS[0]) for m in NOPRESEL_ALL if m in set(A.method)])
    log(f"\nC1 - every search method without pre-selection (exp38's 1-8, GCN, GAT), spread, B = {BUDGETS[0]}, Holm on the "
        f"{len(T5)}:")
    log(T5.to_string(index=False, float_format=fmt))
    # Seconds per run, the score included
    # pre: exp38's per-window preparation of its methods, as measured in exp38's test stage (test windows only)
    pre = {}
    if set(keys) <= set(te["t_node"]):
        pre = {(k, o, m): p for k, o, m, p in zip(*(lambda D: (D.key, D.obj, D.method, D.prep))(EXP38.add_prep(E, te)))}

    def prep_of(k, o, m, sd):
        """Seconds of the score of the assets of a run: C4's per seed, the others' per window, else exp38's
        preparation, else 0."""
        if m == "presel_random":
            return R["secs"][(k, o, m, sd)]
        return R["secs"].get((k, o, m), pre.get((k, o, m), 0.0))

    A["sec_total"] = A.seconds + [prep_of(k, o, m, sd) for k, o, m, sd in zip(A.key, A.obj, A.method, A.seed)]
    A["sec_score"] = A.sec_total - A.seconds
    Ts = []
    for m in (*PRESELS, *NOPRESEL):
        for obj in OBJS:
            for b in BUDGETS:
                g = A[(A.method == m) & (A.obj == obj) & (A.budget == b)]
                Ts.append(dict(method=NAME.get(m, m), obj=obj, budget=b, seconds_run=g.sec_total.median(),
                               seconds_score=g.groupby("key").sec_score.first().median(), seconds_search=g.seconds.median()))
    Ts = pd.DataFrame(Ts)
    log("\nseconds per run (median over runs): the search, the score of the assets per window (node features and model for "
        "L1 and L2, the feature alone for C1 and C2, every pair for C3; for the methods without pre-selection exp38's "
        "preparation), and together; exp38's methods measured in exp38's test stage, the pre-selections here")
    log(Ts.pivot_table(index="method", columns=["obj", "budget"], values="seconds_run", sort=False).to_string(float_format=fmt))
    log(Ts.to_string(index=False, float_format=fmt))
    # Out of sample (spread): Spearman of in-sample value and out-of-sample variance of the spread's changes
    X = load_prices().values
    oos, ctx = [], {}
    for rr in A[A.obj == "spread"].itertuples():
        s = rr.key[1]
        if s not in ctx:
            S_in, S_out = EXP38.windows(X, s)
            ctx[s] = (gs.Context(S_in, "spread"), S_in, S_out)
        c, S_in, S_out = ctx[s]
        sup = np.array(list(map(int, rr.support.split())))
        f, Wt = gs.evaluate(c, sup[None])
        oos.append(dict(method=rr.method, budget=rr.budget, key=s, f_in=f[0],
                        oos=EXP30.oos_measure("spread", dict(S_in=S_in, S_out=S_out), sup, Wt[0, :, 0])))
    O = pd.DataFrame(oos)
    To = O.groupby(["method", "budget"]).apply(lambda g: pd.Series(dict(spearman=spearmanr(g.f_in, g.oos).statistic,
                                                                        oos_median=g.oos.median())), include_groups=False)
    To = To.reset_index().assign(name=lambda d: d.method.map(lambda m: NAME.get(m, m)))
    log("\nout of sample, spread (descriptive, as exp38): Spearman over windows x seeds of the in-sample value and the "
        "out-of-sample variance of the spread's daily changes, and the median of the latter")
    log(To.pivot_table(index="name", columns="budget", values=["spearman", "oos_median"], sort=False).to_string(float_format=fmt))
    # Predictions
    pred = dict(p1=rule, p2=bool(T5.a_beats.all()),
                p3=bool(T1[T1.obj == "nu"].a_beats.any()))
    log(f"\npredictions, outcomes: {pred}")
    out = pd.concat([T.assign(part="regret"), T1.assign(part="rule"), T2.assign(part="l1_vs_classical"),
                     T3.assign(part="l2_vs_l1"), T4.assign(part="vs_best_nopresel"), T5.assign(part="c1_vs_nopresel"),
                     Ts.assign(part="seconds"), To.assign(part="oos_spread"), R["Sel"].assign(part="tuning"),
                     pd.DataFrame([dict(part="prediction", name=k, outcome=v) for k, v in pred.items()])], ignore_index=True)
    out[["part"] + [c for c in out.columns if c != "part"]].to_csv(out_dir(tag) / "exp38c_classical_presel.csv", index=False)
    if tag == "main":
        write_macros(T, T1, T2, T3, T4, T5, Ts, To, R, rule, pred, len(upd))
    return dict(T=T, T1=T1, rule=rule, pred=pred)


def write_macros(T, T1, T2, T3, T4, T5, Ts, To, R, rule, pred, n_upd):
    """Macros with the prefix Searchpresel (letters only); the store is read just before writing."""
    n = Numbers()
    yn = lambda x: "yes" if x else "no"
    bt = EXP38.BTAG
    tagof = {**{NAME[m]: TAGS[m] for m in PRESELS}, **{m: TAGS[m] for m in NOPRESEL_ALL}}
    for r in T.itertuples():
        k = f"searchpresel_{r.obj}_{bt[r.budget]}_{'bestnopresel' if r.method.startswith('best') else TAGS[r.name]}"
        n.set(f"{k}_regret", r.regret, 3)
        if not r.method.startswith("best"):
            n.set(f"{k}_keep", int(r.cfg.split("_")[0][4:]), 0).set(f"{k}_phi", float(r.cfg.split("_phi")[1]), 2)
    for (o, b), m in R["best_np"].items():
        n.set(f"searchpresel_{o}_{bt[b]}_bestnopresel_name", TAGS[m])
    for name, Tx in (("rule", T1), ("single", T2), ("sage", T3), ("vsnopresel", T4), ("corrvs", T5)):
        for r in Tx.itertuples():
            k = f"searchpresel_{name}_{r.obj}_{bt[r.budget]}" + ("" if name in ("rule", "sage") else
                                                                 f"_{tagof[r.b] if name == 'single' or name == 'corrvs' else tagof[r.a]}")
            n.set(f"{k}_diff", r.median_diff, 3).set(f"{k}_p", p_value(r.p_holm))
            if name == "rule":
                n.set(f"{k}_classical", tagof[r.b])
    n.set("searchpresel_rule", "learned" if rule else "simple")
    n.set("searchpresel_pair_version", "normalised" if R["norm"]["spread"] else "raw")
    for r in Ts.itertuples():
        n.set(f"searchpresel_seconds_{r.obj}_{bt[r.budget]}_{tagof[r.method]}", r.seconds_run, 2)
    for r in To.itertuples():
        n.set(f"searchpresel_oos_{bt[r.budget]}_{tagof[r.name]}_spearman", r.spearman, 3)
    for k, v in pred.items():
        n.set(f"searchpresel_prediction_{['one', 'two', 'three'][int(k[1]) - 1]}", yn(v))
    n.set("searchpresel_fstar_updated", n_upd, 0)
    n.write()


def compare(log=print):
    """The tuning rows (all) and the test rows of the first REPRO_FIRST test steps: tag repro against main, byte for
    byte (times excluded: they are in their own CSV)."""
    same = True
    lines = []
    for name in ("exp38c_tuning_runs.csv", "exp38c_runs.csv"):
        a = (out_dir("main") / name).read_text().splitlines()
        b = (out_dir("repro") / name).read_text().splitlines()
        steps = {x.split(",", 1)[0] for x in b[1:]}
        a = [a[0]] + [x for x in a[1:] if x.split(",", 1)[0] in steps]
        md5 = lambda L: hashlib.md5("\n".join(L).encode()).hexdigest()
        x, y = md5(a), md5(b)
        ok = x == y and len(a) == len(b)
        same &= ok
        lines.append(f"{name} steps {sorted(map(int, steps))}: {len(a) - 1} rows of main, {len(b) - 1} of repro; md5 {x} vs {y} "
                     f"{'same' if ok else 'DIFFERENT'}")
        log("  " + lines[-1])
    log(f"reproducibility: {'identical' if same else 'NOT identical'}")
    (cfg.RESULTS / "exp38c_repro_md5.txt").write_text("\n".join(lines) + f"\n{'identical' if same else 'NOT identical'}\n")
    Numbers().set("searchpresel_repro", "yes" if same else "no").write()
    return same


# ---------------------------------------------------------------- trial (training windows only)
def trial(workers, log=print):
    """The whole run at a small size on training windows (tuning on 17-18, 'test' on 19-20, one seed), the report."""
    t0 = time.perf_counter()
    run("trial", workers, (17, 18), (19, 20), 1, 1, log)
    report("trial", log)
    log(f"trial: {(time.perf_counter() - t0) / 60:.1f} min")


# ---------------------------------------------------------------- command line
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--first", type=int, default=None, help="--run with the first n test steps only")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.trial:
        trial(a.workers)
    # the tuning always on the validation steps 17-20; --first n keeps the first n test steps (the double run)
    if a.run:
        run(a.tag, a.workers, VAL_STEPS, TEST_STEPS if a.first is None else TEST_STEPS[:a.first], TUNE_SEEDS, SEEDS)
    if a.report:
        report(a.tag)
    if a.compare:
        compare()
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")
