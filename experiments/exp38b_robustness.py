"""exp38b: does exp38's S2 (GraphSAGE better than LightGBM at B = 1,000 on the spread) come from the graph or from
the configuration chosen on validation? And does the graph help the pre-selection?

A diagnostic addendum to exp38, decided after its results; it does not change exp38's preregistered outcomes.
Preregistered in results/exp38b_preregistration.md. It imports exp38 (experiments/exp38_guided_search.py) and
src/guided_search.py and changes neither; exp38's final models are used as they are.

    Part 1  the analytical, LightGBM and GraphSAGE filters, each with every one of exp38's 9 search configurations
            (m x phi), test steps 22-41, B = 1,000, both objectives, exp38's random streams (so the cells of the
            configuration exp38 chose repeat its test runs exactly)
    Part 2  within-group Spearman of predicted and realised gain outside the search: on the validation records
            (steps 17-20, regenerated with exp38's seeds) and on 2,000 new moves per step on 5 test steps
    Part 3  exp38's method 9 (pre-selection) with a GraphSAGE node ranker in place of exp30's LightGBM ranker
    Part 4  from exp38's CSV: the pre-selection against every classical method (no new runs)

Stages (outputs cached in results/exp38b_cache/<tag>):
    --trial      times, on training windows only; every code path at a small size, tag trial (output discarded)
    --part1      [--tag repro --first 5: the second run]
    --part2, --part3
    --report     tables, tests, the reading, macros (prefix Searchcheck)
    --compare    Part 1, md5 of the rows of the tags main and repro
"""
import sys, pathlib, time, argparse, os, pickle, hashlib, importlib.util, copy
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    # As in exp38: on this machine torch fails to load once numpy's MKL has run, so the main process imports it first
    import torch  # noqa: F401

from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr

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
EXP30 = EXP38.EXP30

# ---------------------------------------------------------------- parameters of exp38b
# exp38's K = 10, objectives and steps: training 1-20 (fitting 1-16, validation 17-20), test 22-41
K = EXP38.K_MAIN
OBJS = EXP38.OBJS
TRAIN_STEPS, FIT_STEPS, VAL_STEPS, TEST_STEPS = EXP38.TRAIN_STEPS, EXP38.FIT_STEPS, EXP38.VAL_STEPS, EXP38.TEST_STEPS
B_ONE = EXP38.BUDGETS[0]                     # Part 1's budget, 1,000
FILTERS = ("filter_an", "filter_lgbm", "filter_sage")
CFGS = tuple(f"m{m}_phi{p}" for m in EXP38.GRID_M for p in EXP38.GRID_PHI)          # exp38's grid, in its order
KEEPS = tuple(f"keep{P}_phi{p}" for P in EXP38.GRID_KEEP for p in EXP38.GRID_PHI)   # method 9's grid
SEEDS = 5                                    # Part 1 and Part 3's test runs (the trial estimate is below 90 min)
REPRO_FIRST = 5                              # Part 1's second run: the first 5 test steps
MOVE_STEPS = (22, 26, 30, 34, 38)            # Part 2's new moves: every fourth test step
MOVE_GROUP, MOVE_EVERY = 40, 25              # groups of 40 random moves: one per greedy addition, one every 25 SA moves
MOVE_SA = 41 * MOVE_EVERY                    # 9 + 41 groups of 40 = 2,000 moves per step and objective
PRESEL_BUDGETS = EXP38.BUDGETS[:2]           # Part 3: 1,000 and 4,000
CODE_RSAGE = 13                              # method code of the GraphSAGE pre-selection (exp38's are 1-12)
S_MOVES = 20                                 # stream of Part 2's new moves (exp38's streams are 0-9)
RANKER_STAGE = 2300                          # stage seed of the GraphSAGE ranker in exp38's S_GNN stream (exp38: 810-1301)
SKIP_MINUTES = 30                            # Part 3 is skipped if training the GraphSAGE ranker takes longer
PART4_CLASSICAL = ("greedy_sa", "sa_elm", "warm", "filter_an", "sa_random")
MODELS = ("analytic", "lgbm", "sage", "gcn", "gat", "perm")                       # Part 2 (perm: exp38's control)
WORKERS = EXP38.WORKERS
# The numbers of the configuration ids as words, for the macro names (letters only)
WORD = {"4": "four", "16": "sixteen", "64": "sixtyfour", "0.01": "one", "0.1": "ten", "0.4": "forty",
        "30": "thirty", "60": "sixty", "120": "onetwenty"}


def out_dir(tag):
    """Directory of the CSVs of a tag (created): results/ for main, results/exp38b_<tag>/ otherwise."""
    d = cfg.RESULTS if tag == "main" else cfg.RESULTS / f"exp38b_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(tag):
    """Directory of the cached parts of a tag (created): results/exp38b_cache/<tag>/."""
    d = cfg.RESULTS / "exp38b_cache" / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(tag, name, obj):
    """Pickle obj as <name>.pkl in the tag's cache."""
    with open(cache_dir(tag) / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load(tag, name):
    """The object cached as <name>.pkl in the tag's cache (exp38b's; exp38's cache is read by EXP38.load)."""
    with open(cache_dir(tag) / f"{name}.pkl", "rb") as fh:
        return pickle.load(fh)


def cfg_words(c_id):
    """A configuration id as letters for a macro name: m16_phi0.1 -> msixteen_phiten, keep60_phi0.4 -> keepsixty_phiforty."""
    a, b = c_id.split("_")
    head = "keep" if a.startswith("keep") else "m"
    return f"{head}{WORD[a[len(head):]]}_phi{WORD[b[3:]]}"


def window_inputs(steps):
    """Node features (exp30's 18) and contexts of the given steps, as exp38's stages build them."""
    X = load_prices().values
    nodes, ctxs, t_node = {}, {}, {}
    for s in steps:
        key = ("spx", s)
        S_in, _ = EXP38.windows(X, s)
        nodes[key], t_node[key] = EXP38.node_table(S_in)
        ctxs[key] = gs.Context(S_in, "nu", nodes[key][:, 9:])
    return nodes, ctxs, t_node


def references():
    """exp38's best known f* and median of random supports per (window, objective): training windows from the
    references, validation windows with every tuning run (fstar_val), test windows from the test stage."""
    tr, te = EXP38.load("main", "train"), EXP38.load("main", "test")
    fs, med = {}, {}
    # Later sources override: the training references (long SA, records), then on 17-20 the f* of exp38's tuning
    # (every tuning run included), then the test windows' f* and medians
    for (key, obj, _), d in tr["refs"].items():
        fs[(key, obj)], med[(key, obj)] = d["f_star"], d["median"]
    for (key, obj, _), v in tr["fstar_val"].items():
        fs[(key, obj)] = v
    for (key, obj, k), v in te["fstar"].items():
        fs[(key, obj)], med[(key, obj)] = v, te["refs"][(key, obj, k)]["median"]
    return fs, med


def with_regret(D, fstar, med):
    """A copy of the runs D with f*, the median of random supports and the normalised regret
    r = (f - f*) / (f_med - f*) of each run; fstar and med keyed by (window, objective)."""
    D = D.copy()
    D["f_star"] = [fstar[(k, o)] for k, o in zip(D.key, D.obj)]
    D["median"] = [med[(k, o)] for k, o in zip(D.key, D.obj)]
    D["regret"] = (D.f - D.f_star) / (D["median"] - D.f_star)
    return D


def per_window(D, **sel):
    """Per window: the mean over the seeds of the regret (exp38's unit of S2)."""
    g = D
    for c, v in sel.items():
        g = g[g[c] == v]
    return g.groupby("key", sort=True).regret.mean()


def pool_map(fn, tasks, shared, workers, log, label):
    """exp38's pool_run for a function of this file: single-threaded BLAS, results in the order of the tasks."""
    # One BLAS thread per worker, set in the environment the workers inherit and restored at the end; the workers
    # get exp38's payload through gs.worker_init
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    t0, out = time.perf_counter(), {}
    try:
        with ProcessPoolExecutor(min(workers, len(tasks)), initializer=gs.worker_init, initargs=(shared,)) as ex:
            futs = {ex.submit(fn, t): t["id"] for t in tasks}
            for i, f in enumerate(as_completed(futs), start=1):
                out[futs[f]] = f.result()
            log(f"    {label}: {len(tasks)} tasks, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return [out[t["id"]] for t in tasks]


# ---------------------------------------------------------------- Part 1: every filter with every configuration
def part1(tag, workers, steps, n_seeds, log=print):
    """exp38's test runs of methods 6-8 at B = 1,000 with every configuration of the grid instead of the chosen one;
    exp38's run_tasks with chosen=None, so the seeds are exp38's (they do not depend on the configuration)."""
    t_all = time.perf_counter()
    keys = [("spx", s) for s in steps]
    nodes, ctxs, _ = window_inputs(steps)
    shared, _, tr = EXP38.final_payload("main", keys, nodes, ctxs, log)
    log(f"\n=================== part 1: {len(FILTERS)} filters x {len(CFGS)} configurations, steps {steps[0]}-{steps[-1]}, "
        f"{n_seeds} seeds, B = {B_ONE}", flush=True)
    tasks = EXP38.longest_first(EXP38.run_tasks("test", keys, FILTERS, (B_ONE,), n_seeds, K, tr["chi_star"], tr["final"],
                                                EXP38.S_TEST))
    res = EXP38.pool_run(tasks, shared, workers, log, "part 1")
    rows, _ = EXP38.run_rows(tasks, res)
    D = pd.DataFrame(rows)
    # On test steps the cells of exp38's chosen configurations must repeat exp38's test runs exactly
    if set(steps) <= set(TEST_STEPS):
        n_same, n = same_as_exp38(D)
        log(f"  cells of exp38's chosen configurations against exp38's test runs (value and support): {n_same}/{n} identical")
    minutes = (time.perf_counter() - t_all) / 60
    save(tag, "part1", dict(D=D, minutes=minutes))
    # The runs in a fixed order and without times (compared byte for byte by --compare); the times apart
    W = D.assign(key=D.key.map(lambda k: k[1])).sort_values(["obj", "method", "cfg", "key", "seed"], kind="stable")
    W.drop(columns=["seconds"]).to_csv(out_dir(tag) / "exp38b_config_runs.csv", index=False)
    W[["key", "obj", "method", "cfg", "seed", "seconds"]].to_csv(out_dir(tag) / "exp38b_config_times.csv", index=False)
    log(f"  part 1: {minutes:.1f} min", flush=True)
    return D


def same_as_exp38(D):
    """Runs of Part 1 at exp38's chosen configuration against the same runs of exp38's test stage."""
    E = EXP38.load("main", "test")["D"]
    E = E[(E.budget == B_ONE) & E.method.isin(FILTERS) & E.key.isin(set(D.key))]
    M = E.merge(D, on=["key", "obj", "method", "cfg", "seed"], suffixes=("_38", ""))
    # Identical: the value, the support (as text) and the evaluations used; returns (runs identical, exp38's runs)
    same = (M.f_38 == M.f) & (M.support_38 == M.support) & (M.evals_38 == M.evals)
    return int(same.sum()), len(E)


# ---------------------------------------------------------------- Part 2: the filters outside the search
def record_moves(c, rng, chi0=EXP38.LONG_CHI0):
    """Part 2's new moves on one window: greedy + SA (one proposal per move, method 3's kind), which at its states
    proposes groups of MOVE_GROUP random moves and evaluates each exactly: a group at every addition after the
    first (additions), a group every MOVE_EVERY SA moves (swaps). exp38's records (gs.record_runs) at a smaller
    size and with candidate groups in place of the full greedy."""
    allowed = np.arange(c.n)
    # A budget no run reaches: these evaluations are counted apart, not limited
    run = gs.Run(c, K, 10 ** 9)
    t0 = time.perf_counter()
    X, gain, grp, j_in, j_out, sups = [], [], [], [], [], []

    def record(st, js, ps, f):
        """Store one group of evaluated moves at the state st: features, gain = energy before - energy after,
        group id, asset in, asset out (-1 for an addition), and the state's support."""
        X.append(gs.move_features(c, st, js, ps))
        gain.append(st.E - gs.energy(c.obj, f))
        grp.append(np.full(len(js), len(sups)))
        j_in.append(js)
        j_out.append(np.where(ps >= 0, st.s[np.where(ps >= 0, ps, 0)], -1))
        sups.append(st.s.copy())

    # The first addition: the best of MOVE_GROUP random single assets (not recorded)
    js = rng.choice(allowed, MOVE_GROUP, replace=False)
    f, W = run.evaluate(js[:, None])
    i = int(np.argmin(f))
    st = gs.State(c, js[i:i + 1], f[i], W[i])
    # Additions 2..K: MOVE_GROUP random candidates, every one evaluated and recorded, the best kept
    for _ in range(1, K):
        js = rng.choice(st.comp(allowed), MOVE_GROUP, replace=False)
        sup = np.sort(np.column_stack([np.broadcast_to(st.s, (len(js), len(st.s))), js]), axis=1)
        f, W = run.evaluate(sup)
        record(st, js, np.full(len(js), -1), f)
        i = int(np.argmin(f))
        st = gs.State(c, sup[i], f[i], W[i])
    # SA from the greedy state: Ben-Ameur's T0 on N_CAL swaps, geometric cooling to COOL_RATIO T0 over MOVE_SA moves
    ps, js = gs._propose(st, allowed, gs.N_CAL, K, rng)
    f, _ = run.evaluate(np.array([gs._swap(st.s, p, j) for p, j in zip(ps, js)]))
    T0 = gs.ben_ameur(gs.energy(c.obj, f) - st.E, chi0) or gs.T_FLAT
    temps = T0 * gs.COOL_RATIO ** (np.arange(MOVE_SA) / max(MOVE_SA - 1, 1))
    with np.errstate(over="ignore", invalid="ignore"):
        # Every MOVE_EVERY moves a group of MOVE_GROUP random swaps at the current state (recorded, no move);
        # then one random swap, accepted by Metropolis (not recorded)
        for t, T in enumerate(temps):
            if t % MOVE_EVERY == 0:
                ps, js = gs._propose(st, allowed, MOVE_GROUP, K, rng)
                f, _ = run.evaluate(np.array([gs._swap(st.s, p, j) for p, j in zip(ps, js)]))
                record(st, js, ps, f)
            ps, js = gs._propose(st, allowed, 1, K, rng)
            new = gs._swap(st.s, ps[0], js[0])
            f, W = run.evaluate(new[None])
            E = float(gs.energy(c.obj, f)[0])
            if E - st.E <= 0 or rng.random() < np.exp(-(E - st.E) / T):
                if np.isfinite(E):
                    st = gs.State(c, new, f[0], W[0], E)
    # The groups' supports padded with -1 to one width (as gs.record_runs)
    S = np.full((len(sups), max(len(x) for x in sups)), -1, dtype=np.int64)
    for i, x in enumerate(sups):
        S[i, :len(x)] = x
    return dict(X=np.vstack(X), gain=np.concatenate(gain), group=np.concatenate(grp), j_in=np.concatenate(j_in),
                j_out=np.concatenate(j_out), supports=S, evals=run.n, seconds=time.perf_counter() - t0)


def moves_task(task):
    """One window and objective of Part 2's new moves (in a worker of the pool)."""
    c = gs._context(task["key"], task["obj"])
    return dict(task=task["id"], **record_moves(c, np.random.default_rng(task["seed"])))


def group_count(score, gain, group, min_size=5):
    """The groups exp38's group_spearman averages over (at least min_size moves, gain and score not constant)."""
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    ends = np.r_[starts[1:], len(group)]
    return sum(1 for a, b in zip(starts, ends) if b - a >= min_size and np.ptp(gain[a:b]) > 0 and np.ptp(score[a:b]) > 0)


def common_spearman(scores, gain, group, min_size=5):
    """Mean within-group Spearman of every model on the same groups: those where every model's score varies."""
    # Returns ({model: mean Spearman}, number of common groups)
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    ends = np.r_[starts[1:], len(group)]
    rho = {m: [] for m in scores}
    for a, b in zip(starts, ends):
        if b - a < min_size or not np.ptp(gain[a:b]) > 0 or not all(np.ptp(s[a:b]) > 0 for s in scores.values()):
            continue
        for m, s in scores.items():
            rho[m].append(spearmanr(s[a:b], gain[a:b]).statistic)
    return {m: float(np.mean(v)) if v else np.nan for m, v in rho.items()}, len(next(iter(rho.values())))


def filter_scores(R, obj, nodes, ctxs, fm, tr):
    """Predicted gain (a monotone score of it) of every move of R by every filter, exp38's final models:
    analytical (d = 2 and 3: minus the estimated energy), LightGBM, the four GNNs (torch, as exp38's variant check)."""
    Fi = {n: i for i, n in enumerate(gs.FEATURE_NAMES)}
    out = {f"analytic_d{d}": -R["X"][:, Fi[f"est{d}"]] for d in (2, 3)}
    out["lgbm"] = lgb.Booster(model_str=fm["models"][("lgbm", obj, "final")]).predict(R["X"])
    G = EXP38.gnn_classes()
    k = tr["final"]["k"][obj]
    # The final GNNs rebuilt from their state dicts (the permutation control is a GraphSAGE); gnn_data with
    # "regression" builds the inputs only (no ListNet chunks: scoring needs none); one score per move, date by date
    for name in ("sage", "gcn", "gat", "perm"):
        m = G["MoveGNN"]("sage" if name == "perm" else name, 18, gs.N_FEATURES)
        m.load_state_dict(fm["gnn"][(name, obj)])
        m.eval()
        data = EXP38.gnn_data(R, nodes, ctxs, k, fm["stats"][(name, obj)], "regression")
        out[name] = np.concatenate([EXP38.gnn_scores(m, data[d]) for d in sorted(data)])
    return out


def part2(tag, workers, val_steps, move_steps, log=print):
    """Part 2: the within-group Spearman of predicted and realised gain of every filter (exp38's final models)
    outside the search, on (a) exp38's records of val_steps, regenerated with exp38's tasks and seeds and checked
    against exp38's, and (b) new moves on move_steps (stream S_MOVES); by kind of move and on the groups common to
    every model. Caches part2, writes exp38b_offline.csv; returns the table."""
    t_all = time.perf_counter()
    tr, fm = EXP38.load("main", "train"), EXP38.load("main", "final_models")
    nodes, ctxs, _ = window_inputs(tuple(val_steps) + tuple(move_steps))
    shared = dict(node={k: v[:, 9:] for k, v in nodes.items()}, models={}, emb={}, order={}, sim={})
    log(f"\n=================== part 2: validation records of steps {list(val_steps)} (regenerated), new moves on steps "
        f"{list(move_steps)}", flush=True)
    # (a) exp38's records of the validation windows, with exp38's tasks and seeds
    rt = [dict(id=("records", ("spx", s), obj), kind="records", key=("spx", s), obj=obj, K=K, chi0=EXP38.LONG_CHI0,
               sa_moves=EXP38.REC_SA_MOVES, every=EXP38.REC_EVERY, group=EXP38.REC_GROUP, top=EXP38.TOP_SUPPORTS,
               seed=EXP38.seed(EXP38.S_RECORDS, s, o)) for s in val_steps for o, obj in enumerate(OBJS)]
    t0 = time.perf_counter()
    res = EXP38.pool_run(rt, shared, workers, log, "validation records")
    t_rec = time.perf_counter() - t0
    rec = {(t["key"], t["obj"]): r for t, r in zip(rt, res)}
    # The same records as exp38's: the same best value and evaluations in every window and objective
    ok = all(r["best"] == tr["refs"][(key, obj, K)]["records_best"] and r["evals"] == tr["refs"][(key, obj, K)]["records_evals"]
             for (key, obj), r in rec.items())
    log(f"  regenerated records: best value and evaluations equal to exp38's in every window and objective: {ok}")
    # (b) new moves on test windows
    mt = [dict(id=("moves", ("spx", s), obj), key=("spx", s), obj=obj, seed=EXP38.seed(S_MOVES, s, o))
          for s in move_steps for o, obj in enumerate(OBJS)]
    t0 = time.perf_counter()
    res = pool_map(moves_task, mt, shared, workers, log, "new moves")
    t_moves = time.perf_counter() - t0
    new = {(t["key"], t["obj"]): r for t, r in zip(mt, res)}
    evals = {obj: int(sum(r["evals"] for (k, o), r in new.items() if o == obj)) for obj in OBJS}
    log(f"  new moves: " + "; ".join(f"{o} {sum(len(r['gain']) for (k, oo), r in new.items() if oo == o):,} moves, "
                                      f"{evals[o]:,} evaluations" for o in OBJS))
    rows, checks = [], []
    t0 = time.perf_counter()
    # The move feature "swap": 1 for a swap, 0 for an addition
    i_swap = list(gs.FEATURE_NAMES).index("swap")
    for obj in OBJS:
        for set_name, src, steps in (("validation", rec, val_steps), ("new_moves", new, move_steps)):
            R = EXP38.stack_records(src, steps, obj)
            sc = filter_scores(R, obj, nodes, ctxs, fm, tr)
            # Every move, then the additions (greedy groups) and the swaps (SA groups) apart: a group is of one kind
            swap = R["X"][:, i_swap] > 0.5
            for kind, mask in (("all", np.ones(len(swap), dtype=bool)), ("addition", ~swap), ("swap", swap)):
                y, g = R["gain"][mask], R["group"][mask]
                common, n_common = common_spearman({m: s[mask] for m, s in sc.items()}, y, g)
                for m, s in sc.items():
                    rows.append(dict(obj=obj, set=set_name, kind=kind, model=m, spearman=EXP38.group_spearman(s[mask], y, g),
                                     groups=group_count(s[mask], y, g), spearman_common=common[m], groups_common=n_common,
                                     moves=int(mask.sum())))
            if set_name == "validation":
                # The records are exp38's if exp38's tuning LightGBM (fitted on 1-16) and the analytical filter
                # give exp38's validation Spearman again (exactly, when every validation step is there)
                V = tr["variants"]
                lg = lgb.Booster(model_str=tr["tune_models"]["lgbm_models"][(obj, tr["tune_models"]["loss"][obj])])
                for name, s in (("filter_lgbm", lg.predict(R["X"])), ("filter_an", sc[f"analytic_d{tr['final']['an_d'][obj]}"])):
                    var = tr["tune_models"]["loss"][obj] if name == "filter_lgbm" else tr["final"]["an_d"][obj]
                    ref = float(V[(V.obj == obj) & (V.method == name) & (V.variant == var)].spearman.iloc[0])
                    checks.append(dict(obj=obj, model=name, spearman=EXP38.group_spearman(s, R["gain"], R["group"]), exp38=ref))
    C = pd.DataFrame(checks)
    # Exact equality (expected only when every validation step is regenerated)
    C["same"] = C.spearman == C.exp38
    log("  check, validation Spearman of exp38's tuning models (fitted on 1-16) on the regenerated records:\n"
        + C.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    T = pd.DataFrame(rows)
    minutes = (time.perf_counter() - t_all) / 60
    save(tag, "part2", dict(T=T, checks=C, records_ok=ok, evals=evals, minutes=minutes, t_rec=t_rec, t_moves=t_moves,
                            t_score=time.perf_counter() - t0))
    T.to_csv(out_dir(tag) / "exp38b_offline.csv", index=False)
    log(f"  part 2: {minutes:.1f} min", flush=True)
    return T


# ---------------------------------------------------------------- Part 3: a GraphSAGE node ranker in the pre-selection
_RK = {}


def ranker_class():
    """Node scores by exp38's GraphSAGE layers (exp18's Relational, one relation) on the window's k-NN graph, then
    the same MLP as exp38's move head with one node in place of a move: Linear, ReLU, dropout, Linear."""
    # Built once and cached in _RK; torch comes from exp38 (main process only)
    if _RK:
        return _RK["NodeRanker"]
    torch = EXP38.gnn_classes()["torch"]
    nn, F = torch.nn, torch.nn.functional
    EXP18 = _load("exp18_gnn")
    P = cfg.GNN_PARAMS

    class NodeRanker(nn.Module):
        """One score per asset of a window: GraphSAGE layers on the k-NN graph, then a per-node head."""

        def __init__(self, d_node):
            """d_node: width of the node inputs (exp30's 18 features); layers, hidden units and dropout from
            cfg.GNN_PARAMS."""
            super().__init__()
            h = P["hidden"]
            dims = [d_node] + [h] * P["layers"]
            self.layers = nn.ModuleList([EXP18.Relational("sage", dims[i], h, n_rel=1) for i in range(P["layers"])])
            self.drop = nn.Dropout(P["dropout"])
            self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(P["dropout"]), nn.Linear(h, 1))

        def forward(self, b):
            """Scores (N,) of the assets from exp38's graph tensors b of one window (a batch of one)."""
            H = b["nodes"]
            for layer in self.layers:
                H = self.drop(F.relu(layer(H, b)))
            return self.head(H[0])[:, 0]

    _RK["NodeRanker"] = NodeRanker
    return NodeRanker


def node_stats(nodes, steps):
    """Standardisation of the node inputs: the given (training) steps only, as exp38's gnn_stats."""
    Fn = np.vstack([nodes[("spx", s)] for s in steps])
    sd = Fn.std(0)
    return dict(n_mu=Fn.mean(0), n_sd=np.where(sd > 0, sd, 1.0))


def ranker_data(steps, nodes, ctxs, labels, k, stats):
    """Per window: exp38's graph tensors and the ListNet target, the softmax of exp30's relevance grades (quintile of
    the label inside the window, the grades of exp30's lambdarank)."""
    torch = EXP38.gnn_classes()["torch"]
    out = {}
    for s in steps:
        key = ("spx", s)
        rel = EXP38.EXP10.quintiles(labels[key], np.array([len(labels[key])])).astype(float)
        out[s] = dict(b=EXP38.graph_batch(nodes[key], ctxs[key].absCr, ctxs[key].Cr, k, stats),
                      target=torch.softmax(torch.tensor(rel, dtype=torch.float32), dim=0))
    return out


def ranker_loss(model, item):
    """ListNet loss of one window: cross-entropy of the softmax of the scores against the target distribution."""
    torch = EXP38.gnn_classes()["torch"]
    return -(item["target"] * torch.log_softmax(model(item["b"]), dim=0)).sum()


def fit_ranker(data_fit, data_val, sd, epochs=None):
    """exp38's fit_gnn for the node ranker: Adam with exp18's hyperparameters, one window per gradient step, early
    stopping on data_val (patience) unless a fixed number of epochs is given; the best state restored."""
    torch, P = EXP38.gnn_classes()["torch"], cfg.GNN_PARAMS
    # sd seeds torch (initialisation, dropout) and the shuffled order of the windows in each epoch
    torch.manual_seed(sd)
    rng = np.random.default_rng(sd)
    model = ranker_class()(next(iter(data_fit.values()))["b"]["nodes"].shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    best, state, wait, best_epoch = np.inf, None, 0, 0
    for epoch in range(1, (epochs or P["max_epochs"]) + 1):
        model.train()
        for s in rng.permutation(sorted(data_fit)):
            L = ranker_loss(model, data_fit[int(s)])
            opt.zero_grad()
            L.backward()
            opt.step()
        # A fixed number of epochs (the final refit): no validation, the last state kept
        if epochs is not None:
            continue
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([ranker_loss(model, it).item() for it in data_val.values()]))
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


def ranker_scores(model, nodes, ctxs, key, k, stats):
    """Scores (N,) of the assets of window key by the ranker on its k-NN graph, without gradients, as float64."""
    torch = EXP38.gnn_classes()["torch"]
    with torch.no_grad():
        return model(EXP38.graph_batch(nodes[key], ctxs[key].absCr, ctxs[key].Cr, k, stats)).numpy().astype(np.float64)


def presel_tasks(stage, keys, budgets, n_seeds, chi_star, stream, chosen=None):
    """exp38's method 9 with the GraphSAGE ranker's order (key ("rsage", obj, stage)): the grid P x phi, chi0 of
    method 3, exp38's seed layout with method code CODE_RSAGE; chosen: the cfg per (objective, budget)."""
    # Seeds: default_rng([SEED38, stream, window, objective, K, CODE_RSAGE, budget index in exp38's BUDGETS, seed])
    tasks = []
    for o, obj in enumerate(OBJS):
        for budget in budgets:
            b_i = EXP38.BUDGETS.index(budget)
            for P in EXP38.GRID_KEEP:
                for p in EXP38.GRID_PHI:
                    c_id = f"keep{P}_phi{p}"
                    if chosen is not None and chosen[(obj, budget)] != c_id:
                        continue
                    sp = dict(method="presel_sage", phi=p, chi0=chi_star[(obj, budget)], keep=P, ranker=("rsage", obj, stage))
                    for sd_i in range(n_seeds):
                        for key in keys:
                            tasks.append(dict(
                                id=(stage, key, obj, K, "presel_sage", c_id, budget, sd_i), kind="runs", key=key, obj=obj, K=K,
                                runs=[(sp, budget, EXP38.seed(stream, EXP38.kcode(key), o, K, CODE_RSAGE, b_i, sd_i))],
                                meta=dict(method="presel_sage", cfg=c_id, budget=budget, seed=sd_i)))
    return EXP38.merge_run_tasks(tasks)


def best_support(key, obj, tr, te):
    """The best known support of a window: test windows from exp38's test runs and long SA, others from the references."""
    # Test window: the lower of the long SA's best and the best test run (the long SA if tied)
    if (key, obj, K) in te["refs"]:
        g = te["D"][(te["D"].key == key) & (te["D"].obj == obj)]
        i = int(np.argmin(g.f.to_numpy()))
        d = te["refs"][(key, obj, K)]
        return np.array(d["long_s"]) if d["long_f"] <= g.f.iloc[i] else np.array(list(map(int, g.support.iloc[i].split())))
    return np.asarray(tr["refs"][(key, obj, K)]["best_s"])


def part3(tag, workers, tune_steps, test_steps, tune_seeds, test_seeds, log=print):
    """Part 3: exp38's method 9 with a GraphSAGE node ranker. Checks that exp30's LightGBM refitted on exp38's labels
    predicts as exp38's final ranker; fits the ranker (on 1-16 with early stopping on 17-20, then on 1-20 for the
    best epoch count), skipped if that takes more than SKIP_MINUTES; offline diagnostics; tuning on tune_steps
    (tune_seeds seeds) and test runs on test_steps (test_seeds seeds) at the chosen configurations, budgets
    PRESEL_BUDGETS. Caches part3, writes exp38b_presel_runs.csv; returns the test runs (None if skipped)."""
    t_all = time.perf_counter()
    tr, te, fm = EXP38.load("main", "train"), EXP38.load("main", "test"), EXP38.load("main", "final_models")
    torch = EXP38.gnn_classes()["torch"]
    torch.set_num_threads(EXP38.TORCH_THREADS)
    torch.use_deterministic_algorithms(True)
    steps = sorted(set(TRAIN_STEPS) | set(tune_steps) | set(test_steps))
    nodes, ctxs, _ = window_inputs(steps)
    log(f"\n=================== part 3: GraphSAGE node ranker; tuning on steps {list(tune_steps)}, {tune_seeds} seeds; "
        f"test steps {test_steps[0]}-{test_steps[-1]}, {test_seeds} seeds; budgets {PRESEL_BUDGETS}", flush=True)
    # exp38's node labels of the training windows: share of the best TOP_SUPPORTS supports holding the asset, plus 1
    # in the best known
    labels = {o: {("spx", s): EXP38.ranker_labels(tr["refs"][(("spx", s), o, K)]["top_s"], tr["refs"][(("spx", s), o, K)]["best_s"], 345)
                  for s in TRAIN_STEPS} for o in OBJS}
    # Same data as exp38's ranker: exp30's LightGBM refitted on the node features and labels of 1-20 = exp38's final ranker
    same, lgbm_tune = {}, {}
    for obj in OBJS:
        mdl = EXP30.fit_model([nodes[("spx", s)] for s in TRAIN_STEPS], [labels[obj][("spx", s)] for s in TRAIN_STEPS])
        ref = lgb.Booster(model_str=fm["rankers"][obj])
        same[obj] = all(np.array_equal(mdl.predict(nodes[("spx", s)]), ref.predict(nodes[("spx", s)])) for s in test_steps)
        lgbm_tune[obj] = EXP30.fit_model([nodes[("spx", s)] for s in FIT_STEPS], [labels[obj][("spx", s)] for s in FIT_STEPS])
    log(f"  exp30's LightGBM ranker refitted on the labels of 1-20 predicts as exp38's final ranker: {same}")
    # The GraphSAGE ranker: fitted on 1-16 with early stopping on 17-20 (the tuning model), refitted on 1-20 for the
    # best epoch count (the final model); exp38's k of the graph per objective
    t0 = time.perf_counter()
    rk, logs = {}, {}
    # Torch seeds drawn from exp38's stream S_GNN, stage RANKER_STAGE + objective index, then 1 (tuning) or 2 (final)
    for o, obj in enumerate(OBJS):
        k = tr["final"]["k"][obj]
        st1 = node_stats(nodes, FIT_STEPS)
        sd1 = int(np.random.SeedSequence(EXP38.seed(EXP38.S_GNN, RANKER_STAGE + o, 1)).generate_state(1)[0])
        m1, lg1 = fit_ranker(ranker_data(FIT_STEPS, nodes, ctxs, labels[obj], k, st1),
                             ranker_data(VAL_STEPS, nodes, ctxs, labels[obj], k, st1), sd1)
        st2 = node_stats(nodes, TRAIN_STEPS)
        sd2 = int(np.random.SeedSequence(EXP38.seed(EXP38.S_GNN, RANKER_STAGE + o, 2)).generate_state(1)[0])
        m2, _ = fit_ranker(ranker_data(TRAIN_STEPS, nodes, ctxs, labels[obj], k, st2), None, sd2, epochs=max(1, lg1["best_epoch"]))
        rk[obj] = dict(tune=(m1, st1), final=(m2, st2), k=k)
        logs[obj] = lg1
        log(f"  {obj}: GraphSAGE ranker, k = {k}: best epoch {lg1['best_epoch']} (stop {lg1['stop_epoch']}), validation "
            f"ListNet loss {lg1['val_loss']:.4f}", flush=True)
    t_train = time.perf_counter() - t0
    log(f"  training of the GraphSAGE rankers (tuning and final models, both objectives): {t_train:.0f} s")
    if t_train > SKIP_MINUTES * 60:
        log(f"  more than {SKIP_MINUTES} minutes: part 3 skipped, as preregistered")
        save(tag, "part3", dict(skipped=True, t_train=t_train))
        return None
    # Offline: within-window Spearman of score and label on 17-20 (the tuning models), recall of the best known
    # support among the P kept on the test windows (the final models)
    diag = []
    for obj in OBJS:
        m1, st1 = rk[obj]["tune"]
        for s in VAL_STEPS:
            key = ("spx", s)
            y = labels[obj][key]
            diag.append(dict(obj=obj, kind="validation_spearman", key=s,
                             lgbm=spearmanr(lgbm_tune[obj].predict(nodes[key]), y).statistic,
                             sage=spearmanr(ranker_scores(m1, nodes, ctxs, key, rk[obj]["k"], st1), y).statistic))
        m2, st2 = rk[obj]["final"]
        ref = lgb.Booster(model_str=fm["rankers"][obj])
        for s in test_steps:
            key = ("spx", s)
            best = set(best_support(key, obj, tr, te).tolist())
            o_l = np.argsort(-ref.predict(nodes[key]), kind="stable")
            o_s = np.argsort(-ranker_scores(m2, nodes, ctxs, key, rk[obj]["k"], st2), kind="stable")
            for P in EXP38.GRID_KEEP:
                diag.append(dict(obj=obj, kind=f"recall_keep{P}", key=s, lgbm=len(best & set(o_l[:P].tolist())) / K,
                                 sage=len(best & set(o_s[:P].tolist())) / K))
    Dg = pd.DataFrame(diag)
    log("  rankers offline (mean over windows): validation Spearman of score and label (models fitted on 1-16), "
        "recall of the best known support in the P kept (final models, test windows):\n"
        + Dg.groupby(["obj", "kind"])[["lgbm", "sage"]].mean().to_string(float_format=lambda x: f"{x:.3f}"))
    # Tuning on the validation windows (the tuning models), as exp38's for B < 16,000: lowest mean regret
    fs, med = references()
    tkeys = [("spx", s) for s in tune_steps]
    # The payload: the tuning ranker's order of the assets on every tuning window (key ("rsage", obj, "tune"))
    shared = dict(node={k: v[:, 9:] for k, v in nodes.items()}, models={}, emb={}, sim={},
                  order={(("rsage", obj, "tune"), key): np.argsort(-ranker_scores(rk[obj]["tune"][0], nodes, ctxs, key, rk[obj]["k"],
                                                                                   rk[obj]["tune"][1]), kind="stable")
                         for obj in OBJS for key in tkeys})
    tt = presel_tasks("tune", tkeys, PRESEL_BUDGETS, tune_seeds, tr["chi_star"], EXP38.S_TUNE)
    res = EXP38.pool_run(tt, shared, workers, log, "part 3, tuning")
    rows, _ = EXP38.run_rows(tt, res)
    Dt = pd.DataFrame(rows)
    # The validation's best known: exp38's, lowered by these tuning runs
    fval = dict(fs)
    for (key, obj), g in Dt.groupby(["key", "obj"]):
        fval[(key, obj)] = min(fval[(key, obj)], g.f.min())
    Dt = with_regret(Dt, fval, med)
    # Per (objective, budget): the lowest mean regret over windows and seeds, ties to the first in the grid
    chosen, sel = {}, []
    for obj in OBJS:
        for b in PRESEL_BUDGETS:
            g = Dt[(Dt.obj == obj) & (Dt.budget == b)]
            T = pd.DataFrame([dict(obj=obj, budget=b, cfg=c, grid_pos=i, regret=g[g.cfg == c].regret.mean())
                              for i, c in enumerate(KEEPS)]).sort_values(["regret", "grid_pos"], kind="stable")
            chosen[(obj, b)] = T.cfg.iloc[0]
            sel.append(T.assign(chosen=T.cfg == T.cfg.iloc[0]))
    Sel = pd.concat(sel, ignore_index=True)
    log("  chosen (validation, lowest mean regret): " + ", ".join(f"{o} {b}: {c}" for (o, b), c in chosen.items())
        + "; exp38's LightGBM pre-selection: " + ", ".join(f"{o} {b}: {tr['chosen'][('presel', o, b)]}" for o in OBJS for b in PRESEL_BUDGETS))
    # Test runs with the final models
    # (the final ranker's order on every test window replaces the tuning orders in the payload; stream S_TEST)
    xkeys = [("spx", s) for s in test_steps]
    shared["order"] = {(("rsage", obj, "final"), key): np.argsort(-ranker_scores(rk[obj]["final"][0], nodes, ctxs, key, rk[obj]["k"],
                                                                                rk[obj]["final"][1]), kind="stable")
                       for obj in OBJS for key in xkeys}
    xt = presel_tasks("final", xkeys, PRESEL_BUDGETS, test_seeds, tr["chi_star"], EXP38.S_TEST, chosen=chosen)
    res = EXP38.pool_run(xt, shared, workers, log, "part 3, test")
    rows, _ = EXP38.run_rows(xt, res)
    Dx = pd.DataFrame(rows)
    minutes = (time.perf_counter() - t_all) / 60
    save(tag, "part3", dict(skipped=False, D_tune=Dt, D_test=Dx, chosen=chosen, Sel=Sel, logs=logs, t_train=t_train,
                            diag=Dg, ranker_same=same, minutes=minutes,
                            state={o: {s: rk[o][s][0].state_dict() for s in ("tune", "final")} for o in OBJS}))
    # One CSV of the tuning and test runs, without times
    W = pd.concat([Dt.drop(columns=["f_star", "median", "regret"]).assign(part="tuning"), Dx.assign(part="test")])
    W = W.assign(key=W.key.map(lambda k: k[1]))
    W.drop(columns=["seconds"]).to_csv(out_dir(tag) / "exp38b_presel_runs.csv", index=False)
    log(f"  part 3: {minutes:.1f} min", flush=True)
    return Dx


# ---------------------------------------------------------------- Part 4: the pre-selection against the classical methods
def part4(R):
    """R: exp38's runs (key, obj, method, budget, seed, regret) at the chosen configurations. Presel minus each
    classical method, mean over seeds per window, paired Wilcoxon, Holm on every comparison."""
    rows = []
    for obj in OBJS:
        for b in PRESEL_BUDGETS:
            p = per_window(R, method="presel", obj=obj, budget=b)
            for m in PART4_CLASSICAL:
                c = per_window(R, method=m, obj=obj, budget=b)
                d = p - c
                rows.append(dict(obj=obj, budget=b, classical=m, presel=p.median(), classical_regret=c.median(),
                                 median_diff=d.median(), mean_diff=d.mean(), presel_better=int((d < 0).sum()),
                                 classical_better=int((d > 0).sum()), p=EXP38.wilcox(d.to_numpy())))
    T = pd.DataFrame(rows)
    # Holm on all the comparisons at once: 2 objectives x 2 budgets x 5 classical methods
    T["p_holm"] = EXP38.holm(T.p)
    T["beats"] = (T.median_diff < 0) & (T.p_holm <= 0.05)
    T["loses"] = (T.median_diff > 0) & (T.p_holm <= 0.05)
    return T


# ---------------------------------------------------------------- report
def part1_tables(D):
    """Median regret per filter and configuration; GraphSAGE - LightGBM at the same configuration (Wilcoxon on the
    windows, Holm on the 9 configurations of each objective); the reading."""
    # Per window the mean regret over the seeds
    W = D.groupby(["obj", "method", "cfg", "key"]).regret.mean()
    rows = []
    for obj in OBJS:
        for c in CFGS:
            ws, wl, wa = W.loc[(obj, "filter_sage", c)], W.loc[(obj, "filter_lgbm", c)], W.loc[(obj, "filter_an", c)]
            d = ws - wl
            rows.append(dict(obj=obj, cfg=c, analytic=wa.median(), lgbm=wl.median(), sage=ws.median(), median_diff=d.median(),
                             mean_diff=d.mean(), sage_better=int((d < 0).sum()), lgbm_better=int((d > 0).sum()),
                             p=EXP38.wilcox(d.to_numpy())))
    T = pd.DataFrame(rows)
    T["p_holm"] = np.concatenate([EXP38.holm(T[T.obj == o].p) for o in OBJS])
    T["sage_lower"] = T.median_diff < 0
    T["lgbm_sig"] = (T.median_diff > 0) & (T.p_holm <= 0.05)
    T["sage_sig"] = (T.median_diff < 0) & (T.p_holm <= 0.05)
    # The preregistered reading: "robust" if GraphSAGE is lower in at least 7 of the 9 configurations and LightGBM
    # is never better with Holm p <= 0.05; otherwise "depends"
    read = {o: ("robust" if T[T.obj == o].sage_lower.sum() >= 7 and not T[T.obj == o].lgbm_sig.any() else "depends")
            for o in OBJS}
    return T, read


def best_on_test(D):
    """Each filter's configuration with the lowest mean regret on the test windows (optimistic for every filter),
    and GraphSAGE - LightGBM at their best: Wilcoxon, Holm on the 2 objectives."""
    best, rows = {}, []
    for obj in OBJS:
        for m in FILTERS:
            g = D[(D.obj == obj) & (D.method == m)]
            # Lowest mean regret over windows and seeds; ties to the first configuration of the grid
            r = [(g[g.cfg == c].regret.mean(), i, c) for i, c in enumerate(CFGS)]
            best[(obj, m)] = sorted(r)[0][2]
        ws = per_window(D, obj=obj, method="filter_sage", cfg=best[(obj, "filter_sage")])
        wl = per_window(D, obj=obj, method="filter_lgbm", cfg=best[(obj, "filter_lgbm")])
        d = ws - wl
        rows.append(dict(obj=obj, sage_cfg=best[(obj, "filter_sage")], lgbm_cfg=best[(obj, "filter_lgbm")],
                         an_cfg=best[(obj, "filter_an")], sage=ws.median(), lgbm=wl.median(),
                         analytic=per_window(D, obj=obj, method="filter_an", cfg=best[(obj, "filter_an")]).median(),
                         median_diff=d.median(), sage_better=int((d < 0).sum()), lgbm_better=int((d > 0).sum()),
                         p=EXP38.wilcox(d.to_numpy())))
    T = pd.DataFrame(rows)
    T["p_holm"] = EXP38.holm(T.p)
    return T


def report(tag="main", log=print):
    """exp38b's report from the tag's cached parts: the best known (exp38's, lowered by exp38b's runs); Part 1's
    tables, reading and exp38's S2 recomputed; Part 2's Spearman tables; Part 3's comparison; Part 4; the
    predictions; exp38b_robustness.csv and the macros (tag main only). Returns the main tables and predictions."""
    pd.set_option("display.width", 220)
    tr, te = EXP38.load("main", "train"), EXP38.load("main", "test")
    fmt = lambda x: f"{x:.4g}"
    fs, med = references()
    P1 = load(tag, "part1")["D"]
    try:
        P3 = load(tag, "part3")
    except FileNotFoundError:
        P3 = None
    have3 = P3 is not None and not P3["skipped"]
    # exp38b's best known: exp38's and every run of this addendum on the same window
    f38b = dict(fs)
    for X in [P1] + ([P3["D_test"]] if have3 else []):
        for (key, obj), g in X.groupby(["key", "obj"]):
            f38b[(key, obj)] = min(f38b[(key, obj)], g.f.min())
    keys = sorted(set(P1.key) | (set(P3["D_test"].key) if have3 else set()))
    # The (window, objective) pairs whose best known an exp38b run lowered
    upd = [(k, o) for k in keys for o in OBJS if f38b[(k, o)] < fs[(k, o)]]
    log(f"best known: exp38's, lowered by a run of exp38b in {len(upd)} of {len(keys) * len(OBJS)} (window, objective) pairs"
        + (f": {upd}" if upd else ""))
    # Part 1
    D1 = with_regret(P1, f38b, med)
    # The check against exp38's runs only where Part 1 ran on test windows (not in the trial)
    n_same, n = same_as_exp38(P1) if set(P1.key) <= set(te["D"].key) else (0, 0)
    T1, read = part1_tables(D1)
    log(f"\n=================== part 1: B = {B_ONE}, regret = median over the {D1.key.nunique()} windows of the mean over "
        f"{D1.seed.nunique()} seeds; diff = GraphSAGE - LightGBM at the same configuration (median over windows), "
        f"Wilcoxon, Holm on the 9 configurations of each objective")
    log(f"  cells of exp38's chosen configurations identical to exp38's runs: {n_same}/{n}")
    for obj in OBJS:
        log(f"\n{obj}")
        log(T1[T1.obj == obj].drop(columns="obj").to_string(index=False, float_format=fmt))
        t = T1[T1.obj == obj]
        log(f"  GraphSAGE lower in {int(t.sage_lower.sum())}/9 configurations; LightGBM better with Holm p <= 0.05 in "
            f"{int(t.lgbm_sig.sum())}; GraphSAGE better with Holm p <= 0.05 in {int(t.sage_sig.sum())}")
    log(f"\nreading (spread, preregistered): {'S2 robust' if read['spread'] == 'robust' else 'S2 depends on the configuration'}"
        f"; the same rule on nu (descriptive): {read['nu']}")
    B1 = best_on_test(D1)
    log("\nbest configuration of each filter chosen on the test windows (optimistic for every filter), GraphSAGE - LightGBM, "
        "Holm on the 2 objectives:")
    log(B1.to_string(index=False, float_format=fmt))
    S2 = None
    if set(P1.key) <= set(te["D"].key):
        E = with_regret(te["D"][te["D"].key.isin(set(P1.key))], f38b, med)
        S2 = EXP38.s2_table(E)
        log("\nexp38's S2 (configurations chosen on validation) with exp38b's best known:")
        log(S2.to_string(index=False, float_format=fmt))
    # Part 2
    try:
        P2 = load(tag, "part2")
    except FileNotFoundError:
        P2 = None
    if P2 is not None:
        T2all = P2["T"]
        T2 = T2all[T2all.kind == "all"]
        piv = T2.pivot_table(index="model", columns=["obj", "set"], values="spearman", sort=False)
        # Beside them, exp38's own validation Spearman of its tuning models at the chosen variants (out of sample)
        V = tr["variants"]
        ref = {}
        for obj in OBJS:
            for name, model, var in (("filter_an", f"analytic_d{tr['final']['an_d'][obj]}", tr["final"]["an_d"][obj]),
                                     ("filter_lgbm", "lgbm", tr["final"]["loss"][obj]), ("filter_sage", "sage", tr["final"]["k"][obj])):
                ref[(obj, model)] = float(V[(V.obj == obj) & (V.method == name) & (V.variant == var)].spearman.iloc[0])
        for obj in OBJS:
            piv[(obj, "validation_tuning_models")] = [ref.get((obj, m), np.nan) for m in piv.index]
        piv = piv[[(o, s) for o in OBJS for s in ("validation_tuning_models", "validation", "new_moves")]]
        log("\n=================== part 2: mean within-group Spearman of predicted and realised gain (groups of >= 5 moves "
            "proposed at one state); validation = steps 17-20 with exp38's final models (in their training data, "
            "except the analytical filter); validation_tuning_models = exp38's log (models fitted on 1-16, out of sample); "
            "new_moves = test steps " + ", ".join(map(str, MOVE_STEPS)) + " (out of sample)")
        log(piv.to_string(float_format=lambda x: f"{x:.3f}"))
        log("  by kind of move (descriptive): additions = the greedy groups, swaps = the SA groups")
        log(T2all[T2all.kind != "all"].pivot_table(index="model", columns=["obj", "set", "kind"], values="spearman",
                                                   sort=False).to_string(float_format=lambda x: f"{x:.3f}"))
        log("  groups used per model, and the Spearman on the groups common to every model:")
        log(T2all[["obj", "set", "kind", "model", "groups", "groups_common", "spearman_common", "moves"]].to_string(
            index=False, float_format=lambda x: f"{x:.3f}"))
        log(f"  regenerated records equal to exp38's: {P2['records_ok']}; tuning-model check: {bool(P2['checks'].same.all())}; "
            f"evaluations of the new moves (apart from every budget): {P2['evals']}")
    # Part 3
    T3 = None
    if P3 is None:
        log("\n=================== part 3: not run")
    elif P3["skipped"]:
        log(f"\n=================== part 3: skipped (training the GraphSAGE ranker took {P3['t_train'] / 60:.1f} min > {SKIP_MINUTES})")
    else:
        # The GraphSAGE pre-selection against exp38's (LightGBM ranker), both at their chosen configurations, on
        # the same windows and with the same best known
        Dx = with_regret(P3["D_test"], f38b, med)
        E = exp38_runs(tr, te, set(Dx.key))
        E = with_regret(E[E.method == "presel"], f38b, med)
        rows = []
        for obj in OBJS:
            for b in PRESEL_BUDGETS:
                ws, wl = per_window(Dx, obj=obj, budget=b), per_window(E, obj=obj, budget=b)
                d = ws - wl
                rows.append(dict(obj=obj, budget=b, sage_cfg=P3["chosen"][(obj, b)], lgbm_cfg=tr["chosen"][("presel", obj, b)],
                                 sage=ws.median(), lgbm=wl.median(), median_diff=d.median(), mean_diff=d.mean(),
                                 sage_better=int((d < 0).sum()), lgbm_better=int((d > 0).sum()), p=EXP38.wilcox(d.to_numpy())))
        T3 = pd.DataFrame(rows)
        T3["p_holm"] = EXP38.holm(T3.p)
        T3["sage_beats"] = (T3.median_diff < 0) & (T3.p_holm <= 0.05)
        T3["lgbm_beats"] = (T3.median_diff > 0) & (T3.p_holm <= 0.05)
        log(f"\n=================== part 3: pre-selection with the GraphSAGE ranker against exp38's (LightGBM), regret = "
            f"median over windows of the mean over seeds; Wilcoxon, Holm on the 4 comparisons; ranker training "
            f"{P3['t_train']:.0f} s")
        log(T3.to_string(index=False, float_format=fmt))
        log("  tuning (validation, mean regret):\n" + P3["Sel"].pivot_table(index="cfg", columns=["obj", "budget"], values="regret",
                                                                              sort=False).to_string(float_format=fmt))
    # Part 4
    # (tag main: exp38's test runs as in its CSV, regrets included; another tag: exp38's tuning runs at the chosen
    # configurations, on the validation windows)
    if tag == "main":
        R = pd.read_csv(cfg.RESULTS / "exp38_runs.csv")
        src = "results/exp38_runs.csv"
    else:
        R = EXP38.only_chosen(tr["D_tune"], tr["chosen"])
        src = "exp38's tuning runs (trial: validation windows)"
    T4 = part4(R)
    log(f"\n=================== part 4 (not preregistered in exp38): pre-selection (LightGBM) - each classical method, "
        f"from {src}; regret = median over windows of the mean over seeds; Wilcoxon, Holm on the {len(T4)} comparisons")
    log(T4.to_string(index=False, float_format=fmt))
    # Predictions
    # (p1 S2 robust; p2 GraphSAGE's offline Spearman below LightGBM's on the spread's new moves; p3 GraphSAGE beats
    # LightGBM in the pre-selection on some objective; p4, p5 the pre-selection beats every classical method at
    # 1,000 on the spread, on nu)
    pred = dict(p1=read["spread"] == "robust")
    if P2 is not None:
        t = T2[(T2.obj == "spread") & (T2.set == "new_moves")].set_index("model").spearman
        pred["p2"] = bool(t["sage"] < t["lgbm"])
    pred["p3"] = None if T3 is None else bool(T3.groupby("obj").sage_beats.any().any())
    pred["p4"] = bool(T4[(T4.obj == "spread") & (T4.budget == B_ONE)].beats.all())
    pred["p5"] = bool(T4[(T4.obj == "nu") & (T4.budget == B_ONE)].beats.all())
    log(f"\npredictions, outcomes: {pred}")
    parts = [T1.assign(part="part1_same_config"), B1.assign(part="part1_best_on_test"), T4.assign(part="part4"),
             pd.DataFrame([dict(part="reading", obj=o, outcome=v) for o, v in read.items()]),
             pd.DataFrame([dict(part="prediction", name=k, outcome=v) for k, v in pred.items()])]
    if P2 is not None:
        parts.append(T2all.assign(part="part2"))
    if T3 is not None:
        parts += [T3.assign(part="part3"), P3["Sel"].assign(part="part3_tuning")]
    out = pd.concat(parts, ignore_index=True)
    out[["part"] + [c for c in out.columns if c != "part"]].to_csv(out_dir(tag) / "exp38b_robustness.csv", index=False)
    if tag == "main":
        write_macros(T1, read, B1, T2all if P2 is not None else None, P2, T3, P3, T4, pred, len(upd))
    return dict(T1=T1, read=read, B1=B1, T3=T3, T4=T4, pred=pred)


def exp38_runs(tr, te, keys):
    """exp38's runs at its chosen configurations on the given windows: the test stage, or the tuning (validation windows)."""
    E = te["D"][te["D"].key.isin(keys)]
    if len(E):
        return E
    return EXP38.only_chosen(tr["D_tune"], tr["chosen"]).pipe(lambda x: x[x.key.isin(keys)])


def write_macros(T1, read, B1, T2, P2, T3, P3, T4, pred, n_upd):
    """Macros with the prefix Searchcheck (letters only); the store is read just before writing."""
    # Configuration ids in letters (cfg_words); the numbers m, P and phi read back from the ids
    n = Numbers()
    yn = lambda x: "yes" if x else "no"
    tags = EXP38.TAGS
    for r in T1.itertuples():
        k = f"searchcheck_{r.obj}_{cfg_words(r.cfg)}"
        for m in ("analytic", "lgbm", "sage"):
            n.set(f"{k}_{m}_regret", getattr(r, m), 3)
        n.set(f"{k}_diff", r.median_diff, 3).set(f"{k}_p", p_value(r.p_holm))
    for obj in OBJS:
        t = T1[T1.obj == obj]
        (n.set(f"searchcheck_{obj}_sage_lower", int(t.sage_lower.sum()), 0).set(f"searchcheck_{obj}_lgbm_sig", int(t.lgbm_sig.sum()), 0)
         .set(f"searchcheck_{obj}_sage_sig", int(t.sage_sig.sum()), 0).set(f"searchcheck_{obj}_reading", read[obj]))
    n.set("searchcheck_reading", "robust" if read["spread"] == "robust" else "depends")
    for r in B1.itertuples():
        k = f"searchcheck_best_{r.obj}"
        for m in ("sage", "lgbm", "an"):
            c = getattr(r, f"{m}_cfg")
            n.set(f"{k}_{m}_m", int(c.split("_")[0][1:]), 0).set(f"{k}_{m}_phi", float(c.split("_phi")[1]), 2)
        n.set(f"{k}_sage", r.sage, 3).set(f"{k}_lgbm", r.lgbm, 3).set(f"{k}_diff", r.median_diff, 3).set(f"{k}_p", p_value(r.p_holm))
    if T2 is not None:
        name = {"analytic_d3": "analytic", "analytic_d2": "analyticdtwo", "lgbm": "lgbm", "sage": "sage", "gcn": "gcn",
                "gat": "gat", "perm": "perm"}
        for r in T2.itertuples():
            kind = "" if r.kind == "all" else f"_{r.kind}"
            n.set(f"searchcheck_offline_{r.obj}_{'validation' if r.set == 'validation' else 'new'}{kind}_{name[r.model]}",
                  r.spearman, 3)
        n.set("searchcheck_offline_moves", MOVE_GROUP * (K - 1 + MOVE_SA // MOVE_EVERY), 0)
        for o, v in P2["evals"].items():
            n.set(f"searchcheck_offline_{o}_evals", v, 0)
    n.set("searchcheck_presel_skipped", "n/a" if P3 is None else yn(P3["skipped"]))
    if T3 is not None:
        n.set("searchcheck_presel_train_seconds", P3["t_train"], 0)
        for r in T3.itertuples():
            k = f"searchcheck_presel_{r.obj}_{EXP38.BTAG[r.budget]}"
            (n.set(f"{k}_sage", r.sage, 3).set(f"{k}_lgbm", r.lgbm, 3).set(f"{k}_diff", r.median_diff, 3)
             .set(f"{k}_p", p_value(r.p_holm)).set(f"{k}_sage_keep", int(r.sage_cfg.split("_")[0][4:]), 0)
             .set(f"{k}_sage_phi", float(r.sage_cfg.split("_phi")[1]), 2))
    for r in T4.itertuples():
        k = f"searchcheck_classical_{r.obj}_{EXP38.BTAG[r.budget]}_{tags[r.classical]}"
        n.set(f"{k}_diff", r.median_diff, 3).set(f"{k}_p", p_value(r.p_holm)).set(f"{k}_beats", yn(r.beats))
    for k, v in pred.items():
        n.set(f"searchcheck_prediction_{['one', 'two', 'three', 'four', 'five'][int(k[1]) - 1]}", "n/a" if v is None else yn(v))
    n.set("searchcheck_fstar_updated", n_upd, 0)
    n.write()


def compare(log=print):
    """Part 1's rows of the tag repro (the first REPRO_FIRST test steps) against the same rows of main, byte for byte
    (times excluded: they are in their own CSV)."""
    a = (out_dir("main") / "exp38b_config_runs.csv").read_text().splitlines()
    b = (out_dir("repro") / "exp38b_config_runs.csv").read_text().splitlines()
    # The first field of a row is its step: main's header and its rows of repro's steps, in main's order
    steps = {x.split(",", 1)[0] for x in b[1:]}
    a = [a[0]] + [x for x in a[1:] if x.split(",", 1)[0] in steps]
    md5 = lambda lines: hashlib.md5("\n".join(lines).encode()).hexdigest()
    x, y = md5(a), md5(b)
    log(f"  exp38b_config_runs.csv, steps {sorted(map(int, steps))}: {len(a) - 1} rows of main, {len(b) - 1} of repro; "
        f"md5 {x} vs {y} {'same' if x == y else 'DIFFERENT'}")
    same = x == y and len(a) == len(b)
    log(f"reproducibility: {'identical' if same else 'NOT identical'}")
    (cfg.RESULTS / "exp38b_repro_md5.txt").write_text(f"exp38b_config_runs.csv steps {sorted(map(int, steps))}\nmain  {x}\nrepro {y}\n"
                                                       f"{'identical' if same else 'NOT identical'}\n")
    Numbers().set("searchcheck_repro", "yes" if same else "no").write()
    return same


# ---------------------------------------------------------------- trial (training windows only)
def trial(workers, log=print):
    """Every part at a small size on training windows (Part 1: steps 17-18, one seed; Part 2: records of step 17,
    new moves on step 18; Part 3: the ranker's real training, tuning on 17-18 and 'test' on 19-20 with one seed;
    Part 4 on exp38's tuning runs), then the estimate of the preregistered runs."""
    t_all = time.perf_counter()
    D1 = part1("trial", workers, (17, 18), 1, log)
    part2("trial", workers, (17,), (18,), log)
    P2 = load("trial", "part2")
    part3("trial", workers, (17, 18), (19, 20), 1, 1, log)
    P3 = load("trial", "part3")
    report("trial", log)
    # Wall seconds of the preregistered runs. Parts 1 and 3: the trial's CPU seconds scaled from 2 windows and 1 seed
    # to the 20 test windows (4 validation windows for Part 3's tuning) and the seeds, over workers x an assumed
    # efficiency, plus the ranker's training
    eff = 0.8
    cpu1 = D1.seconds.sum() * (len(TEST_STEPS) / 2) * SEEDS
    est = {"part 1": cpu1 / (workers * eff), "part 1, second run": cpu1 * REPRO_FIRST / len(TEST_STEPS) / (workers * eff),
           # every task of Part 2 runs at once on the workers: about the trial's wall, plus the scoring of 4 and 5 times the moves
           "part 2": 1.5 * (P2["t_rec"] + P2["t_moves"]) + 5 * P2["t_score"],
           "part 3": P3["t_train"] + (P3["D_tune"].seconds.sum() * (len(VAL_STEPS) / 2) * EXP38.SEEDS_TUNE
                                      + P3["D_test"].seconds.sum() * (len(TEST_STEPS) / 2) * SEEDS) / (workers * eff)}
    log("\nestimates (wall, minutes): " + "; ".join(f"{k} {v / 60:.1f}" for k, v in est.items())
        + f"; together {sum(est.values()) / 60:.1f} (rule: above 90, 3 seeds); training of the GraphSAGE ranker "
        f"{P3['t_train'] / 60:.1f} min (rule: above {SKIP_MINUTES}, part 3 skipped)")
    log(f"trial: {(time.perf_counter() - t_all) / 60:.1f} min")


# ---------------------------------------------------------------- command line
# The parts run in the order below, whatever the order of the flags (preregistered order: --part1; --part1 --tag
# repro --first 5; --compare; --part2; --part3; --report)
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--part1", action="store_true")
    ap.add_argument("--first", type=int, default=None, help="--part1 on the first n test steps only")
    ap.add_argument("--part2", action="store_true")
    ap.add_argument("--part3", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.trial:
        trial(a.workers)
    if a.part1:
        part1(a.tag, a.workers, TEST_STEPS if a.first is None else TEST_STEPS[:a.first], SEEDS)
    if a.part2:
        part2(a.tag, a.workers, VAL_STEPS, MOVE_STEPS)
    if a.part3:
        part3(a.tag, a.workers, VAL_STEPS, TEST_STEPS, EXP38.SEEDS_TUNE, SEEDS)
    if a.report:
        report(a.tag)
    if a.compare:
        compare()
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")
