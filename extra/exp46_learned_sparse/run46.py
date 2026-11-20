"""exp46: the orchestration of step 2 (the simulated market, the gate) and of
step 3 (the real data: validation, yearly retraining, test, descriptives).
Called by exp46_learned_sparse.py (--sim, --run)."""
import sys
sys.dont_write_bytecode = True

import os, pathlib, time, math, json, tempfile
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch

import lib46 as L
import nets46 as NN

cfg = L.cfg
HERE = L.HERE
# EXP46_RESULTS / EXP46_CACHE: only for the smoke test of the code (unset in every run reported)
RES = pathlib.Path(os.environ.get("EXP46_RESULTS", HERE / "results"))
CACHE = pathlib.Path(os.environ.get("EXP46_CACHE", pathlib.Path(tempfile.gettempdir()) / "exp46_cache"))
PREREG = HERE / "preregistration.md"
LOG_PATH = RES / "log.txt"
STEP = NN.PPO["envs"] * NN.PPO["episode"]            # env-days per PPO update
A_SAVE_FRAC = (0.25, 0.5, 0.75, 1.0)                  # arm A: epochs kept (25, 50, 75, 100 of a 100-epoch schedule)
GATE_P = 0.01                                         # gate: Ledoit-Wolf p of the arm minus the reversal (sim test)


def a_save(epochs):
    """The epochs at which arm A's validation fits keep their weights (and are scored)."""
    return tuple(sorted({max(1, int(round(f * epochs))) for f in A_SAVE_FRAC}))


# ---------------------------------------------------------------- preregistration guard
def prereg_committed(log):
    """Stops unless preregistration.md is committed and unchanged since its last commit."""
    rel = PREREG.relative_to(L.ROOT).as_posix()
    last = L.git("log", "-1", "--format=%H %cI", "--", rel)
    dirty = L.git("status", "--porcelain", "--", rel)
    if not last or dirty:
        raise SystemExit(f"{rel} not committed or changed after its commit: stop")
    log(f"preregistration committed: {last}; md5 {L.md5(PREREG)}")
    return last


# ---------------------------------------------------------------- workers
_W = {}


def init_worker(paths):
    """Each worker: fixed torch threads, deterministic algorithms, the arrays memory-mapped."""
    NN.torch_setup(cfg.REPL_THREADS)
    for k, p in paths.items():
        _W[k] = np.load(p, mmap_mode="r")


def wlog(s):
    """A progress line from a worker, appended to the log."""
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(s + "\n")


def job_A(a):
    """One arm-A fit: variant, H, seed index, training cut (last day whose return may enter), the decision days
    to score, epochs (the length of the temperature schedule), tag; optional stop (the epoch training stops at)
    and save_at (epochs whose weights score the days: scores becomes {epoch: scores}).
    Training decisions T0 .. cut - H - 2."""
    t = time.perf_counter()
    train_days = np.arange(L.T0, a["cut"] - (a["H"] + 2) + 1)
    inp = NN.Inputs(_W["inputs"], L.common_std(_W["common"], train_days), L.input_mask(a["variant"]))
    seed = L.seed_of("A", a["tag"], a["variant"], a["H"], a["seed"], a["cut"])
    save, snaps = tuple(a.get("save_at", ())), {}
    model, hist = NN.train_A(inp, _W["beta"], _W[f"C{a['H']}"], a["H"], train_days, seed, a["epochs"],
                             stop=a.get("stop"), save_at=save, snaps=snaps)
    days = np.arange(a["lo"], a["hi"] + 1)
    if save:
        sc = {}
        for ep in save:
            model.load_state_dict(snaps[ep])
            sc[ep] = NN.predict(model, inp, days).astype(np.float32)
    else:
        sc = NN.predict(model, inp, days).astype(np.float32)
    secs = time.perf_counter() - t
    wlog(f"  A {a['tag']} {a['variant']} H={a['H']} seed {a['seed'] + 1} cut {a['cut']}: {len(train_days)} days, "
         f"{len(hist)} epochs, loss {hist[0]:+.2f} -> {hist[-1]:+.2f}, {secs / 60:.1f} min")
    return dict(a, scores=sc, hist=hist, secs=secs, n_train=len(train_days))


def job_ppo(a):
    """PPO training of one seed on the decision days lo .. hi (episodes inside), budget env-days, from an
    initial state (or new networks), checkpoints every 10% of the budget (ckpt=True) or only at the end."""
    t = time.perf_counter()
    days = np.arange(a["lo"], a["hi"] + 1)
    inp = NN.Inputs(_W["inputs"], L.common_std(_W["common"], days), L.input_mask())
    env = NN.Env(inp, _W["beta"], _W["X"], _W["Rtot"], _W["sig"])
    tr = NN.PPOTrainer(env, L.seed_of("B", a["tag"], a["seed"]))
    if a.get("init"):
        st = torch.load(a["init"], weights_only=True)
        tr.pol.load_state_dict(st["pol"])
        tr.val.load_state_dict(st["val"])
    n_up = a["budget"] // STEP
    every = max(1, n_up // 10)
    rows, ckpts = [], []
    for u in range(n_up):
        buf, v_end = tr.rollout(a["lo"], a["hi"])
        st_, mr = tr.update(buf, v_end)
        rows.append(dict(tag=a["tag"], seed=a["seed"], update=u + 1, env_days=tr.env_days, mean_reward=mr, pg=st_[0],
                         value_loss=st_[1], entropy=st_[2], ratio_dev=st_[3]))
        save = (a["ckpt"] and (u + 1) % every == 0 and len(ckpts) < 10) or u == n_up - 1
        if save:
            p = CACHE / f"ppo_{a['tag']}_seed{a['seed'] + 1}_ck{len(ckpts) + 1:02d}.pt"
            torch.save(dict(pol=tr.pol.state_dict(), val=tr.val.state_dict(), env_days=tr.env_days,
                            lo=a["lo"], hi=a["hi"]), p)
            ckpts.append(str(p))
        if (u + 1) % max(1, n_up // 20) == 0:
            wlog(f"  B {a['tag']} seed {a['seed'] + 1}: update {u + 1}/{n_up}, mean reward (x100) "
                 f"{np.mean([r['mean_reward'] for r in rows[-max(1, n_up // 20):]]):+.4f}, entropy {st_[2]:.1f}, "
                 f"{(time.perf_counter() - t) / 60:.0f} min")
    return dict(a, rows=rows, ckpts=ckpts, secs=time.perf_counter() - t)


def job_ppo_chain(a):
    """The yearly fine-tunings of arm B, one after the other: model Y = model Y-1 trained 20% of the budget more
    on the decision days T0 .. cut(Y-1) - 2. Returns the path of each year's model."""
    out, init, rows = {}, a["init"], []
    for y, cut in a["cuts"]:
        r = job_ppo(dict(tag=f"{a['tag']}{y}", seed=a["seed"], lo=L.T0, hi=cut - 2, budget=a["budget"],
                         init=init, ckpt=False))
        init = r["ckpts"][-1]
        out[y] = init
        rows += r["rows"]
    return dict(a, models=out, rows=rows)


LIMIT = {}                                            # phase -> seconds (twice the step-0 estimate)


def run_pool(paths, jobs, log, phase=None):
    """The jobs on REPL_WORKERS spawned processes; results in any order. Stop rule on the times: if the phase
    runs past twice its step-0 estimate, the workers are terminated and the run stops (to ask Fede)."""
    ctx = mp.get_context("spawn")
    out = []
    t0 = time.perf_counter()
    limit = LIMIT.get(phase)
    if limit:
        log(f"  phase {phase}: {len(jobs)} jobs, stop if it runs past {limit / 3600:.2f} h (twice the estimate)")
    with ctx.Pool(cfg.REPL_WORKERS, initializer=init_worker, initargs=(paths,)) as pool:
        it = pool.imap_unordered(_dispatch, jobs, chunksize=1)
        while len(out) < len(jobs):
            try:
                r = it.next(timeout=60)
            except mp.TimeoutError:
                if limit and time.perf_counter() - t0 > limit:
                    pool.terminate()
                    log(f"STOP: phase {phase} past twice its estimate ({(time.perf_counter() - t0) / 3600:.2f} h); "
                        f"{len(out)} of {len(jobs)} jobs done")
                    raise SystemExit(f"phase {phase} past twice its estimate: stop and ask")
                continue
            out.append(r)
            log(f"  phase {phase}: {len(out)}/{len(jobs)} jobs done, {(time.perf_counter() - t0) / 60:.0f} min")
    return out


def _dispatch(a):
    return {"A": job_A, "ppo": job_ppo, "chain": job_ppo_chain}[a["kind"]](a)


# ---------------------------------------------------------------- evaluation
class Ev:
    """Books and series of one data set (arrays from the cache, memmaps)."""
    def __init__(self, arr, Xo=None):
        self.a = arr
        self.X, self.Rtot, self.beta = arr["X"], arr["Rtot"], arr["beta"]
        self.Xo = Xo

    def book(self, S, dec, band, K=L.K_MAIN):
        H, P, nn_ = L.build_book(np.asarray(S, float), np.asarray(self.beta[dec], float), K, band)
        return H, P, nn_

    def series(self, H, dec, lo, hi, timings=("a", "b")):
        out = {}
        for tm in timings:
            if tm == "a":
                out[tm] = L.book_series(H, dec, self.X, self.Rtot, 1, lo, hi)
            elif tm == "b":
                out[tm] = L.book_series(H, dec, self.X, self.Rtot, 2, lo, hi)
            else:
                Xo = np.where(np.isfinite(self.Xo), self.Xo, self.X)      # outside the test: close to close
                out[tm] = L.book_series(H, dec, Xo, Xo + (np.asarray(self.Rtot) - np.asarray(self.X)), 2, lo, hi)
        return out

    def val_net(self, H, dec, lo, hi):
        return L.sharpe(L.net(self.series(H, dec, lo, hi, ("b",))["b"]))


def positions_in(P, dec, first_dec):
    """Positions entered on decision days >= first_dec, with their duration in trading days. If no position is
    entered in that period (a book that never changes), the positions still open on first_dec instead."""
    d = P.copy()
    d["dec_in"] = dec[np.minimum(d.j_in.to_numpy(), len(dec) - 1)]
    out = d[d.dec_in >= first_dec]
    if len(out) == 0:
        j0 = int(np.searchsorted(dec, first_dec))
        out = d[d.j_out.to_numpy() > j0]
    return out


def duration_stats(P):
    d = P.days.to_numpy(float)
    if len(d) == 0:
        return dict(n=0, median=np.nan, mean=np.nan, q25=np.nan, q75=np.nan, censored=0)
    return dict(n=len(d), median=float(np.median(d)), mean=float(d.mean()), q25=float(np.percentile(d, 25)),
                q75=float(np.percentile(d, 75)), censored=int(P.censored.sum()))


def decay_curve(H, dec, Rtot, rf, first_dec, last_dec, hmax=40, borrow=L.BORROW):
    """G_h(t), h = 1..40: the basket chosen on decision day t (after the band) frozen, executed at the close of
    t+1, held to the close of t+1+h, net of 2 bp in and out and of the borrowing fee; t from first_dec to the last
    decision with a full 40-day horizon (and <= last_dec). Returns G (n, 40) and the decision days."""
    D = Rtot.shape[0]
    j = np.flatnonzero((dec >= first_dec) & (dec <= min(last_dec, D - 2 - hmax)))
    Hj, tj = H[j], dec[j]
    gS = np.clip(-Hj, 0, None).sum(1)
    G = np.empty((len(j), hmax))
    for h in range(1, hmax + 1):
        C = L.forward_cum(np.asarray(Rtot), rf, h)
        G[:, h - 1] = (Hj * C[tj]).sum(1) - 2 * L.COST_BP / 1e4 - borrow * h / L.YEAR * gS
    return G, tj


def share_after_5(G, rng, block=21, reps=2000):
    """F = (G20 - G5) / G20 of the mean curve, and its moving-block bootstrap 95% interval (blocks of 21
    decision days, 2,000 repetitions)."""
    m = G.mean(0)
    F = (m[19] - m[4]) / m[19]
    idx = L.block_bootstrap_idx(len(G), block, reps, rng)
    g5 = G[:, 4][idx].mean(1)
    g20 = G[:, 19][idx].mean(1)
    Fb = (g20 - g5) / g20
    return float(F), float(np.percentile(Fb, 2.5)), float(np.percentile(Fb, 97.5)), float(m[4]), float(m[19])


def ridge_fit(Z, y, alpha):
    """Closed-form ridge without intercept on standardised features: (Z'Z/n + alpha I)^-1 Z'y/n."""
    n = len(y)
    A = Z.T @ Z / n + alpha * np.eye(Z.shape[1])
    return np.linalg.solve(A, Z.T @ y / n)


def sig_target(arr, H, days):
    """Per-stock target of the signature model: the H-day buy-and-hold excess return from the close of t+1 (the
    stock part of R_t(H)), minus beta times that of the equally weighted portfolio, demeaned across stocks."""
    C = np.asarray(arr[f"C{H}"][days], float)
    b = np.asarray(arr["beta"][days], float)
    y = C - b * C.mean(1, keepdims=True)
    return y - y.mean(1, keepdims=True)


SIG_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def sig_scores(sigF, arr, H, train_days, score_days, alpha):
    """Scores of the linear model on the 28 signature terms fitted on the training days."""
    Z = np.asarray(sigF[train_days], float).reshape(-1, sigF.shape[2])
    y = sig_target(arr, H, train_days).reshape(-1)
    ok = np.isfinite(y)
    beta_ = ridge_fit(Z[ok], y[ok], alpha)
    return np.asarray(sigF[score_days], float) @ beta_


def summary_row(name, s, extra=None):
    """Sharpe ratios and trading statistics of one series (dict of gross, turnover, short)."""
    n2 = L.net(s)
    p = L.perf(n2)
    mdd, ldd = L.drawdowns(n2)
    row = dict(strategy=name, sharpe_net=p["sharpe"], mu_net=p["mu"], sigma_net=p["sigma"],
               t_net=L.tstat(n2), sharpe_gross=L.sharpe(s["gross"]), mu_gross=L.perf(s["gross"])["mu"],
               sharpe_net_0bp=L.sharpe(L.net(s, 0.0, L.BORROW)), sharpe_net_5bp=L.sharpe(L.net(s, 5.0, L.BORROW)),
               sharpe_net_borrow25=L.sharpe(L.net(s, L.COST_BP, 0.025)),
               turnover=float(np.mean(s["turnover"])), short=float(np.mean(s["short"])),
               cum_net=float(np.sum(n2)), max_dd=mdd, longest_dd_days=ldd, days=len(n2))
    if extra:
        row.update(extra)
    return row


def daily_frame(name, tm, s, dates=None):
    d = pd.DataFrame(dict(strategy=name, timing=tm, day=s["day"], gross=s["gross"], turnover=s["turnover"],
                          short=s["short"], net=L.net(s)))
    if dates is not None:
        d.insert(0, "date", dates[s["day"]])
    return d


# ---------------------------------------------------------------- shared pieces of steps 2 and 3
def select_bands(ev, name, cands, dec, v_lo, v_hi, rows_val, K=L.K_MAIN):
    """Every (configuration, band) of a strategy on the validation days (net (b), 2 bp, 0.5% borrow); returns the
    best (ties: the first in the order given, smaller bands first)."""
    best = None
    for key, S in cands.items():
        for band in L.BANDS:
            H, P, nn_ = ev.book(S, dec, band, K)
            v = ev.val_net(H, dec, v_lo, v_hi)
            rows_val.append(dict(strategy=name, config=str(key), band=band, val_net_b=v, dollar_neutral_days=nn_))
            if best is None or v > best["val"]:
                best = dict(val=v, key=key, band=band, H=H, P=P, neutral=nn_)
    return best


def load_policy(path):
    """Policy and value networks of a checkpoint."""
    st = torch.load(path, weights_only=True)
    f_in = st["pol"]["net.l1.weight"].shape[1]
    pol, val = NN.Policy(f_in), NN.ValueNet(f_in, len(L.COMMON_COLS))
    pol.load_state_dict(st["pol"])
    val.load_state_dict(st["val"])
    pol.eval()
    val.eval()
    return pol, val


def greedy_val(ckpt_paths, ev, inp, dec_v, v_lo, v_hi, rows_val, name="B"):
    """Arm B candidates: each (seed, checkpoint) run greedily on the validation decisions; net (b) Sharpe.
    Returns the best (ties: the first seed, then the earlier checkpoint)."""
    best = None
    env = NN.Env(inp, ev.beta, ev.X, ev.Rtot, ev.a["sig"])
    for seed in sorted(ckpt_paths):
        for k, p in enumerate(ckpt_paths[seed]):
            pol, val = load_policy(p)
            H, pos = NN.run_greedy(lambda t: (pol, val), env, dec_v)
            v = ev.val_net(H, dec_v, v_lo, v_hi)
            rows_val.append(dict(strategy=name, config=f"seed{seed + 1}_ck{k + 1:02d}", band=-1, val_net_b=v,
                                 dollar_neutral_days=np.nan))
            if best is None or v > best["val"]:
                best = dict(val=v, key=f"seed{seed + 1}_ck{k + 1:02d}", path=p, seed=seed, ck=k + 1)
    return best


def loss_curves(resA, epochs):
    """In-sample loss of every epoch of the arm-A fits, with the temperature of the epoch."""
    return pd.DataFrame([dict(H=r["H"], seed=r["seed"] + 1, epoch=e + 1,
                              T=NN.T_START * (NN.T_END / NN.T_START) ** (e / max(epochs - 1, 1)), loss=v)
                         for r in resA for e, v in enumerate(r["hist"])])


def positions_table(pos):
    P = pd.DataFrame(pos, columns=["stock", "side", "j_in", "j_out", "censored"])
    P["days"] = P.j_out - P.j_in
    return P


def random_set(ev, dec, L_mean, n_books, seed, K=L.K_MAIN):
    """n_books random books (5 + 5 random names, each replaced with probability 1 / L a day) over the decisions."""
    rng = np.random.default_rng(seed)
    beta = np.asarray(ev.beta[dec], float)
    return [L.random_book(beta, K, L_mean, rng) for _ in range(n_books)]


def sim_indices(D):
    """Simulated years of 252 days: training years 1-8, validation 9-11, test 12-20 and the days after."""
    y8 = 8 * L.SIM_YEAR - 1
    return dict(cut=y8, v_lo=8 * L.SIM_YEAR, v_hi=11 * L.SIM_YEAR - 1, te_lo=11 * L.SIM_YEAR, te_hi=D - 1)


# ---------------------------------------------------------------- step 2: the simulated market
def step2(log, nB, epochs, prepare_fn):
    """The gate: every strategy on the simulated market, training years 1-8, choices on 9-11, test 12-20."""
    t_start = time.perf_counter()
    prereg_committed(log)
    P = L.real_panel()
    D, N = P["X"].shape
    del P
    sim = L.simulate_market(D, N, L.seed_of("simulator"))
    old = np.load(CACHE / "sim_truth.npz")
    same = np.array_equal(old["e"], sim["e"]) and np.array_equal(old["mr"], sim["mr"])
    log(f"simulated market: {D} days x {N} stocks, same draws as step 0: {same}")
    if not same:
        raise SystemExit("simulated market differs from step 0: stop")
    t = time.perf_counter()
    Qs, Bs, eps = L.EXP33.residual_pass(sim["r"], L.EXP33.Spec(), log)
    del Qs, Bs
    paths, F = prepare_fn("sim", sim["r"], sim["r"].copy(), None, eps, None, None, log)
    del F
    sigF = L.signature_features(eps, np.load(paths["sig"]), range(L.T0, D))
    np.save(CACHE / "sim_sigF.npy", sigF)
    del eps, sigF
    log(f"residuals, features, signature: {(time.perf_counter() - t) / 60:.1f} min")
    ix = sim_indices(D)
    oracle = L.oracle_scores(sim)
    del sim
    arr = {k: np.load(p, mmap_mode="r") for k, p in paths.items()}
    ev = Ev(arr)
    dec = np.arange(ix["v_lo"], D - 1)                       # decisions 2016 .. D-2
    v_lo, v_hi = ix["v_lo"] + 2, ix["v_hi"]                  # validation return days of timing (b)
    te_lo, te_hi = ix["te_lo"], ix["te_hi"]
    first_te = te_lo - 2                                     # first decision of a (b) test return

    # ---- training: 12 arm-A fits, then 3 PPO seeds (checkpoints every 10%)
    t = time.perf_counter()
    save = a_save(epochs)
    jobs = [dict(kind="A", variant="full", H=H, seed=s, cut=ix["cut"], lo=int(dec[0]), hi=int(dec[-1]),
                 epochs=epochs, save_at=save, tag="sim") for H in L.HORIZONS for s in range(cfg.REPL_SEEDS)]
    jobs += [dict(kind="ppo", tag="sim", seed=s, lo=L.T0, hi=ix["cut"] - 2, budget=nB, ckpt=True)
             for s in range(cfg.REPL_SEEDS)]
    log(f"training: {len([j for j in jobs if j['kind'] == 'A'])} arm-A fits ({epochs} epochs, kept at {save}), "
        f"{cfg.REPL_SEEDS} PPO seeds x {nB:,} env-days, on {cfg.REPL_WORKERS} workers")
    out = run_pool(paths, jobs, log, "sim_train")
    t_train = time.perf_counter() - t
    resA = [r for r in out if r["kind"] == "A"]
    resB = sorted([r for r in out if r["kind"] == "ppo"], key=lambda r: r["seed"])
    pd.DataFrame([dict(H=r["H"], seed=r["seed"] + 1, n_train=r["n_train"], loss_first=r["hist"][0],
                       loss_last=r["hist"][-1], **{f"loss_ep{e}": r["hist"][e - 1] for e in save},
                       minutes=r["secs"] / 60) for r in resA]).to_csv(RES / "sim_A_fits.csv", index=False)
    loss_curves(resA, epochs).to_csv(RES / "sim_A_loss.csv", index=False)
    pd.DataFrame([row for r in resB for row in r["rows"]]).to_csv(RES / "sim_ppo_train.csv", index=False)
    json.dump({str(r["seed"]): r["ckpts"] for r in resB}, open(CACHE / "sim_ppo_ckpts.json", "w"))
    log(f"training done: {t_train / 60:.0f} min")

    # ---- validation (years 9-11) and the books over validation + test
    rows_val, best = [], {}
    best["oracle"] = select_bands(ev, "oracle", {"oracle": oracle[dec]}, dec, v_lo, v_hi, rows_val)
    best["rev20"] = select_bands(ev, "rev20", {"rev20": -np.asarray(arr["c20"][dec])}, dec, v_lo, v_hi, rows_val)
    candA = {(H, ep): NN.zmean([r["scores"][ep] for r in sorted(resA, key=lambda r: r["seed"]) if r["H"] == H])
             for H in L.HORIZONS for ep in save}
    best["A"] = select_bands(ev, "A", candA, dec, v_lo, v_hi, rows_val)
    HA, EA = best["A"]["key"]
    tr_sig = np.arange(L.T0, ix["cut"] - (HA + 2) + 1)
    sigF = np.load(CACHE / "sim_sigF.npy", mmap_mode="r")
    candS = {a: sig_scores(sigF, arr, HA, tr_sig, dec, a) for a in SIG_ALPHAS}
    best["sig"] = select_bands(ev, "sig", candS, dec, v_lo, v_hi, rows_val)
    inp_tr = NN.Inputs(arr["inputs"], L.common_std(arr["common"], np.arange(L.T0, ix["cut"] - 1)), L.input_mask())
    ck = {r["seed"]: r["ckpts"] for r in resB}
    dec_v = np.arange(ix["v_lo"], v_hi - 2 + 1)
    bB = greedy_val(ck, ev, inp_tr, dec_v, v_lo, v_hi, rows_val)
    pol, val = load_policy(bB["path"])
    envB = NN.Env(inp_tr, ev.beta, ev.X, ev.Rtot, arr["sig"])
    HB, posB = NN.run_greedy(lambda t: (pol, val), envB, dec)
    best["B"] = dict(val=bB["val"], key=bB["key"], band=-1, H=HB, P=positions_table(posB), neutral=np.nan)
    pd.DataFrame(rows_val).to_csv(RES / "sim_validation.csv", index=False)
    log("validation (net b, years 9-11): " + "; ".join(
        f"{k} {b['val']:+.2f} ({b['key']}, band {b['band']})" for k, b in best.items()))

    # ---- test (years 12-20+)
    summ, daily, dur = [], [], {}
    S = {}
    for k, b in best.items():
        S[k] = ev.series(b["H"], dec, te_lo, te_hi)
        dur[k] = duration_stats(positions_in(b["P"], dec, first_te))
        for tm in ("a", "b"):
            summ.append(summary_row(k, S[k][tm], dict(timing=tm, config=str(b["key"]), band=b["band"],
                                                      val_net_b=b["val"],
                                                      **{f"hold_{q}": v for q, v in dur[k].items()})))
            daily.append(daily_frame(k, tm, S[k][tm]))
    # random books with the mean holding of each arm
    randG = {}
    for arm in ("A", "B"):
        Lm = dur[arm]["mean"]
        books = random_set(ev, dec, Lm, 100, L.seed_of("random_sim", arm))
        sh = np.array([L.sharpe(L.net(ev.series(Hr, dec, te_lo, te_hi, ("b",))["b"])) for Hr in books])
        armsh = [r for r in summ if r["strategy"] == arm and r["timing"] == "b"][0]["sharpe_net"]
        summ.append(dict(strategy=f"random_L{arm}", timing="b", sharpe_net=float(np.mean(sh)),
                         sharpe_net_median=float(np.median(sh)), sharpe_net_p95=float(np.percentile(sh, 95)),
                         hold_mean=Lm, arm_percentile=float(np.mean(sh < armsh) * 100)))
        randG[arm] = books
    T = pd.DataFrame(summ)
    T.to_csv(RES / "sim_summary.csv", index=False)
    pd.concat(daily, ignore_index=True).to_parquet(RES / "sim_daily.parquet", index=False)

    # ---- the gate
    # t > 3; Sharpe above the sparse reversal's (Ledoit-Wolf on the daily net (b) series, diff > 0, two-sided
    # p < 0.01); median holding >= 5 days. The oracle share is descriptive (decided before the preregistration).
    orc = float(T[(T.strategy == "oracle") & (T.timing == "b")].sharpe_net.iloc[0])
    rev_sh = float(T[(T.strategy == "rev20") & (T.timing == "b")].sharpe_net.iloc[0])
    rev_b = L.net(S["rev20"]["b"])
    gate = []
    for arm in ("A", "B"):
        r = T[(T.strategy == arm) & (T.timing == "b")].iloc[0]
        lw = L.lw_test(L.net(S[arm]["b"]), rev_b)
        c1 = r.t_net > 3
        c2 = lw["diff"] > 0 and lw["p"] < GATE_P
        c3 = dur[arm]["median"] >= 5
        gate.append(dict(arm=arm, sharpe_net_b=r.sharpe_net, t_net_b=r.t_net, rev20_sharpe_net_b=rev_sh,
                         lw_diff=lw["diff"], lw_se=lw["se"], lw_p=lw["p"], median_hold=dur[arm]["median"],
                         t_gt_3=bool(c1), beats_rev20=bool(c2), median_hold_ge_5=bool(c3),
                         passes=bool(c1 and c2 and c3), oracle_sharpe_net_b=orc,
                         oracle_share=r.sharpe_net / orc if orc != 0 else np.nan))
    pd.DataFrame(gate).to_csv(RES / "sim_gate.csv", index=False)

    # ---- weeks: decay curves
    rf0 = np.zeros(D)
    wrows, curves = [], []
    rng = np.random.default_rng(L.seed_of("bootstrap_sim"))
    for k in ("A", "B", "rev20", "oracle", "sig"):
        G, tj = decay_curve(best[k]["H"], dec, arr["Rtot"], rf0, first_te, te_hi)
        F_, lo95, hi95, g5, g20 = share_after_5(G, rng)
        wrows.append(dict(strategy=k, F=F_, F_lo95=lo95, F_hi95=hi95, G5=g5, G20=g20, days=len(G),
                          **{f"hold_{q}": v for q, v in dur[k].items()}))
        curves += [dict(strategy=k, h=h + 1, G=float(G[:, h].mean())) for h in range(G.shape[1])]
    for arm in ("A", "B"):
        Gs = decay_curve_set(randG[arm], dec, arr["Rtot"], rf0, first_te, te_hi)
        F_, lo95, hi95, g5, g20 = share_after_5(Gs, rng)
        wrows.append(dict(strategy=f"random_L{arm}", F=F_, F_lo95=lo95, F_hi95=hi95, G5=g5, G20=g20, days=len(Gs),
                          note="mean over the 100 random books, day by day"))
        curves += [dict(strategy=f"random_L{arm}", h=h + 1, G=float(Gs[:, h].mean())) for h in range(Gs.shape[1])]
    pd.DataFrame(wrows).to_csv(RES / "sim_weeks.csv", index=False)
    pd.DataFrame(curves).to_csv(RES / "sim_decay.csv", index=False)

    # ---- printout
    log("\nsimulated test (years 12-20+), net (b) 2 bp + 0.5% borrow:")
    for r in T[T.timing == "b"].itertuples():
        if r.strategy.startswith("random"):
            log(f"  {r.strategy:<10} mean {r.sharpe_net:+.2f}, median {r.sharpe_net_median:+.2f}, 95th pct "
                f"{r.sharpe_net_p95:+.2f}; arm percentile {r.arm_percentile:.0f}")
        else:
            log(f"  {r.strategy:<10} Sharpe {r.sharpe_net:+.2f}, t {r.t_net:+.1f}, gross {r.sharpe_gross:+.2f}, "
                f"turnover {r.turnover:.3f}; holding median {r.hold_median:.0f}, mean {r.hold_mean:.1f} days")
    for r in wrows:
        log(f"  weeks {r['strategy']:<10} F = {r['F']:+.2f} [{r['F_lo95']:+.2f}, {r['F_hi95']:+.2f}], "
            f"G5 {100 * r['G5']:+.3f}%, G20 {100 * r['G20']:+.3f}%")
    for g in gate:
        log(f"  gate {g['arm']}: t {g['t_net_b']:+.1f} (> 3 {g['t_gt_3']}), Sharpe {g['sharpe_net_b']:+.2f} vs reversal "
            f"{g['rev20_sharpe_net_b']:+.2f}: diff {g['lw_diff']:+.2f}, LW p {g['lw_p']:.2g} ({g['beats_rev20']}), "
            f"median holding {g['median_hold']:.0f} (>= 5 {g['median_hold_ge_5']}) -> "
            f"{'PASSES' if g['passes'] else 'does not pass'}; oracle {g['oracle_sharpe_net_b']:+.2f}, "
            f"share {g['oracle_share']:.2f} (descriptive)")
    log(f"step 2 done: {(time.perf_counter() - t_start) / 60:.0f} min")
    return gate


def year_bounds(dates):
    """First and last panel index of every calendar year."""
    y = dates.year.to_numpy()
    return {int(v): (int(np.flatnonzero(y == v)[0]), int(np.flatnonzero(y == v)[-1])) for v in np.unique(y)}


def deflated(n2, trials_annual):
    """Deflated Sharpe ratio (exp32's deflated_sharpe) of a daily net series against the validation trials."""
    r = np.asarray(n2, float)
    sr = r.mean() / r.std()
    z = (r - r.mean()) / r.std()
    g3, g4 = float((z ** 3).mean()), float((z ** 4).mean())
    tr = np.asarray(trials_annual, float) / math.sqrt(L.YEAR)
    tr = tr[np.isfinite(tr)]
    dsr, sr0 = L.EXP32.deflated_sharpe(sr, tr, len(r), g3, g4)
    return dsr, sr0 * math.sqrt(L.YEAR), len(tr)


# ---------------------------------------------------------------- step 3: the real data
def step3(log, nB, epochs, prepare_fn, gate):
    """Validation 2014-2016 (training to 2013), stop rules, yearly retraining, test 2017-2025, descriptives."""
    t_start = time.perf_counter()
    prereg_committed(log)
    runA, runB = bool(gate["A"]), bool(gate["B"])
    log(f"arms on the real data (simulated gate): A {runA}, B {runB}")
    P = L.real_panel()
    dates, X, R, rf, names = P["dates"], P["X"], P["R"], P["rf"], P["names"]
    D, N = X.shape
    t = time.perf_counter()
    Qr, Br, eps = L.EXP33.residual_pass(X, L.EXP33.Spec(), log)
    del Qr, Br
    Y = pd.read_parquet(L.YAHOO_PARQUET)
    yh = L.yahoo_arrays(dates, names, Y)
    slope = L.treasury_slope(dates)
    paths, F = prepare_fn("real", X, R, rf, eps, yh, slope, log)
    del F, yh
    sigF = L.signature_features(eps, np.load(paths["sig"]), range(L.T0, D))
    np.save(CACHE / "real_sigF.npy", sigF)
    del eps, sigF
    log(f"residuals, features, signature: {(time.perf_counter() - t) / 60:.1f} min")
    yb = year_bounds(dates)
    c13, v0, c16 = yb[2013][1], yb[2014][0], yb[2016][1]
    test_lo, test_hi = yb[2017][0], D - 1
    assert dates[test_lo] == pd.Timestamp("2017-01-03")
    # timing (c): exp42's open-to-open excess returns and its table of stocks (rows test_lo .. test_hi)
    E42 = L._load(L.EXP42_PY, "exp42_open_execution")
    dc = E42.data_check(dict(dates=dates, R=R, names=names, rf=rf, D=D, N=N, test_lo=test_lo, test_hi=test_hi),
                        Y, log, write=False)
    del Y
    acc42 = pd.read_csv(L.EXP42_CHECK).accepted.to_numpy(bool)       # exp42's table of stocks (335 accepted)
    same42 = bool(not dc["stop"] and np.array_equal(np.asarray(dc["accepted"], bool), acc42))
    log(f"timing (c): exp42's check recomputed, {int(np.sum(dc['accepted']))} stocks accepted; stop rule passed and "
        f"same stocks as exp42's data_check.csv ({int(acc42.sum())}): {same42}")
    if not same42:
        raise SystemExit("timing (c): exp42's stock table not reproduced: stop")
    arr = {k: np.load(p, mmap_mode="r") for k, p in paths.items()}
    ev = Ev(arr, dc["Xo"])
    dec = np.arange(v0, D - 1)                               # decisions 2014-01-02 .. D-2
    v_lo, v_hi = v0 + 2, c16                                 # validation return days of (b)
    first_te = test_lo - 2
    jdec = lambda t: int(t - v0)                              # row of decision day t in dec
    log(f"validation decisions from {dates[v0].date()}, (b) returns {dates[v_lo].date()} .. {dates[v_hi].date()}; "
        f"test {dates[test_lo].date()} .. {dates[test_hi].date()} ({test_hi - test_lo + 1} days)")

    # ---- phase 1: fits for the validation (training to 2013-12-31)
    t = time.perf_counter()
    save = a_save(epochs)
    jobs = []
    if runA:
        jobs += [dict(kind="A", variant="full", H=H, seed=s, cut=c13, lo=v0, hi=c16, epochs=epochs, save_at=save,
                      tag="val") for H in L.HORIZONS for s in range(cfg.REPL_SEEDS)]
    if runB:
        sim_ck = json.load(open(CACHE / "sim_ppo_ckpts.json"))
        jobs += [dict(kind="ppo", tag="real", seed=s, lo=L.T0, hi=c13 - 2, budget=nB, ckpt=True,
                      init=sim_ck[str(s)][-1]) for s in range(cfg.REPL_SEEDS)]
    out = run_pool(paths, jobs, log, "real_val") if jobs else []
    resA = [r for r in out if r["kind"] == "A"]
    resB = sorted([r for r in out if r["kind"] == "ppo"], key=lambda r: r["seed"])
    log(f"phase 1 (validation fits): {(time.perf_counter() - t) / 60:.0f} min")
    fits = [dict(phase="val", variant=r["variant"], H=r["H"], seed=r["seed"] + 1, cut=str(dates[r["cut"]].date()),
                 n_train=r["n_train"], epochs_run=len(r["hist"]), loss_first=r["hist"][0], loss_last=r["hist"][-1],
                 **{f"loss_ep{e}": r["hist"][e - 1] for e in save}, minutes=r["secs"] / 60) for r in resA]
    if resA:
        loss_curves(resA, epochs).to_csv(RES / "A_loss.csv", index=False)
    ppo_rows = [row for r in resB for row in r["rows"]]

    # ---- validation 2014-2016
    rows_val, best = [], {}
    dv = np.arange(v0, c16 + 1)                               # decisions scored by the validation models
    best["rev20"] = select_bands(ev, "rev20", {"rev20": -np.asarray(arr["c20"][dv])}, dv, v_lo, v_hi, rows_val)
    if runA:
        candA = {(H, ep): NN.zmean([r["scores"][ep] for r in sorted(resA, key=lambda r: r["seed"]) if r["H"] == H])
                 for H in L.HORIZONS for ep in save}
        best["A"] = select_bands(ev, "A", candA, dv, v_lo, v_hi, rows_val)
        HA, EA = best["A"]["key"]
    else:
        HA = EA = None
    sigF = np.load(CACHE / "real_sigF.npy", mmap_mode="r")
    # the signature model takes arm A's H (if arm A is not run: its own choice of H, declared)
    Hs = (HA,) if HA is not None else L.HORIZONS
    candS = {(h, a): sig_scores(sigF, arr, h, np.arange(L.T0, c13 - (h + 2) + 1), dv, a) for h in Hs for a in SIG_ALPHAS}
    best["sig"] = select_bands(ev, "sig", candS, dv, v_lo, v_hi, rows_val)
    if runB:
        inp13 = NN.Inputs(arr["inputs"], L.common_std(arr["common"], np.arange(L.T0, c13 - 1)), L.input_mask())
        bB = greedy_val({r["seed"]: r["ckpts"] for r in resB}, ev, inp13, np.arange(v0, c16 - 2 + 1), v_lo, v_hi,
                        rows_val)
        best["B"] = dict(val=bB["val"], key=bB["key"], band=-1, path=bB["path"], seed=bB["seed"])
    V = pd.DataFrame(rows_val)
    V.to_csv(RES / "validation.csv", index=False)
    rev_val = best["rev20"]["val"]
    opens = {arm: (arm in best and best[arm]["val"] > rev_val) for arm in ("A", "B")}
    log(f"validation (net b, 2014-2016): reversal {rev_val:+.3f} (band {best['rev20']['band']}); "
        + "; ".join(f"{k} {b['val']:+.3f} ({b['key']}, band {b['band']})" for k, b in best.items() if k != "rev20")
        + f"; opens the test: {opens}")

    # ---- phase 2: yearly retraining (and arm A's ablations, trained once to 2016)
    t = time.perf_counter()
    jobs = []
    years = list(range(2017, 2026))
    if opens["A"]:
        # the epoch chosen in validation: same schedule of T as the 100-epoch fit, training stops at epoch EA
        jobs += [dict(kind="A", variant="full", H=HA, seed=s, cut=yb[y - 1][1], lo=yb[y][0],
                      hi=min(yb[y][1], D - 2), epochs=epochs, stop=EA, tag=f"test{y}") for y in years
                 for s in range(cfg.REPL_SEEDS)]
        jobs += [dict(kind="A", variant=v, H=HA, seed=s, cut=c16, lo=test_lo, hi=D - 2, epochs=epochs, stop=EA,
                      tag="abl") for v in ("nograph", "nomicro") for s in range(cfg.REPL_SEEDS)]
    if opens["B"]:
        jobs = [dict(kind="chain", tag="ft", seed=best["B"]["seed"], init=best["B"]["path"], budget=int(0.2 * nB) // STEP * STEP,
                     cuts=[(y, yb[y - 1][1]) for y in years])] + jobs
    out2 = run_pool(paths, jobs, log, "real_test") if jobs else []
    log(f"phase 2 (yearly retraining): {(time.perf_counter() - t) / 60:.0f} min")
    fits += [dict(phase=r["tag"], variant=r["variant"], H=r["H"], seed=r["seed"] + 1, cut=str(dates[r["cut"]].date()),
                  n_train=r["n_train"], epochs_run=len(r["hist"]), loss_first=r["hist"][0], loss_last=r["hist"][-1],
                  minutes=r["secs"] / 60) for r in out2 if r["kind"] == "A"]
    chain = [r for r in out2 if r["kind"] == "chain"]
    if chain:
        ppo_rows += chain[0]["rows"]
    pd.DataFrame(fits).to_csv(RES / "fits_A.csv", index=False)
    pd.DataFrame(ppo_rows).to_csv(RES / "ppo_train.csv", index=False)

    # ---- the test books, 2017-2025 (decisions of 2014-2016 from the validation models, then year by year)
    books = {}
    S_rev = -np.asarray(arr["c20"][dec])
    books["rev20"] = (*ev.book(S_rev, dec, best["rev20"]["band"])[:2], best["rev20"]["band"])
    if opens["A"]:
        S_A = np.full((len(dec), N), np.nan)
        S_A[:len(dv)] = candA[(HA, EA)]
        for y in years:
            sc = NN.zmean([r["scores"] for r in sorted(out2, key=lambda r: r["seed"])
                           if r["kind"] == "A" and r["tag"] == f"test{y}"])
            S_A[jdec(yb[y][0]):jdec(min(yb[y][1], D - 2)) + 1] = sc
        assert np.isfinite(S_A).all()
        books["A"] = (*ev.book(S_A, dec, best["A"]["band"])[:2], best["A"]["band"])
    hS, aS = best["sig"]["key"]
    S_sig = np.full((len(dec), N), np.nan)
    S_sig[:len(dv)] = candS[(hS, aS)]
    for y in years:
        dy = np.arange(yb[y][0], min(yb[y][1], D - 2) + 1)
        S_sig[jdec(dy[0]):jdec(dy[-1]) + 1] = sig_scores(sigF, arr, hS, np.arange(L.T0, yb[y - 1][1] - (hS + 2) + 1),
                                                         dy, aS)
    books["sig"] = (*ev.book(S_sig, dec, best["sig"]["band"])[:2], best["sig"]["band"])
    if opens["B"]:
        models = {2016: best["B"]["path"], **chain[0]["models"]}
        cache_m = {}

        def model_by_day(t):
            y = max(2016, int(dates[t].year))
            if y not in cache_m:
                st = torch.load(models[y], weights_only=True)
                pol, val = load_policy(models[y])
                cache_m[y] = (pol, val, NN.Inputs(arr["inputs"], L.common_std(arr["common"],
                                                                             np.arange(st["lo"], st["hi"] + 1)),
                                                  L.input_mask()))
            return cache_m[y]
        envB = NN.Env(model_by_day(v0)[2], ev.beta, ev.X, ev.Rtot, arr["sig"])
        HB, posB = NN.run_greedy(model_by_day, envB, dec)
        books["B"] = (HB, positions_table(posB), -1)

    # ---- series, durations, random books
    S, dur, summ, daily = {}, {}, [], []
    trials = {k: V[V.strategy == k].val_net_b.to_numpy() for k in V.strategy.unique()}
    for k, (H, Pk, band) in books.items():
        S[k] = ev.series(H, dec, test_lo, test_hi, ("a", "b", "c"))
        dur[k] = duration_stats(positions_in(Pk, dec, first_te))
        for tm in ("a", "b", "c"):
            dsr, sr0, nt = deflated(L.net(S[k][tm]), trials.get(k, []))
            summ.append(summary_row(k, S[k][tm], dict(timing=tm, band=band, val_net_b=best[k]["val"],
                                                      config=str(best[k]["key"]), dsr=dsr, dsr_sr0=sr0, dsr_trials=nt,
                                                      **{f"hold_{q}": v for q, v in dur[k].items()})))
            daily.append(daily_frame(k, tm, S[k][tm], dates))
    rand = {}
    for arm in ("A", "B"):
        if arm not in books:
            continue
        Lm = dur[arm]["mean"]
        rb = random_set(ev, dec, Lm, 100, L.seed_of("random_real", arm))
        sh = np.array([L.sharpe(L.net(ev.series(Hr, dec, test_lo, test_hi, ("b",))["b"])) for Hr in rb])
        armsh = [r for r in summ if r["strategy"] == arm and r["timing"] == "b"][0]["sharpe_net"]
        summ.append(dict(strategy=f"random_L{arm}", timing="b", sharpe_net=float(np.mean(sh)),
                         sharpe_net_median=float(np.median(sh)), sharpe_net_p95=float(np.percentile(sh, 95)),
                         hold_mean=Lm, arm_percentile=float(np.mean(sh < armsh) * 100)))
        rand[arm] = rb
    # descriptive: K = 3, 10, 15, 20 for arm A (same scores, same band); the ablations (book from 2017)
    if "A" in books:
        for K in (3, 10, 15, 20):
            HK, PK, _ = ev.book(S_A, dec, best["A"]["band"], K)
            for tm in ("a", "b", "c"):
                s_ = ev.series(HK, dec, test_lo, test_hi, (tm,))[tm]
                summ.append(summary_row(f"A_K{K}", s_, dict(timing=tm, band=best["A"]["band"])))
                daily.append(daily_frame(f"A_K{K}", tm, s_, dates))
        dab = np.arange(test_lo, D - 1)
        for v in ("nograph", "nomicro"):
            sc = NN.zmean([r["scores"] for r in sorted(out2, key=lambda r: r["seed"])
                           if r["kind"] == "A" and r["tag"] == "abl" and r["variant"] == v])
            Hv, Pv, _ = ev.book(sc, dab, best["A"]["band"])
            for tm in ("a", "b", "c"):
                s_ = ev.series(Hv, dab, test_lo, test_hi, (tm,))[tm]
                summ.append(summary_row(f"A_{v}", s_, dict(timing=tm, band=best["A"]["band"],
                                                            note="trained once to 2016, book from 2017-01-03")))
                daily.append(daily_frame(f"A_{v}", tm, s_, dates))
    T = pd.DataFrame(summ)
    T.to_csv(RES / "summary.csv", index=False)
    pd.concat(daily, ignore_index=True).to_parquet(RES / "daily.parquet", index=False)

    # ---- holdings of the arms in the test
    hold = []
    for k in ("A", "B"):
        if k in books:
            H = books[k][0]
            for j in np.flatnonzero(dec >= first_te):
                for i in np.flatnonzero(H[j] != 0):
                    hold.append(dict(strategy=k, decision_date=dates[dec[j]], stock=names[i], side=int(np.sign(H[j, i])),
                                     weight=float(H[j, i])))
            Pk = positions_in(books[k][1], dec, first_te)
            Pk = Pk.assign(strategy=k, stock_name=[names[i] for i in Pk.stock], date_in=dates[Pk.dec_in.to_numpy()])
            Pk.to_csv(RES / f"positions_{k}.csv", index=False)
    if hold:
        pd.DataFrame(hold).to_parquet(RES / "holdings.parquet", index=False)

    # ---- main test: arm minus sparse reversal, net (b), Ledoit-Wolf, Holm m = 2
    rev_n = L.net(S["rev20"]["b"])
    tests, ps = [], []
    for arm in ("A", "B"):
        if arm in books:
            lw = L.lw_test(L.net(S[arm]["b"]), rev_n)
            tests.append(dict(part="main", arm=arm, opened=True, diff=lw["diff"], se=lw["se"], p=lw["p"]))
            ps.append(lw["p"])
        else:
            outcome = "does not pass the simulated gate" if not gate[arm] else "does not pass the validation"
            tests.append(dict(part="main", arm=arm, opened=False, outcome=outcome))
            ps.append(None)
    adj = L.holm(ps)
    for r, a_ in zip(tests, adj):
        r["p_holm"] = float(a_) if r["opened"] else np.nan
        r["success"] = bool(r["opened"] and r["diff"] > 0 and a_ < 0.05)
    for tm in ("a", "c"):                                      # descriptive: the same difference in (a) and (c)
        for arm in ("A", "B"):
            if arm in books:
                lw = L.lw_test(L.net(S[arm][tm]), L.net(S["rev20"][tm]))
                tests.append(dict(part=f"descriptive_{tm}", arm=arm, opened=True, diff=lw["diff"], se=lw["se"],
                                  p=lw["p"]))
    pd.DataFrame(tests).to_csv(RES / "tests.csv", index=False)

    # ---- years
    yrows = []
    for k in books:
        for tm in ("a", "b", "c"):
            s_ = S[k][tm]
            yy = dates[s_["day"]].year.to_numpy()
            n2 = L.net(s_)
            for y in np.unique(yy):
                m = yy == y
                yrows.append(dict(strategy=k, timing=tm, year=int(y), sharpe_net=L.sharpe(n2[m]),
                                  sharpe_gross=L.sharpe(s_["gross"][m]), cum_net=float(n2[m].sum())))
    pd.DataFrame(yrows).to_csv(RES / "years.csv", index=False)

    # ---- weeks
    rng = np.random.default_rng(L.seed_of("bootstrap_real"))
    wrows, curves = [], []
    for k in [k for k in ("A", "B", "rev20", "sig") if k in books]:
        G, tj = decay_curve(books[k][0], dec, arr["Rtot"], rf, first_te, test_hi)
        F_, lo95, hi95, g5, g20 = share_after_5(G, rng)
        wrows.append(dict(strategy=k, F=F_, F_lo95=lo95, F_hi95=hi95, G5=g5, G20=g20, days=len(G),
                          **{f"hold_{q}": v for q, v in dur[k].items()}))
        curves += [dict(strategy=k, h=h + 1, G=float(G[:, h].mean())) for h in range(G.shape[1])]
    for arm, rb in rand.items():
        Gs = decay_curve_set(rb, dec, arr["Rtot"], rf, first_te, test_hi)
        F_, lo95, hi95, g5, g20 = share_after_5(Gs, rng)
        wrows.append(dict(strategy=f"random_L{arm}", F=F_, F_lo95=lo95, F_hi95=hi95, G5=g5, G20=g20, days=len(Gs),
                          note="mean over the 100 random books, day by day"))
        curves += [dict(strategy=f"random_L{arm}", h=h + 1, G=float(Gs[:, h].mean())) for h in range(Gs.shape[1])]
    pd.DataFrame(wrows).to_csv(RES / "weeks.csv", index=False)
    pd.DataFrame(curves).to_csv(RES / "decay.csv", index=False)

    # ---- regimes: terciles of the market volatility and of the dispersion, thresholds on the training days
    com = np.asarray(arr["common"])
    rrows = []
    for c, name in ((0, "vol20"), (1, "disp20")):
        thr = np.nanpercentile(com[L.T0:c13 + 1, c], [100 / 3, 200 / 3])
        for k in [k for k in ("A", "B", "rev20") if k in books]:
            s_ = S[k]["b"]
            v = com[s_["dec"], c]
            g = np.digitize(v, thr)
            n2 = L.net(s_)
            for q in range(3):
                m = g == q
                rrows.append(dict(regime=name, tercile=q + 1, low=[-np.inf, *thr][q], high=[*thr, np.inf][q],
                                  strategy=k, days=int(m.sum()), sharpe_net=L.sharpe(n2[m]) if m.sum() > 2 else np.nan))
    pd.DataFrame(rrows).to_csv(RES / "regimes.csv", index=False)

    # ---- printout
    log("\ntest 2017-2025, net 2 bp + 0.5% borrow:")
    for r in T.itertuples():
        if str(r.strategy).startswith("random"):
            log(f"  {r.strategy:<12} (b) mean {r.sharpe_net:+.2f}, median {r.sharpe_net_median:+.2f}, 95th "
                f"{r.sharpe_net_p95:+.2f}; arm percentile {r.arm_percentile:.0f}")
        else:
            log(f"  {r.strategy:<12} ({r.timing}) net {r.sharpe_net:+.2f}, gross {r.sharpe_gross:+.2f}, turnover "
                f"{r.turnover:.3f}")
    for r in tests:
        if r.get("opened"):
            log(f"  {r['part']} {r['arm']}: diff {r['diff']:+.3f}, p {r['p']:.4f}, p Holm {r.get('p_holm', np.nan):.4f}")
        else:
            log(f"  {r['part']} {r['arm']}: not opened ({r['outcome']})")
    for r in wrows:
        log(f"  weeks {r['strategy']:<10} F = {r['F']:+.2f} [{r['F_lo95']:+.2f}, {r['F_hi95']:+.2f}]")
    log(f"step 3 done: {(time.perf_counter() - t_start) / 60:.0f} min")


def decay_curve_set(books, dec, Rtot, rf, first_dec, last_dec, hmax=40):
    """The mean over several books of G_h(t), day by day (forward returns computed once per h)."""
    D = Rtot.shape[0]
    j = np.flatnonzero((dec >= first_dec) & (dec <= min(last_dec, D - 2 - hmax)))
    tj = dec[j]
    G = np.zeros((len(j), hmax))
    for h in range(1, hmax + 1):
        C = L.forward_cum(np.asarray(Rtot), rf, h)[tj]
        for Hb in books:
            Hj = Hb[j]
            G[:, h - 1] += (Hj * C).sum(1) - 2 * L.COST_BP / 1e4 - L.BORROW * h / L.YEAR * np.clip(-Hj, 0, None).sum(1)
    return G / len(books)
