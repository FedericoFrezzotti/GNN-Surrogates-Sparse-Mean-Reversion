"""exp49 (extra, post-thesis): deep RL agents on the real data. P = exp46's arm
B (PPO) with three times its budget; S = SAC with continuous weights inside the
5 + 5 book; A1 = exp46's arm A trained once to 2016 and frozen. Separate from
the thesis (tag consegna-17-11).

    python -I -B extra/exp49_rl_agents/exp49_rl_agents.py --check    # step 0: checks and times
    python -I -B extra/exp49_rl_agents/exp49_rl_agents.py --run      # step 2: simulator, real data, test

Everything it writes stays in extra/exp49_rl_agents/ (results/) and in the cache
folder %TEMP%/exp49_cache (checkpoints, never committed). exp46's cache
(%TEMP%/exp46_cache) and results are read only.
"""
import sys
sys.dont_write_bytecode = True

import os, pathlib, time, argparse, datetime, platform, math
import multiprocessing as mp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import scipy
import scipy.stats
import torch

import lib49 as Z

L, NN, R46 = Z.L, Z.NN, Z.R46
cfg = Z.cfg
ROOT = Z.ROOT
RES, CACHE, CACHE46 = Z.RES, Z.CACHE, Z.CACHE46
RES46 = Z.EXP46_DIR / "results"
RAM_MIN = 3 * 2 ** 30                                  # bytes of free memory needed to start a long phase


def header(log, mode):
    head = L.git("rev-parse", "HEAD")
    tag = L.git("rev-parse", "--verify", "--quiet", f"{L.TAG}^{{commit}}")
    log("=" * 100)
    log(f"exp49 --{mode}  {datetime.datetime.now().isoformat(timespec='seconds')}  ({platform.node()})")
    log(f"HEAD {head}; tag {L.TAG}: {'exists, ' + tag if tag else 'MISSING'}")
    log(f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}, "
        f"torch {torch.__version__}; torch threads per process {cfg.REPL_THREADS}, workers {cfg.REPL_WORKERS}; "
        f"cores {os.cpu_count()}; BLAS threads default")
    if not tag:
        raise SystemExit(f"tag {L.TAG} not found: stop")
    return head, tag


def ram_line(log, what):
    free, total = Z.free_ram()
    top = ", ".join(f"{n} {mb / 1024:.1f}" for n, mb in Z.top_memory(6))
    log(f"free RAM {what}: {free / 2 ** 30:.2f} GiB of {total / 2 ** 30:.2f} GiB; largest (private GiB): {top}")
    return free


def files_read():
    """Every file exp49 reads (md5 logged): data, the code it imports, exp46's results and cache."""
    ex = ROOT / "experiments"
    code = [ROOT / "config.py", ex / "exp32_residual_ltr.py", ex / "exp33_gpz_replication.py", ex / "exp33b_addendum.py",
            ex / "exp34_cost_aware.py", L.EXP42_PY, ROOT / "src" / "data_io.py", ROOT / "src" / "features.py",
            ROOT / "src" / "diagnostics.py", Z.EXP46_DIR / "lib46.py", Z.EXP46_DIR / "nets46.py",
            Z.EXP46_DIR / "run46.py", Z.EXP46_DIR / "preregistration.md", Z.EXP46_DIR / "README.md"]
    data = [cfg.PRICES_PKL, cfg.YIELDS_CSV, L.YAHOO_PARQUET, L.EXP42_CHECK]
    res46 = [RES46 / f for f in ("daily.parquet", "summary.csv", "tests.csv", "validation.csv", "regimes.csv",
                                 "weeks.csv", "years.csv", "sim_summary.csv", "sim_daily.parquet", "sim_gate.csv",
                                 "sim_validation.csv", "sim_ppo_train.csv")]
    cache = sorted(CACHE46.glob("real_*.npy")) + sorted(CACHE46.glob("sim_*.npy")) + \
        sorted(CACHE46.glob("ppo_sim_seed*_ck*.pt")) + [CACHE46 / "sim_ppo_ckpts.json", CACHE46 / "sim_truth.npz"]
    return code + data + res46 + cache


# ---------------------------------------------------------------- step 0, point 2: exp46 reproduced
def a_jobs(dates, D):
    """exp46's arm-A fits behind its test series: H = 20, stopped at epoch 25 of the 100-epoch schedule (the same
    weights as the epoch-25 snapshot of the validation fits), the validation fits (training to 2013) and the yearly
    fits 2017 .. 2025, with exp46's tags and seeds."""
    yb = R46.year_bounds(dates)
    c13, v0, c16 = yb[2013][1], yb[2014][0], yb[2016][1]
    jobs = [dict(kind="A", variant="full", H=20, seed=s, cut=c13, lo=v0, hi=c16, epochs=100, stop=25, tag="val")
            for s in range(cfg.REPL_SEEDS)]
    jobs += [dict(kind="A", variant="full", H=20, seed=s, cut=yb[y - 1][1], lo=yb[y][0], hi=min(yb[y][1], D - 2),
                  epochs=100, stop=25, tag=f"test{y}") for y in range(2017, 2026) for s in range(cfg.REPL_SEEDS)]
    return jobs


def series_gap(s, old):
    """Max abs gap of gross, turnover, short and net against exp46's daily rows (same days)."""
    o = old.sort_values("day")
    same_days = np.array_equal(o.day.to_numpy(), s["day"])
    g = {c: float(np.max(np.abs(o[c].to_numpy() - (L.net(s) if c == "net" else s[c])))) if same_days else np.inf
         for c in ("gross", "turnover", "short", "net")}
    return same_days, g


def reproduce46(P, A, Xo, resA, log):
    """The test series of exp46's sparse reversal, arm A and signature model, rebuilt from exp46's cache (arm A
    retrained), against exp46's results/daily.parquet in (a), (b), (c)."""
    dates = P["dates"]
    D = len(dates)
    yb = R46.year_bounds(dates)
    c13, v0, c16 = yb[2013][1], yb[2014][0], yb[2016][1]
    test_lo, test_hi = yb[2017][0], D - 1
    dec = np.arange(v0, D - 1)
    dv = np.arange(v0, c16 + 1)
    jdec = lambda t: int(t - v0)
    ev = R46.Ev(A, Xo)
    old = pd.read_parquet(RES46 / "daily.parquet")
    S = {"rev20": (-np.asarray(A["c20"][dec]), 50)}
    SA = np.full((len(dec), A["X"].shape[1]), np.nan)
    by = lambda tag: sorted([r for r in resA if r["tag"] == tag], key=lambda r: r["seed"])
    SA[:len(dv)] = NN.zmean([r["scores"] for r in by("val")])
    for y in range(2017, 2026):
        SA[jdec(yb[y][0]):jdec(min(yb[y][1], D - 2)) + 1] = NN.zmean([r["scores"] for r in by(f"test{y}")])
    assert np.isfinite(SA).all()
    S["A"] = (SA, 25)
    sigF = np.load(CACHE46 / "real_sigF.npy", mmap_mode="r")
    arrS = dict(C20=A["C20"], beta=A["beta"])
    SS = np.full_like(SA, np.nan)
    SS[:len(dv)] = R46.sig_scores(sigF, arrS, 20, np.arange(L.T0, c13 - 22 + 1), dv, 0.01)
    for y in range(2017, 2026):
        dy = np.arange(yb[y][0], min(yb[y][1], D - 2) + 1)
        SS[jdec(dy[0]):jdec(dy[-1]) + 1] = R46.sig_scores(sigF, arrS, 20, np.arange(L.T0, yb[y - 1][1] - 22 + 1), dy,
                                                          0.01)
    S["sig"] = (SS, 50)
    rows, ok = [], True
    for k, (sc, band) in S.items():
        H, Pk, _ = ev.book(sc, dec, band)
        ser = ev.series(H, dec, test_lo, test_hi, ("a", "b", "c"))
        for tm in ("a", "b", "c"):
            same, g = series_gap(ser[tm], old[(old.strategy == k) & (old.timing == tm)])
            good = same and max(g.values()) < 1e-10
            ok &= good
            rows.append(dict(part="reproduction", strategy=k, timing=tm, band=band, same_days=same,
                             **{f"gap_{c}": v for c, v in g.items()}, sharpe_net=L.sharpe(L.net(ser[tm])), holds=good))
    log("exp46 reproduced from its cache (arm A retrained, 30 fits), test 2017-2025 vs exp46's daily.parquet: "
        + "; ".join(f"{r['strategy']} ({r['timing']}) net Sharpe {r['sharpe_net']:+.4f}, max gap "
                    f"{max(r[c] for c in r if c.startswith('gap_')):.1e}" for r in rows) + f" -> {ok}")
    return rows, ok


def reload_B_sim(log):
    """exp46's chosen arm B (seed 1, checkpoint 10, simulator) reloaded and played greedily: validation (years 9-11)
    and simulated test (years 12-20+), against exp46's sim_validation.csv, sim_summary.csv, sim_daily.parquet."""
    As = Z.load_arrays(Z.paths46("sim"))
    D = As["X"].shape[0]
    ix = R46.sim_indices(D)
    ev = R46.Ev(As)
    inp_tr = NN.Inputs(As["inputs"], L.common_std(As["common"], np.arange(L.T0, ix["cut"] - 1)), L.input_mask())
    pol, val = R46.load_policy(CACHE46 / "ppo_sim_seed1_ck10.pt")
    v_lo, v_hi = ix["v_lo"] + 2, ix["v_hi"]
    t = time.perf_counter()
    dec_v = np.arange(ix["v_lo"], v_hi - 2 + 1)
    Hv, _ = NN.run_greedy(lambda t_: (pol, val), NN.Env(inp_tr, ev.beta, ev.X, ev.Rtot, As["sig"]), dec_v)
    v = ev.val_net(Hv, dec_v, v_lo, v_hi)
    dec = np.arange(ix["v_lo"], D - 1)
    HB, posB = NN.run_greedy(lambda t_: (pol, val), NN.Env(inp_tr, ev.beta, ev.X, ev.Rtot, As["sig"]), dec)
    ser = ev.series(HB, dec, ix["te_lo"], ix["te_hi"])
    secs = time.perf_counter() - t
    sv = pd.read_csv(RES46 / "sim_validation.csv")
    v_old = float(sv[(sv.strategy == "B") & (sv.config == "seed1_ck10")].val_net_b.iloc[0])
    ss = pd.read_csv(RES46 / "sim_summary.csv")
    sd = pd.read_parquet(RES46 / "sim_daily.parquet")
    rows, ok = [], True
    for tm in ("a", "b"):
        sh = L.sharpe(L.net(ser[tm]))
        sh_old = float(ss[(ss.strategy == "B") & (ss.timing == tm)].sharpe_net.iloc[0])
        same, g = series_gap(ser[tm], sd[(sd.strategy == "B") & (sd.timing == tm)])
        good = same and max(g.values()) < 1e-10 and abs(sh - sh_old) < 1e-10
        ok &= good
        rows.append(dict(part="B_sim_reload", item=f"test_{tm}", value=sh, exp46=sh_old, same_days=same,
                         **{f"gap_{c}": x for c, x in g.items()}, holds=good))
    good = abs(v - v_old) < 1e-10
    ok &= good
    rows.append(dict(part="B_sim_reload", item="validation_b", value=v, exp46=v_old, holds=good))
    log(f"exp46's arm B (seed 1, checkpoint 10) reloaded on the simulator: validation net (b) {v:+.4f} (exp46 "
        f"{v_old:+.4f}); test net (b) {rows[1]['value']:+.4f} (exp46 {rows[1]['exp46']:+.4f}), (a) {rows[0]['value']:+.4f}; "
        f"daily series max gap {max(max(r[c] for c in r if c.startswith('gap_')) for r in rows[:2]):.1e}; "
        f"{secs:.0f} s -> {ok}")
    return rows, ok


# ---------------------------------------------------------------- step 0, point 4: SAC checks
def check_logp(log):
    """SAC's log-probability with the tanh (squash_sample, softplus form) against direct computations in float64:
    (1) scipy's normal log-density of u plus 2 log cosh(u) (= -log(1 - tanh(u)^2)); (2) the density of the action
    itself by the change of variables, u = atanh(a / 3), minus log(1 - y^2); (3) torch.distributions (Normal +
    TanhTransform) at y = a / 3."""
    rng = np.random.default_rng(Z.seed49("check_logp"))
    g_cosh, g_atanh, g_torch, g32 = 0.0, 0.0, 0.0, 0.0
    for _ in range(50):
        N = 345
        mu = rng.normal(0, 1, N)
        ls = rng.uniform(-2.0, 0.0, N)
        eps = rng.normal(0, 1, N)
        a, lp = Z.squash_sample(torch.tensor(mu), torch.tensor(ls), torch.tensor(eps))
        u = mu + np.exp(ls) * eps
        g_cosh = max(g_cosh, abs(float(lp) - float(np.sum(scipy.stats.norm.logpdf(u, mu, np.exp(ls))
                                                           + 2.0 * np.log(np.cosh(u))))))
        y = a.numpy() / Z.SAC["scale"]
        g_atanh = max(g_atanh, abs(float(lp) - float(np.sum(scipy.stats.norm.logpdf(np.arctanh(y), mu, np.exp(ls))
                                                             - np.log1p(-y * y)))))
        dist = torch.distributions.TransformedDistribution(
            torch.distributions.Normal(torch.tensor(mu), torch.tensor(ls).exp()),
            [torch.distributions.transforms.TanhTransform()])
        g_torch = max(g_torch, abs(float(lp) - float(dist.log_prob(torch.tensor(y)).sum())))
        _, lp32 = Z.squash_sample(torch.tensor(mu, dtype=torch.float32), torch.tensor(ls, dtype=torch.float32),
                                  torch.tensor(eps, dtype=torch.float32))
        g32 = max(g32, abs(float(lp32) - float(lp)))
    ok = max(g_cosh, g_atanh, g_torch) < 1e-6
    log(f"SAC log-probability (345 stocks, 50 draws, float64) vs direct computations: normal density + 2 log cosh "
        f"{g_cosh:.1e}; change of variables from the action (atanh) {g_atanh:.1e}; torch.distributions {g_torch:.1e} "
        f"-> {ok}; float32 vs float64 {g32:.1e} (descriptive)")
    return [dict(part="sac_logp", item="vs_logcosh_float64", value=g_cosh, holds=g_cosh < 1e-6),
            dict(part="sac_logp", item="vs_change_of_variables_atanh_float64", value=g_atanh, holds=g_atanh < 1e-6),
            dict(part="sac_logp", item="vs_torch_distributions_float64", value=g_torch, holds=g_torch < 1e-6),
            dict(part="sac_logp", item="float32_vs_float64", value=g32)], ok


def loop_book_S(a, beta, k):
    """Independent day-by-day version of SAC's book: sorting (score, index) tuples, softmax with math.exp, weighted
    betas, scaling."""
    N = len(a)
    longs = [i for _, i in sorted((-a[i], i) for i in range(N))][:k]
    shorts = [i for _, i in sorted((a[i], i) for i in range(N)) if i not in longs][:k]
    mL = max(a[i] for i in longs)
    mS = max(-a[i] for i in shorts)
    eL = {i: math.exp(a[i] - mL) for i in longs}
    eS = {i: math.exp(-a[i] - mS) for i in shorts}
    sL, sS = sum(eL.values()), sum(eS.values())
    bl = sum(eL[i] / sL * beta[i] for i in longs)
    bs = sum(eS[i] / sS * beta[i] for i in shorts)
    if bl < L.BETA_MIN or bs < L.BETA_MIN:
        gl = gs = 0.5
    else:
        gl, gs = bs / (bl + bs), bl / (bl + bs)
    w = [0.0] * N
    for i in longs:
        w[i] = gl * eL[i] / sL
    for i in shorts:
        w[i] = -gs * eS[i] / sS
    return np.array(w), longs, shorts


def check_book_S(log):
    """SAC's book and environment against independent loops, on synthetic scores (float16, with ties), betas (some
    days dollar-neutral) and returns: the weights (numpy and torch) against loop_book_S; the env rewards against
    lib46.book_series (drift, timing (b)) and exp46's loop_series (2 bp, 0.5% borrow); the days held against a count
    of the consecutive days with the same stock on the same side."""
    rng = np.random.default_rng(Z.seed49("check_book"))
    n, N, k = 400, 60, Z.K
    a = np.zeros((n, N))
    z = rng.normal(size=N)
    for j in range(n):
        z = 0.9 * z + 0.45 * rng.normal(size=N)
        a[j] = 3 * np.tanh(z)
    a[::7, :12] = 3.0                                     # saturated scores: ties broken by the index
    a16 = a.astype(np.float16)
    beta = rng.uniform(-0.2, 1.6, (n + 300, N)).astype(np.float32)
    beta[150:170] -= 1.0
    Xr = rng.normal(0, 0.01, (n + 300, N))
    Xr[0] = np.nan
    Rtot = Xr + 1e-4
    dec = np.arange(100, 100 + n)
    env = Z.EnvS(None, beta, Xr, Rtot)
    st = env.reset(dec[0])
    H, rew, gw, gt, neutral = np.zeros((n, N)), np.zeros(n), 0.0, 0.0, 0
    days_env = []
    for j, t in enumerate(dec):
        w_loop, lg, sh = loop_book_S(a16[j].astype(np.float64), beta[t].astype(np.float64), k)
        at_, bt_ = torch.tensor(a16[j].astype(np.float64))[None], torch.tensor(beta[t].astype(np.float64))[None]
        wt = Z.book_torch(at_, bt_)
        wst = Z.book_torch(at_, bt_, st_T=0.3)            # straight-through: the same values
        st, r, info = env.step(st, a16[j])
        H[j], rew[j] = info["w"], r
        neutral += info["neutral"]
        gw = max(gw, float(np.abs(info["w"] - w_loop).max()))
        gt = max(gt, float(np.abs(wt.numpy()[0] - info["w"]).max()), float(np.abs(wst.numpy() - wt.numpy()).max()))
        assert list(st["idx"][:k]) == lg and list(st["idx"][k:]) == sh
        days_env.append({(int(i), 1 if q < k else -1): int(d) for q, (i, d) in enumerate(zip(st["idx"], st["days"]))})
    # days held: consecutive decisions with the same stock on the same side, counted backwards
    gd = 0
    for j in range(n):
        for (i, sd), d in days_env[j].items():
            c = 0
            while j - c >= 0 and np.sign(H[j - c, i]) == sd and H[j - c, i] != 0:
                c += 1
            gd = max(gd, abs(c - d))
    lo, hi = 110, 480
    s = L.book_series(H, dec, Xr, Rtot, 2, lo, hi)
    lp = L.loop_series(H, dec, Xr, Rtot, 2, lo, hi, L.COST_BP, L.BORROW)
    keep = (dec + 2 >= lo) & (dec + 2 <= hi)
    g1 = float(np.abs(L.net(s) - rew[keep]).max())
    g2 = float(np.abs(lp[:, 3] - rew[keep]).max())
    g3 = float(max(np.abs(s["gross"] - lp[:, 0]).max(), np.abs(s["turnover"] - lp[:, 1]).max()))
    ok = gw < 1e-10 and gt < 1e-10 and g1 < 1e-10 and g2 < 1e-10 and gd == 0
    log(f"SAC book vs independent loop (400 days, 60 stocks, float16 scores with ties, {neutral} dollar-neutral days): "
        f"weights {gw:.1e}, torch weights {gt:.1e}; env rewards vs book_series (drift, b) {g1:.1e}, vs exp46's loop "
        f"{g2:.1e}; days held max gap {gd} -> {ok}")
    return [dict(part="sac_book", item="weights_vs_loop", value=gw, holds=gw < 1e-10),
            dict(part="sac_book", item="torch_weights_vs_numpy", value=gt, holds=gt < 1e-10),
            dict(part="sac_book", item="env_reward_vs_book_series", value=g1, holds=g1 < 1e-10),
            dict(part="sac_book", item="env_reward_vs_exp46_loop", value=g2, holds=g2 < 1e-10),
            dict(part="sac_book", item="book_series_vs_loop_gross_turnover", value=g3),
            dict(part="sac_book", item="days_held_max_gap", value=gd, holds=gd == 0),
            dict(part="sac_book", item="dollar_neutral_days", value=neutral)], ok


def toy_market(seed, D=3000, N=8, phi=0.5, sd=0.01):
    """N stocks whose level is an AR(1) with known phi; the return of day d is the change of the level; feature 0 is
    the level in units of its stationary sd, features 1-2 noise; betas 1, no risk-free."""
    rng = np.random.default_rng(seed)
    sd_stat = sd / math.sqrt(1 - phi * phi)
    x = np.zeros((D, N))
    x[0] = rng.normal(0, sd_stat, N)
    for t in range(1, D):
        x[t] = phi * x[t - 1] + rng.normal(0, sd, N)
    X = np.full((D, N), np.nan)
    X[1:] = np.diff(x, axis=0)
    store = np.zeros((D, N, 3), np.float32)
    store[:, :, 0] = x / sd_stat
    store[:, :, 1:] = rng.normal(size=(D, N, 2))
    return dict(store=store, common=np.zeros((D, 1), np.float32), beta=np.ones((D, N), np.float32), X=X,
                Rtot=X.copy(), z=x / sd_stat, phi=phi)


def check_toy(log, budget=160_000, st_T="default"):
    """SAC on the toy market with a known solution: K = 1 per side, no costs; with timing (b) the expected return of
    stock i from the decision at t is -phi (1 - phi) x_i,t, so the best book is long the lowest level and short the
    highest (the oracle). SAC trained on decisions 30 .. 1990, played greedily on 2000 .. 2997, against the oracle and
    random books on the same days. st_T: the actor's gradient through the book (None: the hard book of the prompt;
    a number: straight-through at that temperature)."""
    mk = toy_market(Z.seed49("toy"))
    inp = NN.Inputs(mk["store"], mk["common"], np.ones(4, bool))
    env = Z.EnvS(inp, mk["beta"], mk["X"], mk["Rtot"], k=1)
    cb, bb, sT = L.COST_BP, L.BORROW, Z.SAC["st_T"]
    L.COST_BP, L.BORROW = 0.0, 0.0                        # the toy has no costs (restored below)
    if st_T != "default":
        Z.SAC["st_T"] = st_T
    tag = "hard book" if Z.SAC["st_T"] is None else f"straight-through T = {Z.SAC['st_T']}"
    try:
        t0 = time.perf_counter()
        tr = Z.SACTrainer(env, Z.seed49("toy_sac"))
        rows = tr.train(30, 1990, budget, ckpt=False)
        secs = time.perf_counter() - t0
        days = np.arange(2000, 2997)
        res = {}
        rng = np.random.default_rng(Z.seed49("toy_random"))
        for name in ("sac", "oracle", "random"):
            st = env.reset(days[0])
            r_, same = [], []
            for t in days:
                if name == "sac":
                    a16 = Z.greedy_actions(tr.actor, inp, st, env)
                elif name == "oracle":
                    a16 = (-mk["z"][t]).astype(np.float16)
                else:
                    a16 = rng.uniform(-3, 3, env.N).astype(np.float16)
                iL, iS = Z.select_sides(a16.astype(np.float64), 1)
                same.append(int(iL[0]) == int(np.argmin(mk["z"][t])) and int(iS[0]) == int(np.argmax(mk["z"][t])))
                st, r, _ = env.step(st, a16)
                r_.append(Z.REWARD_SCALE * r)
            res[name] = (float(np.mean(r_)), float(np.mean(same)))
    finally:
        L.COST_BP, L.BORROW, Z.SAC["st_T"] = cb, bb, sT
    ratio = res["sac"][0] / res["oracle"][0]
    ok = ratio >= 0.9
    log(f"SAC toy, {tag} (8 AR(1) stocks, phi 0.5, K = 1, no costs, {budget:,} env-days, {tr.updates} updates, {secs:.0f} s): "
        f"mean reward x100 SAC greedy {res['sac'][0]:+.4f} (same book as the oracle on {100 * res['sac'][1]:.1f}% of "
        f"the days), oracle {res['oracle'][0]:+.4f}, random {res['random'][0]:+.4f}; SAC / oracle {ratio:.3f} "
        f"(>= 0.9: {ok}); training reward first / last block {rows[0]['mean_reward']:+.4f} / {rows[-1]['mean_reward']:+.4f}, "
        f"alpha {rows[-1]['alpha']:.3g}, entropy {rows[-1]['ent']:.1f}")
    part = "sac_toy_hard" if tag == "hard book" else "sac_toy_st"
    out = [dict(part=part, item=f"{k_}_mean_reward_x100", value=v[0]) for k_, v in res.items()]
    out += [dict(part=part, item="sac_same_book_as_oracle_share", value=res["sac"][1]),
            dict(part=part, item="sac_over_oracle", value=ratio, holds=ok),
            dict(part=part, item="seconds", value=secs), dict(part=part, item="updates", value=tr.updates)]
    return out, ok, pd.DataFrame(rows).assign(run=part)


def check_buffer(A, c13, log, steps=40):
    """The replay buffer on the real data (training normalisation to 2013): 40 steps of the 16 environments; every
    stored transition rebuilt from the cache (state, next state, action, reward recomputed from the stored positions)
    against what the environment used and produced."""
    days = np.arange(L.T0, c13 - 2 + 1)
    inp = NN.Inputs(A["inputs"], L.common_std(A["common"], days), L.input_mask())
    env = Z.EnvS(inp, A["beta"], A["X"], A["Rtot"])
    tr = Z.SACTrainer(env, Z.seed49("check_buffer"))
    trace = []
    tr.train(L.T0, c13 - 2, Z.SAC["envs"] * steps, ckpt=False, fill_only=True, trace=trace)
    E = Z.SAC["envs"]
    g_s = g_ns = g_a = g_r = 0.0
    for q, (x, a16, rs, nxt) in enumerate(trace):
        for e in range(E):
            b = tr.buf.get(np.array([q * E + e]))
            xs = Z.state_np(inp, b["day"], b["idx"], b["w"], b["dh"], env.N)
            xn = Z.state_np(inp, b["nday"], b["nidx"], b["nw"], b["ndh"], env.N)
            ns = nxt[e]
            xn_env = Z.state_np(inp, [ns["t"]], ns["idx"][None], ns["w"][None], ns["days"][None], env.N)
            g_s = max(g_s, float(np.abs(xs[0] - x[e]).max()))
            g_ns = max(g_ns, float(np.abs(xn - xn_env).max()))
            g_a = max(g_a, float(np.abs(b["act"][0].astype(np.float64) - a16[e].astype(np.float64)).max()))
            # the reward again, from the stored day, positions and action only
            Hp = np.zeros(env.N)
            ok_ = b["idx"][0] >= 0
            Hp[b["idx"][0][ok_]] = b["w"][0][ok_]
            st0 = dict(t=int(b["day"][0]), idx=b["idx"][0], w=b["w"][0], days=b["dh"][0], Hprev=Hp, first=not ok_.any())
            _, r, _ = env.step(st0, b["act"][0])
            g_r = max(g_r, abs(float(np.float32(Z.REWARD_SCALE * r)) - float(b["rew"][0])))
    ok = g_s == 0 and g_ns == 0 and g_a == 0 and g_r == 0
    log(f"replay buffer on the real data ({len(trace) * E} transitions): state rebuilt from the cache {g_s:.1e}, next "
        f"state {g_ns:.1e}, action {g_a:.1e}, reward recomputed from the stored positions {g_r:.1e} -> exact {ok}; "
        f"buffer of {Z.SAC['buffer']:,} transitions takes "
        f"{sum(v.nbytes for v in vars(tr.buf).values() if isinstance(v, np.ndarray)) / 2 ** 20:.0f} MiB")
    return [dict(part="replay", item=f"max_gap_{n_}", value=v, holds=v == 0)
            for n_, v in (("state", g_s), ("next_state", g_ns), ("action", g_a), ("reward", g_r))], ok


# ---------------------------------------------------------------- step 0, point 5: look-ahead
def check_lookahead(P, A, Y, c13, log, n_days=20):
    """For 20 random days t (exp49's own draw): the panel cut at t (log prices to dates[t], trading_panel,
    risk-free, Yahoo and Treasury cut at dates[t]), the residuals of t-269 .. t and every feature of day t recomputed,
    against exp46's cached arrays (residuals, own features, graph, the 87 stored inputs, common features, betas,
    residual volatility, 20-day residual); then the 93 model inputs (normalised with the 2013 training constants) and
    the outputs of a random PPO policy and SAC actor on the empty book, from the cut panel and from the cache."""
    dates, names = P["dates"], P["names"]
    D = len(dates)
    lp_full = L.EXP34.load_prices()
    rng = np.random.default_rng(Z.seed49("lookahead"))
    days = np.sort(rng.choice(np.arange(L.T0, D), n_days, replace=False))
    train = np.arange(L.T0, c13 - 2 + 1)
    inp = NN.Inputs(A["inputs"], L.common_std(A["common"], train), L.input_mask())
    torch.manual_seed(Z.seed49("lookahead_nets"))
    pol = NN.Policy(inp.f_in).eval()
    actor = Z.Actor(inp.f_in + 2).eval()
    com_full = np.array(A["common"], float)
    rows, allok, worst = [], True, 0.0
    for t in days:
        tp = time.perf_counter()
        P2 = L.truncated_panel(lp_full, dates[t])
        assert len(P2["dates"]) == t + 1 and (P2["dates"] == dates[:t + 1]).all()
        eps2 = L.residuals_range(P2["X"], t - L.NB_LOOKBACK + 1, t)
        yh2 = L.yahoo_arrays(P2["dates"], names, Y, upto=dates[t])
        slope2 = L.treasury_slope(P2["dates"], upto=dates[t])
        f2 = L.features_day(t, P2["X"], eps2, yh2, slope2)
        own2 = f2["z"].astype(np.float32)
        row2 = np.zeros((len(names), L.N_STORE), np.float32)
        row2[:, :L.N_OWN] = own2
        row2[:, L.N_OWN:2 * L.N_OWN] = own2[f2["idx"].astype(np.int64)].mean(1)
        row2[:, 2 * L.N_OWN] = L.zscore_cs(f2["nbcorr"][:, None], flags=())[:, 0]
        g = {}
        g["residuals"] = float(np.max(np.abs(np.asarray(A["eps"][t - L.NB_LOOKBACK + 1:t + 1])
                                             - eps2[t - L.NB_LOOKBACK + 1:t + 1])))
        g["own"] = float(np.max(np.abs(np.asarray(A["own"][t]) - own2)))
        g["graph_idx_differs"] = float((np.asarray(A["nbidx"][t]) != f2["idx"]).sum())
        g["inputs87"] = float(np.max(np.abs(np.asarray(A["inputs"][t]) - row2)))
        for k_, v2, dt in (("common", f2["common"], float), ("beta", f2["beta"], np.float32),
                           ("sig", f2["sig"], np.float32), ("c20", f2["c20"], float)):
            u, v = np.asarray(A[k_][t], float), np.asarray(np.asarray(v2).astype(dt), float)
            g[k_] = float(np.max(np.abs(np.nan_to_num(u) - np.nan_to_num(v)))) \
                if np.array_equal(np.isnan(u), np.isnan(v)) else np.inf
        com2 = com_full.copy()
        com2[t] = f2["common"]
        cs2 = L.common_std(com2, train)
        x2 = np.concatenate([row2, np.broadcast_to(cs2[t][None, :], (len(names), cs2.shape[1]))], -1)[None]
        x1 = inp.np([t])
        g["model_inputs93"] = float(np.max(np.abs(x1 - x2)))
        pf = np.zeros((1, len(names), 2), np.float32)
        with torch.no_grad():
            s1 = pol.scores(torch.from_numpy(x1))[1].numpy()
            s2 = pol.scores(torch.from_numpy(np.ascontiguousarray(x2)))[1].numpy()
            m1 = actor(torch.from_numpy(np.concatenate([x1, pf], -1)))[0].numpy()
            m2 = actor(torch.from_numpy(np.concatenate([x2, pf], -1).astype(np.float32)))[0].numpy()
        g["ppo_scores"] = float(np.max(np.abs(s1 - s2)))
        g["sac_mean_action"] = float(np.max(np.abs(m1 - m2)))
        ok = all(v == 0 for v in g.values())
        allok &= ok
        worst = max(worst, max(g.values()))
        rows.append(dict(part="lookahead", day=int(t), date=str(dates[t].date()), exact=ok, **g))
        log(f"  look-ahead day {t} ({dates[t].date()}): {'exact' if ok else 'DIFFERENT'}; max gap {max(g.values()):.1e} "
            f"({time.perf_counter() - tp:.0f} s)")
    log(f"look-ahead check: {n_days} days, all exact {allok}, max gap {worst:.1e}")
    return rows, allok


# ---------------------------------------------------------------- step 0, point 6: times
def timings(A, c13, log):
    """P (from exp46's simulated checkpoint) and S on the real training days (decisions T0 .. 2013): env-days per
    second in this process and per worker with REPL_WORKERS in parallel."""
    lo, hi = L.T0, c13 - 2
    init = str(CACHE46 / "ppo_sim_seed1_ck10.pt")
    out = {}
    # P and S in this process
    Z.init_worker(None)
    Z._W.update(A)
    rp = Z.job_ppo_timing(dict(kind="ppo_timing", seed=0, n=3, lo=lo, hi=hi, init=init))
    out["P_single"] = rp["env_days"] / rp["secs"]
    log(f"P in this process: {rp['env_days']} env-days in {rp['secs']:.0f} s = {out['P_single']:.0f} env-days/s")
    rs = Z.job_sac_timing(dict(kind="sac_timing", seed=0, n=150, lo=lo, hi=hi))
    out["S_single"] = rs["env_days"] / rs["secs"]
    out["S_fill_single"] = Z.SAC["envs"] * Z.SAC["episode"] / rs["fill_secs"]
    log(f"S in this process: {rs['steps']} steps with one update each ({rs['env_days']} env-days) in {rs['secs']:.0f} s "
        f"= {out['S_single']:.1f} env-days/s ({rs['secs'] / rs['steps']:.3f} s per step); steps without update "
        f"{out['S_fill_single']:.0f} env-days/s")
    Z._W.clear()
    paths = Z.paths46("real")
    W = cfg.REPL_WORKERS
    t = time.perf_counter()
    res = Z.run_pool(paths, [dict(kind="ppo_timing", seed=s, n=2, lo=lo, hi=hi, init=init) for s in range(W)], log,
                     "timing_P")
    out["P_parallel"] = float(np.mean([r_["env_days"] / r_["secs"] for r_ in res]))
    log(f"P in {W} parallel workers: per worker {out['P_parallel']:.0f} env-days/s (wall {time.perf_counter() - t:.0f} s)")
    t = time.perf_counter()
    res = Z.run_pool(paths, [dict(kind="sac_timing", seed=s, n=150, lo=lo, hi=hi) for s in range(W)], log, "timing_S")
    out["S_parallel"] = float(np.mean([r_["env_days"] / r_["secs"] for r_ in res]))
    out["S_fill_parallel"] = float(np.mean([Z.SAC["envs"] * Z.SAC["episode"] / r_["fill_secs"] for r_ in res]))
    log(f"S in {W} parallel workers: per worker {out['S_parallel']:.1f} env-days/s with one update per step "
        f"({np.mean([r_['secs'] / r_['steps'] for r_ in res]):.3f} s per step; wall {time.perf_counter() - t:.0f} s)")
    return out


def estimate(tm, tA1, log):
    """Wall-clock hours of every phase on REPL_WORKERS workers, from the measured speeds; the S budget for ~5 hours
    of S in all (simulator 25% + real data 100% + fine-tuning 20% = 1.45 budgets of one seed per worker); the cuts in
    the order of the prompt if the total passes 16 hours."""
    vP, vS = tm["P_parallel"], tm["S_parallel"]
    # S budget: 1.45 x budget / vS = 5 h, a multiple of 160,000 env-days (so that 25%, 20% and 10% are whole blocks)
    bS = int(5 * 3600 * vS / 1.45 // 160_000 * 160_000)
    h = {}
    h["sim_S"] = Z.S_SIM_SHARE * bS / vS / 3600
    h["sim_P3"] = Z.P_BUDGET / vP / 3600
    h["sim_eval"] = 0.15
    h["real_P"] = Z.P_BUDGET / vP / 3600
    h["real_S"] = bS / vS / 3600
    h["validation"] = 0.15
    h["finetune"] = max(Z.FT_SHARE * Z.P_BUDGET / vP, Z.FT_SHARE * bS / vS) / 3600
    h["A1_fits"] = 2 * tA1 / 3600                     # 6 fits on 3 workers: 2 rounds
    h["test_descriptives"] = 0.5
    total = sum(h.values())
    cuts = []
    if total > 16:
        cuts.append("sim_P3")
    left = total - sum(h[c] for c in cuts)
    log("estimate (h): " + ", ".join(f"{k} {v:.2f}" for k, v in h.items()) + f"; total {total:.2f}; S budget "
        f"{bS:,} env-days per seed; cuts {cuts or 'none'} -> {left:.2f} h")
    return h, total, bS, cuts, left


def step0(log):
    t_start = time.perf_counter()
    head, tag = header(log, "check")
    Z.L.keep_awake()
    RES.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    NN.torch_setup(cfg.REPL_THREADS)
    free0 = ram_line(log, "at the start")
    rows = [dict(part="git", item="HEAD", value=head), dict(part="git", item=f"tag {L.TAG}", value=tag, holds=bool(tag)),
            dict(part="ram", item="free_GiB_start", value=free0 / 2 ** 30)]
    t = time.perf_counter()
    for p in files_read():
        m = L.md5(p)
        rows.append(dict(part="md5", item=str(p.relative_to(ROOT).as_posix()) if str(p).startswith(str(ROOT))
                         else f"%TEMP%/{p.parent.name}/{p.name}", value=m))
        log(f"md5 {rows[-1]['item']}: {m}")
    rows.append(dict(part="data", item="yahoo_md5_ok", value=L.md5(L.YAHOO_PARQUET) == L.YAHOO_MD5,
                     holds=L.md5(L.YAHOO_PARQUET) == L.YAHOO_MD5))
    log(f"md5 of {len(files_read())} files: {time.perf_counter() - t:.0f} s")
    allok = True

    # 2: exp46 reproduced from its cache
    P = L.real_panel()
    dates = P["dates"]
    D = len(dates)
    A = Z.load_arrays(Z.paths46("real"))
    gX = float(np.nanmax(np.abs(np.asarray(A["X"]) - P["X"])))
    gR = float(np.nanmax(np.abs(np.asarray(A["Rtot"]) - (P["X"] + P["rf"][:, None]))))
    okc = gX == 0 and gR == 0 and np.array_equal(np.isnan(np.asarray(A["X"])), np.isnan(P["X"]))
    allok &= okc
    rows.append(dict(part="cache46", item="X_and_Rtot_vs_panel_max_gap", value=max(gX, gR), holds=okc))
    log(f"exp46's cache: X and X + rf against the panel rebuilt now, max gap {max(gX, gR):.1e} -> {okc}")
    yb = R46.year_bounds(dates)
    c13, v0, c16 = yb[2013][1], yb[2014][0], yb[2016][1]
    test_lo, test_hi = yb[2017][0], D - 1
    t = time.perf_counter()
    resA = Z.run_pool(Z.paths46("real"), a_jobs(dates, D), log, "repro_A")
    tA = time.perf_counter() - t
    t17 = [r["secs"] for r in resA if r["tag"] == "test2017"]
    log(f"arm-A fits (30, on {cfg.REPL_WORKERS} workers): {tA / 60:.1f} min; one fit to 2016 (A1's), 25 epochs: "
        f"{np.mean(t17) / 60:.2f} min")
    Y = pd.read_parquet(L.YAHOO_PARQUET)
    E42 = L._load(L.EXP42_PY, "exp42_open_execution")
    dc = E42.data_check(dict(dates=dates, R=P["R"], names=P["names"], rf=P["rf"], D=D, N=P["X"].shape[1],
                             test_lo=test_lo, test_hi=test_hi), Y, log, write=False)
    acc42 = pd.read_csv(L.EXP42_CHECK).accepted.to_numpy(bool)
    same42 = bool(not dc["stop"] and np.array_equal(np.asarray(dc["accepted"], bool), acc42))
    allok &= same42
    rows.append(dict(part="timing_c", item="exp42_check_same_335_stocks", value=same42, holds=same42))
    rr, ok = reproduce46(P, A, dc["Xo"], resA, log)
    allok &= ok
    pd.DataFrame(rr).to_csv(RES / "check_reproduction.csv", index=False)
    rows.append(dict(part="reproduction", item="rev20_A_sig_abc_within_1e-10", value=ok, holds=ok))
    rows.append(dict(part="times", item="A_fit_to_2016_25_epochs_min", value=float(np.mean(t17)) / 60))

    # 3: exp46's arm B checkpoints
    ck_sim = sorted(CACHE46.glob("ppo_sim_seed*_ck*.pt"))
    st = torch.load(ck_sim[-1], weights_only=True)
    has_opt = any(k_ in st for k_ in ("opt", "optimizer", "optim"))
    rows += [dict(part="B46_checkpoints", item="simulator_checkpoints", value=len(ck_sim)),
             dict(part="B46_checkpoints", item="simulator_checkpoint_keys", value=" ".join(sorted(st))),
             dict(part="B46_checkpoints", item="optimizer_state_saved", value=has_opt),
             dict(part="B46_checkpoints", item="real_data_checkpoints", value=len(list(CACHE46.glob("ppo_real*"))))]
    log(f"exp46's arm-B checkpoints in {CACHE46}: {len(ck_sim)} on the simulator (keys {sorted(st)}; optimizer state "
        f"saved: {has_opt}); on the real data: {len(list(CACHE46.glob('ppo_real*')))}")
    br, ok = reload_B_sim(log)
    allok &= ok
    rows += br

    # 4: SAC checks
    torch.set_default_dtype(torch.float64)
    lr_, ok = check_logp(log)
    allok &= ok
    rows += lr_
    torch.set_default_dtype(torch.float32)
    bk, ok = check_book_S(log)
    allok &= ok
    rows += bk
    rb, ok = check_buffer(A, c13, log)
    allok &= ok
    rows += rb
    ty0, ok0, curve0 = check_toy(log, st_T=None)          # the prompt's critic: the hard book in the gradient too
    ty, ok, curve1 = check_toy(log, st_T=0.3)             # proposed: straight-through at T = 0.3
    allok &= ok
    rows += ty0 + ty
    rows.append(dict(part="sac_toy", item="hard_book_passes", value=ok0))
    pd.concat([curve0, curve1]).to_csv(RES / "check_toy_curve.csv", index=False)

    # 5: look-ahead
    la, ok = check_lookahead(P, A, Y, c13, log)
    allok &= ok
    pd.DataFrame(la).to_csv(RES / "check_lookahead.csv", index=False)
    rows.append(dict(part="lookahead", item="all_exact_20_days", value=ok, holds=ok))
    del Y

    # 6-7: times, estimate, S budget
    free1 = ram_line(log, "before the timings")
    rows.append(dict(part="ram", item="free_GiB_before_timings", value=free1 / 2 ** 30))
    tm = timings(A, c13, log)
    h, total, bS, cuts, left = estimate(tm, float(np.mean(t17)), log)
    times = [dict(item=f"speed_{k}_envdays_per_s", value=v) for k, v in tm.items()]
    times += [dict(item="A_fit_to_2016_25_epochs_s", value=float(np.mean(t17))),
              dict(item="A_fits_30_wall_s", value=tA)]
    times += [dict(item=f"hours_{k}", value=v) for k, v in h.items()]
    times += [dict(item="hours_total_without_cuts", value=total), dict(item="S_budget_per_seed", value=bS),
              dict(item="P_budget_per_seed", value=Z.P_BUDGET), dict(item="cuts", value=" ".join(cuts) or "none"),
              dict(item="hours_total_after_cuts", value=left)]
    pd.DataFrame(times).to_csv(RES / "check_times.csv", index=False)
    pd.DataFrame(rows).to_csv(RES / "check_step0.csv", index=False)
    log(f"step 0: all checks passed {allok}; total {(time.perf_counter() - t_start) / 60:.1f} min")
    return allok


def run(log):
    """Step 2: the constants fixed at step 0 (check_times.csv) and Fede's decisions, the stop limits (twice the
    step-0 estimate of each phase), then run49.step2 in this process (pools of REPL_WORKERS workers)."""
    import run49
    head, tag = header(log, "run" + (" (SMOKE TEST)" if Z.SMOKE else ""))
    L.keep_awake()
    RES.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    NN.torch_setup(cfg.REPL_THREADS)
    ram_line(log, "at the start")
    for p in files_read() + [HERE / "lib49.py", HERE / "run49.py", HERE / "exp49_rl_agents.py",
                             HERE / "preregistration.md", HERE / "results" / "check_times.csv"]:
        if p.exists() or not Z.SMOKE:
            log(f"md5 {p.relative_to(ROOT).as_posix() if str(p).startswith(str(ROOT)) else '%TEMP%/' + p.parent.name + '/' + p.name}: "
                f"{L.md5(p)}")
    tm = dict(pd.read_csv(Z.HERE / "results" / "check_times.csv").itertuples(index=False))
    bS = int(float(tm["S_budget_per_seed"]))
    assert bS == 960_000 and Z.P_BUDGET == 5_760_000 and Z.SAC["st_T"] == 0.3 and tm["cuts"] == "sim_P3"
    hrs = {k[6:]: float(v) for k, v in tm.items() if k.startswith("hours_") and not k.startswith("hours_total")}
    Z.LIMIT.update({"sim_train": 2 * hrs["sim_S"] * 3600, "real_P": 2 * hrs["real_P"] * 3600,
                    "real_S": 2 * hrs["real_S"] * 3600, "finetune": 2 * max(hrs["finetune"], hrs["A1_fits"]) * 3600})
    run49.MAIN_LIMIT.update({"sim_eval": 2 * hrs["sim_eval"] * 3600, "validation": 2 * hrs["validation"] * 3600,
                             "test_descriptives": 2 * hrs["test_descriptives"] * 3600})
    if Z.SMOKE:
        Z.P_BUDGET, bS = 40_000, 40_000
        Z.LIMIT.clear()
        run49.MAIN_LIMIT.clear()
    log(f"fixed at step 0: P {Z.P_BUDGET:,} env-days per seed (3 x exp46), S {bS:,} (simulator {int(Z.S_SIM_SHARE * bS):,}, "
        f"fine-tuning {int(Z.FT_SHARE * bS):,}), P fine-tuning {int(Z.FT_SHARE * Z.P_BUDGET):,}; SAC {Z.SAC}; cut: P with "
        f"three times the budget on the simulator not run; stop limits (h): "
        + ", ".join(f"{k} {v / 3600:.2f}" for k, v in {**Z.LIMIT, **run49.MAIN_LIMIT}.items()))
    run49.step2(log, bS, run_P3=False)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="step 0: checks and times")
    g.add_argument("--run", action="store_true", help="step 2: simulator, real data, test and descriptives")
    a = ap.parse_args()
    log = L.Log(Z.LOG_PATH)
    if a.check:
        step0(log)
    else:
        run(log)


if __name__ == "__main__":
    main()
