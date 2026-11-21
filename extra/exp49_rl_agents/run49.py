"""exp49: the orchestration of step 2. Simulator (S pretraining, and P with three
times exp46's budget unless cut at step 0), then the real data (P and S trained
to 2013, choice on 2014-2016, fine-tuning to 2016, A1), then the test 2017-2025
and the descriptives. Called by exp49_rl_agents.py --run.

Every phase writes its job results (curves, checkpoint paths) to exp49's cache;
a run stopped by a stop rule restarts from the first phase not done (same
preregistration, same code)."""
import sys
sys.dont_write_bytecode = True

import time, json, math, pickle
import numpy as np
import pandas as pd
import torch

import lib49 as Z

L, NN, R46 = Z.L, Z.NN, Z.R46
cfg = Z.cfg
RES, CACHE, CACHE46 = Z.RES, Z.CACHE, Z.CACHE46
RES46 = Z.EXP46_DIR / "results"
PREREG = Z.HERE / "preregistration.md"
RAM_MIN = 3 * 2 ** 30
SEEDS = range(cfg.REPL_SEEDS)


SMOKE = Z.SMOKE
MAIN_LIMIT = {}                                       # main-process parts -> seconds (twice the step-0 estimate)


# ---------------------------------------------------------------- guards
def time_guard(log, part, t0):
    """Stop rule on the parts run in the main process: past twice the step-0 estimate the run stops, to ask Fede."""
    secs = time.perf_counter() - t0
    lim = MAIN_LIMIT.get(part)
    log(f"  {part}: {secs / 60:.1f} min" + (f" (limit {lim / 60:.0f} min)" if lim else ""))
    if lim and secs > lim:
        log(f"STOP: {part} past twice its estimate")
        raise SystemExit(f"{part} past twice its estimate: stop and ask")


def prereg_committed(log):
    """Stops unless preregistration.md is committed and unchanged since its last commit."""
    if SMOKE:
        log("smoke test: preregistration guard skipped")
        return None
    rel = PREREG.relative_to(L.ROOT).as_posix()
    last = L.git("log", "-1", "--format=%H %cI", "--", rel)
    dirty = L.git("status", "--porcelain", "--", rel)
    if not last or dirty:
        raise SystemExit(f"{rel} not committed or changed after its commit: stop")
    log(f"preregistration committed: {last}; md5 {L.md5(PREREG)}")
    return last


def ram_guard(log, phase):
    """Free RAM before a long phase; below 3 GiB the run stops and says what holds the memory."""
    free, total = Z.free_ram()
    top = ", ".join(f"{n} {mb / 1024:.1f}" for n, mb in Z.top_memory(8))
    log(f"free RAM before {phase}: {free / 2 ** 30:.2f} GiB of {total / 2 ** 30:.2f} GiB; largest (private GiB): {top}")
    if free < RAM_MIN and not SMOKE:
        log(f"STOP: free RAM below 3 GiB before {phase}")
        raise SystemExit(f"free RAM {free / 2 ** 30:.2f} GiB before {phase}: stop and ask")


def phase(name, paths, jobs, log):
    """A pool phase, resumable: the job results (without the arm-A score arrays' copies) are kept in the cache."""
    f = CACHE / f"phase_{name}.pkl"
    if f.exists():
        out = pickle.load(open(f, "rb"))
        log(f"phase {name}: results found in the cache ({len(out)} jobs), not run again")
        return out
    ram_guard(log, name)
    t = time.perf_counter()
    out = Z.run_pool(paths, jobs, log, name)
    pickle.dump(out, open(f, "wb"))
    log(f"phase {name}: {(time.perf_counter() - t) / 60:.0f} min")
    return out


# ---------------------------------------------------------------- shared pieces
def greedy_val_S(ckpts, ev, inp, dec_v, v_lo, v_hi, rows_val, data):
    """S's candidates: each (seed, checkpoint) played greedily (mean action) on the validation decisions from an empty
    book; net (b) Sharpe. Best: the highest (ties: the first seed, then the earlier checkpoint)."""
    best = None
    env = Z.EnvS(inp, ev.beta, ev.X, ev.Rtot)
    for seed in sorted(ckpts):
        for k, p in enumerate(ckpts[seed]):
            actor = Z.load_actor(p)[0]
            H, _, _ = Z.run_greedy_S(lambda t: (actor, inp), env, dec_v)
            v = ev.val_net(H, dec_v, v_lo, v_hi)
            rows_val.append(dict(data=data, strategy="S", config=f"seed{seed + 1}_ck{k + 1:02d}", band=-1, val_net_b=v))
            if best is None or v > best["val"]:
                best = dict(val=v, key=f"seed{seed + 1}_ck{k + 1:02d}", path=p, seed=seed, ck=k + 1)
    return best


def greedy_val_P(ckpts, ev, inp, sig, dec_v, v_lo, v_hi, rows_val, data):
    """P's candidates, as exp46's greedy_val (keep if p > 0.5, fill with the best scores)."""
    rows = []
    best = R46.greedy_val(ckpts, ev, inp, dec_v, v_lo, v_hi, rows, name="P")
    rows_val += [dict(r, data=data) for r in rows]
    return best


def curves(out, data):
    return [dict(r, data=data) for r_ in out if r_["kind"] in ("ppo", "sac") for r in r_["rows"]]


def trend(rows):
    """Mean reward per update: last 10% of the updates against the 10% before, per agent, data, run and seed."""
    T = pd.DataFrame(rows)
    out = []
    for (ag, da, tag, sd), g in T.groupby(["agent", "data", "tag", "seed"]):
        n = len(g)
        m = max(1, n // 10)
        last, prev = g.mean_reward.iloc[n - m:].mean(), g.mean_reward.iloc[n - 2 * m:n - m].mean()
        out.append(dict(agent=ag, data=da, run=tag, seed=sd, updates=n, prev10=prev, last10=last, diff=last - prev,
                        improves=bool(last > prev)))
    return out


def stats_row(name, s, extra=None):
    return R46.summary_row(name, s, extra)


def lw(a, b):
    return L.lw_test(a, b)


def years_rows(name, S, dates, timings=("a", "b", "c")):
    out = []
    for tm in timings:
        s_ = S[tm]
        yy = dates[s_["day"]].year.to_numpy()
        n2 = L.net(s_)
        for y in np.unique(yy):
            m = yy == y
            out.append(dict(strategy=name, timing=tm, year=int(y), sharpe_net=L.sharpe(n2[m]),
                            sharpe_gross=L.sharpe(s_["gross"][m]), cum_net=float(n2[m].sum())))
    return out


def from_daily(d, strategy, tm):
    """A series dict (gross, turnover, short, day) from exp46's daily.parquet."""
    o = d[(d.strategy == strategy) & (d.timing == tm)].sort_values("day")
    return dict(gross=o.gross.to_numpy(), turnover=o.turnover.to_numpy(), short=o.short.to_numpy(),
                day=o.day.to_numpy(), dec=o.day.to_numpy() - (1 if tm == "a" else 2))


# ---------------------------------------------------------------- the simulator
def sim_part(log, bS, run_P3):
    """S pretraining (25% of its budget) on the simulated years 1-8 and, unless cut, P from scratch with 5,760,000
    env-days; the choice of seed and checkpoint on years 9-11 (greedy, net (b)); the simulated test on years 12-20+,
    reported next to exp46's numbers (descriptive)."""
    paths = Z.paths46("sim")
    As = Z.load_arrays(paths)
    D = As["X"].shape[0]
    ix = R46.sim_indices(D)
    lo, hi = L.T0, ix["cut"] - 2
    jobs = [dict(kind="sac", tag="sim", seed=s, lo=lo, hi=hi, budget=int(Z.S_SIM_SHARE * bS), ckpt=True)
            for s in SEEDS]
    if run_P3:
        jobs = [dict(kind="ppo", tag="sim", seed=s, lo=lo, hi=hi, budget=Z.P_BUDGET, ckpt=True) for s in SEEDS] + jobs
    out = phase("sim_train", paths, jobs, log)
    t_eval = time.perf_counter()
    ev = R46.Ev(As)
    v_lo, v_hi = ix["v_lo"] + 2, ix["v_hi"]
    dec_v = np.arange(ix["v_lo"], v_hi - 2 + 1)
    dec = np.arange(ix["v_lo"], D - 1)
    te_lo, te_hi = ix["te_lo"], ix["te_hi"]
    inp = NN.Inputs(As["inputs"], L.common_std(As["common"], np.arange(lo, hi + 1)), L.input_mask())
    rows_val, books = [], {}
    resS = sorted([r for r in out if r["kind"] == "sac"], key=lambda r: r["seed"])
    bS_ = greedy_val_S({r["seed"]: r["ckpts"] for r in resS}, ev, inp, dec_v, v_lo, v_hi, rows_val, "sim")
    actor = Z.load_actor(bS_["path"])[0]
    H, pos, _ = Z.run_greedy_S(lambda t: (actor, inp), Z.EnvS(inp, ev.beta, ev.X, ev.Rtot), dec)
    books["S"] = (H, R46.positions_table(pos), bS_)
    if run_P3:
        resP = sorted([r for r in out if r["kind"] == "ppo"], key=lambda r: r["seed"])
        bP = greedy_val_P({r["seed"]: r["ckpts"] for r in resP}, ev, inp, As["sig"], dec_v, v_lo, v_hi, rows_val, "sim")
        pol, val = R46.load_policy(bP["path"])
        H, pos = NN.run_greedy(lambda t: (pol, val), NN.Env(inp, ev.beta, ev.X, ev.Rtot, As["sig"]), dec)
        books["P"] = (H, R46.positions_table(pos), bP)
    # exp46's numbers on the same simulated test (its files) and its sparse reversal series for the comparison
    ss = pd.read_csv(RES46 / "sim_summary.csv")
    sg = pd.read_csv(RES46 / "sim_gate.csv")
    sd46 = pd.read_parquet(RES46 / "sim_daily.parquet")
    rev_b = from_daily(sd46, "rev20", "b")
    orc = float(ss[(ss.strategy == "oracle") & (ss.timing == "b")].sharpe_net.iloc[0])
    rows = []
    for k, (H, Pk, b) in books.items():
        ser = ev.series(H, dec, te_lo, te_hi)
        assert np.array_equal(ser["b"]["day"], rev_b["day"])
        dur = R46.duration_stats(R46.positions_in(Pk, dec, te_lo - 2))
        t_ = lw(L.net(ser["b"]), L.net(rev_b))
        for tm in ("a", "b"):
            r = stats_row(k, ser[tm], dict(timing=tm, source="exp49", config=b["key"], val_net_b=b["val"],
                                          **{f"hold_{q}": v for q, v in dur.items()}))
            if tm == "b":
                r.update(lw_diff_vs_rev20=t_["diff"], lw_se=t_["se"], lw_p_vs_rev20=t_["p"],
                         oracle_share=r["sharpe_net"] / orc)
            rows.append(r)
    for r in ss[ss.timing.isin(["a", "b"]) & ~ss.strategy.str.startswith("random")].itertuples():
        row = dict(strategy=f"{r.strategy}_exp46", timing=r.timing, source="exp46 sim_summary.csv",
                   sharpe_net=r.sharpe_net, t_net=r.t_net, sharpe_gross=r.sharpe_gross, turnover=r.turnover,
                   config=r.config, val_net_b=r.val_net_b, hold_median=r.hold_median, hold_mean=r.hold_mean)
        g = sg[sg.arm == r.strategy]
        if r.timing == "b" and len(g):
            row.update(lw_diff_vs_rev20=float(g.lw_diff.iloc[0]), lw_p_vs_rev20=float(g.lw_p.iloc[0]),
                       oracle_share=float(g.oracle_share.iloc[0]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(RES / "sim.csv", index=False)
    for r in rows:
        if r["timing"] == "b":
            log(f"  sim test (b) {r['strategy']:<12} net {r['sharpe_net']:+.2f}, t {r['t_net']:+.1f}"
                + (f", vs reversal {r['lw_diff_vs_rev20']:+.2f} (LW p {r['lw_p_vs_rev20']:.2g})"
                   if np.isfinite(r.get("lw_diff_vs_rev20", np.nan)) else ""))
    time_guard(log, "sim_eval", t_eval)
    final = {r["seed"]: r["ckpts"][-1] for r in resS}
    return final, rows_val, curves(out, "sim")


# ---------------------------------------------------------------- the real data
def real_part(log, bS, sim_init_S, rows_val, curve_rows):
    t_start = time.perf_counter()
    P = L.real_panel()
    dates, names = P["dates"], P["names"]
    D, N = P["X"].shape
    yb = R46.year_bounds(dates)
    c13, v0, c16 = yb[2013][1], yb[2014][0], yb[2016][1]
    test_lo, test_hi = yb[2017][0], D - 1
    assert dates[test_lo] == pd.Timestamp("2017-01-03")
    Y = pd.read_parquet(L.YAHOO_PARQUET)
    E42 = L._load(L.EXP42_PY, "exp42_open_execution")
    dc = E42.data_check(dict(dates=dates, R=P["R"], names=names, rf=P["rf"], D=D, N=N, test_lo=test_lo,
                             test_hi=test_hi), Y, log, write=False)
    del Y
    acc42 = pd.read_csv(L.EXP42_CHECK).accepted.to_numpy(bool)
    if dc["stop"] or not np.array_equal(np.asarray(dc["accepted"], bool), acc42):
        raise SystemExit("timing (c): exp42's stock table not reproduced: stop")
    paths = Z.paths46("real")
    A = Z.load_arrays(paths)
    # smoke test: simulated arrays in place of the real ones, and their close-to-close returns for timing (c)
    ev = R46.Ev(A, np.array(A["X"]) if SMOKE else dc["Xo"])
    lo, hi = L.T0, c13 - 2
    log(f"real data: training decisions {dates[lo].date()} .. {dates[hi].date()}; validation decisions from "
        f"{dates[v0].date()}, (b) returns {dates[v0 + 2].date()} .. {dates[c16].date()}; test {dates[test_lo].date()} .. "
        f"{dates[test_hi].date()} ({test_hi - test_lo + 1} days)")

    # ---- training to 2013: P (from exp46's simulated checkpoints), then S (from its own simulated pretraining)
    outP = phase("real_P", paths, [dict(kind="ppo", tag="real", seed=s, lo=lo, hi=hi, budget=Z.P_BUDGET, ckpt=True,
                                        init=str(CACHE46 / f"ppo_sim_seed{s + 1}_ck10.pt")) for s in SEEDS], log)
    outS = phase("real_S", paths, [dict(kind="sac", tag="real", seed=s, lo=lo, hi=hi, budget=bS, ckpt=True,
                                        init=sim_init_S[s]) for s in SEEDS], log)
    curve_rows += curves(outP, "real") + curves(outS, "real")

    # ---- validation 2014-2016
    t_val = time.perf_counter()
    dec_v = np.arange(v0, c16 - 2 + 1)
    v_lo, v_hi = v0 + 2, c16
    dv = np.arange(v0, c16 + 1)
    inp13 = NN.Inputs(A["inputs"], L.common_std(A["common"], np.arange(lo, hi + 1)), L.input_mask())
    rv = []
    best_rev = R46.select_bands(ev, "rev20", {"rev20": -np.asarray(A["c20"][dv])}, dv, v_lo, v_hi, rv)
    rows_val += [dict(r, data="real") for r in rv]
    bP = greedy_val_P({r["seed"]: r["ckpts"] for r in outP}, ev, inp13, A["sig"], dec_v, v_lo, v_hi, rows_val, "real")
    bS_ = greedy_val_S({r["seed"]: r["ckpts"] for r in outS}, ev, inp13, dec_v, v_lo, v_hi, rows_val, "real")
    V = pd.DataFrame(rows_val)
    V.to_csv(RES / "validation.csv", index=False)
    log(f"validation (net b, 2014-2016): reversal {best_rev['val']:+.3f} (band {best_rev['band']}); P {bP['val']:+.3f} "
        f"({bP['key']}); S {bS_['val']:+.3f} ({bS_['key']}); no gate, both go to the test")
    time_guard(log, "validation", t_val)

    # ---- fine-tuning to 2016 (20% of the budget) and A1's fits (exp46's validation and 2017 fits, same seeds)
    ft = [dict(kind="ppo", tag="ft", seed=bP["seed"], lo=lo, hi=c16 - 2, budget=int(Z.FT_SHARE * Z.P_BUDGET),
               ckpt=False, init=bP["path"]),
          dict(kind="sac", tag="ft", seed=bS_["seed"], lo=lo, hi=c16 - 2, budget=int(Z.FT_SHARE * bS), ckpt=False,
               init=bS_["path"])]
    ft += [dict(kind="A", variant="full", H=20, seed=s, cut=c13, lo=v0, hi=c16, epochs=100, stop=25, tag="val")
           for s in SEEDS]
    ft += [dict(kind="A", variant="full", H=20, seed=s, cut=c16, lo=test_lo, hi=D - 2, epochs=100, stop=25,
                tag="test2017", split=(yb[2018][0],)) for s in SEEDS]
    outF = phase("finetune", paths, ft, log)
    curve_rows += curves(outF, "real")
    ftP = [r for r in outF if r["kind"] == "ppo"][0]["ckpts"][-1]
    ftS = [r for r in outF if r["kind"] == "sac"][0]["ckpts"][-1]
    resA = [r for r in outF if r["kind"] == "A"]

    # ---- the test books, 2017-2025: decisions of 2014-2016 with the chosen models, from 2017 the fine-tuned ones
    t_desc = time.perf_counter()
    dec = np.arange(v0, D - 1)
    first17 = yb[2017][0]
    first_te = test_lo - 2
    inp16 = NN.Inputs(A["inputs"], L.common_std(A["common"], np.arange(lo, c16 - 2 + 1)), L.input_mask())
    books = {}
    pv, vv = R46.load_policy(bP["path"])
    pf, vf = R46.load_policy(ftP)
    HP, posP = NN.run_greedy(lambda t: (pv, vv, inp13) if t < first17 else (pf, vf, inp16),
                             NN.Env(inp13, ev.beta, ev.X, ev.Rtot, A["sig"]), dec)
    books["P"] = (HP, R46.positions_table(posP))
    av, af = Z.load_actor(bS_["path"])[0], Z.load_actor(ftS)[0]
    HS, posS, AS = Z.run_greedy_S(lambda t: (av, inp13) if t < first17 else (af, inp16),
                                  Z.EnvS(inp13, ev.beta, ev.X, ev.Rtot), dec, keep_actions=True)
    books["S"] = (HS, R46.positions_table(posS))
    by = lambda tag: [r["scores"] for r in sorted([r for r in resA if r["tag"] == tag], key=lambda r: r["seed"])]
    SA1 = np.full((len(dec), N), np.nan)
    SA1[:len(dv)] = NN.zmean(by("val"))
    SA1[test_lo - v0:] = NN.zmean(by("test2017"))
    assert np.isfinite(SA1).all()
    HA1, PA1, _ = ev.book(SA1, dec, 25)
    books["A1"] = (HA1, PA1)
    Hr, Pr, _ = ev.book(-np.asarray(A["c20"][dec]), dec, best_rev["band"])
    books["rev20"] = (Hr, Pr)

    # ---- series; exp46's arm A and signature model from its files; checks against exp46
    S, dur = {}, {}
    for k, (H, Pk) in books.items():
        S[k] = ev.series(H, dec, test_lo, test_hi, ("a", "b", "c"))
        dur[k] = R46.duration_stats(R46.positions_in(Pk, dec, first_te))
    d46 = pd.read_parquet(RES46 / "daily.parquet")
    for k46, k in (("A", "A_exp46"), ("sig", "sig_exp46")):
        S[k] = {tm: from_daily(d46, k46, tm) for tm in ("a", "b", "c")}
    g_rev = max(float(np.abs(L.net(S["rev20"][tm]) - L.net(from_daily(d46, "rev20", tm))).max()) for tm in "abc")
    y18 = yb[2018][0]
    m = S["A1"]["b"]["day"] <= y18 + 1                         # (b) returns of the 2017 decisions
    g_a1 = float(np.abs(L.net(S["A1"]["b"])[m] - L.net(S["A_exp46"]["b"])[m]).max())
    log(f"checks: sparse reversal vs exp46's daily series, max gap {g_rev:.1e}; A1 vs exp46's arm A on the (b) returns "
        f"of the 2017 decisions (same models), max gap {g_a1:.1e}")
    if (g_rev > 1e-10 or g_a1 > 1e-10) and not SMOKE:
        raise SystemExit("the reversal or A1 does not match exp46: stop")
    s46 = pd.read_csv(RES46 / "summary.csv")
    hold46 = s46[(s46.strategy == "A") & (s46.timing == "b")].iloc[0]
    dur["A_exp46"] = {q: hold46[f"hold_{q}"] for q in ("n", "median", "mean", "q25", "q75", "censored")}

    # ---- summary
    V46 = pd.read_csv(RES46 / "validation.csv")
    trials = dict(P=V[(V.data == "real") & (V.strategy == "P")].val_net_b.to_numpy(),
                  S=V[(V.data == "real") & (V.strategy == "S")].val_net_b.to_numpy(),
                  rev20=V[(V.data == "real") & (V.strategy == "rev20")].val_net_b.to_numpy(),
                  A1=V46[V46.strategy == "A"].val_net_b.to_numpy(), A_exp46=V46[V46.strategy == "A"].val_net_b.to_numpy(),
                  sig_exp46=V46[V46.strategy == "sig"].val_net_b.to_numpy())
    cfgs = dict(P=bP["key"], S=bS_["key"], A1="(20, 25) band 25, trained to 2016, frozen", rev20=f"band {best_rev['band']}",
                A_exp46="(20, 25) band 25, retrained every year (exp46's file)", sig_exp46="(20, 0.01) band 50 (exp46's file)")
    vA = float(V46[(V46.strategy == "A") & (V46.config == "(20, 25)") & (V46.band == 25)].val_net_b.iloc[0])
    vals = dict(P=bP["val"], S=bS_["val"], rev20=best_rev["val"], A1=vA, A_exp46=vA,
                sig_exp46=float(V46[(V46.strategy == "sig") & (V46.config == "(20, 0.01)") & (V46.band == 50)]
                                .val_net_b.iloc[0]))
    summ, daily = [], []
    order = ("P", "S", "A1", "A_exp46", "rev20", "sig_exp46")
    for k in order:
        for tm in ("a", "b", "c"):
            dsr, sr0, nt = R46.deflated(L.net(S[k][tm]), trials[k])
            summ.append(stats_row(k, S[k][tm], dict(timing=tm, config=cfgs[k], val_net_b=vals[k], dsr=dsr,
                                                     dsr_sr0=sr0, dsr_trials=nt,
                                                     **{f"hold_{q}": v for q, v in dur.get(k, {}).items()})))
            if k in books:
                daily.append(R46.daily_frame(k, tm, S[k][tm], dates))
    rand = {}
    for arm in ("P", "S", "A1"):
        Lm = dur[arm]["mean"]
        rb = R46.random_set(ev, dec, Lm, 100, Z.seed49("random", arm))
        sh = np.array([L.sharpe(L.net(ev.series(Hr_, dec, test_lo, test_hi, ("b",))["b"])) for Hr_ in rb])
        armsh = [r for r in summ if r["strategy"] == arm and r["timing"] == "b"][0]["sharpe_net"]
        summ.append(dict(strategy=f"random_L{arm}", timing="b", sharpe_net=float(np.mean(sh)),
                         sharpe_net_median=float(np.median(sh)), sharpe_net_p95=float(np.percentile(sh, 95)),
                         hold_mean=Lm, arm_percentile=float(np.mean(sh < armsh) * 100)))
        rand[arm] = rb
    T = pd.DataFrame(summ)
    T.to_csv(RES / "summary.csv", index=False)
    pd.concat(daily, ignore_index=True).to_parquet(RES / "daily.parquet", index=False)

    # ---- holdings in the test
    hold = []
    for k in ("P", "S", "A1"):
        H = books[k][0]
        for j in np.flatnonzero(dec >= first_te):
            for i in np.flatnonzero(H[j] != 0):
                hold.append(dict(strategy=k, decision_date=dates[dec[j]], stock=names[i], side=int(np.sign(H[j, i])),
                                 weight=float(H[j, i]), score=float(AS[j, i]) if k == "S" else np.nan))
    pd.DataFrame(hold).to_parquet(RES / "holdings.parquet", index=False)

    # ---- main test: agent minus sparse reversal, net (b), Ledoit-Wolf, Holm m = 2; descriptive comparisons
    rev_n = L.net(S["rev20"]["b"])
    tests = []
    for arm in ("P", "S"):
        t_ = lw(L.net(S[arm]["b"]), rev_n)
        tests.append(dict(part="main", arm=arm, against="rev20", timing="b", diff=t_["diff"], se=t_["se"], p=t_["p"]))
    adj = L.holm([r["p"] for r in tests])
    for r, a_ in zip(tests, adj):
        r["p_holm"] = float(a_)
        r["success"] = bool(r["diff"] > 0 and a_ < 0.05)
    for arm in ("P", "S"):
        t_ = lw(L.net(S[arm]["b"]), L.net(S["A1"]["b"]))
        tests.append(dict(part="descriptive", arm=arm, against="A1", timing="b", diff=t_["diff"], se=t_["se"], p=t_["p"]))
        for tm in ("a", "c"):
            t_ = lw(L.net(S[arm][tm]), L.net(S["rev20"][tm]))
            tests.append(dict(part="descriptive", arm=arm, against="rev20", timing=tm, diff=t_["diff"], se=t_["se"],
                              p=t_["p"]))
    t_ = lw(L.net(S["A1"]["b"]), rev_n)
    tests.append(dict(part="descriptive", arm="A1", against="rev20", timing="b", diff=t_["diff"], se=t_["se"], p=t_["p"]))
    pd.DataFrame(tests).to_csv(RES / "tests.csv", index=False)

    # ---- years
    yrows = []
    for k in order:
        yrows += years_rows(k, S[k], dates)
    pd.DataFrame(yrows).to_csv(RES / "years.csv", index=False)

    # ---- weeks: holding times, decay curves, the share F
    rng = np.random.default_rng(Z.seed49("bootstrap"))
    wrows, cur = [], []
    for k in ("P", "S", "A1", "rev20"):
        G, _ = R46.decay_curve(books[k][0], dec, A["Rtot"], P["rf"], first_te, test_hi)
        F_, lo95, hi95, g5, g20 = R46.share_after_5(G, rng)
        wrows.append(dict(strategy=k, F=F_, F_lo95=lo95, F_hi95=hi95, G5=g5, G20=g20, days=len(G),
                          **{f"hold_{q}": v for q, v in dur[k].items()}))
        cur += [dict(strategy=k, h=h + 1, G=float(G[:, h].mean())) for h in range(G.shape[1])]
    for arm, rb in rand.items():
        Gs = R46.decay_curve_set(rb, dec, A["Rtot"], P["rf"], first_te, test_hi)
        F_, lo95, hi95, g5, g20 = R46.share_after_5(Gs, rng)
        wrows.append(dict(strategy=f"random_L{arm}", F=F_, F_lo95=lo95, F_hi95=hi95, G5=g5, G20=g20, days=len(Gs),
                          note="mean over the 100 random books, day by day"))
        cur += [dict(strategy=f"random_L{arm}", h=h + 1, G=float(Gs[:, h].mean())) for h in range(Gs.shape[1])]
    pd.DataFrame(wrows).to_csv(RES / "weeks.csv", index=False)
    pd.DataFrame(cur).to_csv(RES / "decay.csv", index=False)

    # ---- regimes: terciles of vol20 and disp20 of the decision day, thresholds on the training days (exp46's)
    com = np.asarray(A["common"])
    r46 = pd.read_csv(RES46 / "regimes.csv")
    rrows = []
    for c, name in ((0, "vol20"), (1, "disp20")):
        thr = np.nanpercentile(com[L.T0:c13 + 1, c], [100 / 3, 200 / 3])
        old = r46[(r46.regime == name) & (r46.tercile == 1)].high.iloc[0], r46[(r46.regime == name) &
                                                                                  (r46.tercile == 2)].high.iloc[0]
        assert SMOKE or np.allclose(thr, old, rtol=0, atol=1e-15), (thr, old)
        for k in ("P", "S", "A1", "rev20"):
            s_ = S[k]["b"]
            g = np.digitize(com[s_["dec"], c], thr)
            n2 = L.net(s_)
            for q in range(3):
                mq = g == q
                rrows.append(dict(regime=name, tercile=q + 1, low=[-np.inf, *thr][q], high=[*thr, np.inf][q],
                                  strategy=k, days=int(mq.sum()),
                                  sharpe_net=L.sharpe(n2[mq]) if mq.sum() > 2 else np.nan))
    pd.DataFrame(rrows).to_csv(RES / "regimes.csv", index=False)

    # ---- S's weights: concentration inside the sides, and the same stocks at equal weights
    jt = np.flatnonzero(dec >= first_te)
    wr = []
    for j in jt:
        h = HS[j]
        for side, sel in (("long", h > 0), ("short", h < 0)):
            w = np.abs(h[sel]) / np.abs(h[sel]).sum()
            wr.append(dict(side=side, max_weight=float(w.max()), n_eff=float(1.0 / (w * w).sum())))
    W_ = pd.DataFrame(wr)
    Heq = np.zeros_like(HS)
    for j in range(len(dec)):
        Heq[j] = L.side_weights(list(np.flatnonzero(HS[j] > 0)), list(np.flatnonzero(HS[j] < 0)),
                                np.asarray(ev.beta[dec[j]], float), L.K_MAIN)[0]
    Seq = ev.series(Heq, dec, test_lo, test_hi, ("a", "b", "c"))
    wrows_ = []
    for side, g in W_.groupby("side"):
        for col in ("max_weight", "n_eff"):
            v = g[col].to_numpy()
            wrows_.append(dict(item=f"{side}_{col}", mean=float(v.mean()), median=float(np.median(v)),
                               q10=float(np.percentile(v, 10)), q90=float(np.percentile(v, 90))))
    for tm in ("a", "b", "c"):
        wrows_.append(dict(item=f"S_net_sharpe_{tm}", mean=L.sharpe(L.net(S["S"][tm]))))
        wrows_.append(dict(item=f"S_equal_weights_net_sharpe_{tm}", mean=L.sharpe(L.net(Seq[tm]))))
        wrows_.append(dict(item=f"S_equal_weights_turnover_{tm}", mean=float(np.mean(Seq[tm]["turnover"]))))
    t_ = lw(L.net(S["S"]["b"]), L.net(Seq["b"]))
    wrows_.append(dict(item="S_minus_equal_weights_b_lw", mean=t_["diff"], median=t_["p"]))
    pd.DataFrame(wrows_).to_csv(RES / "weights_S.csv", index=False)

    # ---- printout
    log("\ntest 2017-2025, net 2 bp + 0.5% borrow:")
    for r in T.itertuples():
        if str(r.strategy).startswith("random"):
            log(f"  {r.strategy:<12} (b) mean {r.sharpe_net:+.2f}, median {r.sharpe_net_median:+.2f}, 95th "
                f"{r.sharpe_net_p95:+.2f}; agent percentile {r.arm_percentile:.0f}")
        else:
            log(f"  {r.strategy:<12} ({r.timing}) net {r.sharpe_net:+.2f}, gross {r.sharpe_gross:+.2f}, turnover "
                f"{r.turnover:.3f}")
    for r in tests:
        log(f"  {r['part']} {r['arm']} - {r['against']} ({r['timing']}): diff {r['diff']:+.3f}, p {r['p']:.4f}"
            + (f", p Holm {r['p_holm']:.4f}, success {r['success']}" if r["part"] == "main" else ""))
    time_guard(log, "test_descriptives", t_desc)
    log(f"real data and descriptives: {(time.perf_counter() - t_start) / 60:.0f} min")


def step2(log, bS, run_P3):
    t0 = time.perf_counter()
    prereg_committed(log)
    sim_init_S, rows_val, curve_rows = sim_part(log, bS, run_P3)
    real_part(log, bS, sim_init_S, rows_val, curve_rows)
    b46 = pd.read_csv(RES46 / "sim_ppo_train.csv")
    curve_rows += [dict(agent="B_exp46", data="sim", tag="sim", seed=int(r.seed) + 1, update=int(r.update),
                        env_days=int(r.env_days), mean_reward=r.mean_reward, entropy=r.entropy) for r in b46.itertuples()]
    pd.DataFrame(curve_rows).to_csv(RES / "training_curves.csv", index=False)
    tr = pd.DataFrame(trend(curve_rows))
    tr.to_csv(RES / "training_trend.csv", index=False)
    for r in tr.itertuples():
        log(f"  curve {r.agent} {r.data} {r.run} seed {r.seed}: last 10% {r.last10:+.4f} vs the 10% before "
            f"{r.prev10:+.4f} ({'still rising' if r.improves else 'not rising'})")
    log(f"step 2 done: {(time.perf_counter() - t0) / 3600:.2f} h")
