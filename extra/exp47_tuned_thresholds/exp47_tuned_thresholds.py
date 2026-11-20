"""exp47 (extra, post-thesis): the thresholds of the Part I rule tuned in validation, and the closed days.

exp04's walk-forward (5 universes of 30 series, 41 steps, 250 estimation days, 125 test days, the minimum-nu basket
and 100 random supports per step) traded with 24 versions of the z-score rule (L in {10, 20, 60}, entry
e in {1.0, 1.5, 2.0, 2.5}, stop s in {4, none}) on the panel without the 193 closed days. The rule of the minimum is
chosen on the validation steps (test window ending by 2013-12-31) and frozen on the test steps. Preregistered in
preregistration.md (this folder), committed alone before any result on the clean panel or with the new rules.

    python -I -B extra/exp47_tuned_thresholds/exp47_tuned_thresholds.py --check   # step 0: checks and times
    python -I -B extra/exp47_tuned_thresholds/exp47_tuned_thresholds.py --run     # step 2: the experiment

Everything it writes stays in extra/exp47_tuned_thresholds/results/. BLAS threads at their default (exp44).
"""
import sys
sys.dont_write_bytecode = True

import os, pathlib, time, argparse, datetime, platform, re

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import multiprocessing as mp
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon, skew, kurtosis

import lib47 as L47
from lib47 import cfg, EXP04, RES, RULES, THESIS_RULE, rule_name
from src.data_io import load_prices
from src.estimation import test_convention
from src.backtest import run, self_test
from src.diagnostics import percentile_of
from rule47 import run_rule

PREREG = HERE / "preregistration.md"
EXP32 = None
EXP44 = None

# Table 4.1 (tab:wf) and the numbers under it, as given in the prompt (0.89: exp44 found 0.97 in the text a typo)
PRINTED = {
    "Sharpe, min nu, in sample": ("1.81", 2), "Sharpe, min nu, out of sample": ("-0.21", 2),
    "Sharpe, random, in sample": ("1.35", 2), "Sharpe, random, out of sample": ("-0.13", 2),
    "Half-life, min nu, in sample": ("1.6", 1), "Half-life, min nu, out of sample": ("16.9", 1),
    "Half-life, random, in sample": ("4.7", 1), "Half-life, random, out of sample": ("17.2", 1),
    "steps where min nu beats the median random (%)": ("46", 0),
    "whole-period Sharpe of min nu, median over universes": ("-0.14", 2),
    **{f"whole-period Sharpe of min nu, universe {u}": (v, 2)
       for u, v in zip(range(1, 6), ("-0.78", "-0.14", "-0.39", "0.25", "0.14"))},
    "whole-period percentile of min nu among random, median": ("54", 0),
    **{f"whole-period percentile, universe {u}": (v, 0) for u, v in zip(range(1, 6), ("0", "54", "5", "98", "93"))},
    "assets in common with the previous step, min nu (mean)": ("0.89", 2),
}


def mods():
    global EXP32, EXP44
    if EXP32 is None:
        EXP32 = L47.load_module(ROOT / "experiments" / "exp32_residual_ltr.py", "exp32_residual_ltr")
        EXP44 = L47.load_module(ROOT / "extra" / "exp44_max_nu" / "exp44_max_nu.py", "exp44_max_nu")
    return EXP32, EXP44


def files_read():
    return [cfg.PRICES_PKL, cfg.RESULTS / "exp04_walkforward.csv", ROOT / "experiments" / "exp04_walkforward.py",
            ROOT / "experiments" / "exp32_residual_ltr.py", ROOT / "extra" / "exp44_max_nu" / "exp44_max_nu.py",
            ROOT / "config.py", ROOT / "src" / "backtest.py", ROOT / "src" / "selection.py",
            ROOT / "src" / "estimation.py", ROOT / "src" / "diagnostics.py", ROOT / "src" / "data_io.py"]


def header(log, mode):
    head = L47.git("rev-parse", "HEAD")
    tag = L47.git("rev-parse", "--verify", "--quiet", f"{L47.TAG}^{{commit}}")
    log("=" * 100)
    log(f"exp47 --{mode}  {datetime.datetime.now().isoformat(timespec='seconds')}  ({platform.node()})")
    log(f"HEAD {head}; tag {L47.TAG}: {'exists, ' + tag if tag else 'MISSING'}")
    if not tag:
        raise SystemExit(f"tag {L47.TAG} not found: stop")
    log(f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}; "
        f"BLAS threads: default (OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}, "
        f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS')}), cores {os.cpu_count()}, workers {L47.N_WORKERS}")
    a, tot = L47.free_ram()
    log(f"free RAM {a / 2 ** 30:.2f} GiB of {tot / 2 ** 30:.2f} GiB")
    for p in files_read():
        log(f"md5 {p.relative_to(ROOT).as_posix()}: {L47.md5(p)}")
    return head


def setup(log):
    """Panel, closed days (exp32.trading_panel), exp04's design."""
    E32, _ = mods()
    prices = load_prices()
    dates = prices.index
    td, _, _, n_hol = E32.trading_panel(prices)
    closed = ~dates.isin(td)
    assert int(closed.sum()) == n_hol
    universes, starts, rng = L47.design(prices)
    ends = [dates[t + cfg.T_OUT - 1] for t in starts]
    is_val = np.array([e <= L47.VAL_END for e in ends])
    log(f"panel {len(dates)} days x {prices.shape[1]} series, {dates[0].date()} .. {dates[-1].date()}; closed days "
        f"(exp32.trading_panel: every log price equal to the previous day's) {int(closed.sum())}")
    log(f"walk-forward: {len(universes)} universes x {len(starts)} steps; first test day {dates[starts[0]].date()}, "
        f"last {ends[-1].date()}; validation steps {int(is_val.sum())}, test steps {int((~is_val).sum())}")
    return prices, dates, closed, universes, starts, rng, is_val, ends


def pool_map(fn, jobs, n=None):
    ctx = mp.get_context("spawn")
    with ctx.Pool(n or L47.N_WORKERS) as pool:
        return pool.map(fn, jobs)


def enumerate_panel(tag, universes, closed, clean, log):
    t0 = time.perf_counter()
    jobs = [(tag, u, list(c), closed, clean, str(log.path)) for u, c in enumerate(universes)]
    res = pool_map(L47.enum_worker, jobs)
    enum = {(r["u"], r["s"]): r for out in res for r in out}
    log(f"enumeration {tag} ({L47.N_WORKERS} processes): {(time.perf_counter() - t0) / 60:.1f} min; seconds per "
        f"window: median {np.median([e['sec'] for e in enum.values()]):.2f}")
    return enum, time.perf_counter() - t0


def thesis_phase(universes, picks, closed, n_steps, log):
    t0 = time.perf_counter()
    jobs = [(u, list(c), [picks[(u, s)] for s in range(n_steps)], closed, str(log.path))
            for u, c in enumerate(universes)]
    res = sorted(pool_map(L47.thesis_worker, jobs), key=lambda r: r["u"])
    df = pd.DataFrame([row for r in res for row in r["rows"]])
    daily = {"best": np.stack([r["daily_best"] for r in res]), "random": np.stack([r["daily_rand"] for r in res])}
    cnt = {}
    for r in res:
        for k, v in r["cnt"].items():
            c = cnt.setdefault(k, [0, 0])
            c[0] += v[0]
            c[1] += v[1]
    par = dict(daily=max(r["par"]["daily"] for r in res), net=max(r["par"]["net"] for r in res),
               trades_same=all(r["par"]["trades_same"] for r in res), n=sum(r["par"]["n"] for r in res))
    log(f"thesis panel, thesis rule (exp04's trade, backtest.run, rule47): {(time.perf_counter() - t0) / 60:.1f} min")
    return df, daily, cnt, par, time.perf_counter() - t0


# ---------------------------------------------------------------- Table 4.1 with exp04's definitions
def table41_values(df, sh_best, sh_rand):
    """Table 4.1 and the numbers under it from the rows (exp04's columns) and the whole-period Sharpes."""
    best, rnd = df[df.basket == "best"], df[df.basket.str.startswith("random_")]
    rnd_med = rnd.groupby(["universe", "step"]).oos_sharpe.median()
    beats = best.set_index(["universe", "step"]).oos_sharpe > rnd_med
    U = len(sh_best)
    pct = np.array([percentile_of(sh_best[u:u + 1], sh_rand[u]) for u in range(U)])
    v = {
        "Sharpe, min nu, in sample": best.is_sharpe.median(), "Sharpe, min nu, out of sample": best.oos_sharpe.median(),
        "Sharpe, random, in sample": rnd.is_sharpe.median(), "Sharpe, random, out of sample": rnd.oos_sharpe.median(),
        "Half-life, min nu, in sample": best.is_half_life.median(),
        "Half-life, min nu, out of sample": best.oos_half_life.median(),
        "Half-life, random, in sample": rnd.is_half_life.median(),
        "Half-life, random, out of sample": rnd.oos_half_life.median(),
        "steps where min nu beats the median random (%)": 100 * beats.mean(),
        "whole-period Sharpe of min nu, median over universes": np.median(sh_best),
        **{f"whole-period Sharpe of min nu, universe {u + 1}": sh_best[u] for u in range(U)},
        "whole-period percentile of min nu among random, median": np.median(pct),
        **{f"whole-period percentile, universe {u + 1}": pct[u] for u in range(U)},
        "assets in common with the previous step, min nu (mean)": best.common_prev.mean(),
    }
    return {k: float(x) for k, x in v.items()}


def rounded(v, dec):
    got = f"{v:.{dec}f}"
    if float(got) == 0:
        got = got.lstrip("-")
    return got


def whole_sharpes(daily):
    U, R = daily["random"].shape[:2]
    sh_b = np.array([EXP04.sharpe(daily["best"][u]) for u in range(U)])
    sh_r = np.array([[EXP04.sharpe(daily["random"][u, j]) for j in range(R)] for u in range(U)])
    return sh_b, sh_r


# ---------------------------------------------------------------- closed days
def closed_steps(dates, closed, starts, is_val):
    rows = []
    for s, t in enumerate(starts):
        r_in, r_out = L47.window_rows(t, closed, False)
        rows.append(dict(step=s + 1, part="validation" if is_val[s] else "test", est_first=str(dates[r_in[0]].date()),
                         est_last=str(dates[r_in[-1]].date()), test_first=str(dates[r_out[0]].date()),
                         test_last=str(dates[r_out[-1]].date()), closed_in_est=int(closed[r_in].sum()),
                         closed_in_test=int(closed[r_out].sum()), est_days_clean=int((~closed[r_in]).sum()),
                         test_days_clean=int((~closed[r_out]).sum())))
    return pd.DataFrame(rows)


def closed_exec_table(cnt):
    rows = []
    for (part, kind, k), (n, c) in sorted(cnt.items()):
        rows.append(dict(window="in sample" if part == "is" else "out of sample", basket=kind, execution=k,
                         n=n, on_closed_day=c, share=c / n if n else np.nan))
    t = pd.DataFrame(rows)
    tot = []
    for (w, b), g in t.groupby(["window", "basket"]):
        tot.append(dict(window=w, basket=b, execution="all", n=int(g.n.sum()), on_closed_day=int(g.on_closed_day.sum()),
                        share=g.on_closed_day.sum() / g.n.sum()))
    allr = dict(window="both", basket="both", execution="all", n=int(t.n.sum()), on_closed_day=int(t.on_closed_day.sum()),
                share=t.on_closed_day.sum() / t.n.sum())
    return pd.concat([t, pd.DataFrame(tot), pd.DataFrame([allr])], ignore_index=True)


def scripts_table():
    """Scripts of Parts I and II (experiments/exp00 .. exp31, plus the checks of 12/11 and posthoc): which read
    the price panel (load_prices, PRICES_PKL, prices.pkl), which drop the closed days (trading_panel or a
    holiday filter on the panel), and which use the outputs or the modules of a script that reads it."""
    files = sorted(p for p in (ROOT / "experiments").glob("*.py")
                   if re.match(r"exp(0\d|1\d|2\d|3[01])_", p.name) or p.name.startswith(("check_", "posthoc_")))
    txt = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in files}
    direct = {n for n, s in txt.items() if re.search(r"load_prices|PRICES_PKL|prices\.pkl", s)}
    drops = {n for n, s in txt.items() if re.search(r"trading_panel|\.diff\(.*==\s*0.*all\(axis=1\)", s)}
    outs = {n: sorted({m for m in re.findall(r"(exp\d\d)_[a-z0-9_]+\.(?:csv|parquet|json|pkl|npz)", s) if m != n[:5]})
            for n, s in txt.items()}
    mods_ = {n: sorted({m for m in re.findall(r"[\"'](exp\d\d)_[a-z0-9_]+[\"']", s) if m != n[:5]})
             for n, s in txt.items()}
    # panel-based: reads the panel, or reads the output files of a panel-based script (to a fixed point)
    based = set(direct)
    while True:
        new = {n for n in txt if n not in based and any(any(b.startswith(m + "_") for b in based) for m in outs[n])}
        if not new:
            break
        based |= new
    rows = []
    for n in sorted(txt):
        rows.append(dict(script=f"experiments/{n}", reads_panel=n in direct, drops_closed_days=n in drops,
                         reads_outputs_of=" ".join(outs[n]), loads_functions_of=" ".join(mods_[n]),
                         uses_closed_days=n in based and n not in drops))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- checks of the rule on simulated windows
def simulated_windows(n, seed=7, k=5, n_assets=30, vol=0.015, phi=0.8):
    """n windows of log prices (T_IN + T_OUT days, n_assets): random walks, with the first k assets made
    into a mean-reverting basket in half of them; random unit weights on the first k."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        T = cfg.T_IN + cfg.T_OUT
        S = np.log(100.0) + np.cumsum(rng.normal(0, vol, (T, n_assets)), axis=0)
        w = rng.normal(size=k)
        if i % 2:
            w = np.append(rng.normal(0, 0.5, k - 1), 1.0)
            u_ = np.zeros(T)
            for t in range(1, T):
                u_[t] = phi * u_[t - 1] + rng.normal(0, vol)
            S[:, k - 1] = (np.log(100.0) * w.sum() + u_ - S[:, :k - 1] @ w[:-1]) / w[-1]
        w = w / np.linalg.norm(w)
        out.append((S[:cfg.T_IN], S[cfg.T_IN:], list(range(k)), w))
    return out


def check_rules(log):
    """The 24 rules against backtest.run with the same overrides, the look-ahead test (truncation), and the
    initialisation of the test window (only the last L estimation days matter). Simulated windows only."""
    rows = []
    wins = simulated_windows(60)
    worst, same, n_tr = 0.0, True, 0
    for r in RULES:
        L_, e, s = r
        for S_in, S_out, idx, w in wins:
            mine = run_rule(S_in, S_out, idx, w, L_, e, s)
            ref = run(S_in, S_out, idx, w, z_lookback=L_, z_entry=e, z_stop=np.inf if s is None else s)
            worst = max(worst, float(np.max(np.abs(mine["daily_net_pnl"] - ref["daily_net_pnl"]))))
            same &= ([(a["entry"], a["exit"], a["side"], a["stop"]) for a in mine["trades"]]
                     == [(a["entry"], a["exit"], a["side"], a["stop"]) for a in ref["trades"]])
            n_tr += mine["n_trades"]
    rows.append(dict(check="24 rules vs backtest.run with the same overrides (60 simulated windows): max |daily diff|",
                     value=worst, limit=L47.TOL, ok=bool(worst < L47.TOL and same), note=f"same trade logs {same}; "
                     f"{n_tr} round trips"))
    # look-ahead: truncating the prices after day t leaves the signal up to t and the executed positions and daily
    # P&L up to t - 1 unchanged (day t is the forced liquidation of the truncated window)
    ok_la, n_cmp = True, 0
    for r in RULES:
        for S_in, S_out, idx, w in wins[:20]:
            full = run_rule(S_in, S_out, idx, w, *r)
            for t in range(5, cfg.T_OUT - 1, 7):
                tr = run_rule(S_in, S_out[:t + 1], idx, w, *r)
                ok_la &= bool(np.array_equal(tr["signal"], full["signal"][:t + 1])
                              and np.array_equal(tr["held"][:t], full["held"][:t])
                              and np.allclose(tr["daily_net_pnl"][:t], full["daily_net_pnl"][:t], rtol=0, atol=1e-12))
                n_cmp += 1
    rows.append(dict(check="look-ahead: prices truncated after day t, signal to t and positions and P&L to t-1 unchanged "
                           "(24 rules, 20 windows, every 7th day)", value=n_cmp, limit=np.nan, ok=ok_la, note=""))
    # initialisation: backtest.run uses the last Z_LOOKBACK estimation days only; rule47 the last L
    from src.backtest import zscore

    def needs_tail(fn, L_):
        """fn(S_in) on the whole estimation window equals fn on its last L_ rows, fails with L_ - 1 rows, and the
        z of the first test day (estimation tail plus that day) is defined: no warm-up inside the test window."""
        ok = True
        for S_in, S_out, idx, w in wins[:20]:
            ok &= bool(np.array_equal(fn(S_in, S_out, idx, w)["daily_net_pnl"],
                                      fn(S_in[-L_:], S_out, idx, w)["daily_net_pnl"]))
            try:
                fn(S_in[-(L_ - 1):], S_out, idx, w)
                ok = False
            except ValueError:
                pass
            z0 = zscore(np.vstack([S_in[-L_:], S_out[:1]])[:, idx] @ w, L_)[L_]
            ok &= bool(np.isfinite(z0))
        return ok

    ok_thesis = needs_tail(lambda a, b, i, w: run(a, b, i, w), cfg.Z_LOOKBACK)
    ok60 = all(needs_tail(lambda a, b, i, w, L_=L_: run_rule(a, b, i, w, L_, 1.0, None), L_) for L_ in (10, 20, 60))
    rows.append(dict(check="initialisation: backtest.run depends on the last Z_LOOKBACK estimation days only (z of the "
                           "first test days from the estimation tail, no warm-up inside the test window)",
                     value=np.nan, limit=np.nan, ok=ok_thesis, note="exp04.trade('oos', S_in, S_out, ...) passes the "
                     "whole estimation window; backtest.run prepends S_in[-L:]"))
    rows.append(dict(check="initialisation: rule47 with L = 10, 20, 60 depends on the last L estimation days only",
                     value=np.nan, limit=np.nan, ok=ok60, note="L = 60 uses the last 60 days of the estimation window"))
    t = pd.DataFrame(rows)
    log(t.to_string(index=False))
    return t


def time_grid_step(log):
    """Seconds of the grid on one step of one universe (simulated window, 101 baskets): the 24 rules with
    rule47 plus exp04's trade in and out of sample with the thesis rule (Table 4.1 on the clean panel)."""
    rng = np.random.default_rng(3)
    S = np.log(100.0) + np.cumsum(rng.normal(0, 0.015, (cfg.T_IN + cfg.T_OUT, cfg.N_ASSETS)), axis=0)
    S_in, S_out = S[:cfg.T_IN], S[cfg.T_IN:]
    baskets = [(sorted(rng.choice(cfg.N_ASSETS, cfg.K, replace=False).tolist()), rng.normal(size=cfg.K))
               for _ in range(cfg.WF_RANDOM + 1)]
    t0 = time.perf_counter()
    for r in RULES:
        for idx, w in baskets:
            run_rule(S_in, S_out, idx, w, *r)
    t1 = time.perf_counter()
    for idx, w in baskets:
        EXP04.trade("is", S_in[:20], S_in[20:], idx, w)
        EXP04.trade("oos", S_in, S_out, idx, w)
    t2 = time.perf_counter()
    log(f"timing on one simulated step: 24 rules x 101 baskets {t1 - t0:.1f} s; thesis rule in and out of sample "
        f"{t2 - t1:.1f} s")
    return t1 - t0, t2 - t1


# ---------------------------------------------------------------- step 0
def step0(log):
    head = header(log, "check")
    t_start = time.perf_counter()
    assert test_convention(), "VAR convention check failed"
    st = self_test(cfg.SEED)
    assert all(v for k, v in st.items() if k.endswith("_ok")), st
    log("test_convention and backtest.self_test: passed")
    prices, dates, closed, universes, starts, rng, is_val, ends = setup(log)
    n_steps = len(starts)
    checks = []

    def chk(name, value, ok, note=""):
        checks.append(dict(check=name, value=value, ok=bool(ok), note=note))
        log(f"  CHECK {name}: {value} -> {'ok' if ok else 'FAILED'} {note}")

    chk("closed days in the panel (trading_panel)", int(closed.sum()), int(closed.sum()) == 193)
    log("exp04's random strategies: oos_rand[u, j - 1, days] = daily P&L of random_j at each step, so the strategy j "
        "chains the j-th random support step by step; the percentile is percentile_of(Sharpe of the minimum, the 100 "
        "Sharpes): the share strictly below (src/diagnostics.py). Same definition as in the prompt.")

    # 0.1 reproduction
    enum, sec_enum = enumerate_panel("thesis", universes, closed, False, log)
    picks = L47.draw_picks(rng, enum, len(universes), n_steps)
    df, daily, cnt, par, sec_thesis = thesis_phase(universes, picks, closed, n_steps, log)
    _, E44 = mods()
    rep = E44.compare_exp04(df, log)
    rep.to_csv(RES / "check_repro.csv", index=False)
    chk("exp04 reproduced row by row (|a - b| <= 1e-10 max(1, |b|), NaN in the same places)",
        f"{int(rep.ok.sum())}/{len(rep)} columns", bool(rep.ok.all()))
    sh_b, sh_r = whole_sharpes(daily)
    vals = table41_values(df, sh_b, sh_r)
    t41 = pd.DataFrame([dict(quantity=k, value=vals[k], rounded=rounded(vals[k], d), printed=p,
                             ok=rounded(vals[k], d) == p) for k, (p, d) in PRINTED.items()])
    t41.to_csv(RES / "check_table41.csv", index=False)
    log(t41.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    chk("Table 4.1 and the numbers under it, at the printed digits", f"{int(t41.ok.sum())}/{len(t41)}", t41.ok.all())

    # the machinery of step 2 (grid_worker) with no closed day and the thesis rule only: exp04's numbers
    no_closed = np.zeros(len(dates), bool)
    th_cfg = [dict(name=rule_name(THESIS_RULE), L=20, e=2.0, s=4.0, delay=cfg.EXEC_DELAY, bps=cfg.COST_BPS,
                   fixed=cfg.COST_FIXED_LEG)]
    jobs = [(u, list(c), [picks[(u, s)] for s in range(n_steps)], [enum[(u, s)] for s in range(n_steps)], no_closed,
             th_cfg, is_val, True, str(log.path)) for u, c in enumerate(universes)]
    gr = sorted(pool_map(L47.grid_worker, jobs), key=lambda r: r["u"])
    ref = df.set_index(["universe", "step", "basket"])
    labels = ["best"] + [f"random_{j}" for j in range(1, cfg.WF_RANDOM + 1)]
    dmax = 0.0
    for r in gr:
        st_ = r["out"][0]["steps"]
        for s in range(n_steps):
            g = ref.loc[(r["u"] + 1, s + 1)].loc[labels]
            for k_, col in ((0, "oos_net_return"), (1, "oos_sharpe"), (2, "oos_n_trades")):
                a, b = st_[s, :, k_], g[col].to_numpy(float)
                assert np.array_equal(np.isnan(a), np.isnan(b))
                f = np.isfinite(a)
                dmax = max(dmax, float(np.max(np.abs(a[f] - b[f]) / np.maximum(1, np.abs(b[f])))))
        dmax = max(dmax, float(np.max(np.abs(r["out"][0]["sh_all"][0] - sh_b[r["u"]]))),
                   float(np.max(np.abs(r["out"][0]["sh_all"][1:] - sh_r[r["u"]]))))
    gdf = pd.DataFrame([row for r in gr for row in r["rows"]]).set_index(["universe", "step", "basket"]).loc[ref.index]
    for col in ("is_sharpe", "oos_sharpe", "is_half_life", "oos_half_life", "common_prev"):
        a, b = gdf[col].to_numpy(float), ref[col].to_numpy(float)
        f = np.isfinite(a) & np.isfinite(b)
        assert np.array_equal(np.isnan(a), np.isnan(b)), col
        dmax = max(dmax, float(np.max(np.abs(a[f] - b[f]) / np.maximum(1, np.abs(b[f])))))
    chk("step 2's grid_worker with no closed day and the thesis rule reproduces exp04 (per step, whole period, "
        "Table 4.1 columns): max relative difference", f"{dmax:.2e}", dmax < L47.TOL)

    # 0.3 the parametrised rule
    chk("rule47 (20, 2, 4) vs backtest.run on every exp04 row, in and out of sample: max |daily diff|",
        f"{par['daily']:.2e} over {par['n']} backtests (net {par['net']:.2e}; same trade logs {par['trades_same']})",
        par["daily"] < L47.TOL and par["net"] < L47.TOL and par["trades_same"])
    cr = check_rules(log)
    for _, r in cr.iterrows():
        chk(r.check, r.value, r.ok, r.note)

    # 0.2 closed days
    cs = closed_steps(dates, closed, starts, is_val)
    cs.to_csv(RES / "check_closed_steps.csv", index=False)
    in_est = np.zeros(len(dates), bool)
    in_test = np.zeros(len(dates), bool)
    for t in starts:
        in_est[t - cfg.T_IN:t] = True
        in_test[t:t + cfg.T_OUT] = True
    log(f"closed days in the estimation windows: per step {cs.closed_in_est.min()} .. {cs.closed_in_est.max()} "
        f"(mean {cs.closed_in_est.mean():.1f}); distinct {int((closed & in_est).sum())} of {int(closed.sum())}")
    log(f"closed days in the test windows: per step {cs.closed_in_test.min()} .. {cs.closed_in_test.max()} "
        f"(mean {cs.closed_in_test.mean():.1f}); total {int(cs.closed_in_test.sum())} (each test day in one window); "
        f"distinct {int((closed & in_test).sum())}")
    ce = closed_exec_table(cnt)
    ce.to_csv(RES / "check_closed_exec.csv", index=False)
    log("exp04's executions on a closed day (at the price of the signal day):")
    log(ce.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    sc = scripts_table()
    sc.to_csv(RES / "check_closed_scripts.csv", index=False)
    log("scripts of Parts I and II and the closed days:")
    log(sc.to_string(index=False))
    uses = int(cs.closed_in_est.sum() + cs.closed_in_test.sum()) > 0
    log(f"exp04 uses the closed days: {uses}")

    # 0.5 clean windows, 0.6 split
    log(f"clean panel: estimation windows {cs.est_days_clean.min()} .. {cs.est_days_clean.max()} days "
        f"(mean {cs.est_days_clean.mean():.1f}); test windows {cs.test_days_clean.min()} .. {cs.test_days_clean.max()} "
        f"(mean {cs.test_days_clean.mean():.1f}); in sample the thesis rule warms up on the first 20 and trades the rest")
    v, te = cs[cs.part == "validation"], cs[cs.part == "test"]
    split = pd.DataFrame([dict(part=p, steps=len(g), first_step=int(g.step.min()), last_step=int(g.step.max()),
                               first_day=g.test_first.iloc[0], last_day=g.test_last.iloc[-1],
                               days_thesis_panel=len(g) * cfg.T_OUT, days_clean_panel=int(g.test_days_clean.sum()))
                          for p, g in (("validation", v), ("test", te))])
    split.to_csv(RES / "check_split.csv", index=False)
    log(split.to_string(index=False))

    # 0.7 the smallest difference the test can see: the random strategies only, thesis panel and rule
    test_idx = np.concatenate([np.arange(s * cfg.T_OUT, (s + 1) * cfg.T_OUT) for s in range(n_steps) if not is_val[s]])
    Tj = np.array([np.mean([EXP04.sharpe(daily["random"][u, j, test_idx]) for u in range(len(universes))])
                   for j in range(cfg.WF_RANDOM)])
    q = np.percentile(Tj, [2.5, 50, 97.5])
    srt = np.sort(Tj)
    md = pd.DataFrame([dict(measure="median of the 100 T_j", value=q[1]),
                       dict(measure="2.5th percentile", value=q[0]), dict(measure="97.5th percentile", value=q[2]),
                       dict(measure="second largest T_j (p < 0.05 with the preregistered p needs at most one T_j >= T)",
                            value=srt[-2]),
                       dict(measure="largest T_j", value=srt[-1]),
                       dict(measure="test days (thesis panel)", value=len(test_idx))])
    md.to_csv(RES / "check_mindiff.csv", index=False)
    log("smallest visible difference (random strategies, thesis panel and rule, test steps; T_j = mean over the "
        "universes of the Sharpe of the chained test days):")
    log(md.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # 0.8 times
    g_sec, is_sec = time_grid_step(log)
    per_u_grid = n_steps * (g_sec * (24 + 3) / 24 + is_sec)
    est = dict(enum_thesis=sec_enum, thesis_trading=sec_thesis, enum_clean=sec_enum, grid=per_u_grid * 1.3,
               overhead=120.0)
    total_h = sum(est.values()) / 3600
    tt = pd.DataFrame([dict(item=k, seconds=v) for k, v in est.items()] + [dict(item="total_hours", seconds=total_h)])
    tt.to_csv(RES / "check_times.csv", index=False)
    log(f"estimated step 2: enumeration thesis {sec_enum / 60:.1f} min + thesis trading {sec_thesis / 60:.1f} min + "
        f"enumeration clean {sec_enum / 60:.1f} min + grid {per_u_grid * 1.3 / 60:.1f} min (one universe per process, "
        f"41 steps, 24 rules plus 3 variants, x1.3) + 2 min = {total_h:.2f} h (limit {L47.MAX_HOURS} h)")
    chk("estimated time of step 2 under 2 hours", f"{total_h:.2f} h", total_h <= L47.MAX_HOURS)
    pd.DataFrame(checks).to_csv(RES / "check_step0.csv", index=False)
    log(f"step 0 done: {(time.perf_counter() - t_start) / 60:.1f} min; all checks passed: "
        f"{all(c['ok'] for c in checks)}")


# ---------------------------------------------------------------- step 2
def prereg_committed(log):
    last = L47.git("log", "-1", "--format=%H %cI", "--", str(PREREG.relative_to(ROOT).as_posix()))
    dirty = L47.git("status", "--porcelain", "--", str(PREREG.relative_to(ROOT).as_posix()))
    if not last or dirty:
        raise SystemExit(f"preregistration.md not committed or changed after the commit ({dirty!r}): stop")
    log(f"preregistration committed: {last}; md5 {L47.md5(PREREG)}")


def choose(scores, order):
    """Index of the highest score; ties: the thesis rule if among them, else the first in `order`."""
    sc = np.asarray(scores, float)
    top = np.nanmax(sc)
    tied = [i for i in order if sc[i] == top]
    th = RULES.index(THESIS_RULE)
    return th if th in tied else tied[0]


def perm_p(T, Tj):
    Tj = Tj[np.isfinite(Tj)]
    n = len(Tj)
    p_hi = (1 + np.sum(Tj >= T)) / (n + 1)
    p_lo = (1 + np.sum(Tj <= T)) / (n + 1)
    return dict(T=float(T), Tj_median=float(np.median(Tj)), Tj_p975=float(np.percentile(Tj, 97.5)),
                percentile=float(100 * np.mean(Tj < T)), p_high=float(p_hi), p_low=float(p_lo),
                p=float(min(1.0, 2 * min(p_hi, p_lo))), n_random=int(n))


def step2(log):
    head = header(log, "run")
    prereg_committed(log)
    t_start = time.perf_counter()
    prices, dates, closed, universes, starts, rng, is_val, ends = setup(log)
    U, n_steps, R = len(universes), len(starts), cfg.WF_RANDOM
    E32, E44 = mods()

    # ---- thesis panel, thesis rule: reproduction again, closed-day executions
    enum, _ = enumerate_panel("thesis", universes, closed, False, log)
    picks = L47.draw_picks(rng, enum, U, n_steps)
    df_t, daily_t, cnt, par, _ = thesis_phase(universes, picks, closed, n_steps, log)
    rep = E44.compare_exp04(df_t, log)
    if not rep.ok.all() or not (par["daily"] < L47.TOL and par["trades_same"]):
        raise SystemExit("exp04 not reproduced or rule47 differs from backtest.run: stop")
    sh_bt, sh_rt = whole_sharpes(daily_t)
    vals_t = table41_values(df_t, sh_bt, sh_rt)

    # ---- clean panel
    enum_c, _ = enumerate_panel("clean", universes, closed, True, log)
    same_valid = all(np.array_equal(enum[k]["invalid"], enum_c[k]["invalid"]) for k in enum)
    same_best = sum(enum[k]["best"] == enum_c[k]["best"] for k in enum)
    log(f"clean panel: same invalid supports as the thesis panel in every window: {same_valid} (so exp04's stream "
        f"would draw the same random supports); minimum unchanged in {same_best} of {len(enum)} windows")
    configs = [dict(name=rule_name(r), L=r[0], e=r[1], s=r[2], delay=cfg.EXEC_DELAY, bps=cfg.COST_BPS,
                    fixed=cfg.COST_FIXED_LEG) for r in RULES]
    t0 = time.perf_counter()
    jobs = [(u, list(c), [picks[(u, s)] for s in range(n_steps)], [enum_c[(u, s)] for s in range(n_steps)], closed,
             configs, is_val, True, str(log.path)) for u, c in enumerate(universes)]
    res = sorted(pool_map(L47.grid_worker, jobs), key=lambda r: r["u"])
    log(f"grid (24 rules, clean panel): {(time.perf_counter() - t0) / 60:.1f} min; clean minimum: weights of the "
        f"main pass vs the enumeration max diff {max(r['wdiff'] for r in res):.1e}; supports without weights on the "
        f"clean window {sum(r['invalid'] for r in res)}")
    df_c = pd.DataFrame([row for r in res for row in r["rows"]])
    n_days = res[0]["n_days"]
    val_days, test_days = res[0]["val_days"], res[0]["test_days"]
    # whole period, thesis rule, clean panel (Table 4.1)
    ti = RULES.index(THESIS_RULE)

    def arr(key, ci, out_key="out"):
        return np.stack([r[out_key][ci][key] for r in res])

    sh_val =np.stack([arr("sh_val", c) for c in range(len(RULES))])      # (rules, U, 101)
    sh_test = np.stack([arr("sh_test", c) for c in range(len(RULES))])
    steps_arr = np.stack([arr("steps", c) for c in range(len(RULES))])    # (rules, U, steps, 101, 5)
    best_daily = np.stack([arr("best_daily", c) for c in range(len(RULES))])   # (rules, U, days)

    # ---- validation and the choice
    v_min = sh_val[:, :, 0].mean(axis=1)                                  # mean over universes, minimum
    v_rnd = np.nanmedian(sh_val[:, :, 1:], axis=2).mean(axis=1)          # mean over universes of the median random
    order = list(range(len(RULES)))
    c_min, c_rnd = choose(v_min, order), choose(v_rnd, order)
    log(f"validation: rule of the minimum {rule_name(RULES[c_min])} (mean Sharpe {v_min[c_min]:+.3f}; thesis rule "
        f"{v_min[ti]:+.3f}); rule of the random supports {rule_name(RULES[c_rnd])} (mean median {v_rnd[c_rnd]:+.3f})")
    vg = []
    for i, r in enumerate(RULES):
        d = dict(rule=rule_name(r), L=r[0], e=r[1], s="none" if r[2] is None else r[2], thesis=i == ti,
                 chosen_min=i == c_min, chosen_random=i == c_rnd, min_mean=v_min[i], random_median_mean=v_rnd[i])
        for u in range(U):
            d[f"min_u{u + 1}"] = sh_val[i, u, 0]
        for u in range(U):
            d[f"random_median_u{u + 1}"] = np.nanmedian(sh_val[i, u, 1:])
        vg.append(d)
    pd.DataFrame(vg).to_csv(RES / "validation_grid.csv", index=False)

    # ---- test: T and T_j per rule
    T_all = sh_test[:, :, 0].mean(axis=1)
    Tj_all = sh_test[:, :, 1:].mean(axis=1)                              # (rules, 100)
    b_min = int(np.nanargmax(T_all))
    b_rnd = int(np.nanargmax(np.nanmedian(Tj_all, axis=1)))
    roles = {"chosen_min": c_min, "thesis": ti, "chosen_random": c_rnd, "best_post_min": b_min, "best_post_random": b_rnd}
    main = perm_p(T_all[c_min], Tj_all[c_min])
    success = bool(main["T"] > main["Tj_median"] and main["p"] < 0.05 and main["T"] > 0)
    if success:
        reading = "successo: con soglie tarate in validazione il paniere a nu minima batte il caso e guadagna al netto"
    elif main["T"] > main["Tj_median"] and main["p"] < 0.05:
        reading = "batte il caso ma non si negozia (T <= 0)"
    else:
        reading = "anche con soglie tarate il paniere a nu minima non si distingue dal caso fuori campione"
    log(f"main test ({rule_name(RULES[c_min])}): T {main['T']:+.3f}, median T_j {main['Tj_median']:+.3f}, percentile "
        f"{main['percentile']:.0f}, p {main['p']:.3f} -> success {success}; {reading}")

    # ---- variants of the chosen rule: no delay, 0 and 2 bp without the fixed dollar; whole period, thesis rule
    r0 = RULES[c_min]
    var_cfg = [dict(name="no_delay", L=r0[0], e=r0[1], s=r0[2], delay=0, bps=cfg.COST_BPS, fixed=cfg.COST_FIXED_LEG),
               dict(name="cost_0bp", L=r0[0], e=r0[1], s=r0[2], delay=cfg.EXEC_DELAY, bps=0.0, fixed=0.0),
               dict(name="cost_2bp", L=r0[0], e=r0[1], s=r0[2], delay=cfg.EXEC_DELAY, bps=2.0, fixed=0.0)]
    t0 = time.perf_counter()
    jobs = [(u, list(c), [picks[(u, s)] for s in range(n_steps)], [enum_c[(u, s)] for s in range(n_steps)], closed,
             var_cfg, is_val, False, str(log.path)) for u, c in enumerate(universes)]
    res_v = sorted(pool_map(L47.grid_worker, jobs), key=lambda r: r["u"])
    log(f"variants of the chosen rule: {(time.perf_counter() - t0) / 60:.1f} min")
    # Table 4.1 on the clean panel: the thesis rule, whole period = every test window chained (exp04's definition)
    sh_all = arr("sh_all", ti)                                            # (U, 101)
    vals_c = table41_values(df_c, sh_all[:, 0], sh_all[:, 1:])

    # ---- outputs
    write_outputs(log, dates, closed, starts, is_val, cnt, vals_t, vals_c, df_t, df_c, roles, steps_arr, sh_test,
                  sh_val, T_all, Tj_all, main, success, reading, res_v, var_cfg, best_daily, test_days, val_days,
                  v_min, c_min, c_rnd, ti, U, n_steps)
    log(f"step 2 done: {(time.perf_counter() - t_start) / 60:.1f} min")


def write_outputs(log, dates, closed, starts, is_val, cnt, vals_t, vals_c, df_t, df_c, roles, steps_arr, sh_test,
                  sh_val, T_all, Tj_all, main, success, reading, res_v, var_cfg, best_daily, test_days, val_days,
                  v_min, c_min, c_rnd, ti, U, n_steps):
    E32, _ = mods()
    # closed_days.csv
    cs = closed_steps(dates, closed, starts, is_val)
    ce = closed_exec_table(cnt)
    sc = scripts_table()
    cd = pd.concat([cs.assign(section="per step"), ce.assign(section="exp04 executions"),
                    sc.assign(section="scripts")], ignore_index=True)
    cd = cd[["section"] + [c for c in cd.columns if c != "section"]]
    cd.to_csv(RES / "closed_days.csv", index=False)

    # table41_clean.csv
    t41 = pd.DataFrame([dict(quantity=k, printed=p, thesis_panel=vals_t[k], clean_panel=vals_c[k])
                        for k, (p, d) in PRINTED.items()])
    t41.to_csv(RES / "table41_clean.csv", index=False)
    log("Table 4.1, thesis panel vs clean panel (thesis rule):")
    log(t41.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # steps.csv
    rows = []
    key = ["net_return", "sharpe", "n_trades", "n_stops", "days_in_market"]
    for role, ci in roles.items():
        for u in range(U):
            for s in range(n_steps):
                x = steps_arr[ci, u, s]                     # (101, 5)
                d = dict(role=role, rule=rule_name(RULES[ci]), universe=u + 1, step=s + 1,
                         part="validation" if is_val[s] else "test", oos_start=str(dates[starts[s]].date()))
                for k_, name in enumerate(key):
                    d[f"min_{name}"] = x[0, k_]
                    d[f"rnd_med_{name}"] = np.nanmedian(x[1:, k_])
                rows.append(d)
    st = pd.DataFrame(rows)
    st.to_csv(RES / "steps.csv", index=False)

    # strategies_test.csv
    rows = []
    for role, ci in roles.items():
        for u in range(U):
            rows.append(dict(role=role, rule=rule_name(RULES[ci]), universe=u + 1, strategy="best",
                             sharpe_test=sh_test[ci, u, 0], sharpe_validation=sh_val[ci, u, 0]))
            for j in range(1, cfg.WF_RANDOM + 1):
                rows.append(dict(role=role, rule=rule_name(RULES[ci]), universe=u + 1, strategy=f"random_{j}",
                                 sharpe_test=sh_test[ci, u, j], sharpe_validation=sh_val[ci, u, j]))
    pd.DataFrame(rows).to_csv(RES / "strategies_test.csv", index=False)

    # summary.csv and tests.csv
    sm = []

    def add(block, config, measure, value):
        sm.append(dict(block=block, config=config, measure=measure, value=float(value)))

    tests = [dict(test="main", rule=rule_name(RULES[c_min]), **main, success=success, reading=reading)]
    for role, ci in roles.items():
        pp = perm_p(T_all[ci], Tj_all[ci])
        if role != "chosen_min":
            tests.append(dict(test=f"descriptive: {role}" + (" (looks at the test, not tradable)"
                                                              if role.startswith("best_post") else ""),
                              rule=rule_name(RULES[ci]), **pp, success=np.nan, reading=""))
        for k_, v in pp.items():
            add(role, rule_name(RULES[ci]), k_, v)
        for u in range(U):
            add(role, rule_name(RULES[ci]), f"sharpe_min_u{u + 1}", sh_test[ci, u, 0])
            add(role, rule_name(RULES[ci]), f"percentile_min_u{u + 1}",
                percentile_of(sh_test[ci, u, 0:1], sh_test[ci, u, 1:]))
        tst = st[(st.role == role) & (st.part == "test")]
        add(role, rule_name(RULES[ci]), "share of test steps (universe x step) where the minimum beats the median "
            "random (Sharpe)", (tst.min_sharpe > tst.rnd_med_sharpe).mean())
        dstep = (tst.min_net_return - tst.rnd_med_net_return).groupby(tst.step).mean()
        w = wilcoxon(dstep.values, alternative="two-sided") if (dstep != 0).any() else None
        add(role, rule_name(RULES[ci]), "Wilcoxon per step (mean over universes of min - median random net return): "
            "median difference", dstep.median())
        add(role, rule_name(RULES[ci]), "Wilcoxon per step: p (two-sided)", w.pvalue if w is not None else 1.0)
        add(role, rule_name(RULES[ci]), "Wilcoxon per step: steps", len(dstep))
        x = steps_arr[ci][:, ~is_val]                             # (U, test steps, 101, 5)
        n_test_days = len(test_days)
        for lab, sl in (("min", slice(0, 1)), ("random median", slice(1, None))):
            trd = x[:, :, sl, 2].sum(axis=1)                      # round trips per strategy and universe
            dim = x[:, :, sl, 4].sum(axis=1)
            dur = np.where(trd > 0, dim / np.maximum(trd, 1), np.nan)
            f = (lambda a: np.nanmedian(a, axis=1).mean()) if lab != "min" else (lambda a: a[:, 0].mean())
            add(role, rule_name(RULES[ci]), f"{lab}: round trips on the test (mean over universes)", f(trd))
            add(role, rule_name(RULES[ci]), f"{lab}: mean duration of a position, days", f(dur))
            add(role, rule_name(RULES[ci]), f"{lab}: share of test days in a position", f(dim / n_test_days))
    # variants of the chosen rule
    for k_, c in enumerate(var_cfg):
        sh_t = np.stack([r["out"][k_]["sh_test"] for r in res_v])    # (U, 101)
        pp = perm_p(sh_t[:, 0].mean(), sh_t[:, 1:].mean(axis=0))
        tests.append(dict(test=f"descriptive: chosen rule, {c['name']}", rule=rule_name(RULES[c_min]), **pp,
                          success=np.nan, reading=""))
        for kk, v in pp.items():
            add(f"variant {c['name']}", rule_name(RULES[c_min]), kk, v)
    # Deflated Sharpe Ratio: the book of the five universes (sum of their daily net P&L) with the chosen rule on
    # the test days; trials: the 24 rules, daily Sharpe of the same book on the validation days
    book_t = best_daily[c_min][:, test_days].sum(axis=0)
    book_v = best_daily[:, :, val_days].sum(axis=1)                  # (rules, days)
    sr = book_t.mean() / book_t.std(ddof=1)
    trials = book_v.mean(axis=1) / book_v.std(axis=1, ddof=1)
    dsr, sr0 = E32.deflated_sharpe(sr, trials, len(book_t), float(skew(book_t)), float(kurtosis(book_t, fisher=False)))
    for k_, v in (("book Sharpe on the test (annualised)", sr * np.sqrt(252)),
                  ("expected maximum of the 24 trials, sr0 (annualised)", sr0 * np.sqrt(252)),
                  ("DSR", dsr), ("trials", 24), ("test days", len(book_t))):
        add("deflated Sharpe ratio", rule_name(RULES[c_min]), k_, v)
    tests.append(dict(test="descriptive: deflated Sharpe ratio of the book of the five universes",
                      rule=rule_name(RULES[c_min]), T=sr * np.sqrt(252), p=1 - dsr, success=np.nan,
                      reading=f"DSR {dsr:.3f}, sr0 {sr0 * np.sqrt(252):+.3f} annualised"))
    # predictions
    th_med = vals_c["Sharpe, min nu, out of sample"]
    th_pct = vals_c["whole-period percentile of min nu among random, median"]
    cs = closed_steps(dates, closed, starts, is_val)
    preds = [("1. exp04 usa i giorni chiusi (85%)", bool(cs.closed_in_est.sum() + cs.closed_in_test.sum() > 0)),
             ("2. pannello pulito, regola della tesi: mediana fuori campione della nu minima in [-0,26; -0,16] e "
              "percentile mediano in [30; 70] (80%)", bool(-0.26 <= th_med <= -0.16 and 30 <= th_pct <= 70)),
             ("3. regola scelta per la nu minima diversa da quella della tesi (75%)", bool(c_min != ti)),
             ("4. T in [-0,5; +0,1] (75%)", bool(-0.5 <= main["T"] <= 0.1)),
             ("5. successo del test principale (5%)", success)]
    for t_, ok in preds:
        tests.append(dict(test=f"prediction {t_}", rule="", success=ok, reading="holds" if ok else "does not hold"))
    pd.DataFrame(sm).to_csv(RES / "summary.csv", index=False)
    pd.DataFrame(tests).to_csv(RES / "tests.csv", index=False)
    log(pd.DataFrame(tests)[["test", "rule", "T", "percentile", "p", "success", "reading"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--run", action="store_true")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    log = L47.Log(RES / "log.txt")
    L47.keep_awake()
    step0(log) if a.check else step2(log)


if __name__ == "__main__":
    main()
