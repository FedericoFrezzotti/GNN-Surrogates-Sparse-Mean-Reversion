"""exp48 (extra, separate from the thesis): Part III with the dividends.

exp34's five configurations (CNN with costs, CNN without costs, rev20, rev5,
OU) on 2017-01-03 .. 2025-11-20 in the timings (a), (b) and (c) of exp34 and
exp42, with total returns R + delta in place of the panel's R, delta the
dividend yield implied by Yahoo's Close and Adj Close. Level A: the same
positions as exp34; level B: the rules recomputed on the residuals of the total
returns; level C: only if exp34 saved the networks' parameters.

    python -I -B extra/exp48_dividends/exp48_dividends.py --check   # step 0: checks and times
    python -I -B extra/exp48_dividends/exp48_dividends.py --run     # step 2: the experiment

Everything written stays in extra/exp48_dividends/. exp34's main/analyze,
Numbers and exp42's writing functions are never called (exp42's data_check
with write=False).
"""
import sys
sys.dont_write_bytecode = True

import pathlib, time, argparse, datetime, platform, math

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib48 as L                                       # noqa: E402  (puts the repo root on sys.path)

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

EXP42, EXP34, EXP33, EXP32, cfg = L.EXP42, L.EXP34, L.EXP33, L.EXP32, L.cfg
RES = L.RES

READ_FILES = [
    L.ROOT / "data" / "prices.pkl", cfg.YIELDS_CSV, cfg.PRICES_XLSX,
    cfg.RESULTS / "exp34_weights.npz", cfg.RESULTS / "exp34_daily.parquet", cfg.RESULTS / "exp34_bands.csv",
    cfg.RESULTS / "exp34_rules.csv", cfg.RESULTS / "exp34_summary.csv", cfg.RESULTS / "exp34_years.csv",
    L.YAHOO, L.DATA_CHECK, L.EXP42_RES / "daily.parquet", L.EXP42_RES / "summary.csv", L.EXP42_RES / "tests.csv",
    L.CHECK1211, cfg.RESULTS / "check_2026-11-12_dividends_yahoo.csv",
    L.ROOT / "experiments" / "exp32_residual_ltr.py", L.ROOT / "experiments" / "exp33_gpz_replication.py",
    L.ROOT / "experiments" / "exp33b_addendum.py", L.ROOT / "experiments" / "exp34_cost_aware.py",
    L.ROOT / "extra" / "exp42_open_execution" / "exp42_open_execution.py",
    L.ROOT / "experiments" / "check_2026_11_12_dividends.py", L.ROOT / "config.py",
]


def header(log, mode):
    import torch
    log(f"\n==== exp48 --{mode}, {datetime.datetime.now().isoformat(timespec='seconds')}")
    head = L.git("rev-parse", "HEAD")
    tag = L.git("rev-parse", "--verify", "--quiet", "consegna-17-11^{commit}")
    log(f"HEAD {head}; tag consegna-17-11 {'exists -> ' + tag if tag else 'MISSING'}")
    log(f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, torch {torch.__version__}")
    av, tot = L.free_ram()
    log(f"RAM available {av / 2**30:.2f} GiB of {tot / 2**30:.1f}")
    return head, bool(tag)


def file_rows(log):
    rows = []
    for p in READ_FILES:
        rows.append(dict(file=str(p.relative_to(L.ROOT)).replace("\\", "/"), md5=L.md5(p), bytes=p.stat().st_size))
    for r in rows:
        log(f"  md5 {r['md5']}  {r['file']}")
    ok = [r for r in rows if r["file"].endswith("yahoo_ohlc_2026-11-15.parquet")][0]["md5"] == L.YAHOO_MD5
    log(f"  Yahoo parquet md5 as in the prompt: {ok}")
    return rows, ok


def network_files(log):
    """Step 0.1: does exp34 keep the networks' parameters anywhere? Files and code."""
    pats = ("*.pt", "*.pth", "*.ckpt", "*.safetensors", "*state_dict*")
    found = []
    for pat in pats:
        for p in L.ROOT.rglob(pat):
            if ".git" not in p.parts:
                found.append(str(p.relative_to(L.ROOT)))
    code = {}
    for name in ("exp33_gpz_replication.py", "exp34_cost_aware.py"):
        txt = (L.ROOT / "experiments" / name).read_text(encoding="utf-8")
        code[name] = [k for k in ("torch.save", "state_dict", "pickle.dump", "joblib") if k in txt]
    z = np.load(cfg.RESULTS / "exp34_weights.npz", allow_pickle=True)
    keys = {k: tuple(z[k].shape) for k in z.files}
    d = pd.read_parquet(cfg.RESULTS / "exp34_daily.parquet")
    caches = sorted(p.name for p in cfg.RESULTS.iterdir() if p.is_dir())
    log(f"step 0.1: exp34_weights.npz keys {keys}")
    log(f"  exp34_daily.parquet {d.shape}, columns {list(d.columns)}, configs {sorted(d.config.unique())}, "
        f"timings {sorted(d.timing.unique())}")
    log(f"  parameter files in the repo ({', '.join(pats)}): {found or 'none'}; in exp33/exp34 code: {code}")
    log(f"  cache folders in results/: {caches} (none belongs to exp33 or exp34)")
    # level C needs exp34's own networks (exp33/exp34 files or code that saves them); other experiments' files do not count
    level_c = any(("exp34" in f or "exp33" in f) for f in found) or any(code.values())
    log(f"  level C: {'possible' if level_c else 'NOT possible: exp34 saved the traded weights, not the networks'}")
    rows = [dict(part="files", item="npz_keys", value=str(keys)), dict(part="files", item="daily_shape", value=str(d.shape)),
            dict(part="files", item="parameter_files", value=str(found)), dict(part="files", item="code_saving", value=str(code)),
            dict(part="files", item="results_caches", value=str(caches)), dict(part="files", item="level_c", value=level_c)]
    return rows, level_c


def check_open(ctx, Y, log):
    """Step 0.2, timing (c): exp42's open-to-open returns (data_check, write=False) and the series of every
    configuration against exp42's daily.parquet, summary.csv and tests.csv."""
    dc = EXP42.data_check(ctx, Y, log, write=False)
    Xo = dc["Xo"]
    S = L.series_all(ctx["H"], ctx["X"], Xo, ctx)
    old = pd.read_parquet(L.EXP42_RES / "daily.parquet")
    test_dates = ctx["dates"][ctx["test_lo"]:ctx["test_hi"] + 1]
    gmax = 0.0
    for (c, s), ser in S.items():
        seed = str(s + 1) if c in L.NETS else "-"
        o = old[(old.config == c) & (old.timing == "open") & (old.seed == seed)].sort_values("date")
        assert np.array_equal(pd.DatetimeIndex(o.date).values, test_dates.values)
        for col in ("gross", "turnover", "short"):
            gmax = max(gmax, float(np.max(np.abs(o[col].to_numpy() - ser["open"][col]))))
    T = L.stat_rows(S, L.TIM, "exp42")
    summ = pd.read_csv(L.EXP42_RES / "summary.csv", dtype={"seed": str})
    sgap = 0.0
    for _, r in T.iterrows():
        o = summ[(summ.config == r.config) & (summ.timing == r.timing) & (summ.seed == r.seed)]
        assert len(o) == 1
        for col in ("sharpe_gross", "sharpe_net_two", "sharpe_net_two_short", "mu_gross", "sigma_gross", "turnover", "short"):
            sgap = max(sgap, abs(float(o[col].iloc[0]) - float(r[col])))
    tests = pd.read_csv(L.EXP42_RES / "tests.csv")
    mine = L.lw(S, "open", "rev5", "x") + L.lw(S, "open", "rev20", "x") + L.lw(S, "paper", "rev20", "x") \
        + L.lw(S, "delay", "rev20", "x")
    lgap = 0.0
    for r in mine:
        o = tests[(tests.timing == r["timing"]) & (tests.item == r["item"])]
        assert len(o) >= 1, r["item"]
        lgap = max(lgap, abs(float(o.value.iloc[0]) - r["value"]), abs(float(o.p.iloc[0]) - r["p"]),
                   abs(float(o.se.iloc[0]) - r["se"]))
    ok = gmax < L.TOL and sgap < L.TOL and lgap < L.TOL and not dc["stop"]
    log(f"check (c) vs exp42: daily max gap {gmax:.2e}, summary max gap {sgap:.2e}, Ledoit-Wolf max gap {lgap:.2e}; "
        f"exp42 stop rule {'STOP' if dc['stop'] else 'passed'} -> {'OK' if ok else 'FAILED'}")
    rows = [dict(part="check_c", item="daily_max_gap", value=gmax, holds=gmax < L.TOL),
            dict(part="check_c", item="summary_max_gap", value=sgap, holds=sgap < L.TOL),
            dict(part="check_c", item="lw_max_gap", value=lgap, holds=lgap < L.TOL)]
    return rows, ok, dc, S


def dividend_checks(pc, Y, dcsv, log):
    """Steps 0.3 and 0.4 on the literal rule (the prompt), with the refined rule reported next to it."""
    out = {}
    for rule in ("literal", "refined"):
        out[rule] = L.dividends(pc, Y, dcsv, rule)
    dv = out["literal"]
    E, acc, dates, R = dv["events"], dv["acc"], pc["dates"], pc["R"]
    cnt = dv["counts"]
    log(f"dividends: {cnt['events']} events with delta >= 1 bp on accepted stocks ({cnt['accepted']} stocks), "
        f"anomalies (delta <= -1 bp) {cnt['anomalies']}, extraordinary (> 10%) {cnt['extraordinary']}, Yahoo days "
        f"not in the panel {cnt['yahoo_days_not_in_panel']}: events moved to the next panel day {cnt['moved']}, "
        f"after the last panel day (dropped) {cnt['outside']}")
    rows = []
    # 0.3: the panel on the ex-days with delta > 0.2%
    m = (E.delta > L.EX_CHECK) & ~E.outside
    d1 = (E.r_panel - E.r_close)[m]
    d2 = (E.r_panel - E.r_adj)[m]
    dl = E.delta[m]
    c03 = dict(n=int(m.sum()), mean_delta=float(dl.mean()), median_delta=float(dl.median()),
               mean_panel_minus_close=float(d1.mean()), median_panel_minus_close=float(d1.median()),
               mean_panel_minus_adj=float(d2.mean()), median_panel_minus_adj=float(d2.median()),
               share_panel_within_1e3_of_close=float((d1.abs() < 1e-3).mean()),
               share_panel_within_1e3_of_adj=float((d2.abs() < 1e-3).mean()),
               share_closer_to_close=float((E.panel_closer_to[m] == "close").mean()))
    follows_close = abs(c03["median_panel_minus_close"]) < 1e-4 and \
        abs(c03["median_panel_minus_adj"] + c03["median_delta"]) < 0.1 * c03["median_delta"]
    has_div = abs(c03["median_panel_minus_adj"]) < 1e-4
    log("step 0.3, ex-days with delta > 0.2% (accepted, 2005-2025): " + ", ".join(
        f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in c03.items()))
    log(f"  the panel follows Close on the ex-days: {follows_close}; the panel has the dividends (follows Adj Close): "
        f"{has_div}")
    rows += [dict(part="check_0.3", item=k, value=v) for k, v in c03.items()]
    rows += [dict(part="check_0.3", item="panel_follows_close", value=float(follows_close), holds=follows_close),
             dict(part="check_0.3", item="panel_has_dividends_STOP", value=float(has_div), holds=not has_div)]
    for period, mm in (("2005_2016", E.panel_date < pd.Timestamp(cfg.COST_TEST_START)),
                       ("2017_2025", E.panel_date >= pd.Timestamp(cfg.COST_TEST_START))):
        sub = E[mm & ~E.outside]
        rows += [dict(part="check_0.3_events", item=f"{period}_events", value=len(sub)),
                 dict(part="check_0.3_events", item=f"{period}_panel_within_1e3_of_close", value=int(sub.panel_within_1e3_of_close.sum())),
                 dict(part="check_0.3_events", item=f"{period}_panel_closer_to_adj", value=int((sub.panel_closer_to == "adj").sum())),
                 dict(part="check_0.3_events", item=f"{period}_kept_refined", value=int(sub.kept_refined.sum())),
                 dict(part="check_0.3_events", item=f"{period}_sum_delta_literal", value=float(sub.delta.sum())),
                 dict(part="check_0.3_events", item=f"{period}_sum_delta_refined", value=float(sub.delta[sub.kept_refined].sum()))]
        log(f"  {period}: {len(sub)} events; panel within 1e-3 of Close {int(sub.panel_within_1e3_of_close.sum())}; "
            f"panel closer to Adj Close {int((sub.panel_closer_to == 'adj').sum())}; kept by the refined rule "
            f"{int(sub.kept_refined.sum())}")
    old = pd.read_csv(L.CHECK1211)
    log(f"  check of 12/11 (results/check_2026-11-12_dividends.csv): {len(old)} stocks "
        f"{list(old.ticker)}, verdicts {sorted(old.verdict.unique())}; median |r_file - r_Close| on the ex-days "
        f"{old.exdiv_med_abs_diff_close.max():.1e} (max over stocks), |r_file - r_Adj| "
        f"{old.exdiv_med_abs_diff_adj.min():.4f} (min over stocks)")
    rows.append(dict(part="check_0.3", item="check_2026_11_12_verdicts", value=str(sorted(old.verdict.unique()))))
    # extraordinary list
    X_ = E[E.extraordinary]
    for _, r in X_.iterrows():
        log(f"  extraordinary {r.yahoo_date.date()} {r.bloomberg:<16} delta {r.delta:.3f}; panel {r.r_panel:+.4f}, "
            f"Yahoo Close {r.r_close:+.4f}, Adj Close {r.r_adj:+.4f}; panel closer to {r.panel_closer_to}; "
            f"refined rule {'keeps' if r.kept_refined else 'drops'}")
    # 0.4: plausibility on 2017-2025, accepted stocks
    lo, hi = pd.Timestamp(cfg.COST_TEST_START), dates[-1]
    years = (hi - dates[pc["test_lo"]]).days / 365.25
    stock_rows = []
    for rule in ("literal", "refined"):
        dlt = out[rule]["delta"]
        t = (dates >= lo)
        ev = dlt[t] >= L.THRESH
        n_ev = ev.sum(0)
        yld = dlt[t].sum(0) / years
        out[rule]["yield"] = yld
        out[rule]["n_ev"] = n_ev
    dlt, n_ev, yld = out["literal"]["delta"], out["literal"]["n_ev"], out["literal"]["yield"]
    tyears = dates[dates >= lo].year
    per_year = pd.DataFrame((dlt[dates >= lo] >= L.THRESH).astype(int)).groupby(np.asarray(tyears)).sum()
    payers = acc & (n_ev > 0)
    full_years = [y for y in range(2017, 2025)]
    py = per_year.loc[full_years].to_numpy()[:, payers]
    for j in range(pc["N"]):
        e_all = E[E.col == j]
        stock_rows.append(dict(bloomberg=dv["bbg"][j], name=pc["names"][j], yahoo=dv["yahoo"][j], accepted=bool(acc[j]),
                               events_2017_2025=int(n_ev[j]), events_per_year_2017_2025=float(n_ev[j] / years),
                               yield_annual_2017_2025=float(yld[j]),
                               yield_annual_2017_2025_refined=float(out["refined"]["yield"][j]),
                               events_2005_2025=int(len(e_all)), anomalies=int(((dv["draw"][:, j] <= -L.THRESH) & dv["fin"][:, j]).sum()),
                               extraordinary=int(e_all.extraordinary.sum()),
                               dropped_by_refined=int((~e_all.kept_refined & ~e_all.outside).sum())))
    ST = pd.DataFrame(stock_rows)
    ya = yld[acc]
    noise = dv["noise"]
    t_noise = noise  # the whole 2005-2025 grid
    q = {k: float(np.quantile(t_noise, p)) for k, p in (("q50", 0.5), ("q90", 0.9), ("q99", 0.99), ("q99.9", 0.999),
                                                         ("q99.99", 0.9999))}
    ev_test = E[(E.panel_date >= lo) & ~E.outside]
    anomalies_share = cnt["anomalies"] / max(1, cnt["events"])
    c04 = dict(years=years, payers=int(payers.sum()), share_without_dividends=float(1 - payers.sum() / acc.sum()),
               events_per_payer_year_median=float(np.median(n_ev[payers] / years)),
               events_per_payer_year_mean=float(np.mean(n_ev[payers] / years)),
               events_per_payer_full_year_median=float(np.median(py)),
               yield_median=float(np.median(ya)), yield_q25=float(np.quantile(ya, 0.25)),
               yield_q75=float(np.quantile(ya, 0.75)), yield_max=float(ya.max()),
               yield_max_stock=dv["bbg"][int(np.flatnonzero(acc)[np.argmax(ya)])],
               yield_median_payers=float(np.median(yld[payers])),
               yield_median_refined=float(np.median(out["refined"]["yield"][acc])),
               events_2017_2025=int(len(ev_test)), extraordinary_2017_2025=int(ev_test.extraordinary.sum()),
               anomalies=cnt["anomalies"], anomalies_share_of_events=anomalies_share,
               noise_n=int(len(noise)), **{f"noise_abs_g_minus_1_{k}": v for k, v in q.items()},
               noise_max=float(noise.max()), below_threshold_events_3e5_1e4=int(((noise >= 3e-5)).sum()))
    hist_bins = [0, 1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 2e-4, 5e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 1, np.inf]
    absg = np.abs(1 / (1 - dv["draw"][dv["fin"]]) - 1)
    hist = np.histogram(absg, bins=hist_bins)[0]
    plaus = 0.005 <= c04["yield_median"] <= 0.035 and anomalies_share <= 0.01
    noise_ok = c04["noise_abs_g_minus_1_q99.99"] < L.THRESH / 10
    log("step 0.4 (accepted, 2017-2025): " + ", ".join(
        f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in c04.items()))
    log("  |g - 1| histogram (2005-2025, accepted): " + "; ".join(
        f"[{a:g}, {b:g}) {n}" for a, b, n in zip(hist_bins[:-1], hist_bins[1:], hist)))
    log(f"  plausible (median yield in [0.5%, 3.5%], anomalies <= 1% of events): {plaus}; noise well below the "
        f"threshold (99.99th percentile < 1e-5): {noise_ok}")
    rows += [dict(part="check_0.4", item=k, value=v) for k, v in c04.items()]
    rows += [dict(part="check_0.4_hist", item=f"[{a:g},{b:g})", value=int(n)) for a, b, n in zip(hist_bins[:-1], hist_bins[1:], hist)]
    rows += [dict(part="check_0.4", item="plausible", value=float(plaus), holds=plaus),
             dict(part="check_0.4", item="noise_below_threshold", value=float(noise_ok), holds=noise_ok)]
    by_year = pd.DataFrame(dict(year=per_year.index, events=per_year.to_numpy()[:, acc].sum(1),
                                payers_with_event=(per_year.to_numpy()[:, acc] > 0).sum(1),
                                mean_events_per_payer=per_year.to_numpy()[:, payers].mean(1)))
    log("  events per year (accepted): " + "; ".join(f"{int(r.year)}: {int(r.events)} ({r.mean_events_per_payer:.2f} per payer)"
                                                     for r in by_year.itertuples()))
    ok = follows_close and not has_div and plaus and noise_ok
    return dict(rows=rows, stocks=ST, events=E, by_year=by_year, ok=ok, has_div=has_div, plaus=plaus,
                noise_ok=noise_ok, out=out, c03=c03, c04=c04)


def step0(log):
    t0 = time.perf_counter()
    L.keep_awake()
    head, tag_ok = header(log, "check")
    rows = [dict(part="header", item="HEAD", value=head), dict(part="header", item="tag_consegna_17_11", value=tag_ok, holds=tag_ok)]
    frows, yahoo_ok = file_rows(log)
    rows.append(dict(part="files", item="yahoo_md5_as_prompt", value=yahoo_ok, holds=yahoo_ok))
    nrows, level_c = network_files(log)
    rows += nrows
    times = {}

    # ---- 0.2: exp34 rebuilt by exp42's own code (residual arrays recorded), checks; timing (c)
    t = time.perf_counter()
    rec = []
    with L.spy_residuals(rec):
        ctx = EXP42.rebuild(log)
    times["rebuild_exp42"] = time.perf_counter() - t
    crow, ok34, T34 = EXP42.check_exp34(ctx, log)
    rows += [dict(r, part="check_exp34_" + str(r.get("part", ""))) for r in crow]
    rows.append(dict(part="check", item="exp34_reproduced", value=float(ok34), holds=ok34))
    lw34 = [r for r in crow if str(r.get("item", "")).startswith("cnncost_mean_vs_rev20") and "lw" in str(r.get("part", ""))][0]
    t = time.perf_counter()
    Y = EXP42.load_yahoo(log)
    dcsv = pd.read_csv(L.DATA_CHECK)
    crow_c, okc, dc42, S_c = check_open(ctx, Y, log)
    times["timing_c"] = time.perf_counter() - t
    rows += crow_c
    # the accepted stocks of exp42's data check, recomputed, equal to data_check.csv
    same_acc = np.array_equal(dc42["accepted"], dcsv.accepted.to_numpy(bool))
    rows.append(dict(part="check_c", item="accepted_as_data_check_csv", value=int(dc42["accepted"].sum()), holds=same_acc))
    okc &= same_acc

    # ---- 0.3, 0.4: dividends
    pc = dict(dates=ctx["dates"], R=ctx["R"], rf=ctx["rf"], names=ctx["names"], D=ctx["D"], N=ctx["N"],
              test_lo=ctx["test_lo"], test_hi=ctx["test_hi"])
    t = time.perf_counter()
    dv = dividend_checks(pc, Y, dcsv, log)
    times["dividends"] = time.perf_counter() - t
    rows += dv["rows"]
    del Y

    # ---- 0.5: the pipeline of levels A and B with delta = 0
    t = time.perf_counter()
    zero = np.zeros_like(pc["R"])
    X0 = L.excess(pc["R"], pc["rf"], zero)
    same_X = np.array_equal(X0, ctx["X"], equal_nan=True)
    ctx0 = L.positions(dict(pc, X=X0), X0, log, keep_signals=True)
    times["positions"] = time.perf_counter() - t
    ctx0.update(R=pc["R"], rf=pc["rf"], names=pc["names"])
    crow0, ok0, _ = EXP42.check_exp34(ctx0, log)
    same_res = len(rec) == 1 and rec[0] == ctx0["res_md5"]
    hgap = max(float(np.max(np.abs(ctx0["H"][k][0] - ctx["H"][k][0]))) for k in ctx["H"])
    sgap = max(float(np.max(np.abs(ctx0["S"][k][tm][c] - ctx["S"][k][tm][c]))) for k in ctx["S"]
               for tm in EXP34.TIMINGS for c in ("gross", "turnover", "short"))
    S0 = L.series_all(ctx0["H"], X0, dc42["Xo"] + zero, pc)
    cgap = max(float(np.max(np.abs(S0[k]["open"][c] - S_c[k]["open"][c]))) for k in S0 for c in ("gross", "turnover", "short"))
    con0 = L.contribution(ctx0["H"], zero, pc)
    zgap = max(float(np.max(np.abs(con0[k][tm]["div"]))) for k in con0 for tm in L.TIM)
    ok_pipe = ok0 and same_res and same_X and hgap < L.TOL and sgap < L.TOL and cgap < L.TOL and zgap == 0.0
    log(f"step 0.5, delta = 0: X identical {same_X}; residuals (md5 of Q, B, eps) identical to exp42's rebuild "
        f"{same_res}; exp42's check_exp34 on the new pipeline {'passed' if ok0 else 'FAILED'}; positions max gap "
        f"{hgap:.1e}, series (a, b) {sgap:.1e}, series (c) {cgap:.1e}, dividend contribution {zgap:.1e} "
        f"-> {'OK' if ok_pipe else 'FAILED'}")
    rows += [dict(r, part="check_delta0_" + str(r.get("part", ""))) for r in crow0]
    rows += [dict(part="check_delta0", item="X_identical", value=float(same_X), holds=same_X),
             dict(part="check_delta0", item="residuals_md5_identical", value=float(same_res), holds=same_res),
             dict(part="check_delta0", item="positions_max_gap", value=hgap, holds=hgap < L.TOL),
             dict(part="check_delta0", item="series_ab_max_gap", value=sgap, holds=sgap < L.TOL),
             dict(part="check_delta0", item="series_c_max_gap", value=cgap, holds=cgap < L.TOL),
             dict(part="check_delta0", item="contribution_zero", value=zgap, holds=zgap == 0.0),
             dict(part="check", item="pipeline_delta0", value=float(ok_pipe), holds=ok_pipe)]
    del ctx0, S0, con0

    # ---- 0.6: power, from exp34's test rebuilt above
    se, diff, p = lw34["se"], lw34["value"], lw34["p"]
    mind = 1.959963984540054 * se
    log(f"step 0.6: exp34's test (CNN with costs, mean of seeds, vs rev20, net 2 bp, (a)): difference {diff:+.4f}, "
        f"se {se:.4f}, p {p:.4f}; difference that gives p = 0.05: +-{mind:.3f} (the difference must move by "
        f"{mind - diff:+.3f} up or {-mind - diff:+.3f} down)")
    rows += [dict(part="power", item="exp34_diff", value=diff), dict(part="power", item="exp34_se", value=se),
             dict(part="power", item="exp34_p", value=p), dict(part="power", item="min_visible_diff", value=mind)]

    # ---- 0.7: times; step 2 = two passes of positions, exp42's data check, series and tables
    est = (2 * times["positions"] + times["timing_c"] + times["dividends"] + 120) / 3600
    times["estimate_step2_hours"] = est
    log(f"step 0.7: rebuild {times['rebuild_exp42'] / 60:.1f} min, positions {times['positions'] / 60:.1f} min, timing (c) "
        f"{times['timing_c'] / 60:.1f} min, dividends {times['dividends'] / 60:.1f} min; estimate of step 2 {est:.2f} h "
        f"(limit {L.MAX_HOURS} h)")
    ok_time = est <= L.MAX_HOURS
    rows.append(dict(part="times", item="estimate_step2_hours", value=est, holds=ok_time))
    rows += [dict(part="times", item=k, value=v) for k, v in times.items() if k != "estimate_step2_hours"]

    all_ok = tag_ok and yahoo_ok and ok34 and okc and dv["ok"] and ok_pipe and ok_time
    rows.append(dict(part="step0", item="all_checks_passed", value=float(all_ok), holds=all_ok))
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "check_step0.csv", index=False)
    pd.DataFrame(frows).to_csv(RES / "check_files.csv", index=False)
    dv["stocks"].to_csv(RES / "check_dividends_stocks.csv", index=False)
    dv["events"].drop(columns=["col"]).to_csv(RES / "check_dividends_events.csv", index=False)
    dv["by_year"].to_csv(RES / "check_dividends_years.csv", index=False)
    log(f"step 0: {'ALL CHECKS PASSED' if all_ok else 'A CHECK FAILED'}; level C {'yes' if level_c else 'no'}; "
        f"{(time.perf_counter() - t0) / 60:.1f} min")
    return all_ok


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="step 0: checks and times, no strategy return with dividends")
    g.add_argument("--run", action="store_true", help="step 2: the experiment (after the preregistration commit)")
    a = ap.parse_args()
    log = L.Log(RES / "log.txt")
    if a.check:
        sys.exit(0 if step0(log) else 1)
    else:
        import run48
        sys.exit(run48.step2(log))


if __name__ == "__main__":
    main()
