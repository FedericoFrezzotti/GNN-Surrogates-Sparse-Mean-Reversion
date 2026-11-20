"""exp48, step 2: levels A and B, the main test, descriptives and outputs.

Called by exp48_dividends.py --run, only after preregistration.md is committed
and unchanged. Level C is not run (exp34 did not save the networks).
"""
import sys
sys.dont_write_bytecode = True

import time, datetime

import numpy as np
import pandas as pd

import lib48 as L
import exp48_dividends as M

EXP42, EXP34, EXP33, EXP32, cfg = L.EXP42, L.EXP34, L.EXP33, L.EXP32, L.cfg
RES = L.RES


def prereg_committed(log):
    rel = L.PREREG.relative_to(L.ROOT).as_posix()
    last = L.git("log", "-1", "--format=%H %cI", "--", rel)
    dirty = L.git("status", "--porcelain", "--", rel)
    if not last or dirty:
        raise SystemExit(f"preregistration.md not committed or changed after the commit ({dirty!r}): stop")
    log(f"preregistration committed: {last}; md5 {L.md5(L.PREREG)}")
    return last


def years_rows(S, level, dates, lo, hi):
    """Sharpe ratio gross and net 2 bp per calendar year of the test (networks: mean over the seeds of the per-seed
    statistics, as exp34_years.csv)."""
    yrs = dates[lo:hi + 1].year
    rows = []
    for (c, s), ser in sorted(S.items()):
        seed = str(s + 1) if c in L.NETS else "-"
        for tm in L.TIM:
            z = ser[tm]
            n2 = EXP34.net(z, L.BP)
            for yr in np.unique(yrs):
                m = yrs == yr
                rows.append(dict(level=level, config=c, timing=tm, timing_label=L.TIM_LABEL[tm], seed=seed, year=int(yr),
                                 sharpe_gross=EXP33.perf(z["gross"][m])["sharpe"], sharpe_net_two=EXP33.perf(n2[m])["sharpe"]))
    Y = pd.DataFrame(rows)
    m = Y[Y.config.isin(L.NETS)].groupby(["level", "config", "timing", "timing_label", "year"], as_index=False)[
        ["sharpe_gross", "sharpe_net_two"]].mean()
    m["seed"] = "mean"
    return pd.concat([Y, m], ignore_index=True)[Y.columns]


def daily_frame(S, contrib, level, dates, lo, hi):
    out = []
    d = dates[lo:hi + 1]
    for (c, s), ser in sorted(S.items()):
        for tm in L.TIM:
            z = ser[tm]
            out.append(pd.DataFrame(dict(date=d, level=level, config=c, timing=tm, seed=str(s + 1) if c in L.NETS else "-",
                                         gross=z["gross"], turnover=z["turnover"], short=z["short"],
                                         div=contrib[(c, s)][tm]["div"])))
    return pd.concat(out, ignore_index=True)


def book_rows(H, delta, acc, pc, level):
    """Ex-days in the book (timings a and b; c holds the positions of b): share of the stock-days held long (short)
    whose return day is an ex-day, by count and by |H|; and the share of the gross exposure on stocks without a
    dividend series (not accepted by exp42)."""
    lo, hi = pc["test_lo"], pc["test_hi"]
    rows = []
    for (c, s), (Hk, dk) in sorted(H.items()):
        seed = str(s + 1) if c in L.NETS else "-"
        for tm, lag in (("paper", 0), ("delay", 1)):
            j = np.flatnonzero((dk + lag >= lo) & (dk + lag <= hi))
            Hj = Hk[j]
            ex = delta[dk[j] + lag] > 0
            lg, sh = Hj > 0, Hj < 0
            rows.append(dict(level=level, config=c, timing=tm, seed=seed,
                             share_long_days_on_exday=float((lg & ex).sum() / lg.sum()),
                             share_short_days_on_exday=float((sh & ex).sum() / sh.sum()),
                             share_long_exposure_on_exday=float((np.clip(Hj, 0, None) * ex).sum() / np.clip(Hj, 0, None).sum()),
                             share_short_exposure_on_exday=float((np.clip(-Hj, 0, None) * ex).sum() / np.clip(-Hj, 0, None).sum()),
                             share_exposure_not_accepted=float(np.mean(np.abs(Hj[:, ~acc]).sum(1) / np.abs(Hj).sum(1)))))
    B = pd.DataFrame(rows)
    num = [c for c in B.columns if c not in ("level", "config", "timing", "seed")]
    m = B[B.config.isin(L.NETS)].groupby(["level", "config", "timing"], as_index=False)[num].mean()
    m["seed"] = "mean"
    return pd.concat([B, m], ignore_index=True)[B.columns]


def position_changes(sigA, sigB, sig_days, events, pc):
    """Level B: the rules' residual positions (unbanded, +1 / -1 / 0) on the decisions of the 20 days after each
    ex-date of the test (decision days e+1 .. e+20, whose inputs contain the ex-day residual among the last 20),
    against the positions from the residuals without dividends: positions that change side, vanish or appear;
    and the same rates on the other stock-days of the test."""
    D, N = pc["D"], pc["N"]
    lo = pc["test_lo"]
    W = np.zeros((D, N), bool)
    for e, j in zip(events.panel_row.to_numpy(), events.col.to_numpy()):
        W[e + 1:min(e + 1 + L.WINDOW_AFTER, D), j] = True
    W[:lo] = False
    test = np.zeros((D, N), bool)
    test[lo:] = True
    off = int(sig_days[0])
    rows = []
    for k in L.RULES:
        A = sigA[k][lo - off:].astype(int)
        B = sigB[k][lo - off:].astype(int)
        for part, mask in (("after_exdate", W[lo:]), ("other_days", test[lo:] & ~W[lo:])):
            a, b = A[mask], B[mask]
            held = a != 0
            rows.append(dict(rule=k, days=part, stock_days=int(mask.sum()), positions_without_div=int(held.sum()),
                             changed_side=int((a * b < 0).sum()), vanished=int((held & (b == 0)).sum()),
                             appeared=int(((a == 0) & (b != 0)).sum()),
                             share_changed_side=float((a * b < 0).sum() / held.sum()),
                             share_vanished=float((held & (b == 0)).sum() / held.sum()),
                             share_changed_or_vanished=float(((a * b < 0) | (held & (b == 0))).sum() / held.sum())))
    return pd.DataFrame(rows)


def step2(log):
    t0 = time.perf_counter()
    L.keep_awake()
    head, tag_ok = M.header(log, "run")
    pre = prereg_committed(log)
    frows, yahoo_ok = M.file_rows(log)
    if not (tag_ok and yahoo_ok):
        log("tag missing or Yahoo md5 different: stop")
        return 1
    log(f"dividend rule: {L.DIV_RULE}")

    # ---- level A positions = exp34's, rebuilt and checked again
    pc = L.panel()
    X = L.excess(pc["R"], pc["rf"])
    t = time.perf_counter()
    ctxA = L.positions(pc, X, log, keep_signals=True)
    ctxA.update(R=pc["R"], rf=pc["rf"], names=pc["names"])
    crow, ok34, _ = EXP42.check_exp34(ctxA, log)
    t_A = time.perf_counter() - t
    if not ok34:
        log("exp34 not reproduced: stop")
        return 1

    # ---- dividends and exp42's open-to-open returns
    Y = EXP42.load_yahoo(log)
    dcsv = pd.read_csv(L.DATA_CHECK)
    dv = L.dividends(pc, Y, dcsv, L.DIV_RULE)
    delta, acc = dv["delta"], dv["acc"]
    dc42 = EXP42.data_check(ctxA, Y, log, write=False)
    if dc42["stop"] or not np.array_equal(dc42["accepted"], acc):
        log("exp42's data check differs: stop")
        return 1
    Xo = dc42["Xo"]
    # the dividend checks of step 0 recomputed (predictions 1 and 2, dividends_check.csv); then the Yahoo table is freed
    chk = M.dividend_checks(pc, Y, dcsv, log)
    del Y
    log(f"dividends ({L.DIV_RULE}): {int((delta > 0).sum())} stock-days with delta > 0, sum {delta.sum():.3f}; in the "
        f"test {int((delta[pc['test_lo']:] > 0).sum())}, sum {delta[pc['test_lo']:].sum():.3f}")

    # ---- baseline (exp34 a, b; exp42 c), level A
    S0 = L.series_all(ctxA["H"], X, Xo, pc)
    Xt = L.excess(pc["R"], pc["rf"], delta)
    Xot = Xo + delta
    SA = L.series_all(ctxA["H"], Xt, Xot, pc)
    cA = L.contribution(ctxA["H"], delta, pc)
    zero = L.contribution(ctxA["H"], np.zeros_like(delta), pc)
    T0_ = L.stat_rows(S0, L.TIM, "baseline", zero)
    TA = L.stat_rows(SA, L.TIM, "A", cA)
    # reproduced baseline against exp34_summary.csv (a, b) and exp42's summary.csv (c)
    s34 = pd.read_csv(cfg.RESULTS / "exp34_summary.csv", dtype={"seed": str, "cost_bp": str})
    s42 = pd.read_csv(L.EXP42_RES / "summary.csv", dtype={"seed": str})
    bgap = 0.0
    for _, r in T0_.iterrows():
        if r.timing == "open":
            o = s42[(s42.config == r.config) & (s42.timing == "open") & (s42.seed == r.seed)]
            bgap = max(bgap, abs(float(o.sharpe_net_two.iloc[0]) - r.sharpe_net_two))
        else:
            o = s34[(s34.config == r.config) & (s34.timing == r.timing) & (s34.seed == r.seed) & (s34.cost_bp == "2.0")]
            bgap = max(bgap, abs(float(o.sharpe.iloc[0]) - r.sharpe_net_two))
    log(f"baseline (exp34 a, b; exp42 c) net 2 bp Sharpe ratios vs their files: max gap {bgap:.1e}")
    if bgap > L.TOL:
        log("baseline not reproduced: stop")
        return 1

    # ---- level B: the rules on the residuals of the total returns
    t = time.perf_counter()
    pcB = dict(pc)
    ctxB = L.positions(pcB, Xt, log, keep_signals=True)
    t_B = time.perf_counter() - t
    HB = {k: v for k, v in ctxB["H"].items() if k[0] in L.RULES}
    SB = L.series_all(HB, Xt, Xot, pc)
    cB = L.contribution(HB, delta, pc)
    TB = L.stat_rows(SB, L.TIM, "B", cB)
    log(f"level B: k chosen on 2010-2016 with total returns {ctxB['chosen']} (exp34: {ctxA['chosen']})")

    # ---- summary with the dividend effect in Sharpe points
    T = pd.concat([T0_, TA, TB], ignore_index=True)
    base = T[T.level == "baseline"].set_index(["config", "timing", "seed"])
    for col in ("sharpe_gross", "sharpe_net_two", "sharpe_net_two_short", "sharpe_net_five"):
        T[f"{col}_minus_baseline"] = [r[col] - base.loc[(r.config, r.timing, r.seed), col] for _, r in T.iterrows()]
    T["source_baseline"] = np.where(T.timing == "open", "exp42", "exp34")

    # ---- tests
    tests = []
    main = L.lw(SA, "paper", "rev20", "main", level="A")
    mrow = [r for r in main if r["part"] == "main"][0]
    b34 = L.lw(S0, "paper", "rev20", "baseline", level="baseline")
    brow = [r for r in b34 if r["part"] == "baseline"][0]
    tests += main + b34
    for tm in ("delay", "open"):
        tests += L.lw(SA, tm, "rev20", "descriptive_A", level="A") + L.lw(S0, tm, "rev20", "baseline", level="baseline")
    bestB = {}
    for tm in L.TIM:
        bestB[tm] = max(L.RULES, key=lambda k: L.stat(TB, k, tm))
        tests += L.lw(SA, tm, bestB[tm], "descriptive_B", S_rule=SB, level="A nets vs B rule")
    se34 = brow["se"]
    mind = 1.959963984540054 * se34
    success = mrow["p"] < 0.05
    verdict = ("with the dividends the network beats rev20 significantly" if success and mrow["value"] > 0 else
               "with the dividends rev20 beats the network significantly" if success else
               "not significant, as in the thesis")
    tests += [dict(part="main_result", item="diff_A", value=mrow["value"], se=mrow["se"], p=mrow["p"]),
              dict(part="main_result", item="diff_exp34", value=brow["value"], se=brow["se"], p=brow["p"]),
              dict(part="main_result", item="diff_change", value=mrow["value"] - brow["value"]),
              dict(part="main_result", item="min_visible_diff_step0", value=mind),
              dict(part="main_result", item="success_p_lt_0.05", value=float(success), holds=success, detail=verdict)]
    # predictions (1 and 2 from the dividend checks of step 0, recomputed here)
    sa = lambda c, tm: L.stat(TA, c, tm)          # noqa: E731
    sb = lambda c, tm: L.stat(T0_, c, tm)         # noqa: E731
    moves = {(c, tm): sa(c, tm) - sb(c, tm) for c in L.CONFIGS for tm in L.TIM}
    maxmove = max(abs(v) for v in moves.values())
    mean_diff_move = (sa("cnncost", "paper") - sa("rev20", "paper")) - (sb("cnncost", "paper") - sb("rev20", "paper"))
    r20B, r20A = L.stat(TB, "rev20", "paper"), sa("rev20", "paper")
    p1 = any(r.get("item") == "panel_follows_close" and r.get("holds") for r in chk["rows"])
    ymed = chk["c04"]["yield_median_refined"] if L.DIV_RULE == "refined" else chk["c04"]["yield_median"]
    tests += [
        dict(part="prediction", item="1_panel_without_dividends_95pct", value=float(p1), holds=p1),
        dict(part="prediction", item="2_median_yield_1_2.5pct_80pct", value=ymed, holds=bool(0.01 <= ymed <= 0.025)),
        dict(part="prediction", item="3_levelA_all_net2_moves_lt_0.05_70pct", value=maxmove, holds=bool(maxmove < 0.05),
             detail="; ".join(f"{c} {L.TIM_LABEL[tm]} {v:+.4f}" for (c, tm), v in moves.items())),
        dict(part="prediction", item="4_levelA_diff_cnncost_rev20_a_moves_lt_0.05_75pct",
             value=mrow["value"] - brow["value"], holds=bool(abs(mrow["value"] - brow["value"]) < 0.05),
             detail=f"difference of the test (Sharpe of the seeds' mean returns); mean of the seeds' Sharpe ratios: "
                    f"{mean_diff_move:+.4f}"),
        dict(part="prediction", item="5_main_p_gt_0.05_95pct", value=mrow["p"], holds=bool(mrow["p"] > 0.05)),
        dict(part="prediction", item="6a_levelB_rev20_a_improves_65pct", value=r20B - r20A, holds=bool(r20B > r20A)),
        dict(part="prediction", item="6b_levelB_rev20_a_improves_gt_0.10_20pct", value=r20B - r20A,
             holds=bool(r20B - r20A > 0.10)),
    ]
    # descriptives: ex-days in the book, exposure to stocks without dividends, level B positions after ex-dates
    BK = pd.concat([book_rows(ctxA["H"], delta, acc, pc, "A"), book_rows(HB, delta, acc, pc, "B")], ignore_index=True)
    ev = dv["events"]
    kept = ev[ev[f"kept_{L.DIV_RULE}"] & (ev.panel_row >= pc["test_lo"])]
    PC = position_changes(ctxA["sig"], ctxB["sig"], ctxA["sig_days"], kept, pc)
    tests += [dict(part="level_c", item="not_run", value=0.0,
                   detail="exp34 saved the traded weights, not the networks' parameters (step 0.1)")]
    tests += [dict(part="bands_B", item=k, value=float(ctxB["chosen"][k]), detail=f"exp34 {ctxA['chosen'][k]}")
              for k in L.RULES]
    TT = pd.DataFrame(tests)

    # ---- outputs
    dates, lo, hi = pc["dates"], pc["test_lo"], pc["test_hi"]
    YR = pd.concat([years_rows(S0, "baseline", dates, lo, hi), years_rows(SA, "A", dates, lo, hi),
                    years_rows(SB, "B", dates, lo, hi)], ignore_index=True)
    DL = pd.concat([daily_frame(SA, cA, "A", dates, lo, hi), daily_frame(SB, cB, "B", dates, lo, hi)], ignore_index=True)
    st = chk["stocks"].assign(part="stock")
    ck = pd.DataFrame([r for r in chk["rows"] if str(r.get("part", "")).startswith("check_0.")])
    ex = ev[ev.extraordinary].drop(columns=["col"]).assign(part="extraordinary")
    RES.mkdir(parents=True, exist_ok=True)
    pd.concat([st, ck, ex], ignore_index=True).to_csv(RES / "dividends_check.csv", index=False)
    T.to_csv(RES / "summary.csv", index=False)
    pd.concat([TT, BK.assign(part="book_exdays"), PC.assign(part="levelB_positions")], ignore_index=True).to_csv(
        RES / "tests.csv", index=False)
    YR.to_csv(RES / "years.csv", index=False)
    DL.to_parquet(RES / "daily.parquet", index=False)
    pd.DataFrame(ctxB["band_rows"]).to_csv(RES / "bands_B.csv", index=False)

    # ---- printout
    log("\nnet Sharpe at 2 bp per side, test 2017-2025 (networks: mean of the 3 seeds): baseline -> A (B for the rules)")
    for c in L.CONFIGS:
        log(f"  {c:<8} " + "   ".join(
            f"({L.TIM_LABEL[tm]}) {sb(c, tm):+.3f} -> {sa(c, tm):+.3f}" + (f" / B {L.stat(TB, c, tm):+.3f}" if c in L.RULES else "")
            for tm in L.TIM))
    for c in ("cnncost", "rev20"):
        log(f"  dividend contribution {c}: " + "; ".join(
            f"({L.TIM_LABEL[tm]}) {100 * L.stat(TA, c, tm, 'div_contribution'):+.2f}% a year, "
            f"{L.stat(TA, c, tm, 'sharpe_net_two') - sb(c, tm):+.3f} Sharpe" for tm in L.TIM))
    log(f"main test (LW, A, (a), net 2 bp, cnncost mean vs rev20): {mrow['value']:+.4f} (exp34 {brow['value']:+.4f}), "
        f"p {mrow['p']:.4f}; minimum visible difference {mind:.3f} -> {verdict}")
    for r in tests:
        if r["part"] == "prediction":
            log(f"  prediction {r['item']}: {r['value']:+.4f} -> {r['holds']}")
    log(f"times: level A positions {t_A / 60:.1f} min, level B positions {t_B / 60:.1f} min; total "
        f"{(time.perf_counter() - t0) / 60:.1f} min")
    log(f"==== end --run, {datetime.datetime.now().isoformat(timespec='seconds')}")
    return 0
