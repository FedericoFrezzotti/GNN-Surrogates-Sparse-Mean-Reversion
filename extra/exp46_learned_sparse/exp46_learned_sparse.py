"""exp46 (extra, post-thesis): a learned model that builds sparse baskets
(5 long, 5 short among the 345 stocks), trained on the net return with one day
of delay. Arm A: a shared scorer trained by gradient on the net return of a
soft top-K basket held H days. Arm B: PPO, which also learns when to keep and
when to change the names. Separate from the thesis (tag consegna-17-11).

    python -I -B extra/exp46_learned_sparse/exp46_learned_sparse.py --check       # step 0: checks and times
    python -I -B extra/exp46_learned_sparse/exp46_learned_sparse.py --lookahead   # step 0: look-ahead again
    python -I -B extra/exp46_learned_sparse/exp46_learned_sparse.py --sim         # step 2: simulated market
    python -I -B extra/exp46_learned_sparse/exp46_learned_sparse.py --run         # step 3: the real data

Everything it writes stays in extra/exp46_learned_sparse/ (results/) and in the
cache folder %TEMP%/exp46_cache (large intermediate arrays, never committed).
"""
import sys
sys.dont_write_bytecode = True

import os, pathlib, time, argparse, datetime, platform, itertools, math, tempfile, shutil
import multiprocessing as mp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import scipy
import torch

import lib46 as L
import nets46 as NN
import run46

# fixed at step 0 (results/check_times.csv)
PPO_BUDGET = 1_920_000                # env-days per PPO seed (480 updates of 16 x 250)
A_EPOCHS = 100                        # epochs of every arm-A fit

ROOT = L.ROOT
cfg = L.cfg
EXP33, EXP34, EXP32 = L.EXP33, L.EXP34, L.EXP32
# EXP46_RESULTS / EXP46_CACHE: only for the smoke test of the code (unset in every run reported)
RES = pathlib.Path(os.environ.get("EXP46_RESULTS", HERE / "results"))
CACHE = pathlib.Path(os.environ.get("EXP46_CACHE", pathlib.Path(tempfile.gettempdir()) / "exp46_cache"))
EXP34_DAILY = cfg.RESULTS / "exp34_daily.parquet"
EXP34_BANDS = cfg.RESULTS / "exp34_bands.csv"


def header(log, mode):
    """Date, HEAD, tag, versions; stops if the tag is missing."""
    head = L.git("rev-parse", "HEAD")
    tag = L.git("rev-parse", "--verify", "--quiet", f"{L.TAG}^{{commit}}")
    log("=" * 100)
    log(f"exp46 --{mode}  {datetime.datetime.now().isoformat(timespec='seconds')}  ({platform.node()})")
    log(f"HEAD {head}; tag {L.TAG}: {'exists, ' + tag if tag else 'MISSING'}")
    log(f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}, "
        f"torch {torch.__version__}; torch threads per process {cfg.REPL_THREADS}, workers {cfg.REPL_WORKERS}; "
        f"cores {os.cpu_count()}; BLAS threads default")
    if not tag:
        raise SystemExit(f"tag {L.TAG} not found: stop")
    return head, tag


def files_read():
    """Every file this experiment reads (md5 logged)."""
    ex = ROOT / "experiments"
    return [cfg.PRICES_PKL, cfg.YIELDS_CSV, L.YAHOO_PARQUET, L.EXP42_CHECK, EXP34_DAILY, EXP34_BANDS,
            ROOT / "config.py", ex / "exp32_residual_ltr.py", ex / "exp33_gpz_replication.py",
            ex / "exp33b_addendum.py", ex / "exp34_cost_aware.py", L.EXP42_PY, ROOT / "src" / "data_io.py",
            ROOT / "src" / "features.py", ROOT / "src" / "diagnostics.py", cfg.PRICES_XLSX]


# ---------------------------------------------------------------- step 0 pieces
def check_panel(P, log):
    """Dates, shape, holidays dropped and no day with every return zero."""
    dates, R = P["dates"], P["R"]
    D, N = R.shape
    closed = int((R[1:] == 0).all(1).sum())
    log(f"panel: {N} stocks, {D} days {dates[0].date()} .. {dates[-1].date()}; holidays dropped by trading_panel "
        f"{P['holidays']}; days left with every return zero {closed}")
    return [dict(part="panel", item="stocks", value=N), dict(part="panel", item="days", value=D),
            dict(part="panel", item="first_day", value=str(dates[0].date())),
            dict(part="panel", item="last_day", value=str(dates[-1].date())),
            dict(part="panel", item="holidays_dropped", value=P["holidays"]),
            dict(part="panel", item="closed_days_left", value=closed, holds=closed == 0)]


def reproduce_rev20(P, Q, B, eps, log):
    """exp34's dense 20-day residual reversal (34 per side, stock weights Phi' w / ||Phi' w||_1, band k chosen on
    2010-2016) in (a) and (b) on 2017-2025, with exp34's series and with lib46.book_series (no drift), against
    results/exp34_daily.parquet."""
    spec = EXP33.Spec()
    dates, X = P["dates"], P["X"]
    D = len(X)
    T0e = spec.first_test
    test_lo = int(np.flatnonzero(dates >= pd.Timestamp(cfg.COST_TEST_START))[0])
    test_hi = D - 1
    x = EXP33.signal_inputs(eps, spec)
    days = np.arange(T0e - 1, D)
    w_eps = EXP34.EXP33B.reversal_weights(x[T0e - 1:], 20, cfg.RESID_DECILE)
    del x
    WR = EXP33.stock_weights(w_eps, Q[days], B[days])
    bands = pd.read_csv(EXP34_BANDS)
    k = int(max(bands[bands.rule == "rev20"].itertuples(), key=lambda t: (t.sharpe_net_two, -t.k)).k)
    Hk = EXP34.banded(WR, k)
    S = EXP34.series(Hk, X, days, test_lo, test_hi)
    old = pd.read_parquet(EXP34_DAILY)
    rows, gmax, gmine = [], 0.0, 0.0
    Rtot = P["R"]
    for tm, lag in (("paper", 1), ("delay", 2)):
        o = old[(old.config == "rev20") & (old.timing == tm) & (old.seed == "-")].sort_values("date")
        assert np.array_equal(pd.DatetimeIndex(o.date).values, dates[test_lo:test_hi + 1].values)
        # lib46.book_series with exp34's convention: decision at the close of days - 1
        mine = L.book_series(Hk, days - 1, X, Rtot, lag, test_lo, test_hi, drift=False)
        assert np.array_equal(mine["day"], np.arange(test_lo, test_hi + 1))
        for col in ("gross", "turnover", "short"):
            g1 = float(np.max(np.abs(o[col].to_numpy() - S[tm][col])))
            g2 = float(np.max(np.abs(o[col].to_numpy() - mine[col])))
            gmax, gmine = max(gmax, g1), max(gmine, g2)
            rows.append(dict(part="reproduction", item=f"rev20_dense_{tm}_{col}_exp34series_gap", value=g1))
            rows.append(dict(part="reproduction", item=f"rev20_dense_{tm}_{col}_lib46_gap", value=g2))
        shp = EXP33.perf(EXP34.net(S[tm], cfg.COST_RULE_BP))["sharpe"]
        rows.append(dict(part="reproduction", item=f"rev20_dense_{tm}_net2bp_sharpe", value=shp))
    ok = gmax < 1e-10 and gmine < 1e-10
    rows.append(dict(part="reproduction", item="max_gap_all", value=max(gmax, gmine), holds=ok))
    log(f"reproduction of exp34's dense rev20 (band k = {k}), 2017-2025, gross/turnover/short vs exp34_daily.parquet: "
        f"exp34.series max gap {gmax:.2e}, lib46.book_series (no drift) {gmine:.2e}; net 2 bp Sharpe (a) "
        f"{rows[6]['value']:+.4f}, (b) {rows[-2]['value']:+.4f}")
    return rows, ok, dict(test_lo=test_lo, test_hi=test_hi)


def check_lookahead(P, eps, F, Y, log, n_days=20):
    """For 20 random days t: the panel cut at t (log prices to dates[t], then trading_panel, risk-free, Yahoo and
    Treasury cut at dates[t]); residuals recomputed on the cut panel for t-269 .. t (every residual a feature of
    day t can read); every feature of day t recomputed and compared with the full-panel pipeline (exact)."""
    dates, X, names = P["dates"], P["X"], P["names"]
    D = len(X)
    lp_full = EXP34.load_prices()
    rng = np.random.default_rng(L.seed_of("lookahead"))
    days = np.sort(rng.choice(np.arange(L.T0, D), n_days, replace=False))
    yh = L.yahoo_arrays(dates, names, Y)
    slope = L.treasury_slope(dates)
    rows = []
    worst = 0.0
    allok = True
    for t in days:
        tp = time.perf_counter()
        P2 = L.truncated_panel(lp_full, dates[t])
        assert len(P2["dates"]) == t + 1 and (P2["dates"] == dates[:t + 1]).all()
        eps2 = L.residuals_range(P2["X"], t - L.NB_LOOKBACK + 1, t)
        yh2 = L.yahoo_arrays(P2["dates"], names, Y, upto=dates[t])
        slope2 = L.treasury_slope(P2["dates"], upto=dates[t])
        f2 = L.features_day(t, P2["X"], eps2, yh2, slope2)
        f1 = L.features_day(t, X, eps, yh, slope)
        gaps = {}
        a, b = eps[t - L.NB_LOOKBACK + 1:t + 1], eps2[t - L.NB_LOOKBACK + 1:t + 1]
        gaps["residuals"] = float(np.max(np.abs(a - b)))
        for k in ("raw", "z", "nbcorr", "common", "beta", "sig", "c20"):
            u, v = np.asarray(f1[k], float), np.asarray(f2[k], float)
            same_nan = np.array_equal(np.isnan(u), np.isnan(v))
            d = np.abs(np.nan_to_num(u) - np.nan_to_num(v))
            gaps[k] = float(d.max()) if same_nan else np.inf
        gaps["graph_idx_differs"] = float((f1["idx"] != f2["idx"]).sum())
        # the stored pipeline arrays against the per-day recomputation on the full panel
        gaps["pipeline_own"] = float(np.max(np.abs(F["own"][t] - f1["z"].astype(np.float32))))
        gaps["pipeline_idx"] = float((F["nbidx"][t] != f1["idx"]).sum())
        gaps["pipeline_common"] = float(np.nanmax(np.abs(F["common"][t] - f1["common"]))) \
            if np.isfinite(F["common"][t]).any() else 0.0
        gaps["pipeline_beta"] = float(np.max(np.abs(F["beta"][t] - f1["beta"])))
        ok = all(v == 0 for v in gaps.values())
        allok &= ok
        worst = max(worst, max(gaps.values()))
        rows.append(dict(part="lookahead", day=int(t), date=str(dates[t].date()), exact=ok, **gaps))
        log(f"  look-ahead day {t} ({dates[t].date()}): {'exact' if ok else 'DIFFERENT'}; max gap "
            f"{max(gaps.values()):.1e} ({time.perf_counter() - tp:.0f} s)")
    log(f"look-ahead check: {n_days} days, all exact {allok}, max gap {worst:.1e}")
    return rows, allok


def check_book(log):
    """The book (band, beta-neutral weights, dollar-neutral days), its series (costs, borrow, timings a and b)
    and the durations against loop_book / loop_series on synthetic scores."""
    rng = np.random.default_rng(L.seed_of("book_check"))
    n, N = 400, 80
    sc = np.zeros((n, N))
    z = rng.normal(size=N)
    for j in range(n):
        z = 0.9 * z + rng.normal(size=N) * 0.45
        sc[j] = z
    beta = rng.uniform(-0.2, 1.6, (n, N))
    beta[50:70] -= 1.0                                    # some dollar-neutral days
    Xr = rng.normal(0, 0.01, (n + 300, N))
    Xr[0] = np.nan
    Rtot = Xr + 1e-4
    dec = np.arange(100, 100 + n)
    rows, ok = [], True
    for band in L.BANDS:
        H, P, n_neutral = L.build_book(sc, beta, L.K_MAIN, band)
        H2, P2 = L.loop_book(sc, beta, L.K_MAIN, band)
        gH = float(np.abs(H - H2).max())
        p1 = P.sort_values(["stock", "j_in"]).reset_index(drop=True)
        p2 = P2.sort_values(["stock", "j_in"]).reset_index(drop=True)
        same_pos = bool(p1.equals(p2))
        g = 0.0
        for lag in (1, 2):
            s = L.book_series(H, dec, Xr, Rtot, lag, 110, 480)
            lp = L.loop_series(H2, dec, Xr, Rtot, lag, 110, 480, L.COST_BP, L.BORROW)
            g = max(g, *(float(np.abs(a - b).max()) for a, b in
                         ((s["gross"], lp[:, 0]), (s["turnover"], lp[:, 1]), (s["short"], lp[:, 2]),
                          (L.net(s), lp[:, 3]))))
        # book beta on the days that are not dollar-neutral (both sides' mean beta >= BETA_MIN): must be 0
        bl = np.array([beta[j][H[j] > 0].mean() for j in range(n)])
        bs = np.array([beta[j][H[j] < 0].mean() for j in range(n)])
        neutral = (bl < L.BETA_MIN) | (bs < L.BETA_MIN)
        assert int(neutral.sum()) == n_neutral
        beta_book = float(np.max(np.abs((H * beta).sum(1))[~neutral]))
        good = gH < 1e-10 and g < 1e-10 and same_pos and beta_book < 1e-12
        ok &= good
        rows.append(dict(part="book", item=f"band_{band}", weights_gap=gH, series_gap=g, positions_equal=same_pos,
                         dollar_neutral_days=n_neutral, positions=len(P), median_days=float(P.days.median()),
                         max_abs_book_beta_not_neutral_days=beta_book, holds=good))
    log(f"book vs day-by-day loop (synthetic, 5 bands, timings a and b, 2 bp, 0.5% borrow, drift): all within 1e-10 "
        f"and same positions: {ok}; max gaps weights {max(r['weights_gap'] for r in rows):.1e}, series "
        f"{max(r['series_gap'] for r in rows):.1e}")
    return rows, ok


def check_soft_topk(log):
    """Soft top-K weights against the exact top-K book (band 0, beta-neutral) as T -> 0, float64."""
    rng = np.random.default_rng(L.seed_of("soft_check"))
    n, N = 300, 345
    sc = rng.normal(size=(n, N))
    beta = rng.uniform(0.0, 1.8, (n, N))
    H0 = np.stack([L.side_weights(list(np.argsort(-sc[j], kind="stable")[:L.K_MAIN]),
                                  list(np.argsort(sc[j], kind="stable")[:L.K_MAIN]), beta[j], L.K_MAIN)[0]
                   for j in range(n)])
    rows = []
    for T in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6):
        w, _ = NN.soft_book(torch.from_numpy(sc), torch.from_numpy(beta), L.K_MAIN, T)
        rows.append(dict(part="soft_topk", item=f"T_{T:g}", value=float(np.abs(w.numpy() - H0).max())))
    ok = rows[-1]["value"] < 1e-6
    rows.append(dict(part="soft_topk", item="gap_at_smallest_T_below_1e-6", value=rows[-1]["value"], holds=ok))
    log("soft top-K vs exact top-K (max abs weight gap): " + ", ".join(f"{r['item']} {r['value']:.1e}"
                                                                     for r in rows[:-1]) + f" -> {ok}")
    return rows, ok


def check_pl(log):
    """Plackett-Luce with the keep decisions on 6 stocks, K = 2: over every feasible state (at most N - 2K = 2
    stocks in the book, since the stocks just sold are not candidates), the probabilities of all actions sum to
    1 and the vectorised log-probabilities equal the enumeration."""
    K, N = 2, 6
    rng = np.random.default_rng(L.seed_of("pl_check"))
    s = rng.normal(size=N)
    states = [np.array([-1, -1, -1, -1]), np.array([3, -1, -1, -1]), np.array([-1, -1, 0, -1]),
              np.array([3, -1, 0, -1]), np.array([1, 4, -1, -1]), np.array([-1, -1, 2, 5])]
    rows, ok = [], True
    probs = {}
    for slot in states:
        kl = rng.normal(size=2 * K)
        valid = slot >= 0
        vidx = np.flatnonzero(valid)
        tot, gap, n_act = 0.0, 0.0, 0
        held_set = set(slot[valid].tolist())
        cand = [i for i in range(N) if i not in held_set]
        for bits in itertools.product([0, 1], repeat=len(vidx)):
            keep = np.zeros(2 * K, bool)
            keep[vidx] = np.array(bits, bool)
            pk = 1.0
            for k in vidx:
                p = 1 / (1 + math.exp(-kl[k]))
                pk *= p if keep[k] else 1 - p
            nL, nS = K - int(keep[:K].sum()), K - int(keep[K:].sum())
            for pl in itertools.permutations(cand, nL):
                pr, rem = 1.0, list(cand)
                for i in pl:
                    pr *= math.exp(s[i]) / sum(math.exp(s[r]) for r in rem)
                    rem.remove(i)
                cand2 = [i for i in cand if i not in pl]
                for ps in itertools.permutations(cand2, nS):
                    pr2, rem2 = 1.0, list(cand2)
                    for i in ps:
                        pr2 *= math.exp(-s[i]) / sum(math.exp(-s[r]) for r in rem2)
                        rem2.remove(i)
                    prob = pk * pr * pr2
                    tot += prob
                    n_act += 1
                    probs[(tuple(keep), pl, ps)] = prob
                    padL = torch.full((1, K), -1, dtype=torch.long)
                    padS = torch.full((1, K), -1, dtype=torch.long)
                    for j_, i in enumerate(pl):
                        padL[0, j_] = i
                    for j_, i in enumerate(ps):
                        padS[0, j_] = i
                    # nets46.action_logp itself (the function of the PPO update), keep logits from a stub
                    lp, _ = NN.action_logp(_Stub(torch.tensor(kl)[None]), None, torch.tensor(s)[None],
                                           torch.tensor(slot)[None], torch.tensor(valid)[None], None,
                                           torch.tensor(keep)[None], padL, padS)
                    gap = max(gap, abs(float(lp) - math.log(prob)))
        # the sampler of the rollouts (Bernoulli keep, Gumbel-top-k picks) against the exact probabilities
        srng = np.random.default_rng(L.seed_of("pl_sampler", len(rows)))
        n_s = 100_000
        freq = {}
        pk_ = 1 / (1 + np.exp(-kl))
        for _ in range(n_s):
            keep = (srng.random(2 * K) < pk_) & valid
            nL, nS = K - int(keep[:K].sum()), K - int(keep[K:].sum())
            cand = np.ones(N, bool)
            cand[slot[valid]] = False
            pl = NN.gumbel_topk(s / NN.TAU_PL, cand, nL, srng)
            c2 = cand.copy()
            c2[pl] = False
            ps = NN.gumbel_topk(-s / NN.TAU_PL, c2, nS, srng)
            key = (tuple(keep), tuple(int(i) for i in pl), tuple(int(i) for i in ps))
            freq[key] = freq.get(key, 0) + 1
        fgap = max(abs(freq.get(k, 0) / n_s - p) for k, p in probs.items())
        unknown = sum(v for k, v in freq.items() if k not in probs)
        good = abs(tot - 1) < 1e-12 and gap < 1e-12 and fgap < 0.01 and unknown == 0
        ok &= good
        rows.append(dict(part="plackett_luce", item=f"state_{'_'.join(map(str, slot))}", actions=n_act,
                         prob_sum=tot, max_logp_gap=gap, sampler_max_freq_gap=fgap, sampler_unknown=unknown,
                         holds=good))
        probs = {}
    log(f"Plackett-Luce + keep (6 stocks, K = 2, {len(states)} feasible states): sums of probabilities "
        f"{min(r['prob_sum'] for r in rows):.15f} .. {max(r['prob_sum'] for r in rows):.15f}, max log-prob gap "
        f"{max(r['max_logp_gap'] for r in rows):.1e}; sampler, 100,000 draws per state: max |frequency - "
        f"probability| {max(r['sampler_max_freq_gap'] for r in rows):.4f} -> {ok}")
    return rows, ok


class _Stub:
    """A policy whose keep head returns fixed logits (for check_pl)."""
    def __init__(self, kl):
        self.kl = kl

    def keep_logits(self, h, slot_idx, b6):
        return self.kl


def check_signature(log):
    """Shuffle identities (S^i S^j = S^ij + S^ji, S^i S^jk = S^ijk + S^jik + S^jki) and Chen's product against
    the explicit iterated sums of a piecewise-linear path, on random paths; a fine Riemann approximation too."""
    rng = np.random.default_rng(L.seed_of("sig_check"))
    gs, gd, gr1, gr2 = 0.0, 0.0, 0.0, 0.0
    for _ in range(30):
        W = int(rng.integers(3, 10))
        dP = rng.normal(size=(W, 2)) * 0.5
        S = L.chen_signature(dP[None])[0]
        gd = max(gd, float(np.abs(S - L.direct_signature(dP)).max()))
        S1, S2, S3 = S[:2], S[2:6].reshape(2, 2), S[6:].reshape(2, 2, 2)
        for i in range(2):
            for j in range(2):
                gs = max(gs, abs(S1[i] * S1[j] - S2[i, j] - S2[j, i]))
                for k in range(2):
                    gs = max(gs, abs(S1[i] * S2[j, k] - S3[i, j, k] - S3[j, i, k] - S3[j, k, i]))
    for _ in range(5):
        dP = rng.normal(size=(6, 2)) * 0.5
        S = L.chen_signature(dP[None])[0]
        gr1 = max(gr1, float(np.abs(S - L.riemann_signature(dP, 200)).max()))
        gr2 = max(gr2, float(np.abs(S - L.riemann_signature(dP, 2000)).max()))
    # the vectorised signature of many paths against one at a time
    dP = rng.normal(size=(7, 40, 2))
    gv = float(np.abs(L.chen_signature(dP) - np.stack([L.chen_signature(p[None])[0] for p in dP])).max())
    ok = gs < 1e-10 and gd < 1e-10 and gv < 1e-12
    log(f"signature: shuffle identities max gap {gs:.1e}; Chen vs explicit iterated sums {gd:.1e}; vectorised vs "
        f"single {gv:.1e}; Chen vs left Riemann sums with 200 / 2000 sub-steps {gr1:.1e} / {gr2:.1e} -> {ok}")
    return [dict(part="signature", item="shuffle_max_gap", value=gs, holds=gs < 1e-10),
            dict(part="signature", item="chen_vs_direct_max_gap", value=gd, holds=gd < 1e-10),
            dict(part="signature", item="vectorised_vs_single_max_gap", value=gv, holds=gv < 1e-12),
            dict(part="signature", item="chen_vs_riemann_200", value=gr1),
            dict(part="signature", item="chen_vs_riemann_2000", value=gr2)], ok


def data_availability(Y, log):
    """Yahoo columns, Treasury file coverage, torch version and threads."""
    rows = [dict(part="data", item="yahoo_columns", value=" ".join(map(str, Y.columns))),
            dict(part="data", item="yahoo_rows", value=len(Y)),
            dict(part="data", item="yahoo_tickers", value=int(Y.yahoo.nunique())),
            dict(part="data", item="yahoo_first_last", value=f"{Y.date.min().date()} {Y.date.max().date()}"),
            dict(part="data", item="yahoo_md5_ok", value=L.md5(L.YAHOO_PARQUET) == L.YAHOO_MD5,
                 holds=L.md5(L.YAHOO_PARQUET) == L.YAHOO_MD5)]
    y = pd.read_csv(cfg.YIELDS_CSV, index_col=0, parse_dates=True)
    for c in ("DGS2", "DGS10"):
        v = pd.to_numeric(y[c], errors="coerce").loc["2005-01-01":"2025-11-20"]
        rows.append(dict(part="data", item=f"treasury_{c}_coverage_2005_2025",
                         value=f"{v.first_valid_index().date()} .. {v.last_valid_index().date()}, "
                               f"{int(v.notna().sum())} values"))
    rows += [dict(part="data", item="torch", value=torch.__version__),
             dict(part="data", item="torch_threads_per_process", value=cfg.REPL_THREADS),
             dict(part="data", item="workers", value=cfg.REPL_WORKERS)]
    log("data: " + "; ".join(f"{r['item']} {r['value']}" for r in rows))
    return rows


# ---------------------------------------------------------------- data preparation (cached)
def prepare(name, X, R, rf, eps, yh, slope, log):
    """Features of a panel saved in the cache: the (D, N, 87) input memmap, the other arrays in an npz, the
    forward cumulative returns of each H. Returns a dict of paths."""
    CACHE.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    F = L.build_features(X, eps, yh, slope, log)
    log(f"  {name}: features {time.perf_counter() - t:.0f} s")
    paths = dict(inputs=str(CACHE / f"{name}_inputs.npy"))
    L.store_inputs(F, paths["inputs"])
    arr = dict(common=F["common"], beta=F["beta"].astype(np.float32), sig=F["sig"].astype(np.float32),
               c20=F["c20"], X=X, Rtot=R if rf is None else X + rf[:, None], eps=eps,
               nbidx=F["nbidx"], own=F["own"])
    for H in L.HORIZONS:
        arr[f"C{H}"] = L.forward_cum(arr["Rtot"], np.zeros(len(X)) if rf is None else rf, H).astype(np.float32)
    # file names: the forward returns C{H} as fwd{H} (Windows file names ignore case: C20 would overwrite c20)
    fname = {k: (f"fwd{k[1:]}" if k[0] == "C" else k) for k in arr}
    assert len({v.lower() for v in fname.values()} | {"inputs"}) == len(fname) + 1
    for k, a in arr.items():
        paths[k] = str(CACHE / f"{name}_{fname[k]}.npy")
        np.save(paths[k], a)
    log(f"  {name}: cached in {CACHE} ({time.perf_counter() - t:.0f} s)")
    return paths, F


def load_arrays(paths, keys=None, mmap=True):
    """The cached arrays (memmaps by default)."""
    return {k: np.load(p, mmap_mode="r" if mmap else None) for k, p in paths.items() if keys is None or k in keys}


# ---------------------------------------------------------------- timing workers
_W = {}


def _init_worker(paths):
    """Each worker: fixed torch threads, deterministic algorithms, arrays memory-mapped."""
    NN.torch_setup(cfg.REPL_THREADS)
    _W.update(load_arrays(paths))


def _ppo_timing_job(args):
    """Worker: n PPO updates on the simulated training days; seconds and env-days."""
    seed, n_up, lo, hi = args
    inp = NN.Inputs(_W["inputs"], L.common_std(_W["common"], np.arange(lo, hi + 1)), L.input_mask())
    env = NN.Env(inp, _W["beta"], _W["X"], _W["Rtot"], _W["sig"])
    tr = NN.PPOTrainer(env, seed)
    t = time.perf_counter()
    for _ in range(n_up):
        buf, v_end = tr.rollout(lo, hi)
        tr.update(buf, v_end)
    return seed, time.perf_counter() - t, tr.env_days


def timing(paths, log, epochs_try=100):
    """One arm-A training on the simulated years 1-8 (H = 5) with the proposed epochs; PPO env-days per second in
    this process and in REPL_WORKERS parallel workers."""
    NN.torch_setup(cfg.REPL_THREADS)
    A = load_arrays(paths)
    D = A["X"].shape[0]
    tr_end = 8 * L.SIM_YEAR - 1
    H = 5
    train_days = np.arange(L.T0, tr_end - (H + 2) + 1)
    inp = NN.Inputs(A["inputs"], L.common_std(A["common"], train_days), L.input_mask())
    t = time.perf_counter()
    model, hist = NN.train_A(inp, A["beta"], A[f"C{H}"], H, train_days, L.seed_of("timing_A"), epochs_try, log=log)
    tA = time.perf_counter() - t
    log(f"arm A, one training: H = {H}, {len(train_days)} simulated training days, {epochs_try} epochs, "
        f"{tA / 60:.1f} min; loss first/last epoch {hist[0]:+.2f} / {hist[-1]:+.2f}; by 10 epochs "
        + " ".join(f"{np.mean(hist[i:i + 10]):+.2f}" for i in range(0, len(hist), 10)))
    # PPO in this process
    lo, hi = L.T0, tr_end - 2
    inpB = NN.Inputs(A["inputs"], L.common_std(A["common"], np.arange(lo, hi + 1)), L.input_mask())
    env = NN.Env(inpB, A["beta"], A["X"], A["Rtot"], A["sig"])
    trn = NN.PPOTrainer(env, L.seed_of("timing_B"))
    t = time.perf_counter()
    t_roll = t_upd = 0.0
    for u in range(3):
        a = time.perf_counter()
        buf, v_end = trn.rollout(lo, hi)
        b = time.perf_counter()
        st, mr = trn.update(buf, v_end)
        c = time.perf_counter()
        t_roll += b - a
        t_upd += c - b
        log(f"  PPO update {u + 1}: rollout {b - a:.1f} s, update {c - b:.1f} s; mean reward {mr:+.4f}; "
            f"pg {st[0]:+.3f}, value loss {st[1]:.3f}, entropy {st[2]:.2f}, |ratio-1| {st[3]:.3f}")
    tB = time.perf_counter() - t
    v1 = trn.env_days / tB
    log(f"PPO in this process: {trn.env_days} env-days in {tB:.0f} s = {v1:.0f} env-days/s "
        f"(rollouts {t_roll:.0f} s, updates {t_upd:.0f} s)")
    # PPO in parallel workers
    ctx = mp.get_context("spawn")
    t = time.perf_counter()
    with ctx.Pool(cfg.REPL_WORKERS, initializer=_init_worker, initargs=(paths,)) as pool:
        res = pool.map(_ppo_timing_job, [(L.seed_of("timing_B", s), 2, lo, hi) for s in range(cfg.REPL_WORKERS)])
    tP = time.perf_counter() - t
    vP = np.mean([e / s for _, s, e in res])
    log(f"PPO in {cfg.REPL_WORKERS} parallel workers: per worker {vP:.0f} env-days/s (wall {tP:.0f} s incl. start)")
    return dict(tA=tA, epochs=epochs_try, train_days_A=len(train_days), v_single=v1, v_parallel=vP,
                hist=hist)


def estimate(tm, real_days, log):
    """Total time from the measured speeds (rows of the estimate table)."""
    perday_A = tm["tA"] / (tm["train_days_A"] * tm["epochs"])          # seconds per training day per epoch
    W = cfg.REPL_WORKERS
    # training days of each arm-A fit (decision days T0 .. cut - H - 2)
    sim_days = 8 * L.SIM_YEAR - L.T0
    d13 = real_days["2013"] - L.T0
    years = range(2016, 2025)
    test_days = [real_days[str(y)] - L.T0 for y in years]
    d16 = real_days["2016"] - L.T0
    fitsA = dict(sim=12 * sim_days, val=12 * d13, test=3 * sum(test_days), ablations=6 * d16)
    secA = {k: v * tm["epochs"] * perday_A / W for k, v in fitsA.items()}
    return perday_A, fitsA, secA


def step0(log):
    t_start = time.perf_counter()
    head, tag = header(log, "check")
    L.keep_awake()
    RES.mkdir(parents=True, exist_ok=True)
    rows = [dict(part="md5", item=str(p.relative_to(ROOT).as_posix()), value=L.md5(p)) for p in files_read()]
    for r in rows:
        log(f"md5 {r['item']}: {r['value']}")
    rows.append(dict(part="git", item="HEAD", value=head))
    rows.append(dict(part="git", item=f"tag {L.TAG}", value=tag, holds=bool(tag)))
    allok = True

    # 2-3: panel and reproduction
    P = L.real_panel()
    rows += check_panel(P, log)
    allok &= rows[-1]["holds"]
    t = time.perf_counter()
    Q, B, eps = EXP33.residual_pass(P["X"], EXP33.Spec(), log)
    t_res = time.perf_counter() - t
    log(f"residuals (real panel): {t_res / 60:.1f} min")
    rr, ok, tt = reproduce_rev20(P, Q, B, eps, log)
    rows += rr
    allok &= ok
    del Q, B
    if not ok:
        pd.DataFrame(rows).to_csv(RES / "check_step0.csv", index=False)
        raise SystemExit("reproduction failed: stop")

    # 4: features of the real panel, cached, and the look-ahead check
    Y = pd.read_parquet(L.YAHOO_PARQUET)
    yh = L.yahoo_arrays(P["dates"], P["names"], Y)
    slope = L.treasury_slope(P["dates"])
    t = time.perf_counter()
    paths_real, F = prepare("real", P["X"], P["R"], P["rf"], eps, yh, slope, log)
    t_feat_real = time.perf_counter() - t
    la_rows, ok = check_lookahead(P, eps, F, Y, log)
    allok &= ok
    pd.DataFrame(la_rows).to_csv(RES / "check_lookahead.csv", index=False)
    rows.append(dict(part="lookahead", item="all_exact_20_days", value=ok, holds=ok))
    micro_na = float(F["own"][L.T0:, :, L.OWN_COLS.index("micro_na")].mean())
    na_stocks = int((F["own"][L.T0:, :, L.OWN_COLS.index("micro_na")].mean(0) > 0.99).sum())
    rows.append(dict(part="data", item="micro_missing_share_stock_days", value=micro_na))
    rows.append(dict(part="data", item="stocks_without_yahoo", value=na_stocks))
    macro_na = float(np.nanmean(F["common"][L.T0:, 5]))
    rows.append(dict(part="data", item="macro_missing_share_days", value=macro_na))
    log(f"microstructure missing on {100 * micro_na:.2f}% of the stock-days ({na_stocks} stocks always); Treasury "
        f"slope missing on {100 * macro_na:.2f}% of the days")
    first_feature_day = str(P["dates"][L.T0].date())
    rows.append(dict(part="data", item="first_day_with_all_features", value=first_feature_day))
    real_days = {str(y): int(np.flatnonzero(P["dates"].year == y)[-1]) for y in range(2013, 2026)}
    del F, eps
    rows += data_availability(Y, log)
    del Y, yh

    # 5-8: book, soft top-K, Plackett-Luce, signature
    br, ok = check_book(log)
    allok &= ok
    pd.DataFrame(br).to_csv(RES / "check_book.csv", index=False)
    rows.append(dict(part="book", item="book_vs_loop_all", value=ok, holds=ok))
    torch.set_default_dtype(torch.float64)
    sr, ok = check_soft_topk(log)
    allok &= ok
    rows += sr
    pr, ok = check_pl(log)
    allok &= ok
    pd.DataFrame(pr).to_csv(RES / "check_pl.csv", index=False)
    rows.append(dict(part="plackett_luce", item="all_states", value=ok, holds=ok))
    torch.set_default_dtype(torch.float32)
    gr, ok = check_signature(log)
    allok &= ok
    rows += gr

    # 9: simulator
    D, N = P["X"].shape
    t = time.perf_counter()
    sim = L.simulate_market(D, N, L.seed_of("simulator"))
    sim_rows = L.check_simulator(sim)
    for r in sim_rows:
        r["part"] = "simulator"
    rows += sim_rows
    log("simulator: " + "; ".join(f"{r['item']} {r['value']:.4g}" for r in sim_rows))
    np.savez(CACHE / "sim_truth.npz", e=sim["e"], mr=sim["mr"], mu=sim["mu"], phi=sim["phi"], hl=sim["hl"],
             beta=sim["beta"], sigma=sim["sigma"])
    Xs = sim["r"]
    Qs, Bs, eps_s = EXP33.residual_pass(Xs, EXP33.Spec(), log)
    del Qs, Bs
    t_res_sim = time.perf_counter() - t
    paths_sim, Fs = prepare("sim", Xs, Xs.copy(), None, eps_s, None, None, log)
    del Fs, eps_s, sim
    log(f"simulator: residuals and features {(time.perf_counter() - t) / 60:.1f} min")

    # 10-11: times
    tm = timing(paths_sim, log)
    perday_A, fitsA, secA = estimate(tm, real_days, log)
    # PPO budget per seed: the simulator pretraining and the training to 2013 (3 seeds in parallel each), then 9
    # yearly fine-tunings of 20% (one model, one process), plus ~0.25 h of greedy evaluations, within 8 hours;
    # rounded down to a multiple of 40,000 env-days (10% of the budget = whole updates of 16 x 250)
    vP, v1 = tm["v_parallel"], tm["v_single"]
    nB = int((8 - 0.25) * 3600 / (2 / vP + 1.8 / v1) // 40_000 * 40_000)
    hB = (2 * nB / vP + 1.8 * nB / v1) / 3600 + 0.25
    h_prep = (2 * t_res + t_feat_real + t_res_sim) / 3600       # residuals and features again in steps 2-3
    h_total = h_prep + sum(secA.values()) / 3600 + hB + 0.5
    log(f"PPO budget proposed: {nB:,} env-days per seed ({nB // 4000} updates); arm B estimate {hB:.2f} h")
    log(f"total estimate: preparation {h_prep:.2f} h + arm A {sum(secA.values()) / 3600:.2f} h + arm B {hB:.2f} h "
        f"+ descriptives ~0.5 h = {h_total:.2f} h")
    pd.DataFrame(rows).to_csv(RES / "check_step0.csv", index=False)
    pd.DataFrame([dict(item=k, value=v) for k, v in dict(
        t_residuals_real_s=t_res, t_features_real_s=t_feat_real, t_residuals_features_sim_s=t_res_sim,
        t_A_one_training_s=tm["tA"], A_epochs=tm["epochs"], A_train_days=tm["train_days_A"],
        A_s_per_trainday_epoch=perday_A, ppo_envdays_per_s_single=tm["v_single"],
        ppo_envdays_per_s_per_worker_parallel=tm["v_parallel"],
        **{f"A_fit_days_{k}": v for k, v in fitsA.items()},
        **{f"A_hours_{k}_on_{cfg.REPL_WORKERS}_workers": v / 3600 for k, v in secA.items()},
        ppo_budget_per_seed=nB, B_hours=hB, preparation_hours=h_prep, total_hours=h_total).items()]).to_csv(
        RES / "check_times.csv", index=False)
    pd.DataFrame(dict(epoch=np.arange(1, len(tm["hist"]) + 1), loss=tm["hist"])).to_csv(
        RES / "check_timing_A_loss.csv", index=False)
    log(f"arm A: {perday_A * 1e3:.3f} ms per training day per epoch; fits (training days x fits): {fitsA}; hours on "
        f"{cfg.REPL_WORKERS} workers: " + ", ".join(f"{k} {v / 3600:.2f}" for k, v in secA.items()))
    log(f"step 0: all checks passed {allok}; total {(time.perf_counter() - t_start) / 60:.1f} min")
    log(f"paths: {paths_real}")
    return allok


def lookahead_rerun(log):
    """Step 0, point 4 again after the fix of lib46.residuals_range (factor arrays in C order, as in exp33's
    residual_pass): the same 20 days, the real residuals from the cache, the features rebuilt in memory. The first
    run's table is kept as check_lookahead_run1.csv."""
    t0 = time.perf_counter()
    header(log, "lookahead")
    P = L.real_panel()
    eps = np.load(CACHE / "real_eps.npy")
    Y = pd.read_parquet(L.YAHOO_PARQUET)
    yh = L.yahoo_arrays(P["dates"], P["names"], Y)
    slope = L.treasury_slope(P["dates"])
    F = L.build_features(P["X"], eps, yh, slope, log)
    first, keep = RES / "check_lookahead.csv", RES / "check_lookahead_run1.csv"
    if first.exists() and not keep.exists():
        shutil.move(str(first), str(keep))
    la_rows, ok = check_lookahead(P, eps, F, Y, log)
    pd.DataFrame(la_rows).to_csv(first, index=False)
    s0 = pd.read_csv(RES / "check_step0.csv")
    s0 = pd.concat([s0, pd.DataFrame([dict(part="lookahead", item="all_exact_20_days_rerun_after_fix", value=ok,
                                           holds=ok)])], ignore_index=True)
    s0.to_csv(RES / "check_step0.csv", index=False)
    log(f"look-ahead check again (after the fix of residuals_range): all exact {ok}; "
        f"{(time.perf_counter() - t0) / 60:.1f} min")
    return ok


def phase_estimates(log):
    """Wall-clock hours of each phase from the step-0 speeds (check_times.csv). Arm A runs at the measured speed
    slowed by the PPO parallel / single ratio. sim_train and real_val: 12 A fits on 3 workers (4 rounds), then the
    3 PPO seeds side by side. real_test: the B chain (9 x 20% of the budget) in one worker while the 33 A fits share
    the other two; once they end, the chain runs at the single-process speed."""
    tm = dict(pd.read_csv(RES / "check_times.csv").itertuples(index=False))
    nB, E = int(tm["ppo_budget_per_seed"]), int(tm["A_epochs"])
    assert nB == PPO_BUDGET and E == A_EPOCHS
    v1, vP = tm["ppo_envdays_per_s_single"], tm["ppo_envdays_per_s_per_worker_parallel"]
    pA = tm["A_s_per_trainday_epoch"] * v1 / vP
    b = nB / vP
    W = cfg.REPL_WORKERS
    rounds = math.ceil(12 / W)
    est = dict(sim_train=rounds * tm["A_fit_days_sim"] / 12 * E * pA + b,
               real_val=rounds * tm["A_fit_days_val"] / 12 * E * pA + b)
    tA2 = (tm["A_fit_days_test"] + tm["A_fit_days_ablations"]) * E * pA / (W - 1)
    chain = 1.8 * nB
    est["real_test"] = max(tA2, chain / vP if chain <= tA2 * vP else tA2 + (chain - tA2 * vP) / v1)
    est = {k: v / 3600 for k, v in est.items()}
    prep2 = tm["t_residuals_features_sim_s"] / 3600
    prep3 = (tm["t_residuals_real_s"] + tm["t_features_real_s"]) / 3600
    steps = dict(step2=prep2 + est["sim_train"] + 0.15, step3=prep3 + est["real_val"] + est["real_test"] + 0.5)
    rows = [dict(item=f"phase_{k}_hours", value=v) for k, v in est.items()]
    rows += [dict(item=f"{k}_hours", value=v) for k, v in steps.items()]
    rows += [dict(item="total_hours", value=sum(steps.values())),
             dict(item="A_s_per_trainday_epoch_parallel", value=pA)]
    pd.DataFrame(rows).to_csv(RES / "check_times_phases.csv", index=False)
    log("estimates by phase (h): " + ", ".join(f"{k} {v:.2f}" for k, v in est.items()) + "; by step: "
        + ", ".join(f"{k} {v:.2f}" for k, v in steps.items()) + f"; total {sum(steps.values()):.2f}")
    return est


RAM_MIN = 2 * 2 ** 30                 # bytes of free physical memory needed to start step 2 or 3


def free_ram():
    """Free and total physical memory in bytes (Windows, GlobalMemoryStatusEx through ctypes)."""
    import ctypes

    class MemStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MemStatus()
    m.dwLength = ctypes.sizeof(MemStatus)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys, m.ullTotalPhys


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="step 0: checks and times")
    g.add_argument("--lookahead", action="store_true", help="step 0: the look-ahead check again, estimates by phase")
    g.add_argument("--sim", action="store_true", help="step 2: the simulated market (the gate)")
    g.add_argument("--run", action="store_true", help="step 3: the real data")
    a = ap.parse_args()
    log = L.Log(RES / "log.txt")
    if a.check:
        step0(log)
    elif a.lookahead:
        lookahead_rerun(log)
        phase_estimates(log)
    else:
        header(log, "sim" if a.sim else "run")
        free, total = free_ram()
        log(f"free RAM before the run: {free / 2 ** 30:.2f} GiB ({free / 1e9:.2f} GB) of {total / 2 ** 30:.2f} GiB "
            f"({total / 1e9:.2f} GB); stop if below {RAM_MIN / 2 ** 30:.0f} GiB")
        if free < RAM_MIN:
            log("STOP: free RAM below the threshold")
            raise SystemExit("free RAM below 2 GiB: stop and ask")
        L.keep_awake()
        NN.torch_setup(cfg.REPL_THREADS)
        save = run46.a_save(A_EPOCHS)
        assert save == (25, 50, 75, 100), save
        est = dict(pd.read_csv(RES / "check_times_phases.csv").itertuples(index=False))
        run46.LIMIT.update({k: 2 * est[f"phase_{k}_hours"] * 3600 for k in ("sim_train", "real_val", "real_test")})
        log(f"fixed at step 0: PPO budget {PPO_BUDGET:,} env-days per seed, arm A {A_EPOCHS} epochs (schedule of T), "
            f"weights kept at epochs {save}; gate: t > 3, Ledoit-Wolf vs the sparse reversal diff > 0 and "
            f"p < {run46.GATE_P}, median holding >= 5; stop if a phase runs past "
            + ", ".join(f"{k} {v / 3600:.2f} h" for k, v in run46.LIMIT.items()))
        if a.sim:
            run46.step2(log, PPO_BUDGET, A_EPOCHS, prepare)
        else:
            g_ = pd.read_csv(RES / "sim_gate.csv")
            gate = {r.arm: bool(r.passes) for r in g_.itertuples()}
            run46.step3(log, PPO_BUDGET, A_EPOCHS, prepare, gate)


if __name__ == "__main__":
    main()
