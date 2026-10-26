"""Robustness checks on the conclusions of exp05 and exp11. Four independent
parts: if one fails, the others still run. No macros, only results/exp13_*.csv
and printed tables (plus figures/planted_grid.pdf).

E  Calibration of the split-half test on simulated AR(1): how reliable are
   phi2 and VR(10) between halves when the half-lives are known?
B  Split-half stability on the 500 best supports by nu (exp08 universes and
   steps), next to exp11's 300 random ones.
A  The planted-basket grid: N x T_IN x half-life (exp05 is N = 30, T_IN = 250).
D  Trading with execution delay 0: exp03 rerun through its --exec-delay option.
"""
import sys, pathlib, time, traceback, subprocess, importlib.util, argparse
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from itertools import combinations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon

import config as cfg
from src.estimation import fit_var1, covariance
from src.features import support_nu, basket, phi2_rows, variance_ratio
from src.simulate import planted_universe
from src.diagnostics import sign_test
from src.reporting import use_thesis_style, save_figure, ACCENT, INK, MUTED


# Import a sibling experiment script as a module, to reuse its functions
def _load(name):
    """Import experiments/<name>.py as a module; its __main__ block does not run."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def q3(x):
    """Median and 25th-75th percentiles, ignoring NaN."""
    return np.nanpercentile(x, [50, 25, 75])


# Spearman on the pairs where both values are finite; NaN with fewer than 10 pairs
def rho(a, b):
    """Spearman correlation of two (n,) arrays on the pairs where both are finite."""
    ok = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok]).statistic if ok.sum() >= 10 else np.nan


# ---------------------------------------------------------------- E
def part_e(rng):
    """AR(1) with half-lives log-uniform in a band; phi2 and VR(10) on two
    halves; Spearman between halves and with the true phi2.

    Same horizons H (days) and VR lag as exp11, so the calibration reads directly
    against exp11's split-half numbers. One row per (horizon, band) in
    results/exp13_reliability_calibration.csv.
    """
    n, vol, rows = cfg.ROBUST_SERIES, cfg.SIM_VOL, []
    for H in cfg.REL_HORIZONS:
        # Each series of H days is split into two halves of H // 2 days
        h = H // 2
        for lo, hi in cfg.ROBUST_BANDS:
            r = {k: [] for k in ("phi2", "vr10", "phi2_truth", "vr10_truth")}
            for _ in range(cfg.ROBUST_REPS):
                # n series, half-lives log-uniform in [lo, hi], phi = 2^(-1 / half-life)
                phi = 2.0 ** (-1.0 / np.exp(rng.uniform(np.log(lo), np.log(hi), n)))
                e = rng.normal(0.0, vol, (n, H))
                z = np.empty((n, H))
                # AR(1) paths started from their stationary distribution
                z[:, 0] = rng.normal(0.0, vol / np.sqrt(1 - phi ** 2))
                for t in range(1, H):
                    z[:, t] = phi * z[:, t - 1] + e[:, t]
                # Spearman between halves, and of half 1 with the true phi2
                p1, p2 = phi2_rows(z[:, :h]), phi2_rows(z[:, h:])
                v1, v2 = variance_ratio(z[:, :h], cfg.REL_VR_LAG), variance_ratio(z[:, h:], cfg.REL_VR_LAG)
                r["phi2"].append(rho(p1, p2))
                r["vr10"].append(rho(v1, v2))
                r["phi2_truth"].append(rho(p1, phi ** 2))
                r["vr10_truth"].append(rho(v1, phi ** 2))
            # Median and quartiles over the ROBUST_REPS replications
            row = dict(horizon=H, hl_lo=lo, hl_hi=hi)
            for k, v in r.items():
                row[k], row[f"{k}_q25"], row[f"{k}_q75"] = q3(v)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(cfg.RESULTS / "exp13_reliability_calibration.csv", index=False)
    print("Spearman between halves (median [25%, 75%]) and of half 1 with the true phi2")
    for r in df.itertuples():
        print(f"  H={r.horizon:3d}  half-life [{r.hl_lo:2d}, {r.hl_hi:2d}]  "
              f"phi2 {r.phi2:+.3f} [{r.phi2_q25:+.3f}, {r.phi2_q75:+.3f}]  "
              f"VR10 {r.vr10:+.3f} [{r.vr10_q25:+.3f}, {r.vr10_q75:+.3f}]  "
              f"phi2 vs truth {r.phi2_truth:+.3f}  VR10 vs truth {r.vr10_truth:+.3f}")
    # Band whose phi2 split-half Spearman is closest to the observed 0.022 at H = 125
    h125 = df[df.horizon == 125]
    near = h125.iloc[(h125.phi2 - 0.022).abs().argmin()]
    print(f"  closest to the observed 0.022 (phi2, H=125): half-life [{near.hl_lo}, {near.hl_hi}], "
          f"{near.phi2:+.3f}")


# ---------------------------------------------------------------- B
def part_b():
    """Split-half Spearman of phi2 and VR(10) on the 500 best supports by nu.

    Same universes and steps as exp08: decision days t = T_IN, T_IN + T_OUT, ...,
    nu and weights on the T_IN days before t, the two halves after t. One row per
    (universe, step, horizon) in results/exp13_top_reliability.csv.
    """
    exp08 = _load("exp08_dataset")
    # Cross-check: at spx1 step 1 the top-500 must equal exp08's stored 'top' candidates
    check = ("spx1", 1)
    top_check = pq.read_table(cfg.RESULTS / "exp08_dataset.parquet", columns=["assets", "origin"],
                              filters=[("universe", "=", check[0]), ("step", "=", check[1])]).to_pandas()
    top_check = set(top_check[top_check.origin.isin(["top", "random+top"])].assets)
    rows = []
    for family, name, px in exp08.universes():
        X = px.values
        subsets = np.array(list(combinations(range(X.shape[1]), cfg.K)))
        # exp08's decision days: steps of T_OUT days, each with T_IN days before it and T_OUT after
        starts = list(range(cfg.T_IN, len(X) - cfg.T_OUT + 1, cfg.T_OUT))
        for s, t in enumerate(starts, 1):
            # nu on every support; keep the DATASET_TOP smallest among the valid ones
            S_in = X[t - cfg.T_IN:t]
            nu, W = support_nu(fit_var1(S_in), covariance(S_in), subsets)
            valid = np.flatnonzero(np.isfinite(nu))
            top = valid[np.argsort(nu[valid], kind="stable")[:cfg.DATASET_TOP]]
            if (name, s) == check:
                assert {" ".join(map(str, r)) for r in subsets[top]} == top_check, "top-500 differs from exp08"
                print(f"  top-500 at {name} step {s} matches exp08's 'top' candidates")
            sup, w = subsets[top], W[top]
            # Split-half Spearman of phi2 and VR(10) on the two halves of [t, t + H)
            for H in cfg.ROBUST_TOP_HORIZONS:
                # A horizon that runs past the end of the panel is skipped at this step
                if t + H > len(X):
                    continue
                h = H // 2
                B1, B2 = basket(X[t:t + h], sup, w), basket(X[t + h:t + H], sup, w)
                rows.append(dict(family=family, universe=name, step=s, horizon=H, n=len(sup),
                                 r_phi2=rho(phi2_rows(B1), phi2_rows(B2)),
                                 r_vr10=rho(variance_ratio(B1, cfg.REL_VR_LAG),
                                            variance_ratio(B2, cfg.REL_VR_LAG))))
    df = pd.DataFrame(rows)
    df.to_csv(cfg.RESULTS / "exp13_top_reliability.csv", index=False)
    # Compare with exp11's random supports for the same family, horizon and measure
    ref = pd.read_csv(cfg.RESULTS / "exp11_target_reliability.csv")
    print("Spearman between halves, median [25%, 75%] over queries: top-500 by nu vs exp11's 300 random")
    for (family, H), g in df.groupby(["family", "horizon"], sort=False):
        out = []
        for m, col in (("phi2", "r_phi2"), ("vr10", "r_vr10")):
            a = q3(g[col])
            b = q3(ref[(ref.family == family) & (ref.horizon == H) & (ref.measure == m)].r_within)
            out.append(f"{m}: top {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] vs random {b[0]:+.3f} "
                       f"[{b[1]:+.3f}, {b[2]:+.3f}]")
        print(f"  {family:<6} H={H}: " + "   ".join(out) + f"   ({len(g)} queries)")


# ---------------------------------------------------------------- A
def part_a(rng):
    """Recovery of the planted support over N x T_IN x half-life.

    For every cell, ROBUST_GRID_REPS planted universes (src.simulate.planted_universe),
    every K-support enumerated and ranked by in-sample nu on the first T_in days.
    exp05's cell (N_ASSETS, T_IN) is skipped and read from its csv. Writes
    results/exp13_planted_grid.csv and figures/planted_grid.pdf.
    """
    exp05 = _load("exp05_planted")
    hl, rows = cfg.ROBUST_GRID_HALF_LIVES, []
    for N in cfg.ROBUST_GRID_N:
        subsets = np.array(list(combinations(range(N), cfg.K)))
        # Index of each support, to locate the planted one in the nu ranking
        position = {tuple(r): i for i, r in enumerate(subsets.tolist())}
        for T in cfg.ROBUST_GRID_T_IN:
            if (N, T) == (cfg.N_ASSETS, cfg.T_IN):
                continue                                  # that is exp05
            t_c = time.perf_counter()
            for h in hl:
                for rep in range(cfg.ROBUST_GRID_REPS):
                    # Rank of the planted support by in-sample nu (NaN nu ranks last)
                    X, S, w = planted_universe(N, cfg.K, T + cfg.T_OUT, h, rng)
                    # Only the first T days enter nu; the T_OUT days after are drawn but not used here
                    S_in = X[:T]
                    nu, _ = support_nu(fit_var1(S_in), covariance(S_in), subsets)
                    score = np.where(np.isfinite(nu), nu, np.inf)
                    order = np.argsort(score)
                    p = position[tuple(S.tolist())]
                    # phi = 2^(-1 / half-life), so phi^2 = 2^(-2 / half-life)
                    phi2_true = 2.0 ** (-2.0 / h)
                    # Excess of nu over the true phi2, next to (1 - phi2) N / (T_in - 1)
                    rows.append(dict(N=N, T_in=T, half_life=h, rep=rep + 1,
                                     planted_rank=int(np.flatnonzero(order == p)[0]) + 1,
                                     common_best=len(set(subsets[order[0]].tolist()) & set(S.tolist())),
                                     nu_planted=nu[p], phi2_true=phi2_true,
                                     excess=nu[p] - phi2_true,
                                     excess_predicted=(1 - phi2_true) * N / (T - 1)))
            print(f"  N={N:2d} T_in={T:4d}: {time.perf_counter() - t_c:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df["found"] = df.planted_rank == 1
    df.to_csv(cfg.RESULTS / "exp13_planted_grid.csv", index=False)

    # Add exp05's cell (N_ASSETS, T_IN) at the same half-lives, then summarise every cell
    e5 = pd.read_csv(cfg.RESULTS / "exp05_planted.csv")
    e5 = e5[e5.half_life.isin(hl)].assign(N=cfg.N_ASSETS, T_in=cfg.T_IN,
                                          found=lambda d: d.planted_rank == 1,
                                          excess=lambda d: d.nu_planted - d.phi2_true,
                                          excess_predicted=lambda d: (1 - d.phi2_true) * cfg.N_ASSETS / (cfg.T_IN - 1))
    full = pd.concat([df, e5[df.columns.intersection(e5.columns)]], ignore_index=True)
    summ = full.groupby(["N", "T_in", "half_life"]).agg(
        found=("found", "mean"), common=("common_best", "median"),
        excess=("excess", "median"), predicted=("excess_predicted", "first")).reset_index()
    print("\nrecovery share by half-life; threshold = half-life at 50% (log-interpolated, exp05's rule)")
    thr = {}
    for (N, T), g in summ.groupby(["N", "T_in"]):
        thr[(N, T)] = exp05.threshold(g.half_life.to_numpy(float), g.found.to_numpy())
        tag = "  (exp05)" if (N, T) == (cfg.N_ASSETS, cfg.T_IN) else ""
        print(f"  N={N:2d} T_in={T:4d}: " + " ".join(f"{s:4.2f}" for s in g.found)
              + f"   threshold {thr[(N, T)]:.2f} d   common {g.common.median():.0f}{tag}")
    print("\nmedian excess of nu over the true phi2, observed / (1 - phi2) N / (T_in - 1)")
    for (N, T), g in summ.groupby(["N", "T_in"]):
        print(f"  N={N:2d} T_in={T:4d}: " + "  ".join(
            f"h{h:g} {e:+.3f}/{p:.3f}" for h, e, p in zip(g.half_life, g.excess, g.predicted)))

    # Figure: share ranked first vs half-life, one panel per N, one line per T_IN
    use_thesis_style()
    fig, axes = plt.subplots(1, len(cfg.ROBUST_GRID_N), figsize=(5.4, 2.4), sharey=True)
    shades = {250: "#9cc3ef", 500: ACCENT, 1000: "#16407a"}
    marks = {250: "o", 500: "D", 1000: "s"}
    for ax, N in zip(axes, cfg.ROBUST_GRID_N):
        for T in cfg.ROBUST_GRID_T_IN:
            g = summ[(summ.N == N) & (summ.T_in == T)]
            ax.plot(g.half_life, g.found, marker=marks[T], color=shades[T], ms=3.5, lw=1.1,
                    label=f"$T_{{in}}$ = {T}")
        ax.axhline(0.5, color=INK, lw=0.5, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(hl, [f"{h:g}" for h in hl])
        ax.minorticks_off()
        ax.set_title(f"N = {N}")
        ax.set_xlabel("half-life (days)")
    axes[0].set_ylabel("planted support ranked first")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    print("figure:", save_figure(fig, "planted_grid"))


# ---------------------------------------------------------------- D
def part_d():
    """exp03 with execution delay 0, against the default (delay 1).

    Returns are per basket over its out-of-sample window, P&L / CAPITAL; the
    table reports medians across windows in %.
    Writes results/exp13_delay0.csv, one column per delay.
    """
    # Rerun exp03 with delay 0; it writes exp03_trading_delay0.csv next to the default csv
    subprocess.run([sys.executable, str(ROOT / "experiments" / "exp03_trading.py"), "--exec-delay", "0"],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    rows = []
    for delay, name in ((0, "exp03_trading_delay0.csv"), (cfg.EXEC_DELAY, "exp03_trading.csv")):
        df = pd.read_csv(cfg.RESULTS / name)
        # Gross P&L in dollars turned into a return on CAPITAL, like net_return
        df["gross_return"] = df.gross_pnl / cfg.CAPITAL
        # Per window: median return of the top and random groups; top minus random in %
        pw = df.groupby(["window", "group"])[["net_return", "gross_return"]].median().unstack("group")
        diff = 100 * (pw["net_return"]["top"] - pw["net_return"]["random"])
        share, sp = sign_test(diff)
        # Share of trades closed by the stop, per group
        stops = df.groupby("group").n_stops.sum() / df.groupby("group").n_trades.sum()
        rows.append(dict(delay=delay, windows=len(pw),
                         net_top=100 * pw["net_return"]["top"].median(),
                         net_random=100 * pw["net_return"]["random"].median(),
                         gross_top=100 * pw["gross_return"]["top"].median(),
                         gross_random=100 * pw["gross_return"]["random"].median(),
                         top_beats_random=share, sign_p=sp, wilcoxon_p=wilcoxon(diff).pvalue,
                         diff_median=diff.median(), stop_share_top=stops["top"],
                         stop_share_random=stops["random"]))
    out = pd.DataFrame(rows)
    out.to_csv(cfg.RESULTS / "exp13_delay0.csv", index=False)
    print(out.T.to_string(header=[f"delay {d}" for d in out.delay], float_format=lambda x: f"{x:+.4f}"))


# Run the selected parts in order; a failing part is reported and the next one still runs
def main(parts="EBAD"):
    """Run the parts whose letters are in `parts` (E, B, A, D), timing each in minutes."""
    t0 = time.perf_counter()
    # Separate streams for E and A: running one part alone gives the same draws
    rng_e, rng_a = (np.random.default_rng(s) for s in np.random.SeedSequence(cfg.ROBUST_SEED).spawn(2))
    for tag, fn in (("E: calibration on AR(1)", lambda: part_e(rng_e)),
                    ("B: top-500 by nu", part_b),
                    ("A: planted grid", lambda: part_a(rng_a)),
                    ("D: execution delay 0", part_d)):
        if tag[0] not in parts:
            continue
        print(f"\n=================== Part {tag}", flush=True)
        t = time.perf_counter()
        try:
            fn()
            print(f"Part {tag[0]} done in {(time.perf_counter() - t) / 60:.1f} min", flush=True)
        except Exception:
            traceback.print_exc()
            print(f"Part {tag[0]} FAILED after {(time.perf_counter() - t) / 60:.1f} min", flush=True)
    print(f"\ntotal time: {(time.perf_counter() - t0) / 60:.1f} min")


# Command line: --parts picks the parts, all four by default
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="EBAD", help="which parts to run, e.g. A or EB")
    main(ap.parse_args().parts.upper())
