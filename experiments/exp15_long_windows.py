"""In the real data, do longer estimation windows help the classical criterion?

In the simulator (exp13) four years of data recover half-lives of 7.5-13
days; in real data that also requires the structure to last four years.

Families: S&P 500 with 30 assets (the exp04 universes), the Euro Stoxx
sectors (exp07), and S&P 500 with LONG_N_SMALL assets (new universes, own
generator). For T_IN in LONG_T_INS, steps forward by T_OUT from t = T_IN; the
steps with t >= max(LONG_T_INS) are shared by every T_IN and give a
like-for-like comparison. At each step: nu and weights for every support on
the in-sample window, phi2 over the T_OUT days after t. Where there are more
than DATASET_MAX_ALL supports, phi2 is computed on the best by nu, the
DATASET_TOP best and DATASET_RANDOM random ones (as exp08), otherwise on all.

Per step: Spearman(nu, phi2) on random + top (or all); out-of-sample
percentile of the minimum-nu support among the random (or all); its phi2
against the random median; assets it shares with the previous step's best.
"""
import sys, pathlib, time, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import config as cfg
from src.data_io import load_prices
from src.estimation import fit_var1, covariance
from src.features import support_nu, basket, phi2_rows
from src.diagnostics import percentile_of, sign_test
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, INK, MUTED


# Import a sibling experiment script as a module, to reuse its functions
def _load(name):
    """Import experiments/<name>.py as a module; its __main__ block does not run."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Families in table order; FAM_TAGS and T_TAGS build the LaTeX macro names (letters only)
FAMILIES = ("spx30", "sector", "spx10")
FAM_TAGS = {"spx30": "spxthirty", "sector": "sector", "spx10": "spxten"}
T_TAGS = {250: "oneyear", 500: "twoyears", 1000: "fouryears"}
# Steps with t >= SHARED_FROM exist for every T_IN: the like-for-like comparison
SHARED_FROM = max(cfg.LONG_T_INS)


# exp08's S&P 500 and sector universes, plus LONG_UNIVERSES of LONG_N_SMALL assets
def universes(rng):
    """List of (family, name, log-price DataFrame); the spx10 assets are drawn with rng."""
    base = _load("exp08_dataset").universes()
    out = [("spx30", name, px) for fam, name, px in base if fam == "spx"]
    out += [("sector", name, px) for fam, name, px in base if fam == "sector"]
    spx = load_prices()
    out += [("spx10", f"spx10_{u}", spx[rng.choice(spx.columns, cfg.LONG_N_SMALL, replace=False)])
            for u in range(1, cfg.LONG_UNIVERSES + 1)]
    return out


def walk(family, name, px, T, rng):
    """Every step of one universe at one estimation window.

    px holds the (days, assets) log prices, T is the estimation window in days,
    rng draws the random candidates. Returns one dict per step (see the module
    docstring for the metrics).
    """
    X = px.values
    subsets = np.array(list(combinations(range(X.shape[1]), cfg.K)))
    rows, prev = [], None
    # Decision days from t = T forward by T_OUT; in sample the T days before t, out of sample the T_OUT after
    for s, t in enumerate(range(T, len(X) - cfg.T_OUT + 1, cfg.T_OUT), 1):
        S_in = X[t - T:t]
        nu, W = support_nu(fit_var1(S_in), covariance(S_in), subsets)
        valid = np.flatnonzero(np.isfinite(nu))
        best = valid[np.argmin(nu[valid])]
        # Many supports: score DATASET_RANDOM random plus the DATASET_TOP best (as exp08)
        if len(subsets) > cfg.DATASET_MAX_ALL:
            ref = rng.choice(valid, cfg.DATASET_RANDOM, replace=False)
            top = valid[np.argsort(nu[valid], kind="stable")[:cfg.DATASET_TOP]]
            cand = np.union1d(ref, top)
        else:
            ref = cand = valid
        # Out-of-sample phi2 of the candidates; pick out the random reference and the best
        # (cand is sorted by np.union1d, and the best by nu is always in it)
        f2 = phi2_rows(basket(X[t:t + cfg.T_OUT], subsets[cand], W[cand]))
        f2_ref = f2[np.searchsorted(cand, ref)]
        f2_best = f2[np.searchsorted(cand, best)]
        ok = np.isfinite(f2)
        # Overlap with the previous step's best; K^2 / N is the expected overlap by chance
        rows.append(dict(family=family, T_in=T, universe=name, n_assets=X.shape[1], step=s, t=t,
                         date=str(px.index[t].date()), shared=t >= SHARED_FROM,
                         candidates=len(cand), spearman=spearmanr(nu[cand][ok], f2[ok]).statistic,
                         pct_best=percentile_of(np.array([f2_best]), f2_ref),
                         phi2_best=f2_best, phi2_random_median=np.nanmedian(f2_ref),
                         common_prev=(len(set(subsets[best].tolist()) & set(subsets[prev].tolist()))
                                      if prev is not None else np.nan),
                         common_chance=cfg.K ** 2 / X.shape[1]))
        prev = best
    return rows


# One family and T_IN: sign test on the Spearman, quartiles of the per-step metrics
def summary(g):
    """Dict of summaries of the per-step rows g; each q(...) entry is (median, 25th, 75th percentile)."""
    share, p = sign_test(g.spearman)
    # Median and quartiles of column c, ignoring NaN (common_prev is NaN at the first step)
    q = lambda c: np.nanpercentile(g[c], [50, 25, 75])
    return dict(steps=len(g), spearman=q("spearman"), positive=share, sign_p=p,
                pct_best=q("pct_best"), phi2_best=q("phi2_best"),
                phi2_random=q("phi2_random_median"), common=q("common_prev"),
                common_mean=g.common_prev.mean(), chance=g.common_chance.mean())


def main():
    """Walk every universe at every T_IN; write results/exp15_long_windows.csv, the long_*
    macros and figures/long_windows.pdf."""
    t_start = time.perf_counter()
    # Separate streams for the new universes and for the candidate draws
    rng_u, rng_c = (np.random.default_rng(s) for s in np.random.SeedSequence(cfg.LONG_SEED).spawn(2))
    rows = []
    for family, name, px in universes(rng_u):
        t_u = time.perf_counter()
        for T in cfg.LONG_T_INS:
            rows += walk(family, name, px, T, rng_c)
        print(f"  {family:<6} {name:<10} {px.shape[1]:2d} assets: {time.perf_counter() - t_u:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp15_long_windows.csv", index=False)

    # Tables and macros on all steps, then only on the steps shared by every T_IN
    numbers = Numbers()
    # (median, q25, q75) as "median [q25, q75]"
    fmt = lambda a: f"{a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]"
    summ = {}
    for subset, label in (("all", "all steps"), ("shared", f"shared steps (t >= {SHARED_FROM})")):
        print(f"\n{label}: median [25%, 75%] over steps")
        print(f"  {'family':<7}{'T_in':>5}{'steps':>6}  {'Spearman(nu, phi2 oos)':>25}  {'rho>0 (sign p)':>15}  "
              f"{'pct best':>8}  {'phi2 best / random':>19}  {'common: median, mean, chance':>29}")
        for family in FAMILIES:
            for T in cfg.LONG_T_INS:
                g = df[(df.family == family) & (df.T_in == T)]
                if subset == "shared":
                    g = g[g.shared]
                r = summary(g)
                summ[(subset, family, T)] = r
                print(f"  {family:<7}{T:>5}{r['steps']:>6}  {fmt(r['spearman']):>25}  "
                      f"{100 * r['positive']:5.0f}% ({r['sign_p']:.3f})  {r['pct_best'][0]:8.0f}  "
                      f"{r['phi2_best'][0]:9.3f} / {r['phi2_random'][0]:.3f}  "
                      f"{r['common'][0]:6.1f} {r['common_mean']:6.2f} {r['chance']:6.2f}")
                key = f"long_{FAM_TAGS[family]}_{T_TAGS[T]}" + ("_shared" if subset == "shared" else "")
                (numbers.set(f"{key}_spearman", r["spearman"][0], 3)
                 .set(f"{key}_positive", 100 * r["positive"], 0)
                 .set(f"{key}_sign_p", p_value(r["sign_p"]))
                 .set(f"{key}_pct_best", r["pct_best"][0], 0)
                 .set(f"{key}_phi_best", r["phi2_best"][0], 3)
                 .set(f"{key}_phi_random", r["phi2_random"][0], 3)
                 .set(f"{key}_common", r["common"][0], 1)
                 .set(f"{key}_common_mean", r["common_mean"], 2)
                 .set(f"{key}_common_chance", r["chance"], 2))
    numbers.write()

    # Figure vs T_IN: median Spearman (left), mean overlap with previous best (right)
    use_thesis_style()
    colors = {"spx30": INK, "sector": ACCENT, "spx10": MUTED}
    marks = {"spx30": "o", "sector": "D", "spx10": "s"}
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.7))
    for family in FAMILIES:
        for subset, ls in (("all", "-"), ("shared", "--")):
            sp = [summ[(subset, family, T)]["spearman"][0] for T in cfg.LONG_T_INS]
            cm = [summ[(subset, family, T)]["common_mean"] for T in cfg.LONG_T_INS]
            kw = dict(color=colors[family], marker=marks[family], ms=3.5, lw=1.0, ls=ls)
            axes[0].plot(cfg.LONG_T_INS, sp, label=family if subset == "all" else None, **kw)
            axes[1].plot(cfg.LONG_T_INS, cm, **kw)
        # Chance overlap K^2 / N of this family, dotted
        axes[1].axhline(summ[("all", family, cfg.LONG_T_INS[0])]["chance"], color=colors[family],
                        lw=0.7, ls=":")
    axes[0].axhline(0, color=INK, lw=0.5)
    axes[0].set_ylabel(r"median Spearman($\nu$, $\varphi^2$ out)")
    axes[1].set_ylabel("best by $\\nu$: assets shared\nwith previous step (mean)")
    axes[1].text(0.03, 0.97, "dotted: chance, $K^2/N$", transform=axes[1].transAxes,
                 va="top", fontsize=7, color=MUTED)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(cfg.LONG_T_INS, [str(T) for T in cfg.LONG_T_INS])
        ax.minorticks_off()
        ax.set_xlabel("$T_{in}$ (days)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=INK, lw=1.0), plt.Line2D([], [], color=INK, lw=1.0, ls="--")]
    labels += ["all steps", f"steps with t >= {SHARED_FROM}"]
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    print("\nfigure:", save_figure(fig, "long_windows"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
