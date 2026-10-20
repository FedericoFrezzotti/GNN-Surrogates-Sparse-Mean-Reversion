"""Inside a sector, is pairwise cointegration above noise and stable from one
window to the next, unlike in the S&P 500 universes drawn at random (exp06)?

One universe per Euro Stoxx sector sheet, plus the Euro Stoxx 50 (several
sectors, same market) as a comparison: the series load_prices keeps (complete
over the whole sample, no stretch of STALE_RUN or more unchanged prices), in
log prices. Every pair with the share of windows in which it is cointegrated
goes to a second file, exp07_top_pairs.csv.
Steps as in exp04 (T_IN days in sample, forward by T_OUT). At each step the
graph of src/graph.py on the in-sample days; between consecutive steps the same
Spearman and top-edge Jaccard as exp06, for coint and corr. Reference:
SECTOR_NOISE_PANELS panels of independent random walks per sheet, same number
of days and of series, through exactly the same steps. The S&P 500 numbers are
read from exp06, not recomputed.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import spearmanr

import config as cfg
from src.data_io import load_prices
from src.graph import edges, eg_critical, upper
from src.simulate import random_walks
from src.reporting import Numbers, use_thesis_style, save_figure, ACCENT, CLOUD, INK, MUTED

TOP_SHARE = 0.10                     # as in exp06
EDGE_TYPES = ("coint", "corr")
SIGNED = ("corr",)                   # ranked by |weight|; coint by weight
LABELS = {"utilities": "Utilities", "banks": "Banks", "technology": "Technology",
          "energy": "Energy", "industrials": "Industrials", "eurostoxx": "Euro Stoxx 50"}


# True if all weights are (numerically) equal: no ranking to compare, as in exp06
def flat(w):
    return np.ptp(w) <= 1e-12 * max(1.0, np.abs(w).max())


# Jaccard index of two collections, taken as sets
def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


# Indices of the strongest TOP_SHARE of edges (by |weight| for corr)
def top_edges(w, signed):
    k = int(round(TOP_SHARE * len(w)))
    return np.argsort(-(np.abs(w) if signed else w))[:k]


def walk(X, crit):
    """Run the exp04 steps over a (T, n) log-price panel. Returns the rows for
    consecutive steps (stability measures as in exp06), the share of pairs
    cointegrated at 5% in each window, and for each pair of assets (upper
    triangle order) the number of windows in which it is cointegrated."""
    starts = range(cfg.T_IN, len(X) - cfg.T_OUT + 1, cfg.T_OUT)
    wins = []
    for t in starts:
        E = edges(X[t - cfg.T_IN:t])
        wins.append({k: upper(E[k]) for k in EDGE_TYPES})
    coint = np.array([w["coint"] > -crit for w in wins])      # (windows, pairs)
    share = coint.mean(axis=1)
    # Consecutive windows: Spearman and top-edge Jaccard per edge type, as in exp06
    rows = []
    for s in range(1, len(wins)):
        row = dict(step=s, coint_share_prev=share[s - 1], coint_share_next=share[s])
        for k in EDGE_TYPES:
            w0, w1 = wins[s - 1][k], wins[s][k]
            if flat(w0) or flat(w1):
                row[f"spearman_{k}"] = row[f"jaccard_{k}"] = np.nan
                continue
            row[f"spearman_{k}"] = spearmanr(w0, w1).statistic
            row[f"jaccard_{k}"] = jaccard(top_edges(w0, k in SIGNED), top_edges(w1, k in SIGNED))
        rows.append(row)
    return rows, share, coint.sum(axis=0)


# "median [q1, q3]" of a share, in percent, for the console table
def q(x):
    q1, q2, q3 = np.nanpercentile(x, [25, 50, 75])
    return f"{100 * q2:.1f} [{100 * q1:.1f}, {100 * q3:.1f}]"


def main():
    t_start = time.perf_counter()
    # EG 5% critical value at T_IN; one seed stream for every noise panel
    crit = eg_critical(cfg.T_IN)
    rng = np.random.default_rng(cfg.SECTOR_SEED)
    rows, groups, tops, pair_rows = [], [], [], []

    # Each sheet: the real panel through the exp04 steps, then same-size random walks
    for sheet, key in cfg.SECTOR_SHEETS.items():
        px = load_prices(universe=sheet)        # complete, no stale stretch
        X, n = px.values, px.shape[1]
        starts = list(range(cfg.T_IN, len(X) - cfg.T_OUT + 1, cfg.T_OUT))
        tag = dict(sheet=sheet, n_assets=n)

        real, share, counts = walk(X, crit)
        rows += [dict(source="real", panel=0, **tag, oos_start=str(px.index[starts[r["step"] - 1]].date()),
                      **r) for r in real]
        # Reference: random-walk panels with the same days and series, same steps
        noise_share, noise_max = [], []
        for panel in range(1, cfg.SECTOR_NOISE_PANELS + 1):
            noise, sh, cnt = walk(random_walks(len(X), n, rng), crit)
            rows += [dict(source="noise", panel=panel, **tag,
                          oos_start=str(px.index[starts[r["step"] - 1]].date()), **r) for r in noise]
            noise_share += list(sh)
            noise_max.append(100 * cnt.max() / len(sh))
        groups.append(dict(key=key, label=LABELS[key], n=n, share_real=share,
                           share_noise=np.array(noise_share), noise_max=np.median(noise_max)))

        # Rank pairs by windows cointegrated; the top 5 are kept for the console
        iu, names = np.triu_indices(n, k=1), list(px.columns)
        order = np.argsort(-counts, kind="stable")
        pair_rows += [dict(sheet=sheet, asset_a=names[iu[0][i]], asset_b=names[iu[1][i]],
                           windows=int(counts[i]), pct_windows=100 * counts[i] / len(share),
                           noise_max_pct=groups[-1]["noise_max"]) for i in order]
        tops.append((sheet, [(names[iu[0][i]], names[iu[1][i]], 100 * counts[i] / len(share))
                             for i in order[:5]]))
        print(f"  {sheet:<10} {n:2d} series, {len(starts)} steps", flush=True)

    df = pd.DataFrame(rows)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp07_sector_universes.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(cfg.RESULTS / "exp07_top_pairs.csv", index=False)

    # S&P 500 random universes, as exp06 computed them (every window once)
    e6 = pd.read_csv(cfg.RESULTS / "exp06_graph_stability.csv")
    r6, n6 = e6[e6.source == "real"], e6[e6.source == "noise"]
    last = r6[r6.step == r6.step.max()]
    groups.append(dict(key="spx", label="S&P 500,\nrandom 30", n=cfg.N_ASSETS,
                       share_real=np.concatenate([r6.coint_share_prev, last.coint_share_next]),
                       share_noise=np.concatenate([n6.coint_share_prev, n6.coint_share_next]),
                       noise_max=np.nan))

    # Real and noise stability rows of a group (the S&P 500 ones come from exp06)
    def measures(g):
        if g["key"] == "spx":
            return r6, n6
        sub = df[df.sheet == {v: k for k, v in cfg.SECTOR_SHEETS.items()}[g["key"]]]
        return sub[sub.source == "real"], sub[sub.source == "noise"]

    # Console table: cointegration share and stability per universe, real vs noise
    table = []
    for g in groups:
        real, noise = measures(g)
        table.append({"universe": g["label"].replace("\n", " "), "n": g["n"],
                      "coint % real": q(g["share_real"]), "coint % noise": q(g["share_noise"]),
                      "Sp coint real": real.spearman_coint.median(),
                      "Sp coint noise": noise.spearman_coint.median(),
                      "Jac coint real": real.jaccard_coint.median(),
                      "Jac coint noise": noise.jaccard_coint.median(),
                      "Sp corr real": real.spearman_corr.median(),
                      "Sp corr noise": noise.spearman_corr.median()})
    print("\n" + pd.DataFrame(table).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print(f"\npairs cointegrated (5%, EG critical {crit:.3f}) in the most windows:")
    for (sheet, best), g in zip(tops, groups):
        print(f"  {sheet}  (noise: most-cointegrated pair in {g['noise_max']:.0f}% of windows, "
              f"median over {cfg.SECTOR_NOISE_PANELS} panels)")
        for a, b, pct in best:
            print(f"      {pct:5.1f}%  {a}  -  {b}")

    # LaTeX macros for the sector universes (the S&P 500 group, last, is left out)
    numbers = Numbers()
    for g in groups[:-1]:
        real, noise = measures(g)
        k = g["key"]
        (numbers.set(f"sector_{k}_assets", g["n"], 0)
         .set(f"sector_{k}_coint_share_real", 100 * np.median(g["share_real"]), 1)
         .set(f"sector_{k}_coint_share_noise", 100 * np.median(g["share_noise"]), 1)
         .set(f"sector_{k}_spearman_coint_real", real.spearman_coint.median(), 2)
         .set(f"sector_{k}_spearman_coint_noise", noise.spearman_coint.median(), 2))
    numbers.write()

    # Figure: share of cointegrated pairs (top) and its stability (bottom), real vs noise
    use_thesis_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.4, 4.6), sharex=True)
    pos = np.arange(len(groups))

    # Paired boxplots at each group's position: real in accent, noise in cloud
    def paired(ax, pairs):
        for k, color in enumerate((ACCENT, CLOUD)):
            data = [np.asarray(p[k], float) for p in pairs]
            bp = ax.boxplot([x[np.isfinite(x)] for x in data], positions=pos + (k - 0.5) * 0.36,
                            widths=0.3, whis=(5, 95), patch_artist=True, showfliers=False)
            for box in bp["boxes"]:
                box.set(facecolor=color, edgecolor=MUTED, linewidth=0.6)
            for part in ("whiskers", "caps"):
                for line in bp[part]:
                    line.set(color=MUTED, linewidth=0.6)
            for line in bp["medians"]:
                line.set(color=INK, linewidth=1.0)

    paired(ax1, [(100 * g["share_real"], 100 * g["share_noise"]) for g in groups])
    ax1.set_ylabel("% pairs cointegrated at 5%")
    ax1.set_title("Engle-Granger, each window")
    paired(ax2, [(measures(g)[0].spearman_coint, measures(g)[1].spearman_coint) for g in groups])
    ax2.axhline(0, color=INK, lw=0.5)
    ax2.set_ylabel("Spearman of coint, $s$ vs $s+1$")
    ax2.set_title("Stability of the cointegration graph")
    ticks = {"spx": "S&P 500,\nrandom 30", "eurostoxx": "Euro Stoxx\n50 ({n})"}
    ax2.set_xticks(pos, [ticks.get(g["key"], g["label"] + "\n({n})").format(n=g["n"])
                         for g in groups], fontsize=7)
    for ax in (ax1, ax2):
        ax.axvline(len(groups) - 1.5, color=MUTED, lw=0.6, ls=":")
    fig.legend([Patch(facecolor=ACCENT, edgecolor=MUTED), Patch(facecolor=CLOUD, edgecolor=MUTED)],
               ["real data", "independent random walks, same size"],
               loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    print("\nfigure:", save_figure(fig, "sector_coint"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
