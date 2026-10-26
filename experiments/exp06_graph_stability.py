"""Is the market structure stable from one window to the next, while the
minimum-nu basket is not?

Same universes and steps as exp04. At every step a graph is built on the T_IN
in-sample days (src/graph.py). Consecutive steps of the same universe are
compared edge by edge (Spearman over the N(N-1)/2 weights, Jaccard of the
strongest TOP_SHARE of edges) and node by node (Spearman over the N assets).
Reference: N independent random walks over T_IN + T_OUT days, graphs on
[0, T_IN) and [T_OUT, T_OUT + T_IN), i.e. the stability that the overlap of
two consecutive windows produces on its own. The baskets of exp04 give the
same comparison for the best support by nu and for random supports.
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
from src.estimation import fit_var1, covariance
from src.selection import nu_weights
from src.graph import edges, node_features, eg_critical, upper
from src.simulate import random_walks
from src.reporting import Numbers, use_thesis_style, save_figure, ACCENT, CLOUD, INK, MUTED

# Share of the N(N-1)/2 edges taken as the strongest; the edge types and node features of src/graph.py compared
TOP_SHARE = 0.10
EDGE_TYPES = ("corr", "pcorr", "coint")
SIGNED = ("corr", "pcorr")                 # ranked by |weight|; coint by weight
FEATURES = ("vol", "beta", "avg_corr")


def window(S, crit):
    """Upper-triangle weights per edge type, node features, and the share of
    pairs cointegrated at 5% (coint weight = -t, so t < crit <=> weight > -crit)."""
    E = edges(S)
    w = {k: upper(E[k]) for k in EDGE_TYPES}
    return w, node_features(S), float(np.mean(w["coint"] > -crit))


# Jaccard index of two collections, taken as sets
def jaccard(a, b):
    """|a & b| / |a | b| of the two collections as sets, in [0, 1]."""
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


# Indices of the strongest TOP_SHARE of edges (by |weight| for the signed edge types)
def top_edges(w, signed):
    """Positions in w (upper-triangle weights) of the round(TOP_SHARE * len(w)) largest, by |w| if signed."""
    k = int(round(TOP_SHARE * len(w)))
    return np.argsort(-(np.abs(w) if signed else w))[:k]


def flat(w):
    """All weights equal: e.g. pcorr when Ledoit-Wolf shrinks fully to a
    multiple of the identity, which is common on independent random walks."""
    return np.ptp(w) <= 1e-12 * max(1.0, np.abs(w).max())


def compare(g0, g1):
    """Stability between two windows: Spearman and top-edge Jaccard per edge
    type, Spearman per node feature. NaN for an edge type whose weights are
    flat in either window: there is no ranking, and the top edges would be
    picked by index order alone."""
    (w0, F0, _), (w1, F1, _) = g0, g1
    out = {}
    for k in EDGE_TYPES:
        if flat(w0[k]) or flat(w1[k]):
            out[f"spearman_{k}"] = out[f"jaccard_{k}"] = np.nan
            continue
        out[f"spearman_{k}"] = spearmanr(w0[k], w1[k]).statistic
        out[f"jaccard_{k}"] = jaccard(top_edges(w0[k], k in SIGNED),
                                      top_edges(w1[k], k in SIGNED))
    for f in FEATURES:
        out[f"spearman_{f}"] = spearmanr(F0[f], F1[f]).statistic
    return out


# "median [q1, q3]" text for the console table, NaN ignored
def iqr_text(x):
    """Median and quartiles of x as "q2 [q1, q3]", three decimals."""
    q1, q2, q3 = np.nanpercentile(x, [25, 50, 75])
    return f"{q2:.3f} [{q1:.3f}, {q3:.3f}]"


def main():
    """Compare the graphs and the baskets of consecutive exp04 steps, real data vs random walks.

    Needs results/exp04_walkforward.csv. Writes results/exp06_graph_stability.csv (one row per pair
    of consecutive steps and source, "real" or "noise"), the graph_* macros and
    figures/graph_stability.pdf.
    """
    t_start = time.perf_counter()
    prices = load_prices()
    wf = pd.read_csv(cfg.RESULTS / "exp04_walkforward.csv")
    # exp04's generator: its first WF_UNIVERSES draws are the universes; the
    # random supports it draws afterwards are read back from its csv
    rng = np.random.default_rng(cfg.WF_SEED)
    universes = [rng.choice(prices.columns, cfg.N_ASSETS, replace=False)
                 for _ in range(cfg.WF_UNIVERSES)]
    starts = list(range(cfg.T_IN, len(prices) - cfg.T_OUT + 1, cfg.T_OUT))
    # EG 5% critical value at T_IN; a separate stream generates the random-walk reference
    crit = eg_critical(cfg.T_IN)
    noise_rng = np.random.default_rng(cfg.GRAPH_SEED)
    best = wf[wf.basket == "best"].set_index(["universe", "step"])
    random_labels = [f"random_{j}" for j in range(1, cfg.WF_RANDOM + 1)]
    rows, share_real, share_noise, jac_random = [], [], [], []

    for u, cols in enumerate(universes, 1):
        X = prices[cols].values
        # Asset strings of exp04's baskets: one row per step, one column per basket ("best", "random_j")
        baskets = wf[wf.universe == u].pivot(index="step", columns="basket", values="assets")
        # One graph per step on the in-sample days, after checking the nu of exp04's best
        graphs = []
        for s, t in enumerate(starts, 1):
            b = best.loc[(u, s)]
            assert b.oos_start == str(prices.index[t].date()), (u, s, b.oos_start)
            S_in = X[t - cfg.T_IN:t]
            nu = nu_weights(fit_var1(S_in), covariance(S_in), [int(i) for i in b.assets.split()])[0]
            assert np.isclose(nu, b.nu, rtol=1e-9), f"universe {u} step {s} differs from exp04"
            graphs.append(window(S_in, crit))
            share_real.append(graphs[-1][2])

        # Consecutive steps: graph stability, basket overlap (best and each random slot)
        for s in range(1, len(starts)):
            sets0 = baskets.loc[s].str.split()
            sets1 = baskets.loc[s + 1].str.split()
            jr = [jaccard(sets0[c], sets1[c]) for c in random_labels]
            jac_random.extend(jr)
            pair = dict(universe=u, step=s, oos_start=best.loc[(u, s)].oos_start)
            rows.append(dict(source="real", **pair, **compare(graphs[s - 1], graphs[s]),
                             coint_share_prev=graphs[s - 1][2], coint_share_next=graphs[s][2],
                             jaccard_basket_best=jaccard(sets0["best"], sets1["best"]),
                             jaccard_basket_random=np.mean(jr)))
            # Noise reference: random walks, two windows shifted by T_OUT like two steps
            # (T_IN - T_OUT days in common); a fresh panel for every pair of consecutive steps
            Z = random_walks(cfg.T_IN + cfg.T_OUT, cfg.N_ASSETS, noise_rng)
            n0 = window(Z[:cfg.T_IN], crit)
            n1 = window(Z[cfg.T_OUT:cfg.T_OUT + cfg.T_IN], crit)
            share_noise += [n0[2], n1[2]]
            rows.append(dict(source="noise", **pair, **compare(n0, n1),
                             coint_share_prev=n0[2], coint_share_next=n1[2]))
        print(f"  universe {u}/{cfg.WF_UNIVERSES} done", flush=True)

    df = pd.DataFrame(rows)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp06_graph_stability.csv", index=False)

    # Median and IQR of every stability measure, real data vs noise
    real, noise = df[df.source == "real"], df[df.source == "noise"]
    measures = [f"{a}_{k}" for k in EDGE_TYPES for a in ("spearman", "jaccard")] + \
               [f"spearman_{f}" for f in FEATURES]
    table = pd.DataFrame({"real: median [25%, 75%]": [iqr_text(real[m]) for m in measures],
                          "n": [real[m].notna().sum() for m in measures],
                          "noise: median [25%, 75%]": [iqr_text(noise[m]) for m in measures],
                          "n ": [noise[m].notna().sum() for m in measures]},
                         index=measures)
    table.loc["coint_share (per window)"] = [iqr_text(share_real), len(share_real),
                                             iqr_text(share_noise), len(share_noise)]
    print(f"\nconsecutive steps: {len(real)} pairs real, {len(noise)} noise; "
          f"top edges = {int(round(TOP_SHARE * len(upper(np.zeros((cfg.N_ASSETS,) * 2)))))}")
    print(table.to_string())
    print(f"\nbasket Jaccard, step s vs s+1:  best {iqr_text(real.jaccard_basket_best)}   "
          f"random {iqr_text(jac_random)}")
    print(f"EG 5% critical value (T = {cfg.T_IN}): {crit:.4f}")

    # LaTeX macros: medians, real vs noise
    numbers = Numbers()
    for m in measures:
        numbers.set(f"graph_{m}_real", real[m].median(), 2)
        numbers.set(f"graph_{m}_noise", noise[m].median(), 2)
    (numbers
     .set("graph_jaccard_basket_best", real.jaccard_basket_best.median(), 2)
     .set("graph_jaccard_basket_random", np.median(jac_random), 2)
     .set("graph_coint_share_real", 100 * np.median(share_real), 1)
     .set("graph_coint_share_noise", 100 * np.median(share_noise), 1)
     .write())

    # Figure: Spearman (top), Jaccard of top edges and baskets (bottom left), EG share
    use_thesis_style()
    fig = plt.figure(figsize=(5.4, 5.0))
    gs = fig.add_gridspec(2, 4, hspace=0.55, wspace=0.9)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :3]), fig.add_subplot(gs[1, 3])

    # Paired boxplots per group: first series in accent, the reference in cloud
    def paired(ax, groups, labels):
        """Two boxes per group (pairs of series, NaN dropped), whiskers at the 5th-95th percentiles."""
        pos = np.arange(len(groups))
        for k, color in enumerate((ACCENT, CLOUD)):
            data = [np.asarray(g[k], float) for g in groups]
            bp = ax.boxplot([x[np.isfinite(x)] for x in data],
                            positions=pos + (k - 0.5) * 0.36, widths=0.3, whis=(5, 95),
                            patch_artist=True, showfliers=False)
            for box in bp["boxes"]:
                box.set(facecolor=color, edgecolor=MUTED, linewidth=0.6)
            for part in ("whiskers", "caps"):
                for line in bp[part]:
                    line.set(color=MUTED, linewidth=0.6)
            for line in bp["medians"]:
                line.set(color=INK, linewidth=1.0)
        ax.set_xticks(pos, labels)

    paired(ax_a, [(real[f"spearman_{k}"], noise[f"spearman_{k}"]) for k in EDGE_TYPES + FEATURES],
           ["corr", "pcorr", "coint", "volatility", "beta", "mean corr"])
    ax_a.axhline(0, color=INK, lw=0.5)
    ax_a.set_ylabel("Spearman, step $s$ vs $s+1$")
    ax_a.set_title("Edges (left) and node features (right)")
    paired(ax_b, [(real[f"jaccard_{k}"], noise[f"jaccard_{k}"]) for k in EDGE_TYPES]
           + [(real.jaccard_basket_best, jac_random)],
           ["corr", "pcorr", "coint", "basket\nbest vs random"])
    ax_b.set_ylabel(f"Jaccard, top {TOP_SHARE:.0%} edges")
    ax_b.set_title(r"Strongest edges; baskets by $\nu$")
    paired(ax_c, [(100 * np.asarray(share_real), 100 * np.asarray(share_noise))], [""])
    ax_c.set_ylabel("% pairs cointegrated at 5%")
    ax_c.set_title("Engle-Granger")
    fig.legend([Patch(facecolor=ACCENT, edgecolor=MUTED), Patch(facecolor=CLOUD, edgecolor=MUTED)],
               ["real data (baskets: best by in-sample $\\nu$)",
                "random walks, same window overlap (baskets: random supports)"],
               loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=1)
    print("\nfigure:", save_figure(fig, "graph_stability"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
