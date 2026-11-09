section("exp06")
md("""
## 2.3 The market as a graph

### exp06: is the graph stable from one window to the next?

**Question.** A surrogate can only learn what repeats. Does the structure of the market graph repeat across windows, and
is what repeats related to mean reversion?
**Design.** I used the universes and steps of exp04. At every step I built a graph on the [[TIn]] estimation days
(`src/graph.py`). Each node carries the stock's volatility, beta and mean correlation. Each edge carries the return
correlation, the partial correlation (from the Ledoit-Wolf precision matrix) and the Engle-Granger statistic on log prices,
which measures cointegration. I compared consecutive steps edge by edge and node by node. For the edges I used the
Spearman correlation over all pairs and the Jaccard index of the strongest [[mod:exp06_graph_stability.TOP_SHARE]] of
edges. The reference is a set of independent random walks with the same overlap between consecutive windows.
""")
code('''
show_code("exp06_graph_stability", ["graph.edges", "graph.eg_tstats", "compare"])
''')
code('''
g = csv("exp06_graph_stability")
meas = {"spearman_corr": "correlation: Spearman between steps", "jaccard_corr": "correlation: Jaccard, strongest edges",
        "spearman_pcorr": "partial correlation: Spearman", "jaccard_pcorr": "partial correlation: Jaccard",
        "spearman_coint": "cointegration: Spearman", "jaccard_coint": "cointegration: Jaccard",
        "coint_share_prev": "pairs cointegrated at 5% (share)", "spearman_vol": "node volatility: Spearman",
        "spearman_beta": "node beta: Spearman", "spearman_avg_corr": "node mean correlation: Spearman",
        "jaccard_basket_best": "minimum-nu baskets of consecutive steps: Jaccard", "jaccard_basket_random": "random supports: Jaccard"}
fmt = lambda s: f"{s.median():.2f} ({s.quantile(.25):.2f}-{s.quantile(.75):.2f})" if s.notna().any() else "-"
rows = [{"measure": lab, "data": fmt(g[g.source == "real"][c]), "random walks": fmt(g[g.source == "noise"][c]),
         "pairs of steps (data / noise)": f"{g[g.source == 'real'][c].notna().sum()} / {g[g.source == 'noise'][c].notna().sum()}"}
        for c, lab in meas.items()]
say("Median and quartiles over the pairs of consecutive steps.")
display(table(pd.DataFrame(rows)))
show_figure("graph_stability")
''')
points("""
- Correlations repeat from one window to the next: Spearman [[GraphSpearmanCorrReal]], against [[GraphSpearmanCorrNoise]] on
  noise.
- Node volatility and beta repeat even more: [[GraphSpearmanVolReal]] and [[GraphSpearmanBetaReal]].
- Cointegration does not: [[GraphSpearmanCointReal]], against [[GraphSpearmanCointNoise]] on noise.
- So the graph is stable in co-movement, not in mean reversion.
""")
md("""
**Comment.** Correlations are far more stable than the overlap between windows would explain. The Spearman correlation
between consecutive graphs is [[GraphSpearmanCorrReal]], against [[GraphSpearmanCorrNoise]] on noise. The Jaccard index of
the strongest edges is [[GraphJaccardCorrReal]], against [[GraphJaccardCorrNoise]]. Node features are even more stable:
volatility gives [[GraphSpearmanVolReal]] and beta [[GraphSpearmanBetaReal]]. On noise the same measures give
[[GraphSpearmanVolNoise]] and [[GraphSpearmanBetaNoise]]. Partial correlations are stable too, but less so
([[GraphSpearmanPcorrReal]] against [[GraphSpearmanPcorrNoise]]).

Cointegration, the edge closest to mean reversion, cannot be told apart from noise. Its Spearman is
[[GraphSpearmanCointReal]] against [[GraphSpearmanCointNoise]], and its Jaccard [[GraphJaccardCointReal]] against
[[GraphJaccardCointNoise]]. The share of pairs cointegrated at 5% is [[GraphCointShareReal]]%, against
[[GraphCointShareNoise]]% for random walks. The minimum-$\\nu$ baskets of consecutive steps overlap as much as random
supports do (Jaccard [[GraphJaccardBasketBest]] and [[GraphJaccardBasketRandom]]). So the graph keeps a stable structure of
co-movement from one window to the next, while the part related to mean reversion does not repeat.

One caveat: on noise the Ledoit-Wolf shrinkage is often total. The noise reference for partial correlation therefore
holds only on a subset of the pairs of steps (last column of the table).
""")

section("exp07")
md("""
### exp07: inside a sector

**Question.** A long-run relation between two stocks is more plausible inside a sector. In the Euro Stoxx sector sheets,
is pairwise cointegration above noise, and is it stable?
**Design.** Each sector sheet is a universe made of all its complete series, and the Euro Stoxx 50 is one more universe. I
used the steps of exp04 and built the graph of exp06 at every step. The reference is [[cfg:SECTOR_NOISE_PANELS]] panels of
independent random walks per sheet, each of the same size as the sheet. A second file lists, for every pair, the share of
windows in which it is cointegrated.
""")
code('''
show_code("exp07_sector_universes", ["walk"])
''')
code('''
s = csv("exp07_sector_universes")
names = {"SX6E_last": "utilities", "SX7E_last": "banks", "SX8E_last": "technology", "SXEE_last": "energy",
         "SXNE_last": "industrials", "SX5E_last": "Euro Stoxx 50"}
def every_window(g):
    """The share of cointegrated pairs of every window of a panel: each step's earlier window, plus the last later one."""
    g = g.sort_values("step")
    return np.append(g.coint_share_prev.values, g.coint_share_next.values[-1])


rows = []
for sh, lab in names.items():
    r, n = s[(s.sheet == sh) & (s.source == "real")], s[(s.sheet == sh) & (s.source == "noise")]
    noise_all = np.concatenate([every_window(gp) for _, gp in n.groupby("panel")])
    rows.append({"universe": lab, "stocks": int(r.n_assets.iloc[0]), "cointegrated, data (%)": 100 * np.median(every_window(r)),
                 "cointegrated, noise (%)": 100 * np.median(noise_all),
                 "coint Spearman between steps, data": r.spearman_coint.median(), "noise": n.spearman_coint.median(),
                 "corr Spearman between steps, data": r.spearman_corr.median(), "noise ": n.spearman_corr.median()})
display(table(pd.DataFrame(rows), {"cointegrated, data (%)": "{:.1f}", "cointegrated, noise (%)": "{:.1f}",
                                   "coint Spearman between steps, data": "{:.2f}", "noise": "{:.2f}",
                                   "corr Spearman between steps, data": "{:.2f}", "noise ": "{:.2f}"}))
tp = csv("exp07_top_pairs")
tp["sector"] = tp.sheet.map(names)
top = tp.sort_values("pct_windows", ascending=False).groupby("sheet").head(3)
display(table(top[["sector", "asset_a", "asset_b", "windows", "pct_windows", "noise_max_pct"]]
              .rename(columns={"pct_windows": "windows cointegrated (%)", "noise_max_pct": "max over noise pairs (%)"}),
              {"windows cointegrated (%)": "{:.0f}", "max over noise pairs (%)": "{:.0f}"},
              caption="The three pairs cointegrated most often in each universe"))
show_figure("sector_coint")
''')
points("""
- Banks and utilities have about twice as many cointegrated pairs as noise (banks [[SectorBanksCointShareReal]]%, noise
  [[SectorBanksCointShareNoise]]%).
- But which pairs are cointegrated changes every window, as in noise: Spearman [[SectorBanksSpearmanCointReal]] in banks,
  [[SectorBanksSpearmanCointNoise]] in noise.
- A few plausible pairs last longer. They are exceptions.
""")
md("""
**Comment.** Inside utilities and banks there are about twice as many cointegrated pairs as in noise. In utilities the
share is [[SectorUtilitiesCointShareReal]]% against [[SectorUtilitiesCointShareNoise]]%. In banks it is
[[SectorBanksCointShareReal]]% against [[SectorBanksCointShareNoise]]%. Technology and energy are a little above noise.
Industrials ([[SectorIndustrialsCointShareReal]]%) and the Euro Stoxx 50 ([[SectorEurostoxxCointShareReal]]%) are at the
level of noise.

But *which* pairs are cointegrated changes from one window to the next, as it does in noise. In banks the Spearman between
steps is [[SectorBanksSpearmanCointReal]] against [[SectorBanksSpearmanCointNoise]]. Technology is a partial exception
([[SectorTechnologySpearmanCointReal]] against [[SectorTechnologySpearmanCointNoise]]). A few economically plausible pairs
(second table) stay cointegrated more often than any pair of noise. They are exceptions; exp35-exp36 come back to pairs on a
much larger scale.
""")
