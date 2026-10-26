section("exp06")
md("""
## 2.3 The market as a graph

### exp06: is the graph stable from one window to the next?

**Question.** A surrogate can learn only what repeats. Does the structure of the market graph repeat across windows, and
is what repeats related to mean reversion?
**Design.** The universes and steps of exp04. At every step a graph on the [[TIn]] estimation days (`src/graph.py`): nodes
with volatility, beta and mean correlation; edges with return correlation, partial correlation (Ledoit-Wolf precision)
and the Engle-Granger statistic on log prices (cointegration). Consecutive steps are compared edge by edge (Spearman over
all pairs, Jaccard of the strongest [[mod:exp06_graph_stability.TOP_SHARE]] of edges) and node by node. Reference:
independent random walks with the same overlap between consecutive windows.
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
md("""
**Comment.** Correlations are stable well beyond what the overlap explains: Spearman between consecutive graphs
[[GraphSpearmanCorrReal]] against [[GraphSpearmanCorrNoise]] on noise, Jaccard of the strongest edges [[GraphJaccardCorrReal]]
against [[GraphJaccardCorrNoise]]. Node features even more: volatility [[GraphSpearmanVolReal]] and beta
[[GraphSpearmanBetaReal]] (noise [[GraphSpearmanVolNoise]] and [[GraphSpearmanBetaNoise]]). Partial correlations are stable but
less ([[GraphSpearmanPcorrReal]] against [[GraphSpearmanPcorrNoise]]). Cointegration, the edge closest to mean reversion, is
not distinguishable from noise: Spearman [[GraphSpearmanCointReal]] against [[GraphSpearmanCointNoise]], Jaccard
[[GraphJaccardCointReal]] against [[GraphJaccardCointNoise]], and [[GraphCointShareReal]]% of the pairs cointegrated at 5%
against [[GraphCointShareNoise]]% for random walks. The minimum-$\\nu$ baskets of consecutive steps overlap like random
supports (Jaccard [[GraphJaccardBasketBest]] and [[GraphJaccardBasketRandom]]). The graph carries a stable structure of
co-movement, not of mean reversion. Caveat: on noise the Ledoit-Wolf shrinkage is often total, so the noise reference for
partial correlation holds on a subset of the pairs of steps (last column).
""")

section("exp07")
md("""
### exp07: inside a sector

**Question.** A long-run relation between two stocks is more plausible inside a sector. Is pairwise cointegration above
noise, and stable, in the Euro Stoxx sector sheets?
**Design.** Each sector sheet is a universe (all its complete series), plus the Euro Stoxx 50; the steps of exp04; the graph
of exp06 at every step. Reference: [[cfg:SECTOR_NOISE_PANELS]] panels of independent random walks per sheet, same size. A
second file lists, for every pair, the share of windows in which it is cointegrated.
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
md("""
**Comment.** Inside utilities and banks the cointegrated pairs are about twice those of noise
([[SectorUtilitiesCointShareReal]]% and [[SectorBanksCointShareReal]]% against [[SectorUtilitiesCointShareNoise]]% and
[[SectorBanksCointShareNoise]]%); technology and energy are a little above; industrials and the Euro Stoxx 50 are at the
level of noise ([[SectorIndustrialsCointShareReal]]% and [[SectorEurostoxxCointShareReal]]%). But *which* pairs are
cointegrated changes from one window to the next as in noise (banks: Spearman [[SectorBanksSpearmanCointReal]] against
[[SectorBanksSpearmanCointNoise]]), with a partial exception in technology ([[SectorTechnologySpearmanCointReal]] against
[[SectorTechnologySpearmanCointNoise]]). A few economically plausible pairs (second table) stay cointegrated more often than
any pair of noise; they are exceptions, and exp35-exp36 return to pairs on a much larger scale.
""")
