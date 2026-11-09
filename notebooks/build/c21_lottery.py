section("exp02")
md("""
## 2.2 The lottery effect and the simulator

### exp02: the criterion on pure noise

**Question.** How low is the minimum of $\\nu$ when there is nothing to find?
**Design.** I simulate [[NoiseReps]] replicas of [[NAssets]] independent random walks over [[TIn]] days, with daily
volatility [[cfg:SIM_VOL]]. As in exp01 I enumerate every support, and I record the minimum and the median of $\\nu$ over
the supports.
""")
code('''
show_code("exp02_pure_noise", ["simulate.random_walks", "diagnostics.expected_best_by_chance", "diagnostics.half_life"])
''')
code('''
n = csv("exp02_pure_noise")
p = csv("exp01_premise")
rows = [{"data": "independent random walks (exp02)", "cases": len(n), "median best nu": n.nu_best.median(),
         "median best half-life (days)": n.half_life_best.median(), "median nu of all supports": n.nu_median.median()},
        {"data": "S&P 500 windows (exp01)", "cases": len(p), "median best nu": p.nu_best.median(),
         "median best half-life (days)": p.half_life_best.median(), "median nu of all supports": np.nan}]
display(table(pd.DataFrame(rows), {"median best nu": "{:.3f}", "median best half-life (days)": "{:.2f}",
                                   "median nu of all supports": "{:.3f}"}))
''')
points("""
- On pure noise the best of [[PremiseSubsets]] supports still has $\\nu$ = [[NoiseNuBest]], an apparent half-life of
  [[NoiseHalfLife]] days.
- Nothing reverts there: it is pure selection luck.
- On real stocks the best $\\nu$ is only slightly lower.
""")
md("""
**Comment.** On pure noise the best of the [[PremiseSubsets]] supports has $\\nu$ = [[NoiseNuBest]], an apparent half-life
of [[NoiseHalfLife]] days, although no basket reverts. The median support has [[NoiseNuMedian]]. On stocks the best basket
is only slightly lower (second row). This is the optimiser's curse. The best of $n$ noisy estimates sits about
$\\sqrt{2 \\ln n}$ = [[NoiseBestByChance]] standard deviations from their mean. The supports share assets, so I take this
number only as an order of magnitude. exp27 turns the comparison into a test.
""")

section("exp05")
md("""
### exp05: a planted basket in the simulator

**Question.** If a truly mean-reverting basket is there, does the minimum of $\\nu$ find it?
**Design.** I simulate [[NAssets]] log prices, and [[Cardinality]] of them hide one basket whose value is an AR(1) with a
known half-life. Every other direction is a random walk (`src/simulate.py`). There are [[PlantedReps]] replicas for each
half-life of [[cfg:PLANTED_HALF_LIVES@list]] days. I estimate on [[TIn]] days and enumerate every support. Then I record the rank
of the planted support, and its out-of-sample persistence against that of the chosen one.
""")
code('''
show_code("exp05_planted", ["simulate.planted_universe", "threshold"])
''')
code('''
d = csv("exp05_planted")
t = d.groupby("half_life").agg(true_phi2=("phi2_true", "first"), found=("found", "mean"), median_rank=("planted_rank", "median"),
                               nu_planted=("nu_planted", "median"), nu_best_other=("nu_min_others", "median"),
                               oos_phi2_chosen=("oos_phi2_best", "median"), oos_phi2_planted=("oos_phi2_planted", "median")).reset_index()
t["found"] *= 100
t.columns = ["half-life (days)", "true phi2", "planted found (%)", "median rank of the planted", "nu of the planted (in)",
             "best nu of the others (in)", "phi2 out, chosen", "phi2 out, planted"]
display(table(t, {"half-life (days)": "{:g}", "true phi2": "{:.3f}", "planted found (%)": "{:.0f}", "median rank of the planted": "{:,.0f}",
                  "nu of the planted (in)": "{:.3f}", "best nu of the others (in)": "{:.3f}", "phi2 out, chosen": "{:.3f}",
                  "phi2 out, planted": "{:.3f}"}))
show_figure("planted_recovery")
''')
points("""
- A planted basket with a half-life of [[cfg:PLANTED_HALF_LIVES@item:1]] day is found in [[PlantedRecoveryOne]]% of the replicas.
- At [[cfg:PLANTED_HALF_LIVES@item:3]] days: [[PlantedRecoveryTwo]]%. At [[cfg:PLANTED_HALF_LIVES@item:5]] days:
  [[PlantedRecoveryFive]]%.
- Recovery drops below half at a half-life of [[PlantedHalfLifeThreshold]] days.
- So $\\nu$ finds only very fast baskets.
""")
md("""
**Comment.** The criterion finds the planted basket in [[PlantedRecoveryOne]]% of the replicas when it reverts in one
day, and in [[PlantedRecoveryTwo]]% at two days. The share falls to [[PlantedRecoveryFive]]% at five days and
[[PlantedRecoveryTen]]% at ten. Recovery drops below one half at a half-life of [[PlantedHalfLifeThreshold]] days. At the
half-lives typical of statistical arbitrage the true basket is ranked like any other support. Yet out of sample it would
have reverted faster than the one chosen (last two columns). The threshold comes from two quantities. The planted $\\nu$ is
biased upward, because it is an in-sample $R^2$ with $N$ regressors. And it must beat the best of the other supports, which
is as low as on pure noise.
""")

section("exp13")
md("""
### exp13: robustness of the simulator results

**Question.** Four checks on exp05 and exp11, run as independent parts.
**Design.** E calibrates the split-half reliability test of exp11 on simulated AR(1) baskets with known, heterogeneous
half-lives. B measures the same split-half stability on the [[cfg:DATASET_TOP]] best supports by $\\nu$ instead of random
ones. A runs the planted grid of exp05 over universe size $N$, estimation window and half-life. D repeats exp03 with
execution at the signal's close.
""")
code('''
show_code("exp13_robustness", ["part_e", "part_b"])
''')
code('''
c = csv("exp13_reliability_calibration")
cal = c.pivot_table(index=["hl_lo", "hl_hi"], columns="horizon", values="phi2").reset_index()
cal.insert(0, "true half-lives (days)", cal.hl_lo.astype(int).astype(str) + "-" + cal.hl_hi.astype(int).astype(str))
cal = cal.drop(columns=["hl_lo", "hl_hi"])
cal.columns = [str(x) if not isinstance(x, str) else x for x in cal.columns]
display(table(cal, {k: "{:+.2f}" for k in cal.columns[1:]},
              caption="E. Split-half Spearman of phi2 on simulated AR(1) baskets, by horizon H (days)"))

b = csv("exp13_top_reliability")
top = (b.assign(family=b.family.map({"spx": "S&P 500", "sector": "sectors"}))
       .rename(columns={"r_phi2": "phi2", "r_vr10": "VR(10)", "horizon": "H (days)"})
       .groupby(["family", "H (days)"])[["phi2", "VR(10)"]].median().unstack("H (days)"))
display(table(top, "{:+.3f}", index=True, caption=f"B. Split-half Spearman on the {cfg.DATASET_TOP} best supports by nu (median over the queries)"))

g = csv("exp13_planted_grid")
grid = (g.rename(columns={"T_in": "estimation window", "half_life": "half-life"})
        .groupby(["N", "estimation window", "half-life"]).found.mean().unstack("half-life") * 100)
display(table(grid, "{:.0f}", index=True, caption="A. Planted support found (%) by N, estimation window and half-life (days)"))
show_figure("planted_grid")

dd = csv("exp13_delay0")                     # returns already in % of the capital per window (medians, as exp03)
display(table(dd[["delay", "windows", "net_top", "net_random", "gross_top", "gross_random", "top_beats_random", "wilcoxon_p"]]
              .rename(columns={"delay": "delay (days)", "net_top": "net, best by nu (%)", "net_random": "net, random (%)",
                               "gross_top": "gross, best by nu (%)", "gross_random": "gross, random (%)",
                               "top_beats_random": "share best > random", "wilcoxon_p": "p Wilcoxon"}),
              {"net, best by nu (%)": "{:+.3f}", "net, random (%)": "{:+.3f}", "gross, best by nu (%)": "{:+.3f}",
               "gross, random (%)": "{:+.3f}", "share best > random": "{:.2f}", "p Wilcoxon": "{:.3f}"},
              caption="D. exp03 with execution delay 0 and 1: medians over the windows, % of the capital per window"))
''')
points("""
- E: the split-half test works. With fast, mixed half-lives the halves correlate at
  [[csv:exp13_reliability_calibration|horizon=125,hl_lo=1,hl_hi=3|phi2@r2]] at the shortest horizon.
- With near-equal slow half-lives they correlate at only
  [[csv:exp13_reliability_calibration|horizon=125,hl_lo=15,hl_hi=20|phi2@r2]]. The real data look like this case.
- B: the best supports by $\\nu$ are as unstable as random ones.
- A: in the simulator, longer estimation windows find slower baskets.
- D: executing at the signal's close changes nothing. Best baskets [[csv:exp13_delay0|delay=0|net_top@r3]]%, random
  [[csv:exp13_delay0|delay=0|net_random@r3]]% (p = [[csv:exp13_delay0|delay=0|wilcoxon_p@r3]]).
""")
md("""
**Comment.** E shows that the split-half test has power. With heterogeneous half-lives in the range of statistical
arbitrage, it would see a clear correlation between the halves, growing with the horizon. Near-equal slow half-lives give
almost none, and the data of exp11 behave like this last case. In B, the best supports by $\\nu$ are as unstable as random
ones, and they are where a selection would look. In A the recovery threshold moves with $N/T$. In the simulator, where the
planted basket lasts the whole window, longer estimation windows recover slower baskets; exp15 checks this on real data.
In D, executing at the signal's close does not change the comparison of exp03.
""")
