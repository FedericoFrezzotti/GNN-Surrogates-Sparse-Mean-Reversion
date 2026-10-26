section("exp41")
md("""
## 3.11 exp41: a network that learns the out-of-sample risk (a simplified Bongiorno, Manolakis and Mantegna; pilot, preregistered)

**Question.** Does a model trained on the realised out-of-sample variance give minimum-variance portfolios, full and sparse, with
a lower realised volatility than the best classical covariance estimator chosen on validation? The reference is Bongiorno,
Manolakis and Mantegna, arXiv 2507.01918, sections 3 and 4.
**Design.** The universe is the [[DataSeriesComplete]] survivors, with simple daily returns. I rebalance every
[[mod:exp41_covnet.HOLD]] trading days using only the returns up to the day before, and hold the portfolio over the next
[[mod:exp41_covnet.HOLD]] days. Validation runs [[mod:exp41_covnet.VAL@list]]. The test runs from [[mod:exp41_covnet.TEST_START]]
to the end of the file and stays untouched unless the stop is passed.
The network L follows the paper but is smaller. Each lag of the [[mod:exp41_covnet.T_IN]] input days has a learned map,
$\\tilde r = (\\alpha/\\beta) \\tanh(252 \\beta r)$. The network then takes the correlation of the transformed returns and its
eigenvectors. A BiGRU (hidden [[mod:exp41_covnet.OMEGA]]) runs over the ascending eigenvalues and outputs cleaned inverse
eigenvalues, and an MLP works on the volatilities. The precision matrix comes from the paper's eqs. (11)-(12). The loss is the
realised variance of its global minimum-variance portfolio over the next [[mod:exp41_covnet.HOLD]] days. I train with Adam on
[[mod:exp41_covnet.SEEDS]] seeds, keep checkpoints at [[mod:exp41_covnet.STEPS@list]] steps and choose among them on the validation
loss. The prediction is the mean of the seeds' precisions.
Each classical estimator has its hyperparameter chosen on validation. C0 is the sample covariance, C1 Ledoit-Wolf and C2 QIS
(Ledoit-Wolf 2022, a port of the MIT-licensed code of the authors' repository), each on windows of [[mod:exp41_covnet.WINDOWS@list]]
days. C3 is the Average Oracle, an eigenvalue profile by rank calibrated on the training period. C4 is QIS on EWMA-devolatilised
returns, with half-lives [[mod:exp41_covnet.EWMA_HALF_LIVES@list]] days. C5, inverse variance, is only descriptive.
There are four portfolios. P1, the primary one, is the long-only GMV on all assets, solved by an exact active-set QP that I
checked against cvxpy. P2 is the GMV without sign constraints. P3 and P4 are sparse, with $K$ = [[mod:exp41_covnet.KS@list]], and use
exp40's greedy on each estimator's covariance.
**Rules.** I set a stop on validation. If on P1 the network's volatility is not at least [[mod:exp41_covnet.STOP_GAIN@pct]]%
(relative) below the best classical chosen on validation, the run stops and the test is not touched. Otherwise R1 (on the test,
P1) and R2 (P3 and P4) would compare the realised volatilities with a paired block bootstrap.
""")
code('''
show_prereg("exp41", "Preregistered rules", "Predictions", "Amendment 1")
show_code("exp41_covnet", ["CovNet", "net_loss", "estimate", "gmv_long_only"])
show_code("exp41_qis", ["qis"], doc=False)
''')
code('''
v41 = csv("exp41_val")
NAMES41 = {"L": "L network", "C0": "C0 sample", "C1": "C1 Ledoit-Wolf", "C2": "C2 QIS", "C3": "C3 Average Oracle",
           "C4": "C4 QIS + EWMA", "C5": "C5 inverse variance"}
PORT41 = {"P1": "P1 long-only", "P2": "P2 unconstrained", "P3": "P3 K = 10", "P4": "P4 K = 20"}
main = v41[v41.portfolio.isin(PORT41)].dropna(subset=["vol"])
# each estimator's configuration chosen on validation: the lowest realised volatility, per portfolio (the network: its steps)
pick = main.loc[main.groupby(["est", "portfolio"]).vol.idxmin()]
vol = pick.pivot_table(index="est", columns="portfolio", values="vol").loc[list(NAMES41)] * 100
cfgs = pick.pivot_table(index="est", columns="portfolio", values="cfg", aggfunc="first").loc[list(NAMES41)].map(cfg_label)
t = pd.concat({"volatility (annualised %)": vol.rename(columns=PORT41), "configuration chosen": cfgs.rename(columns=PORT41)}, axis=1)
t.index = [NAMES41[k] for k in t.index]
display(table(t, {c: "{:.3f}" for c in t.columns if c[0].startswith("vol")}, index=True,
              caption="exp41, validation: realised volatility of each estimator at its configuration chosen on validation"))
best = {p: vol.loc[list(NAMES41)[1:6], p].idxmin() for p in PORT41}
gain = {p: 100 * (vol.loc["L", p] / vol.loc[best[p], p] - 1) for p in PORT41}
display(table(pd.DataFrame([{"portfolio": PORT41[p], "best classical": NAMES41[best[p]], "its volatility": vol.loc[best[p], p],
                             "network": vol.loc["L", p], "network vs best classical (%)": gain[p]} for p in PORT41]),
              {"its volatility": "{:.3f}", "network": "{:.3f}", "network vs best classical (%)": "{:+.2f}"},
              caption=f"The stop (P1): the network had to be at least {100 * module('exp41_covnet').STOP_GAIN:g}% below; outcome: "
                      "the network is above the best classical, so the run stops"))
seeds = v41[v41.portfolio.str.contains("_seed")].assign(vol=lambda x: 100 * x.vol)
seeds = seeds.assign(portfolio=[f"{PORT41[q.split('_')[0]]}, seed {int(q.split('seed')[1]) + 1}" for q in seeds.portfolio])
display(table(seeds[["portfolio", "vol"]].rename(columns={"vol": "volatility (%)"}), {"volatility (%)": "{:.3f}"},
              caption="Dispersion of the seeds: each seed's network alone, validation"))
tv = pick[pick.portfolio == "P1"].set_index("est").loc[list(NAMES41)][["cfg", "turnover", "vol_net", "sharpe"]]
tv.index = [NAMES41[k] for k in tv.index]
tv["vol_net"] = 100 * tv.vol_net
tv["cfg"] = tv.cfg.map(cfg_label)
tv.columns = ["configuration", "turnover per rebalancing", "volatility net of 5 bp per side (%)", "Sharpe"]
display(table(tv, {"turnover per rebalancing": "{:.3f}", "volatility net of 5 bp per side (%)": "{:.3f}", "Sharpe": "{:.2f}"}, index=True,
              caption="P1 on validation: turnover per rebalancing, volatility net of 5 bp per side (%), Sharpe (descriptive)"))
show_figure("covnet_profiles")
print([l.strip() for l in (cfg.RESULTS / "exp41_report_log.txt").read_text(encoding="utf-8").splitlines() if "lag weights" in l][0])
print()
for f in ("exp41_repro_md5_first.txt", "exp41_repro_md5.txt"):
    print(f"results/{f}:")
    print((cfg.RESULTS / f).read_text(encoding="utf-8"))
''')
md("""
**Comment.** The run stops in validation. On P1 the network has a realised volatility of
[[csv:exp41_val|est=L,cfg=steps4000,portfolio=P1|vol@pct@r3]]% against [[csv:exp41_val|est=C1,cfg=W250,portfolio=P1|vol@pct@r3]]%
for Ledoit-Wolf, the best classical chosen on validation. The relative gain is [[CovnetStopGain]]% (the network is above), and the
rule required at least [[mod:exp41_covnet.STOP_GAIN@pct]]%. So, as preregistered, there is no final training and no test, and R1
and R2 are not evaluated.
The network is also behind the best classical on the other portfolios. Without sign constraints (P2) it has
[[CovnetValFreeNetVol]]% against [[CovnetValFreeQisVol]]% for QIS. On the sparse P3 it has [[CovnetValKtenNetVol]]% against
[[CovnetValKtenLwVol]]% for Ledoit-Wolf. On P4 it has [[CovnetValKtwentyNetVol]]% against [[CovnetValKtwentyLwVol]]%. The
validation loss chose [[CovnetSteps]] steps. Taken one by one, the seeds give close volatilities (table above).
**What the network learned** (figure). The lag weights barely moved from their initialisation. A power-law fit gives an exponent
of [[CovnetLagExponent]] ($R^2$ [[CovnetLagRsq]]). So the network weighs its [[mod:exp41_covnet.T_IN]] days almost uniformly and
behaves like a long-window estimator. On these years the classical estimators instead did best on P1 with their shortest window
(table above). The network's eigenvalue profile looks sensible to me. The small eigenvalues are raised close to the Average
Oracle's floor, well above QIS and the sample, and the market eigenvalue is shrunk. On P1 the network trades less than every
candidate classical estimator, C0 to C4 (turnover table).
**Double run and amendment 1.** In the first double run the network came out identical, but not every classical portfolio did.
There were two causes. MKL's results depended on the memory alignment of the arrays. And with a window shorter than the number of
assets, the Average Oracle depended on the arbitrary basis of the null eigenvalues. Amendment 1, which I committed before
computing the validation again, fixed both: MKL_CBWR=AUTO, and a constant profile on the null ranks. After that, every classical
portfolio was identical, and the retrained network's weights differed by [[CovnetReproNetDiff]]. The amendment could not reverse
the stop.
**Predictions.** Three of my predictions can be judged on validation. The stop is passed: [[CovnetPredictionOne]]. The best
classical on P1 is C3 or C4: [[CovnetPredictionFour]]. The network's turnover is at least twice the best classical's:
[[CovnetPredictionFive]]. The two on R1 and R2 are not evaluated.
**Limits.** The universe is survivors only, the prices are without dividends, and market holidays are kept as zero-return days
(section 4). The model is also much smaller than the paper's and trained much less. The differences are in the window, the
recurrent layer, the steps, the seeds and the yearly retraining, listed in the preregistration printed above. This result shows
that my version does not beat Ledoit-Wolf. It does not tell whether the paper's network would.
""")
