section("exp41")
md("""
## 3.11 exp41: a network that learns the out-of-sample risk (a simplified Bongiorno, Manolakis and Mantegna; pilot, preregistered)

**Question.** Does a model trained on the realised out-of-sample variance give minimum-variance portfolios, full and sparse, with
a lower realised volatility than the best classical covariance estimator chosen on validation? Reference: Bongiorno, Manolakis
and Mantegna, arXiv 2507.01918, sections 3 and 4.
**Design.** The [[DataSeriesComplete]] survivors, simple daily returns; a rebalancing every [[mod:exp41_covnet.HOLD]] trading days
with only the returns up to the day before, the portfolio held over the next [[mod:exp41_covnet.HOLD]] days. Validation from
[[mod:exp41_covnet.VAL]], test from [[mod:exp41_covnet.TEST_START]] to the end of the file, untouched unless the stop is passed.
The network L, as in the paper but smaller: a learned map of each lag of the [[mod:exp41_covnet.T_IN]] input days,
$\\tilde r = (\\alpha/\\beta) \\tanh(252 \\beta r)$; the correlation of the transformed returns and its eigenvectors; a BiGRU
(hidden [[mod:exp41_covnet.OMEGA]]) over the ascending eigenvalues that outputs cleaned inverse eigenvalues; an MLP on the
volatilities; the precision matrix by the paper's eqs. (11)-(12); loss = the realised variance of its global minimum-variance
portfolio over the next [[mod:exp41_covnet.HOLD]] days. Adam, [[mod:exp41_covnet.SEEDS]] seeds, checkpoints at
[[mod:exp41_covnet.STEPS]] steps chosen on the validation loss; the prediction is the mean of the seeds' precisions. Classical
estimators, each with its hyperparameter chosen on validation: C0 the sample covariance, C1 Ledoit-Wolf, C2 QIS (Ledoit-Wolf 2022,
a port of the MIT-licensed code of the authors' repository), each on windows of [[mod:exp41_covnet.WINDOWS]] days; C3 the Average
Oracle (an eigenvalue profile by rank, calibrated on the training period); C4 QIS on EWMA-devolatilised returns, half-lives
[[mod:exp41_covnet.EWMA_HALF_LIVES]]; C5 inverse variance (descriptive). Portfolios: P1 long-only GMV on all assets (primary,
an exact active-set QP checked against cvxpy), P2 GMV without sign constraints, P3 and P4 sparse with $K$ in
[[mod:exp41_covnet.KS]] (exp40's greedy on each estimator's covariance).
**Rules.** Stop on validation: if on P1 the network's volatility is not at least [[mod:exp41_covnet.STOP_GAIN@pct]]% (relative) below the
best classical chosen on validation, stop, and the test is not touched. R1 (on the test, P1) and R2 (P3 and P4) would compare the
realised volatilities with a paired block bootstrap.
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
[[csv:exp41_val|est=L,cfg=steps4000,portfolio=P1|vol@pct@r3]]% against [[csv:exp41_val|est=C1,cfg=W250,portfolio=P1|vol@pct@r3]]% for Ledoit-Wolf, the best classical chosen on validation: a relative gain of [[CovnetStopGain]]% (the network is above), where the rule required a gain of at least
[[mod:exp41_covnet.STOP_GAIN@pct]]%. So, as preregistered,
there is no final training and no test, and R1 and R2 are not evaluated. The network is also behind the best classical on the other
portfolios: unconstrained (P2) [[CovnetValFreeNetVol]]% against [[CovnetValFreeQisVol]]% for QIS, the sparse P3
[[CovnetValKtenNetVol]]% and P4 [[CovnetValKtwentyNetVol]]% against [[CovnetValKtenLwVol]]% and [[CovnetValKtwentyLwVol]]% for
Ledoit-Wolf. The number of steps chosen
on the validation loss is [[CovnetSteps]]; the seeds, each alone, lie close together (table above).
**What the network learned** (figure). The lag weights barely moved from their initialisation: a power-law fit gives an exponent
of [[CovnetLagExponent]] ($R^2$ [[CovnetLagRsq]]), so the network weighs its [[mod:exp41_covnet.T_IN]] days almost uniformly and
behaves like a long-window estimator, while on these years the classical estimators did best on P1 with their shortest window
(table above). Its eigenvalue profile is sensible: the small eigenvalues are raised close to the Average Oracle's floor, well above
QIS and the sample, and the market eigenvalue is shrunk. On P1 it trades less than every candidate classical estimator, C0 to C4 (turnover table).
**Double run and amendment 1.** The first double run gave the network identical but not every classical portfolio: MKL's results
depended on the memory alignment of the arrays, and with a window shorter than the number of assets the Average Oracle depended on
the arbitrary basis of the null eigenvalues. Amendment 1, committed before the validation was computed again, fixed both
(MKL_CBWR=AUTO; a constant profile on the null ranks); then every classical portfolio was identical and
the retrained network's weights differed by [[CovnetReproNetDiff]]. The stop could not be reversed by the amendment.
**Predictions.** The stop is passed: [[CovnetPredictionOne]]; the best classical on P1 is C3 or C4: [[CovnetPredictionFour]]; the
network's turnover at least twice the best classical's: [[CovnetPredictionFive]]; R1 and R2 not evaluated.
**Limits.** Survivors only, prices without dividends, market holidays kept as zero-return days (section 4), and a model much smaller
and more briefly trained than the paper's (window, recurrent layer, steps, seeds and the yearly retraining: the list is in the
preregistration printed above). The result says that this version does not beat Ledoit-Wolf, not that the paper's network does not.
""")
