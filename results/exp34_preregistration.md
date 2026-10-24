# exp34 - Cost-aware CNN+Transformer, one verification on 2017-2025: preregistration

Written 2026-10-24 09:55 (Europe/Rome), before any data after 2016-12-31 is loaded for this experiment. Committed
alone. A new experiment, decided after exp33's condition R2 failed (CNN+Transformer with one more day of delay:
gross Sharpe 0.84 < 1.0 on 2010-2016); it is not stage 2 of exp33. 10 configurations are evaluated on the test period
(listed below). From this commit the design does not change; if something cannot be done as written, the run stops
and the question goes back to the author.

## The test years are new to this line, not to the thesis

2017-01-03 to 2025-11-20 has never been used by the exp33 pipeline (residuals, inputs and networks of the replication
of Guijarro-Ordonez, Pelger and Zanotti). The same S&P 500 panel up to 2025 was used in part one of the thesis
(exp01-exp31, walk-forward up to 2025) and in exp32 (OU s-score, residual reversal and a LightGBM ranker on factor
residuals, 2009-2025, all negative after 5 bp of costs). The authors know those results. The verification is
therefore single for this model, not blind with respect to the data.

## Step 0: how the papers put costs in the objective

| Item | Guijarro-Ordonez, Pelger, Zanotti, arXiv:2106.04028v2 | Epstein, Wang, Choi, Pelger, "Attention Factors for Statistical Arbitrage", arXiv:2510.11616v1 (ICAIF '25) | exp34 |
|---|---|---|---|
| Cost function | cost(w^R_{t-1}, w^R_{t-2}) = 0.0005 ||w^R_{t-1} - w^R_{t-2}||_1 + 0.0001 ||min(w^R_{t-1}, 0)||_1 (III.J, p. 34-35, unnumbered display) | cost(w_t, w_{t-1}) = 0.0005 ||w_t - w_{t-1}||_1 + 0.0001 ||max(-w_t, 0)||_1, "as in [GPZ]" (3.3, p. 4) | GPZ's form with 0.0002 per unit of turnover (2 bp per side) instead of 0.0005, plus the paper's 0.0001 on the short side of the stock weights, every day |
| Where | Subtracted from the daily portfolio return; the net returns enter the Sharpe objective, in training and evaluation (III.J, p. 35) | Net return R_t - cost; objective = net Sharpe + lambda_Var x explained variance (3.3, p. 4) | Net returns in the Sharpe objective of exp33 (no explained-variance term: the PCA factors are fixed, as in exp33) |
| Turnover space | Stock weights w^R, normalised ||w^R||_1 = 1 | Stock weights, ||w||_1 = 1 | Stock weights w^R, as in exp33 |
| Previous allocation | Added as an input of the allocation function; in training taken from the previous epoch's outputs (an approximation that keeps training parallel); evaluation exact and sequential (App. B.D, p. 56-57) | Not stated | Not added: same architecture as exp33 by design. The turnover inside each training batch is exact: each batch is computed with one extra day before it, so every day of the batch has its previous weights |
| Their result for PCA, K = 5 | SR 0.81, mu 4.5%, sigma 5.6% net of costs, CNN+Transformer, 2002-2016 (Table A.X, p. 66) | Two-step PCA + LongConv: SR 2.41 gross, 1.30 net; PCA + OU threshold: 0.99 gross, -3.44 net (Table 2, p. 6; 1998-2021) | - |

## Data and period

- The same 345 complete series, exp32's trading panel (holidays dropped), now up to 2025-11-20 (5,256 trading days).
  Excess returns over DGS1MO of the previous day / 100 / 252 as in exp33, carried forward over missing days and, if
  the file ends before 2025-11-20, after its last observation.
- Residuals, inputs, windows and refit schedule exactly as exp33 (refits every 125 days from day 1,283 = 2010-02-08).
  The models used in the test are the refits from day 2,908 (the one that covers 2017-01-03) to the end: 19 per seed.
- Choices on 2010-02-09 .. 2016-12-30 (exp33's test period, 1,737 days) only. Test period: decisions and returns from
  the first trading day of 2017 (day 3,021) to 2025-11-20 (day 5,255): 2,235 days, the same days for both timings
  (timing (a): weights decided at t-1 on the return of t; timing (b): the same weights on the return of t+1; the
  turnover of each day uses the weights of the day before, so the first test day pays the trade from late-2016
  holdings).

## Configurations (10 = 5 strategies x 2 timings)

1. CNN+Transformer with costs (primary): exp33's code, inputs, architecture, hyperparameters and seeds (net_seed of
   exp33, the same initialisation as configuration 2), objective = annualised Sharpe of the net daily returns
   r_t - 0.0002 ||w^R_t - w^R_{t-1}||_1 - 0.0001 ||min(w^R_t, 0)||_1.
2. CNN+Transformer without costs: exp33 unchanged, extended to 2025 (its first test refit, day 2,908, is exp33's last
   one and must give back exp33's returns on 2016-07-22 .. 2016-12-30).
3. Residual reversal over 20 days, 4. residual reversal over 5 days, 5. OU+Threshold, each as in exp33/exp33b
   (34 + 34 positions for the reversals, stock weights Phi' w / ||Phi' w||_1), with a no-trade band: the stock
   weights are recomputed only every k days (rebalance days T0 - 1 + m k, held constant in between, so the turnover is
   zero on the other days), k in {1, 2, 5, 10, 20}. k is chosen per rule on 2010-02-09 .. 2016-12-30 as the one with the
   highest net Sharpe at 2 bp, timing (a) (ties: the smaller k), then frozen for the test and for timing (b).
Networks: 3 seeds each, results per seed and their mean (the mean of the per-seed Sharpe ratios is the statistic of
the rule).

## Costs in the evaluation

Net return = gross - c x turnover, turnover = ||w^R_t - w^R_{t-1}||_1 in the stock space, c in bp per side. The rule
uses c = 2 bp. Cost curve at 0, 0.5, 1, 2 and 5 bp, exact for every configuration (daily stock weights or turnover
saved). Also reported, outside the rule: the net at 2 bp including the paper's short cost (1 bp a day on
||min(w^R, 0)||_1).

## Rule (2017-2025, timing (a), 2 bp per side)

Success if the net Sharpe of the CNN+Transformer with costs is >= 0.5 AND exceeds by at least 0.3 the best rule with a
band, the best being the highest net Sharpe at 2 bp among the three banded rules on the test period (the strictest
comparison; it changes no choice of the model). Also reported: Ledoit-Wolf HAC test (exp32's) between the CNN with
costs (each seed and the mean of their daily returns) and that rule, net at 2 bp; the cost curves; timing (b); Sharpe
per year; turnover; break-even in bp per side.

## Predictions (the author's, as written)

- CNN without costs, timing (a): gross Sharpe 2017-2025 between 1.0 and 2.5.
- CNN with costs: turnover 0.2-0.5 a day, gross lower by 30-60% (mean gross return, against the CNN without costs),
  net at 2 bp between 0 and 0.6.
- Best rule with a band: net at 2 bp between -0.2 and 0.3.
- P(success) about 20-25%.

## Checks and execution

- exp33's self_test, plus: on synthetic data, training with costs lowers the turnover relative to training without
  costs.
- --trial: one 2010-2016 refit with costs (and the same without), for the times and to see that the turnover falls;
  no data after 2016 in the trial.
- If a full run exceeds 8 hours, stop and ask the author before launching it.
- Reproducibility: exp33 gave two identical full runs with the same code; here the first 2 test refits of one seed of
  the CNN with costs are repeated and compared, plus the check of configuration 2 against exp33 above.
- Outputs: experiments/exp34_cost_aware.py, results/exp34_*.csv and the daily weights and turnover
  (results/, not committed), LaTeX macros with the prefix Cost (letters only), one commit.

## Amendment 1 (2026-10-24 10:50, before any result after 2016 was seen)

What changes. Configuration 1, the CNN+Transformer with costs, gets the previous allocation as one more input of the
allocation function, as in Guijarro-Ordonez, Pelger and Zanotti, App. B.D (p. 56-57): "we found it useful to include
the last allocation as an additional input to the allocation function w, as the inclusion of the cost term makes the
objective function depend on it". In detail:
- Where: the final linear layer of the network (our allocation function) reads the 8 outputs of the transformer at the
  last position and the residual's previous allocation a_{n,t-1} = w^eps_{n,t-1} / ||Phi'_{t-1} w^eps_{t-1}||_1, the
  residual weight on the scale of the traded portfolio (comparable across epochs and refits; the paper does not say on
  which scale). Everything before that layer is exp33's network, with exp33's initialisation.
- Recursive policy, trained as in the paper: in each epoch the previous allocations are those of the previous epoch,
  pre-computed and detached, so no gradient flows through time (zero in the first epoch, which the paper does not
  specify); the turnover in the objective is that of the current outputs. This is the paper's own approximation, which
  keeps the training parallel, so the time stays about that of exp33 and the smoothing alternative is not needed.
- Evaluation exact and sequential (App. B.D): the input of day t is the allocation the model gave on day t-1. On the
  first day of a refit the input is the allocation actually held the day before (from the previous refit); for the
  first test refit (day 2,908) the last allocation of its own training.
- The objective's cost is unchanged: 2 bp per side on ||w^R_t - w^R_{t-1}||_1 plus 1 bp a day on ||min(w^R_t, 0)||_1.

Why. A deviation flagged in the first version (exp33's architecture kept by the author's indication, which the author
now considers wrong): without the previous weights the network can only make its signal smoother, not learn to hold
a position. The trial on the first 2010 refit agreed: out-of-sample turnover from 1.06 to 0.69-0.87 a day, gross almost
unchanged.

The interrupted run. The full run of the first version was launched on 2026-10-24 and stopped on the author's
instruction about half an hour later. Its output was not read: it had written no file in results/ (only this
preregistration exists there) and had not changed numbers.json; its log was deleted unread; no process was left running.

Unchanged: 10 configurations (1 is now the version with the previous allocation, 2 the CNN without costs as before,
3-5 the banded rules), the rule, the predictions, the cost curves, the saved daily weights and turnover.
New check in self_test: on synthetic data with costs, the version with the previous allocation trades less than the
version without it. Then the trial on data up to 2016 (turnover and net at 2 bp of the first refit), and the full run
if it stays under 10 hours.

## Amendment 2 (2026-10-24 11:55, before any result after 2016 was seen)

The check of Amendment 1 failed. On synthetic data with costs, the version with the previous allocation did not trade
less than the version without it:
- turnover at 20 bp in the check: 0.636 without the previous allocation, 0.648 with it (paper's epoch-lag training and
  exact sequential training alike);
- at 100 bp: 0.430 against 0.432;
- with the input rescaled by N: 0.648 (20 bp) and 0.427 (100 bp); rescaled by 4N: 0.646 and 0.400, but with a lower
  net Sharpe.
On the first 2010 refit (seed 1, 125 days out of sample; turnover a day / gross Sharpe / net Sharpe at 2 bp):
- no costs: 1.06 / 2.49 / -0.94;
- costs, no previous allocation: 0.69 / 2.26 / -0.08;
- previous allocation, epoch-lag: 0.86 / 2.58 / +0.47;
- previous allocation, exact sequential: 0.86 / 2.66 / +0.53 (seed 2: 0.90 / 2.55 / +0.04);
- exact sequential with the input x N: 0.73 / 2.33 / +0.63.
Why: the network uses the previous weight to raise the gross, not to trade less; on the synthetic panel, with a
half-life of 2 days, trading often is optimal even with costs. The check stays reported, but it no longer blocks the
run. One window and one seed: the standard error of these Sharpe ratios is about 1.4.

What changes (decision of the author). Configuration 1 becomes:
- the CNN+Transformer with costs and the previous allocation as input, trained exactly and sequentially. Only the
  allocation layer depends on the previous allocation, so the CNN and the transformer run in parallel over the batch
  and the recursion runs day by day through that layer, with the gradient through time inside each batch. The first
  day of a batch takes the allocation of the day before from the previous batch of the same epoch, detached; zero at
  the start of the training window. The input scale is Amendment 1's, w / ||Phi' w||_1 (the rescaled versions above
  were diagnostics only, not adopted);
- plus smoothing of the traded weights: w_t = (1 - lambda) w_{t-1} + lambda w_hat_t, with w_hat_t the network's stock
  weights; lambda in {1, 0.5, 0.3, 0.2, 0.1, 0.05}; lambda = 1 means no smoothing. lambda is chosen on 2010-02-09 ..
  2016-12-30 as the highest mean over the 3 seeds of the net Sharpe at 2 bp, timing (a) (ties: the larger lambda),
  then frozen for the test and for timing (b), exactly as the band k of the rules;
- the network gets its own unsmoothed output of the day before as input, as in training; the smoothing acts only on
  the traded weights. The smoothing chain starts on 2010-02-08 with w = w_hat and is not renormalised
  (||w_t||_1 <= 1). The turnover charged is that of the traded weights.
To choose lambda out of sample on 2010-2016, the cost-aware network is refitted from 2010: refits 0-31, 32 per seed.
The CNN without costs is unchanged (refits 13-31). Reproducibility: the first 2 refits of the cost-aware chain of
seed 1 (refits 0 and 1, 2010) are repeated and compared, since the chain now starts in 2010.

Time. The paper's approximation was to be used if the estimate exceeded 11 hours. The trial's estimate with exact
sequential training is 8.2 hours: 10.1 min per refit with costs and 7.8 without, 3 workers, data up to 2016. So the
exact sequential training is used.

No result after 2016 has been seen. All the diagnostics above used only exp33's stage-1 panel, cut at 2016-12-31. A
dry run of the analysis on fake network weights used only data up to 2016, with a fictitious test from 2014, and
wrote nothing.

Unchanged: 10 configurations, the rule, the predictions (the turnover of the CNN with costs is that of its traded,
smoothed weights), the banded rules, the cost curves, the saved daily weights (now also the network's unsmoothed
weights from 2010), one commit, no push.
