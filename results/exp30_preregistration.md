# exp30 - Learned pre-selection (amortised support search): preregistration

Written 2026-10-23 14:18 (Europe/Rome), before any computation of exp30. Committed alone. From this commit the
design does not change; if something cannot be done as written, the run stops and the question goes back to the
author. Seed AMORT_SEED = SEED + 28 = 101.

## Question

With N = 30 every support of K = 5 assets can be enumerated (142,506). With the whole S&P 500 panel (N = 345) there
are about 4e10 supports, about a month of computation per window. Here the surrogate does not forecast the future:
it imitates a computation, the in-sample search for the best support. A model gives a score to every asset, the 30
best are kept, and the search is exact on C(30, 5). This is the pilot of a possible second part of the thesis.

## Data and windows

- The 345 complete S&P 500 series of the panel (src.data_io.load_prices: log prices, no gap, no stale stretch).
- Windows: the dates of exp04's steps, decision day t_s = T_IN + (s - 1) T_OUT, s = 1..41; estimation window the
  T_IN = 250 days before t_s, verification window the T_OUT = 125 days from t_s.
- Training on steps 1-20, test on steps 22-41; step 21 is left out as a buffer (the windows overlap). K = 5.

## Objectives (all minimised on the estimation window)

- O1 gmv: global minimum variance with the budget constraint, on daily log returns r_t = s_t - s_{t-1} (249
  returns, sample covariance Sigma, ddof 1). v(S) = 1 / (1' Sigma_S^-1 1); weights Sigma_S^-1 1 / (1' Sigma_S^-1 1);
  short sales allowed. The investable portfolio.
- O2 spread: smallest eigenvalue of Gamma_0_SS, Gamma_0 the covariance of the log prices (src.estimation.covariance);
  weights the unit-norm eigenvector. The minimum-variance spread of exp26.
- O3 nu: the predictability of part one, VAR(1) with constant on the whole universe, full numerator (A G A')[S,S],
  weights the unit-norm minimum-nu eigenvector (src.features.support_nu). Only with N <= 60: with N > T the VAR on
  the whole universe cannot be estimated, so at N = 345 there is no O3.

## Training labels (N = 30)

- 20 universes of 30 assets drawn among the 345: exp04's 5 (the first 5 draws of WF_SEED) plus 15 new ones (AMORT_SEED).
  Steps 1-20: 400 queries.
- For every query and objective, exact enumeration of the 142,506 supports.
- Node label, per objective: y_i = f_i + o_i, with f_i the share of the best 1% of the supports (ceil(0.01 m)
  supports by the objective) that hold asset i, and o_i = 1 if asset i is in the optimal support. LightGBM relevance:
  quintile of y inside the query (exp10's quintiles: 6 assets per grade, 0-4).

## Node features (inside the universe, estimation window only)

R = daily log returns of the N assets, C = their correlation, Gamma_0 = covariance of the log prices. Ledoit-Wolf =
sklearn.covariance.LedoitWolf.

1. vol: standard deviation of the daily log returns.
2. phi_own: lag-1 OLS slope of the asset's own log price, demeaned on the window (the phi of src.diagnostics.phi2,
   not squared).
3. corr_max: max over j != i of |C_ij|.
4. corr_mean: mean over j != i of |C_ij|.
5. pca_resid: share of the variance of the standardised returns left after the first 3 principal components of C,
   1 - sum_{k<=3} lambda_k v_ik^2.
6. eg_best: the best Engle-Granger statistic with another asset, max over j of -min(t_ij, t_ji) (src.graph.eg_tstats:
   constant, one ADF lag; computed in row blocks at N = 345, checked equal to eg_tstats at N = 30).
7. prec_levels: G_ii (G^-1)_ii with G the Ledoit-Wolf covariance of the log prices (= 1 / (1 - R^2_i) of asset i on
   the others under Ledoit-Wolf). It replaces "loading on the smallest eigenvectors of Gamma_0", which is not
   defined at N = 345: Gamma_0 has rank <= 249, the smallest eigenvalues are tied (dimension >= 96) and Ledoit-Wolf
   leaves them tied, so "the 5 smallest eigenvectors" would be an arbitrary basis. The precision weights the small
   eigenvectors and is defined at every N. Decision of the author before this preregistration.
8. prec_returns: the same on the correlation of the returns (Ledoit-Wolf on the standardised returns).
9. gmv_lw: |w_i| in the global minimum-variance portfolio with the Ledoit-Wolf covariance of the returns on the whole
   universe.

Every feature also as its percentile rank inside the universe (rank / N, ties averaged), because the tests are at N
different from training: 18 inputs.

## Models

- Learned: LightGBM with exp10's fixed hyperparameters (cfg.LGBM_PARAMS, lambdarank, cfg.LGBM_ROUNDS rounds), no
  tuning, one model per objective, trained on the 400 training queries (12,000 asset rows).
- Best single feature: among the 18 inputs, the one with the largest mean within-query Spearman (absolute) with y over
  the training queries, used with its sign; chosen on training only, per objective.

## Pre-selection methods (each keeps 30 assets, then exact enumeration on C(30, 5))

- learned (LightGBM score); single (best single feature);
- classical: O1 the 30 assets with the largest |w_i| in the Ledoit-Wolf minimum-variance portfolio (feature 9);
  O2 the 30 assets with the largest prec_levels (feature 7, see above); O3 none (its classical baselines are greedy and SA);
- correlation: the 30 assets with the largest corr_max;
- random: 10 seeds (AMORT_SEED stream).
Every method gives an ordering of the assets; pre-selection@k = its first k assets (random: a random permutation).

## Search methods on the whole universe

- greedy: forward selection on the objective (exp24's greedy_support with the objective in place of nu).
- SA: exp24's annealing (move = swap one asset in and one out; Metropolis; geometric temperature FINAL_SA_T0 ->
  FINAL_SA_T1 over the moves; the best support visited is returned), starting from greedy. Energy: nu for O3 as in
  exp24; log v(S) for O1 and log lambda_min for O2 (scale-free, so the same temperatures apply).
- Budgets of 9 s and 60 s, turned into fixed numbers of moves so that two runs give identical numbers: --trial
  measures the moves per second on this machine for each objective and N, and the numbers are written in config
  (AMORT_SA_MOVES) before the full run. Decision of the author before this preregistration. Times are measured and
  reported as they are.
- The time of the learned method includes features, model scoring and enumeration (not the training).

## Test A, N = 60

- 10 windows: 10 steps drawn without replacement among 22-41 (AMORT_SEED), each with a universe of 60 assets drawn
  among the 345.
- Exact enumeration of the 5,461,512 supports for the three objectives.
- Metrics per method and objective: recall@30 (the 5 assets of the exact optimum are all among the 30 pre-selected;
  share of windows; random: over seeds and windows) and recall@15 (the first 15); regret = (f_found - f_exact) /
  (median over all supports - f_exact); rank of the support found among all supports (1 = optimum); time.
- Out of sample (added for the prediction on nu; decision of the author): weights frozen at the estimation window;
  O1 realised variance of the portfolio's daily log returns over the 125 days; O2 realised variance of the daily
  changes of the spread w's_t; O3 phi2 of w's_t (src.diagnostics.phi2). For every method's support, for the exact
  optimum and for 100 random supports (median).

## Test B, N = 345

- The 20 test steps 22-41, the whole universe, O1 and O2 only.
- Best known: the best support among all methods and a long SA: 3 restarts with the moves of 60 s each (3 min in
  all), from greedy and from two random supports.
- Metrics: objective value; regret against the best known, (f - f_best) / (median of 10,000 random supports - f_best);
  share of windows in which learned beats SA at 9 s and at 60 s; times; out of sample the realised variance over the
  125 days after (O1 portfolio returns, O2 spread changes) for every method and for 100 random supports (median).

## Comparisons

"Beats": a lower objective value; a tie (same support, or same value within 1e-12) counts as half a win. This holds
for every objective and both tests (decision of the author).

## Stopping rule (per objective, written before the results)

O1 and O2 continue if all three hold:
(a) recall@30 of learned at N = 60 is at least 30%;
(b) at N = 345 learned beats SA at 9 s in at least 55% of the windows;
(c) learned's median regret is not worse than that of the best classical pre-selection (the better of classical
and correlation), both at N = 60 and at N = 345.
O3 (no N = 345; decision of the author): (a) as above; (b) learned beats SA at 9 s in at least 55% of the 10 windows
at N = 60; (c) learned's median regret at N = 60 not worse than greedy's.
If no objective passes, the line of work stops.

## Predictions (the authors', written before the results)

1. Random pre-selection: recall@30 at N = 60 about 2.6% (C(55,25)/C(60,30)); at N = 345 it never holds the best known.
2. Learned pre-selection: recall@30 at N = 60 between 50% and 70% on O1 and O2, between 25% and 40% on nu.
3. The classical pre-selection is strong on O1; learned beats it by little or ties.
4. Out of sample: on O1 a better in-sample objective gives a lower realised variance; on nu it does not.
   Operationally: per window, Spearman between in-sample objective and out-of-sample measure over the 100 random
   supports plus the exact optimum (N = 60) or the best known (N = 345); for O1 positive in most windows with a sign
   test p <= 0.05; for nu not.

## Checks

- O1 and O2 from the vectorised enumeration against a direct computation on random supports, within 1e-12.
- At N = 30 a pre-selection of 30 assets is the whole universe, so every method must give back the exact optimum.
- nu at N = 30 identical to exp04 on the common queries (exp04's 5 universes, steps 1-20): same support, same nu
  within 1e-9.
- self_test (enumeration against direct computation, SA reaching the exact optimum on a small universe, blocked
  Engle-Granger equal to src.graph.eg_tstats), --trial (timing, SA calibration, writes nothing else), two full runs
  with identical numbers.

## Outputs

results/exp30_amortisation.csv; LaTeX macros with the prefix Amort (letters only) in manuscript/numbers.json and
numbers.tex. No GNN, no simulator, no new data in this pilot.
