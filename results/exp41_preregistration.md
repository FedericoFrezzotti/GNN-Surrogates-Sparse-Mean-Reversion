# exp41, pilot - A network that learns the out-of-sample risk, against the best classical covariance estimators: preregistration

Written on 2026-10-25 (Europe/Rome, CET), after exp40 (commit 2d3a437) and before any computation on the validation
period (2013-2015) or on the test (2016-2025); the commit time is the authoritative one. Committed alone. Code:
experiments/exp41_covnet.py and experiments/exp41_qis.py (imports src, exp30 and exp40; no existing file changed). Seed
SEED41 = SEED + 36 = 109, the first free offset. Macros with the prefix Covnet (none existed). Here time is not a metric:
processes run in parallel.

## Question

Does a model trained on the realised out-of-sample variance give minimum-variance portfolios, full and sparse (K = 10
and 20 out of 345), with a lower realised volatility than the best classical covariance estimator chosen on
validation? Reference: Bongiorno, Manolakis and Mantegna, arXiv 2507.01918 (v3), sections 3 and 4.

## What was seen before this file

exp30-exp40. The trial (results/exp41_trial_log.txt, training period only): times, checks, 200 training steps. A smoke
run of every stage on the training period only (2011 H2 in place of the validation, 20 training steps), output
discarded: on those dates C4 had the lowest long-only volatility, the 20-step network was still near equal weights.

## Data and dates

- The 345 survivors of exp30 and exp40 (complete series 2005-2025), closing prices, simple daily returns: no dividends,
  a survivors' universe; the same for every method, both declared as limits.
- Rebalancing every 5 trading days; at date t only the returns up to t-1; the portfolio bought at t and held (buy and
  hold) over t, ..., t+4.
- Internal training: target dates t with a full 750-day window before and t+4 <= 2012-12-31 (1,331 dates). Validation:
  156 rebalancings from 2013-01-02 inside 2015. Final training: t+4 <= 2015-12-31 (2,114 dates). One test: 515
  rebalancings from 2016-01-04 to 2025-11-20, the models frozen.

## The network L (a simplified version of the paper)

- Input: the 750 daily returns before t of n assets. Lag module: r~ = (alpha_t / beta_t) tanh(252 beta_t r), alpha_t and
  beta_t learned for each lag (log-parametrised, initialised at alpha = 1, beta = 0.01: near the identity).
- Each transformed series standardised; correlation Z'Z / (T - 1); eigh. A BiGRU (hidden 32) over the ascending
  eigenvalues with q = n / 750 at every step; a shared linear layer and softplus give the inverse eigenvalues,
  normalised to sum n. Volatilities: an MLP (64, 32, 16, LeakyReLU, softplus output) on each asset's standard deviation
  of the transformed returns gives the inverse volatility, divided by its cross-sectional mean (the paper's eq. 19).
- Reconstruction as the paper's eqs. (11)-(12): Sigma^-1 = D^-1 V_NN Lambda^-1 V_NN' D^-1 with
  V_NN = Diag(diag(V Lambda V'))^-1/2 V. The covariance (needed by P1, P3, P4) is the exact inverse of this precision,
  D Diag(c)^1/2 V Lambda V' Diag(c)^1/2 D (c = diag(V Lambda V')): eq. (11) as written is not the inverse of the
  unit-diagonal correlation of eq. (12), and the paper is ambiguous there; the precision is used as written.
- GMV in closed form; loss = 252 n w' Sigma_out w (Sigma_out the second moments of the returns over t..t+4; the factor
  252 a constant: annualised units). Float64.
- Gradient through the eigenvectors: kept (trial: 200 steps with it, no non-finite loss or gradient).
- Training: each step a random target date and n uniform in [50, 345], the same for a batch of 16 random subsets; Adam,
  learning rate 3e-4, gradient norm clipped at 1; 3 seeds. One run of 6,000 steps per seed with checkpoints at 2,000,
  4,000, 6,000; the number of steps is the checkpoint with the lowest validation loss of the internal ensemble (the mean
  over the 156 validation rebalancings of 252 n w' Sigma_out w, all 345 assets, w the GMV of the mean of the 3 seeds'
  precisions); the final models are trained to that number. Prediction = the mean of the 3 seeds' precision matrices.
- Simplifications against the paper: window 750 days (paper 1,200), BiGRU 32 (paper BiLSTM 64), batch 16 (32), a
  constant learning rate 3e-4 (1e-4 with decay), at most 6,000 steps (50,000), 3 seeds (10 per year), one final
  training (paper: every year), n up to 345 (paper 350).

## Classical estimators (from the same returns up to t-1; hyperparameters chosen on validation)

- C0 sample covariance, window W in {250, 500, 750} (for P2 the singular W = 250 is skipped). C1 Ledoit-Wolf linear
  (sklearn), W in {250, 500, 750}. C2 QIS, W in {250, 500, 750}.
- C3 Average Oracle: an eigenvalue profile by rank, calibrated on the training period as the mean of the oracle
  eigenvalues v_k' C_out v_k (v_k the eigenvectors of the in-sample correlation of W days, C_out the second moments of
  the next h days standardised by the in-sample mean and volatility), applied with the window's sample eigenvectors and
  volatilities and rescaled to a unit diagonal; W in {250, 500, 750} x h in {5, 21} (6 configurations). A pair is
  (date, subset); here the universe has 345 assets and the profile is needed at n = 345, so a pair is a trading day with
  the full universe: 1,315-1,831 pairs in the internal calibration (fewer than the 2,000 of the plan: there is only one
  subset of 345), 2,098-2,614 in the final one (for the test).
- C4 QIS on the correlation of the returns devolatilised by an EWMA volatility (zero mean, half-life in {21, 63, 126,
  252} days; the volatility known before each day), over the 750 days before t, times the current EWMA volatilities.
- C5 inverse variance (250 days): descriptive only, not a candidate for the best classical.
- The configuration of each estimator, and the best classical (C0-C4), are chosen separately for each portfolio by the
  realised validation volatility.

## Portfolios of every estimator

- P1 (primary): long-only GMV on the 345: an exact primal active-set QP (from the asset of lowest variance), verified
  against cvxpy 1.9.3 (Clarabel, tolerances 1e-15, in an isolated environment) on 20 training-period cases: relative gap
  of the objective -7.6e-12 to -8.9e-14, within 1e-8.
- P2: GMV without sign constraints (closed form; for L from the precision).
- P3, P4: K = 10 and 20: exp40's greedy on the estimator's covariance, budget-constrained GMV weights on the support
  (exp30's and exp40's gmv). Descriptive: P1 truncated to its K largest weights and re-optimised; SA from the greedy at
  20,000 evaluations (exp40's anneal, chi0 0.05).
- QIS (experiments/exp41_qis.py): a numpy port of QIS.py of github.com/pald22/covShrinkage (MIT; the file under Ledoit
  and Wolf's BSD 2-clause; both notices kept), eigh in place of eig. Checks: against the original function, gap of the
  matrix 2e-14 where the sample covariance is not singular and of the shrunk eigenvalues 4e-14 in every case (with
  p > T the original's eig returns a non-orthonormal null basis, defect of V'V - I 0.96, so only the port's matrix is the
  estimator there); T = 50,000 >> N = 50: distance to the sample covariance 0.27%; identity covariance (N 200, T 1,000):
  eigenvalues 0.84-1.18 (sample 0.32-2.07).

## Measures

Annualised realised volatility (sqrt 252) of the concatenated daily returns; by year; turnover per rebalancing
(sum |w - w drifted|, from the second rebalancing); volatility and return net of 5 bp per side times the turnover;
Sharpe (descriptive).

## Preregistered rules

- STOP on validation: if on P1 the network's volatility is not at least 2% (relative) below the best classical chosen
  on validation, stop: the test 2016-2025 is not touched (no final training either) and only validation is reported.
- R1 (primary, on the test): on P1 the network has a lower volatility than the best classical chosen on validation.
  Test: paired circular block bootstrap (blocks of 20 days, 10,000 resamplings) of the daily returns of the two
  portfolios; statistic s = log(var_L / var_C); two-sided p = share of |s* - s| >= |s| (centred bootstrap); holds if
  s < 0 with p <= 0.05.
- R2: the same on P3 and P4, each against its own best classical of validation, Holm on the 2; holds if both hold.
- Also: the network against each classical on P1-P4 with the same test (descriptive), the number of years out of 10
  with a lower volatility, the seeds one by one, the lag weights (with the exponent of a power-law fit) and the
  eigenvalue profile against QIS and the Average Oracle (figures/covnet_profiles).

## Predictions

| Outcome | Author | Claude |
|---|---|---|
| The validation stop is passed | 45% | 25% |
| R1 holds | 35% | 15% |
| R2 holds (K = 10 and K = 20) | 20% | 5% |
| The best classical of validation on P1 is C3 or C4 | 60% | 50% |
| The network's turnover is at least twice the best classical's on P1 | 70% | 60% |

The author's column was written before exp41; Claude's after the trial and the smoke run. Claude's reasons: (1) with the
long-only constraint every estimator's portfolio is regularised and the gaps between good estimators are a few percent;
the network has to gain 2% on three years with a far smaller training than the paper's; (2) and (3) follow, the sparse
baskets more so (the support is chosen on each estimator's covariance and exp40 found search quality out of sample
weak); (4) EWMA volatilities and the Average Oracle are the strongest classical in the literature cited; (5) the paper's
long-only turnover is 47% against 14% for QIS. Predictions 2 and 3 are not evaluated if the stop is not passed; 5 is
judged on the test if run, otherwise on validation.

## Times and the double run

- Trial (one thread per numpy process, torch 4 threads): a training step at n = 345 1.1 s, at n = 200 0.56 s (batch 16);
  a long-only QP 3 ms; a greedy at K = 20 0.02 s; QIS 0.02 s; every portfolio of one date (with the two SA of 20,000
  evaluations) 1.7 s. Estimate: internal training 73 min (3 seeds in parallel), final 73, validation 9, test 29, second
  run 76: 4.3 hours, below the 5 hours of the rule: the steps {2,000, 4,000, 6,000} and the 3 seeds are kept.
- Double run (tag repro): if the stop is passed, the final training of seed 0 again (in parallel with the main ones) and
  the first 52 rebalancings of the test; otherwise the internal training of seed 0 and the first 52 of validation. The
  classical estimators, selections and measures byte for byte (md5 of the weights); the network with the threads and
  seeds fixed (torch deterministic algorithms, 4 threads): the largest difference of its weights is reported, and
  explained if not zero.

## Order, outputs

This commit; --calibrate (internal); --train (internal, 3 seeds in parallel); --evaluate (val); --select; if passed:
--calibrate (final), --train (final, 3 seeds and the repro seed in parallel), --evaluate (test), the repro's 52
rebalancings; else the repro's internal seed and 52 validation rebalancings; --compare; --report; helpers stopped;
commit. Outputs: results/exp41_val.csv (and _md5), exp41_test.csv (and _md5), exp41_*_log.txt, exp41_repro_md5.txt;
figures/covnet_profiles.pdf; results/exp41_cache/ (not committed); macros with the prefix Covnet, letters only, no
existing macro changed; commits of my files only; no push.

## Amendment 1 (2026-10-26, after the first validation run and its double run; nothing computed on the test)

The first validation run (results/exp41_val_first.csv, exp41_report_first_log.txt) gave the stop: on P1 the network
9.892% against Ledoit-Wolf (W 250) 9.618%. Its double run found the network identical (weights, largest difference 0;
portfolios 14/14) but only 55 of 158 classical portfolios identical byte for byte, for two reasons, both corrected here:
(a) MKL's results depend on the memory alignment of the arrays (QIS and the QIS + EWMA estimator differed by at most
4e-15; checked: MKL_CBWR=AUTO removes it, a copy of the data at another offset then gives the same bits): MKL_CBWR=AUTO
is set for every process; (b) the Average Oracle with W = 250 days < 345 assets was not well defined: the sample
correlation has 96 null eigenvalues, whose basis eigh chooses arbitrarily, and the calibrated profile differs across
those ranks (0.450-0.495), so the estimate depended on that arbitrary basis (weights differing by up to 0.2 between the
runs): the profile is now constant on the null ranks (their mean), as QIS does for its null eigenvalues; W = 500, 750
are unchanged. The validation is computed again with both (the trained networks unchanged), and so is the double run's
52 rebalancings; the selection and the stop are taken from the new validation. The stop cannot be reversed by these
changes: the network is above C0, C1, C2 and C4 (9.62-9.65%), which they do not change, and a better C3 would only lower
the best classical. Everything else as above.
