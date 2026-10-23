# exp33 - Replication of Guijarro-Ordonez, Pelger and Zanotti, stage 1: preregistration

Written 2026-10-23 22:20 (Europe/Rome), before any computation of exp33 on the real data (only a timing of one
training step on synthetic inputs was run, to check the 3-hour budget). Committed alone. From this commit the design
does not change; if something cannot be done as written, the run stops and the question goes back to the author.
Seed REPL_SEED = SEED + 30 = 103.

Paper: J. Guijarro-Ordonez, M. Pelger, G. Zanotti, "Deep Learning Statistical Arbitrage", arXiv:2106.04028v2
(draft of 25 September 2022, posted 7 October 2022), read in full with its appendices. Page numbers below are the
printed ones. No code from any repository is used: everything is implemented from the paper.

## Question

Stage 1: under the paper's conditions (PCA 5-factor residuals, its three models, Sharpe objective, no costs, weights
decided at the close of t-1 for the return of t), on our data up to 2016, do we find the paper's ordering
CNN+Transformer >> Fourier+FFN >> OU+Threshold, and how much survives one more day of delay? exp32 was not a
replication (classification and deciles instead of weights learned with a Sharpe objective, one day of delay,
2009-2025). Stage 2 (2017-2025) is a separate preregistration and is run only if R2 holds.

## Data and period

- The 345 complete series of the Bloomberg file, exp32's trading_panel (the 193 US holidays of the file dropped).
- Stage 1: nothing after 2016-12-31 enters any computation. The panel is cut when it is loaded, with an assert. The
  years 2017-2025 stay untouched for stage 2.
- Excess returns: R_n,t minus the risk-free return of day t, DGS1MO (FRED, 1-month constant-maturity Treasury, in
  data/treasury_yields.csv) of the previous day / 100 / 252, carried forward over missing days.
- Limits, declared: survivors until 2025 (chosen with hindsight); prices not adjusted for dividends; 345 stocks in a
  balanced panel instead of about 550 in an unbalanced one; risk-free from FRED instead of the Kenneth French library.
- The start of the out-of-sample period follows from the paper's windows, not shortened: first residual on day 253
  (252 returns before it), first signal 30 days later, then 1,000 training days. On our data (3,021 trading days from
  2005-01-03 to 2016-12-30) the first out-of-sample day is 2010-02-08 (day 1,283): 1,738 days with timing (a),
  14 refits.

## Step 0: the paper's specification and ours

| Item | Paper (where) | Our implementation | Deviation and reason |
|---|---|---|---|
| Returns | Daily excess returns over the 1-month T-bill, adjusted for dividends and splits, ~550 largest stocks (cap > 0.01% of the market), 1998-2016 (III.A, p. 21) | Our 345 survivors, excess over DGS1MO, 2005-2016 | Data available to us; declared limits |
| Factors | PCA, K = 5: at each t-1 the correlation matrix of the last 252 days, its leading eigenvectors; factor weights as in Avellaneda-Lee (III.B.2, p. 22, footnote 11) | Correlation of the standardised excess returns of days t-252..t-1, 5 leading eigenvectors v, eigenportfolio weights w^F = v / sd (Avellaneda-Lee), F_t = w^F' R_t | None |
| Loadings | Linear regressions on the factors over the last 60 days, daily (III.B.2, p. 22) | OLS of each stock's excess returns on the 5 factor returns over days t-60..t-1, no intercept | Intercept not specified; eq. (1) has none (R = beta' F + eps), so none |
| Residuals | eps_t = R_t - beta_{t-1} w^F_{t-1}' R_t = Phi_{t-1} R_t, out of sample (eq. 1, p. 8; III.B, p. 22) | The same, with Phi_{t-1} = I - beta Q' never stored as a matrix (rank-5 update) | None |
| Signal input | Cumulative residuals of the last L = 30 days, x = Int(eps^L_{t-1}) (II.D, p. 12; III.C, p. 23) | x_l = sum of the first l of the residuals of days t-30..t-1, l = 1..30 | None |
| OU model | AR(1) X_{t+1} = a + b X_t + e on x (App. B.B, p. 54-55): kappa = -log b, mu = a / (1 - b), sigma/sqrt(2 kappa) = sqrt(sigma_e^2 / (1 - b^2)); signal (kappa, mu, sigma, X_L, R^2) (II.D.1, p. 12-13) | OLS on the 29 pairs of x; s = (X_L - mu) / sqrt(sigma_e^2 / (1 - b^2)); R^2 the conventional centred R^2 of the AR(1); sigma_e^2 with 29 - 2 degrees of freedom | Degrees of freedom not specified: unbiased |
| OU allocation | w = -1 if s > c_thresh and R^2 > c_crit; +1 if s < -c_thresh and R^2 > c_crit; 0 otherwise; defined only for b < 1; c_thresh = 1.25, c_crit = 0.25 (II.D.1, p. 13; App. B.B, p. 55) | The same; w = 0 when b is outside (0, 1) (log b undefined for b <= 0) | b <= 0 not discussed: no position |
| Fourier signal | theta^FFT = (a_0..a_{L/2}, b_1..b_{L/2-1}) in R^L, the trigonometric coefficients of x (II.D.2, p. 14) | Real part (frequencies 0..15) and imaginary part (1..14) of the unnormalised real FFT of x: 30 inputs | Scaling of the coefficients not specified: unnormalised |
| Fourier FFN | 3 hidden layers 16, 8, 4, ReLU, dropout 0.25, output the weight; trained as in Table A.II (App. C.A, p. 60; App. B.A, p. 53-54) | Linear 30-16, ReLU, dropout; 16-8, ReLU, dropout; 8-4, ReLU, dropout; 4-1 | Position of the dropout not specified: after each hidden activation |
| CNN | 2 layers, D = 8 filters of size Dsize = 2, bias, instance normalisation before each ReLU, residual connection x~ = x^(2) + x^(0) (II.D.3, p. 16-17; App. B.C.1, eq. A.1-A.3, p. 55; Table A.II) | Conv1d 1-8 and 8-8, kernel 2, causal (one zero on the left, so the length stays L = 30), InstanceNorm without affine parameters (eps 1e-5), ReLU, input added to every channel | Padding and eps not specified: causal zero padding, PyTorch default eps |
| Transformer | One layer as in Vaswani et al.: H = 4 heads of dimension D/H, scaled dot-product attention, concatenation and W^O, normalisation, 2-layer time-wise FFN with HDN hidden units, dropout DRP (II.D.3, p. 18-19; App. B.C.2, p. 56); HDN = 16 (Table A.IV), DRP = 0.25 | Post-norm encoder layer (LayerNorm after each residual sum), d_model 8, 4 heads, FFN 8-16-8 with ReLU, dropout 0.25 on attention weights and sub-layer outputs (as torch.nn.TransformerEncoderLayer). No positional encoding | Positional encoding not mentioned: none |
| CNN+Transformer signal and allocation | Signal theta = h^proj_L, the output at the last position (p. 19, footnote 9); allocation by a time-wise FFN (p. 20, Figure 4) | Linear map from the 8 outputs at the last position to the weight. The layer is evaluated at the last position only (query of position L, keys and values of all 30 positions): identical to computing all positions and keeping the last, checked equal to torch.nn.TransformerEncoderLayer within 1e-15 | Final layer not specified: linear. Last-position evaluation: same numbers, about 6 times faster on CPU |
| Stock weights | w^R_{t-1} = Phi_{t-1}' w^eps_{t-1} / ||Phi_{t-1}' w^eps_{t-1}||_1 (eq. 3 and 5, p. 10-11; III.C, p. 23) | The same (float64); if all w^eps are 0 the portfolio is empty, return 0 | None |
| Objective | Maximise the Sharpe ratio of w^R_{t-1}' R_t, annualised sample mean and standard deviation over the training set (eq. 4, p. 11; App. B.D, p. 56) | Loss = -sqrt(252) mean / sd of the daily portfolio excess returns of the batch | None |
| Training | Rolling window 1,000 days, refit every 125 days, batches of 125 consecutive days processed in order within each epoch, 100 epochs, Adam, learning rate 0.001 (III.C, p. 23; App. B.D, p. 56-57; Table A.II, p. 58) | The same; dropout on in training, off out of sample | None |
| Validation, early stopping | Hyperparameters chosen once on 1998-2001 (App. C.A, p. 57-58); the out-of-sample procedure has a fixed number of epochs | The paper's chosen values, no validation and no early stopping | None (we use their choices) |
| Seeds, ensembles | Not mentioned | 3 seeds per network, results per seed and their mean | Author's default |
| Initialisation | Not mentioned | PyTorch defaults under the seed | Simplest |
| Timing | Weights from information up to t-1 applied to R_t (eq. 2-5, p. 10-11) | (a) as the paper; (b) the same weights w^R_{t-1} applied to R_{t+1}, same trained models | (b) is ours, the frozen rule of part one |
| Metrics | Annualised mean 252/T sum R_t, volatility sqrt(252 * variance), SR = mu/sigma (footnote 12, p. 23); turnover ||w^R_{t-1} - w^R_{t-2}||_1 (Figure 6, p. 36) | The same; break-even cost in bp per side = mean daily return / mean daily turnover * 1e4 | None |
| Out of sample | 2002-2016, after 4 years of residuals (III.C, p. 23; Table I, p. 24) | 2010-02-08 to 2016-12-30 (timing (b) from 2010-02-09; both timings evaluated on the common days 2010-02-09 onwards) | Our data start in 2005 |
| Hardware | 8 GPUs, PyTorch 1.5 (App. B.D, p. 57) | CPU, PyTorch 2.5.1, fixed threads, deterministic algorithms | Ours |

## Numbers to replicate (Table I, p. 24: PCA, K = 5, out of sample 2002-2016, no costs)

| Model | SR | mu | sigma |
|---|---|---|---|
| CNN+Transformer | 3.36 | 14.3% | 4.2% |
| Fourier+FFN | 1.98 | 12.4% | 6.3% |
| OU+Threshold | 0.73 | 4.4% | 6.1% |

## Configurations evaluated on the test period (6)

3 models (OU+Threshold, Fourier+FFN, CNN+Transformer, the primary model) x 2 timings ((a) the paper's, (b) one more
day). No costs in stage 1; for each configuration the daily turnover and the break-even cost in bp per side. Networks:
3 seeds each, results per seed and their mean (the mean of the per-seed Sharpe ratios is the statistic of the rules).
OU has no seed and no training.

## Rules (written before the results)

- R1 (replication): gross Sharpe of CNN+Transformer minus gross Sharpe of OU >= 0.5, timing (a), stage 1
  out-of-sample period. Also reported, outside the rule: exp32's Ledoit-Wolf HAC test of the difference, per seed.
- R2 (go to stage 2): R1 holds and the gross Sharpe of CNN+Transformer with timing (b) is >= 1.0.

## Predictions (the author's, as written)

- OU 0.4-0.9; Fourier+FFN 1.0-1.8; CNN+Transformer 1.2-2.5 (timing a);
- amplitude factor about sqrt(345/550) = 0.79 relative to the paper;
- timing (b) removes 10-30% of the gross, more for OU;
- P(R1) about 50%; P(R2 | R1) about 50-60%.

## self_test

1. No look-ahead: changing the returns after day t does not change the weights decided at day t (positions exactly,
   continuous quantities within 1e-9 relative, as in exp32); plus a deliberate one-day leak, which the test must see.
2. Planted signal: simulated residuals with strong mean reversion: OU and the networks have a clearly positive
   out-of-sample Sharpe.
3. Null: pure i.i.d. noise residuals: the networks' out-of-sample Sharpe within +-2 standard errors of zero.
4. Training: on a small problem the in-sample Sharpe improves over the initialisation.
5. P&L of the portfolio of residuals = P&L on the stocks within 1e-12.

## Execution

- --trial first, for the times. If a full run (all seeds) exceeds 3 hours, stop and ask the author before launching it.
- Two full runs with identical numbers (deterministic torch, fixed threads); if not possible on CPU, the largest
  difference is reported.
- Outputs: results/exp33_*.csv, LaTeX macros with the prefix Repl (letters only), a block in config.py,
  experiments/exp33_gpz_replication.py.
