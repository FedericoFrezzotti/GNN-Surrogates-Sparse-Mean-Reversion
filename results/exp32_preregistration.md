# exp32 - Statistical arbitrage on residuals with learning to rank (pilot): preregistration

Written 2026-10-23 20:05 (Europe/Rome), before any computation of exp32. Committed alone. From this commit the
design does not change; if something cannot be done as written, the run stops and the question goes back to the
author. Seed RESID_SEED = SEED + 29 = 102 (the first free stream). This is the pilot of a possible second part of
the thesis.

## Question

Does a learning-to-rank model on factor residuals, in the spirit of Guijarro-Ordonez, Pelger and Zanotti
(arXiv:2106.04028), beat the two classical residual rules, the Ornstein-Uhlenbeck s-score of Avellaneda and Lee
(2010) and the short-term residual reversal of Blitz, Huij, Lansdorp and Verbeek (2013), after costs, on the same
days and with the same execution?

## Data

- The 345 complete S&P 500 series of the panel (src.data_io.load_prices: log prices, no gap, no stale stretch),
  2005-01-03 to 2025-11-20.
- The file carries the US market holidays as days on which every price is unchanged (193 days on which all 345
  returns are exactly zero). They are dropped, so that "t + 1" is the next trading day: 5,256 days, 5,255 daily
  returns, about 252 per year; annualisation with 252. (Implementation choice, declared here.)
- Returns are simple returns R = exp(s_t - s_{t-1}) - 1, in the factor model and in the P&L.
- Limits, declared: only series complete until 2025 (survivors, chosen with hindsight); prices adjusted for splits
  but not for dividends (an ex-dividend day is a negative return, and dividends are never received); no volumes,
  market capitalisations or sectors; no borrow fees and no financing of the positions.

## Residuals (every day t, data up to t only)

- Window: the 250 daily returns ending at t.
- PCA as in Avellaneda-Lee: standardised returns Y_ik = (R_ik - mean_i) / sd_i (ddof 1), correlation matrix
  Y'Y / (M - 1), its 5 eigenvectors with the largest eigenvalues (numpy.linalg.eigh).
- Sign of the eigenvectors (only the loadings used as features depend on it; hedges and residuals do not): on the
  first day each eigenvector has a non-negative sum of components; on every later day it takes the sign with a
  non-negative dot product with the same eigenvector of the day before.
- Eigenportfolios Q_ij = v_ij / sd_i; factor returns F_jk = sum_i Q_ij R_ik over the window.
- OLS of each stock's returns on the 5 factor returns with an intercept, over the 250 days: loadings beta_ij,
  intercept beta0_i, residual returns eps_ik (intercept excluded) for the 250 days of the window.

## Execution, hedge and accounting (same for the three strategies)

- Target stock weights w decided with the information at the close of t are traded at the close of t + 1 and earn
  the returns of t + 2.
- Factor hedge: each position is the stock hedged with the eigenportfolios, h_j = sum_i w_i beta_ij(t) units of
  eigenportfolio j, so the stock holdings are H = w - sum_j h_j Q_j(t). The hedge is rebalanced every day with the
  current loadings and eigenportfolios, also for positions already open.
- Daily P&L on the true returns: gross_{t+2} = H_{t+1} . R_{t+2}; cost paid at t + 1 on all the notional traded,
  hedges included, netted per stock as it is traded: c * sum_k |H_{t+1,k} - H_{t,k}|. (Netting per stock is an
  implementation choice, declared here.)
- Costs c = 5 bp per side; sensitivity 2 and 10 bp.
- Capital 1, no compounding. One name has weight 1/34 of the capital: 34 = the decile of 345 (int(round(34.5)) in
  Python). The decile strategies hold 34 names long and 34 short, +1/34 and -1/34 each (gross stock exposure 2
  before hedges). The OU strategy holds +-1/34 in every stock with an open position, as in Avellaneda-Lee (same
  amount per position, Q_it = Lambda E_t), so its gross exposure varies with the number of open positions. The
  Sharpe ratio does not depend on this scale; returns and drawdowns do.
- Every strategy starts flat on the first day of the comparison period.

## Strategy 1: OU s-score of Avellaneda-Lee (parameters of the article, not tuned)

- Cumulative residual over the last 60 days of the window: X_k = sum_{j<=k} eps over those 60 days, k = 1..60.
- AR(1) by OLS on the 59 pairs: X_{n+1} = a + b X_n + zeta. kappa = -252 ln b; m = a / (1 - b);
  sigma_eq = sqrt(Var(zeta) / (1 - b^2)), Var(zeta) the residual variance with 59 - 2 degrees of freedom.
- Centred means as in the article (its eq. 18 and appendix, "adopted for all other strategies"): m_bar = m - mean
  of m over the stocks with 0 < b < 1 that day. s = (X_60 - m_bar) / sigma_eq. In the article X_60 = 0 because the
  regression and the AR(1) use the same 60 days; here the regression uses 250 days, which the article allows (its
  footnote 10), so X_60 is not zero.
- Filter, only to open: kappa > 252 / 30, i.e. 0 < b < 0.9672.
- Flat: open short if s > 1.25, open long if s < -1.25. Long: close if s > -0.50. Short: close if s < 0.75.
  A position closed on a day may be replaced by the opposite one the same day if its opening condition holds.
  An open position is closed when s is not defined (b outside (0, 1)).

## Strategy 2: residual reversal (in the spirit of Blitz et al. 2013)

- Every day, residual return over the last L days, sum of eps over the last L days of the window at t.
- Long the 34 stocks with the lowest, short the 34 with the highest, equal weights, rebalanced daily.
- Main L = 5; variant L = 20.

## Strategy 3: learning to rank

- LightGBM LambdaRank with exp10's fixed hyperparameters (cfg.LGBM_PARAMS, cfg.LGBM_ROUNDS = 300), no tuning; only
  the seed is RESID_SEED. Query = a date, items = the 345 stocks. LambdaRank keeps LightGBM's default truncation
  level as in exp10 (the loss concentrates on the top of the ranking; the short leg uses the bottom): declared.
- Features at t (43): the last 30 cumulative residuals C_1..C_30, C_k = sum of the first k of the last 30 residual
  returns; kappa, m (not centred), sigma_eq, R^2 of the AR(1), s-score (centred, as in strategy 1); residual return
  over 5 and 20 days; own volatility = sd of the stock's daily returns over the 250 days (the residual scale is
  already in sigma_eq; interpretation declared here); the 5 loadings beta_ij. kappa, m, sigma_eq and s are NaN when
  b is outside (0, 1).
- Label: quintile inside the date (grades 0-4) of the residual return from the close of t + 1 to the close of t + 6
  (the returns of t + 2..t + 6), with the loadings and eigenportfolios of t, intercept excluded.
- Training: growing window from the first date with features (f0), embargo of 6 days: the model refitted at day
  t_r uses the dates s <= t_r - 6, whose labels are closed by t_r. Refitted every 63 trading days starting at T0;
  the model of t_r scores the days t_r .. t_r + 62.
- Portfolio: long the 34 highest scores, short the 34 lowest, equal weights, rebalanced daily.

## Comparison period

From T0, the first day at which the model's training dates cover at least 3 years (756 trading days):
T0 = f0 + 762 days, so that f0 .. T0 - 6 are 757 dates. Until the last day on which the P&L can be computed. The
three strategies (and the variant) on exactly the same days.

## Metrics

- For every strategy, gross and net at 2, 5 and 10 bp: annualised Sharpe of the daily P&L (mean / sd * sqrt(252),
  no risk-free rate: long-short, self-financing), annual return (mean * 252), turnover (mean daily sum_k |dH_k|,
  also * 252), maximum drawdown of the cumulative P&L.
- Table per calendar year (net at 5 bp: Sharpe and return).
- Sub-periods: T0 to 2015-12-31 and 2016-01-01 to the end.
- Ledoit and Wolf (2008), difference of Sharpe ratios, HAC inference of their section 3.1: delta method on
  (mu_1, mu_2, E r_1^2, E r_2^2), long-run covariance with the prewhitened quadratic-spectral kernel and Andrews'
  automatic bandwidth (Andrews and Monahan 1992). Own implementation from the paper, no external code. Two-sided p,
  daily net returns at 5 bp over the comparison period, model against OU, against reversal 5 and against
  reversal 20.
- Deflated Sharpe Ratio (Bailey and Lopez de Prado 2014) for each of the four variants tried (OU, reversal 5,
  reversal 20, model), net at 5 bp: N = 4 trials (the cost levels are not trials), variance of the four daily
  Sharpe ratios (ddof 1), skewness and kurtosis of each variant's daily net returns, T = days.

## Stopping rule (written before the results)

Continue only if the model's net annualised Sharpe at 5 bp over the comparison period is
greater than max(OU, reversal 5) + 0.3 AND greater than 0.5. Otherwise the line stops.

## Predictions (the authors', written before the results)

1. OU net at 5 bp: Sharpe <= 0.3 after 2009 (measured from 2010-01-01 to the end).
2. Reversal 5 net at 5 bp: Sharpe between 0 and 0.5 over the comparison period.
3. The model passes the stopping rule with probability 25-30% (a belief, recorded next to the outcome).
4. If it passes, its advantage, Sharpe(model) - max(OU, reversal 5), is larger before 2016 than after.

## Checks

- No future information: at several dates t the prices after t are replaced by an unrelated random walk; residuals,
  features, s-scores, OU positions, reversal ranks and the model's score at t must not change (for the score, the
  model is refitted on the modified panel; in self_test on a reduced universe with fewer rounds).
- OU rule on a simulated OU with known parameters: (a) the AR(1) estimates on 60-day paths recover b, m and
  sigma_eq (medians within a tolerance; the small-sample bias of b is reported); (b) on a given s-score path the
  rule opens and closes exactly at the thresholds; (c) on a simulated panel whose residuals are OU with kappa inside
  the filter the OU strategy has a positive gross P&L.
- Factor neutrality in sample: for the holdings of each strategy on sample dates, the regression of the in-sample
  portfolio return on the 5 factor returns over the window has slopes equal to zero (|slope| < 1e-10 relative).
- Accounting: the P&L recomputed position by position equals the vectorised P&L.
- self_test, --trial (timing only, writes nothing else), two full runs with identical numbers, times excluded.

## Outputs

results/exp32_residual_ltr.csv; LaTeX macros with the prefix Resid (letters only) in manuscript/numbers.json and
numbers.tex.

## References

- Avellaneda, M. and Lee, J.-H. (2010), Statistical arbitrage in the US equities market, Quantitative Finance
  10(7), 761-782 (read in the 2008 working-paper version: thresholds 1.25 / 0.75 / 0.50, kappa > 252/30,
  5 bp per side, centred means).
- Blitz, D., Huij, J., Lansdorp, S. and Verbeek, M. (2013), Short-term residual reversal, Journal of Financial
  Markets 16(3), 477-504.
- Guijarro-Ordonez, J., Pelger, M. and Zanotti, G. (2021), Deep learning statistical arbitrage, arXiv:2106.04028.
- Ledoit, O. and Wolf, M. (2008), Robust performance hypothesis testing with the Sharpe ratio, Journal of
  Empirical Finance 15(5), 850-859.
- Bailey, D. H. and Lopez de Prado, M. (2014), The deflated Sharpe ratio, Journal of Portfolio Management 40(5),
  94-107.
