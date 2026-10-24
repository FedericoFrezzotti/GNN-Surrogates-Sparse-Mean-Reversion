# exp35 - Pairs trading with a learned filter on the divergences and leg weights from the market: preregistration

Written 2026-10-24 21:35 (Europe/Rome), before any computation of exp35 on the real data. Committed alone. From this
commit the design does not change; if something cannot be done as written, the run stops and the question goes back to
the author. Seed PAIRSML_SEED = SEED + 31 = 104 (the first free stream).

What was seen of the data before this file: the shape of the sheet SPX_last in data/prices.pkl (503 series, 5,449 rows,
2005-01-03 to 2025-11-20), the year of each series' first price (355 series from 2005, the others from 2006 to 2025, 4
to 11 a year), and that no series has a gap after its first price, ends before 2025-11-20 or has a non-positive price.
No return, pair, signal or result was computed. The code was run only on synthetic panels (the synthetic part of
self_test, below: all checks passed).

## Question

Does a filter learned on the openings of Gatev's rule (meta-labeling: act or pass on each opening), together with leg
weights from each stock's distance from the market, make the distance method profitable after costs on our S&P 500
data, against the simple pair filters of the literature?

## Texts read

- Gatev, Goetzmann, Rouwenhorst, "Pairs Trading: Performance of a Relative-Value Arbitrage Rule", Review of Financial
  Studies 19(3), 797-827, 2006 (GGR). The RFS version was not accessible. Read: Yale ICF Working Paper 08-03, version of
  February 2006, 46 pages. Pages below are those of the working paper, not of the RFS.
- Rad, Low, Faff, "The profitability of pairs trading strategies: distance, cointegration and copula methods",
  Quantitative Finance 16(10), 1541-1558, 2016 (RLF). Read in the publisher's version posted online on 27 April 2016,
  pages 1-18 (= 1541-1558).
- Lopez de Prado, Advances in Financial Machine Learning, Wiley 2018, chapter 3: not accessible (only the table of
  contents: 3.4 "The Triple-Barrier Method", 3.6 "Meta-Labeling"). Read instead: Lopez de Prado, "The 10 Reasons Most
  Machine Learning Funds Fail", Journal of Portfolio Management 44(6), 2018 (LdP), version of 27 January 2018, 21 pages,
  "partly based on the book"; pages below are those of that version.
- Do and Faff, "Does Simple Pairs Trading Still Work?", Financial Analysts Journal 66(4), 2010, and "Are Pairs Trading
  Profits Robust to Trading Costs?", Journal of Financial Research 35(2), 2012: not accessible (CFA Institute members;
  Wiley). Used: their abstracts (IDEAS/RePEc; Wiley Online Library) and RLF's account of them (sec. 2, p. 3; sec. 3,
  p. 4; sec. 4.4, p. 7). No page of theirs is cited.

## Step 0: the sources and exp35

| Item | Source (section, page) | exp35 | Deviation and reason |
|---|---|---|---|
| Periods | GGR sec. 2, p. 10: formation 12 months, trading the next 6; RLF sec. 4, p. 4 | The same, calendar months | None |
| Overlap | GGR sec. 2.3, p. 13-14: a strategy started every month, the six overlapping portfolios averaged (Jegadeesh-Titman); RLF sec. 4, p. 4 | One cohort a month; the daily return is the P&L of all active cohorts over their capital | Daily, not monthly |
| Universe | GGR sec. 2.1, p. 10: CRSP, stocks with a day without trades in the formation excluded; RLF sec. 3, p. 4: also the bottom size decile and prices below $1 ("consistent with Do and Faff (2012)") | The 503 current members in the Bloomberg sheet; in a cohort the stocks with a price on every formation and trading day and no stretch of 10 or more consecutive zero returns in that window (chapter 2's rule) | Survivors; the window includes the trading period (a look-ahead in the universe, declared) |
| Prices | GGR sec. 1.4, p. 8, and sec. 2.1, p. 10: cumulative total return index, dividends reinvested | Bloomberg prices, not adjusted for dividends | Declared limit |
| Distance | GGR sec. 2.1, p. 10: normalised prices, sum of squared deviations, a matching partner for each stock; RLF sec. 4.1, p. 5: all combinations ranked by SSD, "a specific stock can participate in forming more than one pair" | Prices divided by the price of the first formation day; SSD over the formation days; all pairs ranked (RLF) | GGR match each stock with its nearest; we rank all pairs, as RLF and Do-Faff |
| Number of pairs | GGR sec. 2.2, p. 11: top 5, top 20, pairs 101-120 | The 50 with the smallest SSD | Declared: enough openings to train the filter |
| Opening | GGR sec. 2.2, p. 11-12: prices diverge by more than two historical standard deviations, estimated in the formation period; one dollar short the higher, one dollar long the lower | \|spread\| > 2 sd; sd of the formation spread (ddof 1); trading spread = difference of the prices divided by their close of the last formation day (RLF sec. 4.1, p. 5: "at the beginning of the trading period, prices are once again rescaled to $1") | GGR do not say where the trading spread is normalised: RLF's choice |
| Closing | GGR sec. 2.2, p. 12: at the next crossing of the prices, otherwise at the end of the last trading day; RLF sec. 4.1, p. 5: multiple round trips | Closed when the spread is 0 or changes sign; then it may reopen, also the same day in the opposite direction; everything closed at the close of the last trading day | Same-day reversal not discussed by GGR |
| Returns | GGR sec. 2.3, p. 12-13, eq. 2-3: marked to market daily, buy-and-hold weights; committed capital (payoffs / pairs selected) and fully invested (payoffs / pairs that open during the trading period) | Each leg buy and hold from the opening; committed: / pairs the variant may trade; fully invested: / pairs that opened at least once in the cohort's trading period (ex post, as GGR); no compounding, capital 1 per pair | Daily, not compounded monthly |
| Timing | GGR sec. 3.1, p. 15, Table 1 Panel B, p. 34: opened the day following divergence, closed the day following the crossing; their main results | (b), primary: executed at the close of the day after the signal; (a), diagnostic: at the close of the signal | None |
| Costs | GGR sec. 3.3, p. 17-18: the one-day wait implies about 162 bp per round trip per pair (1962-2002); RLF sec. 4.4, p. 7: commissions from Do-Faff (2012), 70 bp in 1962 down to 9 bp, market impact 20 bp from 1989, no explicit short-selling cost for liquid stocks; Do-Faff 2012 (abstract): commissions, market impact, short-selling fees | 2 bp per side on the notional traded (each leg at opening and closing), curve 0 / 1 / 2 / 5 bp; borrowing fee of 0.5% and 2.5% a year on the short side, reported only | Lower than RLF's: large caps 2006-2025, as exp32-34; the curve and the break-even cover the rest |
| Short selling | GGR sec. 3.9, p. 28-30: robust; direct shorting costs for large traders 4-15 bp a year | The fees above | Reported only |
| Simple filters | Do-Faff 2010 (abstract): frequency of zero crossings of the spread as a selection criterion, with industry homogeneity; RLF sec. 4, p. 4-5, and sec. 4.2, p. 5-6: two-step Engle-Granger | Crossings of the mean of the formation spread above the median of the 50 pairs; correlation of the formation daily returns above the median; Engle-Granger p < 0.05 | No industries in our data; the correlation screen is the author's choice |
| Meta-labeling | LdP, Pitfall and Solution 6, p. 9-10: a primary model decides the side, a secondary model whether to act or pass on its opportunities | Primary = GGR's rule; secondary = LightGBM on each opening: take or skip | None |
| Triple barrier | LdP, Solution 5, p. 9: profit-taking and stop-loss barriers and a vertical barrier; the first touched sets the label; path-dependent | Barriers: convergence (the rule's own exit), a stop at 2 x the spread at the signal (label only), the end of the trading period; label = sign of the P&L net of 2 bp | Horizontal barriers in units of the spread, not of volatility |
| Leakage | LdP, Solution 8, p. 12: purging of overlapping labels, an embargo after the test set | Walk-forward: only labels resolved at least 5 trading days before the monthly refit | None |
| Benchmarks | RLF sec. 5.3, p. 11, Table 5, p. 12: 62.5% of distance-method trades converge, 71% profitable (Figure 4, p. 12), converged trades open 21 days on average; GGR Table 2, p. 35: top 5, 2.02 round trips per pair, 3.75 months open | Reported next to ours | - |

## Data and calendar

- data/prices.pkl, sheet SPX_last, all 503 series; prices, simple returns. Holidays: a day on which every price present
  on it and on the day before is unchanged is dropped (exp32's rule, extended to missing values); the number is reported.
- Cohorts: trading starts in month m, from 2006-01 to 2025-11; formation = the trading days of months m-12..m-1, trading
  = months m..m+5. November 2025 ends in the data on the 20th, so it is incomplete: the cohorts whose trading period
  reaches it are cut at 2025-11-20; their positions open on that day are marked to market and not closed (no closing
  cost), excluded from the trade statistics, and their unresolved labels never enter a training set.
- Stocks of a cohort: as in the table. The number per cohort is reported (minimum, median, maximum, first cohort).
- Limits, declared: current members (survivors), which favours convergence: an optimistic result; prices not adjusted
  for dividends (GGR use total returns); the entry rule looks at the trading period (prices present and not stale);
  no sectors, so no industry restriction.

## Factor residuals (features of the filter, weights of variants 6-7)

- exp33's residual_pass extended to missing values, on excess returns over DGS1MO (exp33.risk_free): every day t, PCA on
  the correlation of the standardised excess returns of days t-252..t-1, 5 eigenportfolios v / sd, on the stocks with a
  return on each of those days; loadings by OLS without intercept on the factor returns of days t-60..t-1, for every
  stock with a return on each of those days and on t; eps_t = X_t - beta F_t. Data up to t only. On a complete panel it
  is exp33's residual_pass (self_test).
- Cumulative residual of a stock at t: the sum of eps over t-19..t (missing if any is missing).

## Trading rule (variant 1)

- Spread s_t = P_i,t / P_i,L - P_j,t / P_j,L (i before j in the column order, L the last formation day); sd = standard
  deviation (ddof 1) of the formation spread with prices divided by those of the first formation day.
- Signal at the close of t: flat -> short the spread (short i, long j) if s_t > 2 sd, long the spread if s_t < -2 sd;
  a short spread closes when s_t <= 0, a long one when s_t >= 0; on the same day a position may open in the opposite
  direction if its condition holds.
- Timing (b): the position signalled at t is held from the close of t + 1; (a): from the close of t. Every position is
  closed at the close of the last day of the trading period, and none opens on that day.
- One dollar long and one short at the opening, buy and hold (value P_t / P_open) until the closing.
- Costs: c x notional traded, at the opening (2 dollars, plus the market leg of variants 6-7) and at the closing (the
  current value of each component); every trade pays its own (no netting between trades in the same stock).
- Borrowing fee: fee / 252 x the value of the short positions held overnight (short leg, market leg when short).

## Capital and statistics

- Committed capital (primary): 1 per pair the variant may trade in each active cohort (50; for variants 2-4 the pairs
  that pass the filter). Daily return = P&L of the day of the evaluated cohorts / their committed capital. Fully
  invested (secondary): / the number of pairs of those cohorts that open at least once in their trading period.
- Sharpe = sqrt(252) x mean / sd (population, exp33.perf) of the daily returns; also mu and sigma annualised.
- Turnover = notional traded / committed capital, daily mean; break-even = mean gross daily return / mean daily
  turnover, in bp per side.

## Variants (8)

1. Base.
2. Base on the pairs whose number of crossings of the mean of the formation spread is above the median of the cohort's
   50 pairs. 3. Base on the pairs whose correlation of formation daily returns is above the median. 4. Base on the
   pairs with an Engle-Granger p-value below 0.05 (statsmodels coint: normalised formation price of i on that of j,
   with a constant, ADF lags by AIC). Committed capital of 2-4: the pairs that pass.
5. Base with the learned filter. Every opening of the base rule (a run of the signal path; the same openings in both
   timings) is taken or skipped; a skipped opening leaves the pair flat until the base position would have closed, so
   the trades taken are a subset of the base's, on the same days.
   - Features, all at the close of the signal day t (11): distance (SSD); correlation; crossings; phi (AR(1) of the
     formation spread, OLS with a constant) and the Dickey-Fuller statistic (t of phi - 1, no lags); |s_t| / sd; days
     since the divergence began (trading days since the spread was last zero or on the other side; it is zero at the
     close of the last formation day); the cumulative 20-day residual of the stock to short and of the stock to buy
     (signed); the 20-day realised volatility of the equally weighted portfolio of all stocks with a return each day
     (sd, ddof 1, of its last 20 daily returns); trading days left in the period.
   - Label (timing b, one dollar a leg): three barriers on the signal days after t: convergence (crossing), a stop
     when |s| reaches 2 |s_t| on the same side (label only, not traded), the end of the period; each executed at the
     close of the day after its signal (the end: the last day). Label = 1 if the trade from the close of t + 1 to that
     exit has a P&L > 0 after 2 bp per side on the notional at opening and closing. Resolution day t1 = the exit day.
     An opening that would be executed on the last day has no label (no trade in timing b).
   - Walk-forward: on the first trading day R of every month, LightGBM (binary; 15 leaves, learning rate 0.05, 200
     rounds, min_child_samples 50, feature and bagging fraction 0.8, lambda_l2 1, seed 104, deterministic, 4 threads;
     fixed, no tuning: exp10's min_child_samples of 500 would allow no split on 500 labels) trained on every opening of
     every cohort with t1 <= R - 5 trading days; it scores the openings signalled in that month. Take if the
     probability is above the share of labels equal to 1 in that training set. Also a logistic regression (L2, C = 1,
     training medians for missing values, standardised features), same threshold rule: reported, outside the rule.
6. Base with leg weights, decided at the signal: s_L = |e_L| / (|e_L| + |e_S|) clipped to [0.25, 0.75] (e = cumulative
   20-day residual of the leg to buy, L, and of the leg to short, S; 1/2 if one is missing or both are zero); a_L =
   2 s_L dollars long, a_S = 2 - a_L short; m = a_S - a_L dollars on the equally weighted portfolio of the cohort's
   stocks, long if positive and short if negative, so that long = short in every pair (the author's choice on
   2026-10-24, before this file). Each component buy and hold from the opening; the market leg pays the same costs.
   Reported: mean |m| / 2, the market leg relative to the pair's gross capital.
7. The filter of 5 (LightGBM) with the weights of 6: the primary variant.
8. 50 random pairs per cohort among the same stocks (seed (104, 8, cohort)), the same rule with the sd of their own
   formation spread.

## Evaluation period

The same for all variants: from the first month M whose refit has at least 500 labels (t1 <= R - 5) to the end of the
data (2025-11-20). Only the cohorts that start trading in M or later are evaluated, with daily returns from the first
trading day of M (in its first five months fewer than six cohorts are active). The date is reported. Sub-periods:
before 2017-01-01 and from 2017-01-01.

## Rule (variant 7, timing b, 2 bp, committed capital)

Success if the net Sharpe of variant 7 is >= 0.5 AND exceeds by at least 0.3 the best net Sharpe among variants 1-4
(same measure). Also reported: exp32's Ledoit-Wolf HAC test between 7 and the best of 1-4 and between 7 and 8; Sharpe
by year and sub-period; turnover; mean trade duration; share of trades not converged (closed at the end of the period);
share of trades profitable after 2 bp; break-even; for the filter, the out-of-sample AUC (LightGBM and logistic, on the
labelled openings of the evaluated cohorts) and the share of openings skipped. All of them for both timings, costs
0 / 1 / 2 / 5 bp, both capital measures and the two borrowing fees.

## Predictions (the author's, as written)

- Base, net at 2 bp, timing (b): between -0.3 and 0.3; better before 2017 than after.
- The learned filter raises the share of profitable trades by 2-6 points (variant 5 against 1, timing b, 2 bp); AUC
  between 0.52 and 0.60.
- Variant 6 alone changes the Sharpe by no more than +-0.2 (against 1).
- P(success) about 10-15%.

## self_test

1. Synthetic cointegrated pairs (20 pairs sharing a random walk, each stock with an OU deviation of half-life 5 days,
   plus 20 random walks): the base gains, gross Sharpe > 1 in both timings; 40 independent random walks: within +-2
   standard errors of zero.
2. No look-ahead on the real panel (60 random stocks of the 503, up to mid-2009, 10 pairs a cohort): the prices after
   2008-06-16 multiplied by an unrelated random walk, the stocks of each cohort fixed; no decision at t changes (signal
   paths up to t; features, leg weights and filter probabilities of the openings up to t within 1e-9 relative; labels
   resolved by t). A deliberate one-day error (day t decided on the spread of t + 1) must be detected.
3. Filter on pure-noise features (synthetic panel with half-lives of 3 and 300 days, so that some divergences do not
   converge): the share of profitable trades not higher than the base's by more than 2 standard errors (one-sided), AUC
   not above 0.5 + 2 null standard deviations. Reported: the AUC with the real features and with the true half-life as
   a feature.
4. The daily P&L recomputed trade by trade (values updated day by day) equals the vectorised one within 1e-12; also in
   every full run, on all trades.
5. The residuals equal exp33's residual_pass on a complete panel within 1e-12.

Synthetic part, already run: cointegrated pairs 7.69 (a) and 6.76 (b); random walks -0.24 (2 se 0.83); noise AUC 0.509
(bound 0.528), gain in profitable trades -0.56 points (2 se 1.05); P&L gap 9e-15; residuals 1e-15.

## Execution

- --trial first, for the times; if a full run exceeds 6 hours, stop and ask the author before launching it.
- Two full runs with identical numbers (md5 of the CSVs).
- Outputs: experiments/exp35_pairs_filter.py; results/exp35_summary, _years, _rules, _cohorts, _fits (csv) and _trades,
  _events, _daily (parquet), not committed; LaTeX macros with the prefix Pairsml (letters only), no existing macro
  changed; a block in config.py; one commit; no push.
