"""Single source of truth for every parameter. Import from here, never hardcode."""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT       = Path(__file__).resolve().parent
DATA       = ROOT / "data"
RESULTS    = ROOT / "results"
FIGURES    = ROOT / "figures"
MANUSCRIPT = ROOT / "manuscript"
NUMBERS_TEX = MANUSCRIPT / "numbers.tex"

PRICES_PKL = DATA / "prices.pkl"          # built by exp00_prepare_data.py
PRICES_XLSX = DATA / "bloomberg_prices.xlsx"
YIELDS_CSV = DATA / "treasury_yields.csv"     # FRED constant-maturity yields, percent
FUT_PET_XLS = DATA / "PET_PRI_FUT_S1_D.xls"   # EIA, NYMEX petroleum futures, contracts 1-4
FUT_NG_XLS  = DATA / "NG_PRI_FUT_S1_D.xls"    # EIA, NYMEX natural gas futures, contracts 1-4
FX_ZIP      = DATA / "eurofxref-hist.zip"     # ECB euro reference rates, all fixed at the same time each day

# ---------------------------------------------------------------- reproducibility
# The master seed. Every experiment with random draws takes its own stream SEED + k (the *_SEED names below), so
# adding an experiment never changes the draws of an earlier one.
SEED = 73

# ---------------------------------------------------------------- universe & windows
# A window is T_IN trading days in sample followed by T_OUT out of sample. exp01 draws N_WINDOWS of them at random
# (data_io.draw_window). The walk-forward (exp04 onwards) puts step s at the decision day t_s = T_IN + (s - 1) T_OUT:
# estimation on the T_IN days before t_s, evaluation on the T_OUT days from t_s; no day from t_s on enters a decision.
UNIVERSE   = "SPX_last"   # sheet of the Bloomberg workbook
N_ASSETS   = 30           # assets drawn per window
K          = 5            # basket cardinality
T_IN       = 250          # estimation window (trading days)
T_OUT      = 125          # evaluation window (trading days)
N_WINDOWS  = 40

STALE_RUN  = 10           # consecutive zero returns that mark a stretch of stale prices

USE_LOG_PRICES = True     # see exp01: raw prices distort Gamma_0 badly
INCLUDE_CONSTANT = True   # VAR(1) intercept

# ---------------------------------------------------------------- numerator of nu
NU_NUMERATOR = "full"   # "full" = (A G A')[S,S] as in the literature; "block" = A_SS G_SS A_SS' (old behaviour)

# ---------------------------------------------------------------- variance floor (Cuturi & d'Aspremont)
# Floor is NU_FLOOR * median(diag(Gamma_0)) on the subset. 0.0 disables it.
NU_FLOOR = 0.0

# ---------------------------------------------------------------- trading layer (M1: z-score rule)
# The frozen rule of src/backtest.py: z on the Z_LOOKBACK days before t (day t left out), signal at the close of t,
# execution at the close EXEC_DELAY days later; each execution pays COST_BPS on the notional of every leg plus
# COST_FIXED_LEG per leg.
Z_LOOKBACK     = 20        # days in the rolling mean and std of the basket value (Bollinger)
Z_ENTRY        = 2.0       # open a position when Z_ENTRY < |z| <= Z_STOP
Z_EXIT         = 0.0       # close when z comes back to Z_EXIT (0 = the rolling mean)
Z_STOP         = 4.0       # stop loss: close when z moves against the position beyond Z_STOP
EXEC_DELAY     = 1         # execute at the close of the day after the signal (Gatev et al. 2006)
CAPITAL        = 10_000.0  # gross notional per trade, dollars (as in Racz & Fogarasi 2025)
COST_BPS       = 5.0       # proportional cost, one-way, bps of the notional traded on each leg
COST_FIXED_LEG = 1.0       # fixed cost per leg per execution, dollars

# Racz & Fogarasi (2025) band rule: kept only for the M4 comparison
ALPHA_BAND     = 0.05
BAND_REFRESH   = 5

# ---------------------------------------------------------------- walk-forward (exp04)
WF_UNIVERSES = 5          # random universes of N_ASSETS series, complete over the whole sample
WF_RANDOM    = 100        # random supports per step, traded alongside the best
WF_SEED      = SEED + 4   # own stream, so the sequences of exp01-exp03 do not change

# ---------------------------------------------------------------- simulated panels (exp02, exp05)
SIM_VOL    = 0.015        # daily std of the log-price increments
SIM_DRIFT  = 0.0          # daily mean of the log-price increments
SIM_PRICE0 = 100.0        # every series starts from log(SIM_PRICE0)

PLANTED_HALF_LIVES = [0.5, 1, 1.5, 2, 3, 5, 10, 20]   # days, half-life of the planted basket
PLANTED_REPS       = 20
PLANTED_SEED       = SEED + 5   # own stream

# ---------------------------------------------------------------- graph stability (exp06)
GRAPH_SEED = SEED + 6     # own stream for the random-walk reference

# ---------------------------------------------------------------- sector universes (exp07)
SECTOR_SHEETS = {          # sheet -> short name (letters only: it goes into macro names)
    "SX6E_last": "utilities", "SX7E_last": "banks", "SX8E_last": "technology",
    "SXEE_last": "energy", "SXNE_last": "industrials", "SX5E_last": "eurostoxx",
}
SECTOR_NOISE_PANELS = 5   # random-walk panels per sheet, same size as the data
SECTOR_SEED = SEED + 7    # own stream

# ---------------------------------------------------------------- surrogate dataset (exp08)
DATASET_MAX_ALL = 6000    # take every support when a universe has at most this many
DATASET_RANDOM  = 5000    # otherwise: this many random supports ...
DATASET_TOP     = 500     # ... plus the best by in-sample nu, without duplicates
DATASET_SEED    = SEED + 8   # own stream

# ---------------------------------------------------------------- dataset diagnostics, baselines (exp09, exp10)
DIAG_SEED            = SEED + 9   # own stream: null draws, reliability sample, noise family, exp10 models
DIAG_NULL_REPS       = 200        # asset-level noise draws for the univariate null
DIAG_RELIABILITY_N   = 300        # random candidates per step for the split-half reliability
DIAG_NOISE_UNIVERSES = 2          # universes of independent random walks in the noise family

BASE_FIRST_TEST_STEP = 11         # first test step; training on every step before it
BASE_TOP_K           = 100        # precision@K
LGBM_PARAMS = dict(               # fixed in advance, no tuning
    objective="lambdarank", num_leaves=31, learning_rate=0.05, min_child_samples=500,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=DIAG_SEED,
    deterministic=True, force_col_wise=True, verbose=-1,
)
LGBM_ROUNDS = 300

# ---------------------------------------------------------------- target reliability (exp11)
REL_SEED     = SEED + 10          # own stream
REL_N        = 300                # random candidates per step
REL_HORIZONS = (125, 250, 500)    # days after t; split in two halves
REL_VR_LAG   = 10                 # variance ratio lag

# ---------------------------------------------------------------- robustness checks (exp13)
ROBUST_SEED   = SEED + 11         # own stream; each part takes its own child
ROBUST_REPS   = 200               # E: repetitions of the AR(1) calibration
ROBUST_SERIES = 300               # E: AR(1) series per repetition
ROBUST_BANDS  = ((1, 3), (2, 6), (3, 10), (5, 30), (10, 40), (20, 60), (15, 20))   # E: half-life ranges
ROBUST_TOP_HORIZONS = (125, 250)  # B: horizons for the top-500 by nu
ROBUST_GRID_N = (10, 20, 30)      # A: universe sizes
ROBUST_GRID_T_IN = (250, 500, 1000)          # A: estimation windows
ROBUST_GRID_HALF_LIVES = (1, 2, 3, 5, 10, 20)
ROBUST_GRID_REPS = 20

# ---------------------------------------------------------------- Treasury positive control (exp14)
TSY_START = "2005-01-03"           # same period as the equity panel
TSY_END   = "2025-11-20"
TSY_SEED  = SEED + 12              # own stream for the random-walk reference
TSY_NOISE_PANELS = 5
TSY_SMALL_K = 3                    # second cardinality, stability only
TSY_SMALL_K_HORIZONS = (125, 250)

# ---------------------------------------------------------------- long estimation windows (exp15)
LONG_SEED      = SEED + 13        # own stream: the 10-asset universes and the random candidates
LONG_T_INS     = (250, 500, 1000) # estimation windows; shared steps are those with t >= max
LONG_N_SMALL   = 10               # assets in the small S&P 500 universes
LONG_UNIVERSES = 5

# ---------------------------------------------------------------- Treasury, deeper (exp16)
TSY2_SEED  = SEED + 14             # own stream: univariate null, random model
TSY_SHORT  = ("DGS1MO", "DGS3MO", "DGS6MO")                         # dropped in variants a and c
TSY_ZLB    = (("2009-01-01", "2015-12-31"), ("2020-01-01", "2021-12-31"))  # zero-rate years
TSY2_HORIZONS = (125, 250)

# ---------------------------------------------------------------- surrogate on the simulator (exp17)
SIMSUR_SEED      = SEED + 15       # own stream; train, test and candidates take their own children
SIMSUR_LEVELS    = (250, 1000, None)   # regime length: how long the planted structure lasts
SIMSUR_STEPS     = 24              # steps per universe: T_IN + T_OUT * SIMSUR_STEPS days
SIMSUR_TRAIN     = 16              # training universes per level
SIMSUR_TEST      = 8               # test universes per level
SIMSUR_HALF_LIFE = (3, 10)         # days, log-uniform per universe
SIMSUR_RANDOM    = 1000            # random candidates per step
SIMSUR_TOP       = 300             # plus the best by nu, plus the planted support
SIMSUR_LONG_HORIZONS = (250, 500)  # longer label horizons, evaluation only

# ---------------------------------------------------------------- GNNs on the simulator (exp18)
GNN_SEED = SEED + 16               # own stream: training seeds, permutation test
GNN_PARAMS = dict(                 # fixed before looking at the test set
    lr=1e-3, weight_decay=1e-4, dropout=0.1, batch=8, max_epochs=100, patience=10,
    hidden=64, layers=2, heads=4, seeds=3, val_universes=4,
)
GNN_COINT_SCALE = 1.0              # coint edge weight: logistic((-t - |EG 5% critical|) / scale), in [0, 1]

# ---------------------------------------------------------------- transfer from the simulator to real data (exp19)
TRANSFER_SEED   = SEED + 17        # own stream: the random reference scores
TRANSFER_LEVELS = (1000, None)     # simulator levels of the transfer model (every universe, both splits)
TRANSFER_WORSE  = 1.5              # rank features "much worse" if the planted median rank > this x exp17's lgbm_truth

# ---------------------------------------------------------------- robustness to K and to the universe (exp20)
CARD_SEED          = SEED + 18     # own stream: random supports, noise panels, seed assets
CARD_KS            = (3, 4, 5, 6)  # basket cardinalities, on exp01's windows
CARD_BLOCK         = 50_000        # supports per block when enumerating (K = 6: 593,775)
CARD_TRIAL_WINDOWS = 2             # --trial: windows timed
CARD_K6_WINDOWS    = 20            # --short-k6: windows for K = 6 if the full run is too long

# ---------------------------------------------------------------- selection by half-life band (exp21)
BAND_SEED   = SEED + 19            # own stream: the random candidates only
BAND_EDGES  = (0, 1, 2, 5, 10, 20, 50)          # days of in-sample half-life: bands [a, b), the last open
BAND_RULES  = ((5, 20), (2, 10), (10, 30))      # bands of the selection rule, [a, b)
BAND_FACTOR = 2.0                  # out-of-sample half-life "kept" if within this factor of the in-sample one

# ---------------------------------------------------------------- trading on the Treasury curve (exp22, src/rates.py)
RATES_DV01      = 100.0            # dollars per basis point of basket value, one unit of position
RATES_COST_BP   = 0.5              # basis points of yield per leg per execution
RATES_COST_GRID = (0.25, 1.0)      # robustness of the cost
TSYTRADE_SEED   = SEED + 20        # own stream: the random supports only
TSYTRADE_FLY    = (("DGS2", -0.5), ("DGS5", 1.0), ("DGS10", -0.5))   # textbook 2-5-10 butterfly, then unit norm

# ---------------------------------------------------------------- energy futures curve (exp23, data_io.load_futures)
FUT_SERIES = {                     # short name -> (file, sheet, EIA source keys of contracts 1-4)
    "wti":  ("pet", "Data 1", ("RCLC1", "RCLC2", "RCLC3", "RCLC4")),
    "rbob": ("pet", "Data 3", tuple(f"EER_EPMRR_PE{k}_Y35NY_DPG" for k in range(1, 5))),
    "ho":   ("pet", "Data 4", tuple(f"EER_EPD2F_PE{k}_Y35NY_DPG" for k in range(1, 5))),
    "ng":   ("ng",  "Data 2", ("RNGC1", "RNGC2", "RNGC3", "RNGC4")),
}
FUT_START, FUT_END = "2005-10-03", "2024-04-05"   # RBOB starts; EIA stops publishing futures after April 5, 2024
FUT_ROLL_RULE = {"wti": "cl", "rbob": "month_end", "ho": "month_end", "ng": "ng"}   # data_io.calendar_rolls
ENERGY_SEED         = SEED + 21    # own stream: noise panels, random supports
ENERGY_COST_BPS     = 2.0          # proportional cost per side, bp of notional (one or two ticks)
ENERGY_COST_FIXED   = 2.0          # dollars per leg per execution
ENERGY_COST_GRID    = (1.0, 5.0)   # robustness of the proportional cost
ENERGY_TRIAL_STEPS  = 3            # --trial: steps timed
ENERGY_KS           = (5, 3)       # cardinalities of part A (trading: K)
ENERGY_HORIZONS     = (125, 250)   # split-half horizons of part A

# ---------------------------------------------------------------- final comparison, same out-of-sample layer (exp24)
FINAL_SEED        = SEED + 22      # own stream: random series, SA moves, ELM hidden layer, GNN seeds, checks
FINAL_ELM_HIDDEN  = 20             # ELM: sigmoid hidden units with fixed random weights
FINAL_ELM_RIDGE   = 1e-3           # ELM: ridge on the output weights
FINAL_ELM_GAP     = 0.008          # "far": greedy nu above the exhaustive minimum by more than this
FINAL_SA_ITERS    = 3000           # simulated annealing: moves (swap one asset in, one out)
FINAL_SA_T0       = 0.05           # temperature at the first move, geometric down to ...
FINAL_SA_T1       = 1e-4           # ... this at the last
FINAL_GNN_EVERY   = 5              # retrain the GNNs every this many test steps (1 = every step, as exp10:
                                   # estimated 134 min in all; 5: 59 min)
FINAL_GNN_VAL     = 2              # the last steps of the training window used for early stopping
FINAL_CHECK_N     = 20             # exp08 candidates recomputed from scratch as a check

# ---------------------------------------------------------------- denoising, variance floor, overfitting (exp25)
DENOISE_SEED      = SEED + 23      # own stream: the supports drawn for the check of the cleaned nu
DENOISE_FLOOR_QS  = (0.25, 0.50, 0.75)   # variance floor: quantile of the in-sample variance of all supports
DENOISE_PLANTED_HALF_LIVES = (1, 1.5, 2, 3, 5)   # part B, a subset of PLANTED_HALF_LIVES (exp05's draws)
DENOISE_PLANTED_FLOOR_Q    = 0.50  # the floor of part B
DENOISE_CHECK_N   = 20             # supports whose cleaned nu is recomputed with scipy as a check

# ---------------------------------------------------------------- natural experiment on exchange rates (exp26, data_io.load_ecb_fx)
FX_START        = "1999-01-04"     # first ECB reference rate
FX_MIN_COVERAGE = 0.99             # a currency is kept if it has a rate on this share of the days
FX_EXCLUDE      = {"HKD": "pegged to the US dollar, the numeraire: almost constant"}
FX_FIXED_SHARE  = 0.50             # fixed to the euro: its most frequent EURX value on at least this share of days
                                   # (BGN 80%, EEK 100%; DKK, pegged inside a band, 0.7%)
FX_PAIRS = {                       # pegs and floors against the euro: first and last day in force (None = whole sample)
    "DKK": (None, None),                         # ERM II
    "CHF": ("2011-09-06", "2015-01-14"),         # SNB minimum of 1.20 CHF per EUR, abandoned on 2015-01-15
    "CZK": ("2013-11-07", "2017-04-05"),         # CNB minimum of 27 CZK per EUR, abandoned on 2017-04-06
}
FX_UNIVERSES = {"U1": (), "U2": ("DKK",), "U3": ("DKK", "CHF", "CZK")}   # currencies left out of each universe
FX_SEED         = SEED + 24        # own stream: random supports, noise panels
FX_NOISE_PANELS = 5                # random-walk panels per universe, same size

# ---------------------------------------------------------------- deflated nu: White's reality check on the minimum (exp27)
DEFL_SEED          = SEED + 25     # own stream: noise universes of the simulator, the resamplings
DEFL_B_LARGE       = 19            # replicas where the supports are more than DEFL_B_CUTOFF ...
DEFL_B_SMALL       = 99            # ... and elsewhere
DEFL_B_CUTOFF      = 25_000
DEFL_ALPHA         = 0.05          # the basket beats chance if p <= this
DEFL_HALF_LIVES    = (1, 2, 3, 5)  # planted universes of exp05 (its draws)
DEFL_NOISE_UNIVERSES = 20          # pure random-walk universes, the level of the test

# ---------------------------------------------------------------- dual-class pairs as planted baskets (exp28, data_io.load_dual_class)
DUAL_DIR   = DATA / "dual_class"   # Yahoo Finance daily prices (yfinance), one CSV per ticker
DUAL_PAIRS = {                     # pair -> (class A, class B, first day used: None = whole panel)
    "BRK": ("BRK-A", "BRK-B", None), "LEN": ("LEN", "LEN-B", None), "HEI": ("HEI", "HEI-A", None),
    "MOG": ("MOG-A", "MOG-B", None), "BF": ("BF-A", "BF-B", None), "GEF": ("GEF", "GEF-B", None),
    "GOOG": ("GOOGL", "GOOG", "2014-04-03"),   # before it Yahoo back-fills GOOG with the same pre-split shares
    "NWS": ("NWSA", "NWS", "2013-06-19"), "FOX": ("FOXA", "FOX", "2019-03-13"),
}
DUAL_IN_PANEL = {                  # the names of the panel that are classes of a pair
    "BRK": ("BERKSHIRE HATH-B",), "LEN": ("LENNAR CORP-A",), "BF": ("BROWN-FORMAN -B",),
    "GOOG": ("ALPHABET INC-A", "ALPHABET INC-C"), "NWS": ("NEWS CORP-CL A", "NEWS CORP-CL B"),
    "FOX": ("FOX CORP - A", "FOX CORP - B"), "HEI": (), "MOG": (), "GEF": (),
}
DUAL_FIXES = {                     # Yahoo errors fixed (the preregistered rule: fixed when unambiguous)
    "BF-A": (("2018-02-07", 1.339),),   # a spurious 1.339 "split" on class A only (the real one, 5:4 on both
}                                       # classes, is on 2018-03-01): prices before the date times 1.339
DUAL_TRAIN_PAIRS = ("BRK", "LEN", "HEI", "MOG")       # preregistered (results/exp28_preregistration.md)
DUAL_TEST_PAIRS  = ("BF", "GEF", "GOOG", "NWS", "FOX")
DUAL_SEED        = SEED + 26       # own stream: assignment, replaced titles, candidates, GNN seeds
DUAL_CANDIDATES  = 10_000          # random supports per window for the surrogate
DUAL_VAL_WINDOWS = 4               # the last training windows, for the GNNs' early stopping

# ---------------------------------------------------------------- the dual-class pair traded on its own (exp29)
PAIR_SEED     = SEED + 27          # own stream: the random pairs of the reference
PAIR_RANDOM   = 100                # random pairs per window (never the dual-class one)
PAIR_BEST_GNN = "gat"              # preregistered: ties GCN on the first candidate (90%), higher precision in the first 10

# ---------------------------------------------------------------- learned pre-selection, pilot (exp30)
AMORT_SEED          = SEED + 28    # own stream: new universes, test A draws, random pre-selections, SA, random supports
AMORT_TRAIN_STEPS   = (1, 20)      # exp04's steps for the training labels (first and last)
AMORT_TEST_STEPS    = (22, 41)     # step 21 left out as a buffer: the windows overlap
AMORT_TRAIN_UNIVERSES = 20         # exp04's WF_UNIVERSES plus new ones, N_ASSETS assets each
AMORT_KEEP          = 30           # assets kept by a pre-selection, then exact search on C(30, K)
AMORT_TOP_SHARE     = 0.01         # node label: frequency in this best share of the supports
AMORT_A_N           = 60           # test A: assets per universe (every support enumerated)
AMORT_A_WINDOWS     = 10           # test A: windows drawn among the test steps
AMORT_RANDOM_SEEDS  = 10           # random pre-selections per window
AMORT_OOS_RANDOM    = 100          # random supports of the out-of-sample reference
# Test B's normalised regret (f - f*) / (f_med - f*): f* the best known (every method and the long SA), f_med the
# median of AMORT_B_RANDOM random supports (results/exp30_preregistration.md)
AMORT_B_RANDOM      = 10_000       # test B: random supports for the median of the regret
AMORT_SA_SECONDS    = (9, 60)      # SA budgets, turned into moves by --trial (AMORT_SA_MOVES)
AMORT_SA_LONG_RESTARTS = 3         # test B's best known: restarts with the moves of 60 s each
AMORT_SA_MOVES      = {            # (objective, N) -> (moves in 9 s, moves in 60 s), measured by --trial on 2026-10-23
    ("gmv", 60): (92_193, 614_623), ("spread", 60): (37_627, 250_847), ("nu", 60): (21_089, 140_593),
    ("gmv", 345): (30_024, 200_159), ("spread", 345): (39_161, 261_072),
}
AMORT_TIE           = 1e-12        # same objective value within this: a tie, half a win
AMORT_CHECK_N       = 200          # random supports for the direct-computation check

# ---------------------------------------------------------------- residual statistical arbitrage, pilot (exp32)
# The US holidays of the file (every price unchanged) are dropped, so t + 1 is the next trading day. Weights decided
# with the information at the close of t are traded at the close of t + 1 and earn the returns of t + 2.
RESID_SEED          = SEED + 29    # own stream: LightGBM, the random walks and simulated panels of the checks
RESID_WINDOW        = 250          # days of returns for the PCA and the factor regression
RESID_FACTORS       = 5            # principal components (eigenportfolios as in Avellaneda-Lee)
RESID_OU_DAYS       = 60           # AR(1) on the cumulative residual of the last 60 days (Avellaneda-Lee)
RESID_KAPPA_MIN     = 252 / 30     # open only if the mean-reversion time is under 30 days
RESID_S_OPEN        = 1.25         # open short above +1.25, long below -1.25
RESID_S_CLOSE_SHORT = 0.75         # close a short below +0.75
RESID_S_CLOSE_LONG  = 0.50         # close a long above -0.50
RESID_REV_DAYS      = (5, 20)      # residual reversal: main and variant
RESID_LAGS          = 30           # cumulative residuals among the features
RESID_HORIZON       = 5            # label: residual return from the close of t + 1 to the close of t + 6
RESID_EMBARGO       = 6            # training dates s <= t_r - 6
RESID_REFIT         = 63           # trading days between refits
RESID_TRAIN_DAYS    = 756          # at least 3 years of training dates before the first day compared
RESID_DECILE        = 34           # names per side: the decile of 345, int(round(34.5))
RESID_COSTS         = (2.0, 5.0, 10.0)   # bp per side on the notional traded
RESID_COST_MAIN     = 5.0
RESID_SPLIT         = "2016-01-01" # sub-periods: before and from
RESID_FROM          = "2010-01-01" # prediction 1: "after 2009"
RESID_STOP_MARGIN   = 0.3          # stopping rule: Sharpe(model) > max(OU, reversal 5) + 0.3 ...
RESID_STOP_MIN      = 0.5          # ... and > 0.5 (net at 5 bp, annualised)
RESID_YEAR          = 252          # trading days per year once the holidays are dropped

# ---------------------------------------------------------------- replication of Guijarro-Ordonez, Pelger, Zanotti, stage 1 (exp33)
REPL_SEED        = SEED + 30       # own stream: network initialisation and dropout, simulated panels of the checks
REPL_END         = "2016-12-31"    # stage 1: nothing after this date enters any computation
REPL_CORR_DAYS   = 252             # PCA on the correlation of the last 252 days (paper III.B)
REPL_BETA_DAYS   = 60              # loadings by OLS on the last 60 days (paper III.B)
REPL_FACTORS     = 5
REPL_LOOKBACK    = 30              # cumulative residuals of the last 30 days (LKB)
REPL_TRAIN_DAYS  = 1000            # rolling training window (WDW)
REPL_REFIT       = 125             # refit every 125 days (RTFQ)
REPL_BATCH       = 125             # temporal batches of 125 days, all stocks (BTCH)
REPL_EPOCHS      = 100             # EPCH
REPL_LR          = 1e-3            # Adam (LR, OPT)
REPL_SEEDS       = 3               # per network; the paper names none
REPL_OU_THRESH   = 1.25            # c_thresh (paper App. B.B)
REPL_OU_CRIT     = 0.25            # c_crit, minimum R^2 of the AR(1)
REPL_CNN_FILTERS = 8               # D
REPL_CNN_SIZE    = 2               # Dsize
REPL_HEADS       = 4               # ATT
REPL_HIDDEN      = 16              # HDN = 2D
REPL_DROPOUT     = 0.25            # DRP, also in the Fourier FFN
REPL_FFN_HIDDEN  = (16, 8, 4)      # Fourier+FFN hidden layers (paper App. C.A)
REPL_WORKERS     = 3               # worker processes for the network jobs
REPL_THREADS     = 5               # torch threads per process, fixed so that two runs give identical numbers
# Timing (a), the paper's: weights decided at t - 1 applied to the return of t. Timing (b): the same weights applied
# to the return of t + 1, one more day of delay.
REPL_R1_MARGIN   = 0.5             # R1: Sharpe(CNN+Trans) - Sharpe(OU) >= 0.5, timing (a)
REPL_R2_MIN      = 1.0             # R2: R1 and Sharpe(CNN+Trans) >= 1.0 with timing (b)
REPL_PAPER       = {               # Table I, PCA K = 5, 2002-2016, no costs: (SR, mu, sigma)
    "cnn": (3.36, 0.143, 0.042), "fourier": (1.98, 0.124, 0.063), "ou": (0.73, 0.044, 0.061)}
# addendum (exp33b), descriptive, decided after the results
REPL_REV_DAYS    = (5, 20)         # residual reversal on the cumulative residual of the last 5 and 20 days
REPL_COSTS_BP    = (0.0, 0.5, 1.0, 2.0, 5.0)   # bp per side on the notional traded, ||w_t - w_t-1||_1
REPL_SUBSETS     = (100, 200)      # random sub-universes for the dependence of mu and sigma on N
REPL_PAPER_EW    = {               # Table A.VI, 2002-2016: equally weighted residuals (PCA K = 5) and stocks (K = 0)
    "resid": (0.93, 0.007, 0.007), "stocks": (0.52, 0.112, 0.214)}

# ---------------------------------------------------------------- cost-aware CNN+Transformer, verification on 2017-2025 (exp34)
COST_TC          = 2e-4            # in the objective: 2 bp per side per unit of turnover ||w_t - w_t-1||_1 (stock space)
COST_SHORT       = 1e-4            # in the objective: the paper's short cost, 1 bp a day on ||min(w_t, 0)||_1
COST_TEST_START  = "2017-01-01"    # test: first trading day of 2017 to the end of the panel (2025-11-20)
COST_BANDS       = (1, 2, 5, 10, 20)   # no-trade band: stock weights recomputed every k days, k chosen on 2010-2016
COST_RULE_BP     = 2.0             # the rule: net at 2 bp per side, timing (a)
COST_LEVELS_BP   = (0.0, 0.5, 1.0, 2.0, 5.0)
COST_MIN_SHARPE  = 0.5             # success: net Sharpe of the cost-aware CNN >= 0.5 ...
COST_MARGIN      = 0.3             # ... and >= best banded rule + 0.3
COST_REPRO_REFITS = 2              # reproducibility: the first 2 refits of the cost-aware chain (2010) of one seed repeated
COST_CHECK_TC    = 2e-3            # self_test only: 20 bp, so that costs matter on a synthetic panel with gross Sharpe ~25
COST_LAMBDAS     = (1.0, 0.5, 0.3, 0.2, 0.1, 0.05)   # amendment 2: traded w_t = (1 - l) w_t-1 + l w_hat_t, l chosen on 2010-2016
COST_SEQUENTIAL  = True            # amendment 2: exact sequential training; False = the paper's epoch-lag approximation
COST_MAX_HOURS   = 11              # amendment 2: above this estimate, the paper's approximation instead

# ---------------------------------------------------------------- pairs trading with a learned filter (exp35)
# Timings here: a position signalled at the close of t is held from the close of t + 1 in (b), from the close of t
# in (a). A day on which every price present is unchanged (a holiday) is dropped.
PAIRSML_SEED       = SEED + 31     # own stream: random pairs, LightGBM, synthetic panels of the checks
PAIRSML_FORM_MONTHS  = 12          # formation: the 12 calendar months before the first trading month (Gatev et al., sec. 2)
PAIRSML_TRADE_MONTHS = 6           # trading: that month and the next 5; a new cohort every month
PAIRSML_TOP        = 50            # pairs with the smallest distance kept (Gatev et al.: 20; declared deviation)
PAIRSML_OPEN_SD    = 2.0           # open when |spread| > 2 formation standard deviations
PAIRSML_COSTS      = (0.0, 1.0, 2.0, 5.0)   # bp per side on the notional traded
PAIRSML_COST_MAIN  = 2.0           # the rule's cost; also the cost of the filter's label
PAIRSML_BORROW     = (0.005, 0.025)          # annual borrowing fee on the short side, reported only
PAIRSML_RESID_DAYS = 20            # cumulative factor residual of each leg (features, weights)
PAIRSML_VOL_DAYS   = 20            # realised volatility of the equally weighted portfolio (feature)
PAIRSML_STOP_MULT  = 2.0           # label only: stop when |spread| reaches 2 x its value at the signal
PAIRSML_EMBARGO    = 5             # training labels resolved at least 5 trading days before the monthly refit
PAIRSML_MIN_TRAIN  = 500           # evaluation from the first month whose refit has >= 500 resolved labels
PAIRSML_LEG_MIN    = 0.25          # variants 6-7: each leg between 25% and 75% of the pair's gross capital (2)
PAIRSML_COINT_P    = 0.05          # variant 4: Engle-Granger p-value below this
PAIRSML_SPLIT      = "2017-01-01"  # sub-periods: before and from
PAIRSML_MIN_SHARPE = 0.5           # success: net Sharpe of variant 7 >= 0.5 ...
PAIRSML_MARGIN     = 0.3           # ... and >= the best of variants 1-4 + 0.3 (timing b, 2 bp, committed capital)
PAIRSML_LGBM = dict(               # fixed in advance, no tuning (exp10's min_child_samples = 500 would allow no split
    objective="binary", num_leaves=15, learning_rate=0.05, min_child_samples=50,   # on the first 500 labels)
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=PAIRSML_SEED,
    deterministic=True, force_col_wise=True, num_threads=4, verbose=-1,
)
PAIRSML_ROUNDS     = 200
PAIRSML_LOGIT_C    = 1.0           # logistic regression (comparison only): L2, standardised features

# ---------------------------------------------------------------- exp35's design on European stocks (exp36)
PAIRSEU_SEED      = SEED + 32      # own stream: European random pairs, the extra checks (LightGBM: exp35's parameters)
PAIRSEU_SHEETS    = ("SX5E_last", "SX6E_last", "SX7E_last", "SX8E_last", "SXEE_last", "SXNE_last")   # merged, a stock once
PAIRSEU_HOLIDAY   = 0.90           # a day dropped when at least 90% of the stocks with a return on it have a zero return
PAIRSEU_VOL_DAYS  = 252            # variant 9: enter if the 20-day volatility is above its median of the 252 days before
PAIRSEU_Z         = 1.959963984540054   # two-sided 95% interval of D

# formatting
# False: decimal point and a protected thousands comma {,} in numbers.tex (src/reporting.py); True: decimal comma
DECIMAL_COMMA = False      
