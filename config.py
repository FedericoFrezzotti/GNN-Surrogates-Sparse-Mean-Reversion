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

# ---------------------------------------------------------------- reproducibility
SEED = 73

# ---------------------------------------------------------------- universe & windows
UNIVERSE   = "SPX_last"   # sheet of the professor's file
N_ASSETS   = 30           # assets drawn per window
K          = 5            # basket cardinality
T_IN       = 250          # estimation window (trading days)
T_OUT      = 125          # evaluation window (trading days)
N_WINDOWS  = 8

USE_LOG_PRICES = True     # see exp01: raw prices distort Gamma_0 badly
INCLUDE_CONSTANT = True   # VAR(1) intercept

# ---------------------------------------------------------------- numerator of nu
NU_NUMERATOR = "full"   # "full" = (A G A')[S,S] as in the literature; "block" = A_SS G_SS A_SS' (old behaviour)

# ---------------------------------------------------------------- variance floor (Cuturi & d'Aspremont)
# Floor is NU_FLOOR * median(diag(Gamma_0)) on the subset. 0.0 disables it.
NU_FLOOR = 0.0

# ---------------------------------------------------------------- trading layer (M1: z-score rule)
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

# formatting
DECIMAL_COMMA = False      
