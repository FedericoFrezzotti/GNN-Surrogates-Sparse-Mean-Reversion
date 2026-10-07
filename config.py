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

# ---------------------------------------------------------------- variance floor (Cuturi & d'Aspremont)
# Floor is NU_FLOOR * median(diag(Gamma_0)) on the subset. 0.0 disables it.
NU_FLOOR = 0.0

# ---------------------------------------------------------------- trading layer
COST_BPS_PER_LEG = 5.0    # one-way, per leg; a round trip on K assets pays 2*K
ALPHA_BAND       = 0.05   # Racz & Fogarasi (2025), eq. 20-21
BAND_REFRESH     = 5      # days

# ---------------------------------------------------------------- formatting
DECIMAL_COMMA = True      # thesis is written in Italian
