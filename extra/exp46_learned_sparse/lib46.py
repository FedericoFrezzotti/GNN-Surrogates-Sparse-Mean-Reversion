"""exp46 (extra, post-thesis): data, state features, simulator, path signature,
the sparse book and the statistics. No torch here (nets46.py).

Day convention: X[d] is the excess return of day d (close d-1 to close d), X[0]
NaN. A decision taken at the close of day t uses data up to and including day
t (features F[t]); its holdings H_t earn X[t+1] in timing (a), X[t+2] in timing
(b) (executed at the close of t+1) and the open-to-open return of t+1 -> t+2 in
timing (c). In exp34's convention (H for "day d", decided at the close of d-1)
this is d = t + 1.
"""
import sys
sys.dont_write_bytecode = True

import pathlib, hashlib, importlib.util, subprocess, math, time
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TAG = "consegna-17-11"
YEAR = 252
K_MAIN = 5                       # names per side
BANDS = (0, 5, 10, 25, 50)       # rank band B
HORIZONS = (1, 5, 10, 20)        # arm A target horizon H
COST_BP = 2.0                    # bp per side on the daily turnover
BORROW = 0.005                   # annual fee on the short side
BETA_DAYS = 250                  # beta window, against the equally weighted portfolio
BETA_MIN = 0.2                   # below this on a side: dollar-neutral that day
N_NB = 10                        # graph neighbours
GRAPH_EVERY = 21                 # trading days between graph recomputations
LONG_WIN = 250                   # AR(1) 250, VR, graph correlation
FIRST_RESIDUAL = 253             # exp33 Spec().first_residual (corr_days + 1)
T0 = FIRST_RESIDUAL + LONG_WIN - 1   # 502: first day with every feature
NB_LOOKBACK = LONG_WIN + GRAPH_EVERY - 1  # residual days a feature of day t can read: t-269 .. t
ZCLIP = 5.0                      # cross-sectional z-scores clipped at +-5
SIM_YEAR = 252                   # simulated year
SEED46 = 46                      # every stream: SeedSequence([cfg.SEED, SEED46, ...])

OWN_COLS = ([f"path{l:02d}" for l in range(30)]
            + ["c5", "c20", "c60", "ar60", "ar250", "vr5", "vr20", "relvol"]
            + ["gap", "oc", "range5", "ldv", "micro_na"])
MICRO_COLS = ["gap", "oc", "range5", "ldv", "micro_na"]
COMMON_COLS = ["vol20", "disp20", "pc1share60", "slope", "dslope20", "macro_na"]
N_OWN = len(OWN_COLS)            # 43
# Model input: own (43), neighbour mean of own (43), mean correlation with the neighbours (1), common (6)
INPUT_COLS = OWN_COLS + [f"nb_{c}" for c in OWN_COLS] + ["nbcorr"] + COMMON_COLS
N_IN = len(INPUT_COLS)           # 93
N_STORE = 2 * N_OWN + 1          # 87 columns stored per (day, stock); common features added per job


def _load(path, name):
    """A module executed from its path (experiments/ and extra/ are not packages)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP34 = _load(ROOT / "experiments" / "exp34_cost_aware.py", "exp34_cost_aware")
EXP33 = EXP34.EXP33
EXP33B = EXP34.EXP33B
EXP32 = EXP34.EXP32
cfg = EXP34.cfg
from src.features import variance_ratio            # noqa: E402  (the thesis' VR, overlapping differences)
from src.diagnostics import percentile_of          # noqa: E402

YAHOO_PARQUET = ROOT / "extra" / "exp42_open_execution" / "data" / "yahoo_ohlc_2026-11-15.parquet"
YAHOO_MD5 = "6c8fe42cad550ba3f37ab147eb415fa7"
EXP42_PY = ROOT / "extra" / "exp42_open_execution" / "exp42_open_execution.py"
EXP42_CHECK = ROOT / "extra" / "exp42_open_execution" / "results" / "data_check.csv"


def seed_of(*keys):
    """An integer seed of its own stream: SeedSequence([cfg.SEED, 46, *keys])."""
    keys = [int(k) if not isinstance(k, str) else int(hashlib.md5(k.encode()).hexdigest()[:8], 16) for k in keys]
    return int(np.random.SeedSequence([cfg.SEED, SEED46, *keys]).generate_state(1)[0])


# ---------------------------------------------------------------- small utilities
class Log:
    """print and append to a log file."""
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a, flush=True, **k):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")


def md5(path):
    """md5 of a file."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    """Output of a read-only git command in the repo root."""
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def keep_awake():
    """Windows: keep the system out of sleep while this process runs (no setting is changed)."""
    if sys.platform == "win32":
        import ctypes
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001))
    return False


def perf(r):
    """exp33's annualised metrics: 252 mean, sqrt(252) population sd, Sharpe ratio."""
    return EXP33.perf(r)


def sharpe(r):
    """Annualised Sharpe ratio (population sd), NaN if flat."""
    r = np.asarray(r, float)
    sd = r.std()
    return float(r.mean() / sd * math.sqrt(YEAR)) if sd > 0 else np.nan


def tstat(r):
    """Plain t-statistic of the mean daily return: mean / (sd / sqrt(n)), sd with ddof=1."""
    r = np.asarray(r, float)
    return float(r.mean() / (r.std(ddof=1) / math.sqrt(len(r))))


# ---------------------------------------------------------------- real data
def real_panel():
    """exp34's panel: dates, excess returns X (exp34.full_data), simple returns R, the risk-free rate, names and
    the number of holidays dropped by exp32's trading_panel."""
    dates, X, names, holidays = EXP34.full_data()
    _, R, names_r, _ = EXP32.trading_panel(EXP34.load_prices())
    rf = EXP33.risk_free(dates)
    assert names_r == names and np.array_equal(X[1:], R[1:] - rf[1:, None])
    return dict(dates=dates, X=X, R=R, rf=rf, names=names, holidays=holidays)


def truncated_panel(lp_full, date):
    """The same construction on the log-price panel cut at `date` (nothing later is read)."""
    lp = lp_full.loc[:date]
    dates, R, names, holidays = EXP32.trading_panel(lp)
    rf = EXP33.risk_free(dates)
    return dict(dates=dates, X=R - rf[:, None], R=R, rf=rf, names=names)


def bloomberg_of(names):
    """Bloomberg ticker of each panel column from exp42's results/data_check.csv (panel order)."""
    tab = pd.read_csv(EXP42_CHECK)
    assert list(tab.name) == list(names)
    return list(tab.bloomberg)


def yahoo_arrays(dates, names, Y=None, upto=None):
    """Open, High, Low, Close, Volume of Yahoo (exp42's parquet) aligned to the panel dates and columns, NaN where
    missing; only rows dated <= upto if given."""
    if Y is None:
        Y = pd.read_parquet(YAHOO_PARQUET)
    if upto is not None:
        Y = Y[Y.date <= pd.Timestamp(upto)]
    bbg = bloomberg_of(names)
    out = {}
    for f in ("Open", "High", "Low", "Close", "Volume"):
        out[f] = Y.pivot(index="date", columns="bbg", values=f).reindex(index=dates, columns=bbg).to_numpy(float)
    return out


def treasury_slope(dates, upto=None):
    """DGS10 - DGS2 (percentage points) of the previous trading day (FRED; calendar days forward-filled, as
    exp33.risk_free does for DGS1MO), NaN where unknown."""
    y = pd.read_csv(cfg.YIELDS_CSV, index_col=0, parse_dates=True)
    s = pd.to_numeric(y["DGS10"], errors="coerce") - pd.to_numeric(y["DGS2"], errors="coerce")
    end = dates.max() if upto is None else min(dates.max(), pd.Timestamp(upto))
    s = s.loc[:end].dropna()
    s = s.reindex(pd.date_range(s.index.min(), end)).ffill()
    return s.reindex(dates).shift(1).to_numpy(float)


def residuals_range(X, first, last):
    """exp33's out-of-sample residual eps[s] = X[s] - beta w^F' X[s] (EXP33.factor_day, the windows of
    EXP33.Spec()) for s = first .. last only; NaN elsewhere. residual_pass computes the same for every day."""
    spec = EXP33.Spec()
    D, N = X.shape
    eps = np.full((D, N), np.nan)
    # Q and B stored in C-ordered (N, k) arrays before the product, as residual_pass stores them in Q[t], B[t]:
    # with B as lstsq returns it (a transposed view) MKL rounds the product differently (gaps of ~1e-17)
    Q = np.empty((N, spec.factors))
    B = np.empty((N, spec.factors))
    for s in range(max(first, spec.first_residual), last + 1):
        Q[:], B[:] = EXP33.factor_day(X[s - spec.corr_days:s], X[s - spec.beta_days:s], spec.factors)
        eps[s] = X[s] - B @ (Q.T @ X[s])
    return eps


# ---------------------------------------------------------------- features of one day
def raw_stock_features(t, eps, yh):
    """Per-stock features of the decision day t (data up to t), before the cross-sectional z-score: (N, 43),
    NaN where missing. eps (D', N) residuals; yh the Yahoo arrays or None (simulator)."""
    e = np.ascontiguousarray(eps[t - LONG_WIN + 1:t + 1].T)          # (N, 250), residuals of days t-249 .. t
    N = e.shape[0]
    sig = e[:, -60:].std(1, ddof=1)
    out = np.full((N, N_OWN), np.nan)
    # block 1: the cumulative residual path of the last 30 days, in units of the 60-day residual volatility
    out[:, :30] = np.cumsum(e[:, -30:], axis=1) / sig[:, None]
    # block 2: cumulative residual returns, AR(1) of the cumulated level, variance ratios, relative volatility
    for j, h in enumerate((5, 20, 60)):
        out[:, 30 + j] = e[:, -h:].sum(1) / sig
    for j, W in enumerate((60, 250)):
        lev = np.cumsum(e[:, -W:], axis=1)
        x0, x1 = lev[:, :-1], lev[:, 1:]
        d0 = x0 - x0.mean(1, keepdims=True)
        d1 = x1 - x1.mean(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, 33 + j] = (d0 * d1).sum(1) / (d0 * d0).sum(1)
    lev = np.concatenate([np.zeros((N, 1)), np.cumsum(e, axis=1)], axis=1)   # 251 points, differences = e
    out[:, 35] = variance_ratio(lev, 5)
    out[:, 36] = variance_ratio(lev, 20)
    out[:, 37] = sig / np.median(sig)
    # block 4: microstructure from Yahoo (missing for the simulator and for the stocks Yahoo lacks)
    if yh is not None:
        O, Hh, Lo, C, V = yh["Open"], yh["High"], yh["Low"], yh["Close"], yh["Volume"]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, 38] = O[t] / C[t - 1] - 1
            out[:, 39] = C[t] / O[t] - 1
            out[:, 40] = ((Hh[t - 4:t + 1] - Lo[t - 4:t + 1]) / C[t - 4:t + 1]).T.copy().mean(1)
            dv = np.ascontiguousarray((C[t - 59:t + 1] * V[t - 59:t + 1]).T)    # (N, 60)
            dv = np.where(dv > 0, dv, np.nan)
            out[:, 41] = np.log(dv[:, -1]) - np.log(dv.mean(1))
    micro = out[:, 38:42]
    micro[~np.isfinite(micro)] = np.nan
    out[:, 42] = (~np.isfinite(micro)).any(1).astype(float)
    return out, sig


def zscore_cs(raw, flags=(42,)):
    """Cross-sectional z-score of every column (population sd over the finite values), clipped at +-ZCLIP;
    missing -> 0. Indicator columns (flags) are kept as they are."""
    z = np.zeros_like(raw)
    for j in range(raw.shape[1]):
        v = raw[:, j]
        if j in flags:
            z[:, j] = v
            continue
        ok = np.isfinite(v)
        if ok.sum() < 2:
            continue
        vv = v[ok]
        mu, sd = vv.mean(), vv.std()
        if sd > 0:
            z[ok, j] = np.clip((vv - mu) / sd, -ZCLIP, ZCLIP)
    return z


def graph_day(t):
    """The graph used on day t is the one computed at g = T0 + 21 k <= t."""
    return T0 + GRAPH_EVERY * ((t - T0) // GRAPH_EVERY)


def graph_at(g, eps):
    """The 10 stocks with the highest correlation of residual returns over days g-249 .. g (self excluded) and
    the mean of those correlations. Returns idx (N, 10) and mean correlation (N,)."""
    e = np.ascontiguousarray(eps[g - LONG_WIN + 1:g + 1].T)
    e = e - e.mean(1, keepdims=True)
    e = e / np.sqrt((e * e).sum(1, keepdims=True))
    C = e @ e.T
    N = len(C)
    np.fill_diagonal(C, -np.inf)
    idx = np.argsort(-C, axis=1, kind="stable")[:, :N_NB]
    return idx, np.take_along_axis(C, idx, axis=1).mean(1)


def common_raw_day(t, X, slope):
    """Common features of day t: 20-day volatility of the equally weighted portfolio, 20-day dispersion
    (mean |r_i| - |mean r_i|), share of the variance of the first principal component of the 60-day correlation
    matrix, the Treasury slope (10y - 2y, previous trading day), its 20-day change, and the missing indicator."""
    w = X[t - 59:t + 1]                                   # (60, N)
    m = w.mean(1)
    out = np.full(len(COMMON_COLS), np.nan)
    out[0] = m[-20:].std(ddof=1)
    out[1] = (np.abs(w[-20:]).mean(1) - np.abs(m[-20:])).mean()
    Y = np.ascontiguousarray(((w - w.mean(0)) / w.std(0, ddof=1)))
    G = Y @ Y.T / (len(Y) - 1)                            # 60 x 60: same non-zero eigenvalues as the correlation
    out[2] = np.linalg.eigvalsh(G)[-1] / X.shape[1]
    if slope is not None and np.isfinite(slope[t]) and np.isfinite(slope[t - 20]):
        out[3], out[4] = slope[t], slope[t] - slope[t - 20]
    out[5] = float(not np.isfinite(out[3]))
    return out


def beta_day(t, X):
    """Betas of day t: OLS slope of each stock's excess return on the equally weighted portfolio over t-249 .. t."""
    w = X[t - BETA_DAYS + 1:t + 1]
    m = w.mean(1)
    mc = m - m.mean()
    wc = np.ascontiguousarray((w - w.mean(0)).T)          # (N, 250)
    return (wc * mc).sum(1) / (mc * mc).sum()


def features_day(t, X, eps, yh, slope):
    """Everything of the decision day t, from data up to t: raw and z-scored per-stock features, graph index and
    mean correlation, common features, betas, residual volatility, the raw 20-day cumulative residual."""
    raw, sig = raw_stock_features(t, eps, yh)
    idx, nbc = graph_at(graph_day(t), eps)
    return dict(raw=raw, z=zscore_cs(raw), idx=idx, nbcorr=nbc, common=common_raw_day(t, X, slope),
                beta=beta_day(t, X), sig=sig, c20=eps[t - 19:t + 1].sum(0))


def build_features(X, eps, yh, slope, log=None, days=None):
    """The feature arrays for every day T0 .. D-1 (rows before T0: NaN or 0). own (D, N, 43) float32 z-scored,
    nbidx (D, N, 10) int16, nbcorr_z, common (D, 6) float64, beta, sig, c20 (D, N)."""
    D, N = X.shape
    days = range(T0, D) if days is None else days
    own = np.zeros((D, N, N_OWN), np.float32)
    nbidx = np.zeros((D, N, N_NB), np.int16)
    nbcorr = np.full((D, N), np.nan)
    common = np.full((D, len(COMMON_COLS)), np.nan)
    beta, sig, c20 = (np.full((D, N), np.nan) for _ in range(3))
    graphs = {}
    t0 = time.perf_counter()
    for k, t in enumerate(days):
        raw, s_ = raw_stock_features(t, eps, yh)
        g = graph_day(t)
        if g not in graphs:
            graphs = {g: graph_at(g, eps)}
        idx, nbc = graphs[g]
        own[t] = zscore_cs(raw)
        nbidx[t] = idx
        nbcorr[t] = nbc
        common[t] = common_raw_day(t, X, slope)
        beta[t] = beta_day(t, X)
        sig[t] = s_
        c20[t] = eps[t - 19:t + 1].sum(0)
        if log and (k + 1) % 1000 == 0:
            log(f"  features: {k + 1} days ({time.perf_counter() - t0:.0f} s)")
    nbz = np.zeros((D, N), np.float32)
    for t in days:
        nbz[t] = zscore_cs(nbcorr[t][:, None], flags=())[:, 0]
    return dict(own=own, nbidx=nbidx, nbcorr=nbcorr, nbz=nbz, common=common, beta=beta, sig=sig, c20=c20)


def store_inputs(F, path, days=None):
    """The (D, N, 87) float32 memmap of the model inputs that do not depend on the training cut: own features,
    the mean of the neighbours' own features (GraphSAGE mean aggregation) and the z-scored mean correlation."""
    own, nbidx = F["own"], F["nbidx"]
    D, N, _ = own.shape
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(D, N, N_STORE))
    days = range(T0, D) if days is None else days
    for t in days:
        mm[t, :, :N_OWN] = own[t]
        mm[t, :, N_OWN:2 * N_OWN] = own[t][nbidx[t].astype(np.int64)].mean(1)
        mm[t, :, 2 * N_OWN] = F["nbz"][t]
    mm.flush()
    return mm


def common_std(common, train_days):
    """Common features standardised with the mean and sd of the training days; missing -> 0; indicator kept."""
    c = np.array(common, float)
    out = np.zeros_like(c)
    for j in range(c.shape[1]):
        if COMMON_COLS[j] == "macro_na":
            out[:, j] = np.nan_to_num(c[:, j], nan=1.0)
            continue
        v = c[train_days, j]
        v = v[np.isfinite(v)]
        if len(v) > 1 and v.std() > 0:
            z = (c[:, j] - v.mean()) / v.std()
            out[:, j] = np.where(np.isfinite(z), z, 0.0)
    return out.astype(np.float32)


def input_mask(variant="full"):
    """Column mask of the 93 inputs: full, no graph (no neighbour mean, no mean correlation), no microstructure
    (block 4 dropped from the own and the neighbour features)."""
    m = np.ones(N_IN, bool)
    if variant == "nograph":
        m[N_OWN:2 * N_OWN + 1] = False
    elif variant == "nomicro":
        for c in MICRO_COLS:
            m[INPUT_COLS.index(c)] = False
            m[INPUT_COLS.index("nb_" + c)] = False
    elif variant != "full":
        raise ValueError(variant)
    return m


def forward_cum(R, rf, H):
    """C[t, i]: buy-and-hold excess return of stock i from the close of t+1 to the close of t+1+H,
    prod(1 + R) - prod(1 + rf) over days t+2 .. t+1+H; NaN where the horizon leaves the panel."""
    D, N = R.shape
    lg = np.log1p(np.nan_to_num(R, nan=0.0))
    lr = np.log1p(np.nan_to_num(rf, nan=0.0))
    cs, cr = np.vstack([np.zeros((1, N)), np.cumsum(lg, 0)]), np.r_[0.0, np.cumsum(lr)]
    C = np.full((D, N), np.nan)
    a = np.arange(D)
    ok = a + 1 + H <= D - 1
    t = a[ok]
    # sum of log(1+R) over days t+2 .. t+1+H = cs[t+2+H] - cs[t+2]
    C[t] = np.expm1(cs[t + 2 + H] - cs[t + 2]) - np.expm1(cr[t + 2 + H] - cr[t + 2])[:, None]
    return C


# ---------------------------------------------------------------- simulator
def simulate_market(D, N, seed):
    """r_it = beta_i m_t + (e_it - e_i,t-1): m ~ N(0, 1%), beta ~ U(0.5, 1.5), e a random walk with step sigma_i ~
    U(1%, 2%); every 250 days 20% of the stocks, drawn at random, mean-revert in that stretch:
    e_t - mu = phi (e_t-1 - mu) + eps_t, phi = 2^(-1/h), h log-uniform on [5, 40], mu the level at the change.
    Returns the returns (row 0 NaN), e, and per day the mean-reverting mask, mu and phi."""
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.5, 1.5, N)
    sigma = rng.uniform(0.01, 0.02, N)
    m = rng.normal(0, 0.01, D)
    z = rng.normal(0, 1, (D, N))
    e = np.zeros((D, N))
    mr = np.zeros((D, N), bool)
    mu = np.full((D, N), np.nan)
    phi = np.full((D, N), np.nan)
    hl = np.full((D, N), np.nan)
    n_mr = int(round(0.2 * N))
    segs = []
    for a in range(0, D, 250):
        b = min(a + 250, D)
        J = rng.choice(N, n_mr, replace=False)
        h = np.exp(rng.uniform(np.log(5), np.log(40), n_mr))
        ph = 2.0 ** (-1.0 / h)
        lev0 = e[a - 1] if a > 0 else np.zeros(N)
        mr[a:b, J] = True
        mu[a:b, J] = lev0[J]
        phi[a:b, J] = ph
        hl[a:b, J] = h
        segs.append((a, b, J, ph))
        for t in range(a, b):
            prev = e[t - 1] if t > 0 else np.zeros(N)
            nxt = prev + sigma * z[t]
            nxt[J] = lev0[J] + ph * (prev[J] - lev0[J]) + sigma[J] * z[t, J]
            e[t] = nxt
    r = beta[None, :] * m[:, None] + np.diff(e, axis=0, prepend=np.zeros((1, N)))
    r[0] = np.nan
    return dict(r=r, e=e, mr=mr, mu=mu, phi=phi, hl=hl, beta=beta, sigma=sigma, m=m, segs=segs)


def oracle_scores(sim):
    """-z for the stocks mean-reverting that day, z = (e - mu) / (sigma / sqrt(1 - phi^2)); 0 elsewhere."""
    sd = sim["sigma"][None, :] / np.sqrt(1 - np.where(sim["mr"], sim["phi"], 0.0) ** 2)
    z = (sim["e"] - sim["mu"]) / sd
    return np.where(sim["mr"], -z, 0.0)


def check_simulator(sim):
    """Share of mean-reverting stocks per stretch; AR(1) of their level e in each stretch against phi (OLS with
    intercept); standardised increments of e on the first day of each stretch against the other days."""
    rows = []
    shares = [len(J) / sim["r"].shape[1] for _, _, J, _ in sim["segs"]]
    est, true = [], []
    e, sig = sim["e"], sim["sigma"]
    for a, b, J, ph in sim["segs"]:
        if b - a < 50:
            continue
        for j, p in zip(J, ph):
            y = e[a:b, j] if a == 0 else e[a - 1:b, j]
            x0, x1 = y[:-1], y[1:]
            d0 = x0 - x0.mean()
            est.append(float((d0 * (x1 - x1.mean())).sum() / (d0 * d0).sum()))
            true.append(float(p))
    est, true = np.array(est), np.array(true)
    inc = np.diff(e, axis=0) / sig[None, :]                # increment of day d+1, standardised by the step
    first = np.array([a for a, _, _, _ in sim["segs"] if a > 0])
    at_switch = np.abs(inc[first - 1])
    other = np.abs(np.delete(inc, first - 1, axis=0))
    rows += [dict(item="share_mean_reverting_min", value=min(shares)),
             dict(item="share_mean_reverting_max", value=max(shares)),
             dict(item="phi_true_median", value=float(np.median(true))),
             dict(item="phi_ar1_estimated_median", value=float(np.median(est))),
             dict(item="phi_est_minus_true_median", value=float(np.median(est - true))),
             dict(item="phi_est_minus_true_mean", value=float(np.mean(est - true))),
             dict(item="stretches", value=len(sim["segs"])),
             dict(item="abs_std_increment_at_switch_max", value=float(at_switch.max())),
             dict(item="abs_std_increment_at_switch_mean", value=float(at_switch.mean())),
             dict(item="abs_std_increment_other_days_mean", value=float(other.mean())),
             dict(item="abs_std_increment_other_days_max", value=float(other.max()))]
    return rows


# ---------------------------------------------------------------- path signature (level 3, two dimensions)
def chen_signature(dP):
    """Signature truncated at level 3 of piecewise-linear paths, by Chen's identity: the product of the
    exponentials of the increments. dP (..., W, 2). Returns (..., 14): level 1 (i), 2 (ij), 3 (ijk), row-major."""
    sh = dP.shape[:-2]
    S1 = np.zeros(sh + (2,))
    S2 = np.zeros(sh + (2, 2))
    S3 = np.zeros(sh + (2, 2, 2))
    for k in range(dP.shape[-2]):
        d = dP[..., k, :]
        e2 = d[..., :, None] * d[..., None, :] / 2
        e3 = d[..., :, None, None] * d[..., None, :, None] * d[..., None, None, :] / 6
        S3 = S3 + S2[..., :, :, None] * d[..., None, None, :] + S1[..., :, None, None] * e2[..., None, :, :] + e3
        S2 = S2 + S1[..., :, None] * d[..., None, :] + e2
        S1 = S1 + d
    return np.concatenate([S1, S2.reshape(sh + (4,)), S3.reshape(sh + (8,))], axis=-1)


def direct_signature(dP):
    """The same signature of one path (W, 2) by the explicit sums of the iterated integrals of a piecewise-linear
    path over the ordered segments (loops, no Chen product)."""
    W = len(dP)
    S1 = dP.sum(0)
    S2 = np.zeros((2, 2))
    S3 = np.zeros((2, 2, 2))
    for i in range(2):
        for j in range(2):
            S2[i, j] = sum(dP[a, i] * dP[b, j] for a in range(W) for b in range(a + 1, W)) \
                + 0.5 * sum(dP[a, i] * dP[a, j] for a in range(W))
            for k in range(2):
                s = 0.0
                for a in range(W):
                    for b in range(a + 1, W):
                        for c in range(b + 1, W):
                            s += dP[a, i] * dP[b, j] * dP[c, k]
                for a in range(W):
                    for c in range(a + 1, W):
                        s += 0.5 * (dP[a, i] * dP[a, j] * dP[c, k] + dP[a, i] * dP[c, j] * dP[c, k])
                    s += dP[a, i] * dP[a, j] * dP[a, k] / 6
                S3[i, j, k] = s
    return np.concatenate([S1, S2.ravel(), S3.ravel()])


def riemann_signature(dP, sub=400):
    """The same signature by left Riemann sums on a fine subdivision of each segment (approximate)."""
    inc = np.repeat(dP / sub, sub, axis=0)
    S1 = np.zeros(2)
    S2 = np.zeros((2, 2))
    S3 = np.zeros((2, 2, 2))
    for d in inc:
        S3 = S3 + S2[:, :, None] * d[None, None, :]
        S2 = S2 + S1[:, None] * d[None, :]
        S1 = S1 + d
    return np.concatenate([S1, S2.ravel(), S3.ravel()])


def path_increments(eps, sig, t, W):
    """Increments of the path (k / W, cumulative residual / sigma) over the last W days, from (0, 0): (N, W, 2)."""
    e = np.ascontiguousarray(eps[t - W + 1:t + 1].T) / sig[:, None]
    dP = np.empty(e.shape + (2,))
    dP[..., 0] = 1.0 / W
    dP[..., 1] = e
    return dP


def signature_features(eps, sig, days):
    """The 28 signature terms (windows 30 and 60) of every day in `days`, z-scored across the stocks
    (constant terms -> 0): (D, N, 28) float32."""
    D, N = eps.shape
    out = np.zeros((D, N, 28), np.float32)
    for t in days:
        s = np.concatenate([chen_signature(path_increments(eps, sig[t], t, W)) for W in (30, 60)], axis=1)
        out[t] = zscore_cs(s, flags=())
    return out


# ---------------------------------------------------------------- the sparse book
def side_weights(L, S, beta, K):
    """Equal weights inside each side, gross 1, beta-neutral: g_L + g_S = 1, g_L b_L = g_S b_S (b the mean beta of
    the side); dollar-neutral if a side's mean beta is below BETA_MIN. Returns (w (N,), neutral flag, g_S)."""
    w = np.zeros(len(beta))
    bL, bS = float(np.mean(beta[L])), float(np.mean(beta[S]))
    neutral = bL < BETA_MIN or bS < BETA_MIN
    gL = 0.5 if neutral else bS / (bL + bS)
    gS = 1.0 - gL
    w[L] = gL / len(L)
    w[S] = -gS / len(S)
    return w, neutral, gS


def build_book(scores, beta, K, band, valid=None):
    """The book on consecutive decision days: long the K highest scores, short the K lowest; a stock already
    long stays long while its rank among the decreasing scores is within K + band (shorts: increasing scores);
    free places filled with the best stocks not in the book. scores, beta (n, N). Returns H (n, N), the
    positions (stock, side, j_in, j_out, censored) and the number of dollar-neutral days."""
    n, N = scores.shape
    H = np.zeros((n, N))
    L, S = [], []
    entry = {}
    pos = []
    neutral = 0
    for j in range(n):
        s = np.where(np.isfinite(scores[j]), scores[j], np.nan)
        hi = np.where(np.isfinite(s), s, -np.inf)
        lo = np.where(np.isfinite(s), s, np.inf)
        od = np.argsort(-hi, kind="stable")
        oa = np.argsort(lo, kind="stable")
        rd = np.empty(N, np.int64)
        rd[od] = np.arange(N)
        ra = np.empty(N, np.int64)
        ra[oa] = np.arange(N)
        keepL = [i for i in L if rd[i] < K + band]
        keepS = [i for i in S if ra[i] < K + band]
        for i in L:
            if i not in keepL:
                pos.append((i, 1, entry.pop(i), j, False))
        for i in S:
            if i not in keepS:
                pos.append((i, -1, entry.pop(i), j, False))
        L, S = keepL, keepS
        held = set(L) | set(S)
        for i in od:
            if len(L) >= K:
                break
            if i not in held:
                L.append(int(i))
                held.add(int(i))
                entry[int(i)] = j
        for i in oa:
            if len(S) >= K:
                break
            if i not in held:
                S.append(int(i))
                held.add(int(i))
                entry[int(i)] = j
        H[j], nt, _ = side_weights(L, S, beta[j], K)
        neutral += nt
    for i in L:
        pos.append((i, 1, entry[i], n, True))
    for i in S:
        pos.append((i, -1, entry[i], n, True))
    P = pd.DataFrame(pos, columns=["stock", "side", "j_in", "j_out", "censored"])
    P["days"] = P.j_out - P.j_in
    return H, P, neutral


def random_book(beta, K, L_mean, rng, n=None):
    """A book of K + K random stocks, each held stock replaced with probability 1 / L_mean a day by a random stock
    not in the book; same weights as the book."""
    n_, N = beta.shape
    n = n_ if n is None else n
    p = 1.0 / max(L_mean, 1.0)
    pick = rng.choice(N, 2 * K, replace=False)
    L, S = list(pick[:K]), list(pick[K:])
    H = np.zeros((n, N))
    for j in range(n):
        if j > 0:
            for side in (L, S):
                for k in range(K):
                    if rng.random() < p:
                        held = set(L) | set(S)
                        cand = np.setdiff1d(np.arange(N), list(held))
                        side[k] = int(rng.choice(cand))
        H[j], _, _ = side_weights(L, S, beta[j], K)
    return H


def book_series(H, dec, Xr, Rtot, lag, lo, hi, drift=True):
    """Daily series of holdings H decided at the close of the days dec (consecutive): return day d = dec + lag
    (lag 1: timing (a); 2: timing (b) and, with open-to-open returns, (c)), kept if lo <= d <= hi. gross = H . Xr[d];
    turnover = sum |H_j - drifted H_j-1| (the previous holdings grown by the return they earned and rescaled by the
    book value, so the rebalancing to the target weights is counted; the first decision trades from cash);
    drift=False: sum |H_j - H_j-1| as exp34's series. short = gross weight of the short side. Xr excess returns,
    Rtot = Xr + rf (total)."""
    n = len(dec)
    ret_day = dec + lag
    gross = np.full(n, np.nan)
    to = np.full(n, np.nan)
    okr = ret_day <= len(Xr) - 1
    gross[okr] = (H[okr] * Xr[ret_day[okr]]).sum(1)
    to[0] = np.abs(H[0]).sum()
    if drift:
        # H_j-1 earned the return of day dec[j-1] + lag = dec[j] + lag - 1
        prev_day = ret_day[1:] - 1
        Hp = H[:-1]
        grown = Hp * (1.0 + Rtot[prev_day])
        value = 1.0 + (Rtot[prev_day] - Xr[prev_day])[:, 0] + (Hp * Xr[prev_day]).sum(1)
        to[1:] = np.abs(H[1:] - grown / value[:, None]).sum(1)
    else:
        to[1:] = np.abs(np.diff(H, axis=0)).sum(1)
    short = np.clip(-H, 0, None).sum(1)
    j = np.flatnonzero((ret_day >= lo) & (ret_day <= hi))
    return dict(gross=gross[j], turnover=to[j], short=short[j], day=ret_day[j], dec=dec[j])


def net(s, c_bp=COST_BP, borrow=BORROW):
    """Net daily return: gross - c_bp bp x turnover - borrow / 252 x short side."""
    return s["gross"] - c_bp / 1e4 * s["turnover"] - borrow / YEAR * s["short"]


def loop_book(scores, beta, K, band):
    """Independent day-by-day version of build_book + side weights (for the step-0 check): ranks by sorting
    (score, index) tuples, dictionaries for the positions."""
    n, N = scores.shape
    H = np.zeros((n, N))
    book = {}                                              # stock -> (side, day in)
    pos = []
    for j in range(n):
        s = scores[j]
        desc = [i for _, i in sorted((-s[i], i) for i in range(N))]
        asc = [i for _, i in sorted((s[i], i) for i in range(N))]
        rank_d = {i: r for r, i in enumerate(desc)}
        rank_a = {i: r for r, i in enumerate(asc)}
        for i in list(book):
            side, j0 = book[i]
            r = rank_d[i] if side == 1 else rank_a[i]
            if r >= K + band:
                pos.append((i, side, j0, j, False))
                del book[i]
        for side, order in ((1, desc), (-1, asc)):
            for i in order:
                if sum(1 for v in book.values() if v[0] == side) >= K:
                    break
                if i not in book:
                    book[i] = (side, j)
        longs = [i for i, v in book.items() if v[0] == 1]
        shorts = [i for i, v in book.items() if v[0] == -1]
        bl = sum(beta[j, i] for i in longs) / len(longs)
        bs = sum(beta[j, i] for i in shorts) / len(shorts)
        if bl < BETA_MIN or bs < BETA_MIN:
            gl = gs = 0.5
        else:
            gl, gs = bs / (bl + bs), bl / (bl + bs)
        for i in longs:
            H[j, i] = gl / len(longs)
        for i in shorts:
            H[j, i] = -gs / len(shorts)
    for i, (side, j0) in book.items():
        pos.append((i, side, j0, n, True))
    P = pd.DataFrame(pos, columns=["stock", "side", "j_in", "j_out", "censored"])
    P["days"] = P.j_out - P.j_in
    return H, P


def loop_series(H, dec, Xr, Rtot, lag, lo, hi, c_bp, borrow):
    """Independent day-by-day P&L: for each decision, gross, turnover against the drifted previous holdings,
    short side and net."""
    rows = []
    prev = None
    for j in range(len(H)):
        d = dec[j] + lag
        if prev is None:
            to = sum(abs(x) for x in H[j])
        else:
            pd_ = dec[j - 1] + lag
            val = 1.0 + (Rtot[pd_, 0] - Xr[pd_, 0]) + sum(prev[i] * Xr[pd_, i] for i in range(len(prev)))
            to = sum(abs(H[j, i] - prev[i] * (1 + Rtot[pd_, i]) / val) for i in range(len(prev)))
        prev = H[j]
        if lo <= d <= hi:
            g = sum(H[j, i] * Xr[d, i] for i in range(H.shape[1]))
            sh = sum(-x for x in H[j] if x < 0)
            rows.append((g, to, sh, g - c_bp / 1e4 * to - borrow / YEAR * sh, d))
    return np.array(rows)


# ---------------------------------------------------------------- statistics
def lw_test(r1, r2):
    """Ledoit and Wolf (2008), exp32's implementation: annualised difference of the Sharpe ratios and p."""
    t = EXP32.lw_sharpe_test(r1, r2)
    return dict(diff=t["diff"] * math.sqrt(YEAR), se=t["se"] * math.sqrt(YEAR), p=t["p"])


def holm(ps):
    """Holm's step-down adjusted p-values (None = a test not opened: counts as p = 1 in the family)."""
    p = np.array([1.0 if x is None or not np.isfinite(x) else x for x in ps])
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def drawdowns(r):
    """Maximum drawdown of the cumulative sum of daily returns and the longest drawdown in days."""
    c = np.cumsum(r)
    peak = np.maximum.accumulate(np.r_[0.0, c])[1:]
    dd = c - peak
    longest, cur = 0, 0
    for x in dd:
        cur = cur + 1 if x < 0 else 0
        longest = max(longest, cur)
    return float(-dd.min()), int(longest)


def block_bootstrap_idx(n, block, reps, rng):
    """Indices of a moving-block bootstrap: reps x n, blocks of `block` consecutive positions."""
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    return idx
