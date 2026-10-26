"""exp41, pilot: a network that learns the out-of-sample risk, against the best classical covariance estimators, on
full and sparse minimum-variance portfolios.

Preregistered in results/exp41_preregistration.md. The 345 survivors of exp30 and exp40, simple daily returns of the
closing prices (no dividends; a survivors' universe: the same for every method). Rebalancing every 5 trading days: at
date t only the returns up to t-1 are used, the portfolio is held over t, ..., t+4. Periods: internal training (target
dates up to 2012-12-31), validation 2013-2015, final training (up to 2015-12-31), one test 2016-01-04 to the end.

    L   a simplified version of Bongiorno, Manolakis and Mantegna (2025): learned lag weights and clipping, eigenvalue
        cleaning by a BiGRU over the ordered spectrum, an MLP on the volatilities, eqs. (11)-(12) of the paper, the GMV in
        closed form, loss n w' Sigma_out w on the next 5 days
    C0  sample covariance       C1  Ledoit-Wolf (linear)       C2  QIS (experiments/exp41_qis.py)
    C3  Average Oracle (eigenvalue profile by rank calibrated on the training period)
    C4  QIS on the correlation of the returns devolatilised by an EWMA volatility, times the EWMA volatility
    C5  inverse variance (descriptive)

Portfolios of every estimator: P1 long-only GMV on the 345 (an exact active-set QP), P2 GMV without sign constraints,
P3 and P4 sparse baskets of K = 10 and 20 (exp40's greedy on the estimator's covariance, budget-constrained GMV weights
on the support); descriptive: P1 truncated to its K largest weights and re-optimised, SA from the greedy at 20,000
evaluations.

Stages (cache in results/exp41_cache/<tag>):
    --trial        times (a training step at n = 345, a long-only QP, a greedy at K = 20), the eigenvector gradient
                   check (200 steps), the QIS checks, the QP cases for cvxpy; training period only
    --qpcheck      the 20 cases solved again by cvxpy (in an isolated environment) compared within 1e-8
    --calibrate    the Average Oracle profiles of a period (internal or final)
    --train        one seed of the network (internal or final), --seed
    --evaluate     every estimator and portfolio on validation or test (--period)
    --report       tables, the stop, R1 and R2, the figure, macros (prefix Covnet)
    --compare      the second run (tag repro) against main
"""
import os, sys, pathlib, time, argparse, pickle, hashlib, importlib.util, json, copy
# Amendment 1: MKL's conditional numerical reproducibility, before any library loads MKL (its results otherwise depend
# on the memory alignment of the arrays: QIS differed by 1e-15 between two runs); inherited by the pool's workers
os.environ["MKL_CBWR"] = "AUTO"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
# As in exp38: on this machine torch fails to load once numpy's MKL has run, so it is imported first
import torch  # noqa: E402

from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

import config as cfg
from src.data_io import load_prices
from src.reporting import Numbers, p_value, use_thesis_style, save_figure, ACCENT, CLOUD, INK, MUTED


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """Import experiments/<name>.py as a module and return it."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP40 = _load("exp40_sparse_gmv")            # greedy_in, gmv_weights, anneal_in, Clock, Best (sets one thread per library)
EXP30 = EXP40.EXP30                          # gmv_eval
QIS = _load("exp41_qis")

# ---------------------------------------------------------------- parameters of exp41
SEED41 = cfg.SEED + 36                       # 109, the first free stream after exp40's SEED + 35
HOLD = 5                                     # rebalancing every 5 trading days, the portfolio held 5 days
VAL = ("2013-01-01", "2015-12-31")
TEST_START = "2016-01-04"
INTERNAL_END, FINAL_END = "2012-12-31", "2015-12-31"
T_IN = 750                                   # the network's input window (days)
OMEGA = 32                                   # BiGRU hidden size
VOL_LAYERS = (64, 32, 16)
N_RANGE = (50, 345)                          # n of a training step, uniform, the same for the batch
BATCH, LR, CLIP = 16, 3e-4, 1.0
STEPS = (2000, 4000, 6000)                   # checkpoints; the number of steps chosen on the validation loss
SEEDS = 3
LOSS_SCALE = 252.0                           # the loss in annualised units (a constant factor)
ALPHA0, BETA0 = 1.0, 0.01                    # the lag map starts near the identity: (1 / 0.01) tanh(252 * 0.01 r)
WINDOWS = (250, 500, 750)                    # C0, C1, C2 (and C3's in-sample window)
AO_HORIZONS = (5, 21)                        # C3's horizon of C_out
EWMA_HALF_LIVES = (21, 63, 126, 252)         # C4 (correlation by QIS over T_IN days of devolatilised returns)
IV_WINDOW = 250                              # C5
KS = (10, 20)
SA_EVALS, SA_CHI0 = 20_000, 0.05             # descriptive SA from the greedy (exp40's chi0 of C5g at 1 s)
COST = 0.0005                                # 5 bp per side
STOP_GAIN = 0.02                             # validation: the network at least 2% (relative) below the best classical
BOOT_BLOCK, BOOT_N = 20, 10_000
PORTFOLIOS = ("P1", "P2", "P3", "P4")
CLASSICAL = ("C0", "C1", "C2", "C3", "C4")
TORCH_THREADS = 4
REPRO_DATES = 52
WORKERS = 14
NAMES = {"L": "network", "C0": "sample", "C1": "Ledoit-Wolf", "C2": "QIS", "C3": "Average Oracle",
         "C4": "QIS + EWMA", "C5": "inverse variance"}
TAGS = {"L": "net", "C0": "sample", "C1": "lw", "C2": "qis", "C3": "ao", "C4": "ewma", "C5": "invvar"}
PTAGS = {"P1": "longonly", "P2": "free", "P3": "kten", "P4": "ktwenty"}


def ptag(p):
    """A portfolio name as letters (P3_trunc -> ktentrunc)."""
    base, _, var = p.partition("_")
    return PTAGS[base] + var
# Codes of the random streams: default_rng([SEED41, code, ...]) does not depend on the order of the loops
S_TRAIN, S_SA, S_BOOT, S_QP = range(4)


def seed(*parts):
    """Seed of a random stream, [SEED41, code, ...]."""
    return [SEED41, *(int(x) for x in parts)]


def configs(est):
    """Every configuration of a classical estimator: (cfg id, dict)."""
    if est in ("C0", "C1", "C2"):
        return [(f"W{w}", dict(W=w)) for w in WINDOWS]
    if est == "C3":
        return [(f"W{w}_h{h}", dict(W=w, h=h)) for w in WINDOWS for h in AO_HORIZONS]
    if est == "C4":
        return [(f"hl{h}", dict(hl=h)) for h in EWMA_HALF_LIVES]
    return [(f"W{IV_WINDOW}", dict(W=IV_WINDOW))]


SMOKE = False                                # --smoke: the main cache and outputs redirected, no macros


def cache_dir(tag):
    """Directory of the cached stage outputs, results/exp41_cache/<tag>/ (smoke/ for main under --smoke; created)."""
    d = cfg.RESULTS / "exp41_cache" / ("smoke" if SMOKE and tag == "main" else tag)
    d.mkdir(parents=True, exist_ok=True)
    return d


def out_dir(tag):
    """Directory of the CSV outputs: results/ for main, results/exp41_<tag>/ otherwise, results/exp41_smoke/ under
    --smoke (created)."""
    d = cfg.RESULTS / "exp41_smoke" if SMOKE else (cfg.RESULTS if tag == "main" else cfg.RESULTS / f"exp41_{tag}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(tag, name, obj):
    """Pickle obj to the cache of the tag as <name>.pkl."""
    with open(cache_dir(tag) / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load(tag, name):
    """Read <name>.pkl back from the cache of the tag."""
    with open(cache_dir(tag) / f"{name}.pkl", "rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------- data and dates
# the returns of data(), loaded once per process
_D = {}


def data():
    """Simple daily returns of the 345 survivors' closing prices (exp30's universe): (T, 345) and the dates."""
    if not _D:
        cols = load_prices().columns
        px = load_prices(log=False)[cols]
        R = px.pct_change().iloc[1:]
        _D.update(R=R.to_numpy(np.float64), dates=R.index, cols=list(cols))
    return _D["R"], _D["dates"]


def last_index(end):
    """Index of the last trading day on or before the date end."""
    _, d = data()
    return int(np.flatnonzero(d <= pd.Timestamp(end))[-1])


def rebalances(start, end=None):
    """Rebalancing indices every HOLD days from the first trading day >= start, each held HOLD days within the period."""
    _, d = data()
    i0 = int(np.flatnonzero(d >= pd.Timestamp(start))[0])
    e = len(d) - 1 if end is None else last_index(end)
    # the last start e - HOLD + 1 keeps the holding days t, ..., t + HOLD - 1 inside the period
    return list(range(i0, e - HOLD + 2, HOLD))


def train_targets(end):
    """Training target dates: a full input window before t, the HOLD days after t inside the period."""
    return np.arange(T_IN, last_index(end) - HOLD + 2)


# ---------------------------------------------------------------- the long-only GMV (an exact active-set QP)
def gmv_long_only(S, tol=1e-13, max_iter=5000):
    """min w' S w with 1'w = 1, w >= 0: a primal active-set method from the asset of smallest variance; the free set
    grows by the most negative multiplier and shrinks at blocking bounds; exact at convergence (KKT checked)."""
    n = len(S)
    j = int(np.argmin(np.diag(S)))
    w = np.zeros(n)
    w[j] = 1.0
    free = np.zeros(n, dtype=bool)
    free[j] = True
    scale = float(np.max(np.diag(S)))
    for _ in range(max_iter):
        # the step p to the equality-constrained minimum on the free set F
        F = np.flatnonzero(free)
        x = np.linalg.solve(S[np.ix_(F, F)], np.ones(len(F)))
        wF = x / x.sum()
        p = wF - w[F]
        if np.max(np.abs(p)) <= 1e-15:
            # at the minimum on F: the bounds' multipliers mu = S w - nu (nu that of 1'w = 1, the mean of S w on F);
            # optimal if none is below -tol times the largest variance, else the most negative asset is freed
            g = S @ w
            nu = float(g[F].mean())
            mu = g - nu
            mu[F] = np.inf
            i = int(np.argmin(mu))
            if mu[i] >= -tol * scale:
                return w
            free[i] = True
            continue
        # the longest step (at most 1) that keeps w >= 0; the blocking asset leaves the free set
        neg = p < 0
        if neg.any():
            ratios = -w[F][neg] / p[neg]
            k = int(np.argmin(ratios))
            alpha = min(1.0, float(ratios[k]))
        else:
            alpha = 1.0
        w[F] = w[F] + alpha * p
        if alpha < 1.0:
            b = F[np.flatnonzero(neg)[k]]
            w[b] = 0.0
            free[b] = False
        w[w < 0] = 0.0
    raise RuntimeError("active set did not converge")


# ---------------------------------------------------------------- classical estimators
def corr_of(S):
    """The correlation of the covariance S and the volatilities sqrt(diag S)."""
    s = np.sqrt(np.diag(S))
    return S / np.outer(s, s), s


def unit_diag(C):
    """C rescaled to a unit diagonal: Diag(C)^-1/2 C Diag(C)^-1/2."""
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def ewma_var(R, hl):
    """EWMA variance (zero mean) after each day: v[s] uses the returns up to s; started from the first 60 days' variance."""
    lam = 0.5 ** (1.0 / hl)
    v = np.empty_like(R)
    prev = (R[:60] ** 2).mean(axis=0)
    for s in range(len(R)):
        prev = lam * prev + (1 - lam) * R[s] ** 2
        v[s] = prev
    return v


def estimate(est, conf, i, ao=None, ev=None):
    """The covariance of estimator est at rebalancing index i from the returns up to i - 1."""
    R, _ = data()
    # C4: QIS of the T_IN returns before i divided by the EWMA volatility known before each day, rescaled to a
    # correlation, times the EWMA volatility after day i - 1 (the latest known at i)
    if est == "C4":
        X = R[i - T_IN:i]
        sd_prev = np.sqrt(ev[conf["hl"]][i - T_IN - 1:i - 1])           # the EWMA volatility known before each day
        C = unit_diag(QIS.qis(X / sd_prev)[0])
        s = np.sqrt(ev[conf["hl"]][i - 1])
        return C * np.outer(s, s)
    X = R[i - conf["W"]:i]
    if est == "C0":
        return np.cov(X.T)
    if est == "C1":
        return LedoitWolf().fit(X).covariance_
    if est == "C2":
        return QIS.qis(X)[0]
    # C3: the calibrated profile by rank on the eigenvectors of the window's sample correlation, rescaled to a unit
    # diagonal, times the window's sample volatilities
    if est == "C3":
        C, s = corr_of(np.cov(X.T))
        _, V = np.linalg.eigh((C + C.T) / 2)
        prof = ao[(conf["W"], conf["h"])].copy()
        m0 = len(prof) - (conf["W"] - 1)                 # null eigenvalues of the sample correlation (its rank is W - 1)
        if m0 > 0:
            # Amendment 1: constant on the null space, so that the estimate does not depend on eigh's choice of its basis
            prof[:m0] = prof[:m0].mean()
        Cao = unit_diag((V * prof) @ V.T)
        return Cao * np.outer(s, s)
    # C5: the sample variances only (the inverse-variance portfolio)
    return np.diag(X.var(axis=0, ddof=1))


def ao_task(task):
    """Oracle eigenvalues v_k' C_out v_k by rank (ascending) on the given days: the in-sample correlation of W days, the
    next h days standardised by the in-sample mean and volatility; sums over the days."""
    R, _ = data()
    W, out = task["W"], {h: np.zeros(R.shape[1]) for h in AO_HORIZONS}
    cnt = {h: 0 for h in AO_HORIZONS}
    for t in task["days"]:
        X = R[t - W:t]
        mu, sd = X.mean(axis=0), X.std(axis=0, ddof=1)
        Z = (X - mu) / sd
        C = Z.T @ Z / (W - 1)
        _, V = np.linalg.eigh((C + C.T) / 2)
        # a horizon counts only if its h days end inside the calibration period; C_out as second moments
        for h in AO_HORIZONS:
            if t + h - 1 <= task["end"]:
                Zo = (R[t:t + h] - mu) / sd
                out[h] += ((Zo @ V) ** 2).mean(axis=0)
                cnt[h] += 1
    return dict(id=task["id"], W=W, sums=out, counts=cnt)


def pool_map(fn, tasks, workers, log, label):
    """fn on every task on `workers` processes, one BLAS thread each (the environment restored after); the results in
    the order of the tasks, so nothing depends on the scheduling."""
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    t0, out = time.perf_counter(), {}
    try:
        with ProcessPoolExecutor(min(workers, len(tasks))) as ex:
            futs = {ex.submit(fn, t): t["id"] for t in tasks}
            step = max(1, len(tasks) // 10)
            for i, f in enumerate(as_completed(futs), start=1):
                out[futs[f]] = f.result()
                if i % step == 0 or i == len(tasks):
                    log(f"    {label}: {i}/{len(tasks)} tasks, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return [out[t["id"]] for t in tasks]


def stage_calibrate(tag, which, workers, log=print):
    """The Average Oracle profiles (W, h) on every trading day of the calibration period (the full universe of 345:
    one subset per day) whose in-sample window and horizon fit in it."""
    end = last_index(INTERNAL_END if which == "internal" else FINAL_END)
    tasks = []
    for W in WINDOWS:
        days = np.arange(W, end - min(AO_HORIZONS) + 2)
        for c, chunk in enumerate(np.array_split(days, 20)):
            tasks.append(dict(id=(W, c), W=W, days=chunk, end=end))
    res = pool_map(ao_task, tasks, workers, log, f"Average Oracle ({which})")
    # the profile of (W, h): the mean over the days of the oracle eigenvalues by rank
    prof, counts = {}, {}
    for W in WINDOWS:
        for h in AO_HORIZONS:
            s = sum(r["sums"][h] for r in res if r["W"] == W)
            n = sum(r["counts"][h] for r in res if r["W"] == W)
            prof[(W, h)], counts[(W, h)] = s / n, n
    save(tag, f"ao_{which}", dict(profile=prof, counts=counts))
    log(f"  Average Oracle ({which}): pairs (date, the full universe) per (W, h): {counts}", flush=True)
    return prof


# ---------------------------------------------------------------- portfolios of one covariance
def portfolios(S, i_seed, prec=None, descriptive=True):
    """P1-P4 (and the descriptive variants) of a covariance S; P2 from prec if given, None if S is singular."""
    n = len(S)
    out = {"P1": gmv_long_only(S)}
    # P2 = Sigma^-1 1 / (1' Sigma^-1 1): from prec, else from S unless its eigenvalue ratio is below 1e-12
    if prec is not None:
        x = prec @ np.ones(n)
        out["P2"] = x / x.sum()
    else:
        ev = np.linalg.eigvalsh(S)
        if ev[0] > 1e-12 * ev[-1]:
            x = np.linalg.solve(S, np.ones(n))
            out["P2"] = x / x.sum()
    # P3, P4: exp40's greedy on all 345 (no deadline), the budget-constrained GMV weights on its support; the
    # descriptive variants: P1's K largest weights re-optimised, SA from the greedy (stream [S_SA, i_seed, K])
    for K, name in zip(KS, ("P3", "P4")):
        best = EXP40.Best()
        g = EXP40.greedy_in(S, K, np.arange(n), EXP40.Clock("evals", 10 ** 12), best)
        sup = np.sort(g[0])
        w = np.zeros(n)
        w[sup] = EXP40.gmv_weights(S, sup)
        out[name] = w
        if descriptive:
            top = np.sort(np.argsort(-out["P1"], kind="stable")[:K])
            w = np.zeros(n)
            w[top] = EXP40.gmv_weights(S, top)
            out[f"{name}_trunc"] = w
            best = EXP40.Best()
            best.add(g[0], g[1])
            EXP40.anneal_in(S, K, np.arange(n), g[0], g[1], EXP40.Clock("evals", SA_EVALS),
                            np.random.default_rng(seed(S_SA, i_seed, K)), SA_CHI0, best)
            w = np.zeros(n)
            w[best.s] = EXP40.gmv_weights(S, best.s)
            out[f"{name}_sa"] = w
    return out


def classical_task(task):
    """Every portfolio of one classical configuration on a chunk of rebalancing dates."""
    ao, ev = task.get("ao"), None
    if task["est"] == "C4":
        R, _ = data()
        ev = {task["conf"]["hl"]: ewma_var(R, task["conf"]["hl"])}
    out = {}
    # the SA stream of a date: i * 100 + the estimator's code (the network uses 99)
    for i in task["dates"]:
        S = estimate(task["est"], task["conf"], i, ao, ev)
        out[i] = portfolios(S, i * 100 + int(task["code"]), descriptive=task["descriptive"])
    return dict(id=task["id"], weights=out)


# ---------------------------------------------------------------- the network
# Bongiorno, Manolakis and Mantegna, arXiv 2507.01918 (v3), sections 3 and 4; the simplifications (window, BiGRU in
# place of the BiLSTM, sizes, steps, seeds) are listed in results/exp41_preregistration.md. Float64 throughout.
class CovNet(torch.nn.Module):
    """A simplified version of Bongiorno, Manolakis and Mantegna (2025)."""

    def __init__(self, t_in=T_IN, omega=OMEGA, detach_v=False):
        """t_in: days of the input window; omega: the BiGRU's hidden size; detach_v: no gradient through the
        eigenvectors (DETACH_V, False: the trial kept the gradient)."""
        super().__init__()
        nn = torch.nn
        self.a = nn.Parameter(torch.full((t_in,), np.log(ALPHA0), dtype=torch.float64))    # log alpha per lag (oldest first)
        self.b = nn.Parameter(torch.full((t_in,), np.log(BETA0), dtype=torch.float64))     # log beta per lag
        self.gru = nn.GRU(2, omega, batch_first=True, bidirectional=True, dtype=torch.float64)
        self.eig = nn.Linear(2 * omega, 1, dtype=torch.float64)
        # the volatility MLP: 1 -> 64 -> 32 -> 16 -> 1, LeakyReLU (softplus applied in forward)
        layers, d = [], 1
        for h in VOL_LAYERS:
            layers += [nn.Linear(d, h, dtype=torch.float64), nn.LeakyReLU()]
            d = h
        self.vol = nn.Sequential(*layers, nn.Linear(d, 1, dtype=torch.float64))
        self.detach_v = detach_v

    def forward(self, R):
        """R: (B, t_in, n) daily returns, oldest first. Returns the precision (B, n, n) of eq. (11) and its pieces."""
        Bn, T, n = R.shape
        # lag module: r~ = (alpha / beta) tanh(252 beta r), alpha and beta per lag
        alpha, beta = torch.exp(self.a), torch.exp(self.b)
        Rt = (alpha / beta)[None, :, None] * torch.tanh(252.0 * beta[None, :, None] * R)
        # each transformed series standardised; correlation Z'Z / (T - 1) and its ascending spectrum
        mu = Rt.mean(1, keepdim=True)
        sd = Rt.std(1, keepdim=True)
        Z = (Rt - mu) / sd
        C = Z.transpose(1, 2) @ Z / (T - 1)
        lam, V = torch.linalg.eigh((C + C.transpose(1, 2)) / 2)
        if self.detach_v:
            V = V.detach()
        # BiGRU over the ascending eigenvalues with q = n / T at every step; shared linear layer and softplus give the
        # inverse eigenvalues
        x = torch.stack([lam, torch.full_like(lam, n / T)], dim=-1)
        h, _ = self.gru(x)
        inv_lam = torch.nn.functional.softplus(self.eig(h))[..., 0]
        inv_lam = inv_lam * n / inv_lam.sum(-1, keepdim=True)              # sum of the inverse eigenvalues = n
        lam_nn = 1.0 / inv_lam
        cdiag = (V * V * lam_nn[:, None, :]).sum(-1)                        # diag(V Lambda_NN V')
        Vn = V / torch.sqrt(cdiag)[..., None]                               # eq. (12)
        # the inverse volatilities: the MLP and softplus on each asset's standard deviation of the transformed returns
        inv_sig = torch.nn.functional.softplus(self.vol(sd.reshape(-1, 1))).reshape(Bn, n)
        inv_sig = inv_sig / inv_sig.mean(-1, keepdim=True)                  # eq. (19)
        A = inv_sig[..., None] * Vn                                         # D^-1 V_NN
        P = A @ (inv_lam[..., None] * A.transpose(1, 2))                    # eq. (11)
        return P, dict(lam=lam, lam_nn=lam_nn, inv_sig=inv_sig, sd=sd[:, 0], V=V, cdiag=cdiag)

    def covariance(self, pieces):
        """The exact inverse of eq. (11)'s precision: D_NN Diag(c)^1/2 V Lambda_NN V' Diag(c)^1/2 D_NN."""
        V, lam_nn, c, inv_sig = pieces["V"], pieces["lam_nn"], pieces["cdiag"], pieces["inv_sig"]
        A = (torch.sqrt(c) / inv_sig)[..., None] * V
        return A @ (lam_nn[..., None] * A.transpose(1, 2))


def gmv_from_precision(P):
    """GMV weights P 1 / (1' P 1) of a batch of precisions (B, n, n): (B, n)."""
    x = P @ torch.ones(P.shape[-1], 1, dtype=P.dtype)
    return (x / x.sum(-2, keepdim=True))[..., 0]


def net_loss(model, Rin, Rout):
    """n w' Sigma_out w (Sigma_out the second moments of the next HOLD days), mean over the batch, annualised."""
    P, _ = model(Rin)
    w = gmv_from_precision(P)
    S_out = Rout.transpose(1, 2) @ Rout / Rout.shape[1]
    return LOSS_SCALE * Rin.shape[2] * ((w[:, None, :] @ S_out @ w[:, :, None])[:, 0, 0]).mean()


def train_net(which, sd_i, steps, detach_v, log=print, check_only=False):
    """One seed: Adam, gradient norm clipped, a random date and a random n per step (a batch of random subsets);
    the states at the checkpoints of STEPS."""
    torch.set_num_threads(TORCH_THREADS)
    torch.use_deterministic_algorithms(True)
    R, _ = data()
    targets = train_targets(INTERNAL_END if which == "internal" else FINAL_END)
    # the dates, sizes and subsets from [SEED41, S_TRAIN, 0 (internal) or 1 (final), seed]; torch's initialisation
    # from [SEED41, S_TRAIN, 2, seed], so a seed starts from the same weights in both trainings
    rng = np.random.default_rng(seed(S_TRAIN, 0 if which == "internal" else 1, sd_i))
    torch.manual_seed(int(np.random.SeedSequence(seed(S_TRAIN, 2, sd_i)).generate_state(1)[0]))
    model = CovNet(detach_v=detach_v)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    states, losses, bad, t0 = {}, [], 0, time.perf_counter()
    for step in range(1, max(steps) + 1):
        # a random target date t and size n; BATCH random subsets of n assets; input the T_IN days before t, the
        # target the HOLD days from t (non-anticipating: the input ends at t - 1)
        t = int(rng.choice(targets))
        n = int(rng.integers(N_RANGE[0], N_RANGE[1] + 1))
        sub = np.stack([np.sort(rng.choice(R.shape[1], n, replace=False)) for _ in range(BATCH)])
        Rin = torch.tensor(np.stack([R[t - T_IN:t][:, s] for s in sub]))
        Rout = torch.tensor(np.stack([R[t:t + HOLD][:, s] for s in sub]))
        loss = net_loss(model, Rin, Rout)
        opt.zero_grad()
        loss.backward()
        finite = bool(torch.isfinite(loss)) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        # check_only (the trial's gradient check): a non-finite step is counted and skipped instead of stopping the run
        if not finite:
            bad += 1
            if check_only:
                continue
            raise RuntimeError(f"non-finite loss or gradient at step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        losses.append(float(loss))
        if step in steps:
            states[step] = copy.deepcopy(model.state_dict())
            log(f"  {which} seed {sd_i}: step {step}, mean loss of the last 500 {np.mean(losses[-500:]):.4f}, "
                f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return dict(states=states, losses=np.array(losses), bad=bad, seconds=time.perf_counter() - t0)


def net_covariances(states, dates, log=print, light=False):
    """The ensemble on the rebalancing dates (all 345 assets): the mean of the seeds' precisions, its exact inverse
    as the covariance, the seeds' precisions; also the eigenvalue profiles for the figure. light: the mean precision only."""
    torch.set_num_threads(TORCH_THREADS)
    torch.use_deterministic_algorithms(True)
    R, _ = data()
    models = []
    for st in states:
        m = CovNet()
        m.load_state_dict(st)
        m.eval()
        models.append(m)
    out, lam_nn = {}, []
    with torch.no_grad():
        for i in dates:
            Rin = torch.tensor(R[i - T_IN:i][None])
            Ps = []
            for m in models:
                P, pc = m(Rin)
                Ps.append(P[0].numpy())
                lam_nn.append(pc["lam_nn"][0].numpy())
            # the ensemble: the mean of the seeds' precisions, symmetrised; its exact inverse the covariance
            P = np.mean(Ps, axis=0)
            P = (P + P.T) / 2
            out[i] = P if light else (np.linalg.inv(P), P, Ps)
    return out, np.array(lam_nn)


DETACH_V = False                             # --trial: 200 steps with the eigenvector gradient, no non-finite value: kept


def net_task(task):
    """The portfolios of the network's ensemble covariance on a chunk of dates."""
    return dict(id=task["id"], weights={i: portfolios(S, i * 100 + 99, prec=P, descriptive=True) for i, (S, P) in task["covs"].items()})


# ---------------------------------------------------------------- measures
def holding_returns(weights, dates):
    """Daily returns of the portfolio held HOLD days from each rebalancing (buy and hold inside the period), net of
    COST per side times the turnover from the drifted previous portfolio (none at the first rebalancing)."""
    R, d = data()
    daily, net, turn, days = [], [], [], []
    prev = None
    for i in dates:
        w = weights[i]
        # buy and hold: the growth of each asset over the HOLD days, the portfolio's value and its daily returns
        G = np.cumprod(1 + R[i:i + HOLD], axis=0)
        V = G @ w
        r = V / np.r_[1.0, V[:-1]] - 1
        # turnover sum |w - w drifted| against the previous portfolio drifted to the end of its holding; the cost on
        # the first day
        tv = float(np.abs(w - prev).sum()) if prev is not None else np.nan
        rn = r.copy()
        if prev is not None:
            rn[0] -= COST * tv
        prev = w * G[-1] / V[-1]
        daily.append(r)
        net.append(rn)
        turn.append(tv)
        days.append(d[i:i + HOLD])
    return np.concatenate(daily), np.concatenate(net), np.array(turn), np.concatenate(days)


def ann_vol(r):
    """Annualised volatility (sqrt 252) of daily returns, as a fraction (not in %)."""
    return float(np.std(r, ddof=1) * np.sqrt(252))


def summary(r, rn, tv, days):
    """Measures of a portfolio's daily returns r (gross) and rn (net of costs): annualised volatility and mean return
    (times 252), Sharpe (gross, no risk-free rate), mean turnover per rebalancing (the first excluded), the
    volatility by calendar year."""
    years = pd.DatetimeIndex(days).year
    return dict(vol=ann_vol(r), vol_net=ann_vol(rn), ret=float(np.mean(r) * 252), ret_net=float(np.mean(rn) * 252),
                sharpe=float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(252)), turnover=float(np.nanmean(tv)),
                by_year={int(y): ann_vol(r[years == y]) for y in np.unique(years)})


def boot_test(a, b, rng):
    """Paired circular block bootstrap (blocks of BOOT_BLOCK days, BOOT_N resamplings) of s = log(var a / var b); the
    two-sided p of the centred bootstrap distribution: share of |s* - s| >= |s|."""
    s = float(np.log(np.var(a, ddof=1) / np.var(b, ddof=1)))
    T = len(a)
    nb = int(np.ceil(T / BOOT_BLOCK))
    # in batches of 1,000 resamplings: nb random block starts each, blocks wrapped around the end, cut to T days;
    # the same indices for a and b (paired)
    sb = []
    for _ in range(BOOT_N // 1000):
        st = rng.integers(0, T, (1000, nb))
        idx = ((st[:, :, None] + np.arange(BOOT_BLOCK)) % T).reshape(1000, -1)[:, :T]
        sb.append(np.log(a[idx].var(axis=1, ddof=1) / b[idx].var(axis=1, ddof=1)))
    sb = np.concatenate(sb)
    return s, float(np.mean(np.abs(sb - s) >= abs(s)))


def weights_md5(wd, dates):
    """md5 of the weights of the given dates stacked (dates, assets): the byte-for-byte check of the double run."""
    return hashlib.md5(np.ascontiguousarray(np.stack([wd[i] for i in dates])).tobytes()).hexdigest()


# ---------------------------------------------------------------- stage: evaluation of a period
def choose_steps(tag_states, dates, log):
    """The checkpoint with the lowest validation loss of the ensemble (the internal models, all 345 assets)."""
    R, _ = data()
    out = {}
    # per checkpoint: the mean over the dates of 252 n w' Sigma_out w, w the GMV of the ensemble's mean precision
    for s in STEPS:
        covs, _ = net_covariances([st["states"][s] for st in tag_states], dates, light=True)
        L = []
        for i, P in covs.items():
            x = P @ np.ones(len(P))
            w = x / x.sum()
            Ro = R[i:i + HOLD]
            L.append(LOSS_SCALE * len(w) * float(w @ (Ro.T @ Ro / HOLD) @ w))
        out[s] = float(np.mean(L))
    best = min(STEPS, key=lambda s: (out[s], s))
    log(f"  validation loss of the internal ensemble by number of steps: {out}; chosen {best}", flush=True)
    return best, out


def stage_evaluate(tag, period, workers, log=print, first=None, states_tag=None):
    """Every estimator and portfolio on the validation (period val) or on the test: the classical configurations
    (all on validation; on the test those chosen on validation, and C5) and the network's ensemble (internal models
    on validation, where the number of steps is chosen; final models on the test), each seed's P1 and P2; the
    measures. first: the first n rebalancings only (the double run); states_tag: the tag of seed 0's models. Cached as
    eval_<period>; writes exp41_<period>.csv and its md5 CSV."""
    t_all = time.perf_counter()
    # Average Oracle profiles and models of the period: the internal ones for validation, the final ones for the test
    which = "internal" if period == "val" else "final"
    dates = rebalances(*VAL) if period == "val" else rebalances(TEST_START)
    if first is not None:
        dates = dates[:first]
    ao = load("main", f"ao_{which}")["profile"]
    if period == "val":
        todo = {est: configs(est) for est in (*CLASSICAL, "C5")}
    else:
        sel = load("main", "selection")
        todo = {est: [(c, conf) for c, conf in configs(est) if c in {sel["chosen"][(est, p)] for p in PORTFOLIOS}]
                for est in CLASSICAL}
        todo["C5"] = configs("C5")
    log(f"\n=================== {period}: {len(dates)} rebalancings from {data()[1][dates[0]].date()}, "
        f"{sum(len(v) for v in todo.values())} classical configurations", flush=True)
    # one task per (estimator, configuration, chunk of dates), at most 13 chunks; code: the estimator's SA stream
    tasks = []
    for est, lst in todo.items():
        for c_id, conf in lst:
            for k, chunk in enumerate(np.array_split(np.array(dates), max(1, min(13, len(dates) // 4)))):
                tasks.append(dict(id=(est, c_id, k), est=est, cfg=c_id, conf=conf, dates=[int(x) for x in chunk],
                                  ao=ao if est == "C3" else None, code=list(TAGS).index(est), descriptive=True))
    res = pool_map(classical_task, tasks, workers, log, f"classical, {period}")
    W = {}
    for t, r in zip(tasks, res):
        for i, wd in r["weights"].items():
            for p, w in wd.items():
                W.setdefault((t["est"], t["cfg"], p), {})[i] = w
    # The network: the internal models (steps chosen here) on validation, the final models on the test
    st_tag = states_tag or "main"
    kind = "internal" if period == "val" else "final"
    # seed 0 from states_tag (the double run's retrained seed), the other seeds from main
    states = [load(st_tag if k == 0 else "main", f"train_{kind}_s{k}") for k in range(SEEDS)]
    # the number of steps chosen on the full validation only; otherwise the one chosen there
    if period == "val" and first is None:
        steps, vloss = choose_steps(states, dates, log)
        save(tag, "steps", dict(steps=steps, loss=vloss))
    else:
        steps, vloss = load("main", "steps")["steps"], None
    # In chunks of 60 dates (the matrices of a date take 5 MB); each seed's P1 and P2 here, the ensemble's in the pool
    lam_nn, lc = [], f"steps{steps}"
    for c0, chunk in enumerate(np.array_split(np.array(dates), int(np.ceil(len(dates) / 60)))):
        covs, lam = net_covariances([st["states"][steps] for st in states], [int(i) for i in chunk])
        lam_nn.append(lam)
        for i, (S, P, Ps) in covs.items():
            for k, Pk in enumerate(Ps):
                Pk = (Pk + Pk.T) / 2
                x = Pk @ np.ones(len(Pk))
                W.setdefault(("L", lc, f"P2_seed{k}"), {})[i] = x / x.sum()
                W.setdefault(("L", lc, f"P1_seed{k}"), {})[i] = gmv_long_only(np.linalg.inv(Pk))
        sub = np.array_split(np.array(list(covs)), min(len(covs), workers))
        ntasks = [dict(id=("L", c0, k), covs={int(i): covs[int(i)][:2] for i in sc}) for k, sc in enumerate(sub)]
        for r in pool_map(net_task, ntasks, workers, log, f"network, {period}, chunk {c0 + 1}"):
            for i, wd in r["weights"].items():
                for p, w in wd.items():
                    W.setdefault(("L", lc, p), {})[i] = w
        del covs
    lam_nn = np.concatenate(lam_nn)
    # Measures
    rows, series = [], {}
    for (est, c_id, p), wd in W.items():
        if len(wd) != len(dates):
            continue                                                         # P2 of a singular sample covariance
        r, rn, tv, days = holding_returns(wd, dates)
        series[(est, c_id, p)] = (r, rn)
        s = summary(r, rn, tv, days)
        rows.append(dict(est=est, cfg=c_id, portfolio=p, md5=weights_md5(wd, dates),
                         **{k: v for k, v in s.items() if k != "by_year"}, **{f"vol_{y}": v for y, v in s["by_year"].items()}))
    T = pd.DataFrame(rows).sort_values(["portfolio", "est", "cfg"], kind="stable")
    save(tag, f"eval_{period}", dict(T=T, W=W, series=series, dates=dates, steps=steps, vloss=vloss, lam_nn=lam_nn,
                                     days=days))
    T.drop(columns=["md5"]).to_csv(out_dir(tag) / f"exp41_{period}.csv", index=False)
    T[["est", "cfg", "portfolio", "md5"]].to_csv(out_dir(tag) / f"exp41_{period}_md5.csv", index=False)
    log(f"  {period}: {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)
    return T


def stage_select(log=print):
    """Each classical estimator's configuration and the best classical, per portfolio, by the validation volatility;
    the stop: the network at least STOP_GAIN below the best classical on P1."""
    T = load("main", "eval_val")["T"]
    # per portfolio: each estimator's configuration of lowest validation volatility (ties: the cfg id); the best
    # classical among C0-C4 (ties: that order)
    chosen, best, rows = {}, {}, []
    for p in PORTFOLIOS:
        g = T[T.portfolio == p]
        for est in (*CLASSICAL, "C5"):
            h = g[g.est == est]
            if len(h):
                r = h.sort_values(["vol", "cfg"], kind="stable").iloc[0]
                chosen[(est, p)] = r.cfg
                rows.append(dict(portfolio=p, est=est, cfg=r.cfg, vol=r.vol))
        cand = [x for x in rows if x["portfolio"] == p and x["est"] in CLASSICAL]
        best[p] = min(cand, key=lambda x: (x["vol"], CLASSICAL.index(x["est"])))["est"]
    S = pd.DataFrame(rows)
    vl = float(T[(T.est == "L") & (T.portfolio == "P1")].vol.iloc[0])
    vc = float(S[(S.portfolio == "P1") & (S.est == best["P1"])].vol.iloc[0])
    # the stop (preregistered): passed only if the network's P1 volatility is at least STOP_GAIN (relative) below the
    # best classical's; otherwise the test 2016-2025 is not touched (no final training either)
    passed = vl <= (1 - STOP_GAIN) * vc
    save("main", "selection", dict(chosen=chosen, best=best, passed=passed, vol_net=vl, vol_best=vc, S=S))
    (cache_dir("main") / "stop.txt").write_text("passed" if passed else "stop")
    log(f"  stop (P1, validation): network {100 * vl:.3f}% against the best classical {best['P1']} {100 * vc:.3f}% "
        f"(gain {100 * (1 - vl / vc):.2f}%; needed {100 * STOP_GAIN:.0f}%): {'passed' if passed else 'STOP'}", flush=True)
    return passed


# ---------------------------------------------------------------- report
def row_of(T, est, cfg, p):
    """The row of (estimator, configuration, portfolio) in the measures T, or None."""
    g = T[(T.est == est) & (T.cfg == cfg) & (T.portfolio == p)]
    return g.iloc[0] if len(g) else None


def lag_profile(states):
    """alpha and beta per lag (lag 1 = the most recent day) of each seed, and the power-law fit of alpha."""
    A = np.array([np.exp(st["a"].numpy())[::-1] for st in states])
    B = np.array([np.exp(st["b"].numpy())[::-1] for st in states])
    lag = np.arange(1, A.shape[1] + 1)
    # the power law alpha ~ lag^-gamma: OLS of log(mean alpha over the seeds) on log(lag), and its R^2
    y = np.log(A.mean(axis=0))
    X = np.column_stack([np.ones(len(lag)), np.log(lag)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - np.sum((y - X @ coef) ** 2) / np.sum((y - y.mean()) ** 2)
    return lag, A, B, dict(gamma=float(-coef[1]), r2=float(r2))


def figure(E, states, ao_prof, ao_key, period, log=print):
    """Lag weights (log-log, with the power-law fit) and the eigenvalue profile by rank: the network against QIS,
    the Average Oracle and the sample, means over the period's rebalancing dates (n = 345, each normalised to mean 1)."""
    import matplotlib.pyplot as plt
    use_thesis_style()
    R, _ = data()
    lag, A, B, fit = lag_profile(states)
    # QIS and the sample on the standardised T_IN returns before each date, as the network's input correlation
    qis_l, smp_l = [], []
    for i in E["dates"]:
        X = R[i - T_IN:i]
        Z = (X - X.mean(0)) / X.std(0, ddof=1)
        qis_l.append(QIS.qis(Z)[1])
        smp_l.append(np.linalg.eigvalsh(Z.T @ Z / (T_IN - 1)))
    norm = lambda v: v / v.mean()
    prof = {"network": norm(np.mean(E["lam_nn"], axis=0)), "QIS": norm(np.mean(qis_l, axis=0)),
            "Average Oracle": norm(ao_prof[ao_key]), "sample": norm(np.mean(smp_l, axis=0))}
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.6))
    for k in range(len(A)):
        ax[0].loglog(lag, A[k], color=CLOUD if k else MUTED, lw=0.7)
    ax[0].loglog(lag, np.exp(np.polyval(np.polyfit(np.log(lag), np.log(A.mean(0)), 1), np.log(lag))),
                 color=ACCENT, lw=1.2, label=f"power law, exponent {-fit['gamma']:.2f}")
    ax[0].set_xlabel("lag (days)")
    ax[0].set_ylabel(r"learned weight $\alpha$")
    ax[0].legend(fontsize=6)
    rank = np.arange(1, len(prof["QIS"]) + 1)
    for (name, v), col in zip(prof.items(), (ACCENT, INK, "#1baf7a", CLOUD)):
        ax[1].semilogy(rank, v, color=col, lw=1.0, label=name)
    ax[1].set_xlabel("rank (ascending)")
    ax[1].set_ylabel("eigenvalue / mean")
    ax[1].legend(fontsize=6)
    fig.tight_layout()
    path = save_figure(fig, "covnet_profiles")
    log(f"  figure: {path}; lag weights: power-law exponent {-fit['gamma']:.3f} (R^2 {fit['r2']:.3f}), alpha at lags 1, 5, 21, "
        f"250, 750: {', '.join(f'{A.mean(0)[l - 1]:.3f}' for l in (1, 5, 21, 250, 750))}; clip level alpha/beta at the same lags: "
        f"{', '.join(f'{(A / B).mean(0)[l - 1]:.1f}' for l in (1, 5, 21, 250, 750))}")
    return fit, prof


def report(log=print):
    """Validation tables and the stop; if the stop was passed, the test tables, R1 (P1, the paired block bootstrap
    against the best classical of validation), R2 (P3, P4, Holm on the 2) and the descriptive tests; the turnover on
    P1, the figure, the predictions; the macros (prefix Covnet) unless --smoke."""
    pd.set_option("display.width", 220)
    sel, V = load("main", "selection"), load("main", "eval_val")
    T = V["T"]
    lcfg = f"steps{V['steps']}"
    rows = []
    for p in PORTFOLIOS:
        for est in ("L", *CLASSICAL, "C5"):
            c = lcfg if est == "L" else sel["chosen"].get((est, p))
            r = row_of(T, est, c, p) if c else None
            if r is not None:
                rows.append(dict(portfolio=p, est=est, cfg=c, vol=100 * r.vol, vol_net=100 * r.vol_net, turnover=r.turnover))
    Sv = pd.DataFrame(rows)
    log("=================== validation 2013-2015: annualised volatility (%) by estimator (its configuration chosen on "
        "validation, per portfolio) and portfolio")
    log(Sv.pivot_table(index="est", columns="portfolio", values="vol", sort=False).to_string(float_format=lambda x: f"{x:.3f}"))
    log("  configurations: " + "; ".join(f"{p}: " + ", ".join(f"{e} {sel['chosen'][(e, p)]}" for e in (*CLASSICAL, "C5")
                                                            if (e, p) in sel["chosen"]) for p in PORTFOLIOS))
    log(f"  best classical per portfolio: {sel['best']}; network: {V['steps']} steps (validation loss {V['vloss']})")
    log(f"  every configuration:\n" + T[["est", "cfg", "portfolio", "vol", "turnover"]].assign(vol=100 * T.vol)
        .pivot_table(index=["est", "cfg"], columns="portfolio", values="vol").to_string(float_format=lambda x: f"{x:.3f}"))
    log(f"  stop: network {100 * sel['vol_net']:.3f}% against {sel['best']['P1']} {100 * sel['vol_best']:.3f}% "
        f"(gain {100 * (1 - sel['vol_net'] / sel['vol_best']):.2f}%, needed {100 * STOP_GAIN:.0f}%) -> "
        f"{'passed' if sel['passed'] else 'STOP: the test is not touched'}")
    disp = T[T.portfolio.str.contains("seed")][["portfolio", "vol"]].assign(vol=lambda x: 100 * x.vol)
    log("  dispersion of the seeds (validation, each seed alone):\n" + disp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    out = dict(Sv=Sv, passed=sel["passed"])
    n = Numbers()
    for r in Sv.itertuples():
        n.set(f"covnet_val_{PTAGS[r.portfolio]}_{TAGS[r.est]}_vol", r.vol, 2)
    n.set("covnet_stop", "passed" if sel["passed"] else "stop").set("covnet_stop_gain", 100 * (1 - sel["vol_net"] / sel["vol_best"]), 2)
    n.set("covnet_steps", V["steps"], 0)
    for p, e in sel["best"].items():
        n.set(f"covnet_best_{PTAGS[p]}", TAGS[e])
    # the models of the figure: the final ones if the test was run, else the internal ones
    states_kind = "final" if sel["passed"] else "internal"
    states = [load("main", f"train_{states_kind}_s{k}")["states"][V["steps"]] for k in range(SEEDS)]
    # predictions 1 (the stop passed) and 4 (C3 or C4 the best classical on P1) here; 2 and 3 only if the test was
    # run; 5 (the network's turnover at least twice the best classical's) on the test if run, else on validation
    pred = dict(p1=bool(sel["passed"]), p4=sel["best"]["P1"] in ("C3", "C4"))
    tv_period = V
    if sel["passed"]:
        E = load("main", "eval_test")
        Tt = E["T"]
        rows = []
        for p in PORTFOLIOS:
            for est in ("L", *CLASSICAL, "C5"):
                c = lcfg if est == "L" else sel["chosen"].get((est, p))
                r = row_of(Tt, est, c, p) if c else None
                if r is not None:
                    rows.append(dict(portfolio=p, est=est, cfg=c, vol=100 * r.vol, vol_net=100 * r.vol_net, turnover=r.turnover,
                                     sharpe=r.sharpe))
            # the descriptive variants of P3 and P4 for the network and the best classical
            for var in ("trunc", "sa"):
                for est in ("L", sel["best"].get(p)):
                    if p in ("P3", "P4"):
                        c = lcfg if est == "L" else sel["chosen"][(est, p)]
                        r = row_of(Tt, est, c, f"{p}_{var}")
                        if r is not None:
                            rows.append(dict(portfolio=f"{p}_{var}", est=est, cfg=c, vol=100 * r.vol, vol_net=100 * r.vol_net,
                                             turnover=r.turnover, sharpe=r.sharpe))
        St = pd.DataFrame(rows)
        log("\n=================== test 2016-2025 (models frozen): volatility, volatility net of 5 bp per side (%), turnover per "
            "rebalancing")
        log(St.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        # the network against every classical on its chosen configuration, gross daily returns, one bootstrap stream
        rng = np.random.default_rng(seed(S_BOOT))
        tests = []
        for p in PORTFOLIOS:
            a = E["series"][("L", lcfg, p)][0]
            for est in (*CLASSICAL, "C5"):
                c = sel["chosen"].get((est, p))
                if c is None or (est, c, p) not in E["series"]:
                    continue
                b = E["series"][(est, c, p)][0]
                s, pv = boot_test(a, b, rng)
                years = pd.DatetimeIndex(E["days"]).year
                lower = sum(ann_vol(a[years == y]) < ann_vol(b[years == y]) for y in np.unique(years))
                tests.append(dict(portfolio=p, classical=est, best=est == sel["best"][p], log_var_ratio=s, p=pv,
                                  years_lower=int(lower), years=len(np.unique(years))))
        Tb = pd.DataFrame(tests)
        # R1: s = log(var_L / var_C) < 0 with p <= 0.05 on P1; R2: the same on P3 and P4 after Holm, both must hold
        r1 = Tb[(Tb.portfolio == "P1") & Tb.best].iloc[0]
        R1 = bool(r1.log_var_ratio < 0 and r1.p <= 0.05)
        r2 = Tb[Tb.portfolio.isin(["P3", "P4"]) & Tb.best].copy()
        r2["p_holm"] = EXP40.EXP38.holm(r2.p.to_numpy())
        r2["holds"] = (r2.log_var_ratio < 0) & (r2.p_holm <= 0.05)
        log(f"\n  R1 (P1, network against {sel['best']['P1']}): log(var_L / var_C) {r1.log_var_ratio:+.4f}, p {r1.p:.4f} -> "
            f"{'holds' if R1 else 'does not hold'}")
        log("  R2 (P3, P4 against their best classical, Holm on 2):\n" + r2.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        log("  the network against every classical (descriptive):\n" + Tb.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        disp = Tt[Tt.portfolio.str.contains("seed")][["portfolio", "vol"]].assign(vol=lambda x: 100 * x.vol)
        log("  dispersion of the seeds (test, each seed alone):\n" + disp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        pred.update(p2=R1, p3=bool(r2.holds.all()))
        for r in St.itertuples():
            k = f"covnet_test_{ptag(r.portfolio)}_{TAGS[r.est]}"
            n.set(f"{k}_vol", r.vol, 2).set(f"{k}_volnet", r.vol_net, 2).set(f"{k}_turnover", r.turnover, 3)
        n.set("covnet_rone_ratio", r1.log_var_ratio, 4).set("covnet_rone_p", p_value(r1.p)).set("covnet_rone", "yes" if R1 else "no")
        for r in r2.itertuples():
            n.set(f"covnet_rtwo_{PTAGS[r.portfolio]}_ratio", r.log_var_ratio, 4).set(f"covnet_rtwo_{PTAGS[r.portfolio]}_p", p_value(r.p_holm))
        n.set("covnet_rtwo", "yes" if bool(r2.holds.all()) else "no")
        out.update(St=St, Tb=Tb, R1=R1, r2=r2)
        tv_period = E
    tvl = float(tv_period["T"][(tv_period["T"].est == "L") & (tv_period["T"].portfolio == "P1")].turnover.iloc[0])
    tvc = float(tv_period["T"][(tv_period["T"].est == sel["best"]["P1"]) & (tv_period["T"].cfg == sel["chosen"][(sel["best"]["P1"], "P1")])
                               & (tv_period["T"].portfolio == "P1")].turnover.iloc[0])
    pred["p5"] = tvl >= 2 * tvc
    log(f"  turnover per rebalancing on P1 ({'test' if sel['passed'] else 'validation'}): network {tvl:.3f}, best classical {tvc:.3f}")
    # the figure's Average Oracle profile: C3's configuration chosen for P1 (W and h parsed from its cfg id)
    ao_which = "final" if sel["passed"] else "internal"
    ao = load("main", f"ao_{ao_which}")["profile"]
    c3 = sel["chosen"][("C3", "P1")]
    fit, prof = figure(tv_period, states, ao, (int(c3.split("_")[0][1:]), int(c3.split("_h")[1])), "test" if sel["passed"] else "val", log)
    n.set("covnet_lag_exponent", -fit["gamma"], 3).set("covnet_lag_rsq", fit["r2"], 3)
    log(f"\npredictions, outcomes: {pred}")
    for k, v in pred.items():
        n.set(f"covnet_prediction_{['one', 'two', 'three', 'four', 'five'][int(k[1]) - 1]}", "yes" if v else "no")
    if not SMOKE:
        n.write()
    return out


def compare(log=print):
    """The second run: one seed retrained (its weights against main's, maximum difference) and the first REPRO_DATES
    rebalancings evaluated again (the classical portfolios byte for byte, md5 of the weights)."""
    sel = load("main", "selection")
    kind, period = ("final", "test") if sel["passed"] else ("internal", "val")
    steps = load("main", "steps")["steps"]
    a, b = load("main", f"train_{kind}_s0")["states"][steps], load("repro", f"train_{kind}_s0")["states"][steps]
    dmax = max(float((a[k] - b[k]).abs().max()) for k in a)
    M, Rp = load("main", f"eval_{period}"), load("repro", f"eval_{period}")
    dates = Rp["dates"]
    rows = []
    for key, wd in Rp["W"].items():
        if key in M["W"] and len(wd) == len(dates):
            rows.append(dict(est=key[0], cfg=key[1], portfolio=key[2], same=weights_md5(M["W"][key], dates) == weights_md5(wd, dates)))
    C = pd.DataFrame(rows)
    cls = C[C.est != "L"]
    lines = [f"network seed 0 ({kind}, {steps} steps) retrained: largest absolute difference of the weights {dmax:.3g}",
             f"classical portfolios on the first {len(dates)} rebalancings of the {period}: {int(cls.same.sum())}/{len(cls)} identical "
             f"(md5 of the weights)", f"network portfolios: {int(C[C.est == 'L'].same.sum())}/{int((C.est == 'L').sum())} identical"]
    for x in lines:
        log("  " + x)
    (cfg.RESULTS / "exp41_repro_md5.txt").write_text("\n".join(lines) + "\n")
    Numbers().set("covnet_repro_classical", "yes" if bool(cls.same.all()) else "no").set("covnet_repro_net_diff", f"{dmax:.1e}").write()


# ---------------------------------------------------------------- checks and the trial
# The original QIS function of QIS.py (github.com/pald22/covShrinkage, pandas, eig), executed by qis_checks only
QIS_ORIGINAL = '''
def QIS_original(Y, k=None):
    import math
    import numpy as np
    import pandas as pd
    N = Y.shape[0]
    p = Y.shape[1]
    if (k is None or math.isnan(k)):
        Y = Y.sub(Y.mean(axis=0), axis=1)
        k = 1
    n = N-k
    c = p/n
    sample = pd.DataFrame(np.matmul(Y.T.to_numpy(),Y.to_numpy()))/n
    sample = (sample+sample.T)/2
    lambda1, u = np.linalg.eig(sample)
    lambda1 = lambda1.real
    u = u.real
    lambda1 = lambda1.real.clip(min=0)
    dfu = pd.DataFrame(u,columns=lambda1)
    dfu.sort_index(axis=1,inplace = True)
    lambda1 = dfu.columns
    h = (min(c**2,1/c**2)**0.35)/p**0.35
    invlambda = 1/lambda1[max(1,p-n+1)-1:p]
    dfl = pd.DataFrame()
    dfl['lambda'] = invlambda
    Lj = dfl[np.repeat(dfl.columns.values,min(p,n))]
    Lj = pd.DataFrame(Lj.to_numpy())
    Lj_i = Lj.subtract(Lj.T)
    theta = Lj.multiply(Lj_i).div(Lj_i.multiply(Lj_i).add(Lj.multiply(Lj)*h**2)).mean(axis = 0)
    Htheta = Lj.multiply(Lj*h).div(Lj_i.multiply(Lj_i).add(Lj.multiply(Lj)*h**2)).mean(axis = 0)
    Atheta2 = theta**2+Htheta**2
    if p<=n:
         delta = 1 / ((1-c)**2*invlambda+2*c*(1-c)*invlambda*theta +c**2*invlambda*Atheta2)
         delta = delta.to_numpy()
    else:
        delta0 = 1/((c-1)*np.mean(invlambda.to_numpy()))
        delta = np.repeat(delta0,p-n)
        delta = np.concatenate((delta, 1/(invlambda*Atheta2)), axis=None)
    deltaQIS = delta*(sum(lambda1)/sum(delta))
    temp1 = dfu.to_numpy()
    temp2 = np.diag(deltaQIS)
    temp3 = dfu.T.to_numpy().conjugate()
    sigmahat = pd.DataFrame(np.matmul(np.matmul(temp1,temp2),temp3))
    return sigmahat, deltaQIS
'''

# The script that --qpcheck runs in the isolated cvxpy environment: Clarabel on each saved case, tolerances 1e-15
CVXPY_SCRIPT = '''
import sys, json
import numpy as np
import cvxpy as cp
z = np.load(sys.argv[1])
out = []
for k in range(int(z["n"])):
    S = z[f"S{k}"]
    w = cp.Variable(len(S))
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(S))), [cp.sum(w) == 1, w >= 0])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-15, tol_gap_rel=1e-15, tol_feas=1e-14, max_iter=500)
    x = np.asarray(w.value)
    out.append(dict(case=k, status=prob.status, obj=float(x @ S @ x), sum=float(x.sum()), min=float(x.min())))
json.dump(out, open(sys.argv[2], "w"))
'''


def qis_checks(log=print):
    """QIS: the port against the original function (the shrunk eigenvalues always; the matrix where the sample
    covariance is not singular: with p > N - 1 the original's eig returns null-space eigenvectors that are not
    orthonormal, so its matrix is not the estimator there), T >> N close to the sample covariance, identity close to 1."""
    rng = np.random.default_rng(seed(S_QP, 9))
    ns = {}
    exec(QIS_ORIGINAL, ns)
    gaps, egaps, defects = [], [], []
    # random correlated data, (observations, variables): two cases with p < N - 1, two with p > N - 1
    for N, p in ((300, 100), (1000, 345), (200, 345), (250, 345)):
        A = rng.normal(size=(p, p)) / np.sqrt(p)
        Y = rng.normal(size=(N, p)) @ (A + np.eye(p))
        o, od = ns["QIS_original"](pd.DataFrame(Y))
        m, md, _ = QIS.qis(Y)
        egaps.append(float(np.max(np.abs(np.asarray(od, float) - md)) / np.max(md)))
        if p <= N - 1:
            o = o.to_numpy()
            gaps.append(float(np.max(np.abs(o - m)) / np.max(np.abs(o))))
        else:
            S = np.cov(Y.T)
            u = np.linalg.eig((S + S.T) / 2)[1].real
            defects.append(float(np.max(np.abs(u.T @ u - np.eye(p)))))
    p = 50
    A = rng.normal(size=(p, p)) / np.sqrt(p) + np.eye(p)
    Y = rng.normal(size=(50_000, p)) @ A
    S = np.cov(Y.T)
    big_T = float(np.linalg.norm(QIS.qis(Y)[0] - S) / np.linalg.norm(S))
    Y = rng.normal(size=(1000, 200))
    ev = QIS.qis(Y)[1]
    ev_s = np.linalg.eigvalsh(np.cov(Y.T))
    out = dict(port_gap=max(gaps), eig_gap=max(egaps), eig_defect=min(defects), big_T_gap=big_T, identity_min=float(ev.min()),
               identity_max=float(ev.max()), sample_min=float(ev_s.min()), sample_max=float(ev_s.max()))
    out["ok"] = bool(out["port_gap"] < 1e-8 and out["eig_gap"] < 1e-8 and big_T < 0.01 and 0.8 < ev.min() and ev.max() < 1.2)
    log(f"QIS checks: the port against the original QIS.py, largest relative gap of the matrix {out['port_gap']:.1e} (p < N), "
        f"of the shrunk eigenvalues {out['eig_gap']:.1e} (also p > N; there the original's eig gives a non-orthonormal null "
        f"basis, defect of V'V - I at least {out['eig_defect']:.2f}, so only the port's matrix is the estimator); T = 50,000 >> N = 50: "
        f"relative Frobenius distance to the sample covariance {big_T:.2e}; true covariance the identity (N = 200, T = 1,000): "
        f"QIS eigenvalues {out['identity_min']:.3f}-{out['identity_max']:.3f} (sample {out['sample_min']:.3f}-{out['sample_max']:.3f}); "
        f"ok {out['ok']}")
    return out


def qp_cases(tag, log=print):
    """20 long-only GMV problems from training-period covariances (sample of 250 and 750 days, Ledoit-Wolf, QIS),
    solved by the active set; saved for cvxpy."""
    R, _ = data()
    rng = np.random.default_rng(seed(S_QP, 1))
    end = last_index(INTERNAL_END)
    cases, mine, times = {}, [], []
    for k in range(20):
        i = int(rng.integers(T_IN, end))
        est, conf = [("C0", dict(W=250)), ("C0", dict(W=750)), ("C1", dict(W=500)), ("C2", dict(W=500))][k % 4]
        S = estimate(est, conf, i)
        t0 = time.perf_counter()
        w = gmv_long_only(S)
        times.append(time.perf_counter() - t0)
        cases[f"S{k}"] = S
        mine.append(dict(case=k, est=est, W=conf["W"], obj=float(w @ S @ w), nonzero=int((w > 0).sum())))
    path = cache_dir(tag) / "qp_cases.npz"
    np.savez(path, n=20, **cases)
    save(tag, "qp_mine", mine)
    log(f"QP: 20 cases saved ({path}); the active set: median {1000 * np.median(times):.0f} ms, nonzero weights "
        f"{min(x['nonzero'] for x in mine)}-{max(x['nonzero'] for x in mine)}")
    return np.median(times)


def stage_qpcheck(tag, cvxpy_python, log=print):
    """The 20 saved QP cases solved by cvxpy (Clarabel) with the interpreter cvxpy_python (an isolated environment,
    run with -I); the active set's objectives compared with cvxpy's, relative gap within 1e-8, every status optimal."""
    script = cache_dir(tag) / "qp_cvxpy.py"
    script.write_text(CVXPY_SCRIPT)
    out = cache_dir(tag) / "qp_cvxpy.json"
    import subprocess
    subprocess.run([cvxpy_python, "-I", str(script), str(cache_dir(tag) / "qp_cases.npz"), str(out)], check=True)
    cv = json.loads(out.read_text())
    mine = load(tag, "qp_mine")
    rel = [(m["obj"] - c["obj"]) / c["obj"] for m, c in zip(mine, cv)]
    ok = all(abs(x) <= 1e-8 for x in rel) and all(c["status"] == "optimal" for c in cv)
    log(f"QP against cvxpy (Clarabel, tolerances 1e-15) on 20 cases: relative gap of the objective (active set - cvxpy) "
        f"{min(rel):+.1e} to {max(rel):+.1e}; statuses {sorted(set(c['status'] for c in cv))}; within 1e-8: {ok}")
    save(tag, "qp_check", dict(rel=rel, cvxpy=cv, ok=ok))
    return ok


def trial(tag, workers, log=print):
    """The times and the checks, on the training period only."""
    t_all = time.perf_counter()
    R, d = data()
    log(f"data: {R.shape[1]} assets, {len(d)} days of simple returns, {d[0].date()} - {d[-1].date()}; validation "
        f"{len(rebalances(*VAL))} rebalancings, test {len(rebalances(TEST_START))}; internal training targets "
        f"{len(train_targets(INTERNAL_END))}, final {len(train_targets(FINAL_END))}")
    qc = qis_checks(log)
    t_qp = qp_cases(tag, log)
    # the timed pieces on one date of the training period, 200 days before its end
    i = int(last_index(INTERNAL_END)) - 200
    S = estimate("C2", dict(W=500), i)
    tm = {}
    for name, f in (("QIS W=500", lambda: estimate("C2", dict(W=500), i)), ("Ledoit-Wolf W=500", lambda: estimate("C1", dict(W=500), i)),
                    ("greedy K=20", lambda: EXP40.greedy_in(S, 20, np.arange(345), EXP40.Clock("evals", 10 ** 12), EXP40.Best())),
                    ("portfolios (all, one date)", lambda: portfolios(S, 0))):
        t0 = time.perf_counter()
        f()
        tm[name] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ao_task(dict(id=0, W=750, days=np.arange(i - 20, i), end=i + 30))
    tm["Average Oracle, per date"] = (time.perf_counter() - t0) / 20
    log("pieces (s): " + ", ".join(f"{k} {v:.3f}" for k, v in tm.items()) + f", long-only QP {t_qp:.3f}")
    # The network: one step at n = 345 and n = 200, with and without the eigenvector gradient
    torch.set_num_threads(TORCH_THREADS)
    rng = np.random.default_rng(0)
    steps_t = {}
    for dv in (False, True):
        m = CovNet(detach_v=dv)
        opt = torch.optim.Adam(m.parameters(), lr=LR)
        for n in (345, 200):
            ts = []
            for _ in range(3):
                sub = np.stack([np.sort(rng.choice(345, n, replace=False)) for _ in range(BATCH)])
                Rin = torch.tensor(np.stack([R[i - T_IN:i][:, s] for s in sub]))
                Rout = torch.tensor(np.stack([R[i:i + HOLD][:, s] for s in sub]))
                t0 = time.perf_counter()
                loss = net_loss(m, Rin, Rout)
                opt.zero_grad()
                loss.backward()
                opt.step()
                ts.append(time.perf_counter() - t0)
            steps_t[(dv, n)] = min(ts)
    log("training step (s, batch 16, 4 threads): " + ", ".join(f"{'eigenvectors detached' if dv else 'eigenvector gradient'} "
                                                               f"n = {n}: {v:.3f}" for (dv, n), v in steps_t.items()))
    # the eigenvector gradient is kept if 200 internal training steps with it give no non-finite loss or gradient
    chk = train_net("internal", 0, (200,), detach_v=False, log=log, check_only=True)
    detach = chk["bad"] > 0
    log(f"eigenvector gradient: 200 steps, non-finite loss or gradient in {chk['bad']}: "
        f"{'detached (no gradient through the eigenvectors)' if detach else 'kept'}; {chk['seconds']:.0f} s")
    t_step = steps_t[(detach, 200)]
    # estimates in seconds (the factor 1.3 a margin); the pool's stages divided by the workers
    n_ao = sum(last_index(e) - W for e in (INTERNAL_END, FINAL_END) for W in WINDOWS)
    est = {"Average Oracle (both periods)": n_ao * tm["Average Oracle, per date"] / workers,
           "internal training (3 seeds in parallel)": max(STEPS) * t_step * 1.3,
           "final training (3 seeds in parallel, at most)": max(STEPS) * t_step * 1.3,
           "validation (20 classical configurations, the network)": 21 * len(rebalances(*VAL)) * tm["portfolios (all, one date)"] / workers * 1.3,
           "test (at most 21 configurations)": 21 * len(rebalances(TEST_START)) * tm["portfolios (all, one date)"] / workers * 1.3,
           "second run": max(STEPS) * t_step * 1.3 + 21 * REPRO_DATES * tm["portfolios (all, one date)"] / workers * 1.3}
    log("estimates (minutes): " + "; ".join(f"{k} {v / 60:.0f}" for k, v in est.items())
        + f"; together {sum(est.values()) / 3600:.2f} h (rule: above 5 h, steps {{2000, 4000}}, then 2 seeds)")
    save(tag, "trial", dict(qis=qc, steps_t=steps_t, detach=detach, bad=chk["bad"], est=est, tm=tm))
    log(f"trial: {(time.perf_counter() - t_all) / 60:.1f} min")


# ---------------------------------------------------------------- command line
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for f in ("trial", "qpcheck", "calibrate", "train", "evaluate", "select", "report", "compare"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--which", default="internal", choices=("internal", "final"))
    ap.add_argument("--period", default="val", choices=("val", "test"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--first", type=int, default=None)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--cvxpy-python", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="calibrate, train (20 steps), evaluate a half-year of the training period, select, report")
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.smoke:
        # A dry run of the code paths on the training period only (2011 H2 in place of the validation)
        SMOKE, VAL, STEPS = True, ("2011-07-01", "2011-12-31"), (10, 20)
        stage_calibrate("main", "internal", a.workers)
        for k in range(SEEDS):
            save("main", f"train_internal_s{k}", train_net("internal", k, STEPS, DETACH_V))
        stage_evaluate("main", "val", a.workers)
        stage_select()
        report()
    if a.trial:
        trial(a.tag, a.workers)
    if a.qpcheck:
        assert stage_qpcheck(a.tag, a.cvxpy_python)
    if a.calibrate:
        stage_calibrate(a.tag, a.which, a.workers)
    # --train: internal with the checkpoints of STEPS; final to the number of steps chosen on validation
    if a.train:
        assert DETACH_V is not None, "set DETACH_V from the trial first"
        res = train_net(a.which, a.seed, STEPS if a.which == "internal" else (load("main", "steps")["steps"],), DETACH_V)
        save(a.tag, f"train_{a.which}_s{a.seed}", res)
    if a.evaluate:
        stage_evaluate(a.tag, a.period, a.workers, first=a.first, states_tag=a.tag if a.tag != "main" else None)
    if a.select:
        stage_select()
    if a.report:
        report()
    if a.compare:
        compare()
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")
