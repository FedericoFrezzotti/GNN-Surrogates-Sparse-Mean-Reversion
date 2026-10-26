"""Replication of Guijarro-Ordonez, Pelger and Zanotti, "Deep Learning
Statistical Arbitrage" (arXiv:2106.04028v2), stage 1: the paper's conditions on
our data up to 2016. Preregistered in results/exp33_preregistration.md
(committed alone before any computation on the real data), with the table of
the paper's specification and ours.

Data: the 345 complete series, exp32's trading panel (holidays dropped), cut at
2016-12-31 when loaded; excess returns over the 1-month Treasury (FRED DGS1MO
of the previous day). Residuals: every day t, PCA on the correlation of days
t-252..t-1, 5 eigenportfolios w^F = v / sd, loadings by OLS (no intercept) on
days t-60..t-1, eps_t = R_t - beta w^F' R_t = Phi_{t-1} R_t, out of sample.
Signal input: the cumulative residuals of the last 30 days. Models:
OU+Threshold (AR(1), s beyond +-1.25 with R^2 > 0.25), Fourier+FFN (real FFT,
hidden 16-8-4) and CNN+Transformer (2 causal conv layers of 8 filters of size
2 with instance norm and a residual connection, one post-norm transformer layer
with 4 heads, a linear allocation from the last position). Stock weights
Phi' w / ||Phi' w||_1. Networks trained to maximise the Sharpe ratio on a
rolling window of 1,000 days, refitted every 125 days, batches of 125 days,
100 epochs, Adam 1e-3; 3 seeds each, run in worker processes with fixed threads.
Timing (a): weights from information up to t-1 on the return of t (the paper);
(b): the same weights on the return of t+1. No costs; turnover and break-even.
"""
import sys, pathlib, time, argparse, hashlib, importlib.util, math, tempfile, shutil
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import dataclass
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.linalg import eigh
import torch
import torch.nn as nn

import config as cfg
from src.data_io import load_prices
from src.reporting import Numbers, p_value


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """The module experiments/<name>.py, executed and returned."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP32 = _load("exp32_residual_ltr")          # trading_panel, lw_sharpe_test
# The three models of the paper (OU+Threshold, Fourier+FFN, CNN+Transformer); NETS are the two that are trained
MODELS = ("ou", "fourier", "cnn")
NETS = ("fourier", "cnn")
TIMINGS = ("paper", "delay")                 # (a) weights of t-1 on R_t; (b) the same weights on R_{t+1}
# Seed numbers spelt in letters for the LaTeX macro names (letters only)
SEED_TAGS = ("one", "two", "three")
# Trading days a year: annualisation of mu, sigma and the Sharpe ratio
YEAR = 252


@dataclass(frozen=True)
class Spec:
    """The windows of the paper (cfg) or smaller ones for the checks."""
    corr_days: int = cfg.REPL_CORR_DAYS
    beta_days: int = cfg.REPL_BETA_DAYS
    factors: int = cfg.REPL_FACTORS
    lookback: int = cfg.REPL_LOOKBACK
    train_days: int = cfg.REPL_TRAIN_DAYS
    refit: int = cfg.REPL_REFIT
    batch: int = cfg.REPL_BATCH
    epochs: int = cfg.REPL_EPOCHS

    @property
    def first_residual(self):          # day index of the first residual: corr_days returns before it
        """Day index of the first residual (day 0 has no return)."""
        return self.corr_days + 1

    @property
    def first_test(self):              # first day traded out of sample (timing a)
        """Day index of the first out-of-sample day: lookback days of residuals for the first input, then
        train_days days for the first training window."""
        return self.first_residual + self.lookback + self.train_days


# ---------------------------------------------------------------- data
def risk_free(dates):
    """Daily risk-free return of each trading day: DGS1MO (percent, annual) of
    the previous trading day / 100 / 252, carried forward over missing days."""
    y = pd.to_numeric(pd.read_csv(cfg.YIELDS_CSV, index_col=0, parse_dates=True)["DGS1MO"], errors="coerce")
    # Nothing after the last trading day; every calendar day takes the last yield published (FRED leaves gaps)
    y = y.loc[:dates.max()]
    y = y.reindex(pd.date_range(y.index.min(), dates.max())).ffill()
    # shift(1): day t earns the yield of the previous trading day, known at the close of t-1 (rf[0] is NaN)
    rf = y.reindex(dates).shift(1).to_numpy() / 100 / YEAR
    assert np.isfinite(rf[1:]).all()
    return rf


def stage1_data():
    """Excess returns of stage 1: the price panel is cut at REPL_END when it is
    loaded, so that nothing later enters any computation. Returns (dates, X,
    names, holidays), X[d] the excess return of day d (X[0] NaN)."""
    end = pd.Timestamp(cfg.REPL_END)
    # The cut comes before the holidays are dropped and the returns computed: no later price is read anywhere
    lp = load_prices().loc[:end]
    assert lp.index.max() <= end
    dates, R, names, holidays = EXP32.trading_panel(lp)
    assert dates.max() <= end
    return dates, R - risk_free(dates)[:, None], names, holidays


# ---------------------------------------------------------------- residuals
def factor_day(Wc, Wb, k):
    """PCA factors as in Avellaneda-Lee on the window Wc (correlation of the
    standardised returns, k leading eigenvectors, eigenportfolios w^F = v / sd)
    and loadings by OLS without intercept on the window Wb. Returns w^F, beta (N, k)."""
    M, N = Wc.shape
    mu, sd = Wc.mean(0), Wc.std(0, ddof=1)
    Y = (Wc - mu) / sd
    # Correlation matrix of the window; eigh returns the eigenvectors of the k largest eigenvalues, ascending
    _, v = eigh(Y.T @ Y / (M - 1), subset_by_index=[N - k, N - 1])
    v = v[:, ::-1] * np.where(v[:, ::-1].sum(0) < 0, -1.0, 1.0)   # largest first; sign irrelevant for eps
    # Eigenportfolio weights (N, k): factor returns F = W Q
    Q = v / sd[:, None]
    # OLS of every stock on the k factor returns of the beta window, no intercept: beta (N, k)
    beta = np.linalg.lstsq(Wb @ Q, Wb, rcond=None)[0].T
    return Q, beta


def residual_pass(X, spec, log=None):
    """For every day t from spec.first_residual: w^F and beta from days before t
    (Phi_{t-1}) and the out-of-sample residual eps_t = X_t - beta w^F' X_t.
    Q[t], B[t] are the matrices used for day t."""
    D, N = X.shape
    k = spec.factors
    Q, B = np.full((D, N, k), np.nan), np.full((D, N, k), np.nan)
    eps = np.full((D, N), np.nan)
    t0 = time.perf_counter()
    # The windows end at t - 1: Q[t] and B[t] are known at the close of t-1, eps[t] is out of sample
    for t in range(spec.first_residual, D):
        Q[t], B[t] = factor_day(X[t - spec.corr_days:t], X[t - spec.beta_days:t], k)
        eps[t] = X[t] - B[t] @ (Q[t].T @ X[t])
        if log and (t - spec.first_residual + 1) % 1000 == 0:
            log(f"  residuals: {t - spec.first_residual + 1} days ({time.perf_counter() - t0:.0f} s)", flush=True)
    return Q, B, eps


def signal_inputs(eps, spec):
    """x[t] (N, L): the cumulative residuals of days t-L..t-1, the input of the
    weights applied to day t; NaN before the first full lookback."""
    D, N = eps.shape
    L = spec.lookback
    x = np.full((D, N, L), np.nan)
    # x[t, n, l] = sum of the residuals of stock n on days t-L .. t-L+l: the path of the cumulated residual
    for t in range(spec.first_residual + L, D):
        x[t] = np.cumsum(eps[t - L:t], axis=0).T
    return x


def fourier_inputs(x, chunk=500):
    """The L trigonometric coefficients of each window: real part of the
    unnormalised real FFT (frequencies 0..L/2) and imaginary part (1..L/2-1).
    float32, computed in blocks of days to keep the memory low."""
    L = x.shape[-1]
    out = np.empty(x.shape, np.float32)
    for a in range(0, len(x), chunk):
        c = np.fft.rfft(x[a:a + chunk], axis=-1)
        # L/2 + 1 real parts and L/2 - 1 imaginary parts (those of frequencies 0 and L/2 are zero for an even L)
        out[a:a + chunk] = np.concatenate([c.real, c.imag[..., 1:L // 2]], axis=-1)
    return out


# ---------------------------------------------------------------- OU + threshold
def ou_weights(x, thresh=None, crit=None):
    """Residual weights of the OU+Threshold model on windows x (..., L): AR(1)
    by OLS on the L-1 pairs, s = (X_L - mu) / sqrt(sigma_e^2 / (1 - b^2)),
    sigma_e^2 with L-3 degrees of freedom, R^2 the centred one; -1 if s > c_thresh
    and R^2 > c_crit, +1 if s < -c_thresh and R^2 > c_crit, else 0 (also when b is
    outside (0, 1))."""
    thresh = cfg.REPL_OU_THRESH if thresh is None else thresh
    crit = cfg.REPL_OU_CRIT if crit is None else crit
    # The n = L - 1 pairs (x_l, x_{l+1}) of each window, OLS of x_{l+1} = a + b x_l + e
    x0, x1 = x[..., :-1], x[..., 1:]
    n = x0.shape[-1]
    d0, d1 = x0 - x0.mean(-1, keepdims=True), x1 - x1.mean(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):     # flat windows: b undefined, no position
        b = (d0 * d1).sum(-1) / (d0 * d0).sum(-1)
        a = x1.mean(-1) - b * x0.mean(-1)
        ssr = ((x1 - a[..., None] - b[..., None] * x0) ** 2).sum(-1)
        r2 = 1 - ssr / (d1 * d1).sum(-1)
        # kappa = -log b needs 0 < b < 1; elsewhere a placeholder b keeps s finite, and the window gets no position
        valid = (b > 0) & (b < 1)
        bv = np.where(valid, b, 0.5)
        # s-score: distance of the last value from mu = a / (1 - b), in equilibrium sds sqrt(sigma_e^2 / (1 - b^2))
        s = (x[..., -1] - a / (1 - bv)) / np.sqrt(ssr / (n - 2) / (1 - bv * bv))
    # Short the residual when it is far above its mean, long when far below
    w = np.zeros(b.shape)
    ok = valid & (r2 > crit)
    w[ok & (s > thresh)] = -1.0
    w[ok & (s < -thresh)] = 1.0
    return w


# ---------------------------------------------------------------- stock weights and returns
def stock_weights(w_eps, Q, B):
    """w^R = Phi' w^eps / ||Phi' w^eps||_1 with Phi = I - beta w^F' (rows = days);
    an all-zero allocation gives an empty portfolio."""
    # Phi' w = w - w^F (beta' w): a rank-k update, Phi is never stored as an (N, N) matrix
    wr = w_eps - np.einsum("dnk,dk->dn", Q, np.einsum("dnk,dn->dk", B, w_eps))
    norm = np.abs(wr).sum(1, keepdims=True)
    return np.divide(wr, norm, out=np.zeros_like(wr), where=norm > 0)


def evaluate(w_eps, Q, B, X, eps, first, last):
    """Weights decided for the days first..last (information up to the day
    before). Returns the stock weights, the returns with timing (a) on days
    first+1..last and with timing (b) on the same days (weights of the day
    before), the turnover on days first+1..last, and the largest gap between
    the P&L of the residual portfolio and the P&L on the stocks."""
    days = np.arange(first, last + 1)
    WR = stock_weights(w_eps[days], Q[days], B[days])
    # Timing (a): the weights of day d (decided at the close of d-1) on the return of d
    ret_a = (WR * X[days]).sum(1)
    # Check: w' eps_d / ||Phi' w||_1 (P&L of the residual portfolio) equals w^R' X_d (P&L on the stocks)
    norm = np.abs(w_eps[days] - np.einsum("dnk,dk->dn", Q[days],
                                          np.einsum("dnk,dn->dk", B[days], w_eps[days]))).sum(1)
    by_eps = np.divide((w_eps[days] * eps[days]).sum(1), norm, out=np.zeros(len(days)), where=norm > 0)
    gap = float(np.max(np.abs(by_eps - ret_a)))
    # Both timings on days first+1..last: (a) without its first day, (b) the weights of d-1 on the return of d;
    # turnover ||w^R_d - w^R_{d-1}||_1 in the stock space
    return dict(WR=WR, ret_paper=ret_a[1:], ret_delay=(WR[:-1] * X[days[1:]]).sum(1),
                turnover=np.abs(np.diff(WR, axis=0)).sum(1), pnl_gap=gap, days=days[1:])


def perf(r):
    """The paper's annualised metrics (footnote 12): mu = 252 mean,
    sigma = sqrt(252) population sd, SR = mu / sigma."""
    r = np.asarray(r, float)
    mu, sd = YEAR * r.mean(), math.sqrt(YEAR) * r.std()
    return dict(sharpe=mu / sd if sd > 0 else np.nan, mu=mu, sigma=sd, days=len(r))


# ---------------------------------------------------------------- networks
class FourierFFN(nn.Module):
    """Allocation FFN on the L Fourier coefficients: hidden 16-8-4, ReLU, dropout."""
    def __init__(self, n_in=None):
        """n_in inputs (default REPL_LOOKBACK, the L coefficients); Linear, ReLU, dropout per hidden layer, then a
        linear output."""
        super().__init__()
        layers, d = [], n_in or cfg.REPL_LOOKBACK
        for h in cfg.REPL_FFN_HIDDEN:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(cfg.REPL_DROPOUT)]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, f):
        """(B, L) Fourier coefficients -> (B,) residual weights."""
        return self.net(f).squeeze(-1)


class LastPositionEncoder(nn.Module):
    """One post-norm transformer encoder layer (Vaswani et al.; as
    torch.nn.TransformerEncoderLayer) evaluated at the last position only: the
    query of position L against the keys and values of all positions, then the
    residual sums, layer norms and the time-wise FFN at that position. Identical
    to computing every position and keeping the last (self_test), and cheaper."""
    def __init__(self, d, heads, hidden, drop):
        """d model dimension, heads attention heads of dimension d / heads, hidden units of the FFN, dropout.
        qkv and o play the roles of torch's in_proj and out_proj, l1-l2 and n1-n2 of linear1-2 and norm1-2."""
        super().__init__()
        self.heads, self.dh = heads, d // heads
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.l1, self.l2 = nn.Linear(d, hidden), nn.Linear(hidden, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop_att, self.drop1, self.drop2, self.drop = (nn.Dropout(drop) for _ in range(4))

    def forward(self, y):                                  # (B, L, d) -> (B, d)
        """The encoder output at the last position of y (B, L, d)."""
        n = y.shape[0]
        wq, wk, wv = self.qkv.weight.chunk(3)
        bq, bk, bv = self.qkv.bias.chunk(3)
        # The query of the last position only; keys and values of all L positions, split into heads
        q = (y[:, -1] @ wq.T + bq).view(n, self.heads, self.dh)
        k = (y @ wk.T + bk).view(n, -1, self.heads, self.dh)
        v = (y @ wv.T + bv).view(n, -1, self.heads, self.dh)
        # Scaled dot-product attention over the L positions, per head, then the heads concatenated
        att = torch.softmax(torch.einsum("bhd,blhd->bhl", q, k) / math.sqrt(self.dh), dim=-1)
        ctx = torch.einsum("bhl,blhd->bhd", self.drop_att(att), v).reshape(n, -1)
        # Post-norm: residual sum then LayerNorm, after the attention and after the time-wise FFN
        h = self.n1(y[:, -1] + self.drop1(self.o(ctx)))
        return self.n2(h + self.drop2(self.l2(self.drop(torch.relu(self.l1(h))))))


class CNNTransformer(nn.Module):
    """2 causal conv layers (D filters of size Dsize, bias, instance norm before
    ReLU), residual connection with the input, one transformer layer, linear
    allocation from the last position (paper II.D.3, App. B.C)."""
    def __init__(self):
        """Layers sized by cfg: REPL_CNN_FILTERS filters of size REPL_CNN_SIZE, REPL_HEADS heads, REPL_HIDDEN
        hidden units, REPL_DROPOUT."""
        super().__init__()
        d, s = cfg.REPL_CNN_FILTERS, cfg.REPL_CNN_SIZE
        self.pad = s - 1
        self.c0, self.c1 = nn.Conv1d(1, d, s), nn.Conv1d(d, d, s)
        self.n0, self.n1 = nn.InstanceNorm1d(d), nn.InstanceNorm1d(d)
        self.tr = LastPositionEncoder(d, cfg.REPL_HEADS, cfg.REPL_HIDDEN, cfg.REPL_DROPOUT)
        self.out = nn.Linear(d, 1)

    def forward(self, x):                                  # (B, L) -> (B,)
        """(B, L) cumulative residuals -> (B,) residual weights."""
        x0 = x.unsqueeze(1)
        # Causal convolutions: s - 1 zeros on the left keep the length L and no position sees a later one
        z = torch.relu(self.n0(self.c0(nn.functional.pad(x0, (self.pad, 0)))))
        z = torch.relu(self.n1(self.c1(nn.functional.pad(z, (self.pad, 0)))))
        # Residual connection: the input added to every channel; the transformer reads (B, L, D)
        return self.out(self.tr((z + x0).transpose(1, 2))).squeeze(-1)


def make_model(kind):
    """A new network of the kind: "fourier" gives FourierFFN, any other kind CNNTransformer."""
    return FourierFFN() if kind == "fourier" else CNNTransformer()


def net_seed(kind, s, refit_index):
    """Seed of one fit: its own child of REPL_SEED (model, seed, refit)."""
    return int(np.random.SeedSequence([cfg.REPL_SEED, MODELS.index(kind), s, refit_index]).generate_state(1)[0])


def torch_returns(model, inp, Q, B, R):
    """Daily excess returns of the stock portfolio of a model on a block of
    consecutive days (tensors: inp (n, N, F), Q and B (n, N, K), R (n, N))."""
    n, N = R.shape
    # Every (day, stock) is one sample of the network: residual weights w (n, N)
    w = model(inp.reshape(n * N, -1)).view(n, N)
    # Stock weights Phi' w / ||Phi' w||_1 as in stock_weights; the clamp keeps an empty day finite
    wr = w - torch.einsum("dnk,dk->dn", Q, torch.einsum("dnk,dn->dk", B, w))
    wr = wr / wr.abs().sum(1, keepdim=True).clamp_min(1e-12)
    return (wr * R).sum(1)


def _block(arrs, a, b):
    """Tensors (float32) of the days a..b-1 of the arrays inp, Q, B, R."""
    return [torch.from_numpy(np.array(z[a:b], dtype=np.float32, copy=True)) for z in arrs]   # copy: memmaps are read only


def train(kind, seed, arrs, first_day, spec):
    """Fit one network on the training days first_day .. first_day + train_days
    - 1, batches of spec.batch consecutive days in order, spec.epochs epochs,
    Adam, loss minus the annualised Sharpe ratio of the batch. Returns the model
    and its in-sample Sharpe ratio before and after training."""
    # The seed fixes the initialisation and the dropout masks of this fit
    torch.manual_seed(seed)
    model = make_model(kind)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.REPL_LR)
    # Batches of spec.batch consecutive days (all stocks), built once; the last one is shorter if needed
    blocks = [_block(arrs, a, min(a + spec.batch, first_day + spec.train_days))
              for a in range(first_day, first_day + spec.train_days, spec.batch)]

    def in_sample():
        """Annualised Sharpe ratio (population sd) of the training days, dropout off."""
        model.eval()
        with torch.no_grad():
            r = torch.cat([torch_returns(model, *blk) for blk in blocks]).double()
        return float(r.mean() / r.std(unbiased=False) * math.sqrt(YEAR))

    before = in_sample()
    model.train()
    # One Adam step per batch, the batches in time order in every epoch
    for _ in range(spec.epochs):
        for blk in blocks:
            r = torch_returns(model, *blk)
            loss = -r.mean() / r.std() * math.sqrt(YEAR)
            opt.zero_grad()
            loss.backward()
            opt.step()
    after = in_sample()
    model.eval()
    return model, before, after


def run_network(kind, s, arrs, spec, D, log=None):
    """One network and seed over the whole test period: refits every spec.refit
    days from spec.first_test on the previous train_days days; residual weights
    of the days each model covers. Returns w_eps (D, N) and the fit records."""
    N = arrs[3].shape[1]
    w = np.full((D, N), np.nan)
    fits = []
    # Refit i at day T = first_test + i refit: trained on days T - train_days .. T - 1 (returns known at the close
    # of T - 1), then frozen for the weights of days T .. T + refit - 1
    for i, T in enumerate(range(spec.first_test, D, spec.refit)):
        t = time.perf_counter()
        model, before, after = train(kind, net_seed(kind, s, i), arrs, T - spec.train_days, spec)
        hi = min(T + spec.refit, D)
        inp = _block(arrs, T, hi)[0]
        with torch.no_grad():
            w[T:hi] = model(inp.reshape((hi - T) * N, -1)).view(hi - T, N).double().numpy()
        fits.append(dict(model=kind, seed=s, refit=T, sharpe_before=before, sharpe_after=after,
                         seconds=time.perf_counter() - t))
        if log:
            log(f"  {kind} seed {s + 1} refit {i + 1}: in sample {before:+.2f} -> {after:+.2f}, "
                f"{time.perf_counter() - t:.0f} s", flush=True)
    return w, fits


# ---------------------------------------------------------------- worker processes
# The arrays of a worker process, memory-mapped by _init_worker
_ARRS = {}
# Temporary file names: distinct even on a case-insensitive file system (x.npy and X.npy would be one file)
FILES = ("cnn_in", "fourier_in", "phi_q", "phi_b", "excess")


def _worker_arrays(kind):
    """The arrays of a network job, in the order of torch_returns: inputs, Q, B, R."""
    return [_ARRS["fourier_in" if kind == "fourier" else "cnn_in"], _ARRS["phi_q"], _ARRS["phi_b"], _ARRS["excess"]]


def _init_worker(paths):
    """Each worker: fixed torch threads, deterministic algorithms, the arrays
    memory-mapped from the temporary files (read only, shared page cache)."""
    torch.set_num_threads(cfg.REPL_THREADS)
    torch.use_deterministic_algorithms(True)
    for k, p in paths.items():
        _ARRS[k] = np.load(p, mmap_mode="r")


def _job(args):
    """Worker job (kind, seed, D): one network and seed over the whole test period with the paper's Spec.
    Returns kind, seed, w_eps (D, N), the fit records and the seconds taken."""
    kind, s, D = args
    arrs = _worker_arrays(kind)
    t = time.perf_counter()
    w, fits = run_network(kind, s, arrs, Spec(), D)
    return kind, s, w, fits, time.perf_counter() - t


def run_all_networks(x32, f32, Q32, B32, X32, D, log=print):
    """The 6 network jobs (2 models x 3 seeds) on REPL_WORKERS processes, the
    arrays passed through temporary .npy files. Returns {(kind, s): w_eps}, fits."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="exp33_"))
    try:
        paths = {}
        for k, a in zip(FILES, (x32, f32, Q32, B32, X32)):
            paths[k] = str(tmp / f"{k}.npy")
            np.save(paths[k], a)
        jobs = [(kind, s, D) for kind in ("cnn", "fourier") for s in range(cfg.REPL_SEEDS)]
        out, fits = {}, []
        # Fresh interpreters (spawn); the results arrive in any order and are keyed by (kind, seed)
        ctx = mp.get_context("spawn")
        with ctx.Pool(cfg.REPL_WORKERS, initializer=_init_worker, initargs=(paths,)) as pool:
            for kind, s, w, f, secs in pool.imap_unordered(_job, jobs, chunksize=1):
                out[(kind, s)] = w
                fits += f
                log(f"  {kind} seed {s + 1}: {len(f)} fits, {secs / 60:.1f} min; in sample after training "
                    f"{np.mean([r['sharpe_after'] for r in f]):+.2f} (mean)", flush=True)
        return out, sorted(fits, key=lambda r: (r["model"], r["seed"], r["refit"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- checks
def simulated(rng, n=40, days=900, half_life=None, noise_only=False, n_fact=3):
    """Excess returns: a factor structure plus idiosyncratic increments of an OU
    process (half-life in days), or pure i.i.d. noise. Row 0 NaN."""
    if noise_only:
        X = rng.normal(0, 0.01, (days, n))
    else:
        # AR(1) coefficient of the given half-life; the first factor loads around 1 on every stock (a market)
        b = 0.5 ** (1 / half_life)
        f = rng.normal(0, 0.01, (days, n_fact))
        L = np.column_stack([rng.normal(1, 0.3, n), rng.normal(0, 0.5, (n, n_fact - 1))])
        # Idiosyncratic OU levels Z with stationary sd 0.03; the returns carry their daily increments
        Z = np.zeros((days, n))
        for d in range(1, days):
            Z[d] = b * Z[d - 1] + rng.normal(0, 0.03 * np.sqrt(1 - b * b), n)
        X = f @ L.T + np.diff(Z, axis=0, prepend=Z[:1])
    X[0] = np.nan
    return X


def pipeline_small(X, spec, seeds=(0,)):
    """The whole pipeline in this process (no workers) on a small problem:
    residuals, OU and the networks; returns out-of-sample Sharpe ratios (timing a)
    and the in-sample Sharpe before/after the first fit."""
    D = len(X)
    Q, B, eps = residual_pass(X, spec)
    x = signal_inputs(eps, spec)
    arrs = {"cnn": [x, Q, B, X], "fourier": [fourier_inputs(x), Q, B, X]}
    w_ou = np.full(eps.shape, np.nan)
    w_ou[spec.first_test:] = ou_weights(x[spec.first_test:])
    res = {"ou": evaluate(w_ou, Q, B, X, eps, spec.first_test, D - 1)}
    first_fit = {}
    for kind in NETS:
        for s in seeds:
            w, fits = run_network(kind, s, arrs[kind], spec, D)
            res[(kind, s)] = evaluate(w, Q, B, X, eps, spec.first_test, D - 1)
            first_fit[(kind, s)] = (fits[0]["sharpe_before"], fits[0]["sharpe_after"])
    return {k: perf(v["ret_paper"])["sharpe"] for k, v in res.items()}, first_fit, res


def self_test(seed=0):
    """(1) no look-ahead on a subset of the real stage-1 panel, plus a
    deliberate one-day leak that must be seen; (2) planted mean reversion: OU
    and networks clearly positive out of sample; (3) pure noise: networks within
    +-2 standard errors of zero; (4) training raises the in-sample Sharpe;
    (5) P&L of the residual portfolio = P&L on the stocks within 1e-12; also the
    last-position transformer layer equal to torch's TransformerEncoderLayer."""
    torch.set_num_threads(cfg.REPL_THREADS)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng((cfg.REPL_SEED, seed))
    # Smaller windows than the paper's, so that the synthetic panels of 900 days have a test period
    small = Spec(corr_days=120, beta_days=60, lookback=30, train_days=300, refit=100, batch=100, epochs=40)
    out = {}

    # the transformer layer at the last position against torch's own layer (float64, eval mode)
    d, h, hid = cfg.REPL_CNN_FILTERS, cfg.REPL_HEADS, cfg.REPL_HIDDEN
    ref = nn.TransformerEncoderLayer(d, h, hid, cfg.REPL_DROPOUT, batch_first=True).double().eval()
    mine = LastPositionEncoder(d, h, hid, cfg.REPL_DROPOUT).double().eval()
    # torch's parameters copied into mine, so that the two layers compute the same function
    mine.qkv.weight.data, mine.qkv.bias.data = ref.self_attn.in_proj_weight.data, ref.self_attn.in_proj_bias.data
    mine.o.weight.data, mine.o.bias.data = ref.self_attn.out_proj.weight.data, ref.self_attn.out_proj.bias.data
    for a, b in ((mine.l1, ref.linear1), (mine.l2, ref.linear2), (mine.n1, ref.norm1), (mine.n2, ref.norm2)):
        a.weight.data, a.bias.data = b.weight.data, b.bias.data
    y = torch.from_numpy(rng.normal(size=(300, cfg.REPL_LOOKBACK, d)))
    with torch.no_grad():
        out["last_position_gap"] = float((ref(y)[:, -1] - mine(y)).abs().max())
    out["last_position_ok"] = out["last_position_gap"] < 1e-12

    # (2) and (4): planted mean reversion (half-life 2 days); (5) on the same run
    sh, first_fit, res = pipeline_small(simulated(rng, half_life=2.0), small)
    out["planted_sharpe"] = {str(k): round(v, 2) for k, v in sh.items()}
    out["planted_ok"] = all(v > 1.0 for v in sh.values())
    out["training_ok"] = all(a > b for b, a in first_fit.values())
    out["training_in_sample"] = {str(k): (round(b, 2), round(a, 2)) for k, (b, a) in first_fit.items()}
    out["pnl_gap"] = max(r["pnl_gap"] for r in res.values())
    out["pnl_ok"] = out["pnl_gap"] < 1e-12

    # (3) pure noise
    sh, _, res = pipeline_small(simulated(rng, noise_only=True), small)
    T = len(res["ou"]["ret_paper"])
    se = math.sqrt(YEAR / T)
    out["noise_sharpe"] = {str(k): round(v, 2) for k, v in sh.items()}
    out["noise_two_se"] = round(2 * se, 2)
    # Two i.i.d. standard errors, sqrt(252 / T) sqrt(1 + SR^2 / 2) with SR annualised (wider than with the daily SR)
    out["noise_ok"] = all(abs(v) <= 2 * se * math.sqrt(1 + v * v / 2) for k, v in sh.items() if k != "ou")

    # (1) no look-ahead on 40 real stocks: weights decided at the close of t (for day t + 1)
    dates, X, _, _ = stage1_data()
    cols = np.sort(rng.choice(X.shape[1], 40, replace=False))
    X = X[:, cols]
    t = small.first_test + 50
    one = Spec(corr_days=120, beta_days=60, lookback=30, train_days=300, refit=1000, batch=100, epochs=5)
    gap, ok = 0.0, True
    for leak in (0, 1):
        res = []
        # Two panels equal up to day t: the real returns, and the same followed by 30 days of noise
        for Xv in (X[:t + 1 + 30].copy(), np.concatenate([X[:t + 1], rng.normal(0, 0.02, (30, 40))])):
            Q, B, eps = residual_pass(Xv, one)
            x = signal_inputs(eps, one)
            day = t + 1 + leak                             # leak = 1: the input of day t + 2 (sees day t + 1)
            arrs = [x, Q, B, Xv]
            model, _, _ = train("cnn", 7, arrs, t + 1 - one.train_days, one)
            with torch.no_grad():
                w_net = model(torch.from_numpy(x[day].astype(np.float32))).double().numpy()
            w_ou = ou_weights(x[day])
            res.append(dict(ou=w_ou, net=stock_weights(w_net[None], Q[day][None], B[day][None])[0],
                            ou_stock=stock_weights(w_ou[None], Q[day][None], B[day][None])[0]))
        a, b = res
        # Largest gap between the two panels, relative to the largest weight: network and OU stock weights
        g = max(float(np.max(np.abs(a[k] - b[k])) / max(np.max(np.abs(a[k])), 1e-300)) for k in ("net", "ou_stock"))
        if leak == 0:
            gap, ok = g, bool(np.array_equal(a["ou"], b["ou"]) and g < 1e-9)
        else:
            out["leak_gap"] = round(g, 3)
    out["no_future_gap"] = float(f"{gap:.1e}")
    out["no_future_ok"] = ok
    out["leak_seen"] = out["leak_gap"] > 1e-3
    return out


# ---------------------------------------------------------------- trial
def _trial_job(args):
    """Worker job of the trial (kind, steps): `steps` Adam steps of a new network on the first batch of the first
    training window. Returns kind and the seconds per step."""
    kind, steps = args
    arrs = _worker_arrays(kind)
    spec = Spec()
    first = spec.first_test - spec.train_days
    torch.manual_seed(0)
    model = make_model(kind)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.REPL_LR)
    blk = _block(arrs, first, first + spec.batch)
    t = time.perf_counter()
    for _ in range(steps):
        r = torch_returns(model, *blk)
        loss = -r.mean() / r.std()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return kind, (time.perf_counter() - t) / steps


def trial():
    """Times: the residual pass on the whole stage-1 panel, and training steps
    of each network with REPL_WORKERS processes running at once. Writes nothing."""
    spec = Spec()
    dates, X, names, holidays = stage1_data()
    D = len(X)
    t = time.perf_counter()
    Q, B, eps = residual_pass(X, spec)
    x = signal_inputs(eps, spec)
    f = fourier_inputs(x)
    ou_weights(x[spec.first_test:])
    t_res = time.perf_counter() - t
    n_refit = len(range(spec.first_test, D, spec.refit))
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="exp33_trial_"))
    try:
        paths = {}
        for k, a in zip(FILES, (x, f, Q, B, X)):
            paths[k] = str(tmp / f"{k}.npy")
            np.save(paths[k], a.astype(np.float32))
        step = {}
        ctx = mp.get_context("spawn")
        with ctx.Pool(cfg.REPL_WORKERS, initializer=_init_worker, initargs=(paths,)) as pool:
            for kind in ("cnn", "fourier"):
                times = pool.map(_trial_job, [(kind, 20)] * cfg.REPL_WORKERS, chunksize=1)
                step[kind] = max(s for _, s in times)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # Each worker runs one CNN and one Fourier job: refits x epochs x batches steps each, at the slowest step time
    steps = spec.epochs * math.ceil(spec.train_days / spec.batch)
    per_worker = n_refit * steps * (step["cnn"] + step["fourier"])
    print(f"stage 1: {D} days {dates[0].date()} to {dates[-1].date()} ({holidays} holidays dropped); first test day "
          f"{dates[spec.first_test].date()}, {D - spec.first_test} days, {n_refit} refits")
    print(f"residuals and inputs {t_res / 60:.1f} min; training step with {cfg.REPL_WORKERS} workers x "
          f"{cfg.REPL_THREADS} threads: CNN+Transformer {step['cnn']:.3f} s, Fourier+FFN {step['fourier']:.3f} s")
    print(f"estimate per run: {(t_res + per_worker) / 3600:.2f} h (each worker one CNN and one Fourier job of "
          f"{n_refit} x {steps} steps)")


# ---------------------------------------------------------------- the whole experiment
def main():
    """The whole stage 1: residuals and inputs, OU and the 6 network jobs, both timings on the common test days,
    rules R1-R2, Ledoit-Wolf tests, predictions; writes results/exp33_* and the Repl macros."""
    t_start = time.perf_counter()
    # Fixed threads and deterministic algorithms: two runs give identical numbers
    torch.set_num_threads(cfg.REPL_THREADS)
    torch.use_deterministic_algorithms(True)
    numbers, log, spec = Numbers(), print, Spec()
    dates, X, names, holidays = stage1_data()
    D, N = X.shape
    assert N == 345 and dates.max() <= pd.Timestamp(cfg.REPL_END)
    T0 = spec.first_test
    log(f"{N} stocks, {D} trading days {dates[0].date()} to {dates[-1].date()} ({holidays} holidays dropped); "
        f"first residual {dates[spec.first_residual].date()}, first test day {dates[T0].date()}", flush=True)

    t = time.perf_counter()
    Q, B, eps = residual_pass(X, spec, log)
    x = signal_inputs(eps, spec)
    t_res = time.perf_counter() - t
    log(f"residuals and inputs: {t_res / 60:.1f} min", flush=True)

    t = time.perf_counter()
    # OU needs no training: its weights from the input of each test day; the networks run in float32
    w_ou = np.full((D, N), np.nan)
    w_ou[T0:] = ou_weights(x[T0:])
    W = {("ou", 0): w_ou}
    nets, fits = run_all_networks(x.astype(np.float32), fourier_inputs(x), *(a.astype(np.float32) for a in (Q, B, X)),
                                  D=D, log=log)
    W.update(nets)
    t_net = time.perf_counter() - t

    # ---- evaluation: both timings on the common days T0 + 1 .. D - 1
    ev = {k: evaluate(w, Q, B, X, eps, T0, D - 1) for k, w in W.items()}
    days = ev[("ou", 0)]["days"]
    years = dates[days].year
    rows, yrows, daily = [], [], []
    # One row per model, timing and seed (OU: seed "-"); the turnover is that of the weights, the same in both
    # timings; break-even in bp per side = mean daily return / mean daily turnover * 1e4
    for (kind, s), e in sorted(ev.items()):
        turn = float(e["turnover"].mean())
        for tm in TIMINGS:
            r = e[f"ret_{tm}"]
            p = perf(r)
            rows.append(dict(model=kind, timing=tm, seed=str(s + 1) if kind in NETS else "-", **p,
                             turnover=turn, breakeven_bp=r.mean() / turn * 1e4))
            for yr in np.unique(years):
                yrows.append(dict(model=kind, timing=tm, seed=str(s + 1) if kind in NETS else "-", year=int(yr),
                                  **perf(r[years == yr])))
            daily.append(pd.DataFrame(dict(date=dates[days], model=kind, timing=tm, seed=s + 1, ret=r)))
    S, Y = pd.DataFrame(rows), pd.DataFrame(yrows)
    # mean over the seeds of the per-seed metrics (the statistic of the rules)
    num = ["sharpe", "mu", "sigma", "turnover", "breakeven_bp"]
    mean = S[S.model.isin(NETS)].groupby(["model", "timing"], as_index=False)[num + ["days"]].mean()
    mean["seed"] = "mean"
    ymean = Y[Y.model.isin(NETS)].groupby(["model", "timing", "year"], as_index=False)[["sharpe", "mu", "sigma"]].mean()
    ymean["seed"] = "mean"
    S = pd.concat([S, mean], ignore_index=True)
    Y = pd.concat([Y, ymean], ignore_index=True)
    # The paper's Table I next to ours
    for col, i in (("paper_sharpe", 0), ("paper_mu", 1), ("paper_sigma", 2)):
        S[col] = S.model.map({k: v[i] for k, v in cfg.REPL_PAPER.items()})

    def stat(kind, tm, col="sharpe"):
        """A column of the summary for a model and timing: the mean over the seeds for a network, OU's row."""
        r = S[(S.model == kind) & (S.timing == tm) & (S.seed == ("mean" if kind in NETS else "-"))]
        return float(r[col].iloc[0])

    # ---- rules, Ledoit-Wolf, predictions
    r1_diff = stat("cnn", "paper") - stat("ou", "paper")
    r1 = r1_diff >= cfg.REPL_R1_MARGIN
    r2 = r1 and stat("cnn", "delay") >= cfg.REPL_R2_MIN
    lw = [dict(part="lw", item=f"cnn_seed{s + 1}_vs_ou",
               **{k: v for k, v in EXP32.lw_sharpe_test(ev[("cnn", s)]["ret_paper"], ev[("ou", 0)]["ret_paper"]).items()})
          for s in range(cfg.REPL_SEEDS)]
    # The test gives the daily difference of the Sharpe ratios and its se: annualised here
    for r in lw:
        r["diff"] *= math.sqrt(YEAR)
        r["se"] *= math.sqrt(YEAR)
    # Share of the gross mean return lost with one more day of delay; our Sharpe over the paper's
    cut = {k: 1 - stat(k, "delay", "mu") / stat(k, "paper", "mu") for k in MODELS}
    ratio = {k: stat(k, "paper") / cfg.REPL_PAPER[k][0] for k in MODELS}
    preds = [
        dict(part="prediction", item="ou_0.4_0.9", value=stat("ou", "paper"), holds=0.4 <= stat("ou", "paper") <= 0.9),
        dict(part="prediction", item="fourier_1.0_1.8", value=stat("fourier", "paper"),
             holds=1.0 <= stat("fourier", "paper") <= 1.8),
        dict(part="prediction", item="cnn_1.2_2.5", value=stat("cnn", "paper"), holds=1.2 <= stat("cnn", "paper") <= 2.5),
        *[dict(part="prediction", item=f"amplitude_{k}_vs_0.79", value=ratio[k], holds=np.nan) for k in MODELS],
        *[dict(part="prediction", item=f"delay_cut_{k}_10_30pct", value=cut[k], holds=0.10 <= cut[k] <= 0.30)
          for k in MODELS],
        dict(part="prediction", item="delay_cut_larger_for_ou", value=cut["ou"] - max(cut["fourier"], cut["cnn"]),
             holds=cut["ou"] > max(cut["fourier"], cut["cnn"])),
        dict(part="prediction", item="p_r1_about_50pct", value=float(r1), holds=np.nan),
        dict(part="prediction", item="p_r2_given_r1_50_60pct", value=float(r2) if r1 else np.nan, holds=np.nan),
    ]
    rules = [dict(part="rule", item="R1_cnn_minus_ou_ge_0.5", value=r1_diff, holds=r1),
             dict(part="rule", item="R2_cnn_delay_ge_1.0", value=stat("cnn", "delay"), holds=r2)]
    checks = [dict(part="check", item="pnl_residual_vs_stock_gap", value=max(e["pnl_gap"] for e in ev.values())),
              dict(part="check", item="in_sample_sharpe_after_training_mean",
                   value=float(np.mean([r["sharpe_after"] for r in fits])))]
    out_rules = pd.DataFrame(rules + lw + preds + checks)
    S.to_csv(cfg.RESULTS / "exp33_summary.csv", index=False)
    Y.to_csv(cfg.RESULTS / "exp33_years.csv", index=False)
    out_rules.to_csv(cfg.RESULTS / "exp33_rules.csv", index=False)
    pd.DataFrame(fits).drop(columns="seconds").to_csv(cfg.RESULTS / "exp33_fits.csv", index=False)
    pd.concat(daily, ignore_index=True).to_parquet(cfg.RESULTS / "exp33_daily.parquet", index=False)

    # ---- printout
    log("\nout of sample, gross (no costs), timing (a) the paper's / (b) one more day; networks: mean of 3 seeds")
    for k in MODELS:
        pr = cfg.REPL_PAPER[k]
        log(f"  {k:<8} (a) SR {stat(k, 'paper'):+.2f} mu {100 * stat(k, 'paper', 'mu'):+.1f}% sigma "
            f"{100 * stat(k, 'paper', 'sigma'):.1f}% | (b) SR {stat(k, 'delay'):+.2f} mu "
            f"{100 * stat(k, 'delay', 'mu'):+.1f}% | turnover {stat(k, 'paper', 'turnover'):.2f}, break-even "
            f"{stat(k, 'paper', 'breakeven_bp'):.2f} / {stat(k, 'delay', 'breakeven_bp'):.2f} bp | paper SR {pr[0]:.2f} "
            f"mu {100 * pr[1]:.1f}% sigma {100 * pr[2]:.1f}%")
    for k in NETS:
        per = S[(S.model == k) & (S.timing == "paper") & (S.seed != "mean")].sharpe.round(2).tolist()
        log(f"  {k} per seed (a): {per}")
    log(f"R1: {r1_diff:+.2f} >= {cfg.REPL_R1_MARGIN} -> {r1}; R2: CNN (b) {stat('cnn', 'delay'):+.2f} >= "
        f"{cfg.REPL_R2_MIN} -> {r2}")
    log("Ledoit-Wolf CNN vs OU (a): " + "; ".join(f"{r['item']} {r['diff']:+.2f} p {r['p']:.3f}" for r in lw))
    for p in preds:
        log(f"  prediction {p['item']}: {p['value']:+.3f} -> {p['holds']}")
    log(f"checks: P&L residual vs stocks {checks[0]['value']:.1e}")

    # ---- macros
    numbers.set("repl_stocks", N, 0).set("repl_holidays", holidays, 0).set("repl_days", len(days), 0)
    numbers.set("repl_start", str(dates[days[0]].date())).set("repl_end", str(dates[days[-1]].date()))
    numbers.set("repl_refits", len(range(T0, D, spec.refit)), 0).set("repl_seeds", cfg.REPL_SEEDS, 0)
    for k in MODELS:
        for tm in TIMINGS:
            numbers.set(f"repl_{k}_{tm}_sharpe", stat(k, tm), 2)
            numbers.set(f"repl_{k}_{tm}_mu", 100 * stat(k, tm, "mu"), 1)
            numbers.set(f"repl_{k}_{tm}_sigma", 100 * stat(k, tm, "sigma"), 1)
            numbers.set(f"repl_{k}_{tm}_breakeven", stat(k, tm, "breakeven_bp"), 2)
        numbers.set(f"repl_{k}_turnover", stat(k, "paper", "turnover"), 2)
        numbers.set(f"repl_{k}_delay_cut", 100 * cut[k], 0)
        numbers.set(f"repl_{k}_amplitude", ratio[k], 2)
        sr, mu, sd = cfg.REPL_PAPER[k]
        numbers.set(f"repl_paper_{k}_sharpe", sr, 2).set(f"repl_paper_{k}_mu", 100 * mu, 1)
        numbers.set(f"repl_paper_{k}_sigma", 100 * sd, 1)
    for k in NETS:
        for s in range(cfg.REPL_SEEDS):
            r = S[(S.model == k) & (S.timing == "paper") & (S.seed == str(s + 1))]
            numbers.set(f"repl_{k}_paper_sharpe_seed_{SEED_TAGS[s]}", float(r.sharpe.iloc[0]), 2)
    for s, r in enumerate(lw):
        numbers.set(f"repl_lw_seed_{SEED_TAGS[s]}_p", p_value(r["p"]))
    numbers.set("repl_r_one_diff", r1_diff, 2).set("repl_r_one", "holds" if r1 else "fails")
    numbers.set("repl_r_two", "holds" if r2 else "fails")
    numbers.write()
    # md5 of the CSVs: two full runs must print the same
    md5 = hashlib.md5(b"".join((cfg.RESULTS / f).read_bytes() for f in
                               ("exp33_summary.csv", "exp33_years.csv", "exp33_rules.csv", "exp33_fits.csv"))).hexdigest()
    log(f"\nCSV md5 {md5}")
    log(f"times: residuals {t_res / 60:.1f} min, networks {t_net / 60:.1f} min, total "
        f"{(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time the pieces; writes nothing")
    ap.add_argument("--self-test", action="store_true", help="run self_test only")
    a = ap.parse_args()
    if a.self_test:
        print(self_test())
    elif a.trial:
        trial()
    else:
        main()
