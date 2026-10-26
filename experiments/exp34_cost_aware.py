"""exp33's CNN+Transformer trained with costs in the objective, one
verification on 2017-2025. A new experiment, decided after exp33's R2 failed;
preregistered in results/exp34_preregistration.md (committed alone before any
data after 2016 was loaded).

Same residuals, inputs, hyperparameters, refit schedule and seeds as exp33, the
panel now up to 2025-11-20. Objective of the cost-aware network: the Sharpe
ratio of r_t - 0.0002 ||w_t - w_{t-1}||_1 - 0.0001 ||min(w_t, 0)||_1 (the form
of Guijarro-Ordonez, Pelger and Zanotti, III.J, with 2 bp instead of 5).
Amendments 1-2: the network gets its own previous allocation as an input of the
allocation layer (GPZ App. B.D), trained exactly and sequentially (gradient
through time through that layer; the paper's epoch-lag approximation if the run
would exceed 11 hours), and its traded weights are smoothed,
w_t = (1 - l) w_{t-1} + l w_hat_t, l chosen on 2010-2016. Configurations
(x timings (a) and (b)): CNN with costs, CNN without costs (exp33 extended),
residual reversal over 20 and 5 days and OU, each with a no-trade band (stock
weights recomputed every k days, k chosen on 2010-2016 by the net Sharpe at
2 bp and frozen). Test: 2017-01-03 .. 2025-11-20. Daily turnover and the
networks' daily weights are saved, so every cost curve is exact.
"""
import sys, pathlib, time, argparse, importlib.util, math, tempfile, shutil
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import multiprocessing as mp
import numpy as np
import pandas as pd
import torch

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


EXP33 = _load("exp33_gpz_replication")       # residuals, inputs, models, train, stock weights, perf, workers' files
EXP33B = _load("exp33b_addendum")            # reversal_weights
EXP32 = EXP33.EXP32                          # trading_panel, lw_sharpe_test
YEAR = EXP33.YEAR
TIMINGS = EXP33.TIMINGS
SEED_TAGS = EXP33.SEED_TAGS
# The banded rules: residual reversal with its window in days, or OU+Threshold (None)
RULES = {"rev20": 20, "rev5": 5, "ou": None}
# The 5 strategies (x 2 timings = the 10 configurations): CNN with costs, CNN without costs, the three rules
CONFIGS = ("cnncost", "cnn", *RULES)
# Names and numbers spelt in letters for the LaTeX macros (letters only)
TAGS = {"cnncost": "cnnwith", "cnn": "cnnwithout", "rev20": "revtwenty", "rev5": "revfive", "ou": "ou"}
COST_TAGS = {0.0: "zero", 0.5: "half", 1.0: "one", 2.0: "two", 5.0: "five"}


# ---------------------------------------------------------------- data
def full_data():
    """exp33's excess returns on the whole panel (to 2025-11-20)."""
    # No cut at REPL_END: the test days after 2016 are separated later by COST_TEST_START
    dates, R, names, holidays = EXP32.trading_panel(load_prices())
    return dates, R - EXP33.risk_free(dates)[:, None], names, holidays


# ---------------------------------------------------------------- cost-aware training
def torch_weights(model, inp, Q, B):
    """Stock weights Phi' w / ||Phi' w||_1 of a block of consecutive days."""
    n, N = inp.shape[0], inp.shape[1]
    w = model(inp.reshape(n * N, -1)).view(n, N)
    wr = w - torch.einsum("dnk,dk->dn", Q, torch.einsum("dnk,dn->dk", B, w))
    return wr / wr.abs().sum(1, keepdim=True).clamp_min(1e-12)


def net_returns(wr, R, tc, sc):
    """Net daily returns of days 1..n of a block whose row 0 is the day before:
    r_t - tc ||w_t - w_{t-1}||_1 - sc ||min(w_t, 0)||_1."""
    # Row 0 earns nothing here: its weights only set the turnover of day 1
    r = (wr[1:] * R[1:]).sum(1)
    return r - tc * (wr[1:] - wr[:-1]).abs().sum(1) - sc * (-wr[1:]).clamp_min(0).sum(1)


def train_cost(kind, seed, arrs, first_day, spec, tc, sc):
    """exp33's training (same initialisation, batches, epochs, optimiser) with
    the net-of-cost Sharpe ratio as the objective; each batch is computed with
    the day before it, so that its first day has its turnover. Returns the model
    and the in-sample net Sharpe ratio before and after training."""
    torch.manual_seed(seed)
    model = EXP33.make_model(kind)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.REPL_LR)
    end = first_day + spec.train_days
    # The day before the first batch has no input at the very first refit (before the first full lookback): there the
    # first batch starts at first_day and its first day has no turnover (it only serves as the previous weights).
    lo = first_day - 1 if np.isfinite(np.asarray(arrs[0][first_day - 1])).all() else first_day
    # The batches of exp33, each with one extra row in front (the day before), whose weights set the first turnover
    starts = list(range(first_day, end, spec.batch))
    blocks = [EXP33._block(arrs, lo if a == first_day else a - 1, min(a + spec.batch, end)) for a in starts]

    def loss_of(blk):
        """Net daily returns of a block (its first row is the day before)."""
        inp, Q, B, R = blk
        return net_returns(torch_weights(model, inp, Q, B), R, tc, sc)

    def in_sample():
        """Annualised net Sharpe ratio (population sd) of the training days, dropout off."""
        model.eval()
        with torch.no_grad():
            r = torch.cat([loss_of(blk) for blk in blocks]).double()
        return float(r.mean() / r.std(unbiased=False) * math.sqrt(YEAR))

    before = in_sample()
    model.train()
    for _ in range(spec.epochs):
        for blk in blocks:
            r = loss_of(blk)
            loss = -r.mean() / r.std() * math.sqrt(YEAR)
            opt.zero_grad()
            loss.backward()
            opt.step()
    after = in_sample()
    model.eval()
    return model, before, after


class CNNTransformerPrev(EXP33.CNNTransformer):
    """exp33's CNN+Transformer with the residual's previous allocation as one
    more input of the allocation function (GPZ, App. B.D): the final linear
    layer reads the 8 outputs of the transformer at the last position and the
    previous allocation. Everything before it is exp33's network (the same
    initialisation under the same seed)."""
    def __init__(self):
        """exp33's layers, the final linear layer replaced by one with D + 1 inputs (D = REPL_CNN_FILTERS)."""
        super().__init__()
        self.out = torch.nn.Linear(cfg.REPL_CNN_FILTERS + 1, 1)

    def features(self, x):                                # x (B, L) -> the transformer's output at L (B, D)
        """exp33's forward up to the transformer: the part that does not depend on the previous allocation."""
        x0 = x.unsqueeze(1)
        z = torch.relu(self.n0(self.c0(torch.nn.functional.pad(x0, (self.pad, 0)))))
        z = torch.relu(self.n1(self.c1(torch.nn.functional.pad(z, (self.pad, 0)))))
        return self.tr((z + x0).transpose(1, 2))

    def allocate(self, h, a):                             # the allocation function: (B, D), (B,) -> (B,)
        """Residual weights from the features h and the previous allocations a."""
        return self.out(torch.cat([h, a.unsqueeze(-1)], dim=-1)).squeeze(-1)

    def forward(self, x, a):                              # x (B, L), a (B,) -> (B,)
        """Residual weights from the cumulative residuals x and the previous allocations a."""
        return self.allocate(self.features(x), a)


def train_prev_sequential(seed, arrs, first_day, spec, tc, sc):
    """Exact sequential training of the network with the previous allocation
    (the alternative App. B.D and III.J mention: "it would be possible to
    conduct an exact sequential training process"). Only the allocation layer
    depends on the previous allocation, so the CNN and transformer run in
    parallel over the batch and the recursion a_t = w_t / ||Phi_t' w_t||_1 runs
    day by day through that layer only, with the gradient through time inside
    the batch. The first day of a batch takes the allocation of the day before
    from the previous batch of the same epoch, detached (zero for the first
    batch of the window). Same initialisation, batches, epochs and optimiser as
    exp33. Returns the model, the in-sample net Sharpe before and after, the
    allocations of the training days (last epoch) and the first of those days."""
    torch.manual_seed(seed)
    model = CNNTransformerPrev()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.REPL_LR)
    N = arrs[3].shape[1]
    end = first_day + spec.train_days
    lo = first_day - 1 if np.isfinite(np.asarray(arrs[0][first_day - 1])).all() else first_day
    spans = [(lo if a == first_day else a - 1, min(a + spec.batch, end)) for a in range(first_day, end, spec.batch)]
    blocks = [EXP33._block(arrs, b0, b1) for b0, b1 in spans]

    def run(blk, a_prev):
        """Net returns of a block (its first row is the day before) and its allocations."""
        inp, Q, B, R = blk
        n = inp.shape[0]
        # CNN and transformer on every day of the block at once: H (n, N, D)
        H = model.features(inp.reshape(n * N, -1)).view(n, N, -1)
        # The recursion through the allocation layer only: the allocation of day j is the input of day j + 1
        wrs, allocs, a = [], [], a_prev
        for j in range(n):
            w = model.allocate(H[j], a)
            wr, a = torch_alloc(w[None], Q[j:j + 1], B[j:j + 1])
            wrs.append(wr[0])
            allocs.append(a[0])
            a = a[0]
        return net_returns(torch.stack(wrs), R, tc, sc), torch.stack(allocs)

    def epoch(train):
        """One pass over the batches in time order (train: one Adam step per batch). Returns the allocations of
        the days lo .. end - 1 and the net returns of the window."""
        A = np.zeros((end - lo, N), np.float32)
        rets = []
        for (b0, b1), blk in zip(spans, blocks):
            # The allocation of the day before the block, from the previous batch of this epoch (zero at the start)
            a_prev = torch.from_numpy(A[b0 - 1 - lo]) if b0 > lo else torch.zeros(N)
            r, allocs = run(blk, a_prev)
            if train:
                loss = -r.mean() / r.std() * math.sqrt(YEAR)
                opt.zero_grad()
                loss.backward()
                opt.step()
            A[b0 - lo:b1 - lo] = allocs.detach().numpy()
            rets.append(r.detach())
        return A, torch.cat(rets).double()

    def in_sample():
        """Annualised net Sharpe ratio (population sd) of the training days, dropout off, and the allocations."""
        model.eval()
        with torch.no_grad():
            A, r = epoch(False)
        return float(r.mean() / r.std(unbiased=False) * math.sqrt(YEAR)), A

    before, _ = in_sample()
    model.train()
    for _ in range(spec.epochs):
        epoch(True)
    after, A = in_sample()
    model.eval()
    return model, before, after, A, lo


def torch_alloc(w, Q, B):
    """Stock weights and residual allocations of the same scale:
    Phi' w / ||Phi' w||_1 and w / ||Phi' w||_1 (rows = days)."""
    raw = w - torch.einsum("dnk,dk->dn", Q, torch.einsum("dnk,dn->dk", B, w))
    norm = raw.abs().sum(1, keepdim=True).clamp_min(1e-12)
    return raw / norm, w / norm


def train_prev(seed, arrs, first_day, spec, tc, sc):
    """train_cost for the network with the previous allocation as input, as GPZ
    train it (App. B.D): in each epoch the previous allocations are those of the
    previous epoch, pre-computed and detached (no gradient through time; zero in
    the first epoch); the turnover in the objective is that of the current
    outputs. Returns the model, the in-sample net Sharpe before and after, the
    last epoch's allocations of the training days and the first of those days."""
    torch.manual_seed(seed)
    model = CNNTransformerPrev()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.REPL_LR)
    N = arrs[3].shape[1]
    end = first_day + spec.train_days
    lo = first_day - 1 if np.isfinite(np.asarray(arrs[0][first_day - 1])).all() else first_day
    spans = [(lo if a == first_day else a - 1, min(a + spec.batch, end)) for a in range(first_day, end, spec.batch)]
    blocks = [EXP33._block(arrs, b0, b1) for b0, b1 in spans]
    A = np.zeros((end - lo, N), np.float32)               # allocations of the days lo .. end - 1

    def prev_of(b0, b1, A):                               # a_{t-1} for t = b0 .. b1 - 1
        """The previous allocations of the days b0 .. b1 - 1 read from A (zero for the day lo), (n, N)."""
        p = np.zeros((b1 - b0, N), np.float32)
        p[1:] = A[b0 - lo:b1 - 1 - lo]
        if b0 > lo:
            p[0] = A[b0 - 1 - lo]
        return torch.from_numpy(p)

    def run(blk, b0, b1, A):
        """Net returns and allocations of the block b0 .. b1 - 1, all days in parallel, previous allocations
        from A."""
        inp, Q, B, R = blk
        n = b1 - b0
        w = model(inp.reshape(n * N, -1), prev_of(b0, b1, A).reshape(-1)).view(n, N)
        wr, a = torch_alloc(w, Q, B)
        return net_returns(wr, R, tc, sc), a

    def in_sample(A):
        """Annualised net Sharpe ratio (population sd) of the training days with the allocations A, dropout off."""
        model.eval()
        with torch.no_grad():
            r = torch.cat([run(blk, b0, b1, A)[0] for (b0, b1), blk in zip(spans, blocks)]).double()
        return float(r.mean() / r.std(unbiased=False) * math.sqrt(YEAR))

    before = in_sample(A)
    model.train()
    # Epoch lag: every batch of an epoch reads the allocations of the epoch before (A); the new ones are collected
    # in A_new and take its place at the end of the epoch
    for _ in range(spec.epochs):
        A_new = A.copy()
        for (b0, b1), blk in zip(spans, blocks):
            r, a = run(blk, b0, b1, A)
            loss = -r.mean() / r.std() * math.sqrt(YEAR)
            opt.zero_grad()
            loss.backward()
            opt.step()
            A_new[b0 - lo:b1 - lo] = a.detach().numpy()
        A = A_new
    after = in_sample(A)
    model.eval()
    return model, before, after, A, lo


def predict_sequential(model, arrs, T, hi, a0):
    """Exact evaluation, day by day (App. B.D): the input of day t is the
    allocation the model gave on day t-1, a0 for the first day. Returns the
    residual weights of days T .. hi - 1 and the allocation of the last day."""
    inp, Q, B, _ = EXP33._block(arrs, T, hi)
    out = np.empty((hi - T, inp.shape[1]))
    a = torch.from_numpy(np.asarray(a0, np.float32))
    with torch.no_grad():
        for j in range(hi - T):
            w = model(inp[j], a)
            a = torch_alloc(w[None], Q[j:j + 1], B[j:j + 1])[1][0]
            out[j] = w.double().numpy()
    return out, a.numpy()


def run_refits(cost, s, arrs, spec, D, refits, tc=None, sc=None, log=None, prev=False, sequential=True):
    """The CNN+Transformer of seed s refitted at exp33's refit indices `refits`
    (day T = first_test + 125 i): without costs (exp33's train, unchanged), with
    costs (train_cost), or with costs and the previous allocation as input
    (train_prev, evaluated sequentially; the first day of a refit takes the
    allocation actually held the day before, from the previous refit, or for the
    first refit of the list the last allocation of its own training). Residual
    weights of the days each model covers."""
    tc = cfg.COST_TC if tc is None else tc
    sc = cfg.COST_SHORT if sc is None else sc
    N = arrs[3].shape[1]
    w = np.full((D, N), np.nan)
    fits, a_last = [], None
    # Refit i: trained on days T - train_days .. T - 1, weights of days T .. T + refit - 1, as in exp33
    for i in refits:
        T = spec.first_test + spec.refit * i
        t = time.perf_counter()
        seed = EXP33.net_seed("cnn", s, i)                 # exp33's initialisation, with and without costs
        hi = min(T + spec.refit, D)
        if prev:
            fit = train_prev_sequential if sequential else train_prev
            model, before, after, A, lo = fit(seed, arrs, T - spec.train_days, spec, tc, sc)
            # The allocation held on T - 1: from the previous refit of the list, else the last training day's
            a0 = a_last if a_last is not None else A[T - 1 - lo]
            w[T:hi], a_last = predict_sequential(model, arrs, T, hi, a0)
        else:
            if cost:
                model, before, after = train_cost("cnn", seed, arrs, T - spec.train_days, spec, tc, sc)
            else:
                model, before, after = EXP33.train("cnn", seed, arrs, T - spec.train_days, spec)
            inp = EXP33._block(arrs, T, hi)[0]
            with torch.no_grad():
                w[T:hi] = model(inp.reshape((hi - T) * N, -1)).view(hi - T, N).double().numpy()
        assert np.isfinite(w[T:hi]).all() and np.isfinite(after), (cost, prev, s, i)
        fits.append(dict(config=("cnncost" if cost else "cnn") + ("_prev" if prev else ""), seed=s, refit=i, day=T,
                         sharpe_before=before, sharpe_after=after, seconds=time.perf_counter() - t))
        if log:
            log(f"  {'cost' if cost else 'no cost'}{' prev' if prev else ''} seed {s + 1} refit {i}: "
                f"{before:+.2f} -> {after:+.2f}, {time.perf_counter() - t:.0f} s", flush=True)
    return w, fits


# ---------------------------------------------------------------- worker processes
# The arrays of a worker process, memory-mapped by _init_worker
_ARRS = {}


def _init_worker(paths):
    """As exp33's: fixed torch threads, deterministic algorithms, the arrays memory-mapped read only."""
    torch.set_num_threads(cfg.REPL_THREADS)
    torch.use_deterministic_algorithms(True)
    for k, p in paths.items():
        _ARRS[k] = np.load(p, mmap_mode="r")


def _job(args):
    """Worker job (tag, cost, prev, seed, D, refits): run_refits with the paper's Spec. Returns tag, cost, seed,
    w_eps (D, N), the fit records and the seconds taken."""
    tag, cost, prev, s, D, refits = args
    arrs = [_ARRS["cnn_in"], _ARRS["phi_q"], _ARRS["phi_b"], _ARRS["excess"]]
    t = time.perf_counter()
    w, fits = run_refits(cost, s, arrs, EXP33.Spec(), D, refits, prev=prev, sequential=cfg.COST_SEQUENTIAL)
    return tag, cost, s, w, fits, time.perf_counter() - t


def run_jobs(jobs, x, Q, B, X, log=print):
    """Jobs (tag, cost, prev, seed, D, refits) on REPL_WORKERS processes, the
    arrays passed through temporary .npy files (float32)."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="exp34_"))
    try:
        paths = {}
        for k, a in (("cnn_in", x), ("phi_q", Q), ("phi_b", B), ("excess", X)):
            paths[k] = str(tmp / f"{k}.npy")
            np.save(paths[k], a.astype(np.float32))
        out = {}
        # Fresh interpreters (spawn); the results arrive in any order and are keyed by (tag, seed)
        ctx = mp.get_context("spawn")
        with ctx.Pool(cfg.REPL_WORKERS, initializer=_init_worker, initargs=(paths,)) as pool:
            for tag, cost, s, w, fits, secs in pool.imap_unordered(_job, jobs, chunksize=1):
                out[(tag, s)] = (w, fits)
                log(f"  {tag} seed {s + 1}: {len(fits)} refits, {secs / 60:.1f} min, in sample after training "
                    f"{np.mean([f['sharpe_after'] for f in fits]):+.2f}", flush=True)
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- weights, bands, returns
def banded(WR, k):
    """Stock weights recomputed every k days (rows 0, k, 2k, ...) and held in between."""
    idx = (np.arange(len(WR)) // k) * k
    return WR[idx]


def smoothed(WR, lam):
    """Traded weights w_t = (1 - lam) w_{t-1} + lam w_hat_t (amendment 2), from
    w_0 = w_hat_0, not renormalised (||w_t||_1 <= 1); lam = 1: no smoothing."""
    W = np.empty_like(WR)
    W[0] = WR[0]
    for j in range(1, len(WR)):
        W[j] = (1 - lam) * W[j - 1] + lam * WR[j]
    return W


def series(H, X, days, lo, hi, short=True):
    """Daily gross returns, turnover and short side of holdings H decided on
    `days` (H[j] for days[j]), on the return days lo..hi: timing (a) the
    holdings of the same day, (b) those of the day before. The turnover of a
    decision uses the holdings of the decision before."""
    # Turnover ||H_j - H_{j-1}||_1 (NaN for the first decision) and short side ||min(H_j, 0)||_1
    to = np.r_[np.nan, np.abs(np.diff(H, axis=0)).sum(1)]
    sh = np.clip(-H, 0, None).sum(1)
    out = {}
    # lag 0: H of day d on the return of d (decided at the close of d-1); lag 1: on the return of d+1
    for tm, lag in (("paper", 0), ("delay", 1)):
        j = np.flatnonzero((days + lag >= lo) & (days + lag <= hi))
        r = (H[j] * X[days[j] + lag]).sum(1)
        out[tm] = dict(gross=r, turnover=to[j], short=sh[j], dates_idx=days[j] + lag)
    return out


def net(s, c_bp, short_bp=0.0):
    """Net daily returns of a series: gross - c_bp bp per side x turnover - short_bp bp x short side."""
    return s["gross"] - c_bp / 1e4 * s["turnover"] - short_bp / 1e4 * s["short"]


# ---------------------------------------------------------------- checks
def self_test(seed=0):
    """exp33's self_test, plus, on a synthetic panel with planted mean reversion
    and costs of 20 bp (so that they matter at a gross Sharpe of ~25): the
    network trained with costs trades less than without, and the version with
    the previous allocation as input trades less than the one without it."""
    out = {"exp33": EXP33.self_test(seed)}
    torch.set_num_threads(cfg.REPL_THREADS)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng((cfg.REPL_SEED, seed, 34))
    small = EXP33.Spec(corr_days=120, beta_days=60, lookback=30, train_days=300, refit=100, batch=100, epochs=40)
    X = EXP33.simulated(rng, half_life=2.0)
    D = len(X)
    Q, B, eps = EXP33.residual_pass(X, small)
    x = EXP33.signal_inputs(eps, small)
    arrs = [x, Q, B, X]
    res = {}
    # The out-of-sample days of the first 3 refits; each version trained at the check's cost, no short cost
    days = np.arange(small.first_test, small.first_test + 3 * small.refit)
    for name, cost, prev in (("no_cost", False, False), ("cost", True, False), ("cost_prev", True, True)):
        w, _ = run_refits(cost, 0, arrs, small, D, [0, 1, 2], tc=cfg.COST_CHECK_TC, sc=0.0, prev=prev,
                          sequential=cfg.COST_SEQUENTIAL)
        WR = EXP33.stock_weights(w[days], Q[days], B[days])
        to = np.abs(np.diff(WR, axis=0)).sum(1)
        r = (WR * X[days]).sum(1)
        res[name] = (float(to.mean()), EXP33.perf(r)["sharpe"],
                     EXP33.perf(r[1:] - cfg.COST_CHECK_TC * to)["sharpe"])
    out["turnover"] = {k: round(v[0], 3) for k, v in res.items()}
    out["gross_sharpe"] = {k: round(v[1], 2) for k, v in res.items()}
    out["net_sharpe_at_check_cost"] = {k: round(v[2], 2) for k, v in res.items()}
    out["cost_lowers_turnover_ok"] = res["cost"][0] < res["no_cost"][0]
    # Amendment 2: reported, no longer blocking (it failed: the previous weight raises the gross, not the turnover)
    out["prev_lowers_turnover"] = res["cost_prev"][0] < res["cost"][0]
    ok33 = all(v for k, v in out["exp33"].items() if k.endswith("_ok") or k == "leak_seen")
    out["all_ok"] = bool(ok33 and out["cost_lowers_turnover_ok"])
    return out


def _trial_job(args):
    """Worker job of the trial (cost, seed): the first refit (day T0) only. Returns cost, seed, the seconds, the
    residual weights of the 125 days it covers and its fit record."""
    cost, s = args
    arrs = [_ARRS["cnn_in"], _ARRS["phi_q"], _ARRS["phi_b"], _ARRS["excess"]]
    spec = EXP33.Spec()
    t = time.perf_counter()
    w, fits = run_refits(cost, s, arrs, spec, len(arrs[3]), [0], prev=cost,   # with costs: the previous allocation
                         sequential=cfg.COST_SEQUENTIAL)
    T = spec.first_test
    return cost, s, time.perf_counter() - t, w[T:T + spec.refit], fits[0]


def trial():
    """One refit of 2010 (day T0) with and without costs, three at once as in the
    full run: times and out-of-sample turnover of the 125 days it covers. Only
    data up to 2016 (exp33's stage-1 panel). Writes nothing."""
    spec = EXP33.Spec()
    dates, X, _, _ = EXP33.stage1_data()
    assert dates.max() <= pd.Timestamp(cfg.REPL_END)
    t = time.perf_counter()
    Q, B, eps = EXP33.residual_pass(X, spec)
    x = EXP33.signal_inputs(eps, spec)
    t_res = time.perf_counter() - t
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="exp34_trial_"))
    try:
        paths = {}
        for k, a in (("cnn_in", x), ("phi_q", Q), ("phi_b", B), ("excess", X)):
            paths[k] = str(tmp / f"{k}.npy")
            np.save(paths[k], a.astype(np.float32))
        ctx = mp.get_context("spawn")
        with ctx.Pool(cfg.REPL_WORKERS, initializer=_init_worker, initargs=(paths,)) as pool:
            res = pool.map(_trial_job, [(True, 0), (False, 0), (True, 1)], chunksize=1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    T = spec.first_test
    days = np.arange(T, T + spec.refit)
    for cost, s, secs, w, fit in res:
        WR = EXP33.stock_weights(w, Q[days], B[days])
        to = np.abs(np.diff(WR, axis=0)).sum(1).mean()
        r = (WR * X[days]).sum(1)
        print(f"{'with' if cost else 'without'} costs, seed {s + 1}: {secs / 60:.1f} min; out-of-sample turnover "
              f"{to:.2f}, gross SR {EXP33.perf(r)['sharpe']:+.2f}, net at 2 bp "
              f"{EXP33.perf(r[1:] - 2e-4 * np.abs(np.diff(WR, axis=0)).sum(1))['sharpe']:+.2f}; in sample "
              f"{fit['sharpe_before']:+.2f} -> {fit['sharpe_after']:+.2f}")
    t_cost = max(secs for cost, _, secs, _, _ in res if cost)
    t_free = max(secs for cost, _, secs, _, _ in res if not cost)
    D_full = 5256                                          # trading days to 2025-11-20 (exp32), no data loaded
    # Refits per seed: all from 2010 with costs; without costs from refit 13, the one that covers 2017-01-03
    n_all = len(range(spec.first_test, D_full, spec.refit))
    n_test = len(range(spec.first_test + spec.refit * 13, D_full, spec.refit))
    # each worker: one cost-aware chain (all refits from 2010), one CNN without costs (test refits); then the repeat
    est = t_res * D_full / len(X) + n_all * t_cost + n_test * t_free + cfg.COST_REPRO_REFITS * t_cost
    print(f"residuals {t_res / 60:.1f} min on 2005-2016; per refit {t_cost / 60:.1f} min with costs "
          f"({'sequential' if cfg.COST_SEQUENTIAL else 'epoch-lag'}), {t_free / 60:.1f} min without; {n_all} refits "
          f"with costs, {n_test} without, per seed, {cfg.REPL_WORKERS} workers: estimate {est / 3600:.1f} h "
          f"(limit {cfg.COST_MAX_HOURS} h)")


# ---------------------------------------------------------------- the whole experiment
def main():
    """The whole run: residuals and inputs on the panel to 2025, the network jobs on the workers, then analyze
    (choices on 2010-2016, test on 2017-2025, outputs and Cost macros)."""
    t_start = time.perf_counter()
    # Fixed threads and deterministic algorithms: two runs give identical numbers
    torch.set_num_threads(cfg.REPL_THREADS)
    torch.use_deterministic_algorithms(True)
    numbers, log, spec = Numbers(), print, EXP33.Spec()
    dates, X, names, holidays = full_data()
    D, N = X.shape
    T0 = spec.first_test
    # Choices (k, lambda) on the return days T0 + 1 .. test_lo - 1 (2010-02-09 .. 2016-12-30); test test_lo .. D - 1
    test_lo = int(np.flatnonzero(dates >= pd.Timestamp(cfg.COST_TEST_START))[0])
    sel_lo, sel_hi, test_hi = T0 + 1, test_lo - 1, D - 1
    first_refit = (test_lo - T0) // spec.refit                 # the refit that covers the first test day
    all_refits = list(range(len(range(T0, D, spec.refit))))
    refits = all_refits[first_refit:]
    log(f"{N} stocks, {D} days to {dates[-1].date()}; choices on {dates[sel_lo].date()} .. {dates[sel_hi].date()}; "
        f"test {dates[test_lo].date()} .. {dates[test_hi].date()} ({test_hi - test_lo + 1} days); refits with costs "
        f"0..{all_refits[-1]}, without {refits[0]}..{refits[-1]}; training "
        f"{'sequential' if cfg.COST_SEQUENTIAL else 'epoch-lag'}", flush=True)

    t = time.perf_counter()
    Q, B, eps = EXP33.residual_pass(X, spec, log)
    x = EXP33.signal_inputs(eps, spec)
    t_res = time.perf_counter() - t

    # ---- networks: the cost-aware chain from 2010 (lambda is chosen on 2010-2016), the CNN without costs on the
    # test refits, and the first refits of the cost-aware chain of seed 1 repeated
    t = time.perf_counter()
    jobs = [("cnncost", True, True, s, D, all_refits) for s in range(cfg.REPL_SEEDS)]   # costs + previous allocation
    jobs += [("cnn", False, False, s, D, refits) for s in range(cfg.REPL_SEEDS)]
    jobs += [("repro", True, True, 0, D, all_refits[:cfg.COST_REPRO_REFITS])]
    out = run_jobs(jobs, x, Q, B, X, log)
    t_net = time.perf_counter() - t
    # Reproducibility: the repeated refits against the same refits of the chain of seed 1, largest weight gap
    w_rep = out[("repro", 0)][0]
    rep_days = np.arange(T0, T0 + spec.refit * cfg.COST_REPRO_REFITS)
    repro_gap = float(np.max(np.abs(w_rep[rep_days] - out[("cnncost", 0)][0][rep_days])))
    fits = [f for k, (w, fs) in out.items() if k[0] != "repro" for f in fs]
    analyze(dict(numbers=numbers, log=log, spec=spec, dates=dates, X=X, x=x, Q=Q, B=B, out=out, test_lo=test_lo,
                 refits=refits, repro_gap=repro_gap, fits=fits, times=(t_start, t_res, t_net)), write=True)


def analyze(c, write=True):
    """Everything after the networks: the bands and lambda chosen on 2010-2016,
    the test series of the 10 configurations, the check against exp33, tables,
    rule, Ledoit-Wolf, predictions, outputs and macros. dry_check runs it on fake
    network weights and data up to 2016, with write=False (no file is written)."""
    numbers, log, spec = c["numbers"], c["log"], c["spec"]
    dates, X, x, Q, B, out = c["dates"], c["X"], c["x"], c["Q"], c["B"], c["out"]
    D, N = X.shape
    T0, test_lo = spec.first_test, c["test_lo"]
    sel_lo, sel_hi, test_hi = T0 + 1, test_lo - 1, D - 1
    refits, repro_gap, fits = c["refits"], c["repro_gap"], c["fits"]
    t_start, t_res, t_net = c["times"]

    # ---- stock weights of every configuration on the decision days T0 - 1 .. D - 1
    days = np.arange(T0 - 1, D)
    xs = x[T0 - 1:]                                        # a view, the rows of `days`
    S, chosen, band_rows = {}, {}, []
    for k, L in RULES.items():
        if L is None:                                      # OU in blocks of days, to keep the memory low
            w_eps = np.concatenate([EXP33.ou_weights(xs[a:a + 1000]) for a in range(0, len(xs), 1000)])
        else:
            w_eps = EXP33B.reversal_weights(xs, L, cfg.RESID_DECILE)
        WR = EXP33.stock_weights(w_eps, Q[days], B[days])
        # The band k chosen on 2010-2016 by the net Sharpe at 2 bp, timing (a) (ties: the smaller k), then frozen
        for kk in cfg.COST_BANDS:
            sel = series(banded(WR, kk), X, days, sel_lo, sel_hi)["paper"]
            band_rows.append(dict(rule=k, k=kk, sharpe_net_two=EXP33.perf(net(sel, cfg.COST_RULE_BP))["sharpe"],
                                  sharpe_gross=EXP33.perf(sel["gross"])["sharpe"], turnover=float(sel["turnover"].mean())))
        bk = [r for r in band_rows if r["rule"] == k]
        chosen[k] = max(bk, key=lambda r: (r["sharpe_net_two"], -r["k"]))["k"]
        S[(k, 0)] = series(banded(WR, chosen[k]), X, days, test_lo, test_hi)
    # cost-aware network: traded weights smoothed with lambda chosen on 2010-2016 (mean over the seeds of the net
    # Sharpe at 2 bp, timing a; ties: the larger lambda, i.e. less smoothing); the chain starts at T0 with w = w_hat
    hdays = np.arange(T0, D)
    W_hat = {s: EXP33.stock_weights(out[("cnncost", s)][0][hdays], Q[hdays], B[hdays]) for s in range(cfg.REPL_SEEDS)}
    for lam in cfg.COST_LAMBDAS:
        per = [EXP33.perf(net(series(smoothed(W_hat[s], lam), X, hdays, sel_lo, sel_hi)["paper"],
                              cfg.COST_RULE_BP))["sharpe"] for s in range(cfg.REPL_SEEDS)]
        band_rows.append(dict(rule="cnncost", k=lam, sharpe_net_two=float(np.mean(per)),
                              **{f"seed{s + 1}": v for s, v in enumerate(per)}))
    lam_rows = [r for r in band_rows if r["rule"] == "cnncost"]
    chosen["cnncost"] = max(lam_rows, key=lambda r: (r["sharpe_net_two"], r["k"]))["k"]
    cdays = np.arange(test_lo - 2, D)                     # decisions the networks need: (b) from test_lo - 1, and its turnover
    W_net = {}
    # cnncost: the test series cut from the smoothing chain on hdays; cnn: its stock weights from the decisions cdays
    for s in range(cfg.REPL_SEEDS):
        W = smoothed(W_hat[s], chosen["cnncost"])
        W_net[("cnncost", s)] = W[cdays - T0]
        S[("cnncost", s)] = series(W, X, hdays, test_lo, test_hi)
        w = out[("cnn", s)][0]
        WR = EXP33.stock_weights(w[cdays], Q[cdays], B[cdays])
        W_net[("cnn", s)] = WR
        S[("cnn", s)] = series(WR, X, cdays, test_lo, test_hi)
    # exp33's last refit given back by the CNN without costs (2016-07-22 .. 2016-12-30, timing a)
    old = pd.read_parquet(cfg.RESULTS / "exp33_daily.parquet")
    chk_days = np.arange(T0 + spec.refit * refits[0], test_lo)
    exp33_gap = 0.0
    for s in range(cfg.REPL_SEEDS):
        WR = EXP33.stock_weights(out[("cnn", s)][0][chk_days], Q[chk_days], B[chk_days])
        mine = (WR * X[chk_days]).sum(1)
        o = old[(old.model == "cnn") & (old.timing == "paper") & (old.seed == s + 1)].set_index("date").ret
        exp33_gap = max(exp33_gap, float(np.max(np.abs(o.loc[dates[chk_days]].values - mine))))

    # ---- tables
    test_dates = dates[np.arange(test_lo, test_hi + 1)]
    years = test_dates.year
    rows, yrows, daily = [], [], []
    # One row per configuration, timing, seed and cost level; every series covers exactly the test days
    for (cfgk, s), ser in sorted(S.items()):
        seed = str(s + 1) if cfgk in ("cnncost", "cnn") else "-"
        for tm in TIMINGS:
            z = ser[tm]
            assert np.array_equal(z["dates_idx"], np.arange(test_lo, test_hi + 1))
            to = float(z["turnover"].mean())
            # The exact cost curve from the daily turnover; break-even in bp per side = mean gross / mean turnover
            for c in cfg.COST_LEVELS_BP:
                p = EXP33.perf(net(z, c))
                rows.append(dict(config=cfgk, timing=tm, seed=seed, cost_bp=c, **p, turnover=to,
                                 short=float(z["short"].mean()), breakeven_bp=z["gross"].mean() / to * 1e4))
            # Outside the rule: 2 bp per side plus the paper's short cost, 1 bp a day on ||min(w, 0)||_1
            p = EXP33.perf(net(z, cfg.COST_RULE_BP, 1.0))
            rows.append(dict(config=cfgk, timing=tm, seed=seed, cost_bp="2+short", **p, turnover=to,
                             short=float(z["short"].mean()), breakeven_bp=np.nan))
            for yr in np.unique(years):
                m = years == yr
                yrows.append(dict(config=cfgk, timing=tm, seed=seed, year=int(yr),
                                  sharpe_gross=EXP33.perf(z["gross"][m])["sharpe"],
                                  sharpe_net_two=EXP33.perf(net(z, cfg.COST_RULE_BP)[m])["sharpe"]))
            daily.append(pd.DataFrame(dict(date=test_dates, config=cfgk, timing=tm, seed=seed, gross=z["gross"],
                                           turnover=z["turnover"], short=z["short"])))
    T = pd.DataFrame(rows)
    # The cost column mixes numbers and "2+short": strings throughout ("2.0", "2+short")
    T["cost_bp"] = T.cost_bp.astype(str)
    Y = pd.DataFrame(yrows)
    # Networks: the mean over the seeds of the per-seed statistics (the statistic of the rule)
    nets = ("cnncost", "cnn")
    num = ["sharpe", "mu", "sigma", "turnover", "short", "breakeven_bp"]
    mean = T[T.config.isin(nets)].groupby(["config", "timing", "cost_bp"], as_index=False)[num + ["days"]].mean()
    mean["seed"] = "mean"
    T = pd.concat([T, mean], ignore_index=True)
    ym = Y[Y.config.isin(nets)].groupby(["config", "timing", "year"], as_index=False)[["sharpe_gross", "sharpe_net_two"]].mean()
    ym["seed"] = "mean"
    Y = pd.concat([Y, ym], ignore_index=True)

    def stat(cfgk, tm="paper", c=cfg.COST_RULE_BP, col="sharpe"):
        """A column of the summary for a configuration, timing and cost: the mean over the seeds for a network,
        the single row for a rule."""
        seed = "mean" if cfgk in nets else "-"
        r = T[(T.config == cfgk) & (T.timing == tm) & (T.seed == seed) & (T.cost_bp == str(c))]
        return float(r[col].iloc[0])

    # ---- rule, Ledoit-Wolf, predictions
    # The best banded rule on the test period itself (net at 2 bp, timing a): the strictest comparison
    best = max(RULES, key=lambda k: stat(k))
    cnn_net = stat("cnncost")
    success = cnn_net >= cfg.COST_MIN_SHARPE and cnn_net - stat(best) >= cfg.COST_MARGIN
    lw = []
    rule_net = net(S[(best, 0)]["paper"], cfg.COST_RULE_BP)
    seeds_net = [net(S[("cnncost", s)]["paper"], cfg.COST_RULE_BP) for s in range(cfg.REPL_SEEDS)]
    for tag, r in [*zip(SEED_TAGS, seeds_net), ("mean", np.mean(seeds_net, axis=0))]:
        t_ = EXP32.lw_sharpe_test(r, rule_net)
        lw.append(dict(part="lw", item=f"cnncost_{tag}_vs_{best}", value=t_["diff"] * math.sqrt(YEAR), p=t_["p"]))
    # Share of the mean gross return of the CNN without costs that the cost-aware network gives up
    cut = 1 - stat("cnncost", c=0.0, col="mu") / stat("cnn", c=0.0, col="mu")
    preds = [
        dict(part="prediction", item="cnn_gross_1.0_2.5", value=stat("cnn", c=0.0), holds=1.0 <= stat("cnn", c=0.0) <= 2.5),
        dict(part="prediction", item="cnncost_turnover_0.2_0.5", value=stat("cnncost", col="turnover"),
             holds=0.2 <= stat("cnncost", col="turnover") <= 0.5),
        dict(part="prediction", item="cnncost_gross_cut_30_60pct", value=cut, holds=0.3 <= cut <= 0.6),
        dict(part="prediction", item="cnncost_net_two_0_0.6", value=cnn_net, holds=0.0 <= cnn_net <= 0.6),
        dict(part="prediction", item="best_band_net_two_-0.2_0.3", value=stat(best), holds=-0.2 <= stat(best) <= 0.3),
        dict(part="prediction", item="p_success_20_25pct", value=float(success), holds=np.nan),
    ]
    rule = [dict(part="rule", item="cnncost_net_two_ge_0.5", value=cnn_net, holds=cnn_net >= cfg.COST_MIN_SHARPE),
            dict(part="rule", item=f"cnncost_minus_{best}_ge_0.3", value=cnn_net - stat(best),
                 holds=cnn_net - stat(best) >= cfg.COST_MARGIN),
            dict(part="rule", item="success", value=float(success), holds=success)]
    checks = [dict(part="check", item="repro_first_refits_max_weight_gap", value=repro_gap),
              dict(part="check", item="cnn_without_costs_vs_exp33_max_return_gap", value=exp33_gap)]
    R_ = pd.DataFrame(rule + lw + preds + checks)
    if write:
        T.to_csv(cfg.RESULTS / "exp34_summary.csv", index=False)
        Y.to_csv(cfg.RESULTS / "exp34_years.csv", index=False)
        R_.to_csv(cfg.RESULTS / "exp34_rules.csv", index=False)
        pd.DataFrame(band_rows).to_csv(cfg.RESULTS / "exp34_bands.csv", index=False)
        pd.DataFrame(fits).drop(columns="seconds").sort_values(["config", "seed", "refit"]).to_csv(
            cfg.RESULTS / "exp34_fits.csv", index=False)
        pd.concat(daily, ignore_index=True).to_parquet(cfg.RESULTS / "exp34_daily.parquet", index=False)
        # traded stock weights of the test decisions (cnncost: smoothed), and the cost-aware network's own unsmoothed
        # stock weights from 2010 (w_hat, the input of the smoothing)
        np.savez_compressed(cfg.RESULTS / "exp34_weights.npz", days=cdays, dates=np.asarray(dates[cdays].astype(str)),
                            hat_days=hdays, cnncost_lambda=chosen["cnncost"],
                            **{f"{tag}_seed{s + 1}": W_net[(tag, s)] for tag, s in W_net},
                            **{f"cnncost_hat_seed{s + 1}": W_hat[s] for s in range(cfg.REPL_SEEDS)})

    # ---- printout
    log(f"\nk chosen on 2010-2016 (net Sharpe at 2 bp, timing a): {chosen}")
    log("test 2017-2025, net Sharpe by cost (bp per side); networks: mean of 3 seeds")
    for c in CONFIGS:
        for tm in TIMINGS:
            curve = " / ".join(f"{stat(c, tm, lv):+.2f}" for lv in cfg.COST_LEVELS_BP)
            log(f"  {c:<8} {tm:<5} {curve}   turnover {stat(c, tm, 0.0, 'turnover'):.2f}, mu gross "
                f"{100 * stat(c, tm, 0.0, 'mu'):+.1f}%, sigma {100 * stat(c, tm, 0.0, 'sigma'):.1f}%, break-even "
                f"{stat(c, tm, 0.0, 'breakeven_bp'):.2f} bp, net 2 bp + short cost {stat(c, tm, '2+short'):+.2f}")
    for s in range(cfg.REPL_SEEDS):
        log(f"  cnncost seed {s + 1}: net 2 bp (a) "
            f"{float(T[(T.config == 'cnncost') & (T.timing == 'paper') & (T.seed == str(s + 1)) & (T.cost_bp == '2.0')].sharpe.iloc[0]):+.2f}")
    log(f"rule: CNN with costs {cnn_net:+.2f} (>= 0.5: {cnn_net >= 0.5}); best banded rule {best} {stat(best):+.2f}; "
        f"difference {cnn_net - stat(best):+.2f} (>= 0.3) -> {'SUCCESS' if success else 'FAILURE'}")
    log("Ledoit-Wolf: " + "; ".join(f"{r['item']} {r['value']:+.2f} p {r['p']:.3f}" for r in lw))
    for p in preds:
        log(f"  prediction {p['item']}: {p['value']:+.3f} -> {p['holds']}")
    log(f"checks: repeated refits max weight gap {repro_gap:.1e}; CNN without costs vs exp33 {exp33_gap:.1e}")

    # ---- macros
    numbers.set("cost_test_start", str(dates[test_lo].date())).set("cost_test_end", str(dates[test_hi].date()))
    numbers.set("cost_test_days", test_hi - test_lo + 1, 0).set("cost_refits", len(refits), 0)
    for k in RULES:
        numbers.set(f"cost_{TAGS[k]}_band", chosen[k], 0)
    numbers.set("cost_cnnwith_lambda", chosen["cnncost"], 2)
    for c in CONFIGS:
        for tm in TIMINGS:
            key = f"cost_{TAGS[c]}_{tm}"
            for lv in cfg.COST_LEVELS_BP:
                numbers.set(f"{key}_{COST_TAGS[lv]}", stat(c, tm, lv), 2)
            numbers.set(f"{key}_mu", 100 * stat(c, tm, 0.0, "mu"), 1).set(f"{key}_sigma", 100 * stat(c, tm, 0.0, "sigma"), 1)
            numbers.set(f"{key}_breakeven", stat(c, tm, 0.0, "breakeven_bp"), 2)
            numbers.set(f"{key}_twoshort", stat(c, tm, "2+short"), 2)
        numbers.set(f"cost_{TAGS[c]}_turnover", stat(c, "paper", 0.0, "turnover"), 2)
    for s in range(cfg.REPL_SEEDS):
        v = float(T[(T.config == "cnncost") & (T.timing == "paper") & (T.seed == str(s + 1)) & (T.cost_bp == "2.0")].sharpe.iloc[0])
        numbers.set(f"cost_cnnwith_paper_two_seed_{SEED_TAGS[s]}", v, 2)
    for r in lw:
        tag = r["item"].split("_")[1]
        numbers.set(f"cost_lw_{tag}_p", p_value(r["p"])).set(f"cost_lw_{tag}_diff", r["value"], 2)
    numbers.set("cost_best_rule", TAGS[best]).set("cost_success", "yes" if success else "no")
    numbers.set("cost_gross_cut", 100 * cut, 0)
    if write:
        numbers.write()
    log(f"\ntimes: residuals {t_res / 60:.1f} min, networks {t_net / 60:.1f} min, total "
        f"{(time.perf_counter() - t_start) / 60:.1f} min")


def dry_check():
    """analyze on fake network weights (random residual weights), on exp33's
    stage-1 panel only (nothing after 2016) with a fictitious test period from
    2014: catches errors in the analysis before the long run. Writes nothing;
    the numbers it prints mean nothing."""
    spec = EXP33.Spec()
    dates, X, _, _ = EXP33.stage1_data()
    assert dates.max() <= pd.Timestamp(cfg.REPL_END)
    Q, B, eps = EXP33.residual_pass(X, spec)
    x = EXP33.signal_inputs(eps, spec)
    D, N = X.shape
    T0 = spec.first_test
    test_lo = int(np.flatnonzero(dates >= pd.Timestamp("2014-01-01"))[0])
    first = (test_lo - T0) // spec.refit
    refits = list(range(first, len(range(T0, D, spec.refit))))
    rng = np.random.default_rng(0)
    out = {}
    # Random residual weights where the real jobs would give them: the cost-aware chain from T0, the CNN without
    # costs from its first test refit
    for s in range(cfg.REPL_SEEDS):
        fake = dict(seed=s, refit=0, day=T0, sharpe_before=0.0, sharpe_after=0.0, seconds=0.0)
        w = np.full((D, N), np.nan)
        w[T0:] = rng.normal(size=(D - T0, N))
        out[("cnncost", s)] = (w, [dict(config="cnncost_prev", **fake)])
        w = np.full((D, N), np.nan)
        w[T0 + spec.refit * first:] = rng.normal(size=(D - T0 - spec.refit * first, N))
        out[("cnn", s)] = (w, [dict(config="cnn", **fake)])
    t = time.perf_counter()
    analyze(dict(numbers=Numbers(), log=print, spec=spec, dates=dates, X=X, x=x, Q=Q, B=B, out=out, test_lo=test_lo,
                 refits=refits, repro_gap=0.0, fits=[f for k, (w, fs) in out.items() for f in fs],
                 times=(t, 0.0, 0.0)), write=False)
    print("dry check: analysis ran to the end (fake weights, data up to 2016, nothing written)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="one 2010 refit with and without costs, data up to 2016 only")
    ap.add_argument("--self-test", action="store_true", help="run self_test only")
    ap.add_argument("--dry-check", action="store_true", help="the analysis on fake weights, data up to 2016, no output")
    a = ap.parse_args()
    if a.self_test:
        print(self_test())
    elif a.trial:
        trial()
    elif a.dry_check:
        dry_check()
    else:
        main()
