"""exp49 (extra, post-thesis): deep RL agents on the real data. P = exp46's arm B
(PPO) with three times its budget; S = SAC with continuous weights; A1 = exp46's
arm A trained once to 2016 and frozen.

This module: paths, seeds, the SAC agent (the book from the scores, the
environment, the networks, the replay buffer, the trainer, the greedy run), the
training jobs and the worker pool. State, book, costs, timings and PPO are
exp46's: lib46, nets46 and run46 are imported from their folder; their main()
and the functions that write (run46.job_*, run46.wlog, run46.step2/3, the exp46
script) are never called.
"""
import sys
sys.dont_write_bytecode = True

import os, pathlib, time, math, copy, hashlib, subprocess, tempfile, json
import multiprocessing as mp
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP46_DIR = ROOT / "extra" / "exp46_learned_sparse"
TMP = pathlib.Path(tempfile.gettempdir())
CACHE = pathlib.Path(os.environ.get("EXP49_CACHE", TMP / "exp49_cache"))
CACHE46 = TMP / "exp46_cache"                         # exp46's arrays and PPO checkpoints, read only
RES = pathlib.Path(os.environ.get("EXP49_RESULTS", HERE / "results"))
LOG_PATH = RES / "log.txt"
# run46 sends its progress lines and its cache files to these two folders: pointed inside exp49's cache, so that
# nothing of exp46 can be written by mistake (only pure functions of run46 are used)
os.environ["EXP46_RESULTS"] = str(CACHE / "guard_exp46_results")
os.environ["EXP46_CACHE"] = str(CACHE / "guard_exp46_cache")
for _p in (str(EXP46_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch                                          # noqa: E402
import torch.nn as nn                                 # noqa: E402
import torch.nn.functional as F                       # noqa: E402

import lib46 as L                                     # noqa: E402
import nets46 as NN                                   # noqa: E402
import run46 as R46                                   # noqa: E402

cfg = L.cfg
K = L.K_MAIN                                          # 5 names per side
STEP = NN.PPO["envs"] * NN.PPO["episode"]             # 4,000 env-days per PPO update
B46_BUDGET = 1_920_000                                # exp46's PPO budget per seed
P_BUDGET = 3 * B46_BUDGET                             # P: 5,760,000 env-days per seed
FT_SHARE = 0.2                                        # fine-tuning to 2016: 20% of the budget
S_SIM_SHARE = 0.25                                    # S: simulator pretraining, 25% of its budget
REWARD_SCALE = NN.REWARD_SCALE                        # 100
SAC = dict(gamma=0.99, tau=0.005, lr=3e-4, batch=64, envs=16, episode=250, buffer=200_000, scale=3.0,
           log_std_min=-20.0, log_std_max=2.0, warmup=4_000, hidden=64,
           st_T=0.3)          # actor's gradient through the book: straight-through at T = 0.3 (None: the hard book)
SEED49 = 49


def seed49(*keys):
    """An integer seed of its own stream: SeedSequence([cfg.SEED, 49, *keys])."""
    keys = [int(k) if not isinstance(k, str) else int(hashlib.md5(k.encode()).hexdigest()[:8], 16) for k in keys]
    return int(np.random.SeedSequence([cfg.SEED, SEED49, *keys]).generate_state(1)[0])


def free_ram():
    """Free (available) and total physical memory in bytes (GlobalMemoryStatusEx)."""
    import ctypes

    class MemStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MemStatus()
    m.dwLength = ctypes.sizeof(MemStatus)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys, m.ullTotalPhys


def top_memory(n=8):
    """The process groups with the largest private memory (for the RAM stop rule)."""
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-Process | Group-Object Name | ForEach-Object { '{0};{1}' -f $_.Name, "
                          "[int](($_.Group | Measure-Object PrivateMemorySize64 -Sum).Sum/1MB) }"],
                         capture_output=True, text=True).stdout.split()
    rows = [(a, int(b)) for a, b in (r.rsplit(";", 1) for r in out if ";" in r)]
    return sorted(rows, key=lambda r: -r[1])[:n]


# ---------------------------------------------------------------- SAC: the book from the scores
def select_sides(a, k=K):
    """Long: the k highest a (stable: ties to the lower index); short: the k lowest a among the other stocks."""
    iL = np.argsort(-a, kind="stable")[:k]
    oa = np.argsort(a, kind="stable")
    iS = oa[~np.isin(oa, iL)][:k]
    return iL, iS


def book_weights(a, beta, k=K):
    """SAC's book of one day: sides by select_sides, softmax of a (long) and of -a (short) on the chosen stocks,
    then exp46's scaling: gross 1 and zero beta, g_L + g_S = 1, g_L b_L = g_S b_S with b the weighted mean beta of
    the side; dollar-neutral if a side's beta is below BETA_MIN. a, beta float64 (N,). Returns w (N,), iL, iS,
    the dollar-neutral flag and g_S."""
    iL, iS = select_sides(a, k)
    eL = np.exp(a[iL] - a[iL].max())
    eS = np.exp(-a[iS] - (-a[iS]).max())
    wL, wS = eL / eL.sum(), eS / eS.sum()
    bL, bS = float(wL @ beta[iL]), float(wS @ beta[iS])
    neutral = bL < L.BETA_MIN or bS < L.BETA_MIN
    gL = 0.5 if neutral else bS / (bL + bS)
    w = np.zeros(len(a))
    w[iL] = gL * wL
    w[iS] = -(1.0 - gL) * wS
    return w, iL, iS, neutral, 1.0 - gL


def book_soft(a, beta, k, T):
    """A smooth version of the book (for the gradient only): membership sigmoid((a - tau_K) / (T sd)) of each side,
    tau_K the mean of the K-th and (K+1)-th score from the top (bottom), sd the day's sd of a (no gradient), times
    exp(a) (exp(-a) for the short side), normalised per side, then the beta scaling. As T -> 0 it is the book."""
    ad = a.detach()
    sd = ad.std(1, keepdim=True).clamp_min(1e-6)
    srt = ad.sort(1, descending=True).values
    tauL = 0.5 * (srt[:, k - 1] + srt[:, k])
    tauS = 0.5 * (srt[:, -k] + srt[:, -k - 1])
    eL = torch.sigmoid((a - tauL[:, None]) / (T * sd)) * torch.exp(a - ad.max(1, keepdim=True).values)
    eS = torch.sigmoid((tauS[:, None] - a) / (T * sd)) * torch.exp(-a + ad.min(1, keepdim=True).values)
    wL, wS = eL / eL.sum(1, keepdim=True), eS / eS.sum(1, keepdim=True)
    bL, bS = (wL * beta).sum(1), (wS * beta).sum(1)
    neutral = (bL < L.BETA_MIN) | (bS < L.BETA_MIN)
    gL = torch.where(neutral, torch.full_like(bL, 0.5), bS / (bL + bS))
    return gL[:, None] * wL - (1 - gL)[:, None] * wS


def book_torch(a, beta, k=K, st_T=None):
    """The same book for a batch, in torch: a, beta (B, N). The selection has no gradient; the weights carry the
    gradient of the softmax and of the beta scaling. st_T: straight-through, the value is the book and the gradient
    is the one of book_soft at temperature st_T (so that the gradient reaches the choice of the stocks).
    Returns w (B, N)."""
    if st_T is not None:
        s = book_soft(a, beta, k, st_T)
        return book_torch(a, beta, k) + (s - s.detach())
    B, N = a.shape
    ad = a.detach()
    iL = torch.sort(-ad, dim=1, stable=True).indices[:, :k]
    oa = torch.sort(ad, dim=1, stable=True).indices
    isL = torch.zeros(B, N, dtype=torch.bool).scatter(1, iL, True)
    free = ~isL.gather(1, oa)
    take = free & (free.long().cumsum(1) <= k)
    iS = oa[take].view(B, k)
    wL = torch.softmax(a.gather(1, iL), 1)
    wS = torch.softmax(-a.gather(1, iS), 1)
    bL = (wL * beta.gather(1, iL)).sum(1)
    bS = (wS * beta.gather(1, iS)).sum(1)
    neutral = (bL < L.BETA_MIN) | (bS < L.BETA_MIN)
    gL = torch.where(neutral, torch.full_like(bL, 0.5), bS / (bL + bS))
    w = torch.zeros_like(a).scatter(1, iL, gL[:, None] * wL).scatter(1, iS, -(1 - gL)[:, None] * wS)
    return w


def pos_features(idx, w, days, N, k=K):
    """The two position inputs of every stock: current weight x 2K (+-1 for an equal-weight side) and days held / 20
    (zero for the stocks not in the book). idx (B, 2K) (-1 = empty), w (B, 2K) float64, days (B, 2K)."""
    idx, w, days = np.atleast_2d(idx), np.atleast_2d(w), np.atleast_2d(days)
    B = idx.shape[0]
    out = np.zeros((B, N, 2), np.float32)
    r = np.repeat(np.arange(B), idx.shape[1])
    i = idx.ravel().astype(np.int64)
    ok = i >= 0
    out[r[ok], i[ok], 0] = (w.ravel()[ok] * (2 * k)).astype(np.float32)
    out[r[ok], i[ok], 1] = (days.ravel()[ok] / 20.0).astype(np.float32)
    return out


def state_np(inp, days, idx, w, dh, N, k=K):
    """SAC's state of several (day, book) pairs: exp46's 93 inputs per stock and the two position inputs, (B, N, 95)."""
    return np.concatenate([inp.np(np.asarray(days)), pos_features(idx, w, dh, N, k)], -1)


class EnvS:
    """exp46's book as a sequential problem, timing (b) (the action of the close of t is executed at the close of t+1
    and earns X[t+2]), with SAC's action: one score a_i in [-3, 3] per stock, executed as rounded to float16 (so the
    replay buffer stores exactly the action executed). Reward and costs as exp46's Env.step: 2 bp on the turnover
    against the drifted previous weights, borrowing fee on the short side; the first decision trades from cash.
    Slots 0..K-1 long (in the order of a), K..2K-1 short."""
    def __init__(self, inp, beta, X, Rtot, k=K):
        self.inp, self.beta, self.X, self.Rtot, self.K = inp, beta, X, Rtot, k
        self.N = beta.shape[1]

    def reset(self, t):
        k2 = 2 * self.K
        return dict(t=int(t), idx=np.full(k2, -1, np.int64), w=np.zeros(k2), days=np.zeros(k2, np.int64),
                    Hprev=np.zeros(self.N), first=True)

    def step(self, st, a16):
        t, k = st["t"], self.K
        a = np.asarray(a16, np.float16).astype(np.float64)
        w, iL, iS, neutral, gS = book_weights(a, np.asarray(self.beta[t], np.float64), k)
        D = len(self.X)
        if st["first"]:
            to = np.abs(w).sum()
        elif t + 1 <= D - 1:
            Hp = st["Hprev"]
            val = 1.0 + (self.Rtot[t + 1, 0] - self.X[t + 1, 0]) + (Hp * self.X[t + 1]).sum()
            to = np.abs(w - Hp * (1 + self.Rtot[t + 1]) / val).sum()
        else:
            to = np.nan
        g = float((w * self.X[t + 2]).sum()) if t + 2 <= D - 1 else np.nan
        r = g - L.COST_BP / 1e4 * to - L.BORROW / L.YEAR * gS
        old = {(int(i), 1 if j < k else -1): int(d) for j, (i, d) in enumerate(zip(st["idx"], st["days"])) if i >= 0}
        idx = np.r_[iL, iS].astype(np.int64)
        side = np.r_[np.ones(k, int), -np.ones(k, int)]
        days = np.array([old.get((int(i), int(s)), 0) + 1 for i, s in zip(idx, side)], np.int64)
        nst = dict(t=t + 1, idx=idx, w=w[idx].copy(), days=days, Hprev=w, first=False)
        return nst, r, dict(gross=g, turnover=to, short=gS, w=w, neutral=neutral)


# ---------------------------------------------------------------- SAC: networks
class Actor(nn.Module):
    """exp46's scorer (shared across stocks: input -> 2 layers of 64 with GELU) with two outputs per stock, the mean
    and the log standard deviation of the Gaussian before the tanh."""
    def __init__(self, f_in, hidden=SAC["hidden"]):
        super().__init__()
        self.l1, self.l2, self.out = nn.Linear(f_in, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, 2)

    def forward(self, x):
        o = self.out(F.gelu(self.l2(F.gelu(self.l1(x)))))
        return o[..., 0], o[..., 1].clamp(SAC["log_std_min"], SAC["log_std_max"])


class Critic(nn.Module):
    """Q(s, a): a network shared across stocks on [state of the stock (95), a_i / 3] (2 layers of 64, GELU),
    aggregated by the mean over all stocks and by the sum weighted by the book the action builds (signed weights),
    with the common features, then an MLP 2 x 64 -> one number."""
    def __init__(self, f_in, n_common, hidden=SAC["hidden"]):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(f_in + 1, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Sequential(nn.Linear(2 * hidden + n_common, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                  nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, xs, a, w, common):
        z = self.enc(torch.cat([xs, (a / SAC["scale"]).unsqueeze(-1)], -1))
        return self.head(torch.cat([z.mean(1), (w.unsqueeze(-1) * z).sum(1), common], -1)).squeeze(-1)


LOG2 = math.log(2.0)
HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)


def squash_sample(mu, log_std, eps=None):
    """a = 3 tanh(u), u = mu + sd * eps (reparameterised). log pi is the density of y = tanh(u) in (-1, 1)^N (the
    policy's normalised action, as in Haarnoja et al. 2018; the fixed scaling by 3 is outside): sum over the stocks of
    log N(u; mu, sd) - log(1 - tanh(u)^2), with log(1 - tanh(u)^2) = 2 (log 2 - u - softplus(-2u))."""
    if eps is None:
        eps = torch.randn_like(mu)
    u = mu + log_std.exp() * eps
    lp = (-0.5 * eps * eps - log_std - HALF_LOG_2PI).sum(-1) - (2.0 * (LOG2 - u - F.softplus(-2.0 * u))).sum(-1)
    return SAC["scale"] * torch.tanh(u), lp


# ---------------------------------------------------------------- SAC: replay buffer
class Replay:
    """Transitions without the states: day, positions (indices, weights, days held) before and after, the action
    (float16, exactly the action executed), the reward. The states are rebuilt from the cache."""
    def __init__(self, cap, N, k=K):
        k2 = 2 * k
        self.cap, self.n, self.pos = cap, 0, 0
        self.day = np.zeros(cap, np.int32)
        self.nday = np.zeros(cap, np.int32)
        self.idx = np.full((cap, k2), -1, np.int16)
        self.nidx = np.full((cap, k2), -1, np.int16)
        self.w = np.zeros((cap, k2))
        self.nw = np.zeros((cap, k2))
        self.dh = np.zeros((cap, k2), np.int16)
        self.ndh = np.zeros((cap, k2), np.int16)
        self.act = np.zeros((cap, N), np.float16)
        self.rew = np.zeros(cap, np.float32)

    def add(self, st, a16, r, nst):
        p = self.pos
        self.day[p], self.nday[p] = st["t"], nst["t"]
        self.idx[p], self.w[p], self.dh[p] = st["idx"], st["w"], st["days"]
        self.nidx[p], self.nw[p], self.ndh[p] = nst["idx"], nst["w"], nst["days"]
        self.act[p], self.rew[p] = a16, r
        self.pos = (p + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def get(self, ix):
        return dict(day=self.day[ix], nday=self.nday[ix], idx=self.idx[ix].astype(np.int64), w=self.w[ix],
                    dh=self.dh[ix].astype(np.int64), nidx=self.nidx[ix].astype(np.int64), nw=self.nw[ix],
                    ndh=self.ndh[ix].astype(np.int64), act=self.act[ix], rew=self.rew[ix])


# ---------------------------------------------------------------- SAC: trainer
class SACTrainer:
    """SAC (Haarnoja et al. 2018): two Q networks with target networks (soft update 0.005), Adam 3e-4, automatic
    temperature with target entropy -N, batches of 64 days, one update per step of the 16 environments (after the
    buffer holds 4,000 transitions), episodes of 250 days with random starts in [lo, hi - 249]; the episode is cut,
    so every transition bootstraps. init: a checkpoint (networks and temperature; new optimisers, empty buffer)."""
    def __init__(self, env, seed, init=None):
        self.env, self.rng = env, np.random.default_rng(seed)
        torch.manual_seed(seed)
        f = env.inp.f_in + 2
        nc = env.inp.common_s.shape[1]
        self.actor = Actor(f)
        self.q1, self.q2 = Critic(f, nc), Critic(f, nc)
        self.log_alpha = torch.zeros(1, requires_grad=True)
        if init is not None:
            st = torch.load(init, weights_only=True)
            self.actor.load_state_dict(st["actor"])
            self.q1.load_state_dict(st["q1"])
            self.q2.load_state_dict(st["q2"])
            with torch.no_grad():
                self.log_alpha.copy_(st["log_alpha"])
        self.q1t, self.q2t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        if init is not None:
            self.q1t.load_state_dict(st["q1t"])
            self.q2t.load_state_dict(st["q2t"])
        for p in list(self.q1t.parameters()) + list(self.q2t.parameters()):
            p.requires_grad_(False)
        self.qparams = list(self.q1.parameters()) + list(self.q2.parameters())
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=SAC["lr"])
        self.opt_q = torch.optim.Adam(self.qparams, lr=SAC["lr"])
        self.opt_al = torch.optim.Adam([self.log_alpha], lr=SAC["lr"])
        self.target_ent = -float(env.N)
        self.buf = Replay(SAC["buffer"], env.N, env.K)
        self.env_days, self.updates = 0, 0

    def act(self, sts, greedy=False):
        """Actions (float16) of several environment states, and the state array used."""
        x = state_np(self.env.inp, [s["t"] for s in sts], np.stack([s["idx"] for s in sts]),
                     np.stack([s["w"] for s in sts]), np.stack([s["days"] for s in sts]), self.env.N, self.env.K)
        with torch.no_grad():
            mu, ls = self.actor(torch.from_numpy(x))
            u = mu if greedy else mu + ls.exp() * torch.randn_like(mu)
            a = SAC["scale"] * torch.tanh(u)
        return a.numpy().astype(np.float16), x

    def batch_tensors(self, b):
        inp, N, k = self.env.inp, self.env.N, self.env.K
        xs = torch.from_numpy(state_np(inp, b["day"], b["idx"], b["w"], b["dh"], N, k))
        xs2 = torch.from_numpy(state_np(inp, b["nday"], b["nidx"], b["nw"], b["ndh"], N, k))
        be = torch.from_numpy(np.asarray(self.env.beta[b["day"]], np.float32))
        be2 = torch.from_numpy(np.asarray(self.env.beta[b["nday"]], np.float32))
        return xs, xs2, inp.common(b["day"]), inp.common(b["nday"]), be, be2

    def update(self):
        b = self.buf.get(self.rng.integers(0, self.buf.n, size=SAC["batch"]))
        xs, xs2, c, c2, be, be2 = self.batch_tensors(b)
        a = torch.from_numpy(b["act"].astype(np.float32))
        r = torch.from_numpy(b["rew"])
        k = self.env.K
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            mu2, ls2 = self.actor(xs2)
            a2, lp2 = squash_sample(mu2, ls2)
            w2 = book_torch(a2, be2, k)
            qt = torch.min(self.q1t(xs2, a2, w2, c2), self.q2t(xs2, a2, w2, c2))
            y = r + SAC["gamma"] * (qt - alpha * lp2)
        w = book_torch(a, be, k)
        lq = 0.5 * (F.mse_loss(self.q1(xs, a, w, c), y) + F.mse_loss(self.q2(xs, a, w, c), y))
        self.opt_q.zero_grad()
        lq.backward()
        self.opt_q.step()
        for p in self.qparams:
            p.requires_grad_(False)
        mu, ls = self.actor(xs)
        an, lp = squash_sample(mu, ls)
        wn = book_torch(an, be, k, st_T=SAC["st_T"])
        la = (alpha * lp - torch.min(self.q1(xs, an, wn, c), self.q2(xs, an, wn, c))).mean()
        self.opt_a.zero_grad()
        la.backward()
        self.opt_a.step()
        for p in self.qparams:
            p.requires_grad_(True)
        lal = -(self.log_alpha * (lp.detach() + self.target_ent)).mean()
        self.opt_al.zero_grad()
        lal.backward()
        self.opt_al.step()
        with torch.no_grad():
            for q, qt_ in ((self.q1, self.q1t), (self.q2, self.q2t)):
                for p, pt in zip(q.parameters(), qt_.parameters()):
                    pt.mul_(1.0 - SAC["tau"]).add_(p, alpha=SAC["tau"])
        self.updates += 1
        return float(lq), float(la), float(alpha), float(-lp.detach().mean())

    def state(self, lo, hi):
        return dict(actor=self.actor.state_dict(), q1=self.q1.state_dict(), q2=self.q2.state_dict(),
                    q1t=self.q1t.state_dict(), q2t=self.q2t.state_dict(), log_alpha=self.log_alpha.detach().clone(),
                    opt_a=self.opt_a.state_dict(), opt_q=self.opt_q.state_dict(), opt_al=self.opt_al.state_dict(),
                    env_days=self.env_days, updates=self.updates, lo=int(lo), hi=int(hi))

    def train(self, lo, hi, budget, ckpt=True, on_ckpt=None, on_block=None, fill_only=False, trace=None):
        """budget env-days (a multiple of 16 x 250); a curve point every 250 steps (4,000 env-days, the size of a PPO
        update); checkpoints every 10% of the budget (ckpt) or only at the end. fill_only: no update (checks);
        trace: a list that receives (state array used, actions, rewards, next states) of every step (checks)."""
        E, T = SAC["envs"], SAC["episode"]
        n_steps = budget // E
        rows, acc, n_ck = [], dict(rew=[], lq=[], la=[], alpha=[], ent=[]), 0
        sts = None
        for s in range(n_steps):
            if s % T == 0:
                sts = [self.env.reset(t) for t in self.rng.integers(lo, hi - T + 2, size=E)]
            a16, x = self.act(sts)
            nxt, rs = [], []
            for e, st in enumerate(sts):
                ns, r, _ = self.env.step(st, a16[e])
                self.buf.add(st, a16[e], REWARD_SCALE * r, ns)
                acc["rew"].append(REWARD_SCALE * r)
                nxt.append(ns)
                rs.append(REWARD_SCALE * r)
            if trace is not None:
                trace.append((x, a16, rs, nxt))
            sts = nxt
            self.env_days += E
            if not fill_only and self.buf.n >= SAC["warmup"]:
                for key, v in zip(("lq", "la", "alpha", "ent"), self.update()):
                    acc[key].append(v)
            if (s + 1) % T == 0:
                rows.append(dict(update=len(rows) + 1, env_days=self.env_days, sac_updates=self.updates,
                                 mean_reward=float(np.mean(acc["rew"])),
                                 **{k_: (float(np.mean(v)) if v else np.nan) for k_, v in acc.items() if k_ != "rew"}))
                acc = dict(rew=[], lq=[], la=[], alpha=[], ent=[])
                if on_block:
                    on_block(rows)
            # ten checkpoints, the j-th at the first step past j/10 of the budget (the tenth is the last step)
            if on_ckpt and ((ckpt and (s + 1) * 10 >= (n_ck + 1) * n_steps) or (not ckpt and s == n_steps - 1)):
                n_ck += 1
                on_ckpt(self, n_ck)
        return rows


def load_actor(path):
    """The actor of a SAC checkpoint and its training range (lo, hi)."""
    st = torch.load(path, weights_only=True)
    f_in = st["actor"]["l1.weight"].shape[1]
    actor = Actor(f_in)
    actor.load_state_dict(st["actor"])
    actor.eval()
    return actor, int(st["lo"]), int(st["hi"])


def greedy_actions(actor, inp, st, env):
    """The greedy (mean) action of one state, float16."""
    x = state_np(inp, [st["t"]], st["idx"][None], st["w"][None], st["days"][None], env.N, env.K)
    with torch.no_grad():
        mu, _ = actor(torch.from_numpy(x))
    return (SAC["scale"] * torch.tanh(mu)).numpy().astype(np.float16)[0]


def run_greedy_S(model_by_day, env, dec_days, keep_actions=False):
    """SAC's greedy policy (the mean action) over consecutive decision days from an empty book; model_by_day(t) gives
    (actor, inputs normalised on that model's training days). Returns the holdings H (n, N), the positions (stock,
    side, j_in, j_out, censored; a change of side is a new position) and, if asked, the actions (n, N) float16."""
    st = env.reset(dec_days[0])
    H = np.zeros((len(dec_days), env.N))
    A = np.zeros((len(dec_days), env.N), np.float16) if keep_actions else None
    entry, pos = {}, []
    for j, t in enumerate(dec_days):
        assert st["t"] == t
        actor, inp = model_by_day(t)
        env.inp = inp
        a16 = greedy_actions(actor, inp, st, env)
        if keep_actions:
            A[j] = a16
        before = {(int(i), 1 if q < env.K else -1) for q, i in enumerate(st["idx"]) if i >= 0}
        st, _, info = env.step(st, a16)
        H[j] = info["w"]
        after = {(int(i), 1 if q < env.K else -1) for q, i in enumerate(st["idx"])}
        for key in before - after:
            pos.append((key[0], key[1], entry.pop(key), j, False))
        for key in after - before:
            entry[key] = j
    for (i, sd), j0 in entry.items():
        pos.append((i, sd, j0, len(dec_days), True))
    return H, pos, A


# ---------------------------------------------------------------- arrays and workers
SMOKE = os.environ.get("EXP49_SMOKE") == "1"          # smoke test of the code only: never set in the run reported


def paths46(name):
    """exp46's cached arrays of a data set ('real' or 'sim'), keys as exp46's prepare() returns them. In the smoke
    test the simulated arrays stand in for the real ones (no real return is computed)."""
    if SMOKE and name == "real":
        name = "sim"
    keys = ["inputs", "common", "beta", "sig", "c20", "X", "Rtot", "eps", "nbidx", "own"]
    p = {k: str(CACHE46 / f"{name}_{k}.npy") for k in keys}
    for H in L.HORIZONS:
        p[f"C{H}"] = str(CACHE46 / f"{name}_fwd{H}.npy")
    return p


def load_arrays(paths, keys=None):
    return {k: np.load(p, mmap_mode="r") for k, p in paths.items() if keys is None or k in keys}


_W = {}


def init_worker(paths):
    """Each worker: exp46's torch settings (REPL_THREADS threads, deterministic algorithms), arrays memory-mapped."""
    NN.torch_setup(cfg.REPL_THREADS)
    _W.clear()
    for k, p in (paths or {}).items():
        _W[k] = np.load(p, mmap_mode="r")


def wlog(s):
    """A progress line from a worker, appended to exp49's log."""
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(s + "\n")


def job_A(a):
    """One arm-A fit as exp46's run46.job_A (same seed stream, so the same model), progress to exp49's log:
    training decisions T0 .. cut - H - 2, stop at epoch `stop` of the `epochs` schedule, scores of lo .. hi."""
    t = time.perf_counter()
    train_days = np.arange(L.T0, a["cut"] - (a["H"] + 2) + 1)
    inp = NN.Inputs(_W["inputs"], L.common_std(_W["common"], train_days), L.input_mask(a["variant"]))
    seed = L.seed_of("A", a["tag"], a["variant"], a["H"], a["seed"], a["cut"])
    model, hist = NN.train_A(inp, _W["beta"], _W[f"C{a['H']}"], a["H"], train_days, seed, a["epochs"],
                             stop=a.get("stop"))
    # scored in pieces starting at the days in `split` (exp46 scored every year on its own, in chunks of 100 days)
    days = np.arange(a["lo"], a["hi"] + 1)
    parts = np.split(days, [d - a["lo"] for d in a.get("split", ()) if a["lo"] < d <= a["hi"]])
    sc = np.concatenate([NN.predict(model, inp, p) for p in parts]).astype(np.float32)
    secs = time.perf_counter() - t
    wlog(f"  A {a['tag']} H={a['H']} seed {a['seed'] + 1} cut {a['cut']}: {len(train_days)} days, {len(hist)} epochs, "
         f"loss {hist[0]:+.2f} -> {hist[-1]:+.2f}, {secs / 60:.1f} min")
    return dict(a, scores=sc, hist=hist, secs=secs, n_train=len(train_days))


def job_ppo(a):
    """P: exp46's PPO (nets46.PPOTrainer, same environment, action, reward and hyperparameters) on the decision days
    lo .. hi for `budget` env-days, from a checkpoint's networks (new Adam, as exp46's fine-tuning chain) or new ones;
    checkpoints (networks and Adam state) every 10% of the budget (ckpt) or only at the end, in exp49's cache."""
    t = time.perf_counter()
    days = np.arange(a["lo"], a["hi"] + 1)
    inp = NN.Inputs(_W["inputs"], L.common_std(_W["common"], days), L.input_mask())
    env = NN.Env(inp, _W["beta"], _W["X"], _W["Rtot"], _W["sig"])
    tr = NN.PPOTrainer(env, seed49("P", a["tag"], a["seed"]))
    if a.get("init"):
        st = torch.load(a["init"], weights_only=True)
        tr.pol.load_state_dict(st["pol"])
        tr.val.load_state_dict(st["val"])
    n_up = a["budget"] // STEP
    every = max(1, n_up // 10)
    rows, ckpts = [], []
    for u in range(n_up):
        buf, v_end = tr.rollout(a["lo"], a["hi"])
        st_, mr = tr.update(buf, v_end)
        rows.append(dict(agent="P", tag=a["tag"], seed=a["seed"] + 1, update=u + 1, env_days=tr.env_days,
                         mean_reward=mr, pg=st_[0], value_loss=st_[1], entropy=st_[2], ratio_dev=st_[3]))
        if a.get("save", True) and ((a["ckpt"] and (u + 1) % every == 0 and len(ckpts) < 10) or u == n_up - 1):
            p = CACHE / f"P_{a['tag']}_seed{a['seed'] + 1}_ck{len(ckpts) + 1:02d}.pt"
            torch.save(dict(pol=tr.pol.state_dict(), val=tr.val.state_dict(), opt=tr.opt.state_dict(),
                            env_days=tr.env_days, lo=a["lo"], hi=a["hi"]), p)
            ckpts.append(str(p))
        if (u + 1) % max(1, n_up // 20) == 0:
            wlog(f"  P {a['tag']} seed {a['seed'] + 1}: update {u + 1}/{n_up}, mean reward (x100) "
                 f"{np.mean([r['mean_reward'] for r in rows[-max(1, n_up // 20):]]):+.4f}, entropy {st_[2]:.1f}, "
                 f"{(time.perf_counter() - t) / 60:.0f} min")
    return dict(a, rows=rows, ckpts=ckpts, secs=time.perf_counter() - t)


def job_sac(a):
    """S: SAC on the decision days lo .. hi for `budget` env-days, from a checkpoint (networks and temperature) or new
    networks; checkpoints every 10% (ckpt) or only at the end, in exp49's cache."""
    t = time.perf_counter()
    days = np.arange(a["lo"], a["hi"] + 1)
    inp = NN.Inputs(_W["inputs"], L.common_std(_W["common"], days), L.input_mask())
    env = EnvS(inp, _W["beta"], _W["X"], _W["Rtot"])
    tr = SACTrainer(env, seed49("S", a["tag"], a["seed"]), init=a.get("init"))
    ckpts = []
    n_blocks = a["budget"] // (SAC["envs"] * SAC["episode"])

    def on_ckpt(tr_, n):
        if not a.get("save", True):
            return
        p = CACHE / f"S_{a['tag']}_seed{a['seed'] + 1}_ck{n:02d}.pt"
        torch.save(tr_.state(a["lo"], a["hi"]), p)
        ckpts.append(str(p))

    def on_block(rows):
        m = max(1, n_blocks // 20)
        if len(rows) % m == 0:
            last = rows[-m:]
            wlog(f"  S {a['tag']} seed {a['seed'] + 1}: block {len(rows)}/{n_blocks}, mean reward (x100) "
                 f"{np.mean([r['mean_reward'] for r in last]):+.4f}, alpha {last[-1]['alpha']:.3g}, entropy "
                 f"{last[-1]['ent']:.1f}, critic loss {last[-1]['lq']:.3f}, {(time.perf_counter() - t) / 60:.0f} min")

    rows = tr.train(a["lo"], a["hi"], a["budget"], ckpt=a["ckpt"], on_ckpt=on_ckpt, on_block=on_block)
    rows = [dict(agent="S", tag=a["tag"], seed=a["seed"] + 1, **r) for r in rows]
    return dict(a, rows=rows, ckpts=ckpts, secs=time.perf_counter() - t)


def job_ppo_timing(a):
    """Seconds of n PPO updates (rollout + update) on lo .. hi, from exp46's simulated checkpoint if given."""
    days = np.arange(a["lo"], a["hi"] + 1)
    inp = NN.Inputs(_W["inputs"], L.common_std(_W["common"], days), L.input_mask())
    env = NN.Env(inp, _W["beta"], _W["X"], _W["Rtot"], _W["sig"])
    tr = NN.PPOTrainer(env, seed49("timing_P", a["seed"]))
    if a.get("init"):
        st = torch.load(a["init"], weights_only=True)
        tr.pol.load_state_dict(st["pol"])
        tr.val.load_state_dict(st["val"])
    t = time.perf_counter()
    for _ in range(a["n"]):
        buf, v_end = tr.rollout(a["lo"], a["hi"])
        tr.update(buf, v_end)
    return dict(a, secs=time.perf_counter() - t, env_days=tr.env_days)


def job_sac_timing(a):
    """Seconds of SAC: 250 steps to fill the buffer to the warm-up, then n steps with one update each."""
    days = np.arange(a["lo"], a["hi"] + 1)
    inp = NN.Inputs(_W["inputs"], L.common_std(_W["common"], days), L.input_mask())
    env = EnvS(inp, _W["beta"], _W["X"], _W["Rtot"])
    tr = SACTrainer(env, seed49("timing_S", a["seed"]))
    E, T = SAC["envs"], SAC["episode"]
    t = time.perf_counter()
    tr.train(a["lo"], a["hi"], E * T, ckpt=False, fill_only=True)
    t_fill = time.perf_counter() - t
    assert tr.buf.n >= SAC["warmup"]
    t = time.perf_counter()
    tr.train(a["lo"], a["hi"], E * a["n"], ckpt=False)
    return dict(a, secs=time.perf_counter() - t, fill_secs=t_fill, steps=a["n"], updates=tr.updates,
                env_days=E * a["n"])


LIMIT = {}                                            # phase -> seconds (twice the step-0 estimate)


def _dispatch(a):
    return {"A": job_A, "ppo": job_ppo, "sac": job_sac, "ppo_timing": job_ppo_timing,
            "sac_timing": job_sac_timing}[a["kind"]](a)


def run_pool(paths, jobs, log, phase=None, workers=None):
    """The jobs on REPL_WORKERS spawned processes (results in any order). Stop rule on the times: past twice the
    phase's step-0 estimate the workers are terminated and the run stops, to ask Fede."""
    ctx = mp.get_context("spawn")
    out = []
    t0 = time.perf_counter()
    limit = LIMIT.get(phase)
    if limit:
        log(f"  phase {phase}: {len(jobs)} jobs, stop if it runs past {limit / 3600:.2f} h (twice the estimate)")
    with ctx.Pool(workers or cfg.REPL_WORKERS, initializer=init_worker, initargs=(paths,)) as pool:
        it = pool.imap_unordered(_dispatch, jobs, chunksize=1)
        while len(out) < len(jobs):
            try:
                r = it.next(timeout=60)
            except mp.TimeoutError:
                if limit and time.perf_counter() - t0 > limit:
                    pool.terminate()
                    log(f"STOP: phase {phase} past twice its estimate ({(time.perf_counter() - t0) / 3600:.2f} h); "
                        f"{len(out)} of {len(jobs)} jobs done")
                    raise SystemExit(f"phase {phase} past twice its estimate: stop and ask")
                continue
            out.append(r)
            log(f"  phase {phase}: {len(out)}/{len(jobs)} jobs done, {(time.perf_counter() - t0) / 60:.0f} min")
    return out
