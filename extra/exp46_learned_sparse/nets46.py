"""exp46 (extra, post-thesis): the networks. Arm A (a shared GraphSAGE-mean + MLP
scorer trained by gradient on the net return of a soft top-K basket) and arm B
(PPO: the same scorer as the trunk of a policy that keeps or sells the stocks
in the book and fills the free places by Plackett-Luce sampling).

Torch settings as exp33/exp34: REPL_THREADS threads per process, deterministic
algorithms, fixed seeds; worker processes (spawn) read the arrays from .npy
memmaps.
"""
import sys
sys.dont_write_bytecode = True

import math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import lib46 as L

HIDDEN = 64
TAU_PL = 1.0              # Plackett-Luce logits s / tau
REWARD_SCALE = 100.0
PPO = dict(gamma=0.99, lam=0.95, clip=0.2, ent=0.01, lr=3e-4, epochs=4, envs=16, episode=250,
           minibatch=250, vf_coef=0.5, max_grad=0.5)
A_LR, A_BATCH = 1e-3, 125
T_START, T_END = 1.0, 0.05


def torch_setup(threads=None):
    """exp33's settings: fixed threads, deterministic algorithms."""
    torch.set_num_threads(threads or L.cfg.REPL_THREADS)
    torch.use_deterministic_algorithms(True)


# ---------------------------------------------------------------- networks
class ScoreNet(nn.Module):
    """Shared across stocks: input [own features, neighbours' mean, common] -> 2 layers of 64 (GELU) -> score."""
    def __init__(self, f_in, hidden=HIDDEN):
        super().__init__()
        self.l1, self.l2, self.out = nn.Linear(f_in, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, 1)

    def trunk(self, x):
        return F.gelu(self.l2(F.gelu(self.l1(x))))

    def forward(self, x):
        return self.out(self.trunk(x)).squeeze(-1)


class Policy(nn.Module):
    """Arm B: the scorer (trunk + score) and a keep head on [trunk output, block 6] for the stocks in the book."""
    def __init__(self, f_in, hidden=HIDDEN):
        super().__init__()
        self.net = ScoreNet(f_in, hidden)
        self.keep = nn.Sequential(nn.Linear(hidden + 4, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def scores(self, x):
        h = self.net.trunk(x)
        return h, self.net.out(h).squeeze(-1)

    def keep_logits(self, h, slot_idx, b6):
        """h (B, N, hid), slot_idx (B, 2K) (>= 0), b6 (B, 2K, 4) -> (B, 2K)."""
        hs = torch.gather(h, 1, slot_idx.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        return self.keep(torch.cat([hs, b6], -1)).squeeze(-1)


class ValueNet(nn.Module):
    """Arm B: value of the state from the stocks in the book (an encoder of [inputs, block 6], mean-pooled per
    side), the common features and the number of names on each side."""
    def __init__(self, f_in, n_common, hidden=HIDDEN):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(f_in + 4, hidden), nn.GELU())
        self.head = nn.Sequential(nn.Linear(2 * hidden + n_common + 2, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, xs, b6, side, valid, common):
        z = self.enc(torch.cat([xs, b6], -1))
        mL = (valid & (side > 0)).float().unsqueeze(-1)
        mS = (valid & (side < 0)).float().unsqueeze(-1)
        pL = (z * mL).sum(1) / mL.sum(1).clamp_min(1)
        pS = (z * mS).sum(1) / mS.sum(1).clamp_min(1)
        n = torch.cat([mL.sum(1), mS.sum(1)], -1) / L.K_MAIN
        return self.head(torch.cat([pL, pS, common, n], -1)).squeeze(-1)


# ---------------------------------------------------------------- inputs
class Inputs:
    """Model inputs of a set of days: the stored (D, N, 87) memmap plus the common features standardised on the
    training days, with a column mask (ablations)."""
    def __init__(self, store, common_s, mask):
        self.store, self.common_s, self.mask = store, common_s, np.asarray(mask, bool)
        self.f_in = int(self.mask.sum())

    def np(self, days):
        days = np.asarray(days)
        a = np.asarray(self.store[days], dtype=np.float32)
        c = np.broadcast_to(self.common_s[days][:, None, :], a.shape[:2] + (self.common_s.shape[1],))
        return np.ascontiguousarray(np.concatenate([a, c], -1)[..., self.mask])

    def __call__(self, days):
        return torch.from_numpy(self.np(days))

    def common(self, days):
        return torch.from_numpy(np.ascontiguousarray(self.common_s[np.asarray(days)]))


def predict(model, inp, days, chunk=100):
    """Scores (len(days), N) of a ScoreNet, float64."""
    out = []
    model.eval()
    with torch.no_grad():
        for a in range(0, len(days), chunk):
            out.append(model(inp(days[a:a + chunk])).double().numpy())
    return np.concatenate(out)


def zmean(score_list):
    """The book's score of several seeds: the mean of the scores standardised across stocks day by day."""
    z = [(s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True) for s in score_list]
    return np.mean(z, axis=0)


# ---------------------------------------------------------------- arm A
def soft_book(s, beta, K, T):
    """Soft top-K weights: long side proportional to sigmoid((s - tau_K) / (T sd)), tau_K the mean of the K-th
    and (K+1)-th highest score (no gradient), sd the day's sd of the scores (no gradient); short side the same
    with -s; sides scaled to gross 1 and zero beta (dollar-neutral if a side's beta < 0.2). Returns w, g_S."""
    sd = s.detach().std(1, keepdim=True).clamp_min(1e-12)
    srt = s.detach().sort(1, descending=True).values
    tauL = 0.5 * (srt[:, K - 1] + srt[:, K])
    tauS = 0.5 * (srt[:, -K] + srt[:, -K - 1])
    aL = torch.sigmoid((s - tauL[:, None]) / (T * sd))
    aS = torch.sigmoid((tauS[:, None] - s) / (T * sd))
    wL = aL / aL.sum(1, keepdim=True)
    wS = aS / aS.sum(1, keepdim=True)
    bL, bS = (wL * beta).sum(1), (wS * beta).sum(1)
    neutral = (bL < L.BETA_MIN) | (bS < L.BETA_MIN)
    gL = torch.where(neutral, torch.full_like(bL, 0.5), bS / (bL + bS))
    gS = 1 - gL
    return gL[:, None] * wL - gS[:, None] * wS, gS


def basket_return(w, gS, C, H):
    """R_t(H): buy-and-hold excess return of the basket from the close of t+1 to the close of t+1+H, minus 2 bp
    in and 2 bp out on the gross (1), minus the borrowing fee for H days on the short side."""
    return (w * C).sum(1) - 2 * L.COST_BP / 1e4 - L.BORROW * H / L.YEAR * gS


def train_A(inp, beta, C, H, train_days, seed, epochs, K=L.K_MAIN, log=None, stop=None, save_at=(), snaps=None):
    """Arm A: Adam, batches of ~125 training days drawn at random each epoch, loss minus the annualised Sharpe
    ratio of R_t(H) over the days of the batch, temperature from 1 to 0.05 (geometric over `epochs`, the length
    of the schedule). Training stops after epoch `stop` (default: epochs), with the same schedule; the weights
    after each epoch in save_at go into the dict snaps. Returns the model (at `stop`) and the in-sample loss of
    every epoch run."""
    stop = epochs if stop is None else int(stop)
    assert 1 <= stop <= epochs and all(1 <= e <= stop for e in save_at) and (not save_at or snaps is not None)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ScoreNet(inp.f_in)
    opt = torch.optim.Adam(model.parameters(), lr=A_LR)
    nb = max(1, int(round(len(train_days) / A_BATCH)))
    Bt = torch.from_numpy(np.ascontiguousarray(beta, dtype=np.float32)) if not torch.is_tensor(beta) else beta
    hist = []
    model.train()
    for ep in range(stop):
        T = T_START * (T_END / T_START) ** (ep / max(epochs - 1, 1))
        tot = 0.0
        for days in np.array_split(rng.permutation(train_days), nb):
            days = np.sort(days)
            s = model(inp(days))
            w, gS = soft_book(s, torch.from_numpy(np.asarray(beta[days], np.float32)), K, T)
            r = basket_return(w, gS, torch.from_numpy(np.asarray(C[days], np.float32)), H)
            loss = -r.mean() / r.std() * math.sqrt(L.YEAR)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        hist.append(tot / nb)
        if log and (ep + 1) % max(1, epochs // 5) == 0:
            log(f"    A H={H} seed {seed % 1000}: epoch {ep + 1}/{epochs}, T {T:.3f}, loss {hist[-1]:+.3f}")
        if ep + 1 in save_at:
            snaps[ep + 1] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.eval()
    return model, hist


# ---------------------------------------------------------------- Plackett-Luce
def pl_logp(logits, cand, picks):
    """Log-probability and step entropies of ordered picks without replacement (Plackett-Luce).
    logits (B, N), cand (B, N) bool, picks (B, P) long (-1 = no pick). Returns logp (B,), entropy (B,)."""
    mask = cand.clone()
    lp = torch.zeros(logits.shape[0], dtype=logits.dtype)
    ent = torch.zeros_like(lp)
    ninf = torch.finfo(logits.dtype).min
    for j in range(picks.shape[1]):
        p = picks[:, j]
        v = p >= 0
        if not bool(v.any()):
            break
        lm = logits.masked_fill(~mask, ninf)
        lsm = lm - torch.logsumexp(lm, 1, keepdim=True)
        pc = p.clamp_min(0).unsqueeze(1)
        lp = lp + torch.where(v, lsm.gather(1, pc).squeeze(1), torch.zeros_like(lp))
        e = -(lsm.exp() * torch.where(mask, lsm, torch.zeros_like(lsm))).sum(1)
        ent = ent + torch.where(v, e, torch.zeros_like(ent))
        mask = mask & ~(F.one_hot(pc.squeeze(1), logits.shape[1]).bool() & v.unsqueeze(1))
    return lp, ent


def bern_logp(logit, act, valid):
    """Sum over the valid slots of the Bernoulli log-probabilities of the keep decisions, and their entropy."""
    lp = torch.where(act, F.logsigmoid(logit), F.logsigmoid(-logit))
    p = torch.sigmoid(logit)
    ent = -(p * F.logsigmoid(logit) + (1 - p) * F.logsigmoid(-logit))
    v = valid.to(logit.dtype)
    return (lp * v).sum(1), (ent * v).sum(1)


def action_logp(pol, h, s, slot_idx, slot_valid, b6, keep, picksL, picksS):
    """log pi(a|s) of a whole action and its entropy (Bernoulli exact, Plackett-Luce as the sum of the
    entropies of the successive softmax steps)."""
    kl = pol.keep_logits(h, slot_idx.clamp_min(0), b6)
    lb, eb = bern_logp(kl, keep, slot_valid)
    N = s.shape[1]
    # one-hot sums, not scatter: the empty slots (index clamped to 0) must not overwrite a stock 0 in the book
    held = (F.one_hot(slot_idx.clamp_min(0), N).bool() & slot_valid.unsqueeze(-1)).any(1)
    cand = ~held
    lpL, eL = pl_logp(s / TAU_PL, cand, picksL)
    pickedL = (F.one_hot(picksL.clamp_min(0), N).bool() & (picksL >= 0).unsqueeze(-1)).any(1)
    lpS, eS = pl_logp(-s / TAU_PL, cand & ~pickedL, picksS)
    return lb + lpL + lpS, eb + eL + eS


# ---------------------------------------------------------------- arm B environment
class Env:
    """The book as a sequential decision problem, timing (b): the action of the close of t is executed at the
    close of t+1 and earns X[t+2]. Slots 0..K-1 long, K..2K-1 short."""
    def __init__(self, inp, beta, X, Rtot, sig, K=L.K_MAIN):
        self.inp, self.beta, self.X, self.Rtot, self.sig, self.K = inp, beta, X, Rtot, sig, K
        self.N = beta.shape[1]

    def reset(self, t):
        K = self.K
        st = dict(t=int(t), slot=np.full(2 * K, -1, np.int64), days=np.zeros(2 * K), cum=np.zeros(2 * K),
                  Hprev=np.zeros(self.N), first=True)
        return st

    def block6(self, st, s):
        """[side, days held / 20, side x return since entry / residual volatility, rank on the side / N]."""
        K, N = self.K, self.N
        b = np.zeros((2 * K, 4), np.float32)
        side = np.r_[np.ones(K), -np.ones(K)]
        valid = st["slot"] >= 0
        if valid.any():
            od = np.argsort(-s, kind="stable")
            oa = np.argsort(s, kind="stable")
            rd = np.empty(N, np.int64)
            rd[od] = np.arange(N)
            ra = np.empty(N, np.int64)
            ra[oa] = np.arange(N)
            for k in np.flatnonzero(valid):
                i = st["slot"][k]
                r = rd[i] if side[k] > 0 else ra[i]
                b[k] = (side[k], st["days"][k] / 20.0, side[k] * st["cum"][k] / self.sig[st["t"], i], r / N)
        return b, valid

    def step(self, st, keep, pL, pS):
        """Apply the action (keep flags of the slots, long and short picks); returns the reward and advances."""
        K, t = self.K, st["t"]
        slot = st["slot"].copy()
        days, cum = st["days"].copy(), st["cum"].copy()
        valid = slot >= 0
        new = np.zeros(2 * K, bool)
        for k in range(2 * K):
            if valid[k] and not keep[k]:
                slot[k] = -1
        free = [k for k in range(K) if slot[k] < 0]
        for k, i in zip(free, [p for p in pL if p >= 0]):
            slot[k], new[k] = i, True
        free = [k for k in range(K, 2 * K) if slot[k] < 0]
        for k, i in zip(free, [p for p in pS if p >= 0]):
            slot[k], new[k] = i, True
        assert (slot >= 0).all() and len(set(slot)) == 2 * K
        Lg, Sh = list(slot[:K]), list(slot[K:])
        w, _, gS = L.side_weights(Lg, Sh, self.beta[t], K)
        D = len(self.X)
        # executed at the close of t+1: the previous holdings (executed at the close of t) grew over day t+1
        if st["first"]:
            to = np.abs(w).sum()
        elif t + 1 <= D - 1:
            Hp = st["Hprev"]
            val = 1.0 + (self.Rtot[t + 1, 0] - self.X[t + 1, 0]) + (Hp * self.X[t + 1]).sum()
            to = np.abs(w - Hp * (1 + self.Rtot[t + 1]) / val).sum()
        else:
            to = np.nan
        # the reward day t+2 may be outside the panel for the last decisions (weights only)
        g = float((w * self.X[t + 2]).sum()) if t + 2 <= D - 1 else np.nan
        r = g - L.COST_BP / 1e4 * to - L.BORROW / L.YEAR * gS
        # the next decision (close of t+1): the kept names have earned day t+1 since their entry; the new ones
        # are executed at that close
        Xi = self.X[t + 1, slot] if t + 1 <= D - 1 else np.zeros(2 * K)
        cum = np.where(new, 0.0, cum + Xi)
        days = np.where(new, 1.0, days + 1.0)
        nst = dict(t=t + 1, slot=slot, days=days, cum=cum, Hprev=w, first=False)
        return nst, r, dict(gross=g, turnover=to, short=gS, w=w)


def gumbel_topk(logits, cand, k, rng):
    """k ordered picks without replacement from the candidates, Plackett-Luce, by the Gumbel-top-k trick."""
    if k <= 0:
        return np.full(0, -1, np.int64)
    g = logits + rng.gumbel(size=logits.shape)
    g = np.where(cand, g, -np.inf)
    return np.argsort(-g, kind="stable")[:k].astype(np.int64)


def act(pol, val, env, sts, inp_days, rng, greedy=False):
    """One batched decision for several environment states: trunk on all stocks, keep decisions, picks.
    Returns per state the action, its log-probability, the value and the stored observation."""
    K, N = env.K, env.N
    with torch.no_grad():
        x = env.inp(inp_days)
        h, s = pol.scores(x)
        sn = s.numpy().astype(np.float64)
        b6s, valids = zip(*[env.block6(st, sn[e]) for e, st in enumerate(sts)])
        b6 = torch.from_numpy(np.stack(b6s))
        valid = torch.from_numpy(np.stack(valids))
        slot = torch.from_numpy(np.stack([st["slot"] for st in sts]))
        kl = pol.keep_logits(h, slot.clamp_min(0), b6).numpy().astype(np.float64)
        xs = torch.gather(x, 1, slot.clamp_min(0).unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        side = torch.from_numpy(np.r_[np.ones(K), -np.ones(K)].astype(np.float32)).expand(len(sts), -1)
        v = val(xs, b6, side, valid, env.inp.common(inp_days)).numpy().astype(np.float64)
    out = []
    for e, st in enumerate(sts):
        vk = valids[e]
        p = 1 / (1 + np.exp(-kl[e]))
        keep = (p > 0.5) if greedy else (rng.random(2 * K) < p)
        keep = keep & vk
        nL = K - int(keep[:K].sum())
        nS = K - int(keep[K:].sum())
        cand = np.ones(N, bool)
        cand[st["slot"][vk]] = False
        if greedy:
            pL = np.argsort(-np.where(cand, sn[e], -np.inf), kind="stable")[:nL]
            c2 = cand.copy()
            c2[pL] = False
            pS = np.argsort(np.where(c2, sn[e], np.inf), kind="stable")[:nS]
        else:
            pL = gumbel_topk(sn[e] / TAU_PL, cand, nL, rng)
            c2 = cand.copy()
            c2[pL] = False
            pS = gumbel_topk(-sn[e] / TAU_PL, c2, nS, rng)
        padL = np.full(K, -1, np.int64)
        padL[:len(pL)] = pL
        padS = np.full(K, -1, np.int64)
        padS[:len(pS)] = pS
        out.append(dict(keep=keep, pL=padL, pS=padS, b6=b6s[e], valid=vk, slot=st["slot"].copy(), value=v[e]))
    if not greedy:
        with torch.no_grad():
            lp, _ = action_logp(pol, h, s, slot, valid, b6,
                                torch.from_numpy(np.stack([o["keep"] for o in out])),
                                torch.from_numpy(np.stack([o["pL"] for o in out])),
                                torch.from_numpy(np.stack([o["pS"] for o in out])))
        for e, o in enumerate(out):
            o["logp"] = float(lp[e])
    return out


class PPOTrainer:
    """PPO with GAE on 16 parallel episodes of 250 days with random starts in [lo, hi - 249] (hi: the last
    decision day whose reward day t+2 is inside the training data)."""
    def __init__(self, env, seed, pol=None, val=None):
        self.env, self.rng = env, np.random.default_rng(seed)
        torch.manual_seed(seed)
        f_in = env.inp.f_in
        self.pol = pol or Policy(f_in)
        self.val = val or ValueNet(f_in, env.inp.common_s.shape[1])
        self.opt = torch.optim.Adam(list(self.pol.parameters()) + list(self.val.parameters()), lr=PPO["lr"])
        self.env_days = 0

    def rollout(self, lo, hi):
        E, T = PPO["envs"], PPO["episode"]
        starts = self.rng.integers(lo, hi - T + 2, size=E)
        sts = [self.env.reset(t) for t in starts]
        buf = []
        for k in range(T):
            days = [st["t"] for st in sts]
            acts = act(self.pol, self.val, self.env, sts, days, self.rng)
            rews, nxt = [], []
            for st, a in zip(sts, acts):
                ns, r, _ = self.env.step(st, a["keep"], a["pL"], a["pS"])
                rews.append(REWARD_SCALE * r)
                nxt.append(ns)
            buf.append(dict(day=np.array(days), acts=acts, rew=np.array(rews)))
            sts = nxt
        # bootstrap value of the state after the last action (the episode is cut, not ended)
        last = act(self.pol, self.val, self.env, sts, [st["t"] for st in sts], self.rng, greedy=True)
        v_end = np.array([a["value"] for a in last])
        self.env_days += E * T
        return buf, v_end

    def gae(self, buf, v_end):
        T = len(buf)
        V = np.stack([[a["value"] for a in b["acts"]] for b in buf])     # (T, E)
        Rw = np.stack([b["rew"] for b in buf])
        adv = np.zeros_like(V)
        last = np.zeros(V.shape[1])
        for t in reversed(range(T)):
            nv = v_end if t == T - 1 else V[t + 1]
            delta = Rw[t] + PPO["gamma"] * nv - V[t]
            last = delta + PPO["gamma"] * PPO["lam"] * last
            adv[t] = last
        return adv, adv + V

    def update(self, buf, v_end):
        adv, ret = self.gae(buf, v_end)
        flat = [(b["day"][e], b["acts"][e], adv[t, e], ret[t, e]) for t, b in enumerate(buf) for e in range(len(b["day"]))]
        n = len(flat)
        A = np.array([f[2] for f in flat])
        A = (A - A.mean()) / (A.std() + 1e-8)
        K = self.env.K
        side = torch.from_numpy(np.r_[np.ones(K), -np.ones(K)].astype(np.float32))
        stats = []
        for _ in range(PPO["epochs"]):
            perm = self.rng.permutation(n)
            for a in range(0, n, PPO["minibatch"]):
                idx = perm[a:a + PPO["minibatch"]]
                days = np.array([flat[i][0] for i in idx])
                acts = [flat[i][1] for i in idx]
                x = self.env.inp(days)
                h, s = self.pol.scores(x)
                slot = torch.from_numpy(np.stack([o["slot"] for o in acts]))
                valid = torch.from_numpy(np.stack([o["valid"] for o in acts]))
                b6 = torch.from_numpy(np.stack([o["b6"] for o in acts]))
                keep = torch.from_numpy(np.stack([o["keep"] for o in acts]))
                pL = torch.from_numpy(np.stack([o["pL"] for o in acts]))
                pS = torch.from_numpy(np.stack([o["pS"] for o in acts]))
                lp, ent = action_logp(self.pol, h, s, slot, valid, b6, keep, pL, pS)
                old = torch.tensor([o["logp"] for o in acts], dtype=lp.dtype)
                adv_b = torch.tensor(A[idx], dtype=lp.dtype)
                ratio = torch.exp(lp - old)
                pg = -torch.min(ratio * adv_b, ratio.clamp(1 - PPO["clip"], 1 + PPO["clip"]) * adv_b).mean()
                xs = torch.gather(x, 1, slot.clamp_min(0).unsqueeze(-1).expand(-1, -1, x.shape[-1]))
                v = self.val(xs, b6, side.expand(len(idx), -1), valid, self.env.inp.common(days))
                vl = ((v - torch.tensor(np.array([flat[i][3] for i in idx]), dtype=v.dtype)) ** 2).mean()
                loss = pg + PPO["vf_coef"] * vl - PPO["ent"] * ent.mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.pol.parameters()) + list(self.val.parameters()), PPO["max_grad"])
                self.opt.step()
                stats.append((float(pg), float(vl), float(ent.mean()), float((ratio - 1).abs().mean())))
        return np.mean(stats, axis=0), float(np.mean([b["rew"].mean() for b in buf]))

    def state(self):
        return dict(pol={k: v.clone() for k, v in self.pol.state_dict().items()},
                    val={k: v.clone() for k, v in self.val.state_dict().items()}, env_days=self.env_days)


def run_greedy(pol_by_day, env, dec_days):
    """The greedy policy over consecutive decision days, from an empty book: pol_by_day(t) gives the policy and
    value net to use on day t, and optionally the inputs (normalised on that model's training days), which then
    replace env.inp. Returns the holdings H (n, N) and the positions (stock, side, j_in, j_out, censored)."""
    st = env.reset(dec_days[0])
    K = env.K
    H = np.zeros((len(dec_days), env.N))
    entry, pos = {}, []
    rng = np.random.default_rng(0)
    for j, t in enumerate(dec_days):
        assert st["t"] == t
        m = pol_by_day(t)
        pol, val = m[0], m[1]
        if len(m) == 3:
            env.inp = m[2]
        a = act(pol, val, env, [st], [t], rng, greedy=True)[0]
        before = {int(i): (1 if k < K else -1) for k, i in enumerate(st["slot"]) if i >= 0}
        st, _, info = env.step(st, a["keep"], a["pL"], a["pS"])
        H[j] = info["w"]
        after = {int(i): (1 if k < K else -1) for k, i in enumerate(st["slot"]) if i >= 0}
        for i, sd in before.items():
            if i not in after:
                pos.append((i, sd, entry.pop(i), j, False))
        for i, sd in after.items():
            if i not in before:
                entry[i] = j
    for i, j0 in entry.items():
        pos.append((i, 1 if H[-1, i] > 0 else -1, j0, len(dec_days), True))
    return H, pos
