"""Support search at a fixed budget of exact evaluations, with and without a
filter on the proposed moves (exp38).

The unit of cost is one exact evaluation of the objective on one support, of
any size. A filter scores proposed moves without evaluating them: its time is
measured, never counted as evaluations. Objectives, both minimised over the
supports S of the N assets on one estimation window (T x N log prices):

    nu      Box-Tiao predictability of the subsystem of the assets in S: VAR(1)
            with drift fitted by OLS on those assets only (the local definition
            of Racz and Fogarasi 2024; the VAR of all N assets is not identified
            when N > T): nu(S) = min_x x' A G A' x / x' G x, with A and
            G = Gamma_0 of the subsystem. The weights are the minimising
            generalised eigenvector.
    spread  smallest eigenvalue of Gamma_0[S, S] (exp30's O2), weights its
            eigenvector.

Energy of the annealing: nu itself, log lambda for the spread (scale-free).

Every method is one skeleton (search):
    greedy phase  K additions; c = max(1, floor(phi B / K)) candidates are
                  evaluated at each (at the first, c random single assets).
                  Without a filter the c candidates are random; with a filter
                  m c random candidates are proposed and the c it ranks best
                  are evaluated.
    SA phase      from the start (greedy, a given support, or the better of the
                  two): initial temperature by Ben-Ameur (2004) on N_CAL
                  proposals from the start (evaluated and counted), as Racz and
                  Fogarasi (2024) do; geometric cooling to COOL_RATIO times it
                  over the evaluations left; each move proposes m random swaps
                  (one asset out, one in, Fogarasi and Levendovszky 2013), the
                  filter picks one, it is evaluated and accepted by Metropolis.

The workers of exp38's process pool also live here (worker_init, run_task), so
that a worker never imports torch: the GNN filters arrive as numpy arrays.
"""
import time
import math
import heapq
import numpy as np

import config as cfg
from src.estimation import covariance

N_CAL = 50                                   # proposals of the temperature calibration
COOL_RATIO = cfg.FINAL_SA_T1 / cfg.FINAL_SA_T0   # exp24's last over first temperature (0.002)
T_FLAT = 1e-9                                # temperature when the calibration sees no worse move
N_FEATURES = 32                              # length of a row of move_features


# ---------------------------------------------------------------- context and evaluation
class Context:
    """Matrices of one estimation window, shared by every evaluation:
    Gamma_0 (G), the demeaned lag-lag and lead-lag cross products of the VAR
    (C00, C10), the covariance and correlation of the daily returns."""

    def __init__(self, S_in, obj, node=None):
        """S_in: (T, N) log prices of the estimation window; obj: "nu" or "spread"; node: (N, 9) node
        features for the learned filters, or None."""
        S = np.asarray(S_in, float)
        self.S_in, self.obj, self.n = S, obj, S.shape[1]
        self.G = covariance(S)
        # OLS with an intercept = OLS on the variables demeaned over the regression rows
        L, F = S[:-1] - S[:-1].mean(0), S[1:] - S[1:].mean(0)
        self.C00, self.C10 = L.T @ L, F.T @ L
        # Covariance and correlation of the daily log returns, read by the move features
        self.Sr = np.cov(np.diff(S, axis=0).T)
        sd = np.sqrt(np.diag(self.Sr))
        self.Cr = self.Sr / np.outer(sd, sd)
        self.absCr = np.abs(self.Cr)
        self.Gd, self.Srd = np.diag(self.G).copy(), np.diag(self.Sr).copy()
        self.node = node                     # (N, 9) node features of the learned filters, or None
        self.stack = self._stack()           # the matrices the analytical filter projects

    def _stack(self):
        """The objective's matrices as one (q, N, N) array: G for the spread (q = 1); C00, C10, G for nu."""
        return self.G[None] if self.obj == "spread" else np.stack([self.C00, self.C10, self.G])

    def with_obj(self, obj):
        """The same window with the other objective (the matrices are shared)."""
        other = object.__new__(Context)
        other.__dict__.update(self.__dict__)
        other.obj = obj
        other.stack = other._stack()
        return other


def _blocks(M, sup):
    """Blocks M[S, S] of an (N, N) matrix for every row S of sup (m, k): (m, k, k)."""
    return M[sup[:, :, None], sup[:, None, :]]


def evaluate(c, sup):
    """Objective of every row of sup (m, k), sorted asset indices: values (m,)
    (+inf where the problem is degenerate) and the unit-norm eigenvectors of the
    two smallest eigenvalues (m, k, min(k, 2))."""
    sup = np.asarray(sup, dtype=np.int64)
    # spread: smallest eigenvalue of Gamma_0[S, S]; +inf when it is not positive relative to the largest
    if c.obj == "spread":
        vals, V = np.linalg.eigh(_blocks(c.G, sup))
        f = vals[:, 0].copy()
        f[~(f > 1e-14 * np.abs(vals[:, -1]))] = np.inf
        return f, V[:, :, :2]
    k = sup.shape[1]
    C00, C10, G = _blocks(c.C00, sup), _blocks(c.C10, sup), _blocks(c.G, sup)
    ok = None
    try:
        Lc = np.linalg.cholesky(G)
        A = np.linalg.solve(C00, C10.transpose(0, 2, 1)).transpose(0, 2, 1)
    except np.linalg.LinAlgError:
        # Some block singular: those rows get the identity (so the batch runs) and +inf
        e1, e0 = np.linalg.eigvalsh(G), np.linalg.eigvalsh(C00)
        ok = (e1[:, 0] > 1e-12 * np.abs(e1[:, -1])) & (e0[:, 0] > 1e-12 * np.abs(e0[:, -1]))
        eye = np.eye(k)
        G, C00 = np.where(ok[:, None, None], G, eye), np.where(ok[:, None, None], C00, eye)
        C10 = np.where(ok[:, None, None], C10, 0.0)
        Lc = np.linalg.cholesky(G)
        A = np.linalg.solve(C00, C10.transpose(0, 2, 1)).transpose(0, 2, 1)
    # A = C10 C00^-1 (OLS with drift); M = A G A'; with G = L L', M x = nu G x is (L^-1 M L^-T) y = nu y
    M = A @ G @ A.transpose(0, 2, 1)
    Li = np.linalg.inv(Lc)
    vals, Y = np.linalg.eigh(Li @ M @ Li.transpose(0, 2, 1))
    X = Li.transpose(0, 2, 1) @ Y[:, :, :2]
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    f = vals[:, 0].copy()
    if ok is not None:
        f[~ok] = np.inf
    return f, X


def energy(obj, f):
    """SA energy: nu, or log lambda for the spread."""
    if obj == "nu":
        return f
    # One value (a move of the annealing): scalar math, faster than numpy; +inf for a non-positive or infinite f
    if len(f) == 1:
        x = float(f[0])
        return np.array([math.log(x) if (x > 0 and math.isfinite(x)) else math.inf])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(f) & (f > 0), np.log(np.where(f > 0, f, 1.0)), np.inf)


def random_supports(n, K, m, rng):
    """m random K-subsets of n assets, sorted rows (repeats possible)."""
    # The K smallest of n uniform keys in each row: a uniform K-subset, distinct assets within a row
    return np.sort(np.argpartition(rng.random((m, n)), K - 1, axis=1)[:, :K], axis=1)


class TopSet:
    """The `size` best distinct supports seen (a max-heap on the value)."""

    def __init__(self, size):
        """size: how many supports are kept."""
        self.size, self.heap, self.members = size, [], set()

    def add(self, sup, f):
        """Offer the rows of sup (m, K) with their values f (m,): infinite values, supports already kept and
        values not better than the worst kept (once full) are skipped; above `size` the worst is dropped."""
        # The heap holds (-value, support): its root is the worst support kept
        for s, v in zip(sup, f):
            if not np.isfinite(v) or (len(self.heap) >= self.size and v >= -self.heap[0][0]):
                continue
            key = tuple(int(x) for x in s)
            if key in self.members:
                continue
            heapq.heappush(self.heap, (-float(v), key))
            self.members.add(key)
            if len(self.heap) > self.size:
                self.members.discard(heapq.heappop(self.heap)[1])

    def items(self):
        """(supports (n, K), values (n,)) from the best."""
        h = sorted(self.heap, key=lambda x: (-x[0], x[1]))
        return np.array([k for _, k in h], dtype=np.int64), np.array([-v for v, _ in h])


class Run:
    """The ledger of one run: evaluations used, improvements of the best K-support
    (evaluation index, value, seconds since the start)."""

    def __init__(self, c, K, budget, top=None):
        """c: the Context; K: the cardinality of the result; budget: the exact evaluations allowed; top: a
        TopSet that receives every K-support evaluated, or None."""
        self.c, self.K, self.B, self.top = c, K, budget, top
        self.n, self.best, self.best_s, self.events = 0, np.inf, None, []
        self.t0 = time.perf_counter()

    def left(self):
        """Evaluations still allowed."""
        return self.B - self.n

    def evaluate(self, sup):
        """Evaluate the rows of sup (m, k), charging m evaluations (RuntimeError beyond the budget); returns
        evaluate(c, sup). Supports of size K only update the best and the events and feed the TopSet:
        the smaller supports of the greedy phase are counted, not recorded."""
        sup = np.asarray(sup, dtype=np.int64)
        if self.n + len(sup) > self.B:
            raise RuntimeError(f"budget exceeded: {self.n} + {len(sup)} > {self.B}")
        f, W = evaluate(self.c, sup)
        if len(sup) == 1:
            # One support (the annealing): the same bookkeeping without the vector operations
            self.n += 1
            if sup.shape[1] == self.K:
                if f[0] < self.best:
                    self.best, self.best_s = float(f[0]), sup[0].copy()
                    self.events.append((self.n, self.best, time.perf_counter() - self.t0))
                if self.top is not None:
                    self.top.add(sup, f)
            return f, W
        if sup.shape[1] == self.K:
            # Improvements of the running best inside the batch, in the order of evaluation
            prev = np.minimum.accumulate(np.concatenate([[self.best], f]))[:-1]
            imp = np.flatnonzero(f < prev)
            if len(imp):
                t = time.perf_counter() - self.t0
                self.events += [(self.n + int(i) + 1, float(f[i]), t) for i in imp]
                self.best, self.best_s = float(f[imp[-1]]), sup[imp[-1]].copy()
            if self.top is not None:
                self.top.add(sup, f)
        self.n += len(sup)
        return f, W

    def result(self, **extra):
        """The run as a dict: best K-support and its value f, evaluations used, seconds, events (n, 3)
        (evaluation index, value, seconds) and the `extra` fields."""
        return dict(support=self.best_s, f=self.best, evals=self.n, seconds=time.perf_counter() - self.t0,
                    events=np.array(self.events, dtype=float).reshape(-1, 3), **extra)


class State:
    """A support during the search, with its value, energy, weights and the
    quantities the filters compute once per state."""

    def __init__(self, c, s, f, W, E=None):
        """s: the support (sorted asset indices); f: its objective; W: its eigenvectors (k, min(k, 2)) from
        evaluate; E: its energy, computed from f when None."""
        self.s, self.f, self.W = np.asarray(s, dtype=np.int64), float(f), W
        self.E = float(energy(c.obj, np.array([f]))[0]) if E is None else float(E)
        self._cache = {}

    def get(self, key, build):
        """The cached value of `key`, computed by build() at the first request."""
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def comp(self, allowed):
        """The allowed assets outside the support."""
        # Keyed by id(allowed): one search passes the same array object at every call
        return self.get(("comp", id(allowed)), lambda: np.setdiff1d(allowed, self.s, assume_unique=True))


# ---------------------------------------------------------------- analytical filter
def _proj(c, st, js, ps):
    """For each proposal (asset in js[i], position out ps[i], -1 = an addition),
    the (r + 1) x (r + 1) matrices of the objective's matrices (spread: G; nu:
    C00, C10, G) on the basis {S-without-out portfolios of the first r <= 2
    eigenvectors, the asset in}: entry [a, b] = u_a' Q u_b. Shape (q, m, r+1, r+1)."""
    s, r = st.s, min(2, st.W.shape[1])
    U = st.W[:, :r]
    Qs = c.stack
    # Per state: U' Q_SS U, Q[:, S] U and (U' Q[S, :])' for the q matrices at once
    UQU, col, row = st.get("proj", lambda: (np.einsum("ka,qkl,lb->qab", U, Qs[:, s][:, :, s], U),
                                            Qs[:, :, s] @ U, np.einsum("ka,qkn->qna", U, Qs[:, s, :])))
    swap = ps >= 0
    p = np.where(swap, ps, 0)
    o = s[p]
    Up = U[p] * swap[:, None]                               # the out asset's row of U (0 for an addition)
    q, m = len(Qs), len(js)
    out = np.empty((q, m, r + 1, r + 1))
    # U_m = U with row p set to 0: U_m' Q U_m = UQU - row_o Up' - Up col_o' + Q_oo Up Up'
    UU = Up[:, :, None] * Up[:, None, :]
    out[:, :, :r, :r] = (UQU[:, None] - row[:, o][:, :, :, None] * Up[None, :, None, :]
                         - Up[None, :, :, None] * col[:, o][:, :, None, :] + Qs[:, o, o][:, :, None, None] * UU[None])
    out[:, :, :r, r] = row[:, js] - Up[None] * Qs[:, o, js][:, :, None]     # U_m' Q[S_m, j]
    out[:, :, r, :r] = col[:, js] - Up[None] * Qs[:, js, o][:, :, None]     # Q[j, S_m] U_m
    out[:, :, r, r] = Qs[:, js, js]
    return out, Up, r


def _min_gen_eig(M, B):
    """Smallest eigenvalue of M x = lambda B x, batched; +inf where B is not PD."""
    try:
        L = np.linalg.cholesky(B)
        bad = None
    except np.linalg.LinAlgError:
        e = np.linalg.eigvalsh(B)
        bad = ~(e[:, 0] > 1e-12 * np.abs(e[:, -1]))
        B = np.where(bad[:, None, None], np.eye(B.shape[1]), B)
        L = np.linalg.cholesky(B)
    Li = np.linalg.inv(L)
    lam = np.linalg.eigvalsh(Li @ M @ Li.transpose(0, 2, 1))[:, 0]
    if bad is not None:
        lam[bad] = np.inf
    return lam


def _min_gen_eig2(M, G):
    """The same for 2 x 2 blocks, in closed form: the smaller root of det(M - lambda G) = 0."""
    a = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] * G[:, 1, 0]
    b = -(M[:, 0, 0] * G[:, 1, 1] + M[:, 1, 1] * G[:, 0, 0] - M[:, 0, 1] * G[:, 1, 0] - M[:, 1, 0] * G[:, 0, 1])
    cc = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        lam = (-b - np.sqrt(np.maximum(b * b - 4 * a * cc, 0.0))) / (2 * a)
    return np.where(a > 0, lam, np.inf)


def estimates(c, st, js, ps, ds=(2, 3)):
    """The analytical filter: estimated energy of each proposal from the optimum
    in the d-dimensional subspace spanned by the portfolios of the d - 1 smallest
    eigenvectors of the current support (without the asset out, for a swap) and
    the asset in, for each d in ds. spread: Rayleigh-Ritz on Gamma_0 (an upper
    bound of the true lambda); nu: the VAR(1) with drift of the d series (a
    VAR(1) of two variables for d = 2). d = 3 falls back to d = 2 on a support
    of one asset. Returns {d: estimates}."""
    P, Up, r = _proj(c, st, js, ps)
    two = [0, r]                                            # the first portfolio and the asset in
    out = {}
    if c.obj == "spread":
        P = P[0]
        Bd = 1.0 - Up * Up                                   # Gram of the basis (U orthonormal), diagonal part
        if 2 in ds:
            # 2 x 2 Rayleigh-Ritz: rescale the portfolio's row and column by 1 / sqrt(1 - u_p^2)
            sc = 1.0 / np.sqrt(np.maximum(Bd[:, 0], 1e-12))
            a, bb, dd = P[:, 0, 0] * sc * sc, P[:, 0, r] * sc, P[:, r, r]
            out[2] = energy("spread", (a + dd) / 2 - np.sqrt(((a - dd) / 2) ** 2 + bb * bb))
        if 3 in ds:
            if r < 2:
                out[3] = out.get(2, estimates(c, st, js, ps, (2,))[2])
            else:
                B = np.zeros_like(P)
                B[:, :r, :r] = np.eye(r)[None] - Up[:, :, None] * Up[:, None, :] + 1e-12 * np.eye(r)
                B[:, r, r] = 1.0
                out[3] = energy("spread", _min_gen_eig(P, B))
        return out
    C00, C10, G = P[0], P[1], P[2]
    # nu, d = 2: the VAR(1) of {first portfolio, asset in}, A = C10 C00^-1 with the 2 x 2 inverse written out
    if 2 in ds:
        a0, b0, d0 = C00[:, 0, 0], C00[:, 0, r], C00[:, r, r]
        det = a0 * d0 - b0 * b0
        with np.errstate(invalid="ignore", divide="ignore"):
            inv = np.stack([np.stack([d0, -b0], -1), np.stack([-b0, a0], -1)], -2) / det[:, None, None]
        C2, G2 = C10[:, two][:, :, two], G[:, two][:, :, two]
        A = C2 @ inv
        out[2] = _min_gen_eig2(A @ G2 @ A.transpose(0, 2, 1), G2)
    if 3 in ds:
        if r < 2:
            out[3] = out.get(2, estimates(c, st, js, ps, (2,))[2])
        else:
            # nu, d = 3: the VAR(1) of the three basis series; a singular C00 gets a tiny ridge
            try:
                A = np.linalg.solve(C00, C10.transpose(0, 2, 1)).transpose(0, 2, 1)
            except np.linalg.LinAlgError:
                A = np.linalg.solve(C00 + 1e-12 * np.abs(C00).max() * np.eye(3), C10.transpose(0, 2, 1)).transpose(0, 2, 1)
            out[3] = _min_gen_eig(A @ G @ A.transpose(0, 2, 1), G)
    return out


def estimate(c, st, js, ps, d):
    """estimates() for one d."""
    return estimates(c, st, js, ps, (d,))[d]


# ---------------------------------------------------------------- features of a move (learned filters)
# Columns of move_features: the 9 node features of the asset in and of the asset out (0 for an addition), then
# the 14 scalars of the move
FEATURE_NAMES = ([f"in_{i}" for i in range(9)] + [f"out_{i}" for i in range(9)]
                 + ["swap", "size", "energy", "corr_max", "corr_mean", "corr_in_out", "r2_levels",
                    "corr_spread_returns", "corr_spread_levels", "w_out", "est2", "est3", "gain2", "gain3"])


def move_features(c, st, js, ps):
    """One row per proposal (N_FEATURES columns, FEATURE_NAMES): the node
    features of the asset in and out, relational features with respect to the
    support without the asset out, the analytical estimates (d = 2, 3) and the
    current energy."""
    s, k, m = st.s, len(st.s), len(js)
    w = st.W[:, 0]
    swap = ps >= 0
    sw = swap.astype(float)
    p = np.where(swap, ps, 0)
    o = s[p]
    wp = w[p] * sw
    rows = np.arange(m)
    # |corr| of returns with the members (the asset out masked)
    Ab = c.absCr[js[:, None], s[None, :]]
    keep = np.ones_like(Ab, dtype=bool)
    keep[rows[swap], p[swap]] = False
    km = k - sw
    corr_max = np.where(keep, Ab, -np.inf).max(axis=1)
    corr_mean = (Ab * keep).sum(axis=1) / km
    # R^2 of the asset's log price on the members' (levels): g' H_m g with H_m the inverse of G on S_m
    H = st.get("H", lambda: np.linalg.inv(c.G[np.ix_(s, s)]))
    g = c.G[js[:, None], s[None, :]]
    gH = g @ H
    q = (gH * g).sum(axis=1) - sw * gH[rows, p] ** 2 / H[p, p]
    # Correlation with the current portfolio w (without the asset out): levels and daily changes
    GSw = st.get("GSw", lambda: c.G[:, s] @ w)
    SSw = st.get("SSw", lambda: c.Sr[:, s] @ w)
    aG, aS = w @ GSw[s], w @ SSw[s]
    vG = np.maximum(aG - 2 * wp * GSw[o] + wp ** 2 * c.Gd[o], 1e-300)
    vS = np.maximum(aS - 2 * wp * SSw[o] + wp ** 2 * c.Srd[o], 1e-300)
    lev = (GSw[js] - wp * c.G[js, o]) / np.sqrt(c.Gd[js] * vG)
    ret = (SSw[js] - wp * c.Sr[js, o]) / np.sqrt(c.Srd[js] * vS)
    # The analytical estimates of the energy after the move (d = 2, 3) and the implied gains E - estimate
    e = estimates(c, st, js, ps)
    e2, e3 = e[2], e[3]
    E = np.full(m, st.E)
    X = np.column_stack([c.node[js], c.node[o] * sw[:, None], sw, np.full(m, float(k)), E, corr_max, corr_mean,
                         c.Cr[js, o] * sw, q / c.Gd[js], ret, lev, np.abs(wp), e2, e3, E - e2, E - e3])
    return np.where(np.isfinite(X), X, np.nan)


# ---------------------------------------------------------------- filters (higher score = better move)
class Analytic:
    """The analytical filter as a scorer: minus the estimated energy of the move (estimates, one d)."""

    def __init__(self, d):
        """d: dimension of the subspace of the estimate, 2 or 3."""
        self.d = d

    def __call__(self, c, st, js, ps):
        """Scores (m,) of the proposals (asset in js, position out ps, -1 = an addition) at state st."""
        return -estimate(c, st, js, ps, self.d)


class LGBMFilter:
    """LightGBM on move_features (lambdarank or regression on the gain)."""

    def __init__(self, model_str):
        """model_str: the trained model as a string (lightgbm Booster.model_to_string)."""
        import lightgbm as lgb
        self.booster = lgb.Booster(model_str=model_str)

    def __call__(self, c, st, js, ps):
        """Scores (m,) of the proposals at state st, predicted on one thread (the pool runs many workers)."""
        return self.booster.predict(move_features(c, st, js, ps), num_threads=1)


class GNNFilter:
    """score = MLP([h_in, h_out, mean of h over S_m, standardised move_features]),
    h the node embeddings of the date's graph (computed once per date by the
    caller), the MLP head in numpy: Linear, ReLU, Linear (torch layout)."""

    def __init__(self, head, emb):
        """head: dict with the MLP weights W1, b1, W2, b2 and the standardisation mu, sd of move_features;
        emb: (N, h) node embeddings of the window's graph."""
        self.W1, self.b1, self.W2, self.b2 = head["W1"], head["b1"], head["W2"], head["b2"]
        self.mu, self.sd, self.emb = head["mu"], head["sd"], emb

    def __call__(self, c, st, js, ps):
        """Scores (m,) of the proposals at state st; a missing feature is 0 after standardisation."""
        X = np.nan_to_num((move_features(c, st, js, ps) - self.mu) / self.sd)
        return gnn_head_scores(self.emb, st.s, js, ps, X, (self.W1, self.b1, self.W2, self.b2),
                               st.get("hsum", lambda: self.emb[st.s].sum(axis=0)))


def gnn_head_scores(emb, s, js, ps, X, weights, hsum):
    """The numpy forward pass of the GNN head (also used by the check against torch)."""
    W1, b1, W2, b2 = weights
    swap = ps >= 0
    sw = swap.astype(float)[:, None]
    h_out = emb[s[np.where(swap, ps, 0)]] * sw
    pool = (hsum[None] - h_out) / (len(s) - sw)
    Z = np.concatenate([emb[js], h_out, pool, X], axis=1)
    return (np.maximum(Z @ W1.T + b1, 0.0) @ W2.T + b2)[:, 0]


# ---------------------------------------------------------------- the search
def ben_ameur(dE, chi0, tol=1e-4, iters=200):
    """Ben-Ameur (2004): the temperature at which the mean acceptance
    probability of the positive transitions is chi0, by his iteration
    T <- T ln(chi(T)) / ln(chi0) (p = 1). None if there is no positive transition."""
    d = dE[np.isfinite(dE) & (dE > 0)]
    if len(d) == 0:
        return None
    T = -d.mean() / np.log(chi0)
    for _ in range(iters):
        chi = np.mean(np.exp(-d / T))
        if abs(chi - chi0) <= tol * chi0 or chi <= 0:
            break
        T *= np.log(chi) / np.log(chi0)
    return float(T)


def _propose(st, allowed, n, K, rng):
    """n random swaps at st: positions out (n,) uniform in 0..K-1 and assets in (n,) uniform among the allowed
    assets outside the support (both with replacement)."""
    comp = st.comp(allowed)
    return rng.integers(K, size=n), comp[rng.integers(len(comp), size=n)]


def _swap(s, p, j):
    """A sorted copy of the support s with the asset at position p replaced by asset j."""
    t = s.copy()
    t[p] = j
    t.sort()
    return t


def greedy(run, allowed, phi, m, scorer, rng):
    """The greedy phase (module docstring); returns the K-support reached."""
    c, K = run.c, run.K
    cstep = max(1, int(phi * run.B / K))
    # First addition: c random single assets, the same for every method (no filter on a support of size 0)
    js = rng.choice(allowed, min(cstep, len(allowed), run.left() - (K - 1)), replace=False)
    f, W = run.evaluate(js[:, None])
    i = int(np.argmin(f))
    st = State(c, js[i:i + 1], f[i], W[i])
    for step in range(1, K):
        comp = st.comp(allowed)
        # never more than the budget left, keeping one evaluation for each addition still to come
        nc = max(1, min(cstep, len(comp), run.left() - (K - 1 - step)))
        npool = min(len(comp), m * nc) if scorer is not None else nc
        pool = rng.choice(comp, npool, replace=False)
        if scorer is not None and npool > nc:
            # The c best by the filter; the pool is in random order, so ties fall at random
            pool = pool[np.argsort(-scorer(c, st, pool, np.full(npool, -1)), kind="stable")[:nc]]
        sup = np.sort(np.column_stack([np.broadcast_to(st.s, (nc, len(st.s))), pool]), axis=1)
        f, W = run.evaluate(sup)
        i = int(np.argmin(f))
        st = State(c, sup[i], f[i], W[i])
    return st


def anneal(run, st, allowed, m, scorer, chi0, rng, n_cal=N_CAL):
    """The SA phase (module docstring) on the evaluations left; returns the last state."""
    c, K = run.c, run.K
    mm = m if (scorer is not None and m > 1) else 1
    T0 = None
    # Calibration: n_cal moves of the method's own kind from the start (the filter picks 1 of mm), each
    # evaluated and counted; T0 from their energy increases by Ben-Ameur, T_FLAT if there is none
    ncal = min(n_cal, run.left())
    if ncal > 0:
        ps, js = _propose(st, allowed, ncal * mm, K, rng)
        if mm > 1:
            pick = np.argmax(scorer(c, st, js, ps).reshape(ncal, mm), axis=1) + mm * np.arange(ncal)
            ps, js = ps[pick], js[pick]
        f, _ = run.evaluate(np.array([_swap(st.s, p, j) for p, j in zip(ps, js)]))
        T0 = ben_ameur(energy(c.obj, f) - st.E, chi0)
    T0 = T_FLAT if T0 is None else T0
    # Geometric cooling from T0 to COOL_RATIO T0 over the evaluations left, one evaluation per move
    n = run.left()
    temps = T0 * COOL_RATIO ** (np.arange(n) / max(n - 1, 1))
    with np.errstate(over="ignore", invalid="ignore"):
        for T in temps:
            ps, js = _propose(st, allowed, mm, K, rng)
            i = int(np.argmax(scorer(c, st, js, ps))) if mm > 1 else 0
            new = _swap(st.s, ps[i], js[i])
            f, W = run.evaluate(new[None])
            E = float(energy(c.obj, f)[0])
            dE = E - st.E
            # Metropolis: a move that does not raise the energy always, a worse one with probability
            # exp(-dE / T); any finite move from an infinite state; never a move to an infinite energy
            if dE <= 0 or not math.isfinite(st.E) or rng.random() < math.exp(-dE / T):
                if math.isfinite(E):
                    st = State(c, new, f[0], W[0], E)
    return st


def search(c, K, budget, rng, phi=0.0, m=1, chi0=0.3, scorer=None, allowed=None, start=None, elm=None, top=None):
    """One run of the skeleton. phi > 0: greedy phase; start: a support evaluated
    as an alternative start (the better start is annealed); neither: a random
    start. elm: a function of the start's value; False stops after the start
    (SA+ELM). allowed: the assets the search may use (a pre-selection)."""
    run = Run(c, K, budget, top)
    allowed = np.arange(c.n) if allowed is None else np.asarray(allowed, dtype=np.int64)
    # Candidate starts: the greedy result and/or the given (or a random) support; the lower energy is annealed
    starts = []
    if phi > 0:
        starts.append(greedy(run, allowed, phi, m, scorer, rng))
    if start is not None or phi <= 0:
        s0 = np.sort(np.asarray(start, dtype=np.int64)) if start is not None else np.sort(rng.choice(allowed, K, replace=False))
        f, W = run.evaluate(s0[None])
        starts.append(State(c, s0, f[0], W[0]))
    st = min(starts, key=lambda x: x.E)
    launch = True if elm is None else bool(elm(st.f))
    if launch and run.left() > 0:
        anneal(run, st, allowed, m, scorer, chi0, rng)
    return run.result(launched=launch, start_f=st.f)


def random_search(c, K, budget, rng, batch=1000):
    """Method 1: budget random supports, the best kept."""
    run = Run(c, K, budget)
    while run.left():
        run.evaluate(random_supports(c.n, K, min(batch, run.left()), rng))
    return run.result(launched=False, start_f=np.nan)


# ---------------------------------------------------------------- training records
def record_runs(c, K, rng, chi0, sa_moves, every, group, starts=("greedy", "random"), top=None):
    """Moves recorded for the learned filters on one window: a full greedy
    (every candidate evaluated at every addition after the first: one group per
    addition), then one classical SA run (one proposal per move) from each start,
    which every `every` moves also evaluates a group of `group` random swaps at
    its current state without moving. Returns the records (features, gain =
    energy now - energy after, group id, asset in, asset out or -1), the groups'
    supports, the full greedy's value and the evaluations used."""
    allowed = np.arange(c.n)
    # A budget no record run reaches: the evaluations are counted, not limited
    run = Run(c, K, 10 ** 9, top)
    t0 = time.perf_counter()
    X, gain, grp, j_in, j_out, sups = [], [], [], [], [], []

    def record(st, js, ps, f):
        """Append one group: the features of the proposals (js, ps) at st, their gains st.E - energy(f), the
        group id, the assets in and out (-1 for an addition), and the support of st."""
        X.append(move_features(c, st, js, ps))
        gain.append(st.E - energy(c.obj, f))
        grp.append(np.full(len(js), len(sups)))
        j_in.append(js)
        j_out.append(np.where(ps >= 0, st.s[np.where(ps >= 0, ps, 0)], -1))
        sups.append(st.s.copy())

    # Full greedy
    f, W = run.evaluate(allowed[:, None])
    i = int(np.argmin(f))
    st = State(c, allowed[i:i + 1], f[i], W[i])
    for _ in range(1, K):
        js = st.comp(allowed)
        sup = np.sort(np.column_stack([np.broadcast_to(st.s, (len(js), len(st.s))), js]), axis=1)
        f, W = run.evaluate(sup)
        record(st, js, np.full(len(js), -1), f)
        i = int(np.argmin(f))
        st = State(c, sup[i], f[i], W[i])
    greedy_st = st
    # Classical SA from each start: Ben-Ameur calibration on N_CAL proposals, then sa_moves moves with one
    # proposal each, every one recorded; every `every` moves a group of `group` swaps is evaluated in place
    for start in starts:
        if start == "greedy":
            st = greedy_st
        else:
            s0 = np.sort(rng.choice(c.n, K, replace=False))
            f, W = run.evaluate(s0[None])
            st = State(c, s0, f[0], W[0])
        ps, js = _propose(st, allowed, N_CAL, K, rng)
        f, _ = run.evaluate(np.array([_swap(st.s, p, j) for p, j in zip(ps, js)]))
        T0 = ben_ameur(energy(c.obj, f) - st.E, chi0) or T_FLAT
        temps = T0 * COOL_RATIO ** (np.arange(sa_moves) / max(sa_moves - 1, 1))
        with np.errstate(over="ignore", invalid="ignore"):
            for t, T in enumerate(temps):
                if t % every == 0:
                    ps, js = _propose(st, allowed, group, K, rng)
                    f, _ = run.evaluate(np.array([_swap(st.s, p, j) for p, j in zip(ps, js)]))
                    record(st, js, ps, f)
                ps, js = _propose(st, allowed, 1, K, rng)
                new = _swap(st.s, ps[0], js[0])
                f, W = run.evaluate(new[None])
                record(st, js, ps, f)
                E = float(energy(c.obj, f)[0])
                if E - st.E <= 0 or rng.random() < np.exp(-(E - st.E) / T):
                    if np.isfinite(E):
                        st = State(c, new, f[0], W[0], E)
    # The groups' supports padded with -1 to the longest (the greedy groups have fewer than K assets)
    width = max(len(x) for x in sups)
    S = np.full((len(sups), width), -1, dtype=np.int64)
    for i, x in enumerate(sups):
        S[i, :len(x)] = x
    return dict(X=np.vstack(X), gain=np.concatenate(gain), group=np.concatenate(grp), j_in=np.concatenate(j_in),
                j_out=np.concatenate(j_out), supports=S, greedy_f=greedy_st.f, greedy_s=greedy_st.s,
                evals=run.n, best=run.best, best_s=run.best_s, seconds=time.perf_counter() - t0)


def elm_fit(Xf, y, rng, hidden, ridge):
    """exp24's extreme learning machine (its elm_fit), returning the parameters
    instead of a closure so that a worker can apply it: inputs standardised,
    a fixed random sigmoid layer, ridge on the output weights."""
    mu, sd = Xf.mean(0), Xf.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Win, b = rng.normal(size=(Xf.shape[1], hidden)), rng.normal(size=hidden)
    Hm = 1 / (1 + np.exp(-(((Xf - mu) / sd) @ Win + b)))
    beta = np.linalg.solve(Hm.T @ Hm + ridge * np.eye(Hm.shape[1]), Hm.T @ y)
    return dict(mu=mu, sd=sd, Win=Win, b=b, beta=beta)


def elm_predict(P, Z):
    """The ELM's output for the rows of Z (n, inputs), with the parameters P returned by elm_fit: (n,)."""
    with np.errstate(over="ignore"):                        # a saturated sigmoid unit: exp overflows to inf, the unit to 0
        return (1 / (1 + np.exp(-(((Z - P["mu"]) / P["sd"]) @ P["Win"] + P["b"])))) @ P["beta"]


# ---------------------------------------------------------------- the workers of the process pool
# State of one worker process, filled by worker_init: the shared payload, the price panel, the caches
_W = {}


def worker_init(shared):
    """Once per worker: the price panel, the models of the stage (LightGBM as
    strings, GNN heads and embeddings as arrays), the node features."""
    from src.data_io import load_prices
    _W.clear()
    _W.update(shared)
    _W["X"] = load_prices().values
    _W["ctx"] = {}
    _W["lgbm"] = {}


def _context(key, obj):
    """Context of a window: ("spx", step) on the S&P 500 panel, or a simulated
    window given in the shared payload under its key."""
    if key not in _W["ctx"]:
        # A small cache of windows, emptied when it holds more than 8
        if len(_W["ctx"]) > 8:
            _W["ctx"].clear()
        # Step s: decision day t_s = T_IN + (s - 1) T_OUT, estimation window the T_IN days before it
        if key[0] == "spx":
            t = cfg.T_IN + (key[1] - 1) * cfg.T_OUT
            S_in = _W["X"][t - cfg.T_IN:t]
        else:
            S_in = _W["sim"][key]
        _W["ctx"][key] = Context(S_in, "nu", _W["node"].get(key))
    return _W["ctx"][key].with_obj(obj)


def _scorer(spec, key):
    """The scorer of a spec's filter on window `key`: None (no filter), Analytic(d), the worker's cached
    LGBMFilter of that model, or a GNNFilter with the model's embeddings of the window."""
    kind = spec.get("filter")
    if kind is None:
        return None
    if kind[0] == "an":
        return Analytic(kind[1])
    if kind[0] == "lgbm":
        if kind[1] not in _W["lgbm"]:
            _W["lgbm"][kind[1]] = LGBMFilter(_W["models"][kind[1]])
        return _W["lgbm"][kind[1]]
    return GNNFilter(_W["models"][kind[1]], _W["emb"][(kind[1], key)])


def run_spec(c, key, spec, K, budget, rng, start=None):
    """One run of a method spec (dict: method, phi, m, chi0, filter, keep, elm)."""
    if spec["method"] == "random":
        return random_search(c, K, budget, rng)
    allowed = None
    # Pre-selection: the first `keep` assets of the ranker's order on this window
    if spec.get("keep"):
        allowed = np.sort(_W["order"][(spec["ranker"], key)][:spec["keep"]])
    elm = None
    # SA+ELM: anneal only if the ELM, on (start value, N, K), predicts that the start is far from the best known
    if spec.get("elm"):
        P = _W["models"][spec["elm"]]
        elm = lambda f: elm_predict(P, np.array([[f, c.n, K]], float))[0] > 0.5
    return search(c, K, budget, rng, phi=spec.get("phi", 0.0), m=spec.get("m", 1), chi0=spec["chi0"],
                  scorer=_scorer(spec, key), allowed=allowed, start=start, elm=elm)


def _pack(r):
    """A run's result as plain data for the pool: the support as a list (None if no finite K-support was found)."""
    s = r["support"]
    return dict(support=None if s is None else s.tolist(), f=r["f"], evals=r["evals"], seconds=r["seconds"],
                events=r["events"], launched=r["launched"], start_f=r["start_f"])


def run_task(task):
    """One task of the pool; returns plain data (no times are used to order anything)."""
    kind, key, obj, K = task["kind"], task["key"], task["obj"], task["K"]
    if kind == "chain":
        # Method 5: one chain over consecutive windows, each started from the previous window's best
        out, prev = [], None
        for step in task["steps"]:
            c = _context(("spx", step), obj)
            rng = np.random.default_rng(task["seed_of"][step])
            r = run_spec(c, ("spx", step), task["spec"], K, task["budget"], rng, start=prev)
            prev = r["support"]
            out.append(dict(step=step, **_pack(r)))
        return dict(task=task["id"], runs=out)
    c = _context(key, obj)
    # f_med of the window: the median objective of n random supports, the denominator of the regret
    if kind == "median":
        rng = np.random.default_rng(task["seed"])
        f, _ = evaluate(c, random_supports(c.n, K, task["n"], rng))
        return dict(task=task["id"], median=float(np.median(f[np.isfinite(f)])))
    # One restart of the long SA behind the best known f*; a greedy start has phi = K N / budget, so every
    # asset is evaluated at each addition (the full greedy)
    if kind == "long":
        rng = np.random.default_rng(task["seed"])
        top = TopSet(task["top"]) if task.get("top") else None
        phi = K * c.n / task["budget"] if task["start"] == "greedy" else 0.0
        r = search(c, K, task["budget"], rng, phi=phi, chi0=task["chi0"], top=top)
        out = _pack(r)
        if top is not None:
            out["top"] = top.items()
        return dict(task=task["id"], **out)
    # The training records of the learned filters on one window
    if kind == "records":
        rng = np.random.default_rng(task["seed"])
        top = TopSet(task["top"])
        rec = record_runs(c, K, rng, task["chi0"], task["sa_moves"], task["every"], task["group"], top=top)
        rec["top"] = top.items()
        return dict(task=task["id"], **rec)
    # kind == "runs": a list of (spec, budget, seed) on one window
    out = []
    for spec, budget, seed in task["runs"]:
        rng = np.random.default_rng(seed)
        out.append(_pack(run_spec(c, key, spec, K, budget, rng)))
    return dict(task=task["id"], runs=out)
