"""Three bookkeepings of the time-dependent sink response beyond the onset (appendix 'Path decompositions').

walk_importance      share of <delta d_T(t)> carried by all walks (any number of hops, repeats and dwells) that
                     cross spring ij at least once; obtained without enumerating walks by deleting the hopping
                     blocks of spring ij from H^o while keeping the diagonal blocks H^d unchanged.
skeleton_importance  share carried by the self-avoiding source-sink paths (the JCTC path expansion) that use spring
                     ij; each path contribution R_p(t) is computed in time as a cascade of relaxations on networks
                     with the beads already visited removed (no grounding needed).
cancellation         sum_p |R_p| / y, sum_D |<delta d_T>_D| / y (walk hierarchy) and log10 max_n |n-th power-series term| / y.
All quantities per unit lambda, gamma = 1, state A, lever stiffnesses."""
import numpy as np
from scipy.linalg import expm
from scipy.special import gammaln
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix, kron, eye, diags
from . import theory
from .model import EDGES, CLASSES, SOURCE_BEADS, SINK_BEADS, N_BEADS, adjacency
from .walks import split

blk = lambda M, i, j: M[2 * i:2 * i + 2, 2 * j:2 * j + 2]


def _step(A, b, t):
    """Solution of x' = -A x + b, x(0) = 0, at time t (augmented matrix exponential)."""
    n = len(b); Z = np.zeros((n + 1, n + 1)); Z[:n, :n] = -A * t; Z[:n, n] = b * t
    return expm(Z)[:n, n]


def _without_hops(H, e):
    a, b = EDGES[e]; Hp = H.copy()
    Hp[2 * a:2 * a + 2, 2 * b:2 * b + 2] = 0; Hp[2 * b:2 * b + 2, 2 * a:2 * a + 2] = 0
    return Hp


def skeleton_paths():
    """All self-avoiding paths from a source bead to a sink bead (82 for the lever)."""
    adj = adjacency(); out = []
    def dfs(p):
        if len(p) > 1 and p[-1] in SINK_BEADS: out.append(tuple(p))
        for q in adj[p[-1]]:
            if q not in p: dfs(p + [q])
    for a in SOURCE_BEADS: dfs([a])
    return out


def path_contribution(p, t, H, f, g):
    """R_p(t): stage k relaxes on the network without beads p_0..p_{k-1}, driven at p_k by the output of stage k-1
    through the block -H_{p_k p_{k-1}}; stage 0 is driven by f_{p_0}. Its Laplace transform is W_p(s)/s."""
    stages = []
    for k in range(len(p)):
        keep = [b for b in range(N_BEADS) if b not in p[:k]]
        stages.append((keep, [2 * b + d for b in keep for d in (0, 1)]))
    off = np.cumsum([0] + [len(s[1]) for s in stages]); n = off[-1]
    A = np.zeros((n, n)); b = np.zeros(n)
    for k, (keep, idx) in enumerate(stages):
        A[off[k]:off[k + 1], off[k]:off[k + 1]] = H[np.ix_(idx, idx)]
        pk = keep.index(p[k])
        if k == 0:
            b[2 * pk:2 * pk + 2] = f[2 * p[0]:2 * p[0] + 2]
        else:
            pp = stages[k - 1][0].index(p[k - 1])
            A[off[k] + 2 * pk:off[k] + 2 * pk + 2, off[k - 1] + 2 * pp:off[k - 1] + 2 * pp + 2] = blk(H, p[k], p[k - 1])
    z = _step(A, b, t); L = len(p) - 1; pL = stages[-1][0].index(p[-1])
    return float(g[2 * p[-1]:2 * p[-1] + 2] @ z[off[L] + 2 * pL:off[L] + 2 * pL + 2])


def _uses(p, e):
    a, b = EDGES[e]
    return any({p[k], p[k + 1]} == {a, b} for k in range(len(p) - 1))


def _hierarchy_abs(H, f, g, ts, dmax=1200):
    """sum_D |<delta d_T(t)>_D| for the walk hierarchy (Eq. hierarchy), same ODE as walks.decompose."""
    Dg, O = split(H); N = H.shape[0]
    A = (kron(eye(dmax + 1), csr_matrix(-Dg)) + kron(diags([1.0] * dmax, -1, shape=(dmax + 1, dmax + 1)), csr_matrix(O))).tocsr()
    b = np.zeros(N * (dmax + 1)); b[:N] = f
    sol = solve_ivp(lambda t, z: A @ z + b, (0, ts[-1]), np.zeros(N * (dmax + 1)), t_eval=ts, method='Radau', jac=A,
                    rtol=1e-9, atol=1e-14)
    R = np.einsum('i,mit->mt', g, sol.y.reshape(dmax + 1, N, -1))
    return np.abs(R).sum(0)


def _max_series_term(H, f, g, t, nmax=4000):
    """log10 of max_n |t^n/n! g^T H^{n-1} f| (gamma = 1), computed in logs to avoid overflow."""
    v = f / np.linalg.norm(f); lognorm = np.log(np.linalg.norm(f)); best = -np.inf
    for n in range(1, nmax):
        c = abs(g @ v)
        if c > 0: best = max(best, n * np.log(t) - gammaln(n + 1) + lognorm + np.log(c))
        w = H @ v; nw = np.linalg.norm(w); lognorm += np.log(nw); v = w / nw
        if n > 10 and n * np.log(t) - gammaln(n + 1) + lognorm < best - 60: break
    return float(best / np.log(10))


def analysis(ts=None):
    H, f, g, _, _ = theory.setup()
    ts = np.logspace(-3, 1.5, 91) if ts is None else ts
    y = np.array([g @ _step(H, f, t) for t in ts])
    paths = skeleton_paths()
    Rp = np.array([[path_contribution(p, t, H, f, g) for t in ts] for p in paths])
    walk, skel = {}, {}
    for c, e in CLASSES.items():
        Hp = _without_hops(H, e)
        walk[c] = ((y - np.array([g @ _step(Hp, f, t) for t in ts])) / y).tolist()
        skel[c] = (Rp[[_uses(p, e) for p in paths]].sum(0) / y).tolist()
    sens = theory.time_sensitivity(ts)
    return dict(t=ts.tolist(), y=y.tolist(), npaths=len(paths), path_sum_error=float(np.max(np.abs(Rp.sum(0) / y - 1))),
                walk=walk, skeleton=skel, sensitivity={c: list(map(float, sens[e])) for c, e in CLASSES.items()},
                abs_paths=(np.abs(Rp).sum(0) / y).tolist(), abs_hierarchy=(_hierarchy_abs(H, f, g, ts) / y).tolist(),
                log10_max_series=[_max_series_term(H, f, g, t) - np.log10(yy) for t, yy in zip(ts, y)])
