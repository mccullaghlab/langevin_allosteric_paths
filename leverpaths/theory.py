"""Linear response of the lever in time and its path decomposition (Sec. 3 and 5 of the write-up).

All functions take the stiffness vector k (default: the lever stiffnesses) and work at state A."""
from math import factorial
from itertools import product
import numpy as np
from .model import Lever, SOURCE_BEADS, SINK_BEADS, S_EDGE, T_EDGE, EDGES, adjacency, edge_index, stiffness

blk = lambda M, i, j: M[2 * i:2 * i + 2, 2 * j:2 * j + 2]


def setup(k=None):
    """Hessian H of state A, source force f per unit lambda (Eq. force) and sink gradient g = grad d_T."""
    m = Lever(k)
    H = m.hess(m.xA); B = m.bvecs(m.xA)
    return H, -m.k[S_EDGE] * B[S_EDGE], B[T_EDGE], B, m


def eigen(k=None):
    H = setup(k)[0]; ev, V = np.linalg.eigh(H)
    return ev, V


def chi(k=None):
    """Static linear response of the sink, chi = g^T G f (Eq. chi)."""
    H, f, g, _, _ = setup(k)
    return float(g @ np.linalg.pinv(H, rcond=1e-9) @ f)


def _growth(t, ev):
    """(1 - exp(-mu t))/mu for internal modes, 0 for rigid-body modes; shape (len(t), 14). gamma = 1."""
    t = np.atleast_1d(t)
    internal = ev > 1e-9
    return np.where(internal, -np.expm1(-np.outer(t, ev).clip(max=700)) / np.where(internal, ev, 1.0), 0.0)


def response(t, k=None):
    """Mean sink response per unit shortening, <delta d_T(t)>/lambda, Eq. (solution) projected on g."""
    H, f, g, _, _ = setup(k); ev, V = np.linalg.eigh(H)
    return (_growth(t, ev) * ((V.T @ g) * (V.T @ f))).sum(1)


def displacement(t, k=None):
    """Mean displacement per unit shortening, <delta R(t)>/lambda, shape (len(t), 14)."""
    H, f, g, _, _ = setup(k); ev, V = np.linalg.eigh(H)
    return (_growth(t, ev) * (V.T @ f)) @ V.T


def tensions(t, k=None):
    """Mean tension changes per unit shortening, <delta F_ij(t)>/lambda, Eq. (tension); shape (len(t), E)."""
    H, f, g, B, m = setup(k)
    dtau = m.k * (displacement(t, k) @ B.T); dtau[:, S_EDGE] += m.k[S_EDGE]
    return dtau


def graph_distance(sources):
    adj = adjacency(); dist = {s: 0 for s in sources}; front = list(sources)
    while front:
        nxt = []
        for u in front:
            for v in adj[u]:
                if v not in dist: dist[v] = dist[u] + 1; nxt.append(v)
        front = nxt
    return dist


def spring_distance():
    """Graph distance of each spring (its nearer bead) from the source beads."""
    d = graph_distance(SOURCE_BEADS)
    return [min(d[a], d[b]) for a, b in EDGES]


D_MIN = min(graph_distance(SOURCE_BEADS)[b] for b in SINK_BEADS)      # D = 2 for the lever


def simple_paths(a, b):
    adj = adjacency(); out = []
    def rec(p):
        if p[-1] == b: out.append(list(p)); return
        for nx in sorted(adj[p[-1]]):
            if nx not in p: rec(p + [nx])
    rec([a]); return out


def shortest_paths():
    return [p for a in SOURCE_BEADS for b in SINK_BEADS for p in simple_paths(a, b) if len(p) - 1 == D_MIN]


def onset(k=None):
    """Onset weights c_p of the shortest paths (Eq. onset), their sum, and the onset coefficient
    <delta d_T>/lambda ~ coef * t^(D+1). Also returns the direct matrix element (-1)^D g^T H^D f as a check."""
    H, f, g, _, _ = setup(k)
    rows = []
    for p in shortest_paths():
        W = f[2 * p[0]:2 * p[0] + 2]
        for u, v in zip(p[:-1], p[1:]): W = -blk(H, v, u) @ W
        rows.append((p, float(g[2 * p[-1]:2 * p[-1] + 2] @ W)))
    total = sum(c for _, c in rows)
    direct = float((-1) ** D_MIN * g @ np.linalg.matrix_power(H, D_MIN) @ f)
    return dict(paths=rows, total=total, direct=direct, coef=total / factorial(D_MIN + 1), D=D_MIN)


def cosines(p):
    """The three geometric factors of Eq. (cosine) for a path p (0-based beads) in state A:
    r1.f/kappa_S, the cosines between consecutive springs, and dd_T/dr_last . r_last."""
    m = Lever(); X = m.xA.reshape(-1, 2); _, f, g, _, _ = setup()
    u = [(X[b] - X[a]) / np.linalg.norm(X[b] - X[a]) for a, b in zip(p[:-1], p[1:])]
    first = float(u[0] @ f[2 * p[0]:2 * p[0] + 2] / m.k[S_EDGE])
    bends = [float(u[i + 1] @ u[i]) for i in range(len(u) - 1)]
    last = float(g[2 * p[-1]:2 * p[-1] + 2] @ u[-1])
    return first, bends, last


def onset_shares(k=None):
    """Share of the onset carried by the shortest paths through each spring and through each bead, and the
    predicted short-time log-sensitivities (Eq. sens: share + 1 for the source spring)."""
    o = onset(k); E = len(EDGES)
    share = np.zeros(E); bead = np.zeros(7)
    for p, c in o['paths']:
        for u, v in zip(p[:-1], p[1:]): share[edge_index(u, v)] += c / o['total']
        for b in p: bead[b] += c / o['total']
    pred = share.copy(); pred[S_EDGE] += 1.0
    return share, bead, pred


def correction_slope(k=None):
    """Coefficient a of the first correction to the onset law, 1 - a t (Sec. range of validity)."""
    H, f, g, _, _ = setup(k); D = D_MIN
    return float(g @ np.linalg.matrix_power(H, D + 1) @ f / ((D + 2) * (g @ np.linalg.matrix_power(H, D) @ f)))


def static_sensitivity(k=None):
    """d ln chi / d ln kappa_ij from Eq. (staticsens)."""
    H, f, g, B, m = setup(k); G = np.linalg.pinv(H, rcond=1e-9); c = float(g @ G @ f)
    s = -m.k * (B @ G @ g) * (B @ G @ f) / c
    s[S_EDGE] += 1.0
    return s


def time_sensitivity(t, h=1e-4):
    """Time-resolved log-sensitivities S_ij(t) of the exact linear response (central differences); (E, len(t))."""
    k0 = stiffness(); out = []
    for e in range(len(EDGES)):
        kp, km = k0.copy(), k0.copy(); kp[e] *= 1 + h; km[e] *= 1 - h
        out.append((np.log(np.abs(response(t, kp))) - np.log(np.abs(response(t, km)))) / (2 * h))
    return np.array(out)


def three_spring_walks(k=None):
    """Walks that cross exactly three springs (off-diagonal blocks only) from a source to a sink bead and their
    weights g^T (H^o)^3 f, as discussed in Sec. (walks)."""
    H, f, g, _, _ = setup(k); adj = adjacency(); rows = []
    for a in SOURCE_BEADS:
        for p1 in sorted(adj[a]):
            for p2 in sorted(adj[p1]):
                for b in sorted(adj[p2]):
                    if b not in SINK_BEADS: continue
                    p = [a, p1, p2, b]; W = f[2 * a:2 * a + 2]
                    for u, v in zip(p[:-1], p[1:]): W = -blk(H, v, u) @ W
                    rows.append((p, float(g[2 * b:2 * b + 2] @ W)))
    return rows


def static_paths(eps=0.01):
    """Static path expansion of Lake et al. (2020) with grounding eps*I: path weights, sum of magnitudes, and the
    absolute-weight occupancy of each spring (used in the Introduction and Sec. 5.2)."""
    H, f, g, _, _ = setup(); n = 7; He = H + eps * np.eye(14)
    def invd(removed, node):
        keep = [i for i in range(n) if i not in removed]
        idx = np.concatenate([[2 * i, 2 * i + 1] for i in keep]).astype(int)
        Gs = np.linalg.inv(He[np.ix_(idx, idx)]); kk = keep.index(node)
        return Gs[2 * kk:2 * kk + 2, 2 * kk:2 * kk + 2]
    rows = []
    for a in SOURCE_BEADS:
        for b in SINK_BEADS:
            for p in simple_paths(a, b):
                W = invd([], p[0])
                for s in range(1, len(p)): W = invd(p[:s], p[s]) @ (-blk(He, p[s], p[s - 1])) @ W
                rows.append((p, float(g[2 * b:2 * b + 2] @ W @ f[2 * a:2 * a + 2])))
    tot = sum(w for _, w in rows); ab = sum(abs(w) for _, w in rows)
    occ = np.zeros(len(EDGES)); flux = np.zeros(len(EDGES))
    for p, w in rows:
        for u, v in zip(p[:-1], p[1:]):
            e = edge_index(u, v); occ[e] += abs(w)
            flux[e] += w * (1 if EDGES[e] == (u, v) else -1)      # signed flux along the edge orientation
    return dict(npaths=len(rows), total=tot, sum_abs=ab, ratio=ab / abs(tot), edge_occupancy=(occ / ab).tolist(),
                signed_flux=flux.tolist(), chi_eps=float(g @ np.linalg.inv(He) @ f), weights=rows)


# ------------------------------------------------------------------------------------------------------------------
# Path expansion of the time-dependent response (Appendix 'Path expansion of the time-dependent response')
#   Laplace transform:  <dd_T>^(s) = (lambda/s) g^T (gamma s I + H)^-1 f   -- the static path expansion of
#   Lake et al. (2020) with grounding eps = gamma s. gamma = 1 below.

def all_source_sink_paths():
    return [p for a in SOURCE_BEADS for b in SINK_BEADS for p in simple_paths(a, b)]


def laplace_path_weights(s, k=None):
    """W_p(s) for every self-avoiding source-sink path p: the 2020 path weights of g^T (sI + H)^-1 f.
    Their sum is g^T (sI + H)^-1 f exactly."""
    H, f, g, _, _ = setup(k); M = H + s * np.eye(14); out = []
    def invd(removed, node):
        keep = [i for i in range(7) if i not in removed]
        idx = np.concatenate([[2 * i, 2 * i + 1] for i in keep]).astype(int)
        Gs = np.linalg.inv(M[np.ix_(idx, idx)]); kk = keep.index(node)
        return Gs[2 * kk:2 * kk + 2, 2 * kk:2 * kk + 2]
    for p in all_source_sink_paths():
        W = invd([], p[0])
        for q in range(1, len(p)): W = invd(p[:q], p[q]) @ (-blk(M, p[q], p[q - 1])) @ W
        out.append(float(g[2 * p[-1]:2 * p[-1] + 2] @ W @ f[2 * p[0]:2 * p[0] + 2]))
    return np.array(out)


def path_response(p, ts, k=None):
    """R_p(t), the inverse Laplace transform of W_p(s)/s: a chain of relaxations on the nested subnetworks
    V_0 (all beads), V_1 (bead p_0 removed), ..., each feeding the next through the block -H_{p_k p_{k-1}}.
    Sum over all paths = <delta d_T(t)>/lambda."""
    from scipy.linalg import expm
    H, f, g, _, _ = setup(k)
    Vs = [[i for i in range(7) if i not in p[:q]] for q in range(len(p))]
    dims = [2 * len(V) for V in Vs]; off = np.concatenate([[0], np.cumsum(dims)]).astype(int); N = off[-1] + 1
    idx = lambda V: np.concatenate([[2 * i, 2 * i + 1] for i in V]).astype(int)
    A = np.zeros((N, N))
    for q, V in enumerate(Vs):
        A[off[q]:off[q + 1], off[q]:off[q + 1]] = -H[np.ix_(idx(V), idx(V))]
        if q == 0:
            j = V.index(p[0]); A[off[0] + 2 * j:off[0] + 2 * j + 2, -1] = f[2 * p[0]:2 * p[0] + 2]   # step force
        else:
            jp, jk = Vs[q - 1].index(p[q - 1]), V.index(p[q])
            A[off[q] + 2 * jk:off[q] + 2 * jk + 2, off[q - 1] + 2 * jp:off[q - 1] + 2 * jp + 2] = -blk(H, p[q], p[q - 1])
    z0 = np.zeros(N); z0[-1] = 1.0; jl = Vs[-1].index(p[-1]); gb = g[2 * p[-1]:2 * p[-1] + 2]
    return np.array([gb @ (expm(A * t) @ z0)[off[-2] + 2 * jl:off[-2] + 2 * jl + 2] for t in np.atleast_1d(ts)])


def laplace_analysis(ts=None):
    ts = np.logspace(-3, 2, 41) if ts is None else ts
    paths = all_source_sink_paths(); L = [len(p) - 1 for p in paths]
    s_hi, s_lo = 1e6, 1e-6
    large = laplace_path_weights(s_hi) * s_hi ** (np.array(L) + 1.0)        # -> c_p for the shortest paths
    A = laplace_path_weights(s_lo) * s_lo                                   # W_p ~ A_p / s
    sgrid = np.logspace(-3, 3, 13)
    sum_check = max(abs(laplace_path_weights(s).sum() - float(setup()[2] @ np.linalg.solve(setup()[0] + s * np.eye(14), setup()[1])))
                    for s in sgrid)
    R = np.array([path_response(p, ts) for p in paths]); exact = response(ts)
    return dict(paths=[[x + 1 for x in p] for p in paths], length=L, large_s_limit=large.tolist(), A=A.tolist(),
                sum_abs_A=float(np.abs(A).sum()), sum_A=float(A.sum()), laplace_sum_error=float(sum_check),
                t=ts.tolist(), R=R.tolist(), exact=exact.tolist(), time_sum_error=float(np.abs(R.sum(0) - exact).max()))
