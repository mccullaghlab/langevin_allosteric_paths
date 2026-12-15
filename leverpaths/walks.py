"""Decomposition of the sink response by the number of springs D crossed by the contributing walks
(Sec. 'Contributions of longer walks', Eq. hierarchy).

H = H^d - H^o (diagonal and off-diagonal blocks). The mean response is the sum over D of the solutions of
    gamma d<dR>_0/dt = -H^d <dR>_0 + f,    gamma d<dR>_D/dt = -H^d <dR>_D + H^o <dR>_{D-1},   <dR>_D(0) = 0,
and <delta d_T(t)>_D = g^T <dR>_D(t) is the contribution of walks that cross exactly D springs."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix, kron, eye, diags
from . import theory

GROUPS = [(2, 2), (3, 3), (4, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, None)]


def split(H):
    Dg = np.zeros_like(H)
    for i in range(H.shape[0] // 2): Dg[2 * i:2 * i + 2, 2 * i:2 * i + 2] = H[2 * i:2 * i + 2, 2 * i:2 * i + 2]
    return Dg, Dg - H                     # H^d, H^o


def decompose(dmax=1200, tmax=30.0, nt=90):
    H, f, g, _, _ = theory.setup(); Dg, O = split(H); N = H.shape[0]
    ts = np.logspace(-3, np.log10(tmax), nt); ts[-1] = tmax
    A = (kron(eye(dmax + 1), csr_matrix(-Dg)) + kron(diags([1.0] * dmax, -1, shape=(dmax + 1, dmax + 1)), csr_matrix(O))).tocsr()
    b = np.zeros(N * (dmax + 1)); b[:N] = f
    sol = solve_ivp(lambda t, z: A @ z + b, (0, tmax), np.zeros(N * (dmax + 1)), t_eval=ts, method='Radau', jac=A,
                    rtol=1e-9, atol=1e-14)
    R = np.einsum('i,mit->mt', g, sol.y.reshape(dmax + 1, N, -1))          # <delta d_T(t)>_D / lambda
    exact = theory.response(ts)
    # t -> infinity: block-Jacobi series  g^T (H^d^-1 H^o)^D H^d^-1 f
    J = np.linalg.solve(Dg, O); y = np.linalg.solve(Dg, f); Rinf = []
    for _ in range(60): Rinf.append(float(g @ y)); y = J @ y
    # each shortest path separately: three-bead chain with local relaxation at each bead
    def path_response(p):
        a, mid, bb = p
        Dl = [Dg[2 * q:2 * q + 2, 2 * q:2 * q + 2] for q in (a, mid, bb)]
        Om, Ob = O[2 * mid:2 * mid + 2, 2 * a:2 * a + 2], O[2 * bb:2 * bb + 2, 2 * mid:2 * mid + 2]
        fa, gb = f[2 * a:2 * a + 2], g[2 * bb:2 * bb + 2]
        def rhs(t, z):
            return np.concatenate([-Dl[0] @ z[:2] + fa, -Dl[1] @ z[2:4] + Om @ z[:2], -Dl[2] @ z[4:] + Ob @ z[2:4]])
        s = solve_ivp(rhs, (0, tmax), np.zeros(6), t_eval=ts, method='Radau', rtol=1e-10, atol=1e-15)
        return (gb @ s.y[4:]).tolist()
    paths = {'-'.join(str(x + 1) for x in p): path_response(p) for p in theory.shortest_paths()}
    groups = {}
    for lo, hi in GROUPS:
        hi_ = dmax if hi is None else hi
        key = str(lo) if lo == hi else f'{lo}-{hi_}'
        groups[key] = R[lo:hi_ + 1].sum(0).tolist()
    mean_D = (np.arange(dmax + 1)[:, None] * np.abs(R)).sum(0) / np.maximum(np.abs(R).sum(0), 1e-300)
    return dict(t=ts.tolist(), exact=exact.tolist(), dmax=dmax, truncation_error=float(np.max(np.abs(R.sum(0) - exact))),
                groups=groups, first=R[:12].tolist(), Rinf=Rinf,
                jacobi_moduli=np.sort(np.abs(np.linalg.eigvals(J)))[::-1][:8].tolist(),
                shortest_paths=paths, mean_D=mean_D.tolist())
