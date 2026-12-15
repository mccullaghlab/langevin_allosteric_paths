"""Static force distribution analysis (Sec. 6): self-stress, linear prediction Delta F = lambda kappa_S Q e_S,
minimized end states, and the line integral along the quasistatic branch."""
import numpy as np
from .model import Lever, S_EDGE, T_EDGE

LAMS = (0.02, 0.1, 0.4)


def linear():
    m = Lever(); B = m.bvecs(m.xA); H = m.hess(m.xA); G = np.linalg.pinv(H, rcond=1e-9); K = np.diag(m.k)
    eS = np.zeros(m.E); eS[S_EDGE] = 1.0
    Q = np.eye(m.E) - K @ B @ G @ B.T
    lin = m.k[S_EDGE] * Q @ eS                                   # Delta F / lambda
    rank = int(np.sum(np.linalg.svd(B.T, compute_uv=False) > 1e-9))
    s = np.linalg.svd(B.T)[2][-1]; s = s / s[S_EDGE]              # the single self-stress, +1 on the source spring
    denom = np.sum(s ** 2 / m.k)
    return dict(lin=lin, s=s, rank=rank, n_selfstress=m.E - rank, lin_from_s=s * s[S_EDGE] / denom,
                chi_from_s=float(s[S_EDGE] * s[T_EDGE] / (m.k[T_EDGE] * denom)), Q=Q)


def end_state_dF(lam):
    """Tension change between state A (stress free) and the minimum of U(R; lam)."""
    m = Lever(); x = m.state(lam)
    return m.tensions(x, m.rest_lengths(lam)), x


def line_integral(lam=0.4, nwin=20):
    """Trapezoid-rule integral of kappa_S Q(lambda) e_S along the quasistatic branch (Eq. fdaline)."""
    m = Lever(); eS = np.zeros(m.E); eS[S_EDGE] = 1.0; K = np.diag(m.k)
    xs, l0s = [m.xA.copy()], [m.l0.copy()]
    for w in range(1, nwin + 1):
        l0 = m.rest_lengths(lam * w / nwin); xs.append(m.align(m.xA, m.minimize(l0, m.k, xs[-1]))); l0s.append(l0)
    def rate(x, l0):
        Bx = m.bvecs(x); Gx = np.linalg.pinv(m.hess(x, l0), rcond=1e-9)
        return m.k[S_EDGE] * (eS - K @ Bx @ Gx @ Bx.T @ eS)
    r = [rate(x, l) for x, l in zip(xs, l0s)]; dl = lam / nwin
    return sum(dl * (r[w] + r[w + 1]) / 2 for w in range(nwin)), xs[-1]


def analysis():
    L = linear(); out = dict(s=L['s'].tolist(), lin=L['lin'].tolist(), rank_B=L['rank'], n_selfstress=L['n_selfstress'],
                             chi_from_selfstress=L['chi_from_s'], lin_minus_selfstress=float(np.abs(L['lin'] - L['lin_from_s']).max()))
    full, relerr, corr = {}, {}, {}
    for lam in LAMS:
        dF, _ = end_state_dF(lam); full[str(lam)] = (dF / lam).tolist()
        relerr[str(lam)] = float(np.linalg.norm(dF / lam - L['lin']) / np.linalg.norm(dF / lam))
        corr[str(lam)] = float(np.corrcoef(dF, L['s'])[0, 1])
    li, xB = line_integral()
    dFB = np.array(full['0.4']) * 0.4
    m = Lever(); sB = np.linalg.svd(m.bvecs(xB).T)[2][-1]; sB = sB / sB[S_EDGE]
    out.update(full_per_lambda=full, relerr=relerr, corr_with_s=corr, line_integral_per_lambda=(li / 0.4).tolist(),
               line_relerr=float(np.linalg.norm(li - dFB) / np.linalg.norm(dFB)),
               selfstress_B_resid=float(np.linalg.norm(dFB - (dFB @ sB / (sB @ sB)) * sB) / np.linalg.norm(dFB)),
               dF_B=dFB.tolist(), xB=xB.tolist())
    return out
