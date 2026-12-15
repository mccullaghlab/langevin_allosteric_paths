"""RC-circuit (Wheatstone bridge) analogy (Discussion, Fig. 5): the steady-state branch currents are unique, the
division of the current into routes is not. VT() and the time-domain entries of analysis() (onset, effect of doubling
a resistor on a shortest route or cutting the bridge) are not shown in the write-up but are kept for reference.

Nodes S, A, B, T; conductances on S-A, S-B, A-T, B-T and the bridge A-B; capacitors C at A, B, T; load conductance
gL from T to ground; a voltage step V0 = 1 at S for t > 0. Then C dV/dt = -L V + b for V = (V_A, V_B, V_T)."""
import numpy as np

G0 = {('S', 'A'): 1.0, ('S', 'B'): 0.25, ('A', 'T'): 0.25, ('B', 'T'): 1.0, ('A', 'B'): 0.5}
GL, C = 1.0, 1.0


def laplacian(g):
    L = np.zeros((3, 3)); j = {'A': 0, 'B': 1, 'T': 2}
    for (a, b), c in g.items():
        for x, y in ((a, b), (b, a)):
            if x in j:
                L[j[x], j[x]] += c
                if y in j: L[j[x], j[y]] -= c
    L[2, 2] += GL
    return L


def rhs(g): return np.array([g[('S', 'A')], g[('S', 'B')], 0.0])


def VT(g, t):
    ev, V = np.linalg.eigh(laplacian(g) / C); bb = rhs(g) / C
    return np.array([(V @ ((-np.expm1(-ev * tt)) / ev * (V.T @ bb)))[2] for tt in np.atleast_1d(t)])


def analysis():
    x = np.linalg.solve(laplacian(G0), rhs(G0)); V = {'S': 1.0, 'A': x[0], 'B': x[1], 'T': x[2]}
    Itot = GL * V['T']
    cur = {e: c * (V[e[0]] - V[e[1]]) / Itot for e, c in G0.items()}      # fractions of the total current
    def routes(s):                                                         # s: flow on S-B-A-T
        iAB = cur[('A', 'B')]
        return {'S-A-T': cur[('S', 'A')] - iAB - s, 'S-B-T': cur[('S', 'B')] - s, 'S-A-B-T': iAB + s, 'S-B-A-T': s}
    smax = min(cur[('S', 'A')] - cur[('A', 'B')], cur[('S', 'B')])
    t = np.logspace(-2, 1.3, 200)
    gon = dict(G0); gon[('S', 'A')] *= 0.5                                # resistor on a shortest route doubled
    gbr = dict(G0); gbr[('A', 'B')] = 0.0                                 # bridge (on no shortest route) cut
    v0, von, vbr = VT(G0, t), VT(gon, t), VT(gbr, t)
    onset = (G0[('A', 'T')] * G0[('S', 'A')] + G0[('B', 'T')] * G0[('S', 'B')]) / 2
    return dict(V=V, currents={'-'.join(e): v for e, v in cur.items()}, route_splits=[routes(0.0), routes(smax)],
                t=t.tolist(), VT=v0.tolist(), VT_SA_doubled=von.tolist(), VT_bridge_cut=vbr.tolist(), onset=onset,
                ratio_SA_t0=float(von[0] / v0[0]), ratio_bridge_t0=float(vbr[0] / v0[0]),
                ratio_SA_inf=float(von[-1] / v0[-1]), ratio_bridge_inf=float(vbr[-1] / v0[-1]))
