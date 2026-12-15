"""A walk through the ENM3D API on TetR, with the source model the write-up uses.

The network is built on the apo structure 4V2F and driven by the *measured* apo-to-holo deformation of
the tetracycline pocket, restricted to springs with |i-j| >= 5; the sink is the separation of the two
DNA-binding-domain centroids.  Everything is spelled out here rather than imported, so that the steps
are visible; scripts/tetr_analysis.py does the same setup and then runs the full analysis of the
write-up.  Numbers agree with TetR/tetr_notes.tex.  ~5 s.
"""
from pathlib import Path

import numpy as np

from leverpaths import pdbio
from leverpaths.enm3d import ENM3D

DATA = Path(__file__).resolve().parent.parent / 'data' / 'tetr'
APO, HOLO, OPERATOR = DATA / '4V2F.pdb', DATA / '2TRT.pdb', DATA / '1QPI.pdb'
RC, MIN_SEQ_SEP = 9.0, 5

# ------------------------------------------------------------------ the two sites
apo = pdbio.read_pdb(APO, chains='A')
holo = pdbio.read_pdb(HOLO, chains='A')
op = pdbio.read_pdb(OPERATOR, chains='A')

lig = np.vstack([v for key, v in holo['het'].items() if key[0] in ('TAC', 'MG')])
pocket = sorted({r for _, r in pdbio.residues_near(holo['heavy'], lig, cutoff=4.5)})
dbd = sorted({r for _, r in pdbio.residues_near(op['heavy'],
                                                np.vstack(list(op['nucleic'].values())), cutoff=4.5)})
print('pocket residues     ', pocket)
print('operator-contacting ', dbd)

# ------------------------------------------------------- both dimers on common residues
common = sorted({k[1] for k in apo['ca']} & {k[1] for k in holo['ca']})


def dimer(struct, path):
    ca = pdbio.apply_operators(struct['ca'], pdbio.biomt(str(path), 2))
    keys = [k for k in sorted(ca, key=lambda kk: (kk[0], kk[2])) if k[2] in common]
    return (np.array([ca[k] for k in keys]), np.array([k[2] for k in keys]),
            np.array([k[0] for k in keys]))


Xa, res, copy = dimer(apo, APO)        # apo: the state the network is built on
Xh, _, _ = dimer(holo, HOLO)           # holo: where the pocket springs are driven to
pocket = [r for r in pocket if r in common]
dbd = [r for r in dbd if r in common]
print(f'\n{len(common)} residues common to 4V2F and 2TRT -> {len(Xa)} beads')

# ------------------------------------------------------------------ the network
springs, k = pdbio.ed_enm(Xa, res, copy, rc=RC)
net = ENM3D(Xa, springs, k, labels=res)
net.set_sink_distance(np.where(np.isin(res, dbd) & (copy == 0))[0],
                      np.where(np.isin(res, dbd) & (copy == 1))[0])

# the measured change in C-alpha separation, spring by spring
dr = (np.linalg.norm(Xh[springs[:, 0]] - Xh[springs[:, 1]], axis=1)
      - np.linalg.norm(Xa[springs[:, 0]] - Xa[springs[:, 1]], axis=1))
mask = net.site_springs(np.where(np.isin(res, pocket))[0], min_seq_sep=MIN_SEQ_SEP)
net.set_source(mask=mask, weights=-dr)         # rest lengths move to their inducer-bound values
print(f'{net.N} beads, {net.M} springs, {mask.sum()} source springs '
      f'(|i-j| >= {MIN_SEQ_SEP} inside the pocket)')
print(f'pocket deformation: median dr {np.median(dr[mask]):+.3f} A, '
      f'{100 * np.mean(dr[mask] < 0):.0f}% of the springs shorten -> the pocket expands')
print(f'chi = {net.chi:+.4f} A per unit perturbation')

# ------------------------------------------------------------------ (1) response in time
ts = np.logspace(-4, 1, 11)
print('\n(1) response   <dd_T(t)> =', np.array2string(net.sink_response(ts), precision=4))

# ------------------------------------------------------------------ (2) shortest paths
D, A = net.onset()
_, paths = net.shortest_paths()
cp = net.path_weights(paths)
print(f'(2) onset      D = {D}, {len(paths)} shortest paths, sum c_p = {A:+.4g} '
      f'(paths {cp.sum():+.4g})')
print('               at residue resolution D moves with the cutoff: the onset is not usable here')

# ------------------------------------------------------------------ (3) the walk hierarchy
lev, resid = net.walk_decomposition(ts[::3], dmax=8)
print('(3) walks      levels D=0..8 at t =', np.round(ts[::3], 4))
for d in range(9):
    print(f'      D={d}  ', np.array2string(lev[d], precision=4))
print('      residual ', np.array2string(resid, precision=4), '(walks with more than 8 hops)')

# ------------------------------------------------------------------ (4) sensitivities
on, static, tm = net.sensitivity_onset(), net.sensitivity_static(), net.sensitivity_time([1e-3, 1.0])
print(f'(4) sensitivity  onset: sum {on.sum():+.2f} (= D+1), static: sum {static.sum():+.2e} (= 0), '
      f't=1e-3 max |S| {np.abs(tm[0]).max():.3f}, t=1 max |S| {np.abs(tm[1]).max():.3f}')

# ------------------------------------------------------------------ (5) the two self terms
chi_SS = float(net.f @ net.G @ net.f)
chi_TT = float(net.g @ net.G @ net.g)
rho = net.chi / np.sqrt(chi_SS * chi_TT)
print(f'(5) self terms   chi_SS = {chi_SS:.3f}, chi_TT = {chi_TT:.3f}, rho = {rho:+.5f}, '
      f'1/|rho| = {1 / abs(rho):.1f}')
eS, eT = net.B @ (net.G @ net.f), net.B @ (net.G @ net.g)     # the two strain fields
cpl = -net.k * eS * eT / net.chi                              # coupling, without the direct term
ss, tt = -net.k * eS * eS / chi_SS, -net.k * eT * eT / chi_TT
err = np.abs(np.abs(cpl) - np.sqrt(np.abs(ss) * np.abs(tt)) / abs(rho)).max()
print(f'    identity |S_cpl| = sqrt(|S_SS||S_TT|) / |rho| holds to {err:.1e}')

# ------------------------------------------------------------------ (6) against the structures
def dT(X):
    return float(np.linalg.norm(X[np.isin(res, dbd) & (copy == 0)].mean(0)
                                - X[np.isin(res, dbd) & (copy == 1)].mean(0)))


def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    V, S, Wt = np.linalg.svd(Pc.T @ Qc)
    return Pc @ (V @ np.diag([1, 1, np.sign(np.linalg.det(V @ Wt))]) @ Wt) + Q.mean(0)


obs = (kabsch(Xh, Xa) - Xa).ravel()
u = net.G @ net.f
w, V = np.linalg.eigh(net.H)
nz = np.where(w > 1e-8)[0]
print(f'(6) vs structures  d_T apo {dT(Xa):.2f} -> holo {dT(Xh):.2f} A '
      f'({dT(Xh) - dT(Xa):+.2f}), predicted {net.chi:+.3f} A')
print(f'    apo->holo RMSD {np.sqrt((obs ** 2).reshape(-1, 3).sum(1).mean()):.2f} A; '
      f'overlap of the predicted response {u @ obs / np.linalg.norm(u) / np.linalg.norm(obs):+.3f}, '
      f'softest mode alone {np.linalg.norm(V[:, nz[:1]].T @ obs) / np.linalg.norm(obs):.3f}')
print('    the sign is right, the direction and the magnitude are not: see TetR/tetr_notes.tex')
