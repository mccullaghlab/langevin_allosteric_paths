"""The TetR example of the write-up, start to finish: build the ed-ENM dimer from 2TRT, define the
tetracycline pocket as the source and the DNA-binding-domain separation as the sink, and compute the
response, the shortest paths, the walk hierarchy and the sensitivities.  ~1 min."""
import numpy as np
from leverpaths import pdbio
from leverpaths.enm3d import ENM3D

DATA = 'data/tetr'
st = pdbio.read_pdb(f'{DATA}/2TRT.pdb', chains='A')
pocket_res = [r for _, r in pdbio.residues_near(st['heavy'], np.vstack([st['het'][k] for k in st['het']
                                                                       if k[0] in ('TAC', 'MG')]))]
op = pdbio.read_pdb(f'{DATA}/1QPI.pdb', chains='A')
dbd_res = [r for _, r in pdbio.residues_near(op['heavy'], np.vstack(list(op['nucleic'].values())))]
print('pocket residues     ', pocket_res)
print('operator-contacting ', dbd_res)

ca = pdbio.apply_operators(st['ca'], pdbio.biomt(f'{DATA}/2TRT.pdb', 2))
keys = sorted(ca, key=lambda k: (k[0], k[2]))
X = np.array([ca[k] for k in keys])
res = np.array([k[2] for k in keys]); copy = np.array([k[0] for k in keys])
springs, k = pdbio.ed_enm(X, res, copy, rc=9.0)
net = ENM3D(X, springs, k, labels=res)
net.set_source(beads=np.where(np.isin(res, pocket_res))[0])            # contraction of the pocket
net.set_sink_distance(np.where(np.isin(res, dbd_res) & (copy == 0))[0],
                      np.where(np.isin(res, dbd_res) & (copy == 1))[0])
print(f'\n{net.N} beads, {net.M} springs, d_T = {net.dT:.2f} A, chi = {net.chi:+.4f}')

ts = np.logspace(-4, 1, 11)
print('\n(4) response   <dd_T(t)> =', np.array2string(net.sink_response(ts), precision=3))
D, A = net.onset(); Dp, paths = net.shortest_paths(); cp = net.path_weights(paths)
print(f'(1) onset      D = {D}, {len(paths)} shortest paths, sum c_p = {A:+.4g} '
      f'(paths {cp.sum():+.4g}), largest |c_p| share {np.abs(cp).max()/np.abs(cp).sum():.3f}')
lev, resid = net.walk_decomposition(ts[::3], dmax=8)
print('(2) walks      levels D=0..8 at t =', np.round(ts[::3], 4))
for d in range(9): print(f'      D={d}  ', np.array2string(lev[d], precision=4))
print('      residual ', np.array2string(resid, precision=4), '(walks with more than 8 hops)')
on, st_, tm = net.sensitivity_onset(), net.sensitivity_static(), net.sensitivity_time([1e-3, 1.0])
print(f'(3) sensitivity  onset: sum {on.sum():+.2f} (= D+1), static: sum {st_.sum():+.2e} (= 0), '
      f't=1e-3 max |S| {np.abs(tm[0]).max():.3f}, t=1 max |S| {np.abs(tm[1]).max():.3f}')
ss, tt = net.self_sensitivity('source'), net.self_sensitivity('sink')
chiSS = float(net.f @ net.G @ net.f); chiTT = float(net.g @ net.G @ net.g)
rho = net.chi / np.sqrt(chiSS * chiTT)
print(f'(5) self terms   chi_SS = {chiSS:.3f}, chi_TT = {chiTT:.3f}, rho = {rho:+.5f}')
eS = net.B @ (net.G @ net.f); eT = net.B @ (net.G @ net.g)      # the two strain fields
cpl_pure = -net.k * eS * eT / net.chi                            # coupling without the direct term
ss_pure = -net.k * eS * eS / chiSS; tt_pure = -net.k * eT * eT / chiTT
err = np.abs(np.abs(cpl_pure) - np.sqrt(np.abs(ss_pure) * np.abs(tt_pure)) / abs(rho)).max()
print(f'    identity |S_cpl| = sqrt(|S_SS||S_TT|) / |rho| holds to {err:.1e}')
