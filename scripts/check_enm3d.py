"""Validate leverpaths.enm3d against the two-dimensional lever results of leverpaths.theory and .walks.

The lever is embedded in three dimensions at z = 0.  Out-of-plane motions are zero modes of a planar
spring network, so the pseudoinverse of enm3d drops them and the in-plane physics must be reproduced
exactly.  Every number printed below should agree to ~1e-10."""
import numpy as np
from leverpaths import model, theory, walks
from leverpaths.enm3d import ENM3D

c = np.zeros((model.N_BEADS, 3)); c[:, :2] = model.coords_A()
net = ENM3D(c, model.EDGES, model.stiffness(), labels=np.arange(model.N_BEADS))
net.set_source(mask=np.arange(net.M) == model.S_EDGE)        # f = -kappa_S grad d_S, the notes' convention
net._g = np.asarray(net.B[model.T_EDGE].todense()).ravel()   # observable d_T, the sink spring length

ok = lambda a, b: f'{abs(np.max(np.abs(np.asarray(a) - np.asarray(b)))):.2e}'
ts = np.array([1e-3, 1e-2, 0.1, 1.0, 10.0])
print('static chi                 ', ok(net.chi, theory.chi()))
print('response <dd_T(t)>         ', ok(net.sink_response(ts), theory.response(ts)))
D, A = net.onset(); o0 = theory.onset(); D0, A0 = o0['D'], o0['total']
print(f'onset D={D} (theory {D0}), sum c_p', ok(A, A0))
Dp, paths = net.shortest_paths(); cp = net.path_weights(paths)
ref = {tuple(p): c for p, c in o0['paths']}
print('shortest paths             ', len(paths), 'paths; c_p', ok([cp[i] for i, p in enumerate(paths)],
      [ref[p] for p in paths]), '; sum c_p', ok(cp.sum(), A0))
print('onset sensitivities        ', ok(net.sensitivity_onset(), theory.onset_shares()[2]))
print('static sensitivities       ', ok(net.sensitivity_static(), theory.static_sensitivity()))
print('time sensitivities         ', ok(net.sensitivity_time(ts), theory.time_sensitivity(ts).T))
lev, res = net.walk_decomposition(ts[:4], dmax=14)
print('walk hierarchy, residual   ', f'{np.abs(res).max():.2e}', '(truncation at dmax=14; exact sum - levels)')
print('   levels D=0..3 at t=0.1  ', np.round(lev[:4, 2], 6))
print('walk saturation, D=0..3    ', np.round(net.walk_saturation(3), 4))
print('self sensitivities, source ', np.round(net.self_sensitivity('source')[:3], 4))
print('self sensitivities, sink   ', np.round(net.self_sensitivity('sink')[:3], 4))
