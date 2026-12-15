"""Compute every theoretical quantity of the write-up (no simulations; about one minute).
Writes results/theory.json, walks.json, fda.json, rc.json, laplace.json, decomp.json and prints the numbers quoted."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from leverpaths import model, theory, walks, fda, rc, decomp

OUT = os.path.join(os.path.dirname(__file__), '..', 'results'); os.makedirs(OUT, exist_ok=True)
dump = lambda obj, name: json.dump(obj, open(os.path.join(OUT, name), 'w'), indent=1, default=float)

ev, _ = theory.eigen(); o = theory.onset(); share, bead, pred = theory.onset_shares()
t = np.logspace(-4, 1.8, 300); tgrid = np.logspace(-3, 1.5, 120); ttau = np.logspace(-4, 1.7, 160)
sp = theory.static_paths(0.01)
th = dict(edges=[(a + 1, b + 1) for a, b in model.EDGES], classes=model.CLASSES, D=o['D'],
          eig=ev.tolist(), mu_min=float(ev[3]), mu_max=float(ev[-1]), chi=theory.chi(),
          paths=[([x + 1 for x in p], c, theory.cosines(p)) for p, c in o['paths']], path_sum=o['total'], coef=o['coef'],
          share=share.tolist(), bead_share=bead.tolist(), pred_logsens=pred.tolist(),
          correction_slope=theory.correction_slope(), static_logsens=theory.static_sensitivity().tolist(),
          t=t.tolist(), response=theory.response(t).tolist(),
          tgrid=tgrid.tolist(), tsens=theory.time_sensitivity(tgrid).tolist(),
          tension_t=ttau.tolist(), tension=theory.tensions(ttau).tolist(), spring_distance=theory.spring_distance(),
          three_spring_walks=[([x + 1 for x in p], c) for p, c in theory.three_spring_walks()],
          static_paths=dict(eps=0.01, npaths=sp['npaths'], ratio=sp['ratio'], edge_occupancy=sp['edge_occupancy'],
                            signed_flux=sp['signed_flux']))
dump(th, 'theory.json'); print('theory done')
dump(walks.decompose(), 'walks.json'); print('walks done')
dump(fda.analysis(), 'fda.json'); print('fda done')
dump(rc.analysis(), 'rc.json'); print('rc done')
dump(theory.laplace_analysis(), 'laplace.json'); print('laplace done')
dump(decomp.analysis(), 'decomp.json'); print('decompositions done')
