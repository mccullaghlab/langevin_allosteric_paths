"""Make every figure of the write-up from the results in results/ and write them to figures/ (PDF and PNG)."""
import os, sys
import matplotlib
matplotlib.use('Agg')
ROOT = os.path.join(os.path.dirname(__file__), '..'); sys.path.insert(0, ROOT)
from leverpaths import plotting as P

R = P.load_results(os.path.join(ROOT, 'results'))
for name, fn in P.FIGURES:
    P.save(fn(R), name, os.path.join(ROOT, 'figures')); print('wrote figures/%s.pdf' % name)
