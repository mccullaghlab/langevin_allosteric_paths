"""Print the numbers quoted in the write-up, recomputed from results/, next to the value given in the text."""
import json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(__file__), '..'); sys.path.insert(0, ROOT)
from leverpaths.model import CLASSES
J = lambda n: json.load(open(os.path.join(ROOT, 'results', n + '.json')))
T, W, F, C = J('theory'), J('walks'), J('fda'), J('rc')
P = J('laplace') if os.path.exists(os.path.join(ROOT, 'results', 'laplace.json')) else None
L = J('langevin') if os.path.exists(os.path.join(ROOT, 'results', 'langevin.json')) else None
rows = []
def row(what, value, text): rows.append((what, value, text))

row('chi (static sink response)', '%.3f' % T['chi'], '1.092')
row('mu_min, mu_max', '%.3f, %.1f' % (T['mu_min'], T['mu_max']), '0.342, 49.0')
row('gamma/mu_max, gamma/mu_min', '%.3f, %.1f' % (1 / T['mu_max'], 1 / T['mu_min']), '0.020, 2.9')
row('static paths (eps=0.01): sum|w| / chi', '%.0f' % T['static_paths']['ratio'], 'about 300')
occ = T['static_paths']['edge_occupancy']
row('static path occupancy: source-relay, relay-sink, source-hub, hub-sink',
    ', '.join('%.2f' % occ[CLASSES[c]] for c in ('source--relay', 'relay--sink', 'source--hub', 'hub--sink')), '0.34, 0.32, 0.27, 0.19')
row('shortest-path length D', T['D'], '2')
for p, c, cs in T['paths'][:3]:
    row('path %s: cosines, c_p' % '->'.join(map(str, p)), '%.3f %.3f %.3f  %.2f' % (cs[0], cs[1][0], cs[2], c), 'Table 2')
row('sum of c_p, onset coefficient', '%.2f, %.2f' % (T['path_sum'], T['coef']), '61.92, 10.32')
b = T['bead_share']; row('share of onset through hub, relays', '%.2f, %.2f' % (b[2], b[3] + b[4]), '0.90, 0.10')
row('first correction 1 - a t', 'a = %.1f' % T['correction_slope'], '12.7')
for c, e in CLASSES.items():
    row('sensitivity %-13s path share / exact(t=1e-3) / static' % c,
        '%.3f / %.3f / %.3f' % (T['pred_logsens'][e], T['tsens'][e][0], T['static_logsens'][e]), 'Table 3')
w3 = T['three_spring_walks']; row('three-spring walks: number, number vanishing', '%d, %d' % (len(w3), sum(abs(c) < 1e-9 for _, c in w3)), '20, 2')
row('walks: truncation error of sum over D', '%.1e' % W['truncation_error'], '3e-13')
row('walks: <dd_T(inf)>_D for D=2..6', ' '.join('%.2f' % x for x in W['Rinf'][2:7]), '0.32 -0.11 0.32 -0.14 0.30')
row('walks: largest |eig(H^d^-1 H^o)|', ' '.join('%.3f' % x for x in W['jacobi_moduli'][:6]), 'five of modulus one')
row('FDA: self-stresses, chi from self-stress', '%d, %.3f' % (F['n_selfstress'], F['chi_from_selfstress']), '1, 1.092')
row('FDA: linear (per lambda) source..sink', ' '.join('%+.3f' % F['lin'][e] for e in CLASSES.values()), 'Table 4')
for lam in ('0.02', '0.1', '0.4'):
    row('FDA: lambda=%s rel. error, corr with s' % lam, '%.3f, %.4f' % (F['relerr'][lam], F['corr_with_s'][lam]), 'Table 4')
row('FDA: line integral rel. error', '%.1e' % F['line_relerr'], '1.3e-5')
row('RC: branch currents', ' '.join('%s %.3f' % kv for kv in C['currents'].items()), '2/3 1/3 1/3 2/3 1/3')
if P:
    big = {'-'.join(map(str, p)): c for p, c, l in zip(P['paths'], P['large_s_limit'], P['length']) if l == 2}
    row('Laplace paths: (gamma s)^3 W_p at large s, 1-3-7 / 1-3-6 / 1-4-6', '%.2f / %.2f / %.2f' % (big['1-3-7'], big['1-3-6'], big['1-4-6']), '16.84 / 10.99 / 3.13')
    row('Laplace paths: sum|A_p|, sum A_p', '%.2f, %.1e' % (P['sum_abs_A'], P['sum_A']), '3.44, 0')
    Rp = np.array(P['R']); row('Laplace paths: sum|R_p|/response at t=%g' % P['t'][-1], '%.0f' % (np.abs(Rp[:, -1]).sum() / P['exact'][-1]), '300')
    row('Laplace paths: errors of path sums (s, t)', '%.0e, %.0e' % (P['laplace_sum_error'], P['time_sum_error']), '1e-13')
if L:
    o = L['onset']; t = np.array(o['t']); r = np.array(o['dd']) / (T['coef'] * t ** 3)
    row('Langevin: sink separation mean, std (state A)', '%.3f, %.3f' % (L['dT_eq_mean'], L['dT_eq_std']), '1.371, 0.071')
    row('Langevin: onset ratio, first five times', '%.3f - %.3f' % (r[:5].min(), r[:5].max()), '0.979 +- 0.0005')
    i = int(np.argmin(np.abs(t - 0.92e-3)))
    row('Langevin: sensitivities at t=%.2e' % t[i], ' '.join('%s %.3f' % (k, v[i]) for k, v in o['sens'].items()), 'Table 3')
    f1 = L['full']; j = int(np.argmin(np.abs(np.array(f1['t']) - 15.4)))
    row('Langevin: response at t=%.1f' % f1['t'][j], '%.4f +- %.4f' % (f1['dd'][j], f1['dd_sem'][j]), '1.0855 +- 0.0005')
    fi = L['finite']; dF = np.array(fi['dF']); dB = np.array(F['dF_B'])
    row('Langevin lambda=0.4: long-time dF/lambda', ' '.join('%+.3f' % (dF[e] / 0.4) for e in CLASSES.values()), 'Table 4')
    row('Langevin lambda=0.4: rel. difference to minimized state B', '%.1e' % (np.linalg.norm(dF - dB) / np.linalg.norm(dB)), '7e-4')
w = max(len(r[0]) for r in rows)
for what, val, txt in rows: print(f'{what:<{w}}  {str(val):<40}  [text: {txt}]')
