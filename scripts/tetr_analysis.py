"""The TetR analysis of the write-up, start to finish.

Network: TetR(D) dimer built on the APO structure 4V2F, ed-ENM (Orellana et al., JCTC 2010).
Source : the rest lengths of the tetracycline-pocket springs moved by the measured change in
         C-alpha distance between apo (4V2F) and inducer-bound (2TRT), restricted to springs with
         |i-j| >= 5 so that the stiff sequence-local springs of the ed-ENM do not dominate.
Sink   : the separation of the two DNA-binding-domain centroids.

Writes results/tetr.json.  Run from the top of the repository:  python scripts/tetr_analysis.py
"""
import json
from pathlib import Path

import numpy as np

from leverpaths import pdbio
from leverpaths.enm3d import ENM3D

ROOT = Path(__file__).resolve().parent.parent      # the top of the repository
DATA = ROOT / 'data' / 'tetr'
APO, HOLO, OPERATOR = DATA / '4V2F.pdb', DATA / '2TRT.pdb', DATA / '1QPI.pdb'
RC = 9.0
MIN_SEQ_SEP = 5


# --------------------------------------------------------------------- sites
def sites():
    """Pocket residues from the holo structure, DNA-contacting residues from the operator complex."""
    h = pdbio.read_pdb(HOLO, chains='A')
    o = pdbio.read_pdb(OPERATOR, chains='A')
    lig = np.vstack([v for k, v in h['het'].items() if k[0] in ('TAC', 'MG')])
    dna = np.vstack(list(o['nucleic'].values()))
    pocket = sorted({r for _, r in pdbio.residues_near(h['heavy'], lig, cutoff=4.5)})
    dbd = sorted({r for _, r in pdbio.residues_near(o['heavy'], dna, cutoff=4.5)})
    return pocket, dbd


def dimer(struct, path, keep):
    ca = pdbio.apply_operators(struct['ca'], pdbio.biomt(str(path), 2))
    ks = [k for k in sorted(ca, key=lambda kk: (kk[0], kk[2])) if k[2] in keep]
    return (np.array([ca[k] for k in ks]), np.array([k[2] for k in ks]),
            np.array([k[0] for k in ks]))


def build(rc=RC, min_seq_sep=MIN_SEQ_SEP):
    """The network on the apo structure, driven by the measured apo->holo pocket deformation."""
    pocket, dbd = sites()
    a = pdbio.read_pdb(APO, chains='A')
    h = pdbio.read_pdb(HOLO, chains='A')
    common = sorted({k[1] for k in a['ca']} & {k[1] for k in h['ca']})
    Xa, res, cp = dimer(a, APO, common)
    Xh, _, _ = dimer(h, HOLO, common)
    pocket = [r for r in pocket if r in common]
    dbd = [r for r in dbd if r in common]

    springs, k = pdbio.ed_enm(Xa, res, cp, rc=rc)
    net = ENM3D(Xa, springs, k, labels=res)
    net.set_sink_distance(np.where(np.isin(res, dbd) & (cp == 0))[0],
                          np.where(np.isin(res, dbd) & (cp == 1))[0])
    dr = (np.linalg.norm(Xh[springs[:, 0]] - Xh[springs[:, 1]], axis=1)
          - np.linalg.norm(Xa[springs[:, 0]] - Xa[springs[:, 1]], axis=1))
    mask = net.site_springs(np.where(np.isin(res, pocket))[0], min_seq_sep=min_seq_sep)
    net.set_source(mask=mask, weights=-dr)          # rest lengths move to their holo values
    return dict(net=net, res=res, cp=cp, springs=springs, Xa=Xa, Xh=Xh,
                pocket=pocket, dbd=dbd, mask=mask, dr=dr, common=common)


# ----------------------------------------------------------------- phenotypes
def phenotypes():
    import csv
    with open(DATA / 'leander2020_phenotypes.csv') as fh:
        return {int(r['residue']): r['phenotype'] for r in csv.DictReader(fh)}


def auc(score, phen, labels, positive, exclude):
    u = [r for r in score if phen.get(r) in labels and r not in exclude]
    y = np.array([phen[r] == positive for r in u])
    v = np.array([score[r] for r in u])
    if y.sum() == 0 or y.sum() == len(y):
        return float('nan'), 0, len(u)
    rank = v.argsort().argsort() + 1.0
    n1 = y.sum()
    return float((rank[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))), int(n1), len(u)


def per_residue(B):
    """The three per-residue sensitivities and the asymmetry."""
    net = B['net']
    chi_ss = float(net.f @ net.G @ net.f)
    chi_tt = float(net.g @ net.G @ net.g)
    cpl = {r: abs(v) for r, v in net.per_label(net.sensitivity_static()).items()}
    ss = {r: abs(v) for r, v in net.per_label(net.self_sensitivity('source')).items()}
    tt = {r: abs(v) for r, v in net.per_label(net.self_sensitivity('sink')).items()}
    onset = {r: abs(v) for r, v in net.per_label(net.sensitivity_onset()).items()}
    asym = {r: float(np.log10(cpl[r] / tt[r])) for r in cpl if tt[r] > 0 and cpl[r] > 0}
    return cpl, ss, tt, onset, asym, chi_ss, chi_tt


def baselines(B):
    """Contact number, and distance to the nearer DNA-binding domain."""
    res, cp, springs, X = B['res'], B['cp'], B['springs'], B['Xa']
    nsp = {int(r): int(((res[springs[:, 0]] == r) | (res[springs[:, 1]] == r)).sum())
           for r in np.unique(res)}
    dbd_xyz = X[np.isin(res, B['dbd'])]
    dist = {}
    for r in np.unique(res):
        d = np.linalg.norm(X[res == r][:, None, :] - dbd_xyz[None, :, :], axis=2).min()
        dist[int(r)] = float(d)                   # farther from the DBD scores higher: the
                                                  # direction that is predictive here, fitted, so
                                                  # this is a generous baseline
    return nsp, dist


def main():
    B = build()
    net = B['net']
    out = {'structures': {'apo': '4V2F', 'holo': '2TRT', 'operator': '1QPI'},
           'rc': RC, 'min_seq_sep': MIN_SEQ_SEP,
           'n_beads': int(net.N), 'n_springs': int(net.M),
           'n_source_springs': int(B['mask'].sum()),
           'n_common_residues': len(B['common']),
           'pocket': [int(r) for r in B['pocket']], 'dbd': [int(r) for r in B['dbd']]}

    cpl, ss, tt, onset, asym, chi_ss, chi_tt = per_residue(B)
    rho = net.chi / np.sqrt(chi_ss * chi_tt)
    out['chi'] = float(net.chi); out['chi_SS'] = chi_ss; out['chi_TT'] = chi_tt
    out['rho'] = float(rho); out['inv_rho'] = float(1 / abs(rho))

    eS, eT = net.B @ (net.G @ net.f), net.B @ (net.G @ net.g)
    cpl_p = -net.k * eS * eT / net.chi
    ss_p, tt_p = -net.k * eS * eS / chi_ss, -net.k * eT * eT / chi_tt
    out['identity_residual'] = float(
        np.abs(np.abs(cpl_p) - np.sqrt(np.abs(ss_p * tt_p)) / abs(rho)).max())

    D, sumcp = net.onset()
    _, paths = net.shortest_paths(max_paths=200000)
    out['onset_D'] = int(D); out['onset_sum_cp'] = float(sumcp); out['n_paths'] = len(paths)
    out['sum_onset_sens'] = float(net.sensitivity_onset().sum())
    out['sum_static_sens'] = float(net.sensitivity_static().sum())

    # the sink coordinate in the three structures, and the observed change
    def dT(X, res, cp, dbd):
        return float(np.linalg.norm(X[np.isin(res, dbd) & (cp == 0)].mean(0)
                                    - X[np.isin(res, dbd) & (cp == 1)].mean(0)))
    out['dT_apo'] = dT(B['Xa'], B['res'], B['cp'], B['dbd'])
    out['dT_holo'] = dT(B['Xh'], B['res'], B['cp'], B['dbd'])
    out['dT_observed_change'] = out['dT_holo'] - out['dT_apo']
    out['pocket_dr_median'] = float(np.median(B['dr'][B['mask']]))
    out['pocket_dr_mean'] = float(B['dr'][B['mask']].mean())
    out['pocket_fraction_shortening'] = float(np.mean(B['dr'][B['mask']] < 0))

    # how well the predicted displacement matches the observed one
    def kabsch(P, Q):
        Pc, Qc = P - P.mean(0), Q - Q.mean(0)
        V, S, Wt = np.linalg.svd(Pc.T @ Qc)
        R = V @ np.diag([1, 1, np.sign(np.linalg.det(V @ Wt))]) @ Wt
        return Pc @ R + Q.mean(0)
    obs = (kabsch(B['Xh'], B['Xa']) - B['Xa']).ravel()
    u = net.G @ net.f
    out['rmsd_apo_holo'] = float(np.sqrt((obs ** 2).reshape(-1, 3).sum(1).mean()))
    out['overlap_with_observed'] = float(u @ obs / np.linalg.norm(u) / np.linalg.norm(obs))
    w, V = np.linalg.eigh(net.H)
    nz = np.where(w > 1e-8)[0]
    out['best_overlap_n_modes'] = {str(n): float(np.linalg.norm(V[:, nz[:n]].T @ obs)
                                                 / np.linalg.norm(obs))
                                   for n in (1, 3, 5, 10, 20)}

    # phenotypes
    phen = phenotypes()
    excl = sorted(set(B['pocket']) | set(B['dbd']))
    nsp, dist = baselines(B)
    three = ('Dead', 'Broken', 'WT')
    out['auc'] = {}
    for key, sc, labels, pos in [('broken_sink_self', tt, three, 'Broken'),
                                 ('dead_coupling', cpl, three, 'Dead'),
                                 ('dead_onset', onset, three, 'Dead'),
                                 ('dead_contacts', nsp, three, 'Dead'),
                                 ('dead_vs_broken_asym', asym, ('Dead', 'Broken'), 'Dead'),
                                 ('dead_vs_broken_dist', dist, ('Dead', 'Broken'), 'Dead'),
                                 ('dead_vs_broken_contacts', nsp, ('Dead', 'Broken'), 'Dead')]:
        a, n1, n = auc(sc, phen, labels, pos, excl)
        out['auc'][key] = {'auc': a, 'n_positive': n1, 'n_scored': n}

    med = {}
    for lab in ('Dead', 'Broken'):
        v = [asym[r] for r in asym if phen.get(r) == lab and r not in excl]
        med[lab] = {'median_log10_asym': float(np.median(v)), 'n': len(v)}
    out['asym_median'] = med

    # bootstrap: asymmetry against the distance baseline
    rng = np.random.default_rng(0)
    u_ = [r for r in asym if phen.get(r) in ('Dead', 'Broken') and r not in excl]
    y = np.array([phen[r] == 'Dead' for r in u_])
    va = np.array([asym[r] for r in u_]); vd = np.array([dist[r] for r in u_])

    def _auc(v, y):
        rank = v.argsort().argsort() + 1.0
        n1 = y.sum()
        return (rank[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(u_), len(u_))
        if 0 < y[idx].sum() < len(idx):
            diffs.append(_auc(va[idx], y[idx]) - _auc(vd[idx], y[idx]))
    out['bootstrap_asym_minus_dist'] = {
        'mean': float(np.mean(diffs)),
        'ci95': [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        'n_resamples': len(diffs)}

    # does the asymmetry add anything on top of the geometric baseline?
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from sklearn.metrics import roc_auc_score
        feats = {'distance only': np.c_[vd], 'asymmetry only': np.c_[va],
                 'both': np.c_[vd, va]}
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        out['logistic_cv'] = {}
        for name, Xf in feats.items():
            p_ = np.zeros(len(y))
            for tr, te in cv.split(Xf, y):
                mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
                mdl.fit(Xf[tr], y[tr])
                p_[te] = mdl.predict_proba(Xf[te])[:, 1]
            out['logistic_cv'][name] = float(roc_auc_score(y, p_))
    except ImportError:
        out['logistic_cv'] = None

    # robustness to the elastic-network cutoff
    out['cutoff_sweep'] = {}
    for rc in (8.0, 9.0, 10.0, 11.0, 12.4):
        Bc = build(rc=rc)
        cplc, ssc, ttc, onc, asymc, cssc, cttc = per_residue(Bc)
        Dc, sc = Bc['net'].onset()
        exc = sorted(set(Bc['pocket']) | set(Bc['dbd']))
        a_dvb = auc(asymc, phen, ('Dead', 'Broken'), 'Dead', exc)[0]
        a_brk = auc(ttc, phen, three, 'Broken', exc)[0]
        out['cutoff_sweep'][str(rc)] = {
            'n_springs': int(Bc['net'].M), 'chi': float(Bc['net'].chi),
            'rho': float(Bc['net'].chi / np.sqrt(cssc * cttc)),
            'onset_D': int(Dc), 'onset_sum_cp': float(sc),
            'auc_dead_vs_broken_asym': a_dvb, 'auc_broken_sink_self': a_brk}

    out['per_residue'] = {'coupling': {str(k): v for k, v in cpl.items()},
                          'source_self': {str(k): v for k, v in ss.items()},
                          'sink_self': {str(k): v for k, v in tt.items()},
                          'onset': {str(k): v for k, v in onset.items()},
                          'asymmetry': {str(k): v for k, v in asym.items()},
                          'contacts': {str(k): v for k, v in nsp.items()},
                          'neg_distance_to_dbd': {str(k): v for k, v in dist.items()}}

    (ROOT / 'results').mkdir(exist_ok=True)
    with open(ROOT / 'results' / 'tetr.json', 'w') as fh:
        json.dump(out, fh, indent=1)

    print(f"beads {out['n_beads']}  springs {out['n_springs']}  "
          f"source springs {out['n_source_springs']}  common residues {out['n_common_residues']}")
    print(f"chi {out['chi']:+.4f}  chi_SS {out['chi_SS']:.3f}  chi_TT {out['chi_TT']:.3f}  "
          f"rho {out['rho']:+.5f}  1/|rho| {out['inv_rho']:.1f}")
    print(f"identity residual {out['identity_residual']:.1e}")
    print(f"onset D {out['onset_D']}  paths {out['n_paths']}  sum c_p {out['onset_sum_cp']:+.6g}")
    print(f"sum onset sens {out['sum_onset_sens']:.6f} (= D+1 = {out['onset_D']+1}); "
          f"sum static {out['sum_static_sens']:.2e}")
    print(f"d_T apo {out['dT_apo']:.2f} -> holo {out['dT_holo']:.2f} A "
          f"({out['dT_observed_change']:+.2f}); pocket dr median {out['pocket_dr_median']:+.3f} A, "
          f"fraction shortening {out['pocket_fraction_shortening']:.2f}")
    print(f"apo->holo RMSD {out['rmsd_apo_holo']:.2f} A; overlap of the predicted response "
          f"{out['overlap_with_observed']:+.3f}; softest mode alone "
          f"{out['best_overlap_n_modes']['1']:.3f}, 20 modes {out['best_overlap_n_modes']['20']:.3f}")
    print('\nAUCs')
    for k, v in out['auc'].items():
        print(f"  {k:26s} {v['auc']:.2f}  ({v['n_positive']} positives of {v['n_scored']})")
    print(f"\nmedian log10 asymmetry: Dead {med['Dead']['median_log10_asym']:+.2f} "
          f"(n={med['Dead']['n']}), Broken {med['Broken']['median_log10_asym']:+.2f} "
          f"(n={med['Broken']['n']})")
    b = out['bootstrap_asym_minus_dist']
    print(f"asymmetry minus distance baseline: {b['mean']:+.3f} "
          f"[{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]")
    if out.get('logistic_cv'):
        print('\n5-fold cross-validated logistic AUC, Dead vs Broken')
        for k, v in out['logistic_cv'].items():
            print(f"  {k:16s} {v:.2f}")
    print('\ncutoff sweep')
    print(f"  {'rc':>5s} {'springs':>8s} {'chi':>9s} {'rho':>9s} {'D':>2s} {'sum c_p':>11s} "
          f"{'AUC D-v-B':>10s} {'AUC Broken':>10s}")
    for rc, v in out['cutoff_sweep'].items():
        print(f"  {rc:>5s} {v['n_springs']:8d} {v['chi']:+9.4f} {v['rho']:+9.5f} {v['onset_D']:2d} "
              f"{v['onset_sum_cp']:+11.4g} {v['auc_dead_vs_broken_asym']:10.2f} "
              f"{v['auc_broken_sink_self']:10.2f}")
    print(f"\nwrote {ROOT / 'results' / 'tetr.json'}")


if __name__ == '__main__':
    main()
