"""The two TetR figures of the write-up, and the B-factor PDB files.

    python scripts/tetr_figures.py            # after scripts/tetr_analysis.py

Writes figures/fig_tetr.pdf, figures/fig_tetr_struct.pdf and results/tetr_bfac_*.pdb.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, TwoSlopeNorm

import tetr_analysis as T

ROOT = T.ROOT                                      # paths are anchored to the repository, not the cwd

INK, GREY, RED, BLUE = '#222222', '#888888', '#c0392b', '#2060a0'
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
                     'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
                     'font.family': 'serif', 'mathtext.fontset': 'dejavuserif',
                     'savefig.dpi': 400, 'savefig.bbox': 'tight',
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
CUTS = [8.0, 9.0, 10.0, 11.0, 12.4]


def letter(ax, s, dx=-0.16, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold',
            ha='right', va='bottom')


def main():
    phen = T.phenotypes()
    B = T.build()
    cpl, ss, tt, onset, asym, chi_ss, chi_tt = T.per_residue(B)
    nsp, dist = T.baselines(B)
    excl = sorted(set(B['pocket']) | set(B['dbd']))
    res, cp, X = B['res'], B['cp'], B['Xa']

    # ---------------------------------------------------------------- figure 1
    sweep = {}
    for rc in CUTS:
        Bc = T.build(rc=rc)
        c2, s2, t2, o2, a2, _, _ = T.per_residue(Bc)
        n2, d2 = T.baselines(Bc)
        e2 = sorted(set(Bc['pocket']) | set(Bc['dbd']))
        sweep[rc] = dict(
            asym=T.auc(a2, phen, ('Dead', 'Broken'), 'Dead', e2)[0],
            dist=T.auc(d2, phen, ('Dead', 'Broken'), 'Dead', e2)[0],
            brok=T.auc(t2, phen, ('Dead', 'Broken', 'WT'), 'Broken', e2)[0],
            dead=T.auc(c2, phen, ('Dead', 'Broken', 'WT'), 'Dead', e2)[0],
            chi=float(Bc['net'].chi))
        print(f'  rc {rc}: asym {sweep[rc]["asym"]:.2f}  dist {sweep[rc]["dist"]:.2f}')

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35))
    ax = axes[0]
    for key, c, m, lab in [('asym', RED, 'o', 'asymmetry, Dead vs Broken'),
                           ('dist', GREY, 's', 'distance to DBD (baseline)'),
                           ('brok', BLUE, '^', r'$|S^{TT}|$, Broken'),
                           ('dead', '#2e7d32', 'v', r'$|S^{\rm cpl}|$, Dead')]:
        ax.plot(CUTS, [sweep[c_][key] for c_ in CUTS], marker=m, ms=3.4, lw=1.0, color=c, label=lab)
    ax.axhline(0.5, color='0.8', lw=0.6, zorder=0)
    ax.set_xlabel(r'network cutoff $r_c$ (\AA)' if False else 'network cutoff $r_c$ (Å)')
    ax.set_ylabel('AUC'); ax.set_ylim(0.45, 1.0)
    ax.legend(frameon=False, fontsize=6.0, loc='lower right', handlelength=1.4)
    ax.spines[['top', 'right']].set_visible(False); letter(ax, 'a')

    ax = axes[1]
    for lab, c, m in [('Broken', BLUE, 'o'), ('Dead', RED, 's')]:
        sel = [r for r in asym if phen.get(r) == lab and r not in excl]
        ax.scatter([ss[r] for r in sel], [tt[r] for r in sel], s=11, marker=m,
                   facecolor='none', edgecolor=c, lw=0.8, label=f'{lab} (n={len(sel)})')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'source self $|S^{SS}_i|$'); ax.set_ylabel(r'sink self $|S^{TT}_i|$')
    ax.legend(frameon=False, fontsize=7, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False); letter(ax, 'b')

    ax = axes[2]
    u = [r for r in asym if phen.get(r) in ('Dead', 'Broken') and r not in excl]
    y = np.array([phen[r] == 'Dead' for r in u])
    for sc, c, lab, ls in [(asym, RED, 'asymmetry', '-'), (dist, GREY, 'distance to DBD', '--')]:
        v = np.array([sc[r] for r in u])
        o = np.argsort(-v)
        tp = np.cumsum(y[o]) / y.sum(); fp = np.cumsum(~y[o]) / (~y).sum()
        a = T.auc(sc, phen, ('Dead', 'Broken'), 'Dead', excl)[0]
        ax.plot(np.r_[0, fp], np.r_[0, tp], color=c, lw=1.2, ls=ls, label=f'{lab}  {a:.2f}')
    ax.plot([0, 1], [0, 1], color='0.85', lw=0.6)
    ax.set_xlabel('false positive rate'); ax.set_ylabel('true positive rate')
    ax.set_aspect('equal'); ax.legend(frameon=False, fontsize=7, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False); letter(ax, 'c')

    fig.tight_layout(w_pad=1.6)
    (ROOT / 'figures').mkdir(exist_ok=True)
    fig.savefig(ROOT / 'figures' / 'fig_tetr.pdf')
    fig.savefig(ROOT / '.cache_fig_tetr.png', dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------- figure 2
    pk = X[np.isin(res, B['pocket'])].mean(0)
    dA = X[np.isin(res, B['dbd']) & (cp == 0)].mean(0)
    dB = X[np.isin(res, B['dbd']) & (cp == 1)].mean(0)
    uy = pk - 0.5 * (dA + dB); uy /= np.linalg.norm(uy)
    ux = dA - dB; ux -= ux @ uy * uy; ux /= np.linalg.norm(ux)
    uz = np.cross(ux, uy)
    P = np.c_[X @ ux, X @ uy, X @ uz]; P[:, :2] -= P[:, :2].mean(0)

    def panel(ax, val, norm, cmap, title, cblabel, ticks=None):
        segs, cols, dep = [], [], []
        for p in (0, 1):
            idx = np.where(cp == p)[0]
            for a, b in zip(idx[:-1], idx[1:]):
                if res[b] - res[a] != 1:
                    continue
                segs.append(P[[a, b], :2])
                cols.append(0.5 * (val[res[a]] + val[res[b]]))
                dep.append(0.5 * (P[a, 2] + P[b, 2]))
        o = np.argsort(dep)
        segs = [segs[i] for i in o]; cols = np.array(cols)[o]; dep = np.array(dep)[o]
        lw = 2.0 + 1.6 * (dep - dep.min()) / (np.ptp(dep) + 1e-9)
        lc = LineCollection(segs, cmap=cmap, norm=norm, linewidths=lw, capstyle='round')
        lc.set_array(cols); ax.add_collection(lc)
        for rr, m in [(B['pocket'], 'o'), (B['dbd'], 's')]:
            k = np.isin(res, rr)
            ax.scatter(P[k, 0], P[k, 1], s=12, marker=m, facecolor='none',
                       edgecolor=INK, lw=0.7, zorder=5)
        ax.set_aspect('equal')
        ax.set_xlim(P[:, 0].min() - 4, P[:, 0].max() + 4)
        ax.set_ylim(P[:, 1].min() - 4, P[:, 1].max() + 4)
        ax.axis('off'); ax.set_title(title, fontsize=8.5)
        cb = plt.colorbar(lc, ax=ax, fraction=0.040, pad=0.03, ticks=ticks)
        cb.ax.tick_params(labelsize=6, length=2)
        cb.outline.set_linewidth(0.5)
        cb.set_label(cblabel, fontsize=7)
        return lc

    def phenotype_panel(ax, title):
        """The measured phenotypes, drawn the same way, for comparison."""
        col = {'Dead': RED, 'Broken': BLUE, 'WT': '#bbbbbb'}
        segs, cols, dep = [], [], []
        for pp in (0, 1):
            idx = np.where(cp == pp)[0]
            for a, b in zip(idx[:-1], idx[1:]):
                if res[b] - res[a] != 1:
                    continue
                ph = phen.get(int(res[a]))
                segs.append(P[[a, b], :2])
                cols.append(col.get(ph, '#ededed'))
                dep.append(0.5 * (P[a, 2] + P[b, 2]))
        o = np.argsort(dep)
        segs = [segs[i] for i in o]; cols = [cols[i] for i in o]; dep = np.array(dep)[o]
        lw = 2.0 + 1.6 * (dep - dep.min()) / (np.ptp(dep) + 1e-9)
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, capstyle='round'))
        for rr, m in [(B['pocket'], 'o'), (B['dbd'], 's')]:
            k = np.isin(res, rr)
            ax.scatter(P[k, 0], P[k, 1], s=12, marker=m, facecolor='none',
                       edgecolor=INK, lw=0.7, zorder=5)
        ax.set_aspect('equal')
        ax.set_xlim(P[:, 0].min() - 4, P[:, 0].max() + 4)
        ax.set_ylim(P[:, 1].min() - 4, P[:, 1].max() + 4)
        ax.axis('off'); ax.set_title(title, fontsize=8.5)


    pos = lambda d: {k: max(v, 1e-12) for k, v in d.items()}
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.7))
    panel(axes[0, 0], pos(cpl), LogNorm(*np.percentile(list(pos(cpl).values()), [2, 98])),
          'viridis', r'coupling $|S^{\rm cpl}_i|$', 'log scale')
    panel(axes[0, 1], pos(ss), LogNorm(*np.percentile(list(pos(ss).values()), [2, 98])),
          'viridis', r'source self $|S^{SS}_i|$', 'log scale')
    panel(axes[0, 2], pos(tt), LogNorm(*np.percentile(list(pos(tt).values()), [2, 98])),
          'viridis', r'sink self $|S^{TT}_i|$', 'log scale')
    lim = np.percentile(np.abs(list(asym.values())), 98)
    panel(axes[1, 0], asym, TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), 'coolwarm',
          r'asymmetry $\log_{10}|S^{\rm cpl}_i|/|S^{TT}_i|$', 'Broken $\\leftrightarrow$ Dead')
    phenotype_panel(axes[1, 1], 'measured phenotype')
    from matplotlib.lines import Line2D
    ax6 = axes[1, 2]; ax6.axis('off')
    ax6.legend(handles=[Line2D([], [], color=c, lw=2.6, label=l)
                        for l, c in [('Dead', RED), ('Broken', BLUE),
                                     ('tolerant', '#bbbbbb'), ('not scored', '#ededed')]]
                       + [Line2D([], [], marker=m, color='none', mec=INK, mew=0.8, ms=5, label=l)
                          for m, l in [('o', 'tetracycline pocket'), ('s', 'DNA-binding residues')]],
               frameon=False, fontsize=7, loc='upper center', handlelength=1.4,
               borderpad=0.2, labelspacing=0.5, title='(e) phenotype, and the site markers',
               title_fontsize=7)
    ax6.text(0.5, 0.30, 'The C-terminal tail (202\u2013208, top centre) carries\n'
             'almost no strain from either site, so all three\n'
             'magnitudes fall by orders of magnitude there.\n'
             'The ratio in (d) stays large, but it is a ratio of\n'
             'two vanishing numbers and means little.',
             ha='center', va='top', fontsize=6.6, color=GREY,
             transform=ax6.transAxes, linespacing=1.6)
    for a, s in zip(axes.ravel()[:5], 'abcde'):
        letter(a, s, dx=0.02, dy=0.92)
    fig.tight_layout()
    fig.savefig(ROOT / 'figures' / 'fig_tetr_struct.pdf')
    fig.savefig(ROOT / '.cache_fig_tetr_struct.png', dpi=200)
    plt.close(fig)

    # ------------------------------------------------------- B-factor PDB files
    (ROOT / 'results').mkdir(exist_ok=True)
    src = (ROOT / 'data' / 'tetr' / '4V2F.pdb').read_text().splitlines()
    for name, d in [('coupling', cpl), ('sink_self', tt), ('source_self', ss),
                    ('asymmetry', asym)]:
        vals = np.array([v for v in d.values()])
        lo, hi = vals.min(), vals.max()
        out = []
        for line in src:
            if line.startswith(('ATOM', 'HETATM')) and len(line) > 60:
                r = int(line[22:26])
                v = d.get(r)
                b = 0.0 if v is None else 100 * (v - lo) / (hi - lo + 1e-30)
                out.append(line[:60] + f'{b:6.2f}' + line[66:])
            else:
                out.append(line)
        (ROOT / 'results' / f'tetr_bfac_{name}.pdb').write_text('\n'.join(out) + '\n')
    print(f"wrote {ROOT/'figures'}/fig_tetr*.pdf and {ROOT/'results'}/tetr_bfac_*.pdb")


if __name__ == '__main__':
    main()
