"""The six figures of the write-up. Each function takes the results dictionary returned by load_results()
(the JSON files written by scripts/compute.py and scripts/simulate.py) and returns a matplotlib Figure.

    fig_model            Fig. 1  the lever network
    fig_shortest_paths   Fig. 2  the three distinct shortest paths with their stiffnesses and angles
    fig_onset            old Fig. 3 (four panels), kept for reference
    fig_onset_shares     Fig. 2 (d, e): onset of the sink response and onset importance of springs and beads
    fig_sensitivity      Fig. 3  time-resolved stiffness sensitivities
    fig_walks            Fig. 4  the response decomposed by the number of springs crossed
    fig_rc               Fig. 5  RC-circuit (Wheatstone bridge) analogy: unique branch currents, non-unique route splits
    fig_force            Fig. 6  time-resolved spring tensions and the long-time (FDA) limit
    fig_laplace_paths    Fig. 7  (appendix) individual path contributions to the time-dependent response
    fig_decomp           appendix: spring importance under three bookkeepings, and the cancellation each requires"""
import json, os
from fractions import Fraction
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Arc, FancyArrowPatch
from .model import EDGES, coords_A, S_EDGE, T_EDGE, CLASSES

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10', 'DejaVu Serif'], 'mathtext.fontset': 'cm',
    'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False, 'font.size': 9, 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7, 'pdf.fonttype': 42,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03})
TW = 6.5
INK, MUTED, LIGHT = '#0b0b0b', '#898781', '#d6d4cd'
BLUE, GOLD, DGOLD, RED = '#2a78d6', '#eda100', '#b27800', '#e34948'
PURPLE, GREEN, ORANGE, TEAL, LBLUE, LGOLD = '#5b4bd6', '#1aa37a', '#e8693a', '#138a8a', '#2a7bd6', '#f2a900'
XA = coords_A()
COLS = {'source': LBLUE, 'source--hub': TEAL, 'hub--sink': GREEN, 'source--relay': ORANGE, 'relay--sink': LGOLD,
        'hub--relay': PURPLE, 'sink': '0.45'}
LSS = {'hub--sink': (0, (3, 1.5)), 'relay--sink': (0, (3, 1.5))}
lab = lambda c: c.replace('--', '-')
TLAB = r'$t$ (units of $\gamma/\kappa$)'


def load_results(path='results'):
    R = {}
    for name in ('theory', 'walks', 'fda', 'rc', 'langevin', 'laplace', 'decomp'):
        f = os.path.join(path, name + '.json')
        if os.path.exists(f): R[name] = json.load(open(f))
    return R


def save(fig, name, path='figures'):
    os.makedirs(path, exist_ok=True)
    fig.savefig(os.path.join(path, name + '.pdf')); fig.savefig(os.path.join(path, name + '.png'), dpi=220)


def _tag(ax, s): ax.text(-0.02, 1.03, s, transform=ax.transAxes, fontsize=10, va='bottom', ha='right')


# ---------------------------------------------------------------------------------------------- Fig. 1
def fig_model(R=None):
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    ax.set_aspect('equal'); ax.set_xlim(-1.4, 2.35); ax.set_ylim(-1.4, 1.1); ax.axis('off')
    E = len(EDGES)
    cols = [BLUE if e == S_EDGE else GOLD if e == T_EDGE else MUTED for e in range(E)]
    lws = [2.6 if e == S_EDGE else 1.6 if e == T_EDGE else 3.0 for e in range(E)]
    ax.add_collection(LineCollection([[XA[a], XA[b]] for a, b in EDGES], colors=cols, linewidths=lws, zorder=2, capstyle='round'))
    for i, p in enumerate(XA):
        fc = BLUE if i < 2 else GOLD if i > 4 else 'white'
        ax.scatter(*p, s=190, facecolor=fc, edgecolor=INK, linewidth=1.2, zorder=5)
        ax.text(*p, str(i + 1), ha='center', va='center', fontsize=7.5, zorder=6, color='white' if i < 2 else INK)
    ax.text(-1.12, 0, 'source', rotation=90, ha='center', va='center', color=BLUE, fontsize=10)
    ax.text(2.13, 0, 'sink', rotation=90, ha='center', va='center', color=DGOLD, fontsize=10)
    ax.text(0.0, -0.2, 'hub', ha='center', va='top', fontsize=8, color=INK)
    ax.text(0.5, 0.98, 'upper relay', ha='center', va='bottom', fontsize=8); ax.text(0.5, -0.98, 'lower relay', ha='center', va='top', fontsize=8)
    ax.text(-0.76, 0.0, r'$d_S$', fontsize=9, va='center'); ax.text(1.79, 0.0, r'$d_T$', fontsize=9, va='center', ha='right')
    ax.text(0.5, -1.32, r'stiffness: arms $10\kappa$, source $\kappa$, sink $0.1\kappa$', fontsize=8, color=MUTED, ha='center')
    a_ = np.degrees(np.arctan2(XA[5][1] - XA[3][1], XA[5][0] - XA[3][0]))
    ax.text(1.22, 0.905, 'upper arm', fontsize=8, color=MUTED, rotation=a_, ha='center', va='center', style='italic', rotation_mode='anchor')
    ax.text(1.22, -0.905, 'lower arm', fontsize=8, color=MUTED, rotation=-a_, ha='center', va='center', style='italic', rotation_mode='anchor')
    EDGE_LAB = [((0, 3), 'source-relay', 0.5, +1), ((1, 4), 'source-relay', 0.5, -1), ((0, 2), 'source-hub', 0.5, +1),
                ((1, 2), 'source-hub', 0.5, -1), ((2, 3), 'hub-relay', 0.42, -1), ((2, 4), 'hub-relay', 0.42, +1),
                ((3, 5), 'relay-sink', 0.5, -1), ((4, 6), 'relay-sink', 0.5, +1), ((2, 5), 'hub-sink', 0.6, +1), ((2, 6), 'hub-sink', 0.6, -1)]
    for (a, b), txt, fr, side in EDGE_LAB:
        d = XA[b] - XA[a]; ang = np.degrees(np.arctan2(d[1], d[0]))
        ang = ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang
        nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        ax.text(*(XA[a] + fr * d + side * 0.085 * nrm), txt, fontsize=6.3, color=INK, rotation=ang, rotation_mode='anchor',
                ha='center', va='center', zorder=6)
    return fig


# ---------------------------------------------------------------------------------------------- Fig. 2
def fig_shortest_paths(R=None, axs=None):
    unit = lambda v: v / np.linalg.norm(v); P = lambda i: XA[i - 1]
    ang = lambda v: np.degrees(np.arctan2(v[1], v[0]))
    r12 = unit(P(1) - P(2)); f = {1: -r12, 2: r12}; r67 = unit(P(6) - P(7)); g = {6: r67, 7: -r67}
    paths = [((1, 3, 7), (2, 3, 6)), ((1, 3, 6), (2, 3, 7)), ((1, 4, 6), (2, 5, 7))]
    th = lambda c: np.degrees(np.arccos(np.clip(c, -1, 1)))
    fmt = lambda x: r'$%.0f^\circ$' % x if abs(x - round(x)) < 0.05 else r'$%.1f^\circ$' % x

    def arc(ax, c, u, v, rad, lpos, label):
        a, b = ang(u), ang(v)
        t1, t2 = (a, a + (b - a) % 360) if (b - a) % 360 <= 180 else (b, b + (a - b) % 360)
        ax.add_patch(Arc(c, 2 * rad, 2 * rad, theta1=t1, theta2=t2, color=INK, lw=0.9, zorder=7))
        ax.text(*(c + np.array(lpos)), label, fontsize=7, color=INK, ha='center', va='center', zorder=8)

    def arrow(ax, start, vec, col):
        ax.annotate('', xy=start + vec, xytext=start, arrowprops=dict(arrowstyle='-|>', color=col, lw=1.4, mutation_scale=8,
                                                                    shrinkA=0, shrinkB=0), zorder=6)
    LPOS = {(1, 3, 7): [(0.32, -0.42), (0.36, -0.33), (0.47, -0.16)], (1, 3, 6): [(0.32, -0.42), (0.58, 0.01), (0.45, 0.16)],
            (1, 4, 6): [(0.5, -0.13), (0.55, 0.17), (0.45, 0.13)]}
    alone = axs is None
    if alone: fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
    RB = 0.15                                        # bead radius in data units
    for k, (ax, (p, mirror)) in enumerate(zip(axs, paths)):
        ax.set_aspect('equal'); ax.set_xlim(-1.35, 2.75); ax.set_ylim(-1.5, 1.35); ax.axis('off')
        pe = {tuple(sorted(e)) for e in zip(p[:-1], p[1:])}
        ax.add_collection(LineCollection([[P(a + 1), P(b + 1)] for a, b in EDGES if (a + 1, b + 1) not in pe],
                                         colors=LIGHT, linewidths=1.2, zorder=1))
        for a, b in zip(p[:-1], p[1:]):
            m = (P(a) + P(b)) / 2; d = unit(P(b) - P(a)); n = np.array([-d[1], d[0]])
            ax.plot(*zip(P(a), P(b) - (RB + 0.08) * d), color=RED, lw=2.6, zorder=3, solid_capstyle='butt')
            ax.annotate('', xy=P(b) - RB * d, xytext=P(b) - (RB + 0.2) * d,     # arrowhead just before the next bead
                        arrowprops=dict(arrowstyle='-|>', color=RED, lw=0, mutation_scale=11, shrinkA=0, shrinkB=0), zorder=4)
            side = 1 if n @ (m - np.array([0.55, 0])) > 0 else -1
            if (a, b) in ((4, 6), (1, 3)): side = -side
            ax.text(*(m + side * 0.2 * n), r'$\kappa_{\rm arm}$', fontsize=7.5, color=RED, ha='center', va='center', zorder=8)
        for i, x in enumerate(XA):
            fc = BLUE if i < 2 else GOLD if i > 4 else 'white'; on = (i + 1) in p
            ax.scatter(*x, s=120 if on else 80, facecolor=fc, edgecolor=INK if on else MUTED, lw=1.0, zorder=5)
            ax.text(*x, str(i + 1), fontsize=7, ha='center', va='center', zorder=6, color='white' if i < 2 else INK)
        p0, p1, p2 = p; u1 = unit(P(p1) - P(p0)); u2 = unit(P(p2) - P(p1))
        R0 = 0.14                                    # bead radius in data units: arrows start at the bead edge
        s0, s2 = P(p0) + R0 * unit(f[p0]), P(p2) + R0 * unit(g[p2])
        arrow(ax, s0, 0.41 * f[p0], BLUE)
        ax.text(*(s0 + 0.41 * f[p0] + np.array([-0.2, 0.02])), r'$\mathbf{f}_{%d}$' % p0, fontsize=8, color=BLUE, ha='center', va='center')
        arrow(ax, s2, 0.36 * g[p2], DGOLD)
        ax.text(*(s2 + 0.36 * g[p2] + np.array([0.08, 0.04 * np.sign(g[p2][1])])), r'$\partial d_T/\partial\mathbf{r}_{%d}$' % p2,
                fontsize=7.5, color=DGOLD, ha='left', va='center')
        for c, u in ((P(p1), u1), (P(p2), u2)): ax.plot(*zip(c, c + 0.42 * u), color=MUTED, lw=0.8, ls=(0, (2, 1.5)), zorder=2)
        c1, c2, c3 = u1 @ f[p0], u2 @ u1, g[p2] @ u2; L = LPOS[p]
        arc(ax, P(p0), f[p0], u1, 0.26, L[0], fmt(th(c1))); arc(ax, P(p1), u1, u2, 0.34, L[1], fmt(th(c2)))
        arc(ax, P(p2), u2, g[p2], 0.22, L[2], fmt(th(c3)))
        ax.set_title(r'$%d\to%d\to%d$' % p + '   (mirror: ' + r'$%d\to%d\to%d$' % mirror + ')', fontsize=9, pad=2)
        dg = lambda c: ('%.0f' if abs(th(c) - round(th(c))) < 0.05 else '%.1f') % th(c)
        ax.text(0.7, -1.4, r'$c_p=\kappa_{\rm arm}^2\kappa_S\,\cos%s^\circ\cos%s^\circ\cos%s^\circ=%.2f$' % (dg(c1), dg(c2), dg(c3), 100 * c1 * c2 * c3),
                fontsize=7.2, ha='center', va='center')
        _tag(ax, '(%s)' % 'abc'[k])
    if alone:
        fig.subplots_adjust(wspace=0.02, left=0.03, right=0.99, top=0.9, bottom=0.02)
        return fig


# ---------------------------------------------------------------------------------------------- Fig. 3
def _panel_onset(ax, R, tag=None):
    T, L = R['theory'], R['langevin']; D = T['D']; coef = T['coef']; a_corr = T['correction_slope']
    t = np.array(T['t']); lin = np.array(T['response'])
    o1, f1 = L['onset'], L['full']
    tl = np.concatenate([o1['t'], [x for x in f1['t'] if x >= 0.05]])
    ml = np.concatenate([o1['dd'], [y for x, y in zip(f1['t'], f1['dd']) if x >= 0.05]])
    ax.loglog(t, lin, color='k', lw=1.2, label='linear response (exact)')
    ax.loglog(tl[::2], ml[::2], 's', ms=2.4, color=PURPLE, label=r'ENM, Langevin ($k_\mathrm{B}T=10^{-3}$)')
    tt = t[t < 0.2]; ax.loglog(tt, coef * tt ** (D + 1), '--', color=TEAL, lw=1.2, label=r'shortest paths, $t^{%d}$' % (D + 1))
    ax.axhline(T['chi'], color='0.6', lw=0.7, ls=':'); ax.text(1.3e-3, T['chi'] * 1.4, r'$\chi$', color='0.4', fontsize=8)
    for x, lb, yl, sx, ha in ((1 / T['mu_max'], r'$\gamma/\mu_{\max}$', 2e-3, 0.87, 'right'), (1 / T['mu_min'], r'$\gamma/\mu_{\min}$', 1e-4, 1.15, 'left')):
        ax.axvline(x, color='0.8', lw=0.6, zorder=0); ax.text(x * sx, yl, lb, fontsize=6.5, color='0.4', rotation=90, va='bottom', ha=ha)
    ax.set_xlim(4e-4, 80); ax.set_ylim(1e-9, 4); ax.set_xlabel(TLAB); ax.set_ylabel(r'$\langle\delta d_T(t)\rangle/\lambda$')
    ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1.05, 0.0), fontsize=6, handlelength=1.4)
    ax.spines[['top', 'right']].set_visible(False); _tag(ax, tag) if tag else None


def _panel_ratio(ax, R, tag=None):
    T, L = R['theory'], R['langevin']; D = T['D']; coef = T['coef']; a_corr = T['correction_slope']
    t = np.array(T['t']); lin = np.array(T['response'])
    o1, f1 = L['onset'], L['full']
    tt = t[(t >= 1e-3) & (t <= 0.05)]
    ax.semilogx(tt, np.interp(tt, t, lin) / (coef * tt ** (D + 1)), color='k', lw=1.2, label='linear response (exact)')
    ot, om = np.array(o1['t']), np.array(o1['dd'])
    ax.semilogx(ot, om / (coef * ot ** (D + 1)), 's', ms=2.4, color=PURPLE, label='ENM, Langevin')
    ax.semilogx(tt, 1 - a_corr * tt, ':', color=TEAL, lw=1.0, label=r'$1-%.1f\,t$' % a_corr)
    ax.axhline(1, color='0.75', lw=0.6, zorder=0); ax.set_xlabel(TLAB); ax.set_ylabel(r'$\langle\delta d_T\rangle\,/\,(\lambda\,c\,t^{3})$')
    ax.set_ylim(0.55, 1.05); ax.legend(frameon=False, loc='lower left', fontsize=6, handlelength=1.4)
    ax.spines[['top', 'right']].set_visible(False); _tag(ax, tag) if tag else None


def _panel_shares(ax, R, tag=None):
    T, L = R['theory'], R['langevin']; D = T['D']; coef = T['coef']; a_corr = T['correction_slope']
    t = np.array(T['t']); lin = np.array(T['response'])
    o1, f1 = L['onset'], L['full']
    sh = np.array(T['share']); nodesh = np.array(T['bead_share'])
    wid = lambda v: np.maximum(0.8, 8 * np.abs(v) / np.abs(v).max())
    for e, (a, b) in enumerate(EDGES):
        ax.plot(*zip(XA[a], XA[b]), color=TEAL if sh[e] > 1e-9 else '0.75', lw=wid(sh)[e], solid_capstyle='butt', zorder=1)
    for i, p in enumerate(XA):
        fc = plt.get_cmap('BuGn')(0.1 + 0.75 * nodesh[i]); ax.add_patch(plt.Circle(p, .22, fc=fc, ec='k', lw=1.0, zorder=3))
        dark = 0.299 * fc[0] + 0.587 * fc[1] + 0.114 * fc[2] < 0.55
        ax.text(*p, f'{nodesh[i]:.2f}', ha='center', va='center', fontsize=7, zorder=4, color='w' if dark else 'k')
        d = p - XA[2] if i != 2 else np.array([0.0, -1.0]); d = d / np.linalg.norm(d)
        ax.text(*(p + 0.36 * d), str(i + 1), fontsize=7, color='0.3', ha='center', va='center')
    ax.set_xlim(-1.4, 2.35); ax.set_ylim(-1.25, 1.25); ax.set_aspect('equal'); ax.axis('off')
    ax.text(0.5, -0.04, r'width, bead: share of the $t^3$ onset', transform=ax.transAxes, ha='center', va='top', fontsize=7.5, color='0.35')
    _tag(ax, tag) if tag else None


def _panel_tsens(ax, R, tag=None):
    T, L = R['theory'], R['langevin']; D = T['D']; coef = T['coef']; a_corr = T['correction_slope']
    t = np.array(T['t']); lin = np.array(T['response'])
    o1, f1 = L['onset'], L['full']
    tg = np.array(T['tgrid']); ts_ = np.array(T['tsens'])
    for c, colr in COLS.items():
        e = CLASSES[c]
        ax.semilogx(tg, ts_[e], color=colr, lw=1.2, ls=LSS.get(c, '-'), label=lab(c))
        ax.plot(tg[0] * 0.6, T['pred_logsens'][e], marker='>', color=colr, ms=4, clip_on=False)
        ax.plot(tg[-1] * 1.7, T['static_logsens'][e], marker='<', color=colr, ms=4, clip_on=False)
    st = np.array(o1['t'])
    for c, v in o1['sens'].items(): ax.semilogx(st[::3], np.array(v)[::3], 's', ms=2.4, color=COLS[c], mec='k', mew=0.3, zorder=5)
    ax.axhline(0, color='0.8', lw=0.6, zorder=0); ax.set_xlabel(TLAB); ax.set_ylabel(r'$\partial\ln\langle\delta d_T\rangle/\partial\ln\kappa_{ij}$')
    ax.set_xlim(tg[0] * 0.45, tg[-1] * 2.3); ax.set_ylim(-1.12, 1.08)
    ax.legend(frameon=False, loc='lower left', fontsize=6, handlelength=1.5, labelspacing=0.2)
    ax.spines[['top', 'right']].set_visible(False); _tag(ax, tag) if tag else None


def fig_onset(R):
    """Original four-panel Fig. 3 (kept for reference): onset, ratio to the onset law, shares, sensitivities."""
    fig, axs = plt.subplots(2, 2, figsize=(TW, 4.9), gridspec_kw={'hspace': 0.5, 'wspace': 0.38})
    _panel_onset(axs[0, 0], R, '(a)'); _panel_ratio(axs[0, 1], R, '(b)')
    _panel_shares(axs[1, 0], R, '(c)'); _panel_tsens(axs[1, 1], R, '(d)')
    return fig


def fig_onset_shares(R):
    """Bottom row of Fig. 2: onset of the sink response (d) and onset importance of springs and beads (e)."""
    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.45), gridspec_kw={'wspace': 0.38})
    _panel_onset(axs[0], R, '(d)'); _panel_shares(axs[1], R, '(e)')
    return fig


def fig_paths_onset(R):
    """Fig. 2: the three distinct shortest paths (a-c), the onset of the sink response (d), onset importance (e)."""
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 6, height_ratios=[2.0, 2.6], hspace=0.28, wspace=0.6, left=0.06, right=0.99, top=0.95, bottom=0.07)
    top = [fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(3)]
    fig_shortest_paths(R, axs=top)
    _panel_onset(fig.add_subplot(gs[1, 0:3]), R, '(d)'); _panel_shares(fig.add_subplot(gs[1, 3:6]), R, '(e)')
    return fig


TSENS_TIMES = (0.03, 0.1, 0.3, 1.0, 3.0, 30.0)


def _panel_tsens_network(ax, vals, norm, cmap, lw=4.8, bead_s=46):
    """The lever coloured by a per-spring quantity; source and sink springs grey dashed."""
    arms = [e for e in range(len(EDGES)) if e not in (S_EDGE, T_EDGE)]
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_xlim(-1.25, 2.25); ax.set_ylim(-1.28, 1.28)
    ax.add_collection(LineCollection([[XA[a], XA[b]] for a, b in (EDGES[S_EDGE], EDGES[T_EDGE])],
                                     colors=LIGHT, linewidths=1.3, linestyles=(0, (2.5, 1.8)), zorder=1))
    ax.add_collection(LineCollection([[XA[EDGES[e][0]], XA[EDGES[e][1]]] for e in arms],
                                     colors=[cmap(norm(vals[e])) for e in arms],
                                     linewidths=lw, zorder=2, capstyle='round'))
    for i, p in enumerate(XA):
        ax.scatter(*p, s=bead_s, facecolor='white', edgecolor=INK, linewidth=0.7, zorder=5)


def fig_sensitivity(R):
    """Fig. 3: (a) time-resolved stiffness sensitivities, (b) the same on the network at six times."""
    import matplotlib.colors as mcolors
    from matplotlib import gridspec
    from . import theory

    fig = plt.figure(figsize=(TW, 5.5))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.34], hspace=0.28, figure=fig)
    ax = fig.add_subplot(gs[0])
    _panel_tsens(ax, R)
    _tag(ax, 'a')

    gs2 = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[1], wspace=0.02, hspace=0.26)
    ts = np.array(TSENS_TIMES)
    St = theory.time_sensitivity(ts)
    y = theory.response(ts); chi = theory.chi()
    try:
        norm = mcolors.AsinhNorm(linear_width=0.03, vmin=-0.38, vmax=0.38)
    except AttributeError:                      # matplotlib < 3.6
        norm = mcolors.SymLogNorm(linthresh=0.03, vmin=-0.38, vmax=0.38, base=10)
    cmap = plt.get_cmap('RdBu_r')
    axes = []
    for j, t in enumerate(ts):
        a = fig.add_subplot(gs2[j // 3, j % 3]); axes.append(a)
        _panel_tsens_network(a, St[:, j], norm, cmap)
        a.text(0.5, 1.13, rf'$t={t:g}$', ha='center', va='center', fontsize=7, color=INK)
        pct = 100 * y[j] / chi
        a.text(0.5, -1.13, (f'{pct:.0f}' if pct >= 1 else f'{pct:.1f}') + '% of final',
               ha='center', va='center', fontsize=6, color=MUTED)
        if j == 0:
            _tag(a, 'b')
    ticks = [-0.3, -0.1, -0.03, 0, 0.03, 0.1, 0.3]
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                      fraction=0.022, pad=0.012, shrink=0.80, ticks=ticks)
    cb.ax.set_yticklabels([f'{v:g}' for v in ticks], fontsize=6)
    cb.set_label(r'$\partial\ln\langle\delta d_T(t)\rangle/\partial\ln\kappa_{ij}$', fontsize=7)
    cb.outline.set_visible(False)
    return fig


# ---------------------------------------------------------------------------------------------- Fig. 4
def fig_walks(R):
    W = R['walks']; th = np.array(W['t']); ex = np.array(W['exact']); last = [k for k in W['groups'] if k.startswith('65')][0]
    GC = {'2': TEAL, '3': ORANGE, '4': LBLUE, '5-8': LGOLD, '9-16': PURPLE, '17-32': GREEN, '33-64': '0.55', last: '0.8'}
    GLB = {'2': r'$D=2$ (shortest)', '3': r'$D=3$', '4': r'$D=4$', '5-8': r'$D=5$-$8$', '9-16': r'$D=9$-$16$',
           '17-32': r'$D=17$-$32$', '33-64': r'$D=33$-$64$', last: r'$D>64$'}
    fig, axs = plt.subplots(1, 3, figsize=(TW, 2.45), gridspec_kw={'wspace': 0.5, 'width_ratios': [1, 1, 0.95]})
    ax = axs[0]; ax.loglog(th, ex, color='k', lw=1.4, label='total')
    for kk, cc in GC.items():
        v = np.abs(np.array(W['groups'][kk])); v[v < 1e-30] = np.nan; ax.loglog(th, v, color=cc, lw=1.1)
    ax.set_ylim(1e-10, 3); ax.set_xlim(th[0], th[-1]); ax.set_xlabel(TLAB); ax.set_ylabel(r'$|\langle\delta d_T(t)\rangle_D|/\lambda$')
    ax.spines[['top', 'right']].set_visible(False); _tag(ax, '(a)')
    ax = axs[1]; ax.semilogx(th, ex, color='k', lw=1.4, label='total')
    for kk, cc in GC.items(): ax.semilogx(th, W['groups'][kk], color=cc, lw=1.1, label=GLB[kk])
    ax.axhline(0, color='0.8', lw=0.6, zorder=0); ax.set_xlim(1e-2, th[-1]); ax.set_xlabel(TLAB)
    ax.set_ylabel(r'$\langle\delta d_T(t)\rangle_D/\lambda$')
    ax.legend(frameon=False, loc='upper left', fontsize=5.8, handlelength=1.3, labelspacing=0.15)
    ax.spines[['top', 'right']].set_visible(False); _tag(ax, '(b)')
    ax = axs[2]; sp = W['shortest_paths']; tot2 = np.array(W['groups']['2'])
    T = R.get('theory'); onset_share = {}
    if T:
        for p, c, _ in T['paths']: onset_share['-'.join(map(str, p))] = c / T['path_sum']
    for key, lb, cc, ls in (('1-3-7', r'$1\to3\to7$ (hub, crossed)', GREEN, '-'), ('1-3-6', r'$1\to3\to6$ (hub)', TEAL, '--'),
                            ('1-4-6', r'$1\to4\to6$ (relay)', ORANGE, '-')):
        v = np.array(sp[key]); ok = tot2 > 1e-14
        ax.semilogx(th[ok], v[ok] / tot2[ok], color=cc, lw=1.3, ls=ls, label=lb)
        if key in onset_share: ax.plot(th[0] * 0.6, onset_share[key], '>', color=cc, ms=4, clip_on=False)
    ax.set_xlim(th[0] * 0.45, th[-1]); ax.set_ylim(0, 0.37); ax.set_xlabel(TLAB)
    ax.set_ylabel(r'share of $\langle\delta d_T(t)\rangle_2$ (per path)')
    ax.legend(frameon=False, loc='upper right', bbox_to_anchor=(1.06, 1.02), fontsize=5.8, handlelength=1.6, labelspacing=0.15)
    ax.spines[['top', 'right']].set_visible(False); _tag(ax, '(c)')
    return fig


# ---------------------------------------------------------------------------------------------- Fig. 5
def fig_rc(R):
    C = R['rc']; POS = {'S': np.array([0.0, 0.0]), 'A': np.array([1.0, 0.75]), 'B': np.array([1.0, -0.75]), 'T': np.array([2.0, 0.0])}
    EDG = [('S', 'A'), ('S', 'B'), ('A', 'T'), ('B', 'T'), ('A', 'B')]
    cur = {tuple(k.split('-')): v for k, v in C['currents'].items()}

    def FR(x):
        f = Fraction(x).limit_denominator(12)
        return '0' if f == 0 else (str(f.numerator) if f.denominator == 1 else f'{f.numerator}/{f.denominator}')

    def resistor(ax, p, q, color='k', lw=1.1, n=6, amp=0.06, frac=0.5):
        d = q - p; u = d / np.linalg.norm(d); nrm = np.array([-u[1], u[0]]); a0, a1 = 0.5 - frac / 2, 0.5 + frac / 2
        pts = [p, p + a0 * d] + [p + (a0 + (a1 - a0) * k / (2 * n)) * d + (amp if k % 2 else -amp) * nrm for k in range(1, 2 * n)] + [p + a1 * d, q]
        pts = np.array(pts); ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_joinstyle='miter', zorder=1)

    def circuit(ax, title, flows=None):
        for a, b in EDG: resistor(ax, POS[a], POS[b], color='0.25' if flows is None else '0.7')
        for k, p in POS.items():
            ax.add_patch(plt.Circle(p, 0.09, fc='w', ec='k', lw=1.0, zorder=4)); ax.text(*p, k, ha='center', va='center', fontsize=8, zorder=5)
        ax.plot([-0.45, -0.1], [0, 0], color='k', lw=1.0); ax.add_patch(plt.Circle((-0.5, 0), 0.07, fc='w', ec='k', lw=1.0))
        ax.text(-0.5, 0.0, '+', ha='center', va='center', fontsize=6); ax.text(-0.5, 0.13, r'$V_0$', ha='center', fontsize=7.5)
        resistor(ax, POS['T'] + [0.09, 0], POS['T'] + [0.5, 0], lw=1.0, n=3, amp=0.04, frac=0.6)
        ax.plot([2.5, 2.5], [-0.07, 0.07], color='k', lw=1.0); ax.plot([2.54, 2.54], [-0.045, 0.045], color='k', lw=1.0); ax.text(2.3, 0.1, r'$R_L$', fontsize=7)
        if flows is None:
            for e, i_ in cur.items():
                p, q = POS[e[0]], POS[e[1]]
                if i_ < 0: p, q = q, p
                m = (p + q) / 2; u = (q - p) / np.linalg.norm(q - p); nrm = np.array([-u[1], u[0]])
                off = 0.22 if e == ('A', 'B') else 0.2
                side = 1 if e in (('S', 'A'), ('A', 'T')) else -1 if e in (('S', 'B'), ('B', 'T')) else 1
                ax.add_patch(FancyArrowPatch(m - 0.16 * u + side * off * nrm, m + 0.16 * u + side * off * nrm, arrowstyle='-|>',
                                             mutation_scale=7, color=PURPLE, lw=1.0, zorder=3))
                ax.text(*(m + side * (off + 0.13) * nrm + (np.array([0.16, 0]) if e == ('A', 'B') else 0)), FR(abs(i_)),
                        ha='center', va='center', fontsize=7.5, color=PURPLE)
        else:
            cols = {'S-A-T': TEAL, 'S-B-T': LBLUE, 'S-A-B-T': ORANGE, 'S-B-A-T': LGOLD}
            for r, fl in flows.items():
                if fl < 1e-9: continue
                Pp = np.array([POS[x] for x in r.split('-')])
                shift = {'S-A-B-T': np.array([0.06, 0]), 'S-B-A-T': np.array([-0.06, 0])}.get(r, np.array([0, 0.07 if r == 'S-A-T' else -0.07]))
                ax.plot(Pp[:, 0] + shift[0], Pp[:, 1] + shift[1], color=cols[r], lw=1.2 + 9 * fl, alpha=0.75, solid_capstyle='round', zorder=2)
            items = ['$' + r.replace('-', r'\to ') + '$: ' + FR(fl) for r, fl in flows.items()]
            ax.text(1.0, -1.08, '   '.join(items[:2]) + '\n' + '   '.join(items[2:]), ha='center', va='top', fontsize=6.3, linespacing=1.4)
        ax.set_xlim(-0.6, 2.6); ax.set_ylim(-1.3, 1.05); ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title, fontsize=8.5)

    fig, axs = plt.subplots(1, 3, figsize=(TW, 2.3), gridspec_kw={'wspace': 0.12})
    circuit(axs[0], 'branch currents (unique)'); circuit(axs[1], 'route split 1', C['route_splits'][0])
    circuit(axs[2], 'route split 2 (same currents)', C['route_splits'][1])
    fig.canvas.draw()
    pa, pb = axs[0].get_position(), axs[1].get_position()
    fig.text(pa.x0 - 0.05, pa.y1 + 0.03, '(a)', fontsize=10, va='bottom'); fig.text(pb.x0 - 0.03, pa.y1 + 0.03, '(b)', fontsize=10, va='bottom')
    return fig


# ---------------------------------------------------------------------------------------------- Fig. 6
def fig_force(R):
    T, L, F = R['theory'], R['langevin'], R['fda']
    tg = np.array(T['tension_t']); lin = np.array(T['tension']); sd = T['spring_distance']
    o1, f1 = L['onset'], L['full']; keep = np.array(f1['t']) >= 0.05
    tlg = np.concatenate([o1['t'], np.array(f1['t'])[keep]]); lg = np.concatenate([o1['dtau'], np.array(f1['dtau'])[keep]])
    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.55), gridspec_kw={'wspace': 0.42})
    ax = axs[0]
    for c, colr in COLS.items():
        e = CLASSES[c]
        ax.loglog(tg, np.abs(lin[:, e]), color=colr, lw=1.2, ls=LSS.get(c, '-'), label=lab(c) + (r' ($m=%d$)' % sd[e] if c != 'source' else ''))
        ax.loglog(tlg[::2], np.abs(lg[::2, e]), 's', ms=2.2, color=colr, mec='k', mew=0.25, zorder=5)
    for p_, y0 in ((1, 4e-5), (2, 3e-9), (3, 1.2e-13)):      # guide lines, labeled at their right end
        tt = np.array([1.2e-4, 4.5e-4]); ax.loglog(tt, y0 * (tt / 1.2e-4) ** p_, color='0.35', lw=0.7)
        ax.text(tt[1] * 1.15, y0 * (tt[1] / 1.2e-4) ** p_, r'$\propto t^{%d}$' % p_, fontsize=7, color='0.3', va='center', ha='left')
    ax.set_xlabel(TLAB); ax.set_ylabel(r'$|\langle\delta F_{ij}(t)\rangle|/\lambda$'); ax.set_ylim(5e-15, 3); ax.set_xlim(1e-4, 60)
    ax.legend(frameon=False, loc='lower right', fontsize=5.8, handlelength=1.4, labelspacing=0.15)
    ax.spines[['top', 'right']].set_visible(False); _tag(ax, '(a)')
    ax = axs[1]; fi = L['finite']; tf = np.array(fi['t']); dt_ = np.array(fi['dtau']); linst = np.array(F['lin'])
    FB = np.array(F['full_per_lambda']['0.4'])
    for c, colr in COLS.items():
        e = CLASSES[c]
        ax.semilogx(tf, dt_[:, e], color=colr, lw=1.2, ls=LSS.get(c, '-')); ax.semilogx(tg, lin[:, e], color=colr, lw=0.6, ls=':')
        ax.plot(tf[-1] * 1.6, linst[e], marker='<', color=colr, ms=4, clip_on=False)
        ax.plot(tf[-1] * 2.6, FB[e], marker='D', color=colr, mec='k', mew=0.3, ms=3, clip_on=False)
    ax.axhline(0, color='0.8', lw=0.6, zorder=0); ax.set_xlabel(TLAB); ax.set_ylabel(r'$\langle\delta F_{ij}(t)\rangle/\lambda$')
    ax.set_xlim(3e-3, 200); ax.spines[['top', 'right']].set_visible(False); _tag(ax, '(b)')
    return fig


# ---------------------------------------------------------------------------------------------- Appendix figure
def fig_laplace_paths(R):
    """Time courses of individual path contributions R_p(t) (path expansion of the time-dependent response)."""
    P_ = R['laplace']; t = np.array(P_['t']); Rp = np.array(P_['R']); ex = np.array(P_['exact'])
    key = lambda p: '-'.join(map(str, p)); idx = {key(p): i for i, p in enumerate(P_['paths'])}
    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.6), gridspec_kw={'wspace': 0.38})
    ax = axs[0]; ax.loglog(t, ex, color='k', lw=1.5, label='total (all 82 paths)')
    for k_, lb, cc in (('1-3-7', r'$1\to3\to7$', GREEN), ('1-3-6', r'$1\to3\to6$', TEAL), ('1-4-6', r'$1\to4\to6$', ORANGE),
                       ('1-2-5-7', r'$1\to2\to5\to7$', PURPLE)):
        v = Rp[idx[k_]]
        ax.loglog(t, np.where(v > 0, v, np.nan), color=cc, lw=1.2, label=lb)
        ax.loglog(t, np.where(v < 0, -v, np.nan), color=cc, lw=1.2, ls='--')
    tt = np.array([10, 100]); ax.loglog(tt, 0.005 * tt, color='0.4', lw=0.8); ax.text(25, 0.035, r'$\propto t$', fontsize=7.5, color='0.3')
    ax.set_xlim(t[0], t[-1]); ax.set_ylim(1e-9, 60); ax.set_xlabel(TLAB); ax.set_ylabel(r'$|R_p(t)|$ (dashed: negative)')
    ax.legend(frameon=False, loc='lower right', fontsize=6.3, handlelength=1.6, labelspacing=0.2)
    ax.spines[['top', 'right']].set_visible(False); _tag(ax, '(a)')
    ax = axs[1]; ratio = np.abs(Rp).sum(0) / np.abs(ex)
    ax.loglog(t, ratio, color='k', lw=1.4); ax.axhline(1, color='0.8', lw=0.6, zorder=0)
    ax.set_xlim(t[0], t[-1]); ax.set_xlabel(TLAB); ax.set_ylabel(r'$\sum_p|R_p(t)|\,/\,|\langle\delta d_T(t)\rangle/\lambda|$')
    ax.spines[['top', 'right']].set_visible(False); _tag(ax, '(b)')
    return fig


# ---------------------------------------------------------------------------------------------- appendix: decompositions
def fig_decomp(R):
    """Spring importance from walks (a), from self-avoiding skeleton paths (b), stiffness sensitivity (c), and the
    cancellation required by each bookkeeping (d)."""
    Dd = R['decomp']; t = np.array(Dd['t'])
    fig, axs = plt.subplots(2, 2, figsize=(TW, 4.7), gridspec_kw={'hspace': 0.5, 'wspace': 0.36})
    spec = [(axs[0, 0], 'walk', 'walk importance', (-1.1, 1.1), '(a)'),
            (axs[0, 1], 'skeleton', 'skeleton (path) importance', (-20, 3), '(b)'),
            (axs[1, 0], 'sensitivity', r'$\partial\ln\langle\delta d_T\rangle/\partial\ln\kappa_{ij}$', (-1.1, 1.1), '(c)')]
    for ax, key, yl, ylim, tag in spec:
        for c, colr in COLS.items():
            ax.semilogx(t, Dd[key][c], color=colr, lw=1.2, ls=LSS.get(c, '-'), label=lab(c))
        ax.axhline(0, color='0.8', lw=0.6, zorder=0); ax.set_xlim(t[0], t[-1]); ax.set_ylim(*ylim)
        ax.set_xlabel(TLAB); ax.set_ylabel(yl); ax.spines[['top', 'right']].set_visible(False); _tag(ax, tag)
    axs[0, 1].set_yscale('asinh', linear_width=0.4); axs[0, 1].set_yticks([-10, -3, -1, 0, 1])
    axs[0, 1].set_yticklabels(['$-10$', '$-3$', '$-1$', '$0$', '$1$']); axs[0, 1].minorticks_off()
    axs[0, 0].legend(frameon=False, loc='lower left', fontsize=6, handlelength=1.5, labelspacing=0.2)
    ax = axs[1, 1]
    ax.loglog(t, Dd['abs_paths'], color=RED, lw=1.3, label=r'skeleton paths, $\sum_p|R_p|$')
    ax.loglog(t, Dd['abs_hierarchy'], color=BLUE, lw=1.3, label=r'walks by hops, $\sum_D|\langle\delta d_T\rangle_D|$')
    ax.loglog(t, 10 ** np.minimum(Dd['log10_max_series'], 300), color=INK, lw=1.3, ls=(0, (3, 1.5)),
              label=r'powers of $\mathbf{H}$, largest term')
    ax.set_ylim(0.8, 1e3); ax.set_xlim(t[0], t[-1]); ax.set_xlabel(TLAB)
    ax.set_ylabel(r'size relative to $\langle\delta d_T\rangle$')
    ax.legend(frameon=False, loc='upper left', fontsize=6, handlelength=1.8, labelspacing=0.2)
    ax.spines[['top', 'right']].set_visible(False); _tag(ax, '(d)')
    return fig


FIGURES = [('fig_model', fig_model), ('fig_shortest_paths', fig_shortest_paths), ('fig_lg_onset', fig_onset), ('fig_onset_shares', fig_onset_shares), ('fig_paths_onset', fig_paths_onset), ('fig_lg_sens', fig_sensitivity),
           ('fig_lg_hops', fig_walks), ('fig_rc_analogy', fig_rc), ('fig_lg_force', fig_force), ('fig_laplace_paths', fig_laplace_paths), ('fig_decomp', fig_decomp)]
