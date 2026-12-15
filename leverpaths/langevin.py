"""Paired overdamped Langevin simulations of the full (nonlinear) lever ENM (Sec. 4 of the write-up).

Euler-Maruyama with gamma = 1:  R_{n+1} = R_n + dt F(R_n) + sqrt(2 kB T dt) eta_n.
Every perturbed trajectory (source rest length shortened by lam at t = 0) is paired with an unperturbed trajectory
from the same equilibrated configuration driven by the same noise; the mean response is the replica mean of the
paired differences (Sec. 'The mean response')."""
import numpy as np
from .model import Lever, EDGES, S_EDGE, CLASSES

I = np.array([a for a, b in EDGES]); J = np.array([b for a, b in EDGES])
INC = np.zeros((7, len(EDGES))); INC[I, np.arange(len(EDGES))] = 1; INC[J, np.arange(len(EDGES))] = -1

KT = 1e-3            # thermal energy (units of kappa * source separation^2)
LAM = 1e-3           # shortening for the onset and full runs
NREP = 2000          # replicas (pairs of trajectories)
SEED_EQ, SEED_ONSET, SEED_FULL, SEED_FINITE = 20261202, 11, 12, 14


def force(X, l0, k):
    """-grad U for a batch of configurations X (N, 7, 2); also returns the tensions."""
    d = X[:, J] - X[:, I]; l = np.linalg.norm(d, axis=2); u = d / l[..., None]
    tau = k * (l - l0)
    return np.einsum('be,nec->nbc', INC, tau[..., None] * u), tau


def equilibrate(nrep=NREP, t_eq=40.0, dt=1e-3, kT=KT, seed=SEED_EQ):
    m = Lever(); rng = np.random.default_rng(seed)
    X = np.repeat(m.xA.reshape(1, 7, 2), nrep, axis=0)
    for _ in range(int(t_eq / dt)):
        F, _ = force(X, m.l0, m.k); X += dt * F + np.sqrt(2 * kT * dt) * rng.standard_normal(X.shape)
    return X


def run_pair(X0, k, lam, dt, nsteps, record, seed, kT=KT, avg_from=None):
    """Paired trajectories. Returns dict with the recorded times, mean and s.e.m. of delta d_T/lam, mean and s.e.m.
    of delta F/lam, and (if avg_from) the replica mean and s.e.m. of their time averages over t >= avg_from."""
    m = Lever(); g = np.random.default_rng(seed)
    l0u = m.l0.copy(); l0p = m.rest_lengths(lam)
    Xp, Xu = X0.copy(), X0.copy(); amp = np.sqrt(2 * kT * dt)
    out = dict(t=[], dd=[], dd_sem=[], dtau=[], dtau_sem=[]); rec = set(record)
    acc_tau, acc_d, nacc = 0.0, 0.0, 0
    for step in range(1, nsteps + 1):
        xi = amp * g.standard_normal(Xp.shape)
        Fp, _ = force(Xp, l0p, k); Fu, _ = force(Xu, l0u, k)
        Xp += dt * Fp + xi; Xu += dt * Fu + xi
        inavg = avg_from is not None and step * dt >= avg_from
        if step in rec or inavg:
            diff = (np.linalg.norm(Xp[:, 6] - Xp[:, 5], axis=1) - np.linalg.norm(Xu[:, 6] - Xu[:, 5], axis=1)) / lam
            _, tp = force(Xp, l0p, k); _, tu = force(Xu, l0u, k); dtau = (tp - tu) / lam
            if inavg: acc_tau = acc_tau + dtau; acc_d = acc_d + diff; nacc += 1
            if step in rec:
                r = np.sqrt(len(diff))
                out['t'].append(step * dt); out['dd'].append(diff.mean()); out['dd_sem'].append(diff.std(ddof=1) / r)
                out['dtau'].append(dtau.mean(0)); out['dtau_sem'].append(dtau.std(0, ddof=1) / r)
    out = {key: np.array(v) for key, v in out.items()}
    if avg_from is not None:
        at, ad = acc_tau / nacc, acc_d / nacc; r = np.sqrt(len(ad))
        out['avg'] = dict(dtau=at.mean(0), dtau_sem=at.std(0, ddof=1) / r, dd=ad.mean(), dd_sem=ad.std(ddof=1) / r)
    return out


def log_times(t0, t1, n, dt):
    return sorted(set(np.unique(np.round(np.logspace(np.log10(t0), np.log10(t1), n) / dt).astype(int))))


H_SENS = 0.05       # relative stiffness change for the onset sensitivities


def onset_sensitivities(X0, names, record, nsteps, dt, verbose=True):
    """Short-time log-sensitivities d ln<delta d_T>/d ln kappa for one spring of each class in `names`: the
    stiffness is changed by +-H_SENS in both trajectories of every pair (same starting configurations and noise)."""
    k0 = Lever().k; sens = {}
    for name in names:
        e = CLASSES[name]; res = []
        for s in (1 + H_SENS, 1 - H_SENS):
            kk = k0.copy(); kk[e] *= s
            res.append(run_pair(X0, kk, LAM, dt, nsteps, record, SEED_ONSET)['dd'])
        sens[name] = ((np.log(np.abs(res[0])) - np.log(np.abs(res[1]))) / (np.log(1 + H_SENS) - np.log(1 - H_SENS))).tolist()
        if verbose: print('  sensitivity run', name, 'done')
    return sens


def run_all(verbose=True):
    """All simulations of the write-up (about 10-15 minutes on one core)."""
    m = Lever(); k0 = m.k.copy()
    X0 = equilibrate()
    dT_eq = np.linalg.norm(X0[:, 6] - X0[:, 5], axis=1)
    if verbose: print('equilibrated; sink separation %.4f +- %.4f' % (dT_eq.mean(), dT_eq.std()))
    # 1. onset: fine time step, t <= 0.02, plus single-spring stiffness sensitivities (+-5 %)
    DT1, T1 = 2e-6, 0.02; rec1 = log_times(5e-4, T1, 25, DT1); n1 = int(round(T1 / DT1))
    on = run_pair(X0, k0, LAM, DT1, n1, rec1, SEED_ONSET)
    sens = onset_sensitivities(X0, CLASSES, rec1, n1, DT1, verbose=verbose)
    if verbose: print('onset run done')
    # 2. full time course, t <= 30
    DT2, T2 = 1e-3, 30.0
    full = run_pair(X0, k0, LAM, DT2, int(round(T2 / DT2)), log_times(5e-3, T2, 40, DT2), SEED_FULL)
    if verbose: print('full run done')
    # 3. finite shortening lam = 0.4 (state B), t <= 40, long-time averages over 20 <= t <= 40
    LB, DT4, T4, AVG4 = 0.4, 1e-3, 40.0, 20.0
    fin = run_pair(X0, k0, LB, DT4, int(round(T4 / DT4)), log_times(5e-3, T4, 45, DT4), SEED_FINITE, avg_from=AVG4)
    if verbose: print('finite run done')
    j = lambda d: {key: (v.tolist() if isinstance(v, np.ndarray) else v) for key, v in d.items() if key != 'avg'}
    return dict(KT=KT, LAM=LAM, NREP=NREP, dT_eq_mean=float(dT_eq.mean()), dT_eq_std=float(dT_eq.std()),
                onset=dict(dt=DT1, **j(on), sens_h=H_SENS, sens=sens),
                full=dict(dt=DT2, **j(full)),
                finite=dict(lam=LB, dt=DT4, avg_from=AVG4, **j(fin),
                            dF=(fin['avg']['dtau'] * LB).tolist(), dF_sem=(fin['avg']['dtau_sem'] * LB).tolist(),
                            dd_avg=float(fin['avg']['dd']), dd_avg_sem=float(fin['avg']['dd_sem'])))
