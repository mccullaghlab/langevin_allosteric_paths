"""Three-dimensional elastic networks: paths, walks, response and sensitivities.

This is the general-structure counterpart of `model`, `theory`, `walks` and `decomp`, which are specific
to the two-dimensional lever.  Everything here follows the write-up "Allosteric Paths from the Langevin
Equation" and is written for an arbitrary elastic network, typically one bead per residue built from a PDB
file with `pdbio`.

Overdamped dynamics throughout, gamma*dR/dt = -H dR + lambda f, so that
  <dd_T(t)>                       the time-resolved response at the sink                    (Sec. 3.3)
  c_p, onset = sum_p c_p t^(D+1)  shortest paths and their weights                          (Sec. 3.7)
  <dd_T(t)>_D                     the response carried by walks of D hops (walk hierarchy)  (Sec. 5.3)
  S_ij(t)                         time-resolved stiffness sensitivity                       (Sec. 3.9)
  S_ij(0), S_ij(inf)              its onset and static limits                               (Sec. 3.9)
  S^SS_ij, S^TT_ij                the two self sensitivities (source-source, sink-sink)
A spring is a contact; "source" is a set of springs whose uniform contraction drives the system, and the
sink observable is any linear coordinate of the displacements.  For a single source spring this reduces to
the lever of the main text, which `scripts/check_enm3d.py` verifies to machine precision.
"""
from collections import deque
import numpy as np
from scipy.sparse import csr_matrix, identity, bmat, diags
from scipy.sparse.linalg import expm_multiply

__all__ = ['ENM3D']


class ENM3D:
    """An elastic network of N beads in three dimensions.

    X        (N,3) bead positions
    springs  (M,2) indices of the connected beads
    k        (M,)  spring constants
    gamma    friction coefficient (one per bead, isotropic)
    labels   optional (N,) array of labels (e.g. residue numbers) used to aggregate per-spring
             quantities onto residues; defaults to the bead index
    """

    def __init__(self, X, springs, k, gamma=1.0, labels=None, tol=1e-8):
        self.X = np.asarray(X, float); self.N = len(self.X)
        self.springs = np.asarray(springs, int); self.M = len(self.springs)
        self.k = np.asarray(k, float); self.gamma = float(gamma)
        self.labels = np.arange(self.N) if labels is None else np.asarray(labels)
        I, J = self.springs[:, 0], self.springs[:, 1]
        d = self.X[I] - self.X[J]; self.r0 = np.linalg.norm(d, axis=1); u = d / self.r0[:, None]
        rows = np.repeat(np.arange(self.M), 6)
        cols = np.concatenate([3 * I[:, None] + np.arange(3), 3 * J[:, None] + np.arange(3)], 1).ravel()
        self.B = csr_matrix((np.concatenate([u, -u], 1).ravel(), (rows, cols)), shape=(self.M, 3 * self.N))
        self.H = np.asarray((self.B.T @ self.B.multiply(self.k[:, None])).todense())
        w, V = np.linalg.eigh(self.H)
        keep = w > tol * max(1.0, w.max())
        self.mu, self.V = w[keep], V[:, keep]          # internal modes only
        self.G = (self.V / self.mu) @ self.V.T          # pseudoinverse Green's function
        self.adj = [set() for _ in range(self.N)]
        for i, j in self.springs: self.adj[i].add(j); self.adj[j].add(i)
        self._f = None; self._g = None; self._src = np.zeros(self.M)

    # ---------------------------------------------------------------- perturbation and observable
    def site_springs(self, beads, min_seq_sep=0):
        """Mask of the springs with both ends in `beads` (a site).

        `min_seq_sep` drops springs between residues closer than that in sequence (within the same
        chain).  Use it to leave out the stiff sequence-local springs of an ed-ENM, whose force
        constant goes as 60/|i-j|^2: without it, contracting a site mostly contracts backbone, and
        the result depends on exactly where the site boundary is drawn.  Needs `labels`.
        """
        s = set(int(b) for b in beads)
        m = np.array([i in s and j in s for i, j in self.springs])
        if min_seq_sep > 0:
            if self.labels is None:
                raise ValueError('min_seq_sep needs residue labels')
            lab = np.asarray(self.labels)
            sep = np.abs(lab[self.springs[:, 0]] - lab[self.springs[:, 1]])
            same = self._chain_of(self.springs[:, 0]) == self._chain_of(self.springs[:, 1])
            m = m & ~(same & (sep < min_seq_sep))
        return m

    def _chain_of(self, idx):
        """Index of the connected component (protomer) each bead belongs to, from the spring graph."""
        if getattr(self, '_comp', None) is None:
            comp = -np.ones(self.N, int); c = 0
            adj = [[] for _ in range(self.N)]
            for a, b in self.springs:
                adj[a].append(b); adj[b].append(a)
            for s0 in range(self.N):
                if comp[s0] >= 0: continue
                stack = [s0]; comp[s0] = c
                while stack:
                    u = stack.pop()
                    for v in adj[u]:
                        if comp[v] < 0: comp[v] = c; stack.append(v)
                c += 1
            self._comp = comp
        return self._comp[idx]

    def set_source(self, beads=None, mask=None, f=None, sign=-1.0, min_seq_sep=0, weights=None):
        """Drive the network by shortening the rest length of the springs of a site, the convention of the
        notes: f = sign * sum_{ij in site} k_ij grad r_ij with sign = -1 for contraction (the force pair
        pulls the two beads together), +1 for expansion.  Alternatively give the spring mask directly, or
        an arbitrary force vector f, in which case no stiffness of the perturbation depends on kappa and
        the direct term of the sensitivities is absent."""
        if f is not None:
            self._f = np.asarray(f, float); self._src = np.zeros(self.M); return self._f
        m = (self.site_springs(beads, min_seq_sep) if mask is None else np.asarray(mask, bool))
        if not np.any(m): raise ValueError('the source site contains no spring')
        c = sign * np.asarray(m, float)                # coefficient c_ij in df/dkappa_ij = c_ij grad r_ij
        if weights is not None:                        # per-spring rest-length change, e.g. measured
            c = c * np.asarray(weights, float)
            if not np.any(c): raise ValueError('the weighted source force is zero')
        self._src = c
        self._f = np.asarray(self.B.T @ (c * self.k)).ravel()
        return self._f

    def set_sink_distance(self, beads_a, beads_b):
        """Observable d_T = |centroid(a) - centroid(b)|; returns its gradient."""
        a, b = np.asarray(beads_a, int), np.asarray(beads_b, int)
        d = self.X[a].mean(0) - self.X[b].mean(0); dT = np.linalg.norm(d); u = d / dT
        g = np.zeros(3 * self.N)
        for i in a: g[3 * i:3 * i + 3] += u / len(a)
        for i in b: g[3 * i:3 * i + 3] -= u / len(b)
        self._g = g; self.dT = dT
        return g

    def set_sink_contraction(self, beads=None, mask=None, g=None):
        """Observable = summed length of the springs of a site (the counterpart of set_source)."""
        if g is not None: self._g = np.asarray(g, float); return self._g
        m = self.site_springs(beads) if mask is None else np.asarray(mask, bool)
        self._g = np.asarray(self.B[m].T @ self.k[m]).ravel() / self.k[m].sum()
        return self._g

    @property
    def f(self):
        if self._f is None: raise RuntimeError('call set_source first')
        return self._f

    @property
    def g(self):
        if self._g is None: raise RuntimeError('call set_sink_distance or set_sink_contraction first')
        return self._g

    # ---------------------------------------------------------------- (4) time-resolved response
    def _modal(self, v): return self.V.T @ v

    def response(self, t):
        """<dR(t)> per unit lambda, shape (len(t), 3N) -- Eq. (solution) of the notes."""
        t = np.atleast_1d(np.asarray(t, float))
        fn = self._modal(self.f) / self.mu
        return ((1 - np.exp(-np.outer(t, self.mu) / self.gamma)) * fn) @ self.V.T

    def sink_response(self, t):
        """<dd_T(t)> per unit lambda."""
        t = np.atleast_1d(np.asarray(t, float))
        gn, fn = self._modal(self.g), self._modal(self.f) / self.mu
        return (1 - np.exp(-np.outer(t, self.mu) / self.gamma)) @ (gn * fn)

    def strain(self, t):
        """Mean strain of every spring, shape (len(t), M)."""
        return self.response(t) @ self.B.T

    @property
    def chi(self):
        """Static response chi = g^T G f."""
        return float(self.g @ self.G @ self.f)

    # ---------------------------------------------------------------- (1) shortest paths
    def graph_distance(self, source_beads=None, sink_beads=None):
        """BFS distance from the source beads; returns (D, dist) with D the source-sink graph distance."""
        src = self._source_beads() if source_beads is None else list(source_beads)
        snk = self._sink_beads() if sink_beads is None else list(sink_beads)
        dist = {i: 0 for i in src}; q = deque(src)
        while q:
            u = q.popleft()
            for w in self.adj[u]:
                if w not in dist: dist[w] = dist[u] + 1; q.append(w)
        D = min(dist[i] for i in snk if i in dist)
        return D, dist

    def _source_beads(self):
        if np.any(self._src): return sorted(set(self.springs[self._src != 0].ravel().tolist()))
        return sorted(np.where(np.abs(self.f.reshape(-1, 3)).sum(1) > 0)[0].tolist())

    def _sink_beads(self):
        return sorted(np.where(np.abs(self.g.reshape(-1, 3)).sum(1) > 0)[0].tolist())

    def shortest_paths(self, max_paths=100000):
        """All shortest source->sink bead paths, as tuples.  Raises if there are more than max_paths."""
        src, snk = self._source_beads(), self._sink_beads()
        D, dist = self.graph_distance(src, snk)
        ends = [i for i in snk if dist.get(i, -1) == D]
        paths = [(i,) for i in ends]
        for _ in range(D):                                   # walk backwards one layer at a time
            nxt = []
            for p in paths:
                for w in self.adj[p[0]]:
                    if dist.get(w, -1) == dist[p[0]] - 1: nxt.append((w,) + p)
            paths = nxt
            if len(paths) > max_paths:
                raise MemoryError(f'more than {max_paths} shortest paths at D={D}')
        return D, paths

    def path_weights(self, paths):
        """c_p for each path: (grad d_T)_pD^T (-H_{pD,pD-1}) ... (-H_{p1,p0}) f_p0   (Eq. onset)."""
        blk = lambda M, i, j: M[3 * i:3 * i + 3, 3 * j:3 * j + 3]
        out = np.empty(len(paths))
        for n, p in enumerate(paths):
            v = self.f[3 * p[0]:3 * p[0] + 3]
            for a, b in zip(p[:-1], p[1:]): v = -blk(self.H, b, a) @ v
            out[n] = self.g[3 * p[-1]:3 * p[-1] + 3] @ v
        return out

    def onset(self, t=None):
        """(D, sum_p c_p, onset response).  sum_p c_p equals g^T(-H)^D f exactly."""
        D, _ = self.graph_distance()
        v = self.f.copy()
        for _ in range(D): v = -self.H @ v
        A = float(self.g @ v)
        if t is None: return D, A
        t = np.atleast_1d(np.asarray(t, float))
        from math import factorial
        return D, A, A * (t / self.gamma) ** (D + 1) / factorial(D + 1)

    # ---------------------------------------------------------------- (2) walk hierarchy
    def _split(self):
        """H = Hd - Ho: block-diagonal (dwell) and off-diagonal (hop) parts."""
        Hd = np.zeros_like(self.H)
        for i in range(self.N): Hd[3*i:3*i+3, 3*i:3*i+3] = self.H[3*i:3*i+3, 3*i:3*i+3]
        return csr_matrix(Hd), csr_matrix(Hd - self.H)

    def walk_decomposition(self, t, dmax=12):
        """<dd_T(t)>_D for D = 0..dmax, the response carried by walks of exactly D hops (Eq. hierarchy).
        Dwells are summed exactly inside each term.  Returns (levels, residual) with
        levels.shape = (dmax+1, len(t)) and residual = <dd_T(t)> - sum_D <dd_T(t)>_D."""
        t = np.atleast_1d(np.asarray(t, float))
        Hd, Ho = self._split(); n = 3 * self.N
        rows = [[None] * (dmax + 1) for _ in range(dmax + 1)]
        for d in range(dmax + 1):
            rows[d][d] = -Hd / self.gamma
            if d: rows[d][d - 1] = Ho / self.gamma
        A = bmat(rows, format='csr')
        b = np.zeros(n * (dmax + 1)); b[:n] = self.f / self.gamma
        aug = bmat([[A, csr_matrix(b.reshape(-1, 1))], [None, csr_matrix((1, 1))]], format='csr')
        e = np.zeros(aug.shape[0]); e[-1] = 1.0
        out = np.empty((dmax + 1, len(t)))
        for m, tt in enumerate(t):
            z = expm_multiply(aug * tt, e)[:-1].reshape(dmax + 1, n)
            out[:, m] = z @ self.g
        return out, self.sink_response(t) - out.sum(0)

    def walk_saturation(self, dmax=12):
        """Long-time limit of each level: g^T (Hd^+ Ho)^D Hd^+ f, with Hd^+ the pseudoinverse (a bead
        whose springs do not span three dimensions has a singular diagonal block)."""
        Hd, Ho = self._split(); Hdi = np.linalg.pinv(Hd.toarray(), rcond=1e-10, hermitian=True)
        v = Hdi @ self.f; out = [float(self.g @ v)]
        for _ in range(dmax): v = Hdi @ (Ho @ v); out.append(float(self.g @ v))
        return np.array(out)

    # ---------------------------------------------------------------- (3) and (5) sensitivities
    def _pair(self, a, b):
        """Per-spring -k eps_a eps_b and the strains, for the static sensitivities."""
        xa, xb = self.G @ a, self.G @ b
        return self.B @ xa, self.B @ xb, float(a @ xb)

    def sensitivity_static(self, obs=None, src=None):
        """d ln chi / d ln kappa_ij at t -> infinity (Eq. staticsens).  With obs=src=None this is the
        source-sink coupling; pass 'source' or 'sink' for the self terms."""
        a = self.f if src in (None, 'source') else self.g
        b = self.g if obs in (None, 'sink') else self.f
        ea, eb, chi = self._pair(a, b)
        tot = -self.k * ea * eb / chi
        if src in (None, 'source'): tot += self._src * self.k * eb / chi
        if obs == 'source':         tot += self._src * self.k * ea / chi
        return tot

    def self_sensitivity(self, which):
        """S^SS (which='source') or S^TT (which='sink'): d ln chi_SS / d ln kappa, d ln chi_TT / d ln kappa."""
        if which == 'source': return self.sensitivity_static(obs='source', src='source')
        if which == 'sink':   return self.sensitivity_static(obs='sink',   src='sink')
        raise ValueError("which must be 'source' or 'sink'")

    def sensitivity_onset(self):
        """d ln <dd_T> / d ln kappa_ij as t -> 0: the share of the onset carried by the shortest paths
        through spring ij, plus the direct term for a source spring (Eq. sens)."""
        D, A = self.onset()
        right = [self.f.copy()]
        for _ in range(D): right.append(-self.H @ right[-1])
        left = [self.g.copy()]
        for _ in range(D): left.append(-self.H @ left[-1])
        share = np.zeros(self.M)
        for m in range(D):
            share += -self.k * (self.B @ right[m]) * (self.B @ left[D - 1 - m])
        share += self._src * self.k * (self.B @ left[D])
        return share / A

    def sensitivity_time(self, t, obs=None, src=None):
        """d ln <dd_T(t)> / d ln kappa_ij at any time (Eq. timesens), shape (len(t), M).

        S_ij(t) = [ -kappa_ij int_0^t dt' P_ij(t-t') s_ij(t')  +  direct term ] / <dd_T(t)>,
        evaluated in the normal-mode form; both limits are reproduced by t -> 0 and t -> infinity."""
        a = self.f if src in (None, 'source') else self.g
        b = self.g if obs in (None, 'sink') else self.f
        t = np.atleast_1d(np.asarray(t, float))
        an, bn = self._modal(a), self._modal(b)
        W = np.asarray((self.B @ self.V))                      # (M, n_modes)
        mu = self.mu / self.gamma
        out = np.empty((len(t), self.M))
        for m, tt in enumerate(t):
            e = np.exp(-mu * tt)
            dmu = mu[None, :] - mu[:, None]
            with np.errstate(divide='ignore', invalid='ignore'):
                F = (1 - e)[None, :] / mu[None, :] - (e[:, None] - e[None, :]) / dmu
            deg = np.abs(dmu) < 1e-12 * max(1.0, mu.max())
            F[deg] = (np.broadcast_to((1 - e) / mu, F.shape) - tt * np.broadcast_to(e[:, None], F.shape))[deg]
            C = (an / self.mu)[:, None] * bn[None, :] * F      # nu (source side) x nu' (observable side)
            integral = ((W @ C) * W).sum(1)
            y = float((1 - e) @ (an * bn / self.mu))
            tot = -self.k * integral / y
            if src in (None, 'source'): tot += self._src * self.k * (W @ (bn * (1 - e) / self.mu)) / y
            if obs == 'source':         tot += self._src * self.k * (W @ (an * (1 - e) / self.mu)) / y
            out[m] = tot
        return out

    # ---------------------------------------------------------------- aggregation
    def per_label(self, per_spring, absolute=False):
        """Sum a per-spring quantity onto labels (residues): a mutation perturbs every spring it touches."""
        v = np.abs(per_spring) if absolute else per_spring
        lab = self.labels[self.springs]
        out = {}
        for L in np.unique(self.labels):
            m = (lab == L).any(1)
            out[L if not isinstance(L, np.generic) else L.item()] = float(v[m].sum())
        return out
