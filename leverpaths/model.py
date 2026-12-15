"""The two-dimensional lever elastic network model (Sec. 2 of the write-up).

Units: kappa = 1, lengths in units of the source separation of state A, energies in kappa * length^2.
Beads are indexed 0..6 in code (1..7 in the write-up): source beads 0, 1; hub 2; relays 3 (upper), 4 (lower);
sink beads 5, 6. Edges (springs) are listed below; their order defines the spring index used everywhere."""
import numpy as np
from scipy.optimize import minimize as _minimize

N_BEADS = 7
EDGES = [(0, 1), (0, 2), (0, 3), (2, 3), (3, 5), (2, 5), (1, 2), (1, 4), (2, 4), (4, 6), (2, 6), (5, 6)]
SOURCE_BEADS, SINK_BEADS = (0, 1), (5, 6)
S_EDGE = EDGES.index((0, 1))           # source spring 1-2
T_EDGE = EDGES.index((5, 6))           # sink spring 6-7
K_ARM, K_SRC, K_SNK = 10.0, 1.0, 0.1   # stiffness classes (units of kappa)

# one representative spring of each mirror-symmetry class (the other member is its reflection y -> -y)
CLASSES = {'source': 0, 'source--hub': 1, 'source--relay': 2, 'hub--relay': 3,
           'relay--sink': 4, 'hub--sink': 5, 'sink': 11}


def coords_A():
    """Bead positions of state A, shape (7, 2)."""
    c = np.zeros((7, 2))
    c[0] = [-np.sqrt(3) / 2, 0.5]; c[1] = [-np.sqrt(3) / 2, -0.5]; c[2] = [0.0, 0.0]
    c[3] = [np.cos(np.pi / 3), np.sin(np.pi / 3)]; c[4] = [np.cos(np.pi / 3), -np.sin(np.pi / 3)]
    a = np.deg2rad(20.0)
    c[5] = 2 * np.array([np.cos(a), np.sin(a)]); c[6] = 2 * np.array([np.cos(a), -np.sin(a)])
    return c


def stiffness(k_arm=K_ARM, k_src=K_SRC, k_snk=K_SNK):
    k = np.full(len(EDGES), float(k_arm)); k[S_EDGE] = k_src; k[T_EDGE] = k_snk
    return k


def edge_index(a, b):
    """Spring index of the spring between beads a and b (0-based), in either order."""
    return EDGES.index((a, b)) if (a, b) in EDGES else EDGES.index((b, a))


def adjacency():
    adj = {i: set() for i in range(N_BEADS)}
    for a, b in EDGES:
        adj[a].add(b); adj[b].add(a)
    return adj


class Lever:
    """Energy, forces and Hessian of the lever network. Configurations are flat arrays R of length 14."""

    def __init__(self, k=None):
        self.edges = EDGES; self.E = len(EDGES); self.n = N_BEADS
        self.k = stiffness() if k is None else np.asarray(k, float)
        self.xA = coords_A().ravel()
        self.l0 = self.lengths(self.xA)          # rest lengths: state A is stress free
        self.S, self.T = S_EDGE, T_EDGE

    # -- geometry
    def lengths(self, x):
        X = np.asarray(x).reshape(-1, 2)
        return np.array([np.linalg.norm(X[b] - X[a]) for a, b in self.edges])

    def bvecs(self, x):
        """Compatibility matrix B (E x 14): row e is the gradient of the length of spring e."""
        X = np.asarray(x).reshape(-1, 2); B = np.zeros((self.E, X.size))
        for e, (a, b) in enumerate(self.edges):
            d = X[b] - X[a]; u = d / np.linalg.norm(d)
            B[e, 2 * a:2 * a + 2] = -u; B[e, 2 * b:2 * b + 2] = u
        return B

    def rest_lengths(self, lam=0.0):
        """Rest lengths of U(R; lam): the source rest length shortened by lam (Eq. lambda_potential)."""
        l0 = self.l0.copy(); l0[self.S] -= lam
        return l0

    # -- energy and derivatives
    def energy(self, x, l0=None, k=None):
        l0 = self.l0 if l0 is None else l0; k = self.k if k is None else k
        return 0.5 * np.sum(k * (self.lengths(x) - l0) ** 2)

    def grad(self, x, l0=None, k=None):
        l0 = self.l0 if l0 is None else l0; k = self.k if k is None else k
        return self.bvecs(x).T @ (k * (self.lengths(x) - l0))

    def tensions(self, x, l0=None, k=None):
        l0 = self.l0 if l0 is None else l0; k = self.k if k is None else k
        return k * (self.lengths(x) - l0)

    def hess(self, x, l0=None, k=None):
        """Full Hessian including the tension (geometric) term, Eq. (pairhessian)."""
        l0 = self.l0 if l0 is None else l0; k = self.k if k is None else k
        X = np.asarray(x).reshape(-1, 2); H = np.zeros((X.size, X.size))
        for e, (a, b) in enumerate(self.edges):
            d = X[b] - X[a]; l = np.linalg.norm(d); u = d / l; tau = k[e] * (l - l0[e])
            h = k[e] * np.outer(u, u) + tau / l * (np.eye(2) - np.outer(u, u))
            for i, si in ((a, -1), (b, 1)):
                for j, sj in ((a, -1), (b, 1)):
                    H[2 * i:2 * i + 2, 2 * j:2 * j + 2] += si * sj * h
        return H

    # -- minimization and alignment
    def minimize(self, l0, k=None, x_init=None):
        k = self.k if k is None else k; x_init = self.xA if x_init is None else x_init
        r = _minimize(self.energy, x_init, args=(l0, k), jac=self.grad, method='BFGS',
                      options=dict(gtol=1e-12, maxiter=2000))
        x = r.x
        for _ in range(5):                       # Newton polish on the gauge-fixed system
            x = x - np.linalg.pinv(self.hess(x, l0, k), rcond=1e-9) @ self.grad(x, l0, k)
        return x

    @staticmethod
    def align(xa, xb):
        """Kabsch alignment of configuration xb onto xa."""
        A = np.asarray(xa).reshape(-1, 2); B = np.asarray(xb).reshape(-1, 2); ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((B - cb).T @ (A - ca)); d = np.sign(np.linalg.det(U @ Vt))
        return ((B - cb) @ (U @ np.diag([1, d]) @ Vt) + ca).ravel()

    def state(self, lam, nwin=None):
        """Minimum of U(R; lam), reached by re-minimizing along windows of 0.02 in lam; aligned on state A."""
        nwin = nwin or max(1, int(round(lam / 0.02)))
        x = self.xA.copy()
        for w in range(1, nwin + 1):
            x = self.align(self.xA, self.minimize(self.rest_lengths(lam * w / nwin), self.k, x))
        return x
