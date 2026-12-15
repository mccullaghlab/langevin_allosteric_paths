"""Reading PDB files and building residue-level elastic networks from them.

Minimal, dependency-free helpers for the three-dimensional examples: parse a PDB file, apply the
BIOMT operators of the biological assembly, select sites from bound ligands or from a partner chain,
build spring lists, and write per-residue quantities back into the B-factor column for a viewer.
"""
import numpy as np

AA = {'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE','LEU','LYS','MET','PHE','PRO','SER',
      'THR','TRP','TYR','VAL','MSE','SEC','PYL'}

__all__ = ['read_pdb', 'biomt', 'apply_operators', 'residues_near', 'ed_enm', 'cutoff_enm', 'write_bfactors']


def read_pdb(path, chains=None, altloc=(' ', 'A'), model=1):
    """Parse a PDB file.  Returns a dict with
       ca      {(chain, resnum): xyz}            C-alpha positions of amino acids
       heavy   {(chain, resnum): (n,3) array}    all heavy atoms of each amino acid
       resname {(chain, resnum): 'ALA'}
       het     {(resname, chain): (n,3) array}   heavy atoms of each hetero group (ligands, ions, waters)
       nucleic {chain: (n,3) array}              heavy atoms of nucleic-acid chains
    `chains` restricts the protein chains that are read; hetero and nucleic records are always kept."""
    ca, heavy, resname, het, nucleic = {}, {}, {}, {}, {}
    cur = 1
    for l in open(path):
        if l.startswith('MODEL'):
            cur = int(l[10:14]); continue
        if cur != model or l[:6] not in ('ATOM  ', 'HETATM') or l[16] not in altloc: continue
        name, ch, rn = l[17:20].strip(), l[21], int(l[22:26])
        at = l[12:16].strip(); x = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        if l[:6] == 'ATOM  ' and name in AA:
            if chains is not None and ch not in chains: continue
            heavy.setdefault((ch, rn), []).append(x); resname[(ch, rn)] = name
            if at == 'CA': ca[(ch, rn)] = x
        elif l[:6] == 'ATOM  ':                                  # nucleic acid or other polymer
            nucleic.setdefault(ch, []).append(x)
        elif not at.startswith('H'):
            het.setdefault((name, ch), []).append(x)
    return dict(ca=ca, heavy={k: np.array(v) for k, v in heavy.items()}, resname=resname,
                het={k: np.array(v) for k, v in het.items()},
                nucleic={k: np.array(v) for k, v in nucleic.items()})


def biomt(path, n=None):
    """The BIOMT operators of the first biological assembly, shape (n_ops, 3, 4)."""
    M = [[float(x) for x in l.split()[4:8]] for l in open(path) if l.startswith('REMARK 350   BIOMT')]
    M = np.array(M).reshape(-1, 3, 4)
    return M if n is None else M[:n]


def apply_operators(ca, ops):
    """Expand {(chain, resnum): xyz} into {(copy, chain, resnum): xyz} with the given operators."""
    return {(p, c, r): T[:, :3] @ x + T[:, 3] for p, T in enumerate(ops) for (c, r), x in ca.items()}


def residues_near(heavy, targets, cutoff=4.5):
    """Residue keys whose heavy atoms come within `cutoff` of any of the target coordinates."""
    T = np.asarray(targets).reshape(-1, 3)
    return sorted(k for k, a in heavy.items()
                  if np.linalg.norm(T[:, None] - a[None], axis=2).min() < cutoff)


def _seq_separation(labels, chains):
    S = np.abs(np.asarray(labels)[:, None] - np.asarray(labels)[None])
    same = np.asarray(chains)[:, None] == np.asarray(chains)[None]
    return S, same


def ed_enm(X, labels, chains, rc=None, c_seq=60.0, c_cart=6.0, m_seq=3, n_seq=2, n_cart=6):
    """The ed-ENM of Orellana et al., JCTC 6, 2910 (2010), fitted to reproduce MD flexibility:
    springs of c_seq / S^n_seq between residues up to m_seq apart in sequence in the same chain, and
    (c_cart / r)^n_cart between all other pairs within rc.  The default rc = 2.9 ln(N) - 2.9 uses the
    number of residues per chain.  Returns (springs, k)."""
    X = np.asarray(X, float); N = len(X)
    nchain = len(set(map(str, chains)))
    if rc is None: rc = 2.9 * np.log(N / max(1, nchain)) - 2.9
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    S, same = _seq_separation(labels, chains)
    seq = same & (S >= 1) & (S <= m_seq)
    I, J = np.where(np.triu(seq | ((~seq) & (D < rc)), 1))
    r = D[I, J]
    k = np.where(seq[I, J], c_seq / np.maximum(S[I, J], 1) ** n_seq, (c_cart / r) ** n_cart)
    return np.c_[I, J], k


def cutoff_enm(X, cutoff=10.0, k=1.0, power=0.0):
    """A plain anisotropic network model: every pair within `cutoff`, with spring constant
    k * (1 A / r)^power (power = 0 gives uniform springs)."""
    X = np.asarray(X, float); D = np.linalg.norm(X[:, None] - X[None], axis=2)
    I, J = np.where(np.triu(D < cutoff, 1))
    return np.c_[I, J], k * D[I, J] ** (-power)


def write_bfactors(path_in, path_out, values, chains=None, scale=1.0, remark=''):
    """Copy a PDB file, replacing the B-factor column by values[resnum] * scale (0 where missing)."""
    with open(path_out, 'w') as o:
        if remark: o.write(f'REMARK   {remark}\n')
        for l in open(path_in):
            if l[:6] not in ('ATOM  ', 'HETATM'): continue
            if chains is not None and l[21] not in chains: continue
            b = values.get(int(l[22:26]), 0.0) * scale
            o.write(l[:60] + f'{np.clip(b, -999.99, 999.99):6.2f}' + l[66:])
