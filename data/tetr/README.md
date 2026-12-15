# TetR example data

| file | source |
|---|---|
| `2TRT.pdb` | RCSB PDB entry 2TRT: TetR (class D) with tetracycline--Mg(II) bound. Hinrichs *et al.*, *Science* **264**, 418 (1994). |
| `1QPI.pdb` | RCSB PDB entry 1QPI: TetR (class D) bound to a 15 bp *tetO* operator. Orth *et al.*, *Nat. Struct. Biol.* **7**, 215 (2000). |
| `leander2020_phenotypes.csv` | Per-position phenotypes from the supplementary table of Leander, Liu, Cui & Raman, *PNAS* **117**, 25445 (2020), together with the conservation and centrality scores given there. `phenotype` is `Dead` (allosterically dead: still represses, no longer responds to inducer), `Broken` (repression lost) or empty. The last three columns count the individual substitutions at that position classified as broken, dead and neutral. |

The structures are used only to define the geometry, the ligand pocket and the operator-contacting
residues; the mutational data are used only to score the predictions.  See `notebooks/tetr.ipynb`.

## 4V2F.pdb

TetR(D), unliganded (apo): no inducer, no operator DNA, no mutations. X-ray, 2.40 A, chain A,
UniProt P0ACT4, the same protein as 2TRT. Supersedes 1BJ0.

S. Werten, D. Dalm, G. J. Palm, C. C. Grimm and W. Hinrichs, *Tetracycline repressor allostery does
not depend on divalent metal recognition*, Biochemistry **53**, 7990 (2014), doi 10.1021/bi5012805.
Downloaded from RCSB PDB (CC0).

Paired with 2TRT it gives an apo/inducer-bound pair that is DNA-free on both sides, for a
structure-derived source perturbation: the rest lengths of the pocket springs are moved by the
measured change in C-alpha distance. 193 residues (2-208) are common to the two entries.
