# TetR example data

| file | source |
|---|---|
| `2TRT.pdb` | RCSB PDB entry 2TRT: TetR (class D) with tetracycline--Mg(II) bound. Hinrichs *et al.*, *Science* **264**, 418 (1994). |
| `1QPI.pdb` | RCSB PDB entry 1QPI: TetR (class D) bound to a 15 bp *tetO* operator. Orth *et al.*, *Nat. Struct. Biol.* **7**, 215 (2000). |
| `leander2020_phenotypes.csv` | Per-position phenotypes from the supplementary table of Leander, Liu, Cui & Raman, *PNAS* **117**, 25445 (2020), together with the conservation and centrality scores given there. `phenotype` is `Dead` (allosterically dead: still represses, no longer responds to inducer), `Broken` (repression lost) or empty. The last three columns count the individual substitutions at that position classified as broken, dead and neutral. |

The structures are used only to define the geometry, the ligand pocket and the operator-contacting
residues; the mutational data are used only to score the predictions.  See `notebooks/tetr.ipynb`.
