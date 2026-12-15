# lever-langevin-paths

Code for the write-up **"Allosteric Paths from the Langevin Equation"** (M. McCullagh, T. Uttenweiler, G. Stock).

It builds the two-dimensional lever elastic network model, computes every quantity quoted in the write-up,
runs the overdamped Langevin simulations, and makes every figure.

The same analysis also runs on **arbitrary three-dimensional elastic networks**, proteins included: shortest
paths and their onset weights, the walk hierarchy beyond the onset, the time-resolved response, and the
stiffness sensitivities with both of their limits, all from a PDB file. See
[Three-dimensional networks](#three-dimensional-networks) below and the worked TetR example in
`notebooks/tetr.ipynb`.

## Contents

```
leverpaths/            Python package
  model.py             the lever network: geometry, springs, energy, forces, Hessian, minimization   (Sec. 2)
  theory.py            linear response in time, shortest-path onset weights, stiffness sensitivities,
                       static path expansion (Lake et al. 2020) and its time-dependent (Laplace) form   (Sec. 3, 5, App.)
  walks.py             decomposition of the response by the number of springs crossed (walk hierarchy) (Sec. 5.4)
  fda.py               force distribution analysis: self-stress, linear prediction, minimized states,
                       line integral                                                                  (Sec. 6)
  langevin.py          paired overdamped Langevin simulations (Euler-Maruyama, common random numbers)  (Sec. 4)
  rc.py                RC-circuit (Wheatstone bridge) analogy                                         (Sec. 5.4)
  plotting.py          the seven figures
  enm3d.py             the same quantities for an arbitrary three-dimensional network: time-resolved
                       response, shortest paths and weights, walk hierarchy, stiffness sensitivities
                       (onset, static and time-resolved) and the two self sensitivities
  pdbio.py             PDB parsing, BIOMT assemblies, site selection, ed-ENM springs, B-factor output
scripts/
  compute.py           all theoretical results  -> results/theory.json, walks.json, fda.json, rc.json, laplace.json  (~30 s)
  simulate.py          all Langevin simulations -> results/langevin.json                               (10-20 min)
  make_figures.py      all figures              -> figures/*.pdf, figures/*.png
  check_numbers.py     prints the numbers quoted in the text, recomputed from results/
  check_enm3d.py       validates enm3d against the two-dimensional lever results (machine precision)
  tetr_analysis.py     the TetR analysis of the write-up -> results/tetr.json                       (~5 s)
  tetr_figures.py      the two TetR figures and the B-factor PDB files
  tetr_example.py      a walk through the ENM3D API on TetR, with the simpler uniform-contraction
                       source; the write-up's own source is the measured one in tetr_analysis.py
notebooks/
  custom_network.ipynb how to run the analysis on an elastic network of your own, from scratch
  figures.ipynb        makes and displays every figure from results/
  tetr.ipynb           the TetR example worked through: source, sink, response, paths, walks,
                       sensitivities, the identity between them, and the mutational-scan comparison
data/
  tetr/                structures and mutational data for the TetR example (see data/tetr/README.md)
results/               the computed results (included, so the figures can be made without rerunning)
figures/               the figures as used in the write-up
```

## Figures

| Write-up | File | Function |
|---|---|---|
| Fig. 1 | `fig_model` | `plotting.fig_model` |
| Fig. 2 | `fig_shortest_paths` | `plotting.fig_shortest_paths` |
| Fig. 3 | `fig_lg_onset` | `plotting.fig_onset` |
| Fig. 4 | `fig_lg_hops` | `plotting.fig_walks` |
| Fig. 5 | `fig_rc_analogy` | `plotting.fig_rc` |
| Fig. 6 | `fig_lg_force` | `plotting.fig_force` |
| Fig. 7 (appendix) | `fig_laplace_paths` | `plotting.fig_laplace_paths` |

## Installation

Python 3.9 or newer. From the top of the repository:

```bash
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -e .                                    # installs leverpaths and its dependencies
pip install -e '.[notebooks]'                       # ... and jupyter, for notebooks/
```

The editable install (`-e`) puts no copy in `site-packages`, so edits to `leverpaths/` take effect
immediately and `import leverpaths` works from any directory. To use the package without installing it,
`pip install -r requirements.txt` and run from the top of the repository, which is also on the import path.

The TetR scripts (`tetr_analysis.py`, `tetr_figures.py`, `tetr_example.py`) and both notebooks resolve
`data/`, `results/` and `figures/` relative to the repository itself, so they run from any directory.
The lever scripts (`compute.py`, `simulate.py`, `make_figures.py`, `check_numbers.py`, `check_enm3d.py`)
still take those paths relative to the working directory: run those from the top of the repository.

## Usage

```bash
python scripts/compute.py        # theory, walk decomposition, FDA, RC circuit
python scripts/simulate.py       # Langevin simulations (optional: results/langevin.json is included)
python scripts/make_figures.py   # or open notebooks/figures.ipynb
python scripts/check_numbers.py  # compare with the numbers in the text
python scripts/check_enm3d.py    # validate the 3D code against the 2D lever
python scripts/tetr_example.py   # the TetR protein example end to end (~1 min)
```

## Using your own elastic network

`leverpaths.enm3d.ENM3D` does not care where the network came from. If you already have a model of your
own, you need a minimum-energy structure and the springs, and you can give the springs in any of three
forms:

```python
from leverpaths.enm3d import ENM3D

net = ENM3D(X, springs, k)                    # (N,3) coordinates, (M,2) indices, (M,) constants
net = ENM3D.from_force_constants(X, K)        # (N,N) matrix of kappa_ij; zeros mean no spring
net = ENM3D.from_hessian(X, H)                # (3N,3N) Hessian of an anisotropic network model
```

`from_hessian` reads the constants off the rank-one off-diagonal blocks, `kappa_ij = -tr(H_ij)`, and
checks each block against `-kappa u u^T`. A Hessian that is not of that form (a Go-like model, an
all-atom Hessian, anything with angular terms) is rejected with the offending pair named; pass springs
and constants directly in that case. The class works in springs throughout because the stiffness
sensitivities are derivatives with respect to `kappa_ij`: the response, the walk hierarchy and the
shortest paths would work for any Hessian, the sensitivities need the decomposition into contacts.

Then say what drives the system and what you are watching:

```python
net.set_source(beads=[...])                   # contract every spring inside a set of beads
net.set_source(beads=[...], min_seq_sep=5)    # ... skipping springs close in sequence
net.set_source(mask=m, weights=-dr)           # per-spring rest-length changes, e.g. measured
net.set_source(f=f)                           # an arbitrary force vector of length 3N

net.set_sink_distance(a, b)                   # separation of two centroids
net.set_sink_contraction(beads=[...])         # summed length of the springs of a site
net.set_sink_displacement(bead, direction)    # one bead along a direction
net.set_sink_vector(g)                        # any linear coordinate, as its gradient
```

and the analyses of the write-up are then available: `response`, `sink_response`, `chi`, `onset`,
`shortest_paths`, `path_weights`, `walk_decomposition`, `sensitivity_onset`, `sensitivity_static`,
`sensitivity_time`, `self_sensitivity` and `per_label`. See the table under
[Three-dimensional networks](#three-dimensional-networks) for what each one computes.

**`notebooks/custom_network.ipynb` walks through all of this** on a small synthetic network defined in
the notebook itself, so it runs with no data files; swap in your own arrays and the rest follows. It
covers the shortest paths and their weights, the walk hierarchy, the time-resolved sensitivity with its
two closed-form limits, and introduces the two **self sensitivities** and the asymmetry coordinate from
scratch, including the identity that makes the coupling the geometric mean of the two self terms. It
also lists the checks worth running on a new system: six zero modes for a connected network in 3D, the
onset sensitivities summing to `D+1`, the static ones to zero, and the identity between the three
sensitivity terms.

Units are yours. Force constants set the time unit through `gamma/kappa`, with `gamma=1` by default;
the sensitivities are logarithmic derivatives, so they are dimensionless and independent of the overall
scale of either.

## Conventions

Units: spring constant scale kappa = 1, friction gamma = 1, lengths in units of the source separation of state A,
so time is in units of gamma/kappa. Beads are numbered 0-6 in the code and 1-7 in the write-up. The spring order is
`model.EDGES`; `model.CLASSES` gives one representative spring of each mirror-symmetry class. The Langevin
simulations use fixed random seeds (`langevin.SEED_*`) and reproduce the numbers in the text exactly.


## Three-dimensional networks

`leverpaths.enm3d.ENM3D` applies the whole analysis to any elastic network, not just the lever.  The
quantities and the section of the write-up they come from:

| quantity | method | notes |
|---|---|---|
| time-resolved response | `sink_response(t)`, `response(t)`, `strain(t)` | Sec. 3.3 |
| shortest paths and weights | `shortest_paths()`, `path_weights()`, `onset(t)` | Sec. 3.7; `sum c_p` equals `g^T(-H)^D f` |
| walk hierarchy | `walk_decomposition(t, dmax)`, `walk_saturation(dmax)` | Sec. 5.3; exact at finite time, truncation residual returned |
| stiffness sensitivity | `sensitivity_time(t)` | Sec. 3.9 |
| its two limits | `sensitivity_onset()`, `sensitivity_static()` | Eq. sens and Eq. staticsens |
| self sensitivities | `self_sensitivity('source'/'sink')` | the network analogues of the intra-domain terms of a two-domain model |
| per-residue aggregation | `per_label(values)` | a mutation perturbs every spring of its residue |

Sign convention: `set_source` shortens the rest lengths of the chosen contacts (`sign=-1`), as in the
notes.  `scripts/check_enm3d.py` embeds the lever in three dimensions and reproduces every
two-dimensional result to machine precision; the time-resolved sensitivity agrees with the finite
differences of `theory.time_sensitivity` to its step size.

For one spring the three sensitivities are not independent:

    |S_cpl| = sqrt(|S_SS| |S_TT|) / |rho|,     rho = chi / sqrt(chi_SS chi_TT)

so the coupling sensitivity is the geometric mean of the two self terms, and the informative second
coordinate is their ratio (which site strains the contact more).  `notebooks/tetr.ipynb` checks this to
machine precision and uses it.
