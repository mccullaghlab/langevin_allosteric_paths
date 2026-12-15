"""Code for "Allosteric Paths from the Langevin Equation" (McCullagh, Uttenweiler, Stock).

Modules
  model      the two-dimensional lever elastic network (geometry, energy, forces, Hessian, minimization)
  theory     linear response in time, onset paths, stiffness sensitivities, static path expansion
  walks      decomposition of the response by the number of springs crossed (walk hierarchy)
  fda        static force distribution analysis: self-stress, linear prediction, minimized states, line integral
  langevin   paired overdamped Langevin simulations
  decomp     three bookkeepings of the response beyond the onset (walks, skeleton paths, powers of H)
  rc         RC-circuit (Wheatstone bridge) analogy
  plotting   the figures of the write-up

Three-dimensional networks (any structure, e.g. a protein read from a PDB file)
  enm3d      paths, walks, time-resolved response and all the sensitivities for a general 3D network
  pdbio      PDB parsing, biological assemblies, site selection, ed-ENM springs, B-factor output
"""
