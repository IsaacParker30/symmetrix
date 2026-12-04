pair_style symmetrix/mace/vq command
====================================

pair_style symmetrix/mace/vq/cuda command
=========================================

pair_style symmetrix/mace/vq/cuda/kk command
============================================

.. versionadded:: TBD

Syntax
""""""

.. code-block:: LAMMPS

   pair_style symmetrix/mace/vq [direct | mesh spacing [order P]] [keyword value ...]
   pair_style symmetrix/mace/vq/cuda [direct | mesh spacing [order P]] [float32-mixed] [keyword value ...]
   pair_coeff * * model.vq.json element1 element2 ...

* ``direct`` (default): direct electrostatic sums: real space for clusters, Ewald for periodic boxes and slabs.
* ``mesh spacing``: native mesh electrostatics with a target grid spacing in Angstrom (periodic boxes and slabs).
* ``order P``: B-spline order of the mesh (default 8, 4 to 10).
* ``float32-mixed`` (CUDA): mixed-precision neural GEMMs; the default GPU network is FP32. The CPU style is float64.
  Heads, electrostatics and the charge solve are float64 in every mode.
* ``field Ex Ey Ez``: uniform external field in V/Angstrom (default zero); energy plus field dot dipole.
* ``total_charge Q``: total charge in e (default 0).
* ``fixed_charge_elements El1 El2 ...``: freeze the monopoles of these elements at their formal charges.
* ``fixed_charge_property i_name``: freeze the monopoles of atoms whose integer per-atom property ``i_name``
  (``fix property/atom i_name``) is 1 (0 or 1 per atom). Use one of the two fixed-charge keywords.
* ``cg_tol tol`` (default 1e-6), ``cg_max_iter n`` (default 2000), ``warm_start yes/no`` (default yes): projected
  conjugate gradient of the charge solve; stop at a relative projected residual ``tol``.
* ``cg_extrapolation_order k`` (default 2): warm start from Kolafa's always-stable predictor of order ``k`` over the
  last ``k + 2`` solutions; ``-1`` uses the previous solution. The history restarts when the atoms are reordered
  (the guess is then the previous solution carried by atom ID) or the fixed charges, total charge or field change.
* ``cg_preconditioner none | block_jacobi | two_level`` (CUDA; default ``two_level``): block Jacobi on the per-atom
  4x4 blocks, plus (``two_level``) a coarse correction on plane waves of the ``cg_coarse_waves m`` (default 200)
  shortest reciprocal vectors on the free monopoles. The coarse space is rebuilt every ``cg_coarse_rebuild_every K``
  (default 1000) force evaluations, earlier when two consecutive solves need clearly more iterations than just after
  the last build, when the box changes by more than 2 %, and when the fixed charges change (a per-step change of
  ``fixed_charge_property`` rebuilds every step). Clusters use block Jacobi. The preconditioner changes only the number of iterations, not the
  converged solution; if it breaks down, the solve is repeated without it.
  The CPU style has no preconditioner.
* One element symbol must be supplied for every LAMMPS atom type.

Examples
""""""""

.. code-block:: LAMMPS

   units metal
   atom_style charge
   atom_modify map array
   boundary p p p
   pair_style symmetrix/mace/vq/cuda mesh 0.7 total_charge 0 fixed_charge_elements H O
   pair_coeff * * model.vq.json Cu H O
   compute vq all pair symmetrix/mace/vq/cuda
   thermo_style custom step pe temp press c_vq[1] c_vq[2] c_vq[3] c_vq[4] c_vq[5]

Description
"""""""""""

Evaluate a MACE VariationalQuadratic model exported with ``extract_mace_vq.py`` (formal charge baseline, as
mace-tools' VariationalQuadratic). Each force evaluation solves for the charges and atomic dipoles
``p = p0 + dp`` at constant total charge: ``dp`` minimises ``1/2 dp.(J + F) dp + (chi + J p0 + v_ext).dp``, with the
Coulomb operator ``J``, the learned per-atom hardness ``F`` and drive ``chi``, and the external-field potential
``v_ext``. Forces are Hellmann-Feynman derivatives at the converged ``dp``.

The fixed-charge keywords apply only to models trained with ``fix_monopoles`` (as in mace-tools); such a model
without either keyword freezes nothing and warns. If every monopole is frozen, the requested total charge cannot
be reached and the Fermi level is undefined (NaN).

Energy and the global virial are returned directly; per-atom energies sum to the total energy. With
``atom_style charge``, the predicted partial charges are written to ``q``; they are model outputs, not independent
variables. Do not add another Coulomb or kspace contribution. The five ``compute pair`` values are the Cartesian
total dipole (e Angstrom, from unwrapped positions), the Fermi level (eV) and the number of conjugate gradient
iterations of the last solve. The solve starts from the previous step's ``dp``, carried by atom ID across
reneighboring and atom sorting.

A slab uses ``boundary p p f`` (fixed, not shrink-wrapped, z): as MACE-SCF ``mixed_periodic`` the 3D reciprocal
sum over the box is corrected by ``field_constant * M_z^2 / (2V)``, so the z box length is the cell height.

Restrictions
""""""""""""

The style requires three dimensions, ``units metal``, atom IDs, ``atom_modify map yes``, ``array`` or ``hash``,
``newton pair on`` and one MPI process (the charge solve couples all atoms). It supports clusters, slabs
(``boundary p p f``) and boxes periodic in all three directions. Per-atom virials and binary restart storage of the
model are not supported. The CUDA style builds the graph on the host and runs the network, heads and
electrostatics on the GPU and the conjugate gradient iterations on the host, one GPU operator application per
iteration. In a KOKKOS build with CUDA, ``symmetrix/mace/vq/cuda/kk`` (selected by ``-sf kk``) takes the same
keywords and builds the graph on the GPU from the KOKKOS device neighbor list (``-k on g 1 -sf kk -pk kokkos
newton on neigh half``); species and positions are copied to the host for the charge solve.
