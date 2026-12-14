pair_style symmetrix/mace/fixedpoint/cuda command
=================================================

pair_style symmetrix/mace/fixedpoint/cuda/kk command
====================================================

.. versionadded:: TBD

Syntax
""""""

.. code-block:: LAMMPS

   pair_style symmetrix/mace/fixedpoint/cuda [keyword value ...]
   pair_style symmetrix/mace/fixedpoint/cuda/kk [keyword value ...]
   pair_coeff * * model.json element1 element2 ...

* ``float32-mixed``: mixed-precision backbone GEMMs (default float32). The fixed-point unknowns, electrostatics and
  the solvers are float64.
* ``solver gmres | unrolled`` (default gmres). ``gmres``: Newton steps with GMRES (Saad and Schultz, 1986) on the
  fixed-point residual, forces by one adjoint GMRES solve. ``unrolled``: the exact replica of the mace-tools damped
  loop (constant charge with renormalisation and the clamped Fermi-level update, or constant Fermi level; float64),
  forces by the reverse sweep through every step (the mace-tools ``use_autograd_forces`` forces). No warm start.
* ``ensemble charge | fermi`` (default: the exported
  ``scf_defaults.constant_charge``, i.e. charge unless ``--scf-defaults`` said otherwise; the checkpoint does not
  record the ensemble): constant total charge or constant Fermi
  level.
* ``total_charge Q`` (e, default 0; constant charge), ``fermi_level mu`` (V; required for constant Fermi level),
  ``fermi_level_start mu0`` (constant charge: the first step's Fermi level; default the model's
  ``fermi_level_offset``).
* ``tol t`` (default 1e-8): stop when the residual is ``t`` times the residual of the starting density (the local
  guess and ``mu0``). ``adjoint_tol t`` (default ``tol``): the same for the adjoint solve.
* ``gmres_restart m`` (default 100), ``max_iterations n`` (default 1000; total GMRES iterations of each start's Newton solve),
  ``max_newton k`` (default 10).
* ``damped_start_steps s`` (default -1: 10 for the non-linear update family, 0 for the affine one) and
  ``damped_start_mixing a`` (default 0.1): damped mixing steps from the cold start before Newton.
* ``warm_start yes/no`` (default yes): start from the previous step's density, Fermi level and adjoint, carried by
  atom ID across atom sorting; the cold start is tried if the warm one fails.
* ``warm_extrapolation k`` (default 2): with ``warm_start yes``, -1 starts from the previous step; k >= 0 starts
  from Kolafa's always-stable predictor of order k over the last k + 2 steps (density, Fermi level and adjoint;
  J. Kolafa, J. Comput. Chem. 25, 335 (2004)). The history restarts after atom sorting or a change of charge, field
  or mask.
* ``krylov_precision float64 | float32`` (default float32): precision of the field-feature mesh inside the GMRES
  products. float32 keeps the float64 Newton residuals and refines the adjoint in float64, so results stay at the
  tolerance (stage 10: forces within 1e-6 eV/A of float64) and large systems run ~10 % faster.
* ``update_jacobian_precision float64 | float32`` (default float32): precision of the update-block Jacobian of
  non-linear update models (the tangent streams of the update MLP; the update and the Newton residual stay float64).
  Stage 13: the graphene models ~10-20 % faster per call, forces within run-to-run noise.
* ``force_gemm_precision float64 | float32`` (default float32): precision of the per-node linear maps of the force
  pass (update-block and layer-mixer reverse, which feed the float32 backbone reverse). Stage 13: gen-04 Cu 3339
  ~1.4 ms per call faster, forces within run-to-run noise.
* ``head_precision float64 | network`` (default network): precision of the per-atom linear maps of the update block.
* ``mesh_spacing h`` (Angstrom, default 0.8) and ``mesh_order P`` (4 to 10, default 7): the B-spline meshes of the
  electrostatic features and the Coulomb energy. Highly charged systems may need a finer mesh.
* ``field Ex Ey Ez``: uniform external field in V/Angstrom (default zero).
* ``fixed_charge_elements El1 El2 ...`` or ``fixed_charge_property i_name``: freeze the monopoles of these atoms
  (models trained with ``fix_monopoles``), as ``symmetrix/mace/vq``. A ``fix_monopoles`` model needs one of the
  two (an error otherwise, as in the mace-tools calculator) unless ``require_fixed_charge_mask no`` is given, which
  runs with nothing frozen.
* ``density_output yes/no`` (default no): write rho (``d_p00 d_p1m1 d_p10 d_p11``) and rho - rho0
  (``d_dp00 ...``) into ``fix property/atom`` per-atom values each step, as ``symmetrix/mace/vq``.
* ``on_failure error | warn`` (default error): what to do when the solve or the adjoint does not converge. With
  ``warn`` the step continues with the energy and forces of the last iterate, and the next step starts cold.
* ``mixing a`` (0 < a <= 1), ``num_scf_steps n`` (>= 2; the loop runs at most n - 1 steps), ``scf_tolerance t``
  (stop on the mean absolute density change): settings of the unrolled solver (default: the model's
  ``scf_defaults``). ``initial_density local_guess`` (the only start in LAMMPS; ASE also takes a given density).
  ``fermi_level_start`` is the loop's first Fermi level. ``gmres`` accepts and ignores them (with a warning).
  With ``solver unrolled`` the 7th global value is the number of loop steps (``gmres``: Newton steps), and a run
  that stops without converging (``max_steps_reached`` or ``diverged``) follows ``on_failure``.

Examples
""""""""

.. code-block:: LAMMPS

   units metal
   atom_style charge
   atom_modify map array
   boundary p p f
   pair_style symmetrix/mace/fixedpoint/cuda/kk total_charge 0 fixed_charge_elements H O
   pair_coeff * * graphene_water.json C H O
   compute fp all pair symmetrix/mace/fixedpoint/cuda/kk
   thermo_style custom step temp pe etotal c_fp[1] c_fp[2] c_fp[3] c_fp[4] c_fp[5] c_fp[6] c_fp[7]

Run with KOKKOS on one GPU and one MPI process, e.g. ``lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.md``.

Description
"""""""""""

Evaluate a MACE FixedPoint (self-consistent field) model exported with ``extract_mace_fixed_point.py``
(mace-tools ``FixedPointCore`` by Chuck Witt, Niamh O'Neill and William J Baldwin). Every step solves for the density
coefficients ``rho`` (charge and atomic dipole per atom) and, at constant charge, the Fermi level ``mu``:
``rho = rho0 + U(v(rho, mu))``, where ``rho0`` is the local guess and ``U`` the learned update of the electrostatic
features ``v`` (potential and field of the density at each atom). The forces are exact derivatives of the energy at
the solution, from one adjoint solve. The mesh code is adapted from Polar and LSCCudaMesh (LAMMPS, GPL).

``symmetrix/mace/fixedpoint/cuda/kk`` builds the graph on the GPU from the KOKKOS neighbor list and adds the forces
on the GPU; ``symmetrix/mace/fixedpoint/cuda`` builds it on the host (same results; for debugging). Both need one
MPI process, ``newton pair on``, atom IDs and an atom map.

Boxes: fully periodic (``p p p``, any triclinic cell) or slabs (``boundary p p f``: the z box length is the cell
height, as mace-tools ``mixed_periodic``). LAMMPS loses atoms that leave a fixed z boundary: place slabs inside the
box (e.g. shift a sheet at z = 0 up by a few Angstrom).

With ``atom_style charge`` the monopoles of ``rho`` are written to ``q`` (model outputs). Do not add another
Coulomb or kspace term.

Restrictions
""""""""""""

Forces only: no virial or stress (the pressure excludes this pair style; LAMMPS warns once) and no per-atom energies.
This is as mace-tools FixedPoint, which has no working stress. NPT is therefore not possible. With a field in a fully
periodic box, the field energy uses unwrapped positions (as mace-tools), so it is not periodic.
Units metal, three dimensions, one MPI process, one GPU. Requires the SYMMETRIX CUDA build with KOKKOS for ``/kk``.

Output
""""""

Through ``compute ID all pair <pair style name>``:

.. list-table::
   :header-rows: 1

   * - Value
     - Quantity
     - Units
   * - ``c_ID[1]``, ``c_ID[2]``, ``c_ID[3]``
     - total dipole x, y, z (sum of q r over unwrapped positions plus atomic dipoles)
     - e Angstrom
   * - ``c_ID[4]``
     - Fermi level
     - V (eV per e)
   * - ``c_ID[5]``
     - GMRES iterations of the forward solve (all Newton steps)
     -
   * - ``c_ID[6]``
     - GMRES iterations of the adjoint solve
     -
   * - ``c_ID[7]``
     - Newton steps
     -

Related commands
""""""""""""""""

:doc:`pair_style symmetrix/mace/vq <pair_symmetrix_mace_vq>`

Default
"""""""

As listed above.
