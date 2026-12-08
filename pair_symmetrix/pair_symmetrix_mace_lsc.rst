pair_style symmetrix/mace/lsc command
===================================

pair_style symmetrix/mace/lsc/cuda command
========================================

pair_style symmetrix/mace/lsc/cuda/kk command
===========================================

.. versionadded:: TBD

Syntax
""""""

.. code-block:: LAMMPS

   pair_style symmetrix/mace/lsc direct [field Ex Ey Ez]
   pair_style symmetrix/mace/lsc mesh spacing [order P] [field Ex Ey Ez]
   pair_style symmetrix/mace/lsc/cuda direct [float32-mixed] [field Ex Ey Ez]
   pair_style symmetrix/mace/lsc/cuda mesh spacing [order P] [float32-mixed] [field Ex Ey Ez]
   pair_style symmetrix/mace/lsc/cuda/kk mesh spacing [order P] [float32-mixed] [field Ex Ey Ez]
   pair_coeff * * model.json element1 element2 ...

* ``direct`` selects the complete-system reference evaluator (one MPI process).
* ``mesh spacing`` selects CPU or GPU mesh electrostatics with a target
  grid spacing in Angstrom and analytic forces and global stress. Requires
  periodicity in all three directions, or a single-rank slab (``boundary p p f``). CPU mesh requires the FFTW-enabled
  mesh build; GPU mesh uses cuFFT in the CUDA build.
* ``order P`` selects the B-spline order (default 8, supported range 4-10).
* ``float32-mixed`` selects Polar-style mixed neural GEMMs on CUDA; the default
  GPU neural mode is FP32. The CPU style uses float64.
* ``field Ex Ey Ez`` supplies the model's external-field vector in eV/(e Angstrom).
  Its energy convention follows the original LSC calculator: plus field dot dipole.
* ``density_output yes/no`` (default no): every step, write each atom's density coefficients (charge and
  atomic dipole) into per-atom values that ``dump custom`` can output. See "Output" below.
* One element symbol must be supplied for every LAMMPS atom type.

Examples
""""""""

.. code-block:: LAMMPS

   units metal
   pair_style symmetrix/mace/lsc/cuda direct float32-mixed
   pair_coeff * * water-stage2-energy.json H O
   compute mu all pair symmetrix/mace/lsc/cuda
   thermo_style custom step pe temp press c_mu[1] c_mu[2] c_mu[3]

Total dipole in the thermo output, per-atom charges and atomic dipoles in a binary dump (see "Output" below):

.. code-block:: LAMMPS

   fix rho all property/atom d_p00 d_p1m1 d_p10 d_p11
   pair_style symmetrix/mace/lsc/cuda mesh 0.7 density_output yes
   pair_coeff * * model.json H O
   compute mu all pair symmetrix/mace/lsc/cuda
   thermo_style custom step time temp pe etotal press pzz c_mu[1] c_mu[2] c_mu[3]
   dump d1 all custom 100 traj.bin id type x y z d_p00 d_p1m1 d_p10 d_p11
   dump_modify d1 sort id colname d_p00 p00 colname d_p1m1 p1m1 colname d_p10 p10 colname d_p11 p11

Description
"""""""""""

Evaluate an exported local split charge MACE model, including local energy,
learned charge transfers, atomic dipoles and electrostatic energy. CUDA uses the
native specialized LSC evaluator. Electrostatics and physical reductions use
float64 in both GPU neural modes. The export must include the learned weights,
radial splines and electrostatic parameters accepted by the LSC architecture
validator.

Energy and global virial are returned directly. Per-atom energies sum to the
total energy. With ``atom_style charge``, predicted partial charges are written
to the atom ``q`` array; they are model outputs, not independent dynamical
variables. Do not add another Coulomb or kspace contribution to this potential.
See "Output" below for the total dipole and the per-atom charges and atomic
dipoles.

Output
""""""

**Total dipole** (every step, through ``compute ID all pair <pair style name>``,
e.g. ``symmetrix/mace/lsc/cuda``; with ``-sf kk`` the same line works):
``c_ID[1]``, ``c_ID[2]``, ``c_ID[3]`` are the x, y, z components in e Angstrom.
They are the formal-charge dipole (unwrapped positions), the charge-transfer
dipole (physical neighbor image vectors) and the atomic dipoles. Do not use
``compute dipole``: it sees only ``q``. LSC models have no Fermi level.

**Per-atom density coefficients** (``density_output yes``). Each atom carries
a charge and an atomic dipole, the coefficients of l = 0 and l = 1 (real
spherical harmonics) in the model's density basis. They are written every step
into these per-atom values, which must be defined first (otherwise the run
stops with an error naming the line to add):

.. code-block:: LAMMPS

   fix rho all property/atom d_p00 d_p1m1 d_p10 d_p11

.. list-table::
   :header-rows: 1

   * - Per-atom value
     - l, m
     - Quantity
     - Units
   * - ``d_p00``
     - 0, 0
     - charge (equal to ``q``)
     - e
   * - ``d_p1m1``
     - 1, -1
     - atomic dipole, y component
     - e Angstrom
   * - ``d_p10``
     - 1, 0
     - atomic dipole, z component
     - e Angstrom
   * - ``d_p11``
     - 1, 1
     - atomic dipole, x component
     - e Angstrom

The names follow ``p{l}{m}``; LAMMPS names cannot contain ``-``, so m = -1 is
written ``m1``. Use them in ``dump custom`` like any per-atom value. A dump
file name ending in ``.bin`` writes a binary dump (read it back with
``tools/binary2txt``); ``dump_modify colname d_p00 p00`` renames a column in
the header of text and binary dumps. Atom-style variables can use them directly
(e.g. ``variable dz atom d_p10``). Without ``density_output yes`` nothing is
written and there is no extra cost. With several MPI processes each process
writes its own atoms.

Restrictions
""""""""""""

The style requires three dimensions, ``units metal``, atom IDs and
``newton pair on``. Direct mode requires one MPI process and supports nonperiodic
clusters, slabs or boxes periodic in all three directions. Mesh mode supports one or
more MPI processes and requires periodicity in all three directions, except for
slabs, which run on one MPI process. A slab uses ``boundary p p f`` (fixed, not
shrink-wrapped, z): as MACE-SCF ``mixed_periodic`` it adds the z dipole correction
``field_constant * M_z^2 / (2V)`` to the 3D reciprocal sum over the box, so the z
box length sets the vacuum. Slab xz/yz stress follows the MACE-SCF convention and
depends on the x/y wrapping of atoms; do not couple a barostat to those components.
The style does not support per-atom virials or binary restart storage of the model. Supply
``pair_style`` and ``pair_coeff`` again after reading a restart.

The mesh solver follows Polar's B-spline assignment, dipole Hessian gathering
and Fourier kernel/cell derivatives. It replaces only electrostatics: the native
LSC reverse pass still includes the dependence of learned charges and dipoles
on positions. Refining spacing or increasing spline order reduces the mesh
approximation error. Choose either ``direct`` or ``mesh``; direct is the default.

.. versionchanged:: TBD

Mesh mode supports normal multi-rank ``run`` commands. The pair evaluates owned
atoms and exchanges features, charge contributions, potentials and force
derivatives with neighboring processes. LAMMPS sums rank energy, global virial
and dipole contributions, and returns ghost per-atom energies to their owners.
Atom migration and sorting are handled by rebuilding the model graph from the
current atom and neighbor lists at each force evaluation. Mesh communication
plans are rebuilt when the box or processor subdomains change. The pair
responds to LAMMPS grid-reset notifications after processor rebalancing, so
all processes recreate communication plans together.

The GPU mesh uses double-precision cuFFT and mesh operations like Polar, while
neural layers retain their FP32 or mixed setting. One-process mesh operations
stay on the GPU. With multiple processes, mesh assignment, local Fourier
transforms, potentials and analytic derivatives run on the GPU; grid halos and
Fourier remaps use host-staged MPI transfers. Each process uses the CUDA device
visible to it. Assign devices through the job launcher for multi-GPU runs;
validation on two processes sharing one GPU does not establish multi-GPU scaling.

For multiple MPI processes, retain the original ``/cuda`` pair and launcher
without ``-sf kk``, which would otherwise select the one-process Kokkos variant.

The CUDA styles require a CUDA-enabled libsymmetrix build. The plain ``/cuda``
style also supports the staged MPI interface described above. The optional
``/cuda/kk`` style requires CUDA Kokkos and currently runs on one MPI process.
It uses the same model, local kernels and electrostatics; graph construction,
periodic-image mapping, forces and predicted charges stay on the GPU. It
supports both ``direct`` and ``mesh`` settings, clusters and periodic boxes,
global virial, dipoles and per-atom energies. It requires
``atom_modify map yes``, ``array`` or ``hash``. Models outside the validated LSC
architecture family are rejected.

.. versionadded:: TBD

Use the Kokkos launcher like Polar, for example::

   mpirun -np 1 lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.lammps

With ``-sf kk``, the existing ``pair_style symmetrix/mace/lsc/cuda`` command
selects the new device path automatically when it is built. Use the full
``symmetrix/mace/lsc/cuda/kk`` name for ``compute pair`` when selecting it
explicitly. Candidate neighbors are filtered at the physical cutoff every
force evaluation, including steps that reuse the LAMMPS neighbor list. Atom
sorting is handled by mapping model rows to the current local atom slots.

For one MPI process, local periodic ghost features are published by the native
evaluator and no H1/H2 MPI transport or host feature readback is performed.
This does not change the multi-process exchange sequence. The iterative build,
regression and benchmark entry points are documented in ``tools/lsc/README.md``.

The CUDA pair selects receiver-batched second-layer reverse convolution,
following Polar's reuse of receiver adjoints and shared neighbor geometry.
It uses the model's exported CG coefficients and retains FP32/mixed neural
arithmetic with double physical reductions. The native Python class also
exposes the legacy reverse path for numerical and performance comparison.

Updating the optional atom ``q`` array uses physical-only charge readback.
Per-atom energy requests use physical-only local/charge outputs and currently
retain the full force-diagnostic readback to obtain the density gradient.
Ordinary MD with global energy and virial output leaves neural diagnostics on
the device.
