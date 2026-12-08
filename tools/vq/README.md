# MACE VariationalQuadratic (VQ) models in Symmetrix

Symmetrix evaluates mace-tools VariationalQuadratic models (`VariationalQuadraticCore`, formal charge baseline) on
the CPU (`MACEVQ`, float64) and on NVIDIA GPUs (`MACEVQCuda`; FP32 network by default, `float32-mixed` optional).
Each evaluation solves for the charges and atomic dipoles `p = p0 + dp` at constant total charge:
`dp` minimises `1/2 dp.(J + F) dp + (chi + J p0 + v_ext).dp`, with the Coulomb operator `J`, the learned
per-atom hardness `F` and drive `chi`, and the external-field potential `v_ext`. Forces and stress are
Hellmann-Feynman derivatives at the converged `dp`. Heads, electrostatics and the charge solve are float64 in
every mode.

## 1. Convert a model

```bash
symmetrix_extract_mace -m fit_stage2.model -s H O Na Cl Cu -o model.vq.json
```

The exporter recognises the VQ model and checks what it supports: the formal charge baseline only (p0 = formal
monopoles, no dipoles, no charge-source stage, no oxidation-state mixer), hardness order 0 or 1, constant total
charge. Anything else is refused with a message.

## 2. ASE

```python
from symmetrix.experimental import MACEVQ

atoms.calc = MACEVQ("model.vq.json", device="cuda")   # or device="cpu"
atoms.info["total_charge"] = 0.0                       # default 0
atoms.info["external_field"] = (0.0, 0.0, 0.0)         # V/A, default zero
# atoms.arrays["fixed_charge_mask"]: 1 = monopole frozen at its formal charge (fix_monopoles models)
```

- Boundaries: clusters, slabs (pbc `T T F`, MACE-SCF `mixed_periodic`: 3D reciprocal sum plus the z dipole
  correction) and fully periodic cells.
- `electrostatics`: `"auto"` (mesh for periodic cells and slabs, direct for clusters), `"direct"` (Ewald), or
  `"mesh"`; `mesh_spacing` (0.7 A) and `mesh_order` (8).
- Charge solve: `cg_tol` (1e-6), `cg_max_iter`, `warm_start`, `cg_extrapolation_order` (2: Kolafa's
  predictor over the last 4 solutions; -1: previous solution), `cg_preconditioner` (GPU default `"two_level"`,
  CPU `"none"`), `cg_coarse_waves` (200), `cg_coarse_rebuild_every` (1000; earlier if the solves slow down).
- Properties: energy, forces, stress, charges, dipole, `fermi_level` (NaN when no monopole is free),
  `density_coefficients`, `delta_density`, `cg_iterations`.

## 3. LAMMPS

```
pair_style symmetrix/mace/vq/cuda mesh 0.7 total_charge 0 fixed_charge_elements H O
pair_coeff * * model.vq.json Cu H O
```

See `pair_symmetrix/pair_symmetrix_mace_vq.rst` for all keywords (fields, fixed-charge property, CG settings,
preconditioner). One MPI process; `boundary p p f` for slabs. In a KOKKOS build,
`-k on g 1 -sf kk -pk kokkos newton on neigh half` selects `symmetrix/mace/vq/cuda/kk`, which builds the graph on
the GPU from the KOKKOS neighbor list (same keywords and results; about 1.4x faster at 10k atoms and above).

### Outputs: total dipole, Fermi level, per-atom charges and atomic dipoles

```
fix rho all property/atom d_p00 d_p1m1 d_p10 d_p11 d_dp00 d_dp1m1 d_dp10 d_dp11
pair_style symmetrix/mace/vq/cuda mesh 0.7 total_charge 0 fixed_charge_elements H O density_output yes
pair_coeff * * model.vq.json Cu H O
compute vq all pair symmetrix/mace/vq/cuda
thermo_style custom step time temp pe etotal press pzz c_vq[1] c_vq[2] c_vq[3] c_vq[4]
dump d1 all custom 100 traj.bin id type x y z d_p00 d_p1m1 d_p10 d_p11
dump_modify d1 sort id colname d_p00 p00 colname d_p1m1 p1m1 colname d_p10 p10 colname d_p11 p11
```

Whole system, every step, from `compute ID all pair <pair style name>` (use in thermo, variables, `fix ave/time`):

| value | quantity | units |
|---|---|---|
| `c_ID[1]` `c_ID[2]` `c_ID[3]` | total dipole x, y, z: sum of q_i r_i (unwrapped positions) + atomic dipoles | e A |
| `c_ID[4]` | Fermi level (NaN when no monopole is free) | eV |
| `c_ID[5]` | conjugate gradient iterations of the last charge solve | |

Per atom, with `density_output yes`: the density coefficients p{l}{m} (l = 0 charge, l = 1 atomic dipole, real
spherical harmonics) written every step into `fix property/atom` values, which must be defined first:

| per-atom value | l, m | quantity | units |
|---|---|---|---|
| `d_p00` | 0, 0 | charge (= `q`) | e |
| `d_p1m1` | 1, -1 | atomic dipole, y | e A |
| `d_p10` | 1, 0 | atomic dipole, z | e A |
| `d_p11` | 1, 1 | atomic dipole, x | e A |
| `d_dp00` ... `d_dp11` | | the same for `dp` (the solved part: `p00 - dp00` = formal charge, l = 1 equal) | |

- LAMMPS names cannot contain `-`, so m = -1 is written `m1`. Define the `p` set, the `dp` set, or both.
- A dump file name ending in `.bin` gives a binary dump (`tools/binary2txt` converts it); `dump_modify colname`
  sets the column names in text and binary headers.
- These are the same numbers as the ASE calculator's `density_coefficients` and `delta_density` (same order:
  q, d_y, d_z, d_x).
- Do not use LAMMPS `compute dipole` for the total dipole: it sees only `q`, not the atomic dipoles.
- Without `density_output yes` nothing is written and nothing is computed in addition.

## 4. Performance (RTX 5090, FP32 network, mesh, cg_tol 1e-6)

LAMMPS NVE MD, n x n x 1 copies of a 294-atom Cu/water cell, ms/step (8 to 19 CG iterations per step):

| atoms | 294 | 2646 | 10584 | 29400 |
|---|---|---|---|---|
| `vq/cuda/kk` (device graph) | 5.6 | 8.6 | 25.6 | 75.8 |
| `vq/cuda` (host graph) | 5.8 | 12.3 | 34.8 | 105.6 |

The 5090 numbers above predate the solver speed-ups below. RTX 4090, `vq/cuda/kk`, same runs, before / after
them (same CG iterations): 294 atoms 6.09 / 3.86, 2646 atoms 10.24 / 8.03, 10584 atoms 35.30 / 27.17, 29400 atoms
108.63 / 81.57 ms/step; 10836-atom slab 43.9 / 32.1 ms/step. The speed-ups: a potential-only mesh operator for the
CG iterations (cached B-spline weights and influence function, real-to-complex FFTs, warp-per-atom gather), float32
storage of the two-level coarse space (`cg_coarse_float32`, accumulation in double), and the CG loop on the GPU
(`cg_device_loop`, used from `cg_device_loop_min_atoms` = 1000 atoms; below that the host loop is faster). The three
switches are attributes of the `MACEVQCuda` class, for testing; the defaults are used by ASE and LAMMPS.

The CPU class is about 140 us/atom/step on 16 threads. On the systems of the mace-tools speed tests (same model,
D3 off, 300 K Langevin, both codes at cg_tol 1e-6 with the two-level preconditioner and a Kolafa order-2 warm
start), ms/step for 1536 / 3339 / 10836 atoms: mace-tools 35.9 / 47.8 / 108.9, Symmetrix ASE 13.4 / 21.0 / 56.1,
LAMMPS `vq/cuda/kk` 6.2 / 9.9 / 30.9. Energies agree within 3e-4 meV/atom and forces within 6e-5 eV/A.

## 5. Limits

- Formal charge baseline models only (see section 1); constant total charge (no constant-potential mode).
- One MPI process in LAMMPS (the charge solve couples all atoms); no per-atom virial.
- The GPU class runs the network, heads, electrostatics and the preconditioner on the device and the CG
  recurrence on the host (one device operator application per iteration). The graph is built on the host, except
  in LAMMPS `vq/cuda/kk`.
- Direct (Ewald) electrostatics on the GPU are O(N^2): use the mesh beyond a few thousand atoms.

## 6. Credits

- The model: mace-tools VariationalQuadratic and its two-level CG preconditioner (`vq_preconditioner.py`).
- The matrix-free projected conjugate gradient follows LAMMPS `fix electrode/conp` (ELECTRODE package;
  Ahrens-Iwers et al., J. Chem. Phys. 157, 084801 (2022)); the charge-conserving projection is from Gingrich,
  MSc thesis (2010). The total-charge treatment and warm starts follow LAMMPS `fix qeq/reaxff` (Aktulga, Fogarty,
  Pandit, Grama, Parallel Computing 38, 245-259 (2012)). No LAMMPS code is copied.
- Warm-start extrapolation: J. Kolafa, J. Comput. Chem. 25, 335 (2004) (always-stable predictor-corrector).
