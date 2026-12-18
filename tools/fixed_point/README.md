# MACE FixedPoint (self-consistent field) models in Symmetrix

Symmetrix evaluates mace-tools FixedPoint models (`FixedPointCore`, by Chuck Witt, Niamh O'Neill and William J
Baldwin) on NVIDIA GPUs (`MACEFixedPointCuda`; float32 network, float64 fixed point, heads and electrostatics).
Each evaluation solves for the density coefficients `rho` (a charge and an atomic dipole per atom) and, at constant
charge, the Fermi level `mu`:

    rho = rho0 + U(x, v(rho, mu))

`rho0` is the local (field-independent) guess, `v` the electrostatic features (potential and field of the density
at each atom, 4 per Gaussian width) and `U` the learned on-site update block. The forces are exact derivatives of the
energy at the solution, from one adjoint solve (the implicit-function-theorem adjoint, as the mace-tools GMRES
prototype `fixed_point_gmres.py`). A second solver replays the mace-tools damped loop exactly (`solver unrolled`).

## 1. Convert a model

```bash
symmetrix_extract_mace -m fit.model -s H C O Na Cl -o model.json
# optional: unrolled-loop settings recorded in the JSON (else the exporter's 200 0.1 1e-7 true, the mace-tools training loop)
symmetrix_extract_mace -m fit.model -s H C O Na Cl --scf-defaults 100 0.1 1e-7 true -o model.json
```

The exporter recognises a `FixedPointCore` model and refuses anything it does not support, naming the block:

- update blocks `OneBodyVariableUpdate` (affine) and `OneBodyScaledNonLinearUpdate` (with `MLPNonLinearity`),
  with `BiasedLinearPotentialEmbedding`;
- electron readouts `OneBodyMLPFieldReadout`, `SmoothDevReadout` (with `ZeroOffsetScalarNormReadout`), or none;
- Channel width C any multiple of 32 from 32 to 256 (checked: 32, 64, 96, 128, 256), density and feature max_l 1,
  `mixed_periodic` boundaries.

## 2. ASE

```python
from symmetrix.experimental import MACEFixedPoint

atoms.calc = MACEFixedPoint("model.json")
atoms.info["total_charge"] = 0.0                        # constant charge (default 0)
atoms.arrays["fixed_charge_mask"] = mask                 # 1 = monopole frozen at its formal charge (fix_monopoles)
atoms.info["external_field"] = (0.0, 0.0, 0.0)          # V/A, default zero
```

- `solver`: `"gmres"` (default; Newton steps with GMRES) or `"unrolled"` (the mace-tools loop; `mixing`,
  `num_scf_steps`, `scf_tolerance`, `initial_density` = `"local_guess"` or an [N, 4] array).
- `ensemble`: `"charge"` or `"fermi"` (default: `scf_defaults.constant_charge` from the export, i.e. `"charge"` unless
  `--scf-defaults` said otherwise; the checkpoint does not record the ensemble); `fermi_level`,
  `fermi_level_start` (default: the model's `fermi_level_offset`).
- `tol` (1e-8): Newton stops at |r| <= tol |r(rho0, mu_start)|; `adjoint_tol` (default `tol`); `gmres_restart`
  (100), `max_iterations` (1000), `max_newton` (10).
- `warm_start` (True) and `warm_extrapolation_order` (2: Kolafa's predictor over the last 4 solutions; -1: the
  previous solution). `warm_start_max_displacement` (0.5 A): a call whose atoms or cell moved further than this since
  the previous call starts cold and restarts the history (e.g. the frames of a dataset; a warm start far from the
  solution can reach another root of the graphene models).
- `require_fixed_charge_mask` (True): a `fix_monopoles` model without `atoms.arrays["fixed_charge_mask"]` raises, as
  in mace-tools; False runs with nothing frozen. LAMMPS: `fixed_charge_elements` / `fixed_charge_property` are
  required unless `require_fixed_charge_mask no`.
- `krylov_precision` (`"float32"`): precision of the field-feature mesh inside the GMRES products. Newton
  residuals stay float64 and the adjoint is refined against a float64 residual, so results stay at the tolerance.
  `"float64"` gives the all-float64 solver.
- `update_jacobian_precision` (`"float32"`): the tangent streams of the update MLP that build the update-block
  Jacobian (non-linear update models); the update itself and the Newton residual stay float64.
- `force_gemm_precision` (`"float32"`): the per-node linear maps of the force pass (update-block and layer-mixer
  reverse, which feed the float32 backbone reverse). The adjoint solve stays float64. `"float64"` for either option
  restores the all-float64 path.
- `mesh_spacing` (0.8 A) and `mesh_order` (7); `head_precision` (`"network"` or `"float64"`).
- Properties: energy, forces, charges, dipole, `fermi_level`, `density_coefficients` (q, p_y, p_z, p_x),
  `local_density` (rho0), `iterations` ([forward, adjoint] GMRES), `newton_steps`, `scf_steps`, `converged`,
  `status`, `residual_norm`. No stress.

## 3. LAMMPS

```
units metal
atom_style charge
atom_modify map array
boundary p p f
pair_style symmetrix/mace/fixedpoint/cuda/kk total_charge 0 fixed_charge_elements H O Na Cl
pair_coeff * * model.json C Cl H Na O
compute fp all pair symmetrix/mace/fixedpoint/cuda/kk
thermo_style custom step temp pe etotal c_fp[1] c_fp[2] c_fp[3] c_fp[4] c_fp[5] c_fp[6] c_fp[7]
```

Run with `lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.md` (one MPI process, one GPU). The keywords
match the ASE options (`solver`, `ensemble`, `total_charge`, `fermi_level`, `tol`, `warm_extrapolation`,
`krylov_precision`, `update_jacobian_precision`, `force_gemm_precision`, `mesh_spacing`, `mesh_order`, `field`, `fixed_charge_elements` / `fixed_charge_property`,
`density_output`, `on_failure`, `require_fixed_charge_mask`, the unrolled-loop settings); see `pair_symmetrix/pair_symmetrix_mace_fixed_point.rst`.
`c_fp[1..3]` total dipole (e A), `c_fp[4]` Fermi level (V), `c_fp[5]` forward GMRES iterations, `c_fp[6]` adjoint
GMRES iterations, `c_fp[7]` Newton steps (unrolled: loop steps). With `density_output yes` the per-atom density
(`d_p00 d_p1m1 d_p10 d_p11`) and rho - rho0 (`d_dp00 ...`) go into `fix property/atom` values, as for the VQ pair
style. Slabs: `boundary p p f` (mace-tools `mixed_periodic`); keep the atoms inside the z box.

## 4. Accuracy and performance (RTX 5090)

Defaults against a float64 reference at tol 1e-10, mesh 0.4 A / order 10, on 2k–13k atom Cu / water and
graphene / water / ions systems: forces within 2e-5 eV/A (mesh) and 1e-6 eV/A (solver), Fermi level within 5e-8 V.
The float32 Krylov mesh changes energies by <= 1.2e-7 eV, forces by <= 8e-7 eV/A, the Fermi level by <= 5e-8 V and
the charges by <= 1.3e-7 e (the same as float64 at tol 1e-8). NVE energy drift does not depend on the solver
settings (tol 1e-8 / 1e-6, float64 / float32 Krylov).

LAMMPS NVE MD, `cuda/kk`, 300 K, 0.5 fs, ms/step (million steps per day):

| system | atoms | Krylov mesh | ms/step | million steps/day |
|---|---|---|---|---|
| graphene / water | 2134 | float64 | 10.9 | 7.9 |
| Cu(111) / water | 3339 | float32 | 17.2 | 5.0 |
| graphene / water / ions | 8496 | float32 | 28.6 | 3.0 |
| Cu(111) / water | 13356 | float64 | 65.5 | 1.3 |

The float32 Krylov mesh (now the default) saves 5–12 % against float64. Per step the
Newton-GMRES solve takes 15–50 operator products; the graphene (non-linear update) models need 3–4 Newton steps.
`tol 1e-6` is about 10 % faster again, with forces within 3e-5 eV/A of the reference.

The MD table predates the stage 13 kernel changes (float32 update-block Jacobian and force-pass maps, coalesced and
fused electron readout reverse). Per energy + force call (Python, cold start, median of 15) they bring Cu(111) /
water 3339 from 20.4 to 16.1 ms and graphene / water 2134 from 16.4 to 12.9 ms, with forces within the run-to-run
noise (<= 1e-6 eV/A); the MD table is to be re-measured.

## 5. Limits

- Forces only: no stress or virial (as mace-tools FixedPoint), so no NPT.
- Constant charge or constant Fermi level; pbc `T T T` or `T T F`; no open clusters.
- One GPU, one MPI process; the graph is built on the GPU in `cuda/kk`, on the host in `cuda`.
- Channel widths: multiples of 32 from 32 to 256 (the GPU kernels run one thread per channel).
- The ions graphene model is outside its training data for net-charged frames beyond the training set (e.g. +-2 e
  or large sheets): the solve may diverge or find an unphysical fixed point. This is model behaviour, also in
  mace-tools.

## 6. TODO

Other mace-tools blocks (update blocks `OneBodyScaledDPNonLinearUpdate`, `LowMemOneBodyLinearUpdateBiased`, other
potential embeddings, `ShallowNonLinearity`, `SkipMLPLinearity`, `ManyBodyUpdate` mixers, other field readouts,
`formal` / `lsc` / `local` charge baselines, `PerAtomFormalChargesBlock`, other interaction blocks), quadrupole
features, open clusters, stress, multi-GPU / MPI, a CPU evaluator and mesh, extended-Lagrangian propagation of rho
and lambda in MD, a deflation or coarse-space preconditioner for metals (block-Jacobi does not help: the slow modes
of Cu are ~150 collective outlier eigenvalues), channel widths that are not multiples of 32 or above 256.

## 7. Credits

- The model and the unrolled loop: mace-tools `FixedPointCore` by Chuck Witt, Niamh O'Neill and William J Baldwin.
- GMRES: Y. Saad and M. H. Schultz, SIAM J. Sci. Stat. Comput. 7, 856–869 (1986).
- Inexact Newton forcing terms: S. C. Eisenstat and H. F. Walker, SIAM J. Sci. Comput. 17, 16–32 (1996).
- Warm-start extrapolation: J. Kolafa, J. Comput. Chem. 25, 335–342 (2004).
- The adjoint forces: the implicit-function-theorem adjoint of the mace-tools GMRES prototype.
- The meshes: adapted from Symmetrix `LSCCudaMesh` and the MACEPolar pair style (B-splines, spreading, cuFFT and
  gathering; LAMMPS, GPL, see `pair_symmetrix/LICENSE`); the multi-width feature mesh follows MACEPolar
  (`bilinear`, `features`). No other LAMMPS code is copied.
