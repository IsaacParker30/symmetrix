# LSC development changes on `lsc-symmetrix-ijp-dev`

Base: the clean LSC release `lsc-clean-20261124` (commit `81de681`). This branch adds three groups of changes, each
validated against native MACE-SCF (`MACELocalSplitCharges`, float64) on a MoS2 / water / NaCl LSC model
(`xavi-mos2-h2o-nacl-lsc-l1_stage2`, two interactions, 128 channels, non-linear second-layer readout).

## 1. Build fix for CUDA 13 (nvcc 13.4)

`libsymmetrix/source/mace_foundation_cuda.hpp`: `v.get<double>()` / `x.get<Precision>()` on dependent JSON types
become `v.template get<double>()` / `x.template get<Precision>()`. nvcc 13.4 rejects the old form. No behaviour change.

## 2. Non-linear second-layer energy readout

MACE-SCF LSC models may use a `NonLinearReadoutBlock` (`128x0e+128x1o -> hidden 0e -> scaled SiLU -> 1x0e`) as the
energy readout of the last interaction layer. The release accepted only `LinearReadoutBlock`.

- Exporter (`symmetrix/source/symmetrix/extract_mace_lsc.py`): `_validate_energy_readout` accepts a linear layer 0
  and a linear or non-linear layer 1. The non-linear form must have a scalar hidden layer, one head, and the scaled
  SiLU, which is checked by probing its scale. Layer 1 is exported as `readout_1 = {linear_1, act, linear_2}`; the
  hidden width is free.
- CPU (`mace_lsc.cpp`): `EnergyReadout` (linear or MLP). The reverse pass recomputes the hidden layer from the
  features. `energy_readout_weights()` raises for a non-linear layer instead of returning an empty vector.
- CUDA (`mace_lsc_cuda_parameters.cpp`, `mace_lsc_cuda.cpp`, `mace_lsc_cuda_reverse.cuh`): loader,
  `DeviceData::readout` / `readout_reverse`, and kernels `readout_silu` / `readout_silu_reverse`.
- Mixed precision (`mace_lsc_cuda_parameters.cpp` `mixed_matrix`): half-precision weight copies were made only when
  the *forward* tensor-core guard could pass. The reverse GEMM of the 128 -> 16 readout passes its guard above about
  21,800 atoms, which made `float32-mixed` crash (`map::at`). Copies are now made when either guard can pass
  (`(in%16 && out%32) || (out%16 && in%32)`), as the Polar evaluator does.

Validation against native float64:

| Run | Energy | Forces | Charges | Stress |
|---|---|---|---|---|
| CPU float64 | 1e-8 eV/atom | ≤ 2e-6 eV/Å | 5e-9 e | 4e-9 eV/Å³ |
| GPU float32 / float32-mixed | 2.6e-7 eV/atom | ≤ 8e-6 eV/Å | | |

- CPU errors are identical to those of a linear-readout control model.
- `float32-mixed` runs at 23,300 atoms and above, with the same accuracy as `float32`.

Known open item: the CUDA loader checks the non-linear readout's sizes (`in = 128`, `out = 1`, `act > 0`) less
strictly than the CPU loader.

## 3. Slab boundary conditions (pbc `T T F`)

MACE-SCF's default `--electrostatic_pbc_method=mixed_periodic` treats a frame with pbc `(T, T, F)` as a 3D Ewald
sum over the full cell plus a z dipole correction (graph_longrange `energy.py` `_forward_mixed_periodic`, `slabs.py`):

```
E_slab = (FIELD_CONSTANT / 4 pi) * 2 pi * M_z^2 / V = field_constant * M_z^2 / (2 V)
M_z    = sum_i q_i z_i + sum_i p_i,z          (charges and local dipoles of the source density)
```

The release rejected `T T F`. Relabelling a slab as `T T T` drops `E_slab`. On 39 MoS2 / water slab training frames
that gives errors up to 0.61 meV/atom and 87 meV/Å.

Implementation (CPU `mace_lsc.cpp`, CUDA `mace_lsc_cuda.cpp`):

- **Modes.** pbc exactly `(T, T, F)` with mode `mixed_periodic` or `auto` gives 3D k-space (direct or mesh) plus
  `E_slab`. Mode `pbc` on a slab gives the plain 3D sum, as in graph_longrange. Other partial periodicity stays
  rejected. Electrostatics hooks and meshes see a fully periodic cell.
- **Energy and forces.** `M_z` is the LSC `dipole[2]` (formal charges at positions + transfer fluxes along edge
  vectors + local dipoles). For a slab this equals graph_longrange's `M_z`, because no edge crosses z. The gradient of
  `E_slab` is that of a constant field `Fz = field_constant * M_z / V`, so the existing external-field reverse terms
  run with `external_field + (0, 0, Fz)` (`energy_reverse_field()`).
- **Per-atom energies.** These use `external_field + (0, 0, Fz/2)` (`energy_partition_field()`) and sum to the total.
  The LAMMPS CPU and `/cuda` pair styles use these fields for `compute pe/atom`.
- **Stress.**
  - The diagonal gets `dE/dstrain_aa = -E_slab` for the 1/V dependence.
  - The x/y-z shear follows graph_longrange: it differentiates `sum q_i z_i` at strained positions, giving
    `Fz * sum_i q_i r_i,a`. The field terms give `Fz * (formal*r + flux*v)_a`, so the difference is added
    (`slab_shear`).
  - This shear is a convention, not physics. It depends on how atoms are wrapped in x/y, both natively and here: a
    lattice translation of one atom changes it. Do not couple a barostat to the xz/yz components of a slab.
    x/y/xy coupling is well defined.
- **New attribute.** `slab_energy` (Python `evaluator.slab_energy`) holds the correction included in `energy`.
- **ASE** (`lsc_ase.py`). `MACELSC` accepts pbc `(True, True, False)`, with mesh, direct and stress. The cell's z
  length sets the vacuum.
- **LAMMPS** (`pair_symmetrix_mace_lsc.cpp`). Requires `boundary p p f` with a fixed (not shrink-wrapped) z, and one
  MPI process. Kokkos `/cuda/kk` is supported. The fixed z box length is the cell height used for V and k-space. All
  atoms must lie inside the z box; for a neutral slab a uniform z translation changes nothing.
- **Limits.**
  - Multi-rank (distributed) slabs are rejected: a global `M_z` would need an MPI reduction.
  - For charged slabs `M_z` depends on the origin, as in native.

Validation (39 slabs and 11 bulk frames from the training set, against native float64 `mixed_periodic`):

| Run | Energy (meV/atom) | Forces, max (meV/Å) | Stress, all six (eV/Å³) |
|---|---|---|---|
| CPU float64, direct | 5e-9 | 2.4e-4 | 2e-10 |
| CPU float64, mesh 0.7 / order 8 | 4.8e-5 | 2.4e-3 | 2.3e-8 |
| GPU float32, mesh | 8.7e-5 | 4.9e-3 | 3e-8 |
| GPU float32, direct | 8.4e-5 | 4.2e-3 | 2.9e-8 |
| LAMMPS `cuda/kk` mesh, `p p f` (3 slabs) | ≤ 9e-5 | ≤ 4.1e-3 | ≤ 3e-8 |

- The ASE GPU rows have charges ≤ 3.6e-7 e and dipole ≤ 4e-6 e·Å.
- `slab_energy` equals the formula to 6e-10 eV.
- Per-atom energies sum to the total to 3e-13 eV/atom.
- LAMMPS `compute pe/atom` sums to `pe` with all three pair styles.
- Bulk (`T T T`) results are unchanged.
- Tests: `symmetrix/test/lsc/test_ase_fast.py` adds `test_slab_matches_native` and
  `test_slab_correction_only_in_mixed_periodic`, and checks that `T F F`, `F T T` and `T F T` are still rejected.
  These need the frozen reference checkpoint.

## 4. VariationalQuadratic support: LSC code refactored only (branch `symmetrix-vq`)

VQ models (`tools/vq/README.md`) live in their own classes (`MACEVQ`, `MACEVQCuda`, `symmetrix.experimental.MACEVQ`,
pair styles `symmetrix/mace/vq(/cuda)`). To share the MACE backbone, three commits moved LSC code without changing
what it computes:

- `4ca61e5`: exporter helpers moved from `extract_mace_lsc.py` into `extract_mace_common.py`.
- `3ec1c45`: the CPU backbone moved from `mace_lsc.cpp` into `mace_lsc_backbone.hpp`.
- `d55f89d`: the CUDA backbone host code moved from `mace_lsc_cuda.cpp` / `mace_lsc_cuda_parameters.cpp` into
  `mace_cuda_backbone.cuh` (the `mace_lsc_cuda_*.cuh` kernel headers were only wrapped in an anonymous namespace, because two CUDA
  translation units now include them).

Checks after each move (lab book, separation steps 2, 3 and 7, and after every later step):

- The LSC and VQ JSON exports are byte-identical to before (md5).
- The LSC CPU results (28 cases) are bit-identical to the pre-refactor build.
- On the GPU, LSC energies, charges and dipoles are identical; forces differ by at most 1.7e-6 eV/A and stress
  by 1.2e-10 eV/A^3, the run-to-run noise of the GPU reductions.

No LSC behaviour, option or default changed.

## 5. FixedPoint (self-consistent field) support (branch `fixed-point-from-vq`)

FixedPoint models (`tools/fixed_point/README.md`; mace-tools `FixedPointCore` by Chuck Witt, Niamh O'Neill and
William J Baldwin) live in their own files: `mace_fixed_point_cuda*.{hpp,cpp,cuh}`, `mace_fixed_point_parameters.*`,
`mace_fixed_point_solver_device.cuh`, `extract_mace_fixed_point.py`, `fixed_point_ase.py`, `mace_fixed_point.cpp`
(bindings) and the pair styles `symmetrix/mace/fixedpoint/cuda(/kk)`. Changes to shared code:

- CUDA backbone (`mace_cuda_backbone.cuh`, `mace_cuda_packing.hpp`, `mace_lsc_cuda_local.cuh`,
  `mace_lsc_cuda_reverse.cuh`): the channel count C is a template parameter (it was a fixed 128), instantiated
  for every multiple of 32 from 32 to 256 (`with_channels`; `supported_cuda_channels` in `mace_lsc_cuda.hpp`). The
  local convolution stages min(C, 64) edges per pass (64 as before for C >= 64). LSC and VQ exports are still 128
  wide (CPU readers and VQ heads unchanged).
- Exporter (`extract_mace_common.py`): `_validate_backbone(model, allowed_channels=(128,))` reads C from the model;
  LSC and VQ keep the 128-only check. `extract_mace_data.py` dispatches `FixedPointCore` models to the FixedPoint
  exporter; `symmetrix_extract_mace` gains `--scf-defaults` (FixedPoint only).
- `experimental.py` exports `MACEFixedPoint`; the CMake files add the new sources; `symmetrix.cpp` registers the
  bindings.
- `LSCCudaMesh` is not modified. The FixedPoint feature mesh is a separate, adapted copy.
- Checks of the channel generalisation (64/128 -> multiples of 32): LSC, VQ and FixedPoint 64/128 results before and
  after differ only by the run-to-run noise of one build (float atomic accumulation order); time per call unchanged
  (C128 3339 atoms 30.2 ms, C64 2134 atoms 21.4 ms, RTX 5090); random-weight 32/96/256-channel FixedPoint models
  agree with mace-tools (exact fixed point and the native damped loop).
- Speed (stage 13, `mace_fixed_point_cuda*`): `nonlinear_update_mixed` (float32 tangent streams with float32 weight
  copies; option `update_jacobian_precision`); transposed float64 copies of the electron readout weights for coalesced
  reverse loops (`transpose_matrices`, `ElectronMLP::weights_t`); inside `compute_energy_forces` the energy pass runs
  the electron readout reverse (energy as an extra output) and the force pass reuses its adjoints; the force-pass
  per-node maps run as float32 SGEMM (option `force_gemm_precision`). Both options default to float32, are in the
  binding, the ASE calculator and the LAMMPS pair style, and `"float64"` restores the previous path. Checked: stage 7
  reproduce set (all models, forces vs exact unchanged within noise), random 96/256-channel models vs mace-tools.

Checks: LSC and VQ JSON exports md5-identical before and after the exporter changes; on the GPU, LSC and VQ results before and after differ only by the
process-to-process run-to-run noise of the float atomic accumulations (forces <= 3.3e-7 eV/A, energies <= 5e-10 eV;
the base commit against itself in two processes shows the same), and repeats within one process are bit-identical.
No LSC or VQ behaviour, option or default changed.
