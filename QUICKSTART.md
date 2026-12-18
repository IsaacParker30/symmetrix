# Symmetrix quick start: LSC, VariationalQuadratic and FixedPoint MACE models

Convert a checkpoint once, then use the same JSON file in ASE or LAMMPS. This covers three electrostatic MACE model
families on one NVIDIA GPU:

| model family | made by | ASE calculator | LAMMPS pair style |
|---|---|---|---|
| LSC-MACE | MACE-SCF | `MACELSC` | `symmetrix/mace/lsc/cuda/kk` |
| VariationalQuadratic (VQ) | mace-tools `VariationalQuadraticCore` | `MACEVQ` | `symmetrix/mace/vq/cuda/kk` |
| FixedPoint (self-consistent field) | mace-tools `FixedPointCore` | `MACEFixedPoint` | `symmetrix/mace/fixedpoint/cuda/kk` |

Use branch `vq-fp-lsc` of `https://github.com/IsaacParker30/symmetrix`. The detailed guides are
`tools/lsc/README.md`, `tools/vq/README.md` and `tools/fixed_point/README.md`; every LAMMPS keyword is in
`pair_symmetrix/pair_symmetrix_mace_{lsc,vq,fixed_point}.rst`.

## 1. Prepare the environment and source

Load a **GCC, CUDA, MPI and FFTW** toolchain, including the FFTW and Python development headers. Tested: GCC 13.3,
CUDA 13.4, OpenMPI, FFTW 3.3.10 and Python 3.12 on Ubuntu 24.04, RTX 5090 and RTX 4090.

Activate a **separate copy of a Python environment that loads your checkpoint** (MACE-SCF for LSC models, mace-tools
for VQ and FixedPoint models). Model conversion needs the checkpoint's own Python classes. Keep the original
environment unchanged for reference comparisons.

Work in a directory with room for the source and the builds (a few GB):

```bash
mkdir symmetrix-work
cd symmetrix-work
export sym_work="$PWD"

git clone --branch vq-fp-lsc --recurse-submodules \
  https://github.com/IsaacParker30/symmetrix.git symmetrix-src
export sym_src="$sym_work/symmetrix-src"

python -m pip install 'cmake>=3.27,<4' ninja 'scikit-build-core>=1.0' \
  pybind11 numpy scipy ase
export NVCC_WRAPPER_DEFAULT_COMPILER="$(command -v g++)"
export CMAKE_BUILD_PARALLEL_LEVEL=8
```

Choose the GPU target. Each build runs only on its own GPU generation, so build once per GPU type:

| GPU | `cuda_arch` | `kokkos_arch` |
|---|---|---|
| A100 | 80 | `AMPERE80` |
| H100 | 90 | `HOPPER90` |
| RTX 4090 | 89 | `ADA89` |
| RTX 5090 | 120 | `BLACKWELL120` |

```bash
export cuda_arch=120 kokkos_arch=BLACKWELL120     # RTX 5090; change for your GPU
```

## 2. Compile the Python package

Needed for ASE and for model conversion:

```bash
python -m pip install "$sym_src/symmetrix" --no-deps --no-build-isolation \
  -Cbuild-dir="$sym_work/build-python-$cuda_arch" \
  -Ccmake.define.CMAKE_CXX_COMPILER="$sym_src/libsymmetrix/external/kokkos/bin/nvcc_wrapper" \
  -Ccmake.define.CMAKE_CUDA_COMPILER="$(command -v nvcc)" \
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=$cuda_arch \
  -Ccmake.define.Kokkos_ENABLE_CUDA=ON \
  -Ccmake.define.Kokkos_ARCH_$kokkos_arch=ON \
  -Ccmake.define.Kokkos_ARCH_NATIVE=OFF \
  -Ccmake.define.SYMMETRIX_KOKKOS=ON \
  -Ccmake.define.SYMMETRIX_LSC_MESH=ON \
  -Ccmake.define.SYMMETRIX_NATIVE_ARCH=OFF \
  -Ccmake.define.SPHERICART_ARCH_NATIVE=OFF \
  -Ccmake.define.SYMMETRIX_SPHERICART_CUDA=OFF

python -c 'import symmetrix; assert symmetrix.lsc_cuda_compiled() and symmetrix.fixed_point_cuda_mesh_compiled(); print("CUDA build ready")'
```

If CMake cannot find the FFTW header, add `-Ccmake.define.LSC_FFTW3_INCLUDE_DIR=<dir with fftw3.h>` and
`-Ccmake.define.LSC_FFTW3_LIBRARY=<path to libfftw3.so>`. To rebuild after a source change, run the same command
again: the build directory makes it incremental.

## 3. Convert your model

One command for all three families; the exporter recognises the model type and refuses any block it does not
support, naming it. Replace the file names and give the model's elements:

```bash
# LSC-MACE
symmetrix_extract_mace -m my.model -s H O --num-spline-points 4096 --r-min 0.5 -o lsc.json
# VariationalQuadratic
symmetrix_extract_mace -m fit_stage2.model -s H O Na Cl Cu -o vq.json
# FixedPoint
symmetrix_extract_mace -m fit.model -s H C O Na Cl -o fp.json
```

Supported models:

- **VQ:** formal-charge baseline only, hardness order 0 or 1, constant total charge.
- **FixedPoint:** the update blocks, readouts and channel widths (multiples of 32, from 32 to 256) listed in
  `tools/fixed_point/README.md`. The unrolled-loop settings are not stored in mace-tools checkpoints; the exporter
  records 200 steps, mixing 0.1, tolerance 1e-7, constant charge, unless you give `--scf-defaults STEPS MIXING TOL
  CONSTANT_CHARGE`.

## 4. Use it through ASE

`structure.extxyz` must hold the intended cell and periodic flags (`T T T` for periodic cells, `T T F` for slabs).

**VariationalQuadratic:**

```python
import numpy as np
from ase.io import read
from symmetrix.experimental import MACEVQ

atoms = read("structure.extxyz")
atoms.info["total_charge"] = 0.0
# Models trained with fix_monopoles need a mask: 1 = monopole frozen at its formal charge (here water and ions).
atoms.arrays["fixed_charge_mask"] = np.isin(atoms.get_chemical_symbols(), ["H", "O", "Na", "Cl"]).astype(np.int32)
atoms.calc = MACEVQ("vq.json", device="cuda")
print("Energy [eV]:", atoms.get_potential_energy())
print("Fermi level [eV]:", atoms.calc.results["fermi_level"])
```

**FixedPoint:**

```python
import numpy as np
from ase.io import read
from symmetrix.experimental import MACEFixedPoint

atoms = read("structure.extxyz")
atoms.info["total_charge"] = 0.0
# Models trained with fix_monopoles need a mask: 1 = monopole frozen at its formal charge (here water and ions).
atoms.arrays["fixed_charge_mask"] = np.isin(atoms.get_chemical_symbols(), ["H", "O", "Na", "Cl"]).astype(np.int32)
atoms.calc = MACEFixedPoint("fp.json")
print("Energy [eV]:", atoms.get_potential_energy())
print("Fermi level [V]:", atoms.calc.results["fermi_level"], "converged:", atoms.calc.results["converged"])
```

**LSC-MACE:**

```python
from ase.io import read
from symmetrix.experimental import MACELSC

atoms = read("structure.extxyz")
atoms.calc = MACELSC("lsc.json", device="cuda", dtype="float32", electrostatics="auto",
                     mesh_spacing=0.7, mesh_order=8)
print("Energy [eV]:", atoms.get_potential_energy())
```

All three work with ASE's MD drivers. FixedPoint and VQ warm-start each solve from the previous ones. For
FixedPoint, a call whose atoms moved more than `warm_start_max_displacement` (0.5 Å), for example the next frame of a
dataset, starts cold. FixedPoint has no stress.

**ASE users can stop here.**

## 5. Compile LAMMPS

This uses the LAMMPS revision the code was tested with. The pair installer links this Symmetrix source into your
LAMMPS checkout, so later source changes need only a rebuild.

```bash
git init "$sym_work/lammps-src"
git -C "$sym_work/lammps-src" remote add origin https://github.com/lammps/lammps.git
git -C "$sym_work/lammps-src" fetch --depth 1 origin 582a54bcaaec568889b5960793d318c1b863ffbc
git -C "$sym_work/lammps-src" checkout --detach FETCH_HEAD

bash "$sym_src/pair_symmetrix/install.sh" "$sym_work/lammps-src"
```

Optional, for D3 dispersion on the GPU (`pair_style d3/kang`), before configuring:

```bash
git clone https://github.com/dilab-pnu/KANG-D3.git "$sym_work/KANG-D3"
bash "$sym_work/KANG-D3/install.sh" "$sym_work/lammps-src"
```

Configure and build:

```bash
cmake -S "$sym_work/lammps-src/cmake" -B "$sym_work/build-lammps-$cuda_arch" -G Ninja \
  -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_STANDARD=20 \
  -D CMAKE_CXX_COMPILER="$sym_src/libsymmetrix/external/kokkos/bin/nvcc_wrapper" \
  -D CMAKE_CUDA_COMPILER="$(command -v nvcc)" \
  -D CMAKE_CUDA_ARCHITECTURES=$cuda_arch \
  -D BUILD_MPI=ON -D BUILD_OMP=ON -D BUILD_SHARED_LIBS=OFF \
  -D PKG_KOKKOS=ON -D Kokkos_ENABLE_CUDA=ON -D Kokkos_ENABLE_SERIAL=ON \
  -D Kokkos_ARCH_$kokkos_arch=ON -D Kokkos_ARCH_NATIVE=OFF \
  -D SYMMETRIX_KOKKOS=ON -D SYMMETRIX_LSC_MESH=ON \
  -D SYMMETRIX_NATIVE_ARCH=OFF -D SPHERICART_ARCH_NATIVE=OFF \
  -D SYMMETRIX_SPHERICART_CUDA=OFF \
  -D PKG_KSPACE=ON -D FFT=FFTW3 -D FFT_KOKKOS=CUFFT -D FFT_SINGLE=OFF \
  -D DOWNLOAD_POTENTIALS=OFF

cmake --build "$sym_work/build-lammps-$cuda_arch" --parallel 8
"$sym_work/build-lammps-$cuda_arch/lmp" -h | grep -o 'symmetrix/mace/[a-z/]*cuda/kk' | sort -u
```

The last line should list `fixedpoint/cuda/kk`, `lsc/cuda/kk`, `polar/cuda/kk` and `vq/cuda/kk`. Without the FFTW
development package, pass `-D FFTW3_INCLUDE_DIR=... -D FFTW3_LIBRARY=... -D LSC_FFTW3_INCLUDE_DIR=...
-D LSC_FFTW3_LIBRARY=...` as for the Python package.

## 6. Use it through LAMMPS

`initial.data` is a LAMMPS **charge-style** data file with masses; match the element list in `pair_coeff` to your
type numbering. All three models handle their own electrostatics: do not add a Coulomb pair style or `kspace_style`.
Slabs use `boundary p p f`, with every atom inside the z box. The examples use a Langevin thermostat: plain NVE
from a freshly built interface can heat a few surface hydrogens until the integration fails. Equilibrate first.

**VariationalQuadratic** (Cu | water slab, water monopoles fixed, total charge 0):

```lammps
units metal
atom_style charge
atom_modify map array
boundary p p f
newton on
read_data initial.data

pair_style symmetrix/mace/vq/cuda mesh 0.7 order 8 total_charge 0 fixed_charge_elements H Na O
pair_coeff * * vq.json Cu H Na O
compute vq all pair symmetrix/mace/vq/cuda
thermo_style custom step temp pe etotal c_vq[1] c_vq[2] c_vq[3] c_vq[4] c_vq[5]
thermo 100

timestep 0.0005
velocity all create 300 4928460
fix integrate all nve
fix thermostat all langevin 300 300 0.1 7537685 zero yes
run 1000
```

`c_vq[1..3]`: total dipole (e Å); `c_vq[4]`: Fermi level (eV); `c_vq[5]`: conjugate-gradient iterations. With D3,
use `pair_style hybrid/overlay symmetrix/mace/vq/cuda ... d3/kang original rpbe cutoff 30.0 cn_cutoff 30.0
precision fp32` and add `pair_coeff * * d3/kang Cu H Na O`; the damping and functional must match the model's
training.

**FixedPoint** (graphene | water | ions, water and ion monopoles frozen, carbon free, total charge 0):

```lammps
units metal
atom_style charge
atom_modify map array
boundary p p f
newton on
read_data initial.data

pair_style symmetrix/mace/fixedpoint/cuda total_charge 0 fixed_charge_elements H O Na Cl
pair_coeff * * fp.json C Cl H Na O
compute fp all pair symmetrix/mace/fixedpoint/cuda
thermo_style custom step temp pe etotal c_fp[4] c_fp[5] c_fp[6] c_fp[7]
thermo 100

timestep 0.0005
velocity all create 300 4928460
fix integrate all nve
fix thermostat all langevin 300 300 0.1 7537685 zero yes
run 1000
```

`c_fp[1..3]`: total dipole (e Å); `c_fp[4]`: Fermi level (V); `c_fp[5]`, `c_fp[6]`: forward and adjoint GMRES
iterations; `c_fp[7]`: Newton steps. A `fix_monopoles` model stops with an error unless `fixed_charge_elements` or
`fixed_charge_property` says which atoms are frozen. Constant Fermi level: `ensemble fermi fermi_level <V>`.

**LSC-MACE:** `pair_style symmetrix/mace/lsc/cuda mesh 0.7 order 8` and `pair_coeff * * lsc.json H O`; open
clusters use `boundary f f f` and `direct` instead of `mesh 0.7 order 8`.

Run on one GPU with one MPI process; the KOKKOS flags pick the `/kk` version of each pair style, which builds the
neighbour graph on the GPU:

```bash
OMP_NUM_THREADS=4 mpirun -np 1 "$sym_work/build-lammps-$cuda_arch/lmp" \
  -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.md
```

### Per-atom charges and dipoles

```lammps
fix rho all property/atom d_p00 d_p1m1 d_p10 d_p11                  # after read_data
pair_style symmetrix/mace/vq/cuda mesh 0.7 order 8 total_charge 0 fixed_charge_elements H Na O density_output yes
dump d1 all custom 100 traj.bin id type x y z d_p00 d_p1m1 d_p10 d_p11
dump_modify d1 sort id colname d_p00 p00 colname d_p1m1 p1m1 colname d_p10 p10 colname d_p11 p11
```

`p00` is the charge (e); `p1m1`, `p10`, `p11` are the y, z and x components of the atomic dipole (e Å). The same
`density_output yes` keyword works for all three pair styles; VQ and FixedPoint can also write the solved part
(`d_dp00 ... d_dp11`). Do not use LAMMPS `compute dipole`: it misses the atomic dipoles.

## Before production

- Compare energies and forces for a few representative structures with the native PyTorch model (mace-tools or
  MACE-SCF) at a tight solver tolerance. Symmetrix runs the network in float32, so expect force differences of
  about 1e-5 eV/Å.
- The mesh settings (0.7 Å / order 8 for LSC and VQ, 0.8 Å / order 7 for FixedPoint) are tested starting points;
  check them for a new model or cell.
- One MPI process and one GPU per run. FixedPoint has no stress or virial, so no barostat.
- The graphene FixedPoint models have more than one self-consistent solution. The default start (the model's Fermi
  level offset) finds the physical one for the systems tested; check `converged` and the Fermi level.

## Credits

The FixedPoint models (mace-tools `FixedPointCore`) are by Chuck Witt, Niamh O'Neill and William J Baldwin; the
VariationalQuadratic models come from mace-tools and the LSC-MACE models from MACE-SCF. The method and code credits for each port are in the `tools/*/README.md`
files. KANG-D3 is by its authors at `https://github.com/dilab-pnu/KANG-D3`.
