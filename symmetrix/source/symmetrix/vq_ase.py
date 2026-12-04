"""ASE front end for native VariationalQuadratic (VQ) MACE inference, independent of PyTorch and LAMMPS."""

import warnings

import numpy as np
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes


class MACEVQ(Calculator):
    """Evaluate an exported VariationalQuadratic JSON (formal charge baseline) with Symmetrix.

    Charges and dipoles p = p0 + dp come from a constant-total-charge solve per configuration: dp minimises
    1/2 dp.(J + F) dp + (chi + J p0 + v_ext).dp with the model's hardness F and drive chi (as mace-tools'
    VariationalQuadratic). CPU arithmetic is float64; CUDA supports float32 and float32-mixed networks (the
    electrostatics, heads and solve are float64 on both).

    ``electrostatics='auto'`` uses the native mesh for periodic cells and slabs and direct real-space sums for
    clusters; ``'direct'`` uses direct sums (Ewald for periodic cells and slabs). A slab (pbc ``(True, True, False)``)
    is evaluated as MACE-SCF ``mixed_periodic`` (3D reciprocal sum plus the z dipole correction).

    Parameters
    ----------
    total_charge: float or None
        Total charge (e). None: ``atoms.info["total_charge"]``, else 0.
    fixed_charge_mask_key: str
        ``atoms.arrays`` key of the 0/1 per-atom mask of monopoles frozen at their formal charge (used only by
        models trained with fix_monopoles, as in mace-tools). Without it nothing is frozen; a fix_monopoles model
        then warns once.
    external_field: 3 floats or None
        Uniform field (V/A). None: ``atoms.info["external_field"]``, else zero.
    cg_tol, cg_max_iter, warm_start:
        Projected conjugate gradient: stop at |P r| <= cg_tol |P b|; warm start from earlier solutions when the species
        list is unchanged (kept across reset(); call evaluator.reset_vq_warm_start() to drop it).
    cg_extrapolation_order: int
        Warm start: -1 the previous solution; k >= 0 Kolafa's ASPC predictor of order k over the last k + 2 solutions.
    cg_preconditioner, cg_coarse_waves, cg_coarse_rebuild_every:
        CUDA only: 'none', 'block_jacobi' or 'two_level' (default; block Jacobi plus a plane-wave coarse correction
        over cg_coarse_waves reciprocal vectors on the free monopoles, rebuilt every cg_coarse_rebuild_every solves,
        earlier when the solves slow down or the cell changes by more than 2%).
        Clusters use block Jacobi. The CPU evaluator has no preconditioner (None or 'none').

    Results: energy, free_energy, forces, stress (periodic cells and slabs), charges, dipole, energies, and
    ``fermi_level`` (eV; NaN when no monopole is free), ``density_coefficients`` and ``delta_density`` ([N, 4],
    order q, d_y, d_z, d_x), ``cg_iterations``.
    """

    implemented_properties = [
        "energy", "free_energy", "energies", "forces", "stress", "charges", "dipole",
        "fermi_level", "density_coefficients", "delta_density", "cg_iterations",
    ]

    def __init__(self, model_file, device="cuda", dtype=None, electrostatics="auto", mesh_spacing=0.7,
                 mesh_order=8, external_field=None, total_charge=None, fixed_charge_mask_key="fixed_charge_mask",
                 cg_tol=1e-6, cg_max_iter=2000, warm_start=True, cg_extrapolation_order=2, cg_preconditioner=None,
                 cg_coarse_waves=200, cg_coarse_rebuild_every=1000, **kwargs):
        super().__init__(**kwargs)
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")
        dtype = dtype or ("float64" if device == "cpu" else "float32")
        allowed = ("float64",) if device == "cpu" else ("float32", "float32-mixed")
        if dtype not in allowed:
            raise ValueError(f"dtype for {device} must be one of {allowed}")
        if electrostatics not in ("auto", "direct", "mesh"):
            raise ValueError("electrostatics must be 'auto', 'direct' or 'mesh'")
        if not np.isfinite(mesh_spacing) or mesh_spacing <= 0:
            raise ValueError("mesh_spacing must be finite and positive")
        if not isinstance(mesh_order, (int, np.integer)) or not 4 <= mesh_order <= 10:
            raise ValueError("mesh_order must be an integer between 4 and 10")
        if not np.isfinite(cg_tol) or cg_tol <= 0:
            raise ValueError("cg_tol must be finite and positive")
        if total_charge is not None and not np.isfinite(total_charge):
            raise ValueError("total_charge must be finite")
        field = None if external_field is None else self._vector(external_field)
        from ._mace_foundation import neighbor_list
        from .symmetrix import MACEVQ as CPUEvaluator
        if device == "cpu":
            evaluator = CPUEvaluator(str(model_file))
        else:
            from .symmetrix import MACEVQCuda
            evaluator = MACEVQCuda(str(model_file), dtype)
            evaluator.use_batched_reverse = True
            evaluator.use_compact_first_layer = True
        evaluator.cg_tol = float(cg_tol)
        evaluator.cg_max_iter = int(cg_max_iter)
        evaluator.cg_warm_start = bool(warm_start)
        evaluator.cg_extrapolation_order = int(cg_extrapolation_order)
        if cg_preconditioner is None:
            cg_preconditioner = "none" if device == "cpu" else "two_level"
        if cg_preconditioner not in ("none", "block_jacobi", "two_level"):
            raise ValueError("cg_preconditioner must be 'none', 'block_jacobi' or 'two_level'")
        if device == "cpu" and cg_preconditioner != "none":
            raise ValueError("the CPU evaluator has no preconditioner; use cg_preconditioner='none'")
        if device == "cuda":
            evaluator.cg_preconditioner = cg_preconditioner
            evaluator.cg_coarse_waves = int(cg_coarse_waves)
            evaluator.cg_coarse_rebuild_every = int(cg_coarse_rebuild_every)
        self.evaluator = evaluator
        self._device, self._dtype = device, dtype
        self._electrostatics = electrostatics
        self._mesh_spacing, self._mesh_order = float(mesh_spacing), int(mesh_order)
        self.external_field = field
        self.total_charge = None if total_charge is None else float(total_charge)
        self.fixed_charge_mask_key = fixed_charge_mask_key
        self._neighbor_list = neighbor_list
        self._model_numbers = [int(z) for z in evaluator.atomic_numbers]
        self._types = np.full(119, -1, dtype=np.int32)
        self._types[self._model_numbers] = np.arange(len(self._model_numbers), dtype=np.int32)
        self._formal = np.asarray(evaluator.formal_charges, dtype=np.float64)
        self._solver = None
        self._last_inputs = None
        self._evaluated = False
        self._warned = set()

    device = property(lambda self: self._device)
    dtype = property(lambda self: self._dtype)
    electrostatics = property(lambda self: self._electrostatics)
    mesh_spacing = property(lambda self: self._mesh_spacing)
    mesh_order = property(lambda self: self._mesh_order)

    @staticmethod
    def _vector(value):
        field = np.asarray(value, dtype=np.float64)
        if field.shape != (3,) or not np.isfinite(field).all():
            raise ValueError("external_field must contain three finite components")
        return tuple(float(v) for v in field)

    def _field(self, atoms):
        if self.external_field is not None:
            return self._vector(self.external_field)
        return self._vector(atoms.info.get("external_field", (0.0, 0.0, 0.0)))

    def _charge(self, atoms):
        charge = self.total_charge if self.total_charge is not None else atoms.info.get("total_charge", 0.0)
        charge = float(charge)
        if not np.isfinite(charge):
            raise ValueError("total_charge must be finite")
        return charge

    def _mask(self, atoms):
        if self.fixed_charge_mask_key not in atoms.arrays:
            return None
        mask = np.asarray(atoms.arrays[self.fixed_charge_mask_key])
        if mask.shape != (len(atoms),) or not np.isin(mask, (0, 1)).all():
            raise ValueError(f"atoms.arrays['{self.fixed_charge_mask_key}'] must hold one 0/1 value per atom")
        return np.ascontiguousarray(mask, dtype=np.int32)

    def _inputs(self, atoms):
        """Solve inputs that ASE's state comparison does not see: field, total charge and mask."""
        mask = self._mask(atoms)
        return self._field(atoms), self._charge(atoms), None if mask is None else mask.tobytes()

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol)
        if self._last_inputs is not None and self._inputs(atoms) != self._last_inputs:
            changes.append("vq_inputs")
        return changes

    def reset(self):
        super().reset()
        self._evaluated = False

    def get_spin_polarized(self):
        return False

    def _warn_once(self, key, message):
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(message, stacklevel=3)

    def _boundary(self, atoms):
        pbc = tuple(bool(p) for p in atoms.pbc)
        count = sum(pbc)
        periodic = count == 3 or pbc == (True, True, False)
        if count != 0 and not periodic:
            raise ValueError("MACEVQ supports clusters, slabs with pbc (True, True, False) "
                             "or cells periodic in all three directions")
        if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
            raise ValueError("positions and cell must be finite")
        if periodic and not abs(np.linalg.det(atoms.cell.array)) > 0:
            raise ValueError("A periodic or slab MACEVQ calculation requires a nonsingular cell")
        solver = self.electrostatics
        if solver == "auto":
            solver = "mesh" if periodic else "direct"
        if solver == "mesh" and not periodic:
            raise ValueError("Mesh electrostatics requires a periodic cell or a slab")
        return periodic, solver

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        unknown = set(properties) - set(self.implemented_properties)
        if unknown:
            raise PropertyNotImplementedError(f"Unsupported properties: {sorted(unknown)}")
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        periodic, solver = self._boundary(a)
        if "stress" in properties and not periodic:
            raise PropertyNotImplementedError("MACEVQ stress is defined for periodic cells and slabs")
        inputs = self._inputs(a)
        if not self._evaluated or system_changes or inputs != self._last_inputs:
            self.results = {}
            self._evaluated = False
            numbers = np.asarray(a.numbers)
            if (numbers.min(initial=1) < 1 or numbers.max(initial=1) > 118
                    or (self._types[numbers] < 0).any()):
                missing = sorted(set(numbers.tolist()) - set(self._model_numbers))
                raise ValueError(f"atomic numbers {missing} are not in the model")
            types = np.ascontiguousarray(self._types[numbers])
            field, charge, _ = inputs
            mask = self._mask(a)
            ev = self.evaluator
            if ev.fix_monopoles and mask is None:
                self._warn_once("no_mask", f"the model freezes the monopoles of masked atoms (fix_monopoles) but "
                                           f"atoms.arrays has no '{self.fixed_charge_mask_key}': nothing is frozen")
            if ev.fix_monopoles and mask is not None and mask.all():
                formal = float(self._formal[types].sum())
                if abs(charge - formal) > 1e-8:
                    self._warn_once("all_frozen", f"every monopole is frozen at its formal charge (sum {formal:g}); "
                                                  f"the requested total charge {charge:g} cannot be reached and is "
                                                  f"ignored, and the Fermi level is undefined")
            if solver != self._solver:
                if solver == "mesh":
                    ev.set_mesh_electrostatics(self.mesh_spacing, self.mesh_order)
                else:
                    ev.set_electrostatics_hook(None)
                self._solver = solver
            ev.set_vq_inputs(mask, charge)
            x = np.ascontiguousarray(a.positions, dtype=np.float64)
            cell = np.ascontiguousarray(a.cell.array, dtype=np.float64)
            pbc = np.ascontiguousarray(a.pbc, dtype=bool)
            i, j, shift = self._neighbor_list(x, cell, pbc, float(ev.r_cut))
            edges = np.ascontiguousarray([i, j], dtype=np.int32)
            # Periodic image offsets without a BLAS call: a large matmul wakes OpenBLAS's thread pool, whose spinning
            # threads then compete with the OpenMP threads of the neighbour list (measured 4x slower MD steps).
            offsets = shift[:, 0:1] * cell[0] + shift[:, 1:2] * cell[1] + shift[:, 2:3] * cell[2]
            vectors = np.ascontiguousarray(x[j] - x[i] + offsets)
            ev.compute_energy_forces(types, edges, vectors, x, cell, pbc,
                                     "mixed_periodic" if periodic else "realspace", field,
                                     compute_stress=periodic)
            energy = float(ev.energy)
            self.results = dict(energy=energy, free_energy=energy, forces=np.array(ev.forces),
                                charges=np.array(ev.partial_charges, dtype=np.float64),
                                dipole=np.array(ev.dipole, dtype=np.float64),
                                fermi_level=float(ev.fermi_level),
                                density_coefficients=np.array(ev.density_coefficients),
                                delta_density=np.array(ev.delta_density),
                                cg_iterations=int(ev.cg_iterations))
            if periodic:
                self.results["stress"] = np.array(ev.stress, dtype=np.float64)
            self._last_inputs = inputs
            self._evaluated = True
        if "energies" in properties and "energies" not in self.results:
            self.results["energies"] = np.asarray(self.evaluator.download_node_energies()).copy()
