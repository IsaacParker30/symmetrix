"""ASE front end for the FixedPoint (self-consistent field) MACE models on the GPU (Symmetrix).

The models are mace-tools FixedPointCore models (Chuck Witt, Niamh O'Neill and William J Baldwin). The density
rho = rho0 + U(v(rho, mu)) is solved as a fixed point with Newton-GMRES (Saad & Schultz 1986), and the forces come
from one adjoint solve. The long-range field features and the Coulomb energy use particle meshes (the Coulomb mesh is
LSCCudaMesh, adapted from LAMMPS/Polar, GPL).
"""

import warnings

import numpy as np
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes

# Run-time options: the names of the C++ setters and LAMMPS keywords. None leaves the evaluator's default.
SOLVER_OPTIONS = ("ensemble", "fermi_level_start", "tol", "gmres_restart", "max_iterations", "max_newton",
                  "warm_start", "warm_extrapolation_order", "head_precision", "krylov_precision", "update_jacobian_precision", "force_gemm_precision", "mesh_spacing", "mesh_order",
                  "adjoint_tol")
LOOP_OPTIONS = ("mixing", "num_scf_steps", "scf_tolerance", "initial_density")


class MACEFixedPoint(Calculator):
    """Evaluate an exported FixedPoint (self-consistent field) MACE JSON on the GPU.

    Parameters
    ----------
    model_file: str
        JSON written by ``symmetrix.extract_mace_data`` for a FixedPointCore model.
    dtype: 'float32' or 'float32-mixed'
        Backbone precision (the fixed point, heads and electrostatics are float64).
    solver: 'gmres' or 'unrolled'
        'gmres': Newton-GMRES fixed point with adjoint forces. 'unrolled': the exact replica of the mace-tools damped
        loop (constant charge with renormalisation and the clamped Fermi-level update, or constant Fermi level), with
        forces by the reverse sweep through every step (the mace-tools use_autograd_forces forces).
    ensemble: 'charge' or 'fermi' or None
        Constant total charge or constant Fermi level; None: the exported scf_defaults.constant_charge (constant charge
        unless set with --scf-defaults at export; the checkpoint does not record the ensemble).
    total_charge: float or None
        Constant charge (e). None: ``atoms.info["total_charge"]``, else 0.
    fermi_level: float or None
        Constant Fermi level (V). None: ``atoms.info["fermi_level"]``; required for ensemble 'fermi'.
    fermi_level_start: float or None
        Constant charge: start value of the Fermi level (gmres: of the Newton start; unrolled: mu_0 of the loop).
        None: the model's fermi_level_offset.
    fixed_charge_mask_key: str
        ``atoms.arrays`` key of the 0/1 per-atom mask of monopoles frozen at their formal charge (fix_monopoles
        models).
    require_fixed_charge_mask: bool
        True (default): a fix_monopoles model without the mask raises ValueError, as the mace-tools calculator does.
        False: run with nothing frozen (warns once).
    external_field: 3 floats or None
        Uniform field (V/A). None: ``atoms.info["external_field"]``, else zero.
    tol, gmres_restart, max_iterations, max_newton, adjoint_tol:
        Newton stops at |r| <= tol |r(rho0, mu_start)|; GMRES restart length, iteration budget (all Newton steps
        of one start: warm, damped and cold each get the full budget), Newton step limit; the adjoint solve stops
        at |J^T lambda - dE/dy| <= adjoint_tol |dE/dy| (None: tol).
    mixing, num_scf_steps, scf_tolerance, initial_density:
        Unrolled-mode loop settings (None: the model's scf_defaults): mixing alpha (0 < alpha <= 1), the mace-tools
        num_scf_steps (the loop runs at most num_scf_steps - 1 steps; >= 2), the stop tolerance on the mean absolute
        density change, and the start density: 'local_guess' (rho0), or an [N, 4] array (q, p_y, p_z, p_x) used for
        every call until changed. The gmres solver ignores them (and says so once). A given start density is
        held constant when the forces are differentiated through the loop, so the forces miss the start's
        dependence on the positions and are only accurate if the loop is converged tightly (a warning is given
        once); use 'local_guess' for forces, as mace-tools does by default.
    warm_start: bool
        Start the fixed point and the adjoint from the previous call's solution when the atoms (count and species),
        ensemble and mask are unchanged and the structure is close to the previous one (see
        warm_start_max_displacement). Falls back to a cold start if the warm start fails.
    warm_start_max_displacement: float
        Largest change (Angstrom) of any atom position (minimum image along periodic directions) or cell entry since
        the previous call for which a warm start is used (default 0.5). A larger change, e.g. the next frame of a
        dataset, starts cold and restarts the extrapolation history, as mace-tools starts every call cold (a warm
        start far from the solution can reach another root of the non-linear update models).
    warm_extrapolation_order: int
        With warm_start: -1 the previous solution; k >= 0 (default 2) Kolafa's always-stable predictor of order k over
        the last k + 2 solutions (MD trajectories; J. Kolafa, J. Comput. Chem. 25, 335 (2004)).
    krylov_precision: 'float64' or 'float32' (default)
        Precision of the field-feature mesh inside the GMRES products (float32: float64 residuals and adjoint
        refinement keep the tolerance; ~10 % faster on large systems).
    update_jacobian_precision: 'float64' or 'float32' (default)
        Precision of the update-block Jacobian of non-linear update models (float32: the tangent streams of the update
        MLP; the update itself and the Newton residual stay float64). ~10-20 % faster on the graphene models, forces
        within run-to-run noise (stage 13).
    force_gemm_precision: 'float64' or 'float32' (default)
        Precision of the per-node linear maps of the force pass (update-block and layer-mixer reverse, feeding the
        float32 backbone reverse). Stage 13: gen-04 Cu 3339 ~1.4 ms per call faster, forces within run-to-run noise.
    head_precision: 'float64' or 'network'
        Precision of the update-block inputs (x, L x): float64, or the network's float32. None: the evaluator default (network).
    mesh_spacing, mesh_order:
        Feature and Coulomb particle meshes (Angstrom, B-spline order).

    All options are attributes and can be changed between calls. Cells must be periodic in all three directions
    or slabs with pbc (True, True, False) (evaluated as MACE-SCF ``mixed_periodic``).

    Results: energy, free_energy, forces, charges (monopoles), dipole, fermi_level, density_coefficients (rho, [N, 4]
    order q, p_y, p_z, p_x), local_density (rho0), iterations ([forward GMRES, adjoint GMRES]), newton_steps,
    scf_steps (gmres: damped steps before Newton; unrolled: loop steps), converged, status, residual_norm (unrolled:
    the last mean absolute density change). An unconverged solve is returned with converged = False and a warning;
    in unrolled mode, as in mace-tools, the last iterate's energy and its exact gradient are returned.
    """

    implemented_properties = [
        "energy", "free_energy", "forces", "charges", "dipole", "fermi_level", "density_coefficients",
        "local_density", "iterations", "newton_steps", "scf_steps", "converged", "status", "residual_norm",
    ]

    def __init__(self, model_file, dtype="float32", solver="gmres", ensemble=None, total_charge=None,
                 fermi_level=None, fermi_level_start=None, fixed_charge_mask_key="fixed_charge_mask",
                 require_fixed_charge_mask=True, external_field=None, tol=1e-8, gmres_restart=100,
                 max_iterations=1000, max_newton=10, adjoint_tol=None, mixing=None, num_scf_steps=None,
                 scf_tolerance=None, initial_density=None, warm_start=True, warm_extrapolation_order=2,
                 warm_start_max_displacement=0.5, head_precision=None, krylov_precision="float32",
                 update_jacobian_precision="float32", force_gemm_precision="float32", mesh_spacing=None,
                 mesh_order=None, **kwargs):
        super().__init__(**kwargs)
        if dtype not in ("float32", "float32-mixed"):
            raise ValueError("dtype must be 'float32' or 'float32-mixed'")
        try:
            from .symmetrix import MACEFixedPointCuda
        except ImportError as error:
            raise ImportError("cannot import the GPU evaluator: symmetrix was built without CUDA, or its CUDA "
                              "libraries are missing") from error
        from ._mace_foundation import neighbor_list
        evaluator = MACEFixedPointCuda(str(model_file), dtype)
        evaluator.use_batched_reverse = True
        evaluator.use_compact_first_layer = bool(evaluator.can_compact_first_layer)
        self.evaluator = evaluator
        self._dtype = dtype
        self._neighbor_list = neighbor_list
        self._model_numbers = [int(z) for z in evaluator.atomic_numbers]
        self._types = np.full(119, -1, dtype=np.int32)
        self._types[self._model_numbers] = np.arange(len(self._model_numbers), dtype=np.int32)
        self._formal = np.asarray(evaluator.formal_charges, dtype=np.float64)
        self.solver = solver
        self.ensemble = ensemble
        self.total_charge = total_charge
        self.fermi_level = fermi_level
        self.fermi_level_start = fermi_level_start
        self.fixed_charge_mask_key = fixed_charge_mask_key
        self.require_fixed_charge_mask = require_fixed_charge_mask
        self.external_field = external_field
        self.tol = tol
        self.gmres_restart = gmres_restart
        self.max_iterations = max_iterations
        self.max_newton = max_newton
        self.adjoint_tol = adjoint_tol
        self.mixing = mixing
        self.num_scf_steps = num_scf_steps
        self.scf_tolerance = scf_tolerance
        self.initial_density = initial_density
        self.warm_start = warm_start
        self.warm_extrapolation_order = warm_extrapolation_order
        self.warm_start_max_displacement = warm_start_max_displacement
        self.head_precision = head_precision
        self.krylov_precision = krylov_precision
        self.update_jacobian_precision = update_jacobian_precision
        self.force_gemm_precision = force_gemm_precision
        self.mesh_spacing = mesh_spacing
        self.mesh_order = mesh_order
        self._last_inputs = None
        self._last_atoms_key = None
        self._last_geometry = None
        self._evaluated = False
        self._warned = set()

    dtype = property(lambda self: self._dtype)

    # ---- inputs ----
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

    def _ensemble(self):
        if self.ensemble is None:
            return "charge" if self.evaluator.model.constant_charge else "fermi"
        if self.ensemble not in ("charge", "fermi"):
            raise ValueError("ensemble must be 'charge', 'fermi' or None")
        return self.ensemble

    def _fermi_level(self, atoms, ensemble):
        if ensemble != "fermi":
            return None
        value = self.fermi_level if self.fermi_level is not None else atoms.info.get("fermi_level")
        if value is None:
            raise ValueError("ensemble 'fermi' needs fermi_level (argument or atoms.info['fermi_level'])")
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("fermi_level must be finite")
        return value

    def _mask(self, atoms):
        if self.fixed_charge_mask_key not in atoms.arrays:
            return None
        mask = np.asarray(atoms.arrays[self.fixed_charge_mask_key])
        if mask.shape != (len(atoms),) or not np.isin(mask, (0, 1)).all():
            raise ValueError(f"atoms.arrays['{self.fixed_charge_mask_key}'] must hold one 0/1 value per atom")
        return np.ascontiguousarray(mask, dtype=np.int32)

    def _options(self):
        def comparable(value):
            if isinstance(value, str) and value == "local_guess":
                return None  # the same as the default
            if value is None or isinstance(value, str):
                return value
            if isinstance(value, np.ndarray) or isinstance(value, (list, tuple)):
                array = np.asarray(value, dtype=np.float64)
                return (array.shape, array.tobytes())
            return value
        return tuple(comparable(getattr(self, name)) for name in ("solver",) + SOLVER_OPTIONS + LOOP_OPTIONS)

    def _inputs(self, atoms):
        """Inputs that ASE's state comparison does not see: field, charge, Fermi level, mask and the options."""
        mask = self._mask(atoms)
        ensemble = self._ensemble()
        return (self._field(atoms), self._charge(atoms), self._fermi_level(atoms, ensemble),
                None if mask is None else mask.tobytes(), self._options())

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol)
        if self._last_inputs is not None and self._inputs(atoms) != self._last_inputs:
            changes.append("fixed_point_inputs")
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

    def _near_last_geometry(self, atoms):
        """True when no position (minimum image along periodic directions) or cell entry moved by more than
        warm_start_max_displacement since the last evaluation."""
        limit = float(self.warm_start_max_displacement)
        if not limit >= 0.0:
            raise ValueError("warm_start_max_displacement must be >= 0")
        if self._last_geometry is None:
            return False
        last_positions, last_cell = self._last_geometry
        cell = atoms.cell.array
        if last_positions.shape != atoms.positions.shape or np.abs(cell - last_cell).max() > limit:
            return False
        delta = atoms.positions - last_positions
        periodic = np.asarray(atoms.pbc, dtype=bool)
        if periodic.any():
            fractional = np.linalg.solve(cell.T, delta.T).T
            fractional[:, periodic] -= np.round(fractional[:, periodic])
            delta = fractional @ cell
        return bool(np.abs(delta).max(initial=0.0) <= limit)

    # ---- evaluator settings ----
    def _configure(self, ensemble, charge, fermi):
        ev = self.evaluator
        if self.solver not in ("gmres", "unrolled"):
            raise ValueError("solver must be 'gmres' or 'unrolled'")
        if self.mixing is not None and not 0.0 < float(self.mixing) <= 1.0:
            raise ValueError("mixing must satisfy 0 < mixing <= 1")
        if self.num_scf_steps is not None and (not isinstance(self.num_scf_steps, (int, np.integer))
                                               or self.num_scf_steps < 2):
            raise ValueError("num_scf_steps must be an integer >= 2")
        if self.scf_tolerance is not None and not float(self.scf_tolerance) > 0:
            raise ValueError("scf_tolerance must be positive")
        if self.solver == "gmres" and any(getattr(self, name) is not None for name in LOOP_OPTIONS):
            self._warn_once("loop_options", "the gmres solver ignores mixing, num_scf_steps, scf_tolerance and "
                                            "initial_density (unrolled-mode settings)")
        ev.solver = self.solver
        ev.mixing = float("nan") if self.mixing is None else float(self.mixing)
        ev.num_scf_steps = -1 if self.num_scf_steps is None else int(self.num_scf_steps)
        ev.scf_tolerance = float("nan") if self.scf_tolerance is None else float(self.scf_tolerance)
        ev.initial_density = "local_guess"
        if isinstance(self.initial_density, str) and self.initial_density != "local_guess":
            raise ValueError("initial_density must be 'local_guess' or an [N, 4] array")
        if self.solver == "unrolled" and self.initial_density is not None and not (
                isinstance(self.initial_density, str) and self.initial_density == "local_guess"):
            rho = np.asarray(self.initial_density, dtype=np.float64)
            if rho.shape != (len(self.atoms), 4) or not np.isfinite(rho).all():
                raise ValueError("initial_density must be 'local_guess' or a finite [N, 4] array")
            ev.set_initial_density(np.ascontiguousarray(rho).ravel())
            ev.initial_density = "given"
            self._warn_once("given_start", "unrolled solver with a given initial_density: the forces are "
                                           "differentiated through the loop with the start held constant, so "
                                           "they miss the start's dependence on the positions and are only "
                                           "accurate if the loop is converged tightly; use 'local_guess' for "
                                           "accurate forces")
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be finite and positive")
        ev.ensemble = ensemble
        ev.total_charge = charge
        if fermi is not None:
            ev.fermi_level = fermi
        ev.fermi_level_start = float("nan") if self.fermi_level_start is None else float(self.fermi_level_start)
        ev.tol = float(self.tol)
        ev.gmres_restart = int(self.gmres_restart)
        ev.max_iterations = int(self.max_iterations)
        ev.max_newton = int(self.max_newton)
        ev.adjoint_tol = float("nan") if self.adjoint_tol is None else float(self.adjoint_tol)
        if self.krylov_precision not in ("float64", "float32"):
            raise ValueError("krylov_precision must be 'float64' or 'float32'")
        ev.krylov_precision = self.krylov_precision
        if self.update_jacobian_precision not in ("float64", "float32"):
            raise ValueError("update_jacobian_precision must be 'float64' or 'float32'")
        ev.update_jacobian_precision = self.update_jacobian_precision
        if self.force_gemm_precision not in ("float64", "float32"):
            raise ValueError("force_gemm_precision must be 'float64' or 'float32'")
        ev.force_gemm_precision = self.force_gemm_precision
        if self.head_precision is not None:
            if self.head_precision not in ("float64", "network"):
                raise ValueError("head_precision must be 'float64' or 'network'")
            ev.head_precision = self.head_precision
        if self.mesh_spacing is not None:
            spacing = float(self.mesh_spacing)
            if not np.isfinite(spacing) or spacing <= 0:
                raise ValueError("mesh_spacing must be finite and positive")
            ev.mesh_spacing = spacing
        if self.mesh_order is not None:
            if not isinstance(self.mesh_order, (int, np.integer)) or not 4 <= self.mesh_order <= 10:
                raise ValueError("mesh_order must be an integer between 4 and 10")
            ev.mesh_order = int(self.mesh_order)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        unknown = set(properties) - set(self.implemented_properties)
        if unknown:
            raise PropertyNotImplementedError(f"Unsupported properties: {sorted(unknown)}")
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        inputs = self._inputs(a)
        if self._evaluated and not system_changes and inputs == self._last_inputs:
            return
        self.results = {}
        self._evaluated = False
        pbc = tuple(bool(p) for p in a.pbc)
        if pbc not in ((True, True, True), (True, True, False)):
            raise ValueError("MACEFixedPoint supports cells periodic in all three directions or slabs with pbc "
                             "(True, True, False)")
        if not np.isfinite(a.positions).all() or not np.isfinite(a.cell.array).all():
            raise ValueError("positions and cell must be finite")
        if not abs(np.linalg.det(a.cell.array)) > 0:
            raise ValueError("MACEFixedPoint requires a nonsingular cell")
        numbers = np.asarray(a.numbers)
        if numbers.min(initial=1) < 1 or numbers.max(initial=1) > 118 or (self._types[numbers] < 0).any():
            missing = sorted(set(numbers.tolist()) - set(self._model_numbers))
            raise ValueError(f"atomic numbers {missing} are not in the model")
        types = np.ascontiguousarray(self._types[numbers])
        field, charge, fermi, mask_key, _ = inputs
        ensemble = self._ensemble()
        mask = self._mask(a)
        ev = self.evaluator
        if ev.model.fix_monopoles and mask is None:
            if self.require_fixed_charge_mask:
                raise ValueError(f"the model freezes the monopoles of masked atoms (fix_monopoles) but atoms.arrays "
                                 f"has no '{self.fixed_charge_mask_key}' (set require_fixed_charge_mask=False to run "
                                 f"with nothing frozen)")
            self._warn_once("no_mask", f"the model freezes the monopoles of masked atoms (fix_monopoles) but "
                                       f"atoms.arrays has no '{self.fixed_charge_mask_key}': nothing is frozen")
        if ev.model.fix_monopoles and mask is not None and mask.all() and ensemble == "charge":
            formal = float(self._formal[types].sum())
            if abs(charge - formal) > 1e-8:
                self._warn_once("all_frozen", f"every monopole is frozen at its formal charge (sum {formal:g}); the "
                                              f"requested total charge {charge:g} cannot be reached")
        self._configure(ensemble, charge, fermi)
        unrolled = self.solver == "unrolled"
        # Warm start only for the same atoms (count and species), ensemble and mask, and a nearby structure.
        atoms_key = (numbers.tobytes(), ensemble, mask_key)
        warm = (bool(self.warm_start) and atoms_key == self._last_atoms_key and not unrolled
                and self._near_last_geometry(a))
        if not warm and not unrolled:
            ev.set_warm_start(np.zeros(0), np.zeros(0))  # cold: restart the extrapolation history
        ev.warm_start = warm
        ev.warm_start_adjoint = warm
        if not isinstance(self.warm_extrapolation_order, (int, np.integer)) or not -1 <= self.warm_extrapolation_order <= 6:
            raise ValueError("warm_extrapolation_order must be an integer from -1 through 6")
        ev.warm_extrapolation_order = int(self.warm_extrapolation_order)
        ev.set_fixed_charge_mask(mask if mask is not None else np.zeros(0, dtype=np.int32))
        x = np.ascontiguousarray(a.positions, dtype=np.float64)
        cell = np.ascontiguousarray(a.cell.array, dtype=np.float64)
        pbc_array = np.ascontiguousarray(a.pbc, dtype=bool)
        i, j, shift = self._neighbor_list(x, cell, pbc_array, float(ev.r_cut))
        edges = np.ascontiguousarray([i, j], dtype=np.int32)
        # Image offsets without a BLAS call (as MACEVQ: a large matmul wakes OpenBLAS's spinning thread pool).
        offsets = shift[:, 0:1] * cell[0] + shift[:, 1:2] * cell[1] + shift[:, 2:3] * cell[2]
        vectors = np.ascontiguousarray(x[j] - x[i] + offsets)
        res = ev.compute_energy_forces(types, edges, vectors, x, cell, pbc_array, np.asarray(field))
        density = np.array(res["density_coefficients"])
        converged = bool(res["converged"]) and bool(res["adjoint_converged"])
        energy = float(res["energy"])
        self.results = dict(
            energy=energy, free_energy=energy, forces=np.array(res["forces"]), charges=density[:, 0].copy(),
            dipole=np.array(res["dipole"], dtype=np.float64), fermi_level=float(res["fermi_level"]),
            density_coefficients=density, local_density=np.array(res["local_density"]),
            iterations=np.array([int(np.sum(res["gmres_iterations"])), int(res["adjoint_iterations"])]),
            newton_steps=0 if unrolled else int(res["newton_steps"]),
            scf_steps=int(res["scf_steps"] if unrolled else res["damped_steps"]), converged=converged,
            status=str(res["status"]),
            residual_norm=float(res["final_avg_abs_change"] if unrolled else res["residual_norm"]))
        if not converged:
            warnings.warn(f"MACEFixedPoint: the fixed point did not converge (status {res['status']}, adjoint "
                          f"converged {res['adjoint_converged']}); returning the last iterate", stacklevel=2)
        self._last_inputs = inputs
        self._last_atoms_key = atoms_key
        self._last_geometry = (a.positions.copy(), a.cell.array.copy())
        self._evaluated = True
