#pragma once
// GPU evaluator of FixedPoint (self-consistent field) MACE models: the mace-tools FixedPointCore model by Chuck Witt,
// Niamh O'Neill and William J Baldwin. Same backbone kernels and host code as MACELSCCuda and MACEVQCuda
// (mace_cuda_backbone.cuh), channel width a multiple of 32 from 32 to 256. The fixed-point local part (rho0, the layer mixer x and the update
// block) is float64 per atom; the per-node linear maps run in float64 (head_precision "float64") or in float32
// (head_precision "network").
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "mace_fixed_point_parameters.hpp"
#include "mace_lsc_cuda.hpp"

// Results of MACEFixedPointCuda::solve (the Newton-GMRES fixed point and the energy, section 3.3-3.4 of the plan).
struct FixedPointSolveResult {
    double energy = 0, local_energy = 0, electron_energy = 0, electrostatic_energy = 0, slab_energy = 0,
           field_energy = 0;
    std::vector<double> density;        // [N][4] (q, p_y, p_z, p_x)
    std::vector<double> local_density;  // rho0 [N][4]
    std::vector<double> features;       // v [N][F] at the solution (normalised)
    double fermi_level = 0;
    std::array<double, 3> dipole{};     // sum q r + p (Cartesian; positions as given)
    std::string ensemble, status;       // status (gmres): converged, max_newton, max_iterations, newton_failed;
                                        // (unrolled, as mace-tools): converged, diverged, max_steps_reached
    std::string solver = "gmres";       // the solver that produced this result
    int scf_steps = 0;                  // unrolled: executed mixing steps (mace-tools terminated_step + 1)
    double final_avg_abs_change = 0;    // unrolled: mean |rho^{k+1} - rho^k| of the last step
    std::string start;                  // the start Newton ran from: warm, damped or cold
    int warm_order = -2;                // warm start: extrapolation order used (-1 previous; -2 none)
    double start_residual_norm = 0;     // |r| at the start Newton ran from
    std::vector<std::string> start_fallbacks;  // starts abandoned before it (and why)
    bool converged = false;
    int newton_steps = 0, damped_steps = 0, backtracks = 0;
    std::vector<int> gmres_iterations;  // per Newton step
    double residual_norm = 0, cold_residual_norm = 0;
    double seconds_solve = 0, seconds_energy = 0;
};

// Per-step record of the unrolled loop (section 3.6 of the plan), host copies; k = 0 .. steps - 1.
struct FixedPointUnrolledHistory {
    int steps = 0;
    double mixing = 0, scf_tolerance = 0;
    int num_scf_steps = 0;
    std::string status;
    std::vector<double> rho_init;          // [N][4] rho^0
    std::vector<double> rho_r;             // [steps][N][4] the input of step k (rho_r^0 = renormalised rho^0)
    std::vector<double> features;          // [steps][N][F] v_k
    std::vector<double> chi;               // [steps + 1][N] (constant charge): [0] pre-loop, [k + 1] step k
    std::vector<double> chi_total;         // [steps + 1]
    std::vector<double> mu;                // [steps] mu_k (the Fermi level used by step k)
    std::vector<double> total_charge;      // [steps] Q_k = sum q of rho^{k+1}
    std::vector<double> change;            // [steps]
    std::vector<double> delta_mu_raw;      // [steps] constant charge (0 where the step did not update mu)
    std::vector<int> mu_updated, clamp_active, mu_branch;  // [steps]; branch 0 all fixed, 1 |chi_T| < 1e-6, 2 general
    double mu_out = 0;
};

// Diagnostics of MACEFixedPointCuda::compute_forces (adjoint forces, section 3.5 of the plan).
struct FixedPointForceResult {
    std::vector<double> forces;              // [N][3] = -dE/dR
    std::vector<double> lambda, dE_dy;       // [4N (+1)]
    std::vector<double> position_gradient;   // [N][3] explicit dE/dR at fixed y and H (mesh, Coulomb, slab, field)
    std::vector<double> H1_adjoint, H2_adjoint;  // dE/dH [N][4C] per node ([l][m][channel]), before the backbone
    int adjoint_iterations = 0;
    bool adjoint_converged = false;
    double adjoint_residual = 0;
    int adjoint_refinements = 0;          // float32 Krylov: refinement passes of the adjoint solve
    int zero_norm_channels = 0;              // SmoothDevReadout channels with |t_1| = 0 (derivative set to 0)
    bool with_backbone = false;
    double seconds = 0;
};

class MACEFixedPointCuda {
public:
    explicit MACEFixedPointCuda(const std::string& filename, const std::string& precision = "float32");
    ~MACEFixedPointCuda();
    MACEFixedPointCuda(const MACEFixedPointCuda&) = delete;
    MACEFixedPointCuda& operator=(const MACEFixedPointCuda&) = delete;

    // Device and model metadata (names as in MACEVQCuda; read by the shared backbone templates).
    std::string precision, device_name;
    int device_id = -1, compute_capability_major = 0, compute_capability_minor = 0;
    int num_elements = 0, num_channels = 0, num_interactions = 0, num_knots = 0;
    double r_cut = 0, r_min = 0;
    std::vector<int> atomic_numbers;
    std::vector<double> formal_charges;
    bool float32_mixed = false, tensor_cores = false, parameters_on_device = false;
    bool use_batched_reverse = false;
    size_t batched_reverse_calls = 0;
    bool use_compact_first_layer = false, can_compact_first_layer = false;
    size_t compact_first_forward_calls = 0, compact_first_reverse_calls = 0;
    size_t device_parameter_bytes = 0;
    int num_nodes = 0, num_edges = 0;
    bool has_geometry = false;
    double local_energy = 0;
    bool has_local_results = false;

    // The fixed-point model (from the JSON).
    FixedPointParameters model;
    // "float64" or "network" (the per-node linear maps of the local part in float32).
    std::string head_precision = "network";

    // Per-atom 0/1 mask (fixed monopoles); empty means no masked atom. Applies from the next compute_local.
    void set_fixed_charge_mask(std::span<const int> mask);
    std::vector<int> fixed_charge_mask;

    // Backbone, then the fixed-point local part (rho0, x, the update-block precompute). Returns the local energy.
    double compute_local(std::span<const int> node_types, std::span<const int> senders,
                         std::span<const int> receivers, std::span<const double> edge_vectors);
    // As compute_local, with the graph on the device (device pointers, read on this evaluator's stream after a
    // device synchronisation by the caller); node_types is a host copy.
    double compute_local_device_graph(std::span<const int> node_types, const int* device_node_types, int edges,
                                      const int* device_senders, const int* device_receivers,
                                      const double* device_edge_vectors);
    // Test entry: the fixed-point local part from given H1/H2 ([node][l][m][channel], float32), without the backbone.
    void compute_local_injected(std::span<const int> node_types, std::span<const float> H1, std::span<const float> H2);
    bool has_fixed_point_local = false;
    std::map<std::string, LSCCudaArray> download_local(bool diagnostics = true) const;
    // rho0 [N][4], x [N][4C] ([l][m][channel] per node), D [N][4] (mask rows), and A, c [N][4][F], [N][4] (affine) or
    // A_skip, c_skip, Rs (non-linear).
    std::map<std::string, LSCCudaArray> download_fixed_point_local() const;
    // U(x, z, v) and A(v) = dU/dv (masked) for field features v [N][F] (mace-tools order): host copies.
    void update_block(std::span<const double> v, std::vector<double>& U, std::vector<double>& A);

    // ---- Fixed point (stage 5): run-time options (names as the ASE arguments / LAMMPS keywords) ----
    std::string ensemble = "charge";     // "charge" (constant total charge) or "fermi" (constant Fermi level)
    double total_charge = 0.0;           // constant charge
    double fermi_level = 0.0;            // constant Fermi level
    double fermi_level_start = NAN;      // constant charge: start value of mu (NaN: the model's fermi_level_offset)
    double tol = 1e-8;                   // |r| <= tol |r(rho0, mu_start)|
    int gmres_restart = 100, max_iterations = 1000, max_newton = 10;  // max_iterations: GMRES budget of each start's Newton solve
    int damped_start_steps = -1;         // damped mixing steps before Newton; -1: 10 (non-linear family) or 0 (affine)
    double damped_start_mixing = 0.1;
    double mesh_spacing = 0.8;           // feature and Coulomb meshes (Angstrom, B-spline order)
    int mesh_order = 7;                  // stage 10: forces within 1.6e-5 eV/A of a 0.4 A/order-10 mesh
    bool warm_start = false;             // start Newton from the previous solution (same N and ensemble)
    // ---- Unrolled mode (stage 9): the mace-tools damped loop replicated exactly, float64 ----
    std::string solver = "gmres";        // "gmres" (Newton-GMRES) or "unrolled"
    double mixing = NAN;                 // unrolled: mixing parameter alpha (NaN: the model's scf_defaults)
    int num_scf_steps = -1;              // unrolled: mace-tools num_scf_steps (>= 2; -1: the model's scf_defaults)
    double scf_tolerance = NAN;          // unrolled: mean |change| tolerance (NaN: the model's scf_defaults)
    std::string initial_density = "local_guess";  // unrolled: "local_guess" (rho0) or "given" (set_initial_density)
    int force_num_steps = 0;             // test only: > 0 runs exactly this many mixing steps (no early stop)
    void set_initial_density(std::span<const double> rho);  // [N][4], for initial_density "given"
    FixedPointUnrolledHistory unrolled_history() const;     // the last unrolled solve (download)
    // Download the per-atom diagnostics after each evaluation: result.features and force_result dE_dy,
    // position_gradient, H1/H2 adjoints (tests; costly at MD sizes). density, local_density, forces and lambda
    // are always downloaded.
    bool diagnostics = false;

    // Positions [N][3] (Cartesian, as given), cell rows, pbc (T T T or T T F) and the external field; needs the
    // local part (compute_local or compute_local_injected) first, and must be called again after every new local part
    // and after a mesh_spacing / mesh_order change (the fixed-charge mask applies from the next local part).
    void set_structure(std::span<const double> positions, const std::array<double, 9>& cell,
                       const std::array<bool, 3>& pbc, const std::array<double, 3>& external_field);
    // Newton-GMRES fixed point and the energy at the solution.
    void solve();
    double compute_energy(std::span<const int> node_types, std::span<const int> senders, std::span<const int> receivers,
                          std::span<const double> edge_vectors, std::span<const double> positions,
                          const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
                          const std::array<double, 3>& external_field);
    FixedPointSolveResult result;
    bool has_solution = false;

    // Adjoint forces at the last solution (stage 6): F = -(dE/dR|_y - lambda^T dr/dR|_y) with J^T lambda = dE/dy.
    // With the local part from compute_local the backbone reverse is included; after compute_local_injected the
    // forces hold the explicit position terms only and force_result.H*_adjoint give dE/dH.
    void compute_forces();
    double adjoint_tol = NAN;          // NaN: tol; |J^T lambda - g| <= adjoint_tol |g|
    bool warm_start_adjoint = true;    // start the adjoint GMRES from the previous lambda (same unknowns)
    // Warm-start extrapolation (stage 10): < 0 start from the previous solution; k >= 0 Kolafa's always-stable
    // predictor (ASPC) of order k over the last k + 2 converged solutions (J. Kolafa, J. Comput. Chem. 25, 335 (2004);
    // as MACEVQ / mace-tools warm_kolafa), for both the fixed point y and the adjoint lambda. The history restarts when
    // the number of unknowns, the ensemble, the total charge / Fermi level, the field or the mask change, and a repeat
    // of the latest positions replaces the latest entry.
    int warm_extrapolation_order = 2;
    // Precision of the field-feature mesh inside the GMRES products (stage 10): "float64", or "float32" (float32
    // grids and FFTs; every Newton residual and the adjoint refinement residual stay float64, so the solution keeps
    // the float64 tolerance). With float32 each GMRES solve stops at no less than krylov_single_floor times its
    // right-hand side; Newton steps / adjoint refinement passes then finish the solve.
    std::string krylov_precision = "float32";  // stage 10 default (user 2026-12-13)
    // Precision of the update-block Jacobian A (non-linear family; stage 13): "float32" runs the F tangent streams of
    // the update MLP in float32 (U and the Newton residual stay float64), "float64" all streams in float64.
    std::string update_jacobian_precision = "float32";
    // Precision of the per-node linear maps of the force pass (stage 13): the update-block reverse and the layer-mixer
    // reverse that carry the adjoint into the (float32) backbone reverse. "float32" (float32 weight copies, cuBLAS
    // SGEMM; float64 model precision always uses float64) or "float64". The adjoint solve itself and the
    // unrolled-mode reverse always stay float64.
    std::string force_gemm_precision = "float32";
    double krylov_single_floor = 1e-6;
    int max_adjoint_refinements = 10;
    bool debug_zero_lambda = false;    // test only: lambda = 0 (forces at fixed rho*, mu*)
    FixedPointForceResult force_result;
    bool has_forces = false;
    double compute_energy_forces(std::span<const int> node_types, std::span<const int> senders,
                                 std::span<const int> receivers, std::span<const double> edge_vectors,
                                 std::span<const double> positions, const std::array<double, 9>& cell,
                                 const std::array<bool, 3>& pbc, const std::array<double, 3>& external_field);
    // As compute_energy_forces with the graph already on the device (the LAMMPS KOKKOS pair, as MACEVQCuda):
    // device_node_types (N), device_senders / device_receivers (edges), device_edge_vectors (3 x edges) are device
    // pointers read on this evaluator's stream after a device synchronisation by the caller; node_types and positions
    // (unwrapped) are host copies.
    double compute_energy_forces_device_graph(std::span<const int> node_types, const int* device_node_types, int edges,
                                              const int* device_senders, const int* device_receivers,
                                              const double* device_edge_vectors, std::span<const double> positions,
                                              const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
                                              const std::array<double, 3>& external_field);
    // Warm start in a new atom order (e.g. LAMMPS after sorting): y = [rho (4N), mu (constant charge)] and, if not
    // empty, the adjoint lambda (same size). Used by the next solve / compute_forces with warm_start /
    // warm_start_adjoint and the same number of unknowns and ensemble (4N + 1: charge, 4N: fermi).
    void set_warm_start(std::span<const double> y, std::span<const double> lambda);
    // Device copy of the last forces (3N), valid until the next evaluation.
    const double* forces_device() const;
    // Test entry: uploads the host graph to device buffers, then compute_energy_forces_device_graph.
    double compute_energy_forces_device_graph_test(std::span<const int> node_types, std::span<const int> senders,
                                                   std::span<const int> receivers, std::span<const double> edge_vectors,
                                                   std::span<const double> positions,
                                                   const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
                                                   const std::array<double, 3>& external_field);

    // Test entries (host copies). y = [rho (4N), mu (constant charge only)]. residual linearises at y; the Jacobian
    // products use the last linearisation point.
    std::vector<double> residual_host(std::span<const double> y);
    std::vector<double> jacobian_vector_host(std::span<const double> w);
    std::vector<double> jacobian_transpose_vector_host(std::span<const double> lambda);
    std::vector<double> features_host(std::span<const double> rho, double mu);
    std::vector<double> electron_energies_host(std::span<const double> rho, std::span<const double> v);
    // Coulomb, slab and external-field energies of a density.
    std::array<double, 3> electrostatics_host(std::span<const double> rho);

    size_t sgemm_calls() const;
    size_t tensor_core_gemm_calls() const;
    size_t workspace_bytes() const;
    std::map<std::string, LSCCudaArray> parameter_metadata() const;
    LSCCudaArray download_parameter(const std::string& name) const;

private:
    struct DeviceData;
    std::unique_ptr<DeviceData> device;
    void geometry(std::span<const int> node_types, std::span<const int> senders, std::span<const int> receivers,
                  std::span<const double> edge_vectors);
    void backbone();
    void fixed_point_local();
    template <class T> void fixed_point_local_typed();
    void update_block_device(const double* v, double* U, double* A);
    // Solver pieces (device pointers on the evaluator stream).
    size_t unknowns() const;
    const double* mu_pointer(const double* y) const;
    void features_device(const double* rho, const double* mu, double* v);
    void residual_device(const double* y, double* r);
    void jacobian_device(const double* w, double* out, bool single = false);
    void jacobian_transpose_device(const double* lambda, double* out, bool single = false);
    int damped_loop_device(double alpha, int steps, double tol, double* y, bool* diverged = nullptr);
    void solve_unrolled();
    void compute_forces_unrolled();
    void energy_device(const double* y);
    double norm_device(const double* x, size_t n);
    void update_block_reverse_x(const double* ubar, double* xbar, const double* v = nullptr);  // v: fp_v
    void update_block_jvp_reverse(const double* ubar, const double* v, double* xbar_acc, double* t_acc);
    void gemm64(const std::string& weight, int rows, const double* in, double* out, double beta, bool transpose);
    bool gemm32_active = false;  // set around the force-pass maps when force_gemm_precision is float32
    void linear_t64(const std::string& name, const double* in, double* out, double beta);
};
