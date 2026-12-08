#pragma once

#include <array>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include "mace_lsc_cuda.hpp"
#include "mace_lsc_electrostatics.hpp"

// Packs a VariationalQuadratic (formal charge baseline) JSON for the GPU: the shared backbone arrays as for LSC
// (initial embedding = node_embedding) plus the VQ heads. Validated through the CPU MACEVQ reader.
LSCCudaParameters prepare_vq_cuda_parameters(const std::string& filename, const std::string& precision);

// GPU evaluator for MACE VariationalQuadratic models, one process. Same backbone kernels and host code as
// MACELSCCuda (mace_cuda_backbone.cuh); float32 or float32-mixed network. Heads, electrostatics, the constrained
// solve and all charge/energy/force assembly are float64. The solve is the CPU MACEVQ's projected CG
// (mace_vq_solver.hpp) on host vectors; each operator application J v runs on the device (direct sums, a device
// hook or the native CUDA mesh, which uses its energy-only path inside the solve). Outputs follow MACEVQ.
class MACEVQCuda {
public:
    explicit MACEVQCuda(const std::string& filename, const std::string& precision = "float32");
    ~MACEVQCuda();
    MACEVQCuda(const MACEVQCuda&) = delete;
    MACEVQCuda& operator=(const MACEVQCuda&) = delete;

    // Device and model metadata (names as in MACELSCCuda).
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
    // VQ heads (as MACEVQ).
    int hardness_max_l = 0;
    bool linear_drive = false, fix_monopoles = false;
    double hardness_eps = 0.0, fermi_level_offset = 0.0;
    // Used for an empty pbc_handling (as MACEVQ).
    std::string default_pbc_handling;

    // Local part: one-process graph (atom indices, receiver-to-sender image vectors). Returns the local energy.
    double compute_local(std::span<const int> node_types, std::span<const int> senders,
                         std::span<const int> receivers, std::span<const double> edge_vectors);
    double local_energy = 0;
    bool has_local_results = false;
    std::map<std::string, LSCCudaArray> download_local(bool diagnostics = true) const;

    // Local part, then p0 and the heads. Host copies: p0 (4N), hardness F_i (N x 16) and drive chi_i (N x 4).
    void compute_charges(std::span<const int> node_types, std::span<const int> senders,
                         std::span<const int> receivers, std::span<const double> edge_vectors,
                         std::span<const double> positions);
    std::vector<double> formal_density, hardness, drive;
    bool has_charge_results = false;

    // J v for the positions of the last charge stage (including the slab term for pbc T T F, mixed_periodic).
    std::vector<double> coulomb_apply(std::span<const double> v, const std::array<double, 9>& cell,
        const std::array<bool, 3>& pbc, const std::string& pbc_handling = "");

    void set_vq_inputs(std::span<const int> fixed_charge_mask, double total_charge);
    double total_charge = 0.0;
    std::vector<int> fixed_charge_mask;
    double cg_tol = 1e-6;
    int cg_max_iter = 2000;
    bool cg_warm_start = true;
    int cg_extrapolation_order = -1;  // as MACEVQ: < 0 previous dp, k >= 0 ASPC of order k
    // Preconditioner of the projected CG (all on the device): "none", "block_jacobi" (per-atom inverses of
    // K (J_ii + F_i) K) or "two_level" (block Jacobi plus a balancing Neumann-Neumann coarse correction on the
    // uniform pattern and cos/sin plane waves of the cg_coarse_waves shortest reciprocal vectors on the free
    // monopoles, as mace-tools' two_level). A stale coarse space leaves the solution exact and only costs
    // iterations, so it is rebuilt after cg_coarse_rebuild_every solves, when two
    // consecutive solves need more than 1.25 x the fewest iterations since the build (+2), when the atoms carrying
    // free monopoles moved by more than 1 A RMS since the build (e.g. relabelled), on a cell change above 2%,
    // and when the number of atoms, species, mask, electrostatics or these settings change. If the preconditioned CG
    // breaks down, the solve is repeated without the preconditioner (preconditioner_fallbacks).
    std::string cg_preconditioner = "none";
    int cg_coarse_waves = 200;
    // Store the coarse space Q, A Q in float32 for the preconditioner applies (built and E^+ in float64; the
    // gemvs accumulate in double). The preconditioner stays symmetric positive semidefinite because the same
    // stored Q, A Q enter W and W^T; only the iteration count can change, not the converged solution.
    bool cg_coarse_float32 = true;
    // Run the CG recurrence on the device (vectors stay on the GPU, one small status read per iteration);
    // false: the host loop of mace_vq_solver.hpp with one operator upload/download per iteration. Below
    // cg_device_loop_min_atoms the host loop is used anyway: with tiny vectors the device loop's ~15 kernel launches
    // per iteration cost more than the host loop's copies (RTX 4090: 294 atoms 3.85 vs 4.00 ms/step, 1176 atoms
    // 5.41 vs 5.32).
    bool cg_device_loop = true;
    int cg_device_loop_min_atoms = 1000;
    int cg_coarse_rebuild_every = 1000;
    size_t coarse_builds = 0;
    int coarse_columns = 0;  // rank of the last coarse space (0: block Jacobi alone)
    size_t preconditioner_fallbacks = 0;
    size_t coarse_adaptive_rebuilds = 0;
    size_t coarse_relabel_rebuilds = 0;
    void reset_vq_warm_start();
    void set_vq_warm_start(std::span<const double> dp, std::span<const int> types);  // as MACEVQ

    void compute_energy(std::span<const int> node_types, std::span<const int> senders,
                        std::span<const int> receivers, std::span<const double> edge_vectors,
                        std::span<const double> positions, const std::array<double, 9>& cell,
                        const std::array<bool, 3>& pbc, const std::string& pbc_handling,
                        const std::array<double, 3>& external_field);
    double energy = 0.0, electrostatic_energy = 0.0, slab_energy = 0.0, field_energy = 0.0, hardness_energy = 0.0;
    std::vector<double> density_coefficients, delta_density, partial_charges, partial_dipoles;
    std::array<double, 3> dipole = {};
    double vq_mu = 0.0, fermi_level = 0.0, cg_residual = 0.0;
    int cg_iterations = 0;
    bool has_energy_results = false;

    void compute_energy_forces(std::span<const int> node_types, std::span<const int> senders,
                               std::span<const int> receivers, std::span<const double> edge_vectors,
                               std::span<const double> positions, const std::array<double, 9>& cell,
                               const std::array<bool, 3>& pbc, const std::string& pbc_handling,
                               const std::array<double, 3>& external_field, bool compute_stress);
    // As compute_energy_forces, with the graph already on the device (e.g. built by the LAMMPS KOKKOS pair from its
    // device neighbor list): device_node_types (N), device_senders / device_receivers (edges) and
    // device_edge_vectors (3 x edges) are device pointers read on this evaluator's stream after a device
    // synchronisation by the caller. node_types and positions are host copies (the charge solve runs on the host).
    void compute_energy_forces_device_graph(std::span<const int> node_types, const int* device_node_types, int edges,
                                            const int* device_senders, const int* device_receivers,
                                            const double* device_edge_vectors, std::span<const double> positions,
                                            const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
                                            const std::string& pbc_handling,
                                            const std::array<double, 3>& external_field, bool compute_stress);
    // Device copy of the last forces (3N), valid until the next evaluation.
    const double* forces_device() const;
    std::vector<double> forces;
    std::array<double, 9> strain_derivative = {};
    std::array<double, 6> virial = {}, stress = {};
    bool has_force_results = false, has_stress_results = false;
    // Per-atom partition of the energy (as MACEVQ::node_energies), computed on the device.
    std::vector<double> node_energies();

    // Electrostatics: direct GPU sums by default (realspace or Ewald), a device hook, a host hook (copies), or
    // the native CUDA mesh.
    void set_electrostatics_hook(LSCCudaElectrostaticsHook hook);
    void set_electrostatics_host_hook(LSCElectrostaticsHook hook);
    void set_mesh_electrostatics(double spacing = 0.7, int order = 8);
    bool has_electrostatics_hook() const;
    LSCElectrostaticsContext electrostatics_context(const std::array<double, 9>& cell,
        const std::array<bool, 3>& pbc, const std::string& mode) const;

    size_t sgemm_calls() const;
    size_t tensor_core_gemm_calls() const;
    size_t workspace_bytes() const;
    std::map<std::string, LSCCudaArray> parameter_metadata() const;
    LSCCudaArray download_parameter(const std::string& name) const;

private:
    struct DeviceData;
    std::unique_ptr<DeviceData> device;
    void clear_charge_results();
    void clear_energy_results();
    void clear_force_results();
    void geometry(std::span<const int> node_types, std::span<const int> senders,
                  std::span<const int> receivers, std::span<const double> edge_vectors);
    void heads();
    // Resolves mode, cell volume and k-vectors (direct reciprocal) for this cell; stored for the operator.
    void prepare_electrostatics(const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
                                const std::string& pbc_handling);
    // out (device, 4N) = dE_Coul/dp at p = v (device, 4N), without the slab term.
    void coulomb_device(const double* v, double* out);
    void coulomb_host(const std::vector<double>& v, std::vector<double>& out);
    // Preconditioner state for the solve with keep (1 free / 0 frozen per coefficient); returns false for "none".
    bool prepare_preconditioner(const std::vector<double>& keep, const std::array<double, 9>& cell);
    void build_coarse_space(const std::vector<double>& keep, const std::array<double, 9>& cell);
    void apply_preconditioner(const std::vector<double>& r, std::vector<double>& z);
    void apply_preconditioner_device(const double* r, double* out);
};
