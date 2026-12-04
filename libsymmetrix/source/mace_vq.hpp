#pragma once

#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include "mace_lsc_electrostatics.hpp"

// Native evaluator for MACE VariationalQuadratic (VQ) models (mace-tools VariationalQuadraticCore) with the formal
// charge baseline, CPU float64, one process. Same MACE backbone, radial splines, readouts and electrostatics as the
// LSC evaluator (shared code in mace_lsc_backbone.hpp). Charges and dipoles are p = p0 + dp with p0 = [formal, 0, 0, 0]
// and dp from the constrained quadratic solve: minimise 1/2 dp.(J + F) dp + (chi + J p0 + v_ext).dp at fixed total
// charge, with per-atom hardness blocks F_i and linear drive chi_i read out from the last-layer features.
// Density coefficients use the order [q, d_y, d_z, d_x] per atom.
class MACEVQ {
public:
    explicit MACEVQ(std::string filename);
    ~MACEVQ();

    // Model metadata (names as in MACELSC).
    int format_version, num_elements, num_channels, num_interactions, l_max, L_max;
    int source_num_elements;
    std::string model_type, export_status, head, feature_layout, default_pbc_handling, charge_baseline;
    double r_cut, radial_spline_r_min, radial_spline_scale, kspace_cutoff;
    double density_smearing_width;
    bool include_self_interaction;
    std::vector<int> atomic_numbers, source_element_indices;
    std::vector<double> atomic_energies, formal_charges;
    std::vector<std::vector<double>> node_embedding;
    // Each shape is [hidden functions, knots, projected radial outputs].
    std::vector<std::array<int, 3>> interaction_radial_shapes;
    // VQ heads: hardness order (0: monopoles only; 1: monopoles and dipoles), linear drive, monopoles frozen at the
    // formal charge where the fixed-charge mask is set, the hardness floor and the Fermi-level offset (eV).
    int hardness_max_l = 0;
    bool linear_drive = false, fix_monopoles = false;
    double hardness_eps = 0.0, fermi_level_offset = 0.0;
    std::array<std::vector<double>, 2> energy_readout_weights() const;

    // Local part on a one-process graph: senders/receivers are atom indices, edge vectors are physical
    // receiver-to-sender image vectors. Feature buffers follow Polar's [atom][l][m][channel] layout.
    void compute_local(std::span<const int> node_types, std::span<const int> senders,
                       std::span<const int> receivers, std::span<const double> edge_vectors);
    std::vector<double> initial_features, A0, A1, M0, M1, H1, H2;
    std::vector<double> local_node_energies;
    std::array<std::vector<double>, 2> layer_node_energies;
    double local_energy = 0.0;
    bool has_local_results = false;

    // Local part, then p0 and the heads for these positions (Cartesian, Angstrom). No solve.
    void compute_charges(std::span<const int> node_types, std::span<const int> senders,
                         std::span<const int> receivers, std::span<const double> edge_vectors,
                         std::span<const double> positions);
    // After compute_charges: p0 (4N). Per atom: hardness F_i (row-major 4x4) and drive chi_i (4; zero without a drive).
    std::vector<double> formal_density, hardness, drive;
    bool has_charge_results = false;

    // Coulomb operator J v = dE_Coul/dp at p = v (4N) for the positions of the last charge stage, including the
    // mixed_periodic slab term (field_constant/V) M_z(v) [z_i, 0, 1, 0] for pbc T T F. Uses the electrostatics hook
    // if set, else the direct sums. No stored state changes.
    std::vector<double> coulomb_apply(std::span<const double> v, const std::array<double, 9>& cell,
        const std::array<bool, 3>& pbc, const std::string& pbc_handling = "") const;

    // Inputs of the constant-charge solve, used by the following energy evaluations. fixed_charge_mask: one 0/1
    // per atom (1 = monopole frozen at its formal charge), applied only for fix_monopoles models (as mace-tools);
    // an empty mask freezes nothing. total_charge in e.
    void set_vq_inputs(std::span<const int> fixed_charge_mask, double total_charge);
    double total_charge = 0.0;
    std::vector<int> fixed_charge_mask;
    double cg_tol = 1e-6;       // stop at |P r| <= cg_tol |P b| (projected residual; P removes the constraint direction)
    int cg_max_iter = 2000;
    bool cg_warm_start = true;  // start from the previous dp when the species list is unchanged
    // Warm start from the history of solves: < 0 the previous dp; k >= 0 Kolafa's ASPC predictor of order k over
    // the last k + 2 solutions (mace_vq_solver.hpp VQWarmHistory).
    int cg_extrapolation_order = -1;
    void reset_vq_warm_start();
    // Warm start for the next solve: dp (4 per atom) used if the next species list equals types (e.g. dp carried
    // across a reordering of the atoms, as the LAMMPS pair does by atom tag). Ignored if cg_warm_start is false.
    void set_vq_warm_start(std::span<const double> dp, std::span<const int> types);

    // Energy (eV): charges stage, constrained solve, then
    // E = E_local + E_Coul(p) [+ slab correction] + field . D(p) + sum_i (1/2 dp_i F_i dp_i + chi_i . dp_i).
    // cell rows are lattice vectors; pbc T T T, T T F (slab: mixed_periodic adds the z dipole correction) or F F F.
    void compute_energy(std::span<const int> node_types, std::span<const int> senders,
                        std::span<const int> receivers, std::span<const double> edge_vectors,
                        std::span<const double> positions, const std::array<double, 9>& cell,
                        const std::array<bool, 3>& pbc, const std::string& pbc_handling,
                        const std::array<double, 3>& external_field);
    double energy = 0.0, electrostatic_energy = 0.0, slab_energy = 0.0, field_energy = 0.0, hardness_energy = 0.0;
    // p = p0 + dp (4N), dp (4N), charges p_q (N), Cartesian atomic dipoles (N x 3, xyz) and the total dipole
    // D(p) = sum_i q_i r_i + sum_i d_i (xyz, e Angstrom).
    std::vector<double> density_coefficients, delta_density, partial_charges, partial_dipoles;
    std::array<double, 3> dipole = {};
    // Lagrange multiplier of the total-charge constraint and Fermi level mu + fermi_level_offset (eV); both NaN
    // when no monopole is free. Solver iterations and final relative projected residual.
    double vq_mu = 0.0, fermi_level = 0.0, cg_residual = 0.0;
    int cg_iterations = 0;
    bool has_energy_results = false;

    // Energy and Hellmann-Feynman forces (dE/dR at fixed dp; the constraint does not depend on positions):
    // electrostatics at fixed p, field and slab terms with the full charges p_q, hardness/drive heads through the
    // backbone. Stress (ASE order, eV/A^3) for a nonsingular cell if compute_stress.
    void compute_energy_forces(std::span<const int> node_types, std::span<const int> senders,
                               std::span<const int> receivers, std::span<const double> edge_vectors,
                               std::span<const double> positions, const std::array<double, 9>& cell,
                               const std::array<bool, 3>& pbc, const std::string& pbc_handling,
                               const std::array<double, 3>& external_field, bool compute_stress);
    // Flattened forces (N x 3, eV/A). Strain derivatives dE/dstrain (row-major 3x3, symmetrised), virial
    // [xx,yy,zz,xy,xz,yz] (eV), ASE stress [xx,yy,zz,yz,xz,xy] (eV/A^3).
    std::vector<double> forces;
    std::array<double, 9> strain_derivative = {}, electrostatic_strain_derivative = {};
    std::array<double, 6> virial = {}, stress = {};
    bool has_force_results = false, has_stress_results = false;
    // Per-atom partition of the total energy (sums to energy): local + 1/2 p_i . dE_Coul/dp_i + field terms
    // (slab part halved) + 1/2 dp_i F_i dp_i + chi_i . dp_i. Needs an energy evaluation.
    std::vector<double> node_energies() const;

    // Electrostatics: direct sums by default; a hook (full derivatives, as for MACELSC) or the native CPU mesh.
    void set_electrostatics_hook(LSCElectrostaticsHook hook);
    bool has_electrostatics_hook() const;
    void set_mesh_electrostatics(double spacing = 0.7, int order = 8);
    LSCElectrostaticsContext electrostatics_context(const std::array<double, 9>& cell,
        const std::array<bool, 3>& pbc, const std::string& mode) const;
    LSCElectrostaticsResult evaluate_direct_electrostatics(
        std::span<const double> positions, std::span<const double> density,
        const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
        const std::string& pbc_handling = "") const;
    bool can_evaluate_energy() const;

private:
    struct Parameters;
    std::unique_ptr<Parameters> parameters;
    void load(const std::string& filename);
    void clear_charge_results();
    void clear_energy_results();
    void clear_force_results();
    // out = J v for the positions of the charge stage, context from electrostatics_context; slab adds the
    // mixed_periodic z dipole term.
    void coulomb_operator(std::span<const double> v, const std::array<double, 9>& cell,
        const std::array<bool, 3>& pbc, const LSCElectrostaticsContext& context, bool slab,
        std::vector<double>& out) const;
};
