#pragma once
// Host loader of FixedPoint (self-consistent field) MACE models for the GPU evaluator MACEFixedPointCuda.
// The model is the mace-tools FixedPointCore model by Chuck Witt, Niamh O'Neill and William J Baldwin; the JSON comes
// from symmetrix/extract_mace_fixed_point.py (section "fixed_point"). No CPU evaluator: the JSON is validated here,
// without the CPU LSC/VQ readers (which accept 128 channels only), and packed for the device.
#include "mace_fixed_point_cuda_mesh.hpp"
#include "mace_lsc_cuda.hpp"

#include <string>
#include <vector>

// The widest electron readout MLP layer the GPU kernels hold for channel width C: 256, or 2C above C = 128 (the
// SmoothDevReadout MLP input is 2C wide: scalars and l = 1 norms).
constexpr long fixed_point_electron_width(long C) { return 2 * C > 256 ? 2 * C : 256; }

struct FixedPointParameters {
    int num_channels = 0, num_species = 0, num_widths = 0, num_features = 0;
    // Update block: "OneBodyVariableUpdate" (affine: U = c + A v) or "OneBodyScaledNonLinearUpdate" (U non-linear in
    // v through an e3nn FullyConnectedNet on the scalar channels when has_mlp).
    std::string update_type;
    bool nonlinear = false, has_mlp = false;
    std::vector<int> mlp_in, mlp_out, mlp_activation;
    std::vector<double> mlp_scale;
    // Electron energy readout: "OneBodyMLPFieldReadout", "SmoothDevReadout" or "none".
    std::string electron_type;
    bool include_electron = false;
    std::vector<int> el_mlp_in, el_mlp_out, el_mlp_activation;
    std::vector<double> el_mlp_scale;
    bool el_has_scale = false;  // SmoothDevReadout density_scale present
    double el_gate_epsilon = 1e-10, el_gate_offset = 1e-5, el_scale_clamp = 1e-8;
    // Masks (mace-tools constrain_fixed_monopoles / zero_fixed_monopole_contributions).
    bool fix_monopoles = false, mask_to_local_dipoles_only = false, fixed_monopole_formal = true;
    std::vector<double> formal_charges;
    // Field features (mace-tools order [l0 sigma_1..S, l1 sigma_1 (y,z,x), .., l1 sigma_S]).
    std::vector<double> widths, norms, fermi_direction;
    std::vector<double> external_field_matrix, internal_field_matrix, self_interaction_matrix;  // [F][4]
    std::vector<double> density_sigmas, density_a, feature_sigmas, feature_a;                   // a: [S][2]
    double fermi_level_offset = 0, kspace_cutoff = 0, field_constant = 0;
    bool include_self_interaction = true, coulomb_include_self_interaction = true;
    // Unrolled-loop defaults recorded by the exporter.
    int num_scf_steps = 200;
    double mixing = 0.1, scf_tolerance = 1e-7;
    bool constant_charge = true;
    std::string scf_defaults_source;
};

struct FixedPointCudaParameters {
    LSCCudaParameters arrays;  // shared backbone arrays plus the "fp." arrays below
    FixedPointParameters model;
};

// Device arrays added to the backbone arrays (float64 unless noted; "w64"/"w32": float64 and float32 copies of a
// per-l C x C matrix, y = x W per row of the [l][node][m][channel] layout):
//   fp.source.w [2 layers][2 l][C], fp.source.scale [2][species], fp.formal [species]
//   fp.mixer_0, fp.mixer_1, fp.node: w64/w32 per l (layer mixer and the embedding's node linear map)
//   fp.select [species][2 l][C] (element select, 4C -> [q, p_y, p_z, p_x])
//   fp.Wz [species][F][4C] (potential embedding v -> m, per-node layout [l0 C][l1 m0 C, m1 C, m2 C])
//   fp.R: w64/w32 per l, the transposed output modulation M_l^T (R = (x . S) M^T)
//   affine: fp.dot (w64/w32 per l, D_l), fp.P [species][F][4C] = (W_z e_j)[l, m] D_l
//   non-linear: fp.skipA (l0: W_000, l1: W_101), fp.skipB (l0: W_011, l1: W_110) w64/w32, fp.output_scale
//   [species], fp.mlp.<k> [in][out] (1/sqrt(fan_in) and variances folded in)
FixedPointCudaParameters prepare_fixed_point_cuda_parameters(const std::string& filename, const std::string& precision);
// The field-feature mesh parameters of a model (FixedPointCudaMesh).
FixedPointMeshParameters fixed_point_mesh_parameters(const FixedPointParameters& parameters);
