#pragma once
// GPU particle-mesh field-feature operator G of the FixedPoint (self-consistent field) MACE models (mace-tools
// FixedPointCore by Chuck Witt, Niamh O'Neill and William J Baldwin; graph_longrange GTO features). float64.
//
// G maps the per-atom density coefficients rho [N][4] (q, p_y, p_z, p_x; Gaussian width sigma_d) to the per-atom
// features [N][F] in the mace-tools order [l0 sigma_1..sigma_S, l1 sigma_1 (y,z,x), .., l1 sigma_S (y,z,x)]
// (before the feature norms; F = 4 S):
//   rho_hat(k) = sum_j exp(-i k.r_j) [a0_d Y00 q_j - i k.(a1_d Y1 p_j)]
//   phi_s(r)   = sum_{k active} FC/V exp(-(sigma_d^2 + sigma_s^2) k^2 / 2) / k^2 rho_hat(k) exp(i k.r)
//   l0 feature (width s) = a0_s Y00 phi_s(r_i), l1 feature = a1_s Y1 grad phi_s(r_i)
// with the same k set as graph_longrange (0 < |k| <= kspace_cutoff), plus, for pbc T T F, the slab correction
// (graph_longrange slabs.py: E_z = FC P_z / V, node vector [E_z z_i, 0, 0, E_z] through the internal-field matrix),
// and, when the model excludes the self-interaction, minus the on-site term.
// The k sum is done on a B-spline mesh: one real forward FFT of the spread density, S inverse FFTs (one per feature
// width; the l1 features are the gradient of the B-spline interpolant, so they need no transforms of their own).
// apply_transpose costs S forward and one inverse FFT; position_vjp reuses both.
//
// Adapted from LSCCudaMesh (mace_lsc_cuda_mesh.cpp; B-splines, spreading, cuFFT and gathering adapted in turn from
// pair_symmetrix_mace_polar_cuda_kokkos.cpp, wcwitt/symmetrix commit b907f04026f2dda4c43d66511a7c37db8a82a7d4,
// LAMMPS, GPL; see pair_symmetrix/LICENSE). LSCCudaMesh itself is not modified.
#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include <bit>
// NaN / finite tests on the bit pattern: the Release build compiles host code with -ffast-math, under which
// std::isnan / std::isfinite may be folded to constants (and NaN sentinels then go unseen).
inline bool fp_is_nan(double x)
{
    const auto bits = std::bit_cast<unsigned long long>(x);
    return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL and (bits & 0x000fffffffffffffULL) != 0;
}
inline bool fp_is_finite(double x)
{
    return (std::bit_cast<unsigned long long>(x) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

struct CUstream_st;

struct FixedPointMeshParameters {
    double field_constant = 0, kspace_cutoff = 0, density_sigma = 0;
    std::array<double, 2> density_a{};                 // l0, l1 amplitudes of the density basis
    std::vector<double> feature_sigmas;                // [S]
    std::vector<double> feature_a;                     // [S][2]
    bool include_self_interaction = true;
    std::vector<double> self_interaction_matrix;       // [F][4], density layout (q, p_y, p_z, p_x)
    std::vector<double> internal_field_matrix;         // [F][4], node vector permuted by node_vector_order
    std::array<int, 4> node_vector_order{0, 3, 1, 2};
};

bool fixed_point_cuda_mesh_compiled();

class FixedPointCudaMesh {
public:
    FixedPointCudaMesh(const FixedPointMeshParameters& parameters, double spacing, int order);
    ~FixedPointCudaMesh();
    FixedPointCudaMesh(const FixedPointCudaMesh&) = delete;
    FixedPointCudaMesh& operator=(const FixedPointCudaMesh&) = delete;
    const double spacing;
    const int order;
    int num_widths() const { return S; }
    int num_features() const { return 4 * S; }
    std::array<int, 3> grid_shape{};
    std::string device_name;

    // Device entry points. positions: device [N][3] (Cartesian, as given: the slab correction uses z as given);
    // version must change whenever the positions behind the pointer change (B-spline weights are cached per
    // pointer, N, version and cell). pbc must be T T T or T T F.
    void set_geometry(const double* positions, int num_nodes, const std::array<double, 9>& cell,
                      const std::array<bool, 3>& pbc, unsigned long long version, CUstream_st* stream);
    // single: float32 grids, B-spline weights and FFTs (float64 input / output), for the inner Krylov products.
    void apply(const double* rho, double* features, CUstream_st* stream, bool single = false);  // [N][4] -> [N][F]
    void apply_transpose(const double* w, double* rho_adjoint, CUstream_st* stream, bool single = false);  // [N][F] -> [N][4]
    // forces[N][3] += d<w, G(R) rho>/dR (accumulate = true) or = (accumulate = false).
    void position_vjp(const double* rho, const double* w, double* gradient, bool accumulate, CUstream_st* stream);

    // Host diagnostics (tests): upload, run on an internal stream, download.
    std::vector<double> apply_host(std::span<const double> positions, std::span<const double> rho,
                                   const std::array<double, 9>& cell, const std::array<bool, 3>& pbc);
    std::vector<double> apply_transpose_host(std::span<const double> positions, std::span<const double> w,
                                             const std::array<double, 9>& cell, const std::array<bool, 3>& pbc);
    std::vector<double> position_vjp_host(std::span<const double> positions, std::span<const double> rho,
                                          std::span<const double> w, const std::array<double, 9>& cell,
                                          const std::array<bool, 3>& pbc);
    // ms per call of apply / apply_transpose / position_vjp at fixed geometry (device timing, warm caches).
    std::array<double, 3> time_host(std::span<const double> positions, const std::array<double, 9>& cell,
                                    const std::array<bool, 3>& pbc, int repeats);

    struct Workspace;

private:
    std::unique_ptr<Workspace> workspace;
    FixedPointMeshParameters parameters;
    int S = 0;
};
