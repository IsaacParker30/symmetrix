#include "mace_fixed_point_cuda.hpp"
#include <stdexcept>

// CPU-only builds: MACEFixedPointCuda exists (bindings and host packing stay usable) but cannot be constructed.
struct MACEFixedPointCuda::DeviceData {};
namespace {
[[noreturn]] void not_built() { throw std::runtime_error("MACEFixedPointCuda: CUDA support is not built"); }
}
MACEFixedPointCuda::MACEFixedPointCuda(const std::string& filename, const std::string& selected_precision)
{
    prepare_fixed_point_cuda_parameters(filename, selected_precision);
    throw std::runtime_error("MACEFixedPointCuda: CUDA support is not built; use the separate CUDA development environment");
}
MACEFixedPointCuda::~MACEFixedPointCuda() = default;
void MACEFixedPointCuda::set_fixed_charge_mask(std::span<const int>) { not_built(); }
double MACEFixedPointCuda::compute_local(std::span<const int>, std::span<const int>, std::span<const int>,
                                         std::span<const double>) { not_built(); }
double MACEFixedPointCuda::compute_local_device_graph(std::span<const int>, const int*, int, const int*, const int*,
                                                      const double*) { not_built(); }
void MACEFixedPointCuda::compute_local_injected(std::span<const int>, std::span<const float>, std::span<const float>)
{
    not_built();
}
std::map<std::string, LSCCudaArray> MACEFixedPointCuda::download_local(bool) const { not_built(); }
std::map<std::string, LSCCudaArray> MACEFixedPointCuda::download_fixed_point_local() const { not_built(); }
void MACEFixedPointCuda::update_block(std::span<const double>, std::vector<double>&, std::vector<double>&) { not_built(); }
size_t MACEFixedPointCuda::sgemm_calls() const { not_built(); }
size_t MACEFixedPointCuda::tensor_core_gemm_calls() const { not_built(); }
size_t MACEFixedPointCuda::workspace_bytes() const { not_built(); }
std::map<std::string, LSCCudaArray> MACEFixedPointCuda::parameter_metadata() const { not_built(); }
LSCCudaArray MACEFixedPointCuda::download_parameter(const std::string&) const { not_built(); }
void MACEFixedPointCuda::set_structure(std::span<const double>, const std::array<double, 9>&, const std::array<bool, 3>&,
                                       const std::array<double, 3>&) { not_built(); }
void MACEFixedPointCuda::solve() { not_built(); }
void MACEFixedPointCuda::compute_forces() { not_built(); }
void MACEFixedPointCuda::set_warm_start(std::span<const double>, std::span<const double>) { not_built(); }
void MACEFixedPointCuda::set_initial_density(std::span<const double>) { not_built(); }
FixedPointUnrolledHistory MACEFixedPointCuda::unrolled_history() const { not_built(); }
double MACEFixedPointCuda::compute_energy_forces_device_graph(std::span<const int>, const int*, int, const int*,
                                                              const int*, const double*, std::span<const double>,
                                                              const std::array<double, 9>&, const std::array<bool, 3>&,
                                                              const std::array<double, 3>&) { not_built(); }
const double* MACEFixedPointCuda::forces_device() const { not_built(); }
double MACEFixedPointCuda::compute_energy_forces_device_graph_test(std::span<const int>, std::span<const int>,
                                                                   std::span<const int>, std::span<const double>,
                                                                   std::span<const double>,
                                                                   const std::array<double, 9>&,
                                                                   const std::array<bool, 3>&,
                                                                   const std::array<double, 3>&) { not_built(); }
double MACEFixedPointCuda::compute_energy_forces(std::span<const int>, std::span<const int>, std::span<const int>,
                                                 std::span<const double>, std::span<const double>,
                                                 const std::array<double, 9>&, const std::array<bool, 3>&,
                                                 const std::array<double, 3>&) { not_built(); }
double MACEFixedPointCuda::compute_energy(std::span<const int>, std::span<const int>, std::span<const int>,
                                          std::span<const double>, std::span<const double>, const std::array<double, 9>&,
                                          const std::array<bool, 3>&, const std::array<double, 3>&) { not_built(); }
std::vector<double> MACEFixedPointCuda::residual_host(std::span<const double>) { not_built(); }
std::vector<double> MACEFixedPointCuda::jacobian_vector_host(std::span<const double>) { not_built(); }
std::vector<double> MACEFixedPointCuda::jacobian_transpose_vector_host(std::span<const double>) { not_built(); }
std::vector<double> MACEFixedPointCuda::features_host(std::span<const double>, double) { not_built(); }
std::vector<double> MACEFixedPointCuda::electron_energies_host(std::span<const double>, std::span<const double>)
{
    not_built();
}
std::array<double, 3> MACEFixedPointCuda::electrostatics_host(std::span<const double>) { not_built(); }

// FixedPointCudaMesh: CUDA only.
bool fixed_point_cuda_mesh_compiled() { return false; }
struct FixedPointCudaMesh::Workspace {};
FixedPointCudaMesh::FixedPointCudaMesh(const FixedPointMeshParameters&, double mesh_spacing, int spline_order)
    : spacing(mesh_spacing), order(spline_order)
{
    not_built();
}
FixedPointCudaMesh::~FixedPointCudaMesh() = default;
void FixedPointCudaMesh::set_geometry(const double*, int, const std::array<double, 9>&, const std::array<bool, 3>&,
                                      unsigned long long, CUstream_st*) { not_built(); }
void FixedPointCudaMesh::apply(const double*, double*, CUstream_st*, bool) { not_built(); }
void FixedPointCudaMesh::apply_transpose(const double*, double*, CUstream_st*, bool) { not_built(); }
void FixedPointCudaMesh::position_vjp(const double*, const double*, double*, bool, CUstream_st*) { not_built(); }
std::vector<double> FixedPointCudaMesh::apply_host(std::span<const double>, std::span<const double>,
                                                   const std::array<double, 9>&, const std::array<bool, 3>&)
{
    not_built();
}
std::vector<double> FixedPointCudaMesh::apply_transpose_host(std::span<const double>, std::span<const double>,
                                                             const std::array<double, 9>&, const std::array<bool, 3>&)
{
    not_built();
}
std::vector<double> FixedPointCudaMesh::position_vjp_host(std::span<const double>, std::span<const double>,
                                                          std::span<const double>, const std::array<double, 9>&,
                                                          const std::array<bool, 3>&)
{
    not_built();
}
std::array<double, 3> FixedPointCudaMesh::time_host(std::span<const double>, const std::array<double, 9>&,
                                                    const std::array<bool, 3>&, int)
{
    not_built();
}
