#include "mace_vq_cuda.hpp"
#include <stdexcept>

// CPU-only builds: MACEVQCuda exists (bindings and host packing stay usable) but cannot be constructed.
struct MACEVQCuda::DeviceData {};
namespace {
[[noreturn]] void not_built() { throw std::runtime_error("MACEVQCuda: CUDA support is not built"); }
}
MACEVQCuda::MACEVQCuda(const std::string&, const std::string& selected_precision)
{
    if (selected_precision != "float32" and selected_precision != "float32-mixed")
        throw std::invalid_argument("MACEVQCuda: precision must be float32 or float32-mixed");
    throw std::runtime_error("MACEVQCuda: CUDA support is not built; use the separate CUDA development environment");
}
MACEVQCuda::~MACEVQCuda() = default;
double MACEVQCuda::compute_local(std::span<const int>, std::span<const int>, std::span<const int>, std::span<const double>) { not_built(); }
std::map<std::string, LSCCudaArray> MACEVQCuda::download_local(bool) const { not_built(); }
void MACEVQCuda::compute_charges(std::span<const int>, std::span<const int>, std::span<const int>, std::span<const double>,
                                 std::span<const double>) { not_built(); }
std::vector<double> MACEVQCuda::coulomb_apply(std::span<const double>, const std::array<double, 9>&,
                                              const std::array<bool, 3>&, const std::string&) { not_built(); }
void MACEVQCuda::set_vq_inputs(std::span<const int>, double) { not_built(); }
void MACEVQCuda::reset_vq_warm_start() { not_built(); }
void MACEVQCuda::set_vq_warm_start(std::span<const double>, std::span<const int>) { not_built(); }
void MACEVQCuda::compute_energy(std::span<const int>, std::span<const int>, std::span<const int>, std::span<const double>,
                                std::span<const double>, const std::array<double, 9>&, const std::array<bool, 3>&,
                                const std::string&, const std::array<double, 3>&) { not_built(); }
void MACEVQCuda::compute_energy_forces(std::span<const int>, std::span<const int>, std::span<const int>,
                                       std::span<const double>, std::span<const double>, const std::array<double, 9>&,
                                       const std::array<bool, 3>&, const std::string&, const std::array<double, 3>&,
                                       bool) { not_built(); }
std::vector<double> MACEVQCuda::node_energies() { not_built(); }
void MACEVQCuda::compute_energy_forces_device_graph(std::span<const int>, const int*, int, const int*, const int*,
                                                    const double*, std::span<const double>,
                                                    const std::array<double, 9>&, const std::array<bool, 3>&,
                                                    const std::string&, const std::array<double, 3>&, bool) { not_built(); }
const double* MACEVQCuda::forces_device() const { not_built(); }
void MACEVQCuda::set_electrostatics_hook(LSCCudaElectrostaticsHook) { not_built(); }
void MACEVQCuda::set_electrostatics_host_hook(LSCElectrostaticsHook) { not_built(); }
void MACEVQCuda::set_mesh_electrostatics(double, int) { not_built(); }
bool MACEVQCuda::has_electrostatics_hook() const { return false; }
LSCElectrostaticsContext MACEVQCuda::electrostatics_context(const std::array<double, 9>&, const std::array<bool, 3>&,
                                                            const std::string&) const { not_built(); }
size_t MACEVQCuda::sgemm_calls() const { return 0; }
size_t MACEVQCuda::tensor_core_gemm_calls() const { return 0; }
size_t MACEVQCuda::workspace_bytes() const { return 0; }
std::map<std::string, LSCCudaArray> MACEVQCuda::parameter_metadata() const { return {}; }
LSCCudaArray MACEVQCuda::download_parameter(const std::string&) const { not_built(); }
