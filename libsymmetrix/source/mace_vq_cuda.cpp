#include "mace_vq_cuda.hpp"
#include "mace_lsc_cuda_mesh.hpp"
#include "mace_vq_solver.hpp"

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "mace_lsc_cuda_sources.cuh"
#include "mace_lsc_cuda_electrostatics.cuh"
#include "mace_lsc_cuda_gemm.cuh"
#include "mace_lsc_cuda_reverse.cuh"
#include "mace_lsc_cuda_compact.cuh"
#include "mace_cuda_backbone.cuh"
#include <algorithm>
#include <cmath>
#include <limits>

namespace {

// The shared backbone code reports "MACELSCCuda: ..." and the CPU validator "MACEVQ: ...".
std::string vq_message(const std::string& message)
{
    for (const std::string prefix : {"MACELSCCuda: ", "MACEVQ: "})
        if (message.starts_with(prefix)) return "MACEVQCuda: " + message.substr(prefix.size());
    return message;
}

template <class F>
auto vq_cuda_errors(F&& f)
{
    try {
        return f();
    } catch (const std::invalid_argument& error) {
        // Rethrow unchanged (keeping the dynamic type, e.g. a Python hook's exception) unless the prefix changes.
        if (vq_message(error.what()) == error.what()) throw;
        throw std::invalid_argument(vq_message(error.what()));
    } catch (const std::runtime_error& error) {
        if (vq_message(error.what()) == error.what()) throw;
        throw std::runtime_error(vq_message(error.what()));
    }
}

bool finite_value(double x) { return std::isfinite(x); }

} // namespace

namespace vq_cuda {
namespace {

__device__ inline double softplus(double x) { return x > 20.0 ? x : log1p(exp(x)); }
__device__ inline double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

// p0 = [formal charge, 0, 0, 0] per atom.
__global__ void formal_density(int N, const int* types, const double* formal, double* p0)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    p0[size_t(i) * 4] = formal[types[i]];
    for (int r = 1; r < 4; ++r) p0[size_t(i) * 4 + r] = 0.0;
}

// Hardness head and drive per atom, float64 (as MACEVQ's VQHeads::forward). Inputs from the linear maps on H2:
// s (N x hidden, scalars with bias), w_in (N x 3, w_readout), chi_in ([N] l = 0 then [N x 3] l = 1, chi_readout).
// Outputs: a, b (with the |w|^2/a shift), w (N x 3), raw (N x 2), z1 (N x mid), F (N x 16), chi (N x 4).
__global__ void head_nodes(int N, const int* types, const int* onehot, int order, bool drive, double eps, int width,
    int mid, const float* s, const float* w_in, const float* chi_in, const double* w1, const double* b1,
    const double* w2, const double* b2, double* a_out, double* b_out, double* w_out, double* raw, double* z1,
    double* F, double* chi)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double* z = z1 + size_t(i) * mid;
    for (int o = 0; o < mid; ++o) z[o] = b1[o];
    for (int k = 0; k < width; ++k) {
        const double sk = s[size_t(i) * width + k];
        for (int o = 0; o < mid; ++o) z[o] += sk * w1[size_t(k) * mid + o];
    }
    const double* onehot_row = w1 + size_t(width + onehot[types[i]]) * mid;
    for (int o = 0; o < mid; ++o) z[o] += onehot_row[o];
    for (int c = 0; c < 2; ++c) {
        double r = b2[c];
        for (int o = 0; o < mid; ++o) r += z[o] * sigmoid(z[o]) * w2[size_t(o) * 2 + c];
        raw[size_t(i) * 2 + c] = r;
    }
    const double a = softplus(raw[size_t(i) * 2]) + eps;
    double b = softplus(raw[size_t(i) * 2 + 1]) + eps;
    double w[3] = {0.0, 0.0, 0.0};
    if (order == 1) {
        for (int d = 0; d < 3; ++d) w[d] = w_in[size_t(i) * 3 + d];
        b += (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) / a;
    }
    a_out[i] = a;
    b_out[i] = b;
    double* f = F + size_t(i) * 16;
    for (int k = 0; k < 16; ++k) f[k] = 0.0;
    f[0] = a;
    for (int d = 0; d < 3; ++d) {
        w_out[size_t(i) * 3 + d] = w[d];
        f[1 + d] = f[4 * (1 + d)] = w[d];
        f[5 * (1 + d)] = b;
    }
    double* x = chi + size_t(i) * 4;
    x[0] = drive ? double(chi_in[i]) : 0.0;
    for (int m = 0; m < 3; ++m) x[1 + m] = drive ? double(chi_in[size_t(N) + size_t(i) * 3 + m]) : 0.0;
}

// Adjoint of sum_i G_i, G_i = 1/2 dp_i F_i dp_i + chi_i . dp_i, at fixed dp (as VQHeads::reverse): gs (N x hidden)
// for vq.scalars, gw (N x 3) for vq.w_readout and gchi (chi_readout layout) for vq.chi_readout.
__global__ void head_reverse(int N, int order, bool drive, int width, int mid, const double* dp, const double* a,
    const double* w, const double* raw, const double* z1, const double* w1, const double* w2, float* gs, float* gw,
    float* gchi)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double* p = dp + size_t(i) * 4;
    const double dq = p[0];
    const double* wi = w + size_t(i) * 3;
    const double gb = 0.5 * (p[1] * p[1] + p[2] * p[2] + p[3] * p[3]);
    double ga = 0.5 * dq * dq;
    if (order == 1) {
        ga -= gb * (wi[0] * wi[0] + wi[1] * wi[1] + wi[2] * wi[2]) / (a[i] * a[i]);
        for (int d = 0; d < 3; ++d) gw[size_t(i) * 3 + d] = float(dq * p[1 + d] + gb * 2.0 * wi[d] / a[i]);
    }
    const double r0 = raw[size_t(i) * 2], r1 = raw[size_t(i) * 2 + 1];
    const double graw0 = ga * (r0 > 20.0 ? 1.0 : sigmoid(r0)), graw1 = gb * (r1 > 20.0 ? 1.0 : sigmoid(r1));
    const double* z = z1 + size_t(i) * mid;
    auto gz = [&](int o) {
        const double sz = sigmoid(z[o]);
        return (graw0 * w2[size_t(o) * 2] + graw1 * w2[size_t(o) * 2 + 1]) * sz * (1.0 + z[o] * (1.0 - sz));
    };
    constexpr int cached = 64;
    if (mid <= cached) {
        double g[cached];
        for (int o = 0; o < mid; ++o) g[o] = gz(o);
        for (int k = 0; k < width; ++k) {
            double sum = 0.0;
            for (int o = 0; o < mid; ++o) sum += g[o] * w1[size_t(k) * mid + o];
            gs[size_t(i) * width + k] = float(sum);
        }
    } else {
        for (int k = 0; k < width; ++k) {
            double sum = 0.0;
            for (int o = 0; o < mid; ++o) sum += gz(o) * w1[size_t(k) * mid + o];
            gs[size_t(i) * width + k] = float(sum);
        }
    }
    if (drive) {
        gchi[i] = float(p[0]);
        for (int m = 0; m < 3; ++m) gchi[size_t(N) + size_t(i) * 3 + m] = float(p[1 + m]);
    }
}

// Field term with the full charges: dE/dr_i += q_i E (E = external + slab field).
__global__ void field_positions(int N, const double* rho, double fx, double fy, double fz, double* position_adj)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double field[3] = {fx, fy, fz}, q = rho[size_t(i) * 4];
    for (int d = 0; d < 3; ++d) position_adj[size_t(i) * 3 + d] += q * field[d];
}

// lsc_cuda::reverse_force_nodes with the per-atom charge q_i = rho_i[0] instead of the species formal charge.
__global__ void force_nodes(int N, const double* rho, const double* positions, const int* incoming_starts,
    const int* incoming_edges, const int* outgoing_starts, const int* outgoing_edges, const double* position_adj,
    const double* edge_adj, bool real, double fx, double fy, double fz, size_t stride, double* terms, double* forces,
    int* error)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double field[3] = {fx, fy, fz}, q = rho[size_t(i) * 4];
    for (int d = 0; d < 3; ++d) {
        double f = -position_adj[size_t(i) * 3 + d];
        for (int j = incoming_starts[i]; j < incoming_starts[i + 1]; ++j) f -= edge_adj[size_t(incoming_edges[j]) * 3 + d];
        for (int j = outgoing_starts[i]; j < outgoing_starts[i + 1]; ++j) f += edge_adj[size_t(outgoing_edges[j]) * 3 + d];
        forces[size_t(i) * 3 + d] = f;
        if (not isfinite(f)) atomicOr(error, 1);
        const double gradient = real ? position_adj[size_t(i) * 3 + d] : q * field[d];
        for (int a = 0; a < 3; ++a) terms[size_t(3 * a + d) * stride + i] = positions[size_t(i) * 3 + a] * gradient;
    }
}

// Per-atom energy partition (as MACEVQ::node_energies); field = external + half the slab field.
__global__ void node_energies(int N, const double* positions, const double* local, const double* rho, const double* dp,
    const double* gradient, const double* F, const double* chi, double fx, double fy, double fz, double* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double field[3] = {fx, fy, fz};
    constexpr int cartesian[3] = {3, 1, 2};
    const double* p = rho + size_t(i) * 4;
    const double* q = dp + size_t(i) * 4;
    const double* f = F + size_t(i) * 16;
    double value = local[i];
    for (int r = 0; r < 4; ++r) {
        value += 0.5 * p[r] * gradient[size_t(i) * 4 + r];
        double fv = 0.0;
        for (int c = 0; c < 4; ++c) fv += f[4 * r + c] * q[c];
        value += 0.5 * q[r] * fv + chi[size_t(i) * 4 + r] * q[r];
    }
    for (int d = 0; d < 3; ++d) value += field[d] * (p[0] * positions[size_t(i) * 3 + d] + p[cartesian[d]]);
    out[i] = value;
}

// Solver operator, on the device: kv = keep * v (before the Coulomb operator).
__global__ void mask_vector(size_t m, const double* keep, const double* v, double* kv)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < m) kv[k] = keep[k] * v[k];
}

// out = keep * (J kv + F_i kv_i) per atom (F_i: 4x4 hardness, row-major).
__global__ void hardness_apply(int N, const double* keep, const double* F, const double* kv, const double* Jv, double* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double* f = F + size_t(i) * 16;
    const double* x = kv + size_t(i) * 4;
    for (int r = 0; r < 4; ++r) {
        double fv = 0.0;
        for (int c = 0; c < 4; ++c) fv += f[4 * r + c] * x[c];
        out[4 * size_t(i) + r] = keep[4 * size_t(i) + r] * (Jv[4 * size_t(i) + r] + fv);
    }
}

} // namespace
} // namespace vq_cuda

struct MACEVQCuda::DeviceData : CudaBackbone {
    int hidden = 0, mid = 0;
    std::vector<int> types;          // species of the last graph
    std::vector<double> positions;   // positions of the charge stage
    std::shared_ptr<LSCCudaMesh> mesh;
    // Electrostatics resolved for the last cell (prepare_electrostatics).
    std::string mode;
    bool slab = false, hooked = false;
    double volume = 0;
    int k_count = 0;
    LSCElectrostaticsContext context;
    // Last energy evaluation.
    std::array<double, 3> external_field{}, total_field{};
    std::vector<double> warm_dp;
    std::vector<int> warm_types;
};

MACEVQCuda::MACEVQCuda(const std::string& filename, const std::string& selected_precision)
{
    auto parameters = vq_cuda_errors([&] { return prepare_vq_cuda_parameters(filename, selected_precision); });
    if (not lsc_cuda_available()) throw std::runtime_error("MACEVQCuda: no usable CUDA device; run inside a GPU allocation");
    device = std::make_unique<DeviceData>();
    vq_cuda_errors([&] {
        cuda_backbone_setup(*this, *device, parameters);
        const auto& settings = std::get<std::vector<double>>(parameters.arrays.at("vq.settings").values);
        hardness_max_l = int(settings.at(0));
        linear_drive = settings.at(1) != 0.0;
        hardness_eps = settings.at(2);
        fermi_level_offset = settings.at(3);
        fix_monopoles = settings.at(4) != 0.0;
        device->hidden = int(settings.at(5));
        device->mid = int(settings.at(6));
        formal_charges = std::get<std::vector<double>>(parameters.arrays.at("vq.formal_charges").values);
        const std::array<std::string, 4> modes = {"auto", "realspace", "pbc", "mixed_periodic"};
        default_pbc_handling = modes.at(std::get<std::vector<std::int32_t>>(parameters.arrays.at("vq.default_pbc_handling").values).at(0));
        return 0;
    });
}

MACEVQCuda::~MACEVQCuda() = default;

std::map<std::string, LSCCudaArray> MACEVQCuda::parameter_metadata() const { return device->metadata; }

LSCCudaArray MACEVQCuda::download_parameter(const std::string& name) const
{
    const auto it = device->metadata.find(name);
    if (it == device->metadata.end()) throw std::out_of_range("MACEVQCuda: unknown parameter " + name);
    device->active();
    auto out = host_array(it->second);
    if (out.bytes() > 0)
        check(cudaMemcpyAsync(out.data(), device->allocations.at(name).pointer, out.bytes(), cudaMemcpyDeviceToHost,
                              device->stream), "read back model parameter");
    check(cudaStreamSynchronize(device->stream), "complete parameter read-back");
    return out;
}

size_t MACEVQCuda::workspace_bytes() const
{
    size_t total = 0;
    for (const auto& [name, a] : device->workspace) total += a.capacity;
    return total;
}
size_t MACEVQCuda::sgemm_calls() const { return device->sgemm_count; }
size_t MACEVQCuda::tensor_core_gemm_calls() const { return device->tensor_core_gemm_count; }

void MACEVQCuda::clear_force_results()
{
    has_force_results = has_stress_results = false;
    forces.clear();
    strain_derivative = {};
    virial = {};
    stress = {};
}

void MACEVQCuda::clear_energy_results()
{
    clear_force_results();
    has_energy_results = false;
    energy = electrostatic_energy = slab_energy = field_energy = hardness_energy = 0.0;
    density_coefficients.clear();
    delta_density.clear();
    partial_charges.clear();
    partial_dipoles.clear();
    dipole = {};
    vq_mu = fermi_level = cg_residual = 0.0;
    cg_iterations = 0;
}

void MACEVQCuda::clear_charge_results()
{
    clear_energy_results();
    has_charge_results = false;
    formal_density.clear();
    hardness.clear();
    drive.clear();
}

void MACEVQCuda::set_vq_inputs(std::span<const int> mask, double charge)
{
    for (int value : mask)
        if (value != 0 and value != 1) throw std::invalid_argument("MACEVQCuda: fixed_charge_mask: expected 0 or 1 per atom");
    if (not finite_value(charge)) throw std::invalid_argument("MACEVQCuda: total_charge: expected a finite number");
    fixed_charge_mask.assign(mask.begin(), mask.end());
    total_charge = charge;
}

void MACEVQCuda::reset_vq_warm_start()
{
    device->warm_dp.clear();
    device->warm_types.clear();
}

void MACEVQCuda::set_vq_warm_start(std::span<const double> dp, std::span<const int> types)
{
    if (dp.size() != 4 * types.size())
        throw std::invalid_argument("MACEVQCuda: set_vq_warm_start: expected 4 coefficients per atom");
    for (double value : dp)
        if (not finite_value(value)) throw std::invalid_argument("MACEVQCuda: set_vq_warm_start: expected finite values");
    device->warm_dp.assign(dp.begin(), dp.end());
    device->warm_types.assign(types.begin(), types.end());
}

void MACEVQCuda::geometry(std::span<const int> types, std::span<const int> senders, std::span<const int> receivers,
                          std::span<const double> vectors)
{
    auto& d = *device;
    d.active();
    d.compact_first_active = false;
    compact_first_forward_calls = compact_first_reverse_calls = 0;
    d.local_stage = 0;
    d.sender_nodes = types.size();
    clear_charge_results();
    has_geometry = false;
    has_local_results = false;
    local_energy = 0;
    d.local_metadata.clear();
    d.local_layouts.clear();
    d.sgemm_count = d.tensor_core_gemm_count = 0;
    batched_reverse_calls = 0;
    d.geometry_metadata.clear();
    d.spline_metadata.clear();
    num_nodes = num_edges = 0;
    cuda_backbone_geometry(*this, d, types, senders, receivers, vectors, int(types.size()), false);
    d.types.assign(types.begin(), types.end());
}

double MACEVQCuda::compute_local(std::span<const int> types, std::span<const int> senders,
                                 std::span<const int> receivers, std::span<const double> vectors)
{
    return vq_cuda_errors([&] {
        geometry(types, senders, receivers, vectors);
        auto& d = *device;
        cuda_backbone_first_layer(*this, d);
        d.local_stage = 1;
        if (num_nodes) cuda_backbone_layer(*this, d, 1);
        d.local_stage = 2;
        return cuda_backbone_readouts(*this, d);
    });
}

std::map<std::string, LSCCudaArray> MACEVQCuda::download_local(bool diagnostics) const
{
    return vq_cuda_errors([&] { return cuda_backbone_download_local(*this, *device, diagnostics); });
}

void MACEVQCuda::heads()
{
    auto& d = *device;
    const int N = num_nodes, width = d.hidden, mid = d.mid;
    const size_t nn = N;
    const auto stream = d.stream;
    const bool mixed = float32_mixed and tensor_cores;
    auto s = d.buffer<float>("vq_scalars", nn * width);
    auto w_in = d.buffer<float>("vq_w_input", nn * 3);
    auto chi_in = d.buffer<float>("vq_chi_input", nn * 4);
    auto a = d.buffer<double>("vq_a", nn), b = d.buffer<double>("vq_b", nn), w = d.buffer<double>("vq_w", nn * 3);
    auto raw = d.buffer<double>("vq_raw", nn * 2), z1 = d.buffer<double>("vq_z1", nn * mid);
    auto F = d.buffer<double>("vq_hardness", nn * 16), chi = d.buffer<double>("vq_drive", nn * 4);
    if (N == 0) return;
    const auto H2 = d.working<float>("H2");
    d.linear("vq.scalars", N, H2, s, mixed);
    if (hardness_max_l == 1) d.linear("vq.w_readout", N, H2, w_in, mixed);
    if (linear_drive) d.linear("vq.chi_readout", N, H2, chi_in, mixed);
    vq_cuda::head_nodes<<<(nn + 127) / 128, 128, 0, stream>>>(N, d.working<int>("node_types"),
        d.parameter<int>("vq.onehot_index"), hardness_max_l, linear_drive, hardness_eps, width, mid, s, w_in, chi_in,
        d.parameter<double>("vq.mlp.weights_1"), d.parameter<double>("vq.mlp.bias_1"),
        d.parameter<double>("vq.mlp.weights_2"), d.parameter<double>("vq.mlp.bias_2"), a, b, w, raw, z1, F, chi);
    check(cudaGetLastError(), "launch VQ hardness and drive heads");
}

void MACEVQCuda::compute_charges(std::span<const int> types, std::span<const int> senders,
                                 std::span<const int> receivers, std::span<const double> vectors,
                                 std::span<const double> positions)
{
    vq_cuda_errors([&] {
        if (positions.size() != 3 * types.size())
            throw std::invalid_argument("MACEVQCuda: positions: expected one xyz position per atom");
        for (double value : positions)
            if (not finite_value(value)) throw std::invalid_argument("MACEVQCuda: positions: expected finite coordinates");
        compute_local(types, senders, receivers, vectors);
        auto& d = *device;
        const int N = num_nodes;
        const size_t nn = N;
        const auto stream = d.stream;
        auto x = d.buffer<double>("positions", nn * 3);
        auto p0 = d.buffer<double>("vq_formal_density", nn * 4);
        auto formal = d.parameter<double>("vq.formal_charges");
        if (N) {
            check(cudaMemcpyAsync(x, positions.data(), positions.size_bytes(), cudaMemcpyHostToDevice, stream),
                  "upload positions");
            vq_cuda::formal_density<<<(nn + 255) / 256, 256, 0, stream>>>(N, d.working<int>("node_types"), formal, p0);
            check(cudaGetLastError(), "launch formal density");
        }
        heads();
        formal_density.resize(nn * 4);
        hardness.resize(nn * 16);
        drive.resize(nn * 4);
        if (N) {
            check(cudaMemcpyAsync(formal_density.data(), p0, nn * 4 * sizeof(double), cudaMemcpyDeviceToHost, stream), "read p0");
            check(cudaMemcpyAsync(hardness.data(), d.working<double>("vq_hardness"), nn * 16 * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream), "read hardness");
            check(cudaMemcpyAsync(drive.data(), d.working<double>("vq_drive"), nn * 4 * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream), "read drive");
        }
        check(cudaStreamSynchronize(stream), "complete VQ heads");
        for (double value : hardness)
            if (not finite_value(value)) throw std::invalid_argument("MACEVQCuda: hardness: nonfinite prediction");
        for (double value : drive)
            if (not finite_value(value)) throw std::invalid_argument("MACEVQCuda: drive: nonfinite prediction");
        d.positions.assign(positions.begin(), positions.end());
        has_charge_results = true;
        return 0;
    });
}

LSCElectrostaticsContext MACEVQCuda::electrostatics_context(const std::array<double, 9>& cell,
    const std::array<bool, 3>& pbc, const std::string& mode) const
{
    // As MACELSCCuda::electrostatics_context: a slab uses the 3D reciprocal sum over the full cell.
    const bool slab_cell = pbc[0] and pbc[1] and not pbc[2] and mode != "realspace";
    LSCElectrostaticsContext context{cell, slab_cell ? std::array<bool, 3>{true, true, true} : pbc,
                                     mode == "auto" ? "mixed_periodic" : mode, {}};
    auto& p = context.parameters;
    const auto& ep = device->electrostatic;
    p.field_constant = ep.field_constant;
    p.kspace_cutoff = device->electrostatic_cutoff;
    p.sigma2 = ep.sigma2;
    std::copy_n(ep.a, 2, p.a.begin());
    std::copy_n(ep.self_recip, 4, p.reciprocal_self.begin());
    std::copy_n(ep.self_real, 4, p.realspace_self.begin());
    std::copy_n(ep.displacements, 9, p.displacements.begin());
    p.sigma = ep.sigma;
    p.offset = ep.offset;
    p.epsilon = ep.epsilon;
    p.include_self = ep.include_self;
    return context;
}

void MACEVQCuda::prepare_electrostatics(const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
                                        const std::string& requested_mode)
{
    // Mode rules and checks of MACEVQ (backbone_electrostatics_context): an empty mode is the model default.
    auto& d = *device;
    for (double x : cell)
        if (not finite_value(x)) throw std::invalid_argument("MACEVQCuda: cell must be finite");
    const int periodic = std::count(pbc.begin(), pbc.end(), true);
    const bool slab_cell = pbc[0] and pbc[1] and not pbc[2];
    std::string mode = requested_mode.empty() ? default_pbc_handling : requested_mode;
    if (mode == "auto") mode = periodic == 0 ? "realspace" : "mixed_periodic";
    if (mode != "realspace" and mode != "pbc" and mode != "mixed_periodic")
        throw std::invalid_argument("MACEVQCuda: supported modes: realspace, pbc, mixed_periodic, auto");
    if (mode != "realspace" and periodic != 3 and not slab_cell)
        throw std::invalid_argument("MACEVQCuda: reciprocal energy requires three periodic directions or a slab (pbc T T F)");
    d.mode = mode;
    d.slab = mode == "mixed_periodic" and slab_cell;
    d.hooked = bool(d.electrostatics_hook);
    d.k_count = 0;
    if (d.hooked or mode == "realspace") {
        d.volume = lsc_cuda::cell_volume(cell);
        if (mode != "realspace" and (not finite_value(d.volume) or d.volume <= 0))
            throw std::invalid_argument("MACEVQCuda: reciprocal energy requires a nonsingular cell");
    } else {
        auto reciprocal = lsc_cuda::reciprocal_geometry(cell, d.electrostatic_cutoff);
        d.k_count = reciprocal.vectors.size() / 3;
        d.volume = reciprocal.volume;
        auto k = d.buffer<double>("energy_k_vectors", reciprocal.vectors.size());
        if (d.k_count)
            check(cudaMemcpyAsync(k, reciprocal.vectors.data(), reciprocal.vectors.size() * sizeof(double),
                                  cudaMemcpyHostToDevice, d.stream), "upload reciprocal vectors");
        check(cudaStreamSynchronize(d.stream), "complete reciprocal vector upload");
    }
    d.context = electrostatics_context(cell, pbc, mode);
}

void MACEVQCuda::coulomb_device(const double* v, double* out)
{
    auto& d = *device;
    const int N = num_nodes, K = d.k_count;
    const size_t nn = N;
    const auto stream = d.stream;
    if (N == 0) return;
    const auto positions = d.working<double>("positions");
    auto energy = d.buffer<double>("vq_operator_energy", 1);
    auto dx = d.buffer<double>("vq_operator_position_gradient", nn * 3);
    check(cudaMemsetAsync(out, 0, nn * 4 * sizeof(double), stream), "clear operator output");
    if (d.mesh) {
        check(cudaMemsetAsync(energy, 0, sizeof(double), stream), "clear operator energy");
        d.mesh->evaluate_energy({nn, positions, v, d.context, stream}, energy, out);
    } else if (d.hooked) {
        auto ds = d.buffer<double>("vq_operator_strain", 9);
        check(cudaMemsetAsync(energy, 0, sizeof(double), stream), "clear operator energy");
        check(cudaMemsetAsync(dx, 0, nn * 3 * sizeof(double), stream), "clear operator position gradient");
        check(cudaMemsetAsync(ds, 0, 9 * sizeof(double), stream), "clear operator strain");
        d.electrostatics_hook({nn, positions, v, d.context, stream}, {energy, out, dx, ds});
    } else if (d.mode == "realspace") {
        lsc_cuda::electrostatic_real_reverse<<<(nn + 127) / 128, 128, 0, stream>>>(N, d.electrostatic, positions, v, out, dx);
    } else {
        auto structure = d.buffer<double2>("vq_operator_structure", K);
        auto terms = d.buffer<double>("vq_operator_terms", K);
        const auto k = d.working<double>("energy_k_vectors");
        if (K) lsc_cuda::electrostatic_reciprocal<<<K, 128, 0, stream>>>(N, d.electrostatic, d.volume, k, positions, v, structure, terms);
        lsc_cuda::electrostatic_reciprocal_reverse<<<(nn + 127) / 128, 128, 0, stream>>>(N, K, d.electrostatic, d.volume,
            k, structure, positions, v, out, dx);
    }
    check(cudaGetLastError(), "apply the Coulomb operator");
}

void MACEVQCuda::coulomb_host(const std::vector<double>& v, std::vector<double>& out)
{
    auto& d = *device;
    const size_t n = size_t(num_nodes) * 4;
    auto input = d.buffer<double>("vq_operator_input", n);
    auto output = d.buffer<double>("vq_operator_output", n);
    out.resize(n);
    if (n == 0) return;
    check(cudaMemcpyAsync(input, v.data(), n * sizeof(double), cudaMemcpyHostToDevice, d.stream), "upload operator input");
    coulomb_device(input, output);
    check(cudaMemcpyAsync(out.data(), output, n * sizeof(double), cudaMemcpyDeviceToHost, d.stream), "read operator output");
    check(cudaStreamSynchronize(d.stream), "complete operator application");
    // graph_longrange mixed_periodic slab term, (field_constant/2V) M_z^2 with M_z = sum_i (q_i z_i + d_z,i): its
    // gradient is (field_constant/V) M_z [z_i, 0, 1, 0] (as MACEVQ::coulomb_operator).
    if (d.slab) {
        const auto& x = d.positions;
        double moment = 0.0;
        for (int i = 0; i < num_nodes; ++i) moment += v[4 * i] * x[3 * i + 2] + v[4 * i + 2];
        const double k = d.electrostatic.field_constant * moment / d.volume;
        for (int i = 0; i < num_nodes; ++i) {
            out[4 * i] += k * x[3 * i + 2];
            out[4 * i + 2] += k;
        }
    }
}

std::vector<double> MACEVQCuda::coulomb_apply(std::span<const double> v, const std::array<double, 9>& cell,
    const std::array<bool, 3>& pbc, const std::string& pbc_handling)
{
    return vq_cuda_errors([&] {
        device->active();
        if (not has_charge_results)
            throw std::runtime_error("MACEVQCuda: evaluate charges before coulomb_apply (positions of the charge stage)");
        if (v.size() != size_t(num_nodes) * 4)
            throw std::invalid_argument("MACEVQCuda: coulomb_apply: expected v[N,4] for the atoms of the charge stage");
        prepare_electrostatics(cell, pbc, pbc_handling);
        std::vector<double> out;
        coulomb_host(std::vector<double>(v.begin(), v.end()), out);
        return out;
    });
}

void MACEVQCuda::compute_energy(std::span<const int> types, std::span<const int> senders,
    std::span<const int> receivers, std::span<const double> vectors, std::span<const double> positions,
    const std::array<double, 9>& cell, const std::array<bool, 3>& pbc, const std::string& pbc_handling,
    const std::array<double, 3>& external_field)
{
    vq_cuda_errors([&] {
        for (double value : external_field)
            if (not finite_value(value)) throw std::invalid_argument("MACEVQCuda: external_field: expected finite components");
        compute_charges(types, senders, receivers, vectors, positions);
        auto& d = *device;
        prepare_electrostatics(cell, pbc, pbc_handling);
        const int n = num_nodes;
        const size_t m = size_t(n) * 4;
        const bool use_mask = fix_monopoles and not fixed_charge_mask.empty();
        if (use_mask and fixed_charge_mask.size() != size_t(n))
            throw std::invalid_argument("MACEVQCuda: fixed_charge_mask: expected one entry per atom (set_vq_inputs)");

        // As MACEVQ::compute_energy. keep: 1 on free coefficients; e: 1 on free monopoles; t: charge to distribute.
        std::vector<double> keep(m, 1.0), e(m, 0.0), b(m), v_ext(m), Jp0;
        for (int i = 0; i < n; ++i) {
            if (use_mask and fixed_charge_mask[i]) keep[4 * i] = 0.0;
            e[4 * i] = keep[4 * i];
            v_ext[4 * i] = external_field[0] * positions[3 * i] + external_field[1] * positions[3 * i + 1]
                           + external_field[2] * positions[3 * i + 2];
            v_ext[4 * i + 1] = external_field[1];
            v_ext[4 * i + 2] = external_field[2];
            v_ext[4 * i + 3] = external_field[0];
        }
        double t = total_charge;
        for (int i = 0; i < n; ++i) t -= formal_density[4 * i];
        coulomb_host(formal_density, Jp0);
        for (size_t k = 0; k < m; ++k) b[k] = -keep[k] * (Jp0[k] + v_ext[k] + drive[k]);

        // Operator (J + F) on the masked vector, applied on the device: one upload of v and one download of the
        // result per CG iteration, no host loops over atoms (except the rank-one slab term). The mask is uploaded once.
        auto keep_device = d.buffer<double>("vq_solve_keep", m);
        auto v_device = d.buffer<double>("vq_solve_v", m);
        auto kv_device = d.buffer<double>("vq_solve_kv", m);
        auto jv_device = d.buffer<double>("vq_solve_jv", m);
        auto out_device = d.buffer<double>("vq_solve_result", m);
        if (m) check(cudaMemcpyAsync(keep_device, keep.data(), m * sizeof(double), cudaMemcpyHostToDevice, d.stream),
                     "upload solve mask");
        const auto F_device = d.working<double>("vq_hardness");
        auto apply = [&](const std::vector<double>& v, std::vector<double>& out) {
            out.resize(m);
            if (m == 0) return;
            check(cudaMemcpyAsync(v_device, v.data(), m * sizeof(double), cudaMemcpyHostToDevice, d.stream),
                  "upload operator input");
            vq_cuda::mask_vector<<<(m + 255) / 256, 256, 0, d.stream>>>(m, keep_device, v_device, kv_device);
            coulomb_device(kv_device, jv_device);
            vq_cuda::hardness_apply<<<(n + 127) / 128, 128, 0, d.stream>>>(n, keep_device, F_device, kv_device,
                                                                         jv_device, out_device);
            check(cudaGetLastError(), "apply the solve operator");
            check(cudaMemcpyAsync(out.data(), out_device, m * sizeof(double), cudaMemcpyDeviceToHost, d.stream),
                  "read operator output");
            check(cudaStreamSynchronize(d.stream), "complete operator application");
            if (d.slab) {
                // Slab term of J (as coulomb_host) on kv, masked: keep * (field_constant/V) M_z [z_i, 0, 1, 0].
                const auto& x = d.positions;
                double moment = 0.0;
                for (int i = 0; i < n; ++i) moment += keep[4 * i] * v[4 * i] * x[3 * i + 2] + keep[4 * i + 2] * v[4 * i + 2];
                const double k = d.electrostatic.field_constant * moment / d.volume;
                for (int i = 0; i < n; ++i) {
                    out[4 * i] += keep[4 * i] * k * x[3 * i + 2];
                    out[4 * i + 2] += keep[4 * i + 2] * k;
                }
            }
        };
        std::vector<double> dp;
        if (cg_warm_start and d.warm_dp.size() == m and d.warm_types == d.types) dp = d.warm_dp;
        else dp.assign(m, 0.0);
        const auto solve = vq_projected_cg(apply, b, e, keep, t, dp, cg_tol, cg_max_iter);
        for (double value : dp)
            if (not finite_value(value)) throw std::invalid_argument("MACEVQCuda: delta_density: nonfinite solution");
        d.warm_dp = dp;
        d.warm_types = d.types;
        cg_iterations = solve.iterations;
        cg_residual = solve.relative_residual;
        vq_mu = solve.mu;
        fermi_level = solve.mu + fermi_level_offset;

        delta_density = dp;
        density_coefficients.resize(m);
        for (size_t k = 0; k < m; ++k) density_coefficients[k] = formal_density[k] + dp[k];
        partial_charges.resize(n);
        partial_dipoles.resize(size_t(n) * 3);
        dipole = {};
        constexpr int cartesian[3] = {3, 1, 2};
        for (int i = 0; i < n; ++i) {
            partial_charges[i] = density_coefficients[4 * i];
            for (int c = 0; c < 3; ++c) {
                partial_dipoles[3 * i + c] = density_coefficients[4 * i + cartesian[c]];
                dipole[c] += partial_charges[i] * positions[3 * i + c] + partial_dipoles[3 * i + c];
            }
        }

        // Electrostatics of the final density on the device (energy and full derivatives for the reverse pass).
        const int N = n, K = d.k_count;
        const size_t nn = N;
        const auto stream = d.stream;
        auto rho = d.buffer<double>("density_coefficients", m);
        auto ddp = d.buffer<double>("vq_delta_density", m);
        auto gradient = d.buffer<double>("vq_density_gradient", m);
        auto position_gradient = d.buffer<double>("vq_position_gradient", nn * 3);
        auto strain = d.buffer<double>("vq_hook_strain", 9);
        auto total = d.buffer<double>("electrostatic_total", 1);
        check(cudaMemsetAsync(total, 0, sizeof(double), stream), "clear electrostatic energy");
        check(cudaMemsetAsync(strain, 0, 9 * sizeof(double), stream), "clear hook strain");
        if (N) {
            check(cudaMemcpyAsync(rho, density_coefficients.data(), m * sizeof(double), cudaMemcpyHostToDevice, stream), "upload density");
            check(cudaMemcpyAsync(ddp, dp.data(), m * sizeof(double), cudaMemcpyHostToDevice, stream), "upload delta density");
            check(cudaMemsetAsync(gradient, 0, m * sizeof(double), stream), "clear density gradient");
            check(cudaMemsetAsync(position_gradient, 0, nn * 3 * sizeof(double), stream), "clear position gradient");
            const auto x = d.working<double>("positions");
            if (d.hooked) {
                d.electrostatics_hook({nn, x, rho, d.context, stream}, {total, gradient, position_gradient, strain});
            } else {
                const size_t count = d.mode == "realspace" ? nn : size_t(K) + nn;
                auto terms = d.buffer<double>("electrostatic_terms", count);
                if (d.mode == "realspace") {
                    lsc_cuda::electrostatic_real<<<N, 128, 0, stream>>>(N, d.electrostatic, x, rho, terms);
                    lsc_cuda::electrostatic_real_reverse<<<(nn + 127) / 128, 128, 0, stream>>>(N, d.electrostatic, x, rho,
                        gradient, position_gradient);
                } else {
                    auto structure = d.buffer<double2>("energy_structure", K);
                    const auto k = d.working<double>("energy_k_vectors");
                    if (K) lsc_cuda::electrostatic_reciprocal<<<K, 128, 0, stream>>>(N, d.electrostatic, d.volume, k, x, rho, structure, terms);
                    lsc_cuda::electrostatic_self<<<(nn + 255) / 256, 256, 0, stream>>>(N, K, d.electrostatic, rho, terms);
                    lsc_cuda::electrostatic_reciprocal_reverse<<<(nn + 127) / 128, 128, 0, stream>>>(N, K, d.electrostatic,
                        d.volume, k, structure, x, rho, gradient, position_gradient);
                }
                check(cudaGetLastError(), "launch final electrostatics");
                if (count > size_t(std::numeric_limits<int>::max()))
                    throw std::invalid_argument("MACEVQCuda: excessive electrostatic reduction size");
                size_t bytes = 0;
                check(cub::DeviceReduce::Sum(nullptr, bytes, terms, total, int(count), stream), "size electrostatic reduction");
                auto temp = d.buffer<char>("electrostatic_reduce_temp", bytes);
                check(cub::DeviceReduce::Sum(temp, bytes, terms, total, int(count), stream), "reduce electrostatic energy");
            }
        }
        double coulomb = 0.0;
        check(cudaMemcpyAsync(&coulomb, total, sizeof(double), cudaMemcpyDeviceToHost, stream), "read electrostatic energy");
        check(cudaStreamSynchronize(stream), "complete final electrostatics");
        electrostatic_energy = coulomb;
        field_energy = external_field[0] * dipole[0] + external_field[1] * dipole[1] + external_field[2] * dipole[2];
        d.total_field = external_field;
        slab_energy = 0.0;
        if (d.slab) {
            const double slab_field = d.electrostatic.field_constant * dipole[2] / d.volume;
            slab_energy = 0.5 * slab_field * dipole[2];
            d.total_field[2] += slab_field;
        }
        hardness_energy = 0.0;
        for (int i = 0; i < n; ++i) {
            const double* f = hardness.data() + 16 * long(i);
            for (int r = 0; r < 4; ++r) {
                double fv = 0.0;
                for (int c = 0; c < 4; ++c) fv += f[4 * r + c] * dp[4 * i + c];
                hardness_energy += 0.5 * dp[4 * i + r] * fv + drive[4 * i + r] * dp[4 * i + r];
            }
        }
        energy = local_energy + electrostatic_energy + slab_energy + field_energy + hardness_energy;
        if (not finite_value(energy)) throw std::invalid_argument("MACEVQCuda: energy: nonfinite prediction");
        d.external_field = external_field;
        has_energy_results = true;
        return 0;
    });
}

void MACEVQCuda::compute_energy_forces(std::span<const int> types, std::span<const int> senders,
    std::span<const int> receivers, std::span<const double> vectors, std::span<const double> positions,
    const std::array<double, 9>& cell, const std::array<bool, 3>& pbc, const std::string& pbc_handling,
    const std::array<double, 3>& external_field, bool compute_stress)
{
    compute_energy(types, senders, receivers, vectors, positions, cell, pbc, pbc_handling, external_field);
    vq_cuda_errors([&] {
        auto& d = *device;
        if (compute_stress and (not finite_value(d.volume) or d.volume <= 0))
            throw std::invalid_argument("MACEVQCuda: stress requires a nonsingular cell");
        const int N = num_nodes, E = num_edges, C = num_channels, K = d.k_count;
        const size_t nn = N, ne = E, stride = nn + ne + K + size_t(d.hooked);
        const auto stream = d.stream;
        const bool mixed = float32_mixed and tensor_cores;
        const auto field = d.total_field;
        const auto x = d.working<double>("positions"), rho = d.working<double>("density_coefficients");
        // (a) Electrostatics at fixed p and (b) the field term with the full charges (as MACEVQ).
        auto position_adj = d.buffer<double>("position_gradient", nn * 3);
        auto edge_adj = d.buffer<double>("edge_gradient", ne * 3);
        auto device_forces = d.buffer<double>("forces", nn * 3);
        auto terms = d.buffer<double>("force_strain_terms", 9 * stride);
        auto strain = d.buffer<double>("force_strain", 9);
        auto error = d.buffer<int>("force_error", 1);
        check(cudaMemsetAsync(error, 0, sizeof(int), stream), "clear force status");
        if (stride) check(cudaMemsetAsync(terms, 0, 9 * stride * sizeof(double), stream), "clear strain terms");
        if (E) check(cudaMemsetAsync(edge_adj, 0, ne * 3 * sizeof(double), stream), "clear edge gradient");
        if (N) {
            check(cudaMemcpyAsync(position_adj, d.working<double>("vq_position_gradient"), nn * 3 * sizeof(double),
                                  cudaMemcpyDeviceToDevice, stream), "seed electrostatic position gradient");
            vq_cuda::field_positions<<<(nn + 255) / 256, 256, 0, stream>>>(N, rho, field[0], field[1], field[2], position_adj);
            check(cudaGetLastError(), "differentiate the field term");
            // (c) Readouts, heads at fixed dp, then the backbone.
            auto h0 = d.buffer<float>("H1_adjoint", nn * 4 * C), h1 = d.buffer<float>("H2_adjoint", nn * 4 * C);
            for (auto ptr : {h0, h1}) check(cudaMemsetAsync(ptr, 0, nn * 4 * C * sizeof(float), stream), "clear hidden adjoints");
            auto ones = d.buffer<float>("force_ones", nn);
            lsc_cuda::reverse_fill<<<(nn + 255) / 256, 256, 0, stream>>>(nn, 1.f, ones);
            d.readout_reverse(0, N, d.working<float>("H1"), ones, h0, mixed);
            d.readout_reverse(1, N, d.working<float>("H2"), ones, h1, mixed);
            auto gs = d.buffer<float>("vq_scalars_adjoint", nn * d.hidden);
            auto gw = d.buffer<float>("vq_w_adjoint", nn * 3), gchi = d.buffer<float>("vq_chi_adjoint", nn * 4);
            vq_cuda::head_reverse<<<(nn + 127) / 128, 128, 0, stream>>>(N, hardness_max_l, linear_drive, d.hidden, d.mid,
                d.working<double>("vq_delta_density"), d.working<double>("vq_a"), d.working<double>("vq_w"),
                d.working<double>("vq_raw"), d.working<double>("vq_z1"), d.parameter<double>("vq.mlp.weights_1"),
                d.parameter<double>("vq.mlp.weights_2"), gs, gw, gchi);
            check(cudaGetLastError(), "reverse VQ heads");
            d.linear_reverse("vq.scalars", N, gs, h1, mixed);
            if (hardness_max_l == 1) d.linear_reverse("vq.w_readout", N, gw, h1, mixed);
            if (linear_drive) d.linear_reverse("vq.chi_readout", N, gchi, h1, mixed);
            cuda_backbone_reverse_layer(*this, d, 1);
            cuda_backbone_reverse_layer(*this, d, 0);
            vq_cuda::force_nodes<<<(nn + 255) / 256, 256, 0, stream>>>(N, rho, x, d.working<int>("incoming_starts"),
                d.working<int>("incoming_edges"), d.working<int>("outgoing_starts"), d.working<int>("outgoing_edges"),
                position_adj, edge_adj, d.mode == "realspace" and not d.hooked, field[0], field[1], field[2], stride,
                terms, device_forces, error);
        }
        auto edge_forces = d.buffer<double>("edge_forces", ne * 3);
        if (E) lsc_cuda::reverse_force_edges<<<(ne + 255) / 256, 256, 0, stream>>>(N, E, d.working<double>("edge_vectors"),
            edge_adj, stride, terms, edge_forces);
        if (d.hooked)
            check(cudaMemcpy2DAsync(terms + (nn + ne), stride * sizeof(double), d.working<double>("vq_hook_strain"),
                                    sizeof(double), sizeof(double), 9, cudaMemcpyDeviceToDevice, stream),
                  "seed electrostatic hook strain");
        if (K and N) lsc_cuda::electrostatic_reciprocal_strain<<<K, 128, 0, stream>>>(N, d.electrostatic, d.volume,
            d.working<double>("energy_k_vectors"), d.working<double2>("energy_structure"), x, rho, stride, nn + ne, terms);
        check(cudaGetLastError(), "assemble forces and strain");
        if (stride) {
            if (stride > size_t(std::numeric_limits<int>::max()))
                throw std::invalid_argument("MACEVQCuda: excessive strain reduction size");
            size_t bytes = 0;
            check(cub::DeviceReduce::Sum(nullptr, bytes, terms, strain, int(stride), stream), "size strain reduction");
            auto temp = d.buffer<char>("force_reduce_temp", bytes);
            for (int c = 0; c < 9; ++c)
                check(cub::DeviceReduce::Sum(temp, bytes, terms + size_t(c) * stride, strain + c, int(stride), stream),
                      "reduce strain derivative");
        } else {
            check(cudaMemsetAsync(strain, 0, 9 * sizeof(double), stream), "clear empty strain");
        }
        std::array<double, 9> raw{};
        int status = 0;
        forces.resize(nn * 3);
        check(cudaMemcpyAsync(raw.data(), strain, 9 * sizeof(double), cudaMemcpyDeviceToHost, stream), "read strain derivative");
        check(cudaMemcpyAsync(&status, error, sizeof(int), cudaMemcpyDeviceToHost, stream), "read force status");
        if (N) check(cudaMemcpyAsync(forces.data(), device_forces, nn * 3 * sizeof(double), cudaMemcpyDeviceToHost, stream), "read forces");
        check(cudaStreamSynchronize(stream), "complete analytic GPU derivatives");
        if (status) throw std::invalid_argument("MACEVQCuda: nonfinite force prediction");
        for (double value : raw)
            if (not finite_value(value)) throw std::invalid_argument("MACEVQCuda: nonfinite strain derivative");
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) strain_derivative[3 * a + b] = 0.5 * (raw[3 * a + b] + raw[3 * b + a]);
        // The slab correction field_constant M_z^2/(2V) has an explicit 1/V: dE/dstrain_aa = -slab_energy.
        for (int a = 0; a < 3; ++a) strain_derivative[4 * a] -= slab_energy;
        constexpr int ase[6] = {0, 4, 8, 5, 2, 1}, polar[6] = {0, 4, 8, 1, 2, 5};
        for (int k = 0; k < 6; ++k) {
            virial[k] = -strain_derivative[polar[k]];
            if (compute_stress) stress[k] = strain_derivative[ase[k]] / d.volume;
        }
        has_force_results = true;
        has_stress_results = compute_stress;
        return 0;
    });
}

std::vector<double> MACEVQCuda::node_energies()
{
    return vq_cuda_errors([&] {
        auto& d = *device;
        d.active();
        if (not has_energy_results) throw std::runtime_error("MACEVQCuda: evaluate the energy before partitioning it");
        const int N = num_nodes;
        const size_t nn = N;
        auto field = d.external_field;
        field[2] += 0.5 * (d.total_field[2] - d.external_field[2]);
        auto out = d.buffer<double>("node_energy_partition", nn);
        std::vector<double> host(nn);
        if (N) {
            vq_cuda::node_energies<<<(nn + 255) / 256, 256, 0, d.stream>>>(N, d.working<double>("positions"),
                d.working<double>("local_node_energies"), d.working<double>("density_coefficients"),
                d.working<double>("vq_delta_density"), d.working<double>("vq_density_gradient"),
                d.working<double>("vq_hardness"), d.working<double>("vq_drive"), field[0], field[1], field[2], out);
            check(cudaGetLastError(), "partition node energies");
            check(cudaMemcpyAsync(host.data(), out, nn * sizeof(double), cudaMemcpyDeviceToHost, d.stream), "read node energies");
        }
        check(cudaStreamSynchronize(d.stream), "complete node energies");
        return host;
    });
}

void MACEVQCuda::set_electrostatics_hook(LSCCudaElectrostaticsHook hook)
{
    device->active();
    check(cudaStreamSynchronize(device->stream), "finish previous electrostatics backend");
    device->electrostatics_hook = std::move(hook);
    device->mesh.reset();
    clear_energy_results();
}

bool MACEVQCuda::has_electrostatics_hook() const { return bool(device->electrostatics_hook); }

void MACEVQCuda::set_mesh_electrostatics(double spacing, int order)
{
    check(cudaSetDevice(device_id), "select model device for mesh");
    auto mesh = std::make_shared<LSCCudaMesh>(spacing, order);
    set_electrostatics_hook([mesh](const LSCCudaElectrostaticsInput& input, const LSCCudaElectrostaticsOutput& output) {
        mesh->evaluate(input, output);
    });
    device->mesh = mesh;
}

void MACEVQCuda::set_electrostatics_host_hook(LSCElectrostaticsHook hook)
{
    // As MACELSCCuda::set_electrostatics_host_hook.
    if (not hook) {
        set_electrostatics_hook({});
        return;
    }
    set_electrostatics_hook([hook = std::move(hook)](const LSCCudaElectrostaticsInput& input,
                                                   const LSCCudaElectrostaticsOutput& output) {
        std::vector<double> positions(input.num_nodes * 3), density(input.num_nodes * 4);
        if (input.num_nodes) {
            check(cudaMemcpyAsync(positions.data(), input.positions, positions.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost, input.stream), "read custom-solver positions");
            check(cudaMemcpyAsync(density.data(), input.density, density.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost, input.stream), "read custom-solver density");
        }
        check(cudaStreamSynchronize(input.stream), "complete host electrostatics inputs");
        const auto result = hook({positions, density, input.context});
        validate_lsc_electrostatics_result(result, input.num_nodes);
        check(cudaMemcpyAsync(output.energy, &result.energy, sizeof(double), cudaMemcpyHostToDevice, input.stream),
              "upload custom electrostatic energy");
        if (input.num_nodes) {
            check(cudaMemcpyAsync(output.density_gradient, result.density_gradient.data(),
                                  result.density_gradient.size() * sizeof(double), cudaMemcpyHostToDevice, input.stream),
                  "upload custom density gradient");
            check(cudaMemcpyAsync(output.position_gradient, result.position_gradient.data(),
                                  result.position_gradient.size() * sizeof(double), cudaMemcpyHostToDevice, input.stream),
                  "upload custom position gradient");
        }
        check(cudaMemcpyAsync(output.strain_derivative, result.strain_derivative.data(), 9 * sizeof(double),
                              cudaMemcpyHostToDevice, input.stream), "upload custom strain derivative");
        check(cudaStreamSynchronize(input.stream), "complete host electrostatics outputs");
    });
}
