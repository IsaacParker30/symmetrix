#include "mace_fixed_point_cuda.hpp"

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "mace_lsc_cuda_sources.cuh"
#include "mace_lsc_cuda_electrostatics.cuh"
#include "mace_lsc_cuda_gemm.cuh"
#include "mace_lsc_cuda_reverse.cuh"
#include "mace_lsc_cuda_compact.cuh"
#include "mace_cuda_backbone.cuh"
#include "mace_fixed_point_cuda_kernels.cuh"
#include "mace_fixed_point_cuda_mesh.hpp"
#include "mace_fixed_point_solver_device.cuh"
#include "mace_lsc_cuda_mesh.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <type_traits>

namespace {

// The shared backbone code reports "MACELSCCuda: ...".
std::string fp_message(const std::string& message)
{
    const std::string prefix = "MACELSCCuda: ";
    if (message.starts_with(prefix)) return "MACEFixedPointCuda: " + message.substr(prefix.size());
    return message;
}

template <class F>
auto fp_cuda_errors(F&& f)
{
    try {
        return f();
    } catch (const std::invalid_argument& error) {
        if (fp_message(error.what()) == error.what()) throw;
        throw std::invalid_argument(fp_message(error.what()));
    } catch (const std::runtime_error& error) {
        if (fp_message(error.what()) == error.what()) throw;
        throw std::runtime_error(fp_message(error.what()));
    }
}

// Backbone layout [l][node][m][channel] -> per node [l][m][channel].
std::vector<double> per_node_hidden(const std::vector<double>& raw, int N, int C)
{
    std::vector<double> out(raw.size());
    for (int n = 0; n < N; ++n) {
        std::copy_n(raw.data() + size_t(n) * C, C, out.data() + size_t(n) * 4 * C);
        std::copy_n(raw.data() + size_t(N) * C + size_t(n) * 3 * C, 3 * C, out.data() + size_t(n) * 4 * C + C);
    }
    return out;
}

LSCCudaArray float64_array(std::vector<double> values, std::vector<size_t> shape)
{
    LSCCudaArray out;
    out.dtype = "float64";
    out.shape = std::move(shape);
    out.values = std::move(values);
    return out;
}

} // namespace

struct MACEFixedPointCuda::DeviceData : CudaBackbone {
    std::vector<int> types;
    struct {
        bool active = false;
        const int *types = nullptr, *senders = nullptr, *receivers = nullptr;
        const double* vectors = nullptr;
        int edges = 0;
    } device_graph;
    fp_cuda::MLPDevice mlp;
    fp_cuda::ElectronMLP electron_mlp;
    bool local_double = true;  // storage type of x, Lx (head_precision of the last local part)
    bool all_fixed = false;    // every atom masked (fixed_charge_mask of the last local part)
    // Solver state (stage 5).
    std::unique_ptr<FixedPointCudaMesh> feature_mesh;
    std::shared_ptr<LSCCudaMesh> coulomb_mesh;
    double built_spacing = 0;
    int built_order = 0;
    unsigned long long geometry_version = 0;
    bool has_structure = false, linearised = false;
    std::vector<double> positions;
    std::array<double, 9> cell{};
    std::array<bool, 3> pbc{};
    std::array<double, 3> field{};
    LSCElectrostaticsContext coulomb_context;
    double volume = 0;
    bool slab = false;
    std::string solve_ensemble;  // ensemble of the linearisation / warm start
    size_t warm_unknowns = 0;
    bool warm_valid = false;
    bool at_solution = false;     // v, U, A in fp_v, fp_U, fp_A_lin belong to the solution fp_y
    // Stage 13: inside compute_energy_forces the energy pass runs the electron readout reverse (it recomputes the
    // forward anyway) and keeps its adjoints in fp_f_rho_le / fp_f_v_le / fp_f_H2_le for the force pass that follows.
    bool fuse_electron_reverse = false;
    bool electron_adjoint_ready = false;
    size_t lambda_unknowns = 0;   // size of the kept adjoint (warm start of the adjoint GMRES)
    bool backbone_geometry = false;  // the local part came from compute_local (graph present)
    // Unrolled mode (stage 9): the per-step scalars of the last unrolled solve (the per-atom states are the device
    // buffers fp_u_rho_r [steps + 1][N][4], fp_u_v [steps][N][F], fp_u_chi [steps + 1][N], fp_u_v_pre [N][F]).
    struct {
        bool valid = false;     // the last solve was unrolled and its record belongs to fp_y / fp_v
        int steps = 0, num_scf_steps = 0;
        double alpha = 0, tol = 0, mu_out = 0, Q0 = 0;
        bool local_guess = true;
        std::string status;
        std::vector<double> mu, Q, change, chi_total, dmu_raw;  // chi_total [steps + 1] ([0] pre-loop)
        std::vector<int> mu_updated, clamp_active, branch;
    } unrolled;
    std::vector<double> given_density;  // initial_density "given"
    // Warm-start histories (warm_extrapolation_order >= 0): converged y / lambda, most recent first, in device
    // buffers <name><slot>.
    struct WarmHistory {
        std::string name;
        std::vector<int> slots;
        size_t n = 0;
        std::vector<double> geometry, problem;
    };
    WarmHistory y_history{"fp_hist_y_"}, lambda_history{"fp_hist_lambda_"};

    template <class T>
    void fp_linear(const std::string& name, int N, int C, const T* in, T* out, T beta)
    {
        const T one = 1;
        for (int l = 0; l < 2; ++l) {
            const int rows = N * (2 * l + 1);
            const size_t offset = l == 0 ? 0 : size_t(N) * C;
            if (rows == 0) continue;
            if constexpr (std::is_same_v<T, double>) {
                check(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, C, rows, C, &one,
                                  parameter<double>(name + ".w64." + std::to_string(l)), C, in + offset, C, &beta,
                                  out + offset, C), "FP64 fixed-point linear map");
            } else {
                check(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, C, rows, C, &one,
                                  parameter<float>(name + ".w32." + std::to_string(l)), C, in + offset, C, &beta,
                                  out + offset, C), "FP32 fixed-point linear map");
            }
        }
    }

    template <class T>
    std::vector<T> fetch(const T* pointer, size_t count) const
    {
        std::vector<T> out(count);
        if (count)
            check(cudaMemcpyAsync(out.data(), pointer, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
                  "read back fixed-point results");
        check(cudaStreamSynchronize(stream), "complete fixed-point read-back");
        return out;
    }
};

MACEFixedPointCuda::MACEFixedPointCuda(const std::string& filename, const std::string& selected_precision)
{
    auto parameters = fp_cuda_errors([&] { return prepare_fixed_point_cuda_parameters(filename, selected_precision); });
    if (not lsc_cuda_available())
        throw std::runtime_error("MACEFixedPointCuda: no usable CUDA device; run inside a GPU allocation");
    model = parameters.model;
    device = std::make_unique<DeviceData>();
    fp_cuda_errors([&] {
        cuda_backbone_setup(*this, *device, parameters.arrays);
        formal_charges = model.formal_charges;
        auto& mlp = device->mlp;
        mlp.layers = int(model.mlp_in.size());
        mlp.max_width = num_channels;
        for (int k = 0; k < mlp.layers; ++k) {
            mlp.in[k] = model.mlp_in[k];
            mlp.out[k] = model.mlp_out[k];
            mlp.activation[k] = model.mlp_activation[k];
            mlp.scale[k] = model.mlp_scale[k];
            mlp.weights[k] = device->parameter<double>("fp.mlp." + std::to_string(k));
            // float32 copy for the tangent streams of nonlinear_update_mixed
            const size_t count = size_t(mlp.in[k]) * mlp.out[k];
            float* w32 = device->buffer<float>("fp_mlp32_" + std::to_string(k), count);
            fp_cuda::to_float<<<(count + 255) / 256, 256, 0, device->stream>>>(count, mlp.weights[k], w32, false);
            check(cudaGetLastError(), "convert update MLP weights");
            mlp.weights32[k] = w32;
            mlp.max_width = std::max({mlp.max_width, mlp.in[k], mlp.out[k]});
        }
        auto& el = device->electron_mlp;
        el.layers = int(model.el_mlp_in.size());
        for (int k = 0; k < el.layers; ++k) {
            el.in[k] = model.el_mlp_in[k];
            el.out[k] = model.el_mlp_out[k];
            el.activation[k] = model.el_mlp_activation[k];
            el.scale[k] = model.el_mlp_scale[k];
            el.weights[k] = device->parameter<double>("fp.el.mlp." + std::to_string(k));
            el.bias[k] = device->parameter<double>("fp.el.mlp_bias." + std::to_string(k));
            // transposed copy for the coalesced reverse
            double* wt = device->buffer<double>("fp_el_mlp_t_" + std::to_string(k), size_t(el.in[k]) * el.out[k]);
            fp_cuda::transpose_matrices<<<(el.in[k] * el.out[k] + 255) / 256, 256, 0, device->stream>>>(
                1, el.in[k], el.out[k], el.weights[k], wt);
            el.weights_t[k] = wt;
        }
        if (model.include_electron and model.electron_type == "OneBodyMLPFieldReadout") {
            const int C = num_channels;
            for (const std::string name : {"dot_q", "dot_v"})
                fp_cuda::transpose_matrices<<<(2 * C * C + 255) / 256, 256, 0, device->stream>>>(
                    2, C, C, device->parameter<double>("fp.el." + name), device->buffer<double>("fp_el_" + name + "_t", 2 * size_t(C) * C));
        }
        check(cudaGetLastError(), "transpose electron readout weights");
        // Model constants of the solver.
        auto upload = [&](const std::string& name, const std::vector<double>& values) {
            auto pointer = device->buffer<double>(name, values.size());
            check(cudaMemcpyAsync(pointer, values.data(), values.size() * sizeof(double), cudaMemcpyHostToDevice,
                                  device->stream), "upload solver constants");
        };
        upload("fp_phi", model.fermi_direction);
        upload("fp_norms", model.norms);
        upload("fp_external_matrix", model.external_field_matrix);
        check(cudaStreamSynchronize(device->stream), "complete solver constant upload");
        return 0;
    });
}

MACEFixedPointCuda::~MACEFixedPointCuda() = default;

std::map<std::string, LSCCudaArray> MACEFixedPointCuda::parameter_metadata() const { return device->metadata; }

LSCCudaArray MACEFixedPointCuda::download_parameter(const std::string& name) const
{
    const auto it = device->metadata.find(name);
    if (it == device->metadata.end()) throw std::out_of_range("MACEFixedPointCuda: unknown parameter " + name);
    device->active();
    auto out = host_array(it->second);
    if (out.bytes() > 0)
        check(cudaMemcpyAsync(out.data(), device->allocations.at(name).pointer, out.bytes(), cudaMemcpyDeviceToHost,
                              device->stream), "read back model parameter");
    check(cudaStreamSynchronize(device->stream), "complete parameter read-back");
    return out;
}

size_t MACEFixedPointCuda::workspace_bytes() const
{
    size_t total = 0;
    for (const auto& [name, a] : device->workspace) total += a.capacity;
    return total;
}
size_t MACEFixedPointCuda::sgemm_calls() const { return device->sgemm_count; }
size_t MACEFixedPointCuda::tensor_core_gemm_calls() const { return device->tensor_core_gemm_count; }

// Kolafa's ASPC predictor weights B_j, j = 1 .. k + 2: (-1)^(j+1) j C(2k+4, k+2-j) / C(2k+2, k+1) (as VQWarmHistory).
static std::vector<double> aspc_weights(int k)
{
    auto binomial = [](int n, int r) {
        double value = 1.0;
        for (int i = 1; i <= r; ++i) value = value * (n - r + i) / i;
        return value;
    };
    std::vector<double> w;
    for (int j = 1; j <= k + 2; ++j)
        w.push_back((j % 2 ? 1.0 : -1.0) * j * binomial(2 * k + 4, k + 2 - j) / binomial(2 * k + 2, k + 1));
    return w;
}

// The inputs other than positions that a warm start must share with the history (a change moves the solution
// discontinuously): ensemble, total charge, Fermi level, field, mask.
static std::vector<double> warm_problem(const std::string& ensemble, double total_charge, double fermi_level,
                                        const std::array<double, 3>& field, const std::vector<int>& mask)
{
    std::vector<double> p = {ensemble == "charge" ? 1.0 : 0.0, total_charge, fermi_level, field[0], field[1], field[2]};
    for (int value : mask) p.push_back(value);
    return p;
}

template <class Data, class History>
static void history_push(Data& d, History& h, const double* x, size_t n, int order, const std::vector<double>& positions,
                         const std::vector<double>& problem)
{
    const size_t depth = order < 0 ? 1 : size_t(order) + 2;
    if (h.n != n or h.problem != problem) {
        h.slots.clear();
        h.n = n;
        h.problem = problem;
    } else if (not h.slots.empty() and positions == h.geometry) {
        // repeat of the latest geometry (re-evaluation): replace, do not add a duplicate
        check(cudaMemcpyAsync(d.template buffer<double>(h.name + std::to_string(h.slots.front()), n), x,
                              n * sizeof(double), cudaMemcpyDeviceToDevice, d.stream), "replace warm history entry");
        return;
    }
    h.geometry = positions;
    while (h.slots.size() > depth) h.slots.pop_back();
    int slot = 0;
    if (h.slots.size() == depth) {
        slot = h.slots.back();
        h.slots.pop_back();
    } else {
        while (std::find(h.slots.begin(), h.slots.end(), slot) != h.slots.end()) ++slot;
    }
    check(cudaMemcpyAsync(d.template buffer<double>(h.name + std::to_string(slot), n), x, n * sizeof(double),
                          cudaMemcpyDeviceToDevice, d.stream), "push warm history entry");
    h.slots.insert(h.slots.begin(), slot);
}

// out = the ASPC prediction (order min(order, entries - 2); the latest entry when that is < 0 or the problem changed).
// Returns the order used (-1: latest), or -2 (no history for these unknowns: out untouched).
template <class Data, class History>
static int history_guess(Data& d, const History& h, double* out, size_t n, int order, const std::vector<double>& problem)
{
    if (h.slots.empty() or h.n != n) return -2;
    const int k = h.problem != problem ? -1 : std::min(order, int(h.slots.size()) - 2);
    if (k < 0) {
        check(cudaMemcpyAsync(out, d.template buffer<double>(h.name + std::to_string(h.slots.front()), n),
                              n * sizeof(double), cudaMemcpyDeviceToDevice, d.stream), "warm history latest");
        return -1;
    }
    const auto w = aspc_weights(k);
    check(cudaMemsetAsync(out, 0, n * sizeof(double), d.stream), "clear warm guess");
    for (size_t j = 0; j < w.size(); ++j)
        fp_solver::axpby<<<fp_solver::grid_of(n), 256, 0, d.stream>>>(
            n, w[j], d.template buffer<double>(h.name + std::to_string(h.slots[j]), n), 1.0, out);
    check(cudaGetLastError(), "warm extrapolation");
    return k;
}

void MACEFixedPointCuda::set_fixed_charge_mask(std::span<const int> mask)
{
    for (int value : mask)
        if (value != 0 and value != 1)
            throw std::invalid_argument("MACEFixedPointCuda: fixed_charge_mask: expected 0 or 1 per atom");
    fixed_charge_mask.assign(mask.begin(), mask.end());
}

void MACEFixedPointCuda::geometry(std::span<const int> types, std::span<const int> senders,
                                  std::span<const int> receivers, std::span<const double> vectors)
{
    auto& d = *device;
    d.active();
    d.compact_first_active = false;
    compact_first_forward_calls = compact_first_reverse_calls = 0;
    d.local_stage = 0;
    d.sender_nodes = types.size();
    has_geometry = has_local_results = has_fixed_point_local = false;
    has_solution = has_forces = false;
    local_energy = 0;
    d.local_metadata.clear();
    d.local_layouts.clear();
    d.has_structure = false;
    d.linearised = false;
    d.backbone_geometry = true;
    d.sgemm_count = d.tensor_core_gemm_count = 0;
    batched_reverse_calls = 0;
    d.geometry_metadata.clear();
    d.spline_metadata.clear();
    num_nodes = num_edges = 0;
    if (d.device_graph.active) {
        const auto& g = d.device_graph;
        const size_t ne = size_t(g.edges);
        cuda_backbone_geometry(*this, d, std::span<const int>(g.types, types.size()), std::span<const int>(g.senders, ne),
                               std::span<const int>(g.receivers, ne), std::span<const double>(g.vectors, 3 * ne),
                               int(types.size()), true);
    } else {
        cuda_backbone_geometry(*this, d, types, senders, receivers, vectors, int(types.size()), false);
    }
    d.types.assign(types.begin(), types.end());
}

void MACEFixedPointCuda::backbone()
{
    auto& d = *device;
    cuda_backbone_first_layer(*this, d);
    d.local_stage = 1;
    if (num_nodes) cuda_backbone_layer(*this, d, 1);
    d.local_stage = 2;
    cuda_backbone_readouts(*this, d);
}

double MACEFixedPointCuda::compute_local(std::span<const int> types, std::span<const int> senders,
                                         std::span<const int> receivers, std::span<const double> vectors)
{
    return fp_cuda_errors([&] {
        geometry(types, senders, receivers, vectors);
        backbone();
        fixed_point_local();
        return local_energy;
    });
}

double MACEFixedPointCuda::compute_local_device_graph(std::span<const int> types, const int* device_types, int edges,
                                                      const int* device_senders, const int* device_receivers,
                                                      const double* device_vectors)
{
    return fp_cuda_errors([&] {
        if (edges < 0) throw std::invalid_argument("MACEFixedPointCuda: negative edge count");
        auto& g = device->device_graph;
        g = {true, device_types, device_senders, device_receivers, device_vectors, edges};
        try {
            geometry(types, {}, {}, {});
        } catch (...) {
            g.active = false;
            throw;
        }
        g.active = false;
        backbone();
        fixed_point_local();
        return local_energy;
    });
}

void MACEFixedPointCuda::compute_local_injected(std::span<const int> types, std::span<const float> H1,
                                                std::span<const float> H2)
{
    fp_cuda_errors([&] {
        auto& d = *device;
        d.active();
        const int N = int(types.size()), C = num_channels;
        if (H1.size() != size_t(N) * 4 * C or H2.size() != size_t(N) * 4 * C)
            throw std::invalid_argument("MACEFixedPointCuda: injected H1/H2: expected [N][4C] per layer");
        for (int t : types)
            if (t < 0 or t >= num_elements) throw std::invalid_argument("MACEFixedPointCuda: node_types out of range");
        has_geometry = has_local_results = has_fixed_point_local = false;
    has_solution = has_forces = false;
        num_nodes = N;
        num_edges = 0;
        local_energy = 0;
        d.has_structure = false;
        d.linearised = false;
        d.backbone_geometry = false;
        d.types.assign(types.begin(), types.end());
        const size_t nn = N;
        auto upload_types = d.buffer<int>("node_types", nn);
        if (N) check(cudaMemcpyAsync(upload_types, types.data(), nn * sizeof(int), cudaMemcpyHostToDevice, d.stream),
                     "upload node types");
        for (int t = 0; t < 2; ++t) {
            const auto& H = t == 0 ? H1 : H2;
            std::vector<float> raw(H.size());
            for (int n = 0; n < N; ++n) {
                std::copy_n(H.data() + size_t(n) * 4 * C, C, raw.data() + size_t(n) * C);
                std::copy_n(H.data() + size_t(n) * 4 * C + C, 3 * C, raw.data() + nn * C + size_t(n) * 3 * C);
            }
            auto buffer = d.buffer<float>(t == 0 ? "H1" : "H2", nn * 4 * C);
            if (N) check(cudaMemcpyAsync(buffer, raw.data(), raw.size() * sizeof(float), cudaMemcpyHostToDevice,
                                         d.stream), "upload injected hidden features");
            check(cudaStreamSynchronize(d.stream), "complete hidden-feature upload");
        }
        fixed_point_local();
        return 0;
    });
}

std::map<std::string, LSCCudaArray> MACEFixedPointCuda::download_local(bool diagnostics) const
{
    return fp_cuda_errors([&] { return cuda_backbone_download_local(*this, *device, diagnostics); });
}

void MACEFixedPointCuda::fixed_point_local()
{
    if (head_precision != "float64" and head_precision != "network")
        throw std::invalid_argument("MACEFixedPointCuda: head_precision must be float64 or network");
    auto& d = *device;
    const int N = num_nodes;
    if (not fixed_charge_mask.empty() and fixed_charge_mask.size() != size_t(N))
        throw std::invalid_argument("MACEFixedPointCuda: fixed_charge_mask: expected one value per atom");
    // Mask rows D (mace-tools zero_fixed_monopole_contributions): zero the monopole of a masked atom, or its whole
    // row with mask_to_local_dipoles_only.
    std::vector<double> D(size_t(N) * 4, 1.0);
    std::vector<int> mask(size_t(N), 0);
    if (not fixed_charge_mask.empty()) mask = fixed_charge_mask;
    if (model.fix_monopoles)
        for (int i = 0; i < N; ++i)
            if (mask[i]) {
                D[size_t(i) * 4] = 0.0;
                if (model.mask_to_local_dipoles_only)
                    for (int k = 1; k < 4; ++k) D[size_t(i) * 4 + k] = 0.0;
            }
    d.all_fixed = model.fix_monopoles and not fixed_charge_mask.empty() and N > 0
                  and std::all_of(mask.begin(), mask.end(), [](int value) { return value != 0; });
    d.linearised = false;
    // The warm start (warm_valid) survives a new local part: it is set only by a converged solve or set_warm_start.
    auto Dd = d.buffer<double>("fp_D", size_t(N) * 4);
    auto maskd = d.buffer<int>("fp_mask", size_t(N));
    if (N) {
        check(cudaMemcpyAsync(Dd, D.data(), D.size() * sizeof(double), cudaMemcpyHostToDevice, d.stream), "upload mask rows");
        check(cudaMemcpyAsync(maskd, mask.data(), mask.size() * sizeof(int), cudaMemcpyHostToDevice, d.stream), "upload mask");
    }
    if (head_precision == "float64") fixed_point_local_typed<double>();
    else fixed_point_local_typed<float>();
    check(cudaStreamSynchronize(d.stream), "complete fixed-point local part");
    has_fixed_point_local = true;
}

template <class T>
void MACEFixedPointCuda::fixed_point_local_typed()
{
    auto& d = *device;
    const int N = num_nodes, C = num_channels, F = model.num_features;
    const size_t nn = N, hidden = nn * 4 * C;
    const auto stream = d.stream;
    d.local_double = std::is_same_v<T, double>;
    auto rho0 = d.buffer<double>("fp_rho0", nn * 4);
    auto x = d.buffer<T>("fp_x", hidden), Lx = d.buffer<T>("fp_Lx", hidden);
    auto yA = d.buffer<T>("fp_yA", hidden), yB = d.buffer<T>("fp_yB", hidden), R = d.buffer<T>("fp_R", hidden);
    auto A = d.buffer<double>(model.nonlinear ? "fp_A_skip" : "fp_A", nn * 4 * F);
    auto c = d.buffer<double>(model.nonlinear ? "fp_c_skip" : "fp_c", nn * 4);
    if (N == 0) return;
    const auto types = d.working<int>("node_types");
    const float* H32[2] = {d.working<float>("H1"), d.working<float>("H2")};
    const bool fix_formal = model.fix_monopoles and model.fixed_monopole_formal;
    with_channels(C, [&](auto width) {
        constexpr int W = decltype(width)::value;
        fp_cuda::local_density<W><<<N, W, 0, stream>>>(N, num_elements, types, H32[0], H32[1],
            d.parameter<double>("fp.source.w"), d.parameter<double>("fp.source.scale"), d.parameter<double>("fp.formal"),
            d.working<int>("fp_mask"), fix_formal, rho0);
    });
    check(cudaGetLastError(), "launch local density");
    const T* H[2];
    if constexpr (std::is_same_v<T, double>) {
        for (int t = 0; t < 2; ++t) {
            auto h = d.buffer<double>(t == 0 ? "fp_H1_64" : "fp_H2_64", hidden);
            fp_cuda::convert<<<(hidden + 255) / 256, 256, 0, stream>>>(hidden, H32[t], h);
            H[t] = h;
        }
        check(cudaGetLastError(), "convert hidden features");
    } else {
        H[0] = H32[0];
        H[1] = H32[1];
    }
    d.fp_linear<T>("fp.mixer_0", N, C, H[0], x, T(0));
    d.fp_linear<T>("fp.mixer_1", N, C, H[1], x, T(1));
    d.fp_linear<T>("fp.node", N, C, x, Lx, T(0));
    fp_cuda::select_inputs<T><<<(hidden + 255) / 256, 256, 0, stream>>>(N, C, types, x, d.parameter<double>("fp.select"),
                                                                         yA, yB);
    check(cudaGetLastError(), "launch element-select inputs");
    d.fp_linear<T>("fp.R", N, C, yA, R, T(0));
    if (not model.nonlinear) {
        auto Dm = d.buffer<T>("fp_Dm", hidden);
        d.fp_linear<T>("fp.dot", N, C, Lx, Dm, T(0));
        with_channels(C, [&](auto width) {
            constexpr int W = decltype(width)::value;
            fp_cuda::affine_blocks<W, T><<<N, W, 0, stream>>>(N, F, types, x, Dm, R, d.parameter<double>("fp.P"),
                                                             d.working<double>("fp_D"), A, c);
        });
        check(cudaGetLastError(), "launch affine update blocks");
    } else {
        auto KA = d.buffer<T>("fp_KA", hidden), KB = d.buffer<T>("fp_KB", hidden);
        auto Rs = d.buffer<double>("fp_Rs", nn * 4 * C);
        d.fp_linear<T>("fp.skipA", N, C, yA, KA, T(0));
        d.fp_linear<T>("fp.skipB", N, C, yB, KB, T(0));
        with_channels(C, [&](auto width) {
            constexpr int W = decltype(width)::value;
            fp_cuda::nonlinear_blocks<W, T><<<N, W, 0, stream>>>(N, F, types, Lx, KA, KB, R,
                d.parameter<double>("fp.Wz"), d.parameter<double>("fp.output_scale"), d.working<double>("fp_D"), A, c,
                Rs);
        });
        check(cudaGetLastError(), "launch non-linear update blocks");
    }
}

void MACEFixedPointCuda::update_block_device(const double* v, double* U, double* A)
{
    auto& d = *device;
    const int N = num_nodes, C = num_channels, F = model.num_features;
    const size_t nn = N;
    if (N == 0) return;
    if (not model.nonlinear) {
        fp_cuda::affine_update<<<(4 * N + 127) / 128, 128, 0, d.stream>>>(N, F, v, d.working<double>("fp_A"),
                                                                          d.working<double>("fp_c"), U);
        check(cudaGetLastError(), "launch affine update");
        if (A) check(cudaMemcpyAsync(A, d.working<double>("fp_A"), nn * 4 * F * sizeof(double), cudaMemcpyDeviceToDevice,
                                     d.stream), "copy affine update blocks");
        return;
    }
    auto A_out = A ? A : d.buffer<double>("fp_A_scratch", nn * 4 * F);
    const int width = d.mlp.layers > 0 ? d.mlp.max_width : C;
    if (update_jacobian_precision != "float32" and update_jacobian_precision != "float64")
        throw std::invalid_argument("MACEFixedPointCuda: update_jacobian_precision must be float32 or float64");
    const bool mixed = update_jacobian_precision == "float32";
    const size_t shared = mixed ? 2 * size_t(width) * sizeof(double) + 2 * size_t(F) * width * sizeof(float)
                                : 2 * size_t(1 + F) * width * sizeof(double);
    auto launch = [&](auto width_constant, auto type) {
        constexpr int W = decltype(width_constant)::value;
        using T = typename decltype(type)::type;
        auto kernel = mixed ? fp_cuda::nonlinear_update_mixed<W, T> : fp_cuda::nonlinear_update<W, T>;
        int limit = 0;
        check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id), "query shared memory");
        if (shared > size_t(limit))
            throw std::invalid_argument("MACEFixedPointCuda: the update MLP needs " + std::to_string(shared)
                                        + " bytes of shared memory per atom block; the device "
                                        "allows " + std::to_string(limit));
        if (shared > 48 * 1024)
            check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)),
                  "configure update-block shared memory");
        kernel<<<N, W, shared, d.stream>>>(N, F, d.working<int>("node_types"), v, d.working<T>("fp_Lx"),
            d.parameter<double>("fp.Wz"), d.mlp, d.working<double>("fp_A_skip"), d.working<double>("fp_c_skip"),
            d.working<double>("fp_Rs"), U, A_out);
    };
    with_channels(C, [&](auto width_constant) {
        if (d.local_double) launch(width_constant, std::type_identity<double>{});
        else launch(width_constant, std::type_identity<float>{});
    });
    check(cudaGetLastError(), "launch non-linear update");
}

void MACEFixedPointCuda::update_block(std::span<const double> v, std::vector<double>& U, std::vector<double>& A)
{
    fp_cuda_errors([&] {
        if (not has_fixed_point_local) throw std::runtime_error("MACEFixedPointCuda: compute the local part first");
        auto& d = *device;
        d.active();
        const size_t nn = num_nodes, F = model.num_features;
        if (v.size() != nn * F) throw std::invalid_argument("MACEFixedPointCuda: update_block: expected v[N][F]");
        auto vd = d.buffer<double>("fp_v_test", nn * F);
        auto Ud = d.buffer<double>("fp_U_test", nn * 4);
        auto Ad = d.buffer<double>("fp_A_test", nn * 4 * F);
        if (nn) check(cudaMemcpyAsync(vd, v.data(), v.size_bytes(), cudaMemcpyHostToDevice, d.stream), "upload v");
        update_block_device(vd, Ud, Ad);
        U = d.fetch(Ud, nn * 4);
        A = d.fetch(Ad, nn * 4 * F);
        return 0;
    });
}

std::map<std::string, LSCCudaArray> MACEFixedPointCuda::download_fixed_point_local() const
{
    return fp_cuda_errors([&] {
        if (not has_fixed_point_local) throw std::runtime_error("MACEFixedPointCuda: compute the local part first");
        auto& d = *device;
        d.active();
        const int N = num_nodes, C = num_channels, F = model.num_features;
        const size_t nn = N;
        std::map<std::string, LSCCudaArray> out;
        out.emplace("rho0", float64_array(d.fetch(d.working<double>("fp_rho0"), nn * 4), {nn, 4}));
        out.emplace("D", float64_array(d.fetch(d.working<double>("fp_D"), nn * 4), {nn, 4}));
        std::vector<double> x(nn * 4 * C);
        if (d.local_double) x = d.fetch(d.working<double>("fp_x"), x.size());
        else {
            const auto xf = d.fetch(d.working<float>("fp_x"), x.size());
            std::copy(xf.begin(), xf.end(), x.begin());
        }
        out.emplace("x", float64_array(per_node_hidden(x, N, C), {nn, size_t(4 * C)}));
        if (not model.nonlinear) {
            out.emplace("A", float64_array(d.fetch(d.working<double>("fp_A"), nn * 4 * F), {nn, 4, size_t(F)}));
            out.emplace("c", float64_array(d.fetch(d.working<double>("fp_c"), nn * 4), {nn, 4}));
        } else {
            out.emplace("A_skip", float64_array(d.fetch(d.working<double>("fp_A_skip"), nn * 4 * F), {nn, 4, size_t(F)}));
            out.emplace("c_skip", float64_array(d.fetch(d.working<double>("fp_c_skip"), nn * 4), {nn, 4}));
            out.emplace("Rs", float64_array(d.fetch(d.working<double>("fp_Rs"), nn * 4 * C), {nn, 4, size_t(C)}));
        }
        return out;
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Fixed point: Newton-GMRES and the energy (port plan sections 3.3 and 3.4)
// ---------------------------------------------------------------------------------------------------------------
namespace {

double cell_determinant(const std::array<double, 9>& c)
{
    return c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) + c[2] * (c[3] * c[7] - c[4] * c[6]);
}

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

} // namespace

size_t MACEFixedPointCuda::unknowns() const
{
    return size_t(num_nodes) * 4 + (ensemble == "charge" ? 1 : 0);
}

const double* MACEFixedPointCuda::mu_pointer(const double* y) const
{
    return ensemble == "charge" ? y + size_t(num_nodes) * 4 : device->working<double>("fp_mu_fixed");
}

void MACEFixedPointCuda::set_structure(std::span<const double> positions, const std::array<double, 9>& cell,
                                       const std::array<bool, 3>& pbc, const std::array<double, 3>& external_field)
{
    fp_cuda_errors([&] {
        if (not has_fixed_point_local) throw std::runtime_error("MACEFixedPointCuda: compute the local part first");
        auto& d = *device;
        d.active();
        const int N = num_nodes;
        if (positions.size() != size_t(N) * 3)
            throw std::invalid_argument("MACEFixedPointCuda: expected positions[N][3] for the local part's N atoms");
        if (not (pbc[0] and pbc[1]))
            throw std::invalid_argument("MACEFixedPointCuda: the GPU field features need pbc T T T or T T F "
                                        "(periodic in x and y)");
        for (double x : positions)
            if (not fp_is_finite(x)) throw std::invalid_argument("MACEFixedPointCuda: positions must be finite");
        for (double x : cell)
            if (not fp_is_finite(x)) throw std::invalid_argument("MACEFixedPointCuda: cell must be finite");
        for (double x : external_field)
            if (not fp_is_finite(x)) throw std::invalid_argument("MACEFixedPointCuda: external field must be finite");
        const double volume = std::fabs(cell_determinant(cell));
        if (not (volume > 0)) throw std::invalid_argument("MACEFixedPointCuda: the cell is singular");
        if (not (mesh_spacing > 0) or mesh_order < 4 or mesh_order > 12)
            throw std::invalid_argument("MACEFixedPointCuda: mesh_spacing must be > 0 and mesh_order 4..12");
        if (not d.feature_mesh or d.built_spacing != mesh_spacing or d.built_order != mesh_order) {
            d.feature_mesh = std::make_unique<FixedPointCudaMesh>(fixed_point_mesh_parameters(model), mesh_spacing,
                                                                  mesh_order);
            d.coulomb_mesh = std::make_shared<LSCCudaMesh>(mesh_spacing, mesh_order);
            d.built_spacing = mesh_spacing;
            d.built_order = mesh_order;
        }
        d.positions.assign(positions.begin(), positions.end());
        d.cell = cell;
        d.pbc = pbc;
        d.field = external_field;
        d.volume = volume;
        d.slab = not pbc[2];
        // Coulomb energy as MACEVQCuda (mixed_periodic): a slab uses the 3D reciprocal sum over the full cell and the
        // slab term separately.
        d.coulomb_context = LSCElectrostaticsContext{cell, {true, true, true}, "mixed_periodic", {}};
        auto& p = d.coulomb_context.parameters;
        const auto& ep = d.electrostatic;
        p.field_constant = ep.field_constant;
        p.kspace_cutoff = d.electrostatic_cutoff;
        p.sigma2 = ep.sigma2;
        std::copy_n(ep.a, 2, p.a.begin());
        std::copy_n(ep.self_recip, 4, p.reciprocal_self.begin());
        std::copy_n(ep.self_real, 4, p.realspace_self.begin());
        std::copy_n(ep.displacements, 9, p.displacements.begin());
        p.sigma = ep.sigma;
        p.offset = ep.offset;
        p.epsilon = ep.epsilon;
        p.include_self = ep.include_self;
        const size_t nn = N, F = model.num_features;
        auto x = d.buffer<double>("fp_positions", nn * 3);
        auto e = d.buffer<double>("fp_external", nn * F);
        if (N) {
            check(cudaMemcpyAsync(x, positions.data(), positions.size_bytes(), cudaMemcpyHostToDevice, d.stream),
                  "upload positions");
            fp_cuda::external_features<<<(N + 127) / 128, 128, 0, d.stream>>>(N, int(F), x,
                {external_field[0], external_field[1], external_field[2]}, d.working<double>("fp_external_matrix"),
                make_int4(0, 3, 1, 2), e);
            check(cudaGetLastError(), "launch external-field features");
        }
        d.feature_mesh->set_geometry(x, N, cell, pbc, ++d.geometry_version, d.stream);
        check(cudaStreamSynchronize(d.stream), "complete structure setup");
        d.has_structure = true;
        has_solution = has_forces = false;
        d.linearised = false;
        return 0;
    });
}

void MACEFixedPointCuda::features_device(const double* rho, const double* mu, double* v)
{
    auto& d = *device;
    const int N = num_nodes, F = model.num_features;
    if (N == 0) return;
    auto raw = d.buffer<double>("fp_raw", size_t(N) * F);
    d.feature_mesh->apply(rho, raw, d.stream);
    fp_cuda::finish_features<<<fp_solver::grid_of(size_t(N) * F), 256, 0, d.stream>>>(N, F, raw,
        d.working<double>("fp_external"), mu, model.fermi_level_offset, d.working<double>("fp_phi"),
        d.working<double>("fp_norms"), v);
    check(cudaGetLastError(), "launch features");
}

void MACEFixedPointCuda::residual_device(const double* y, double* r)
{
    auto& d = *device;
    const int N = num_nodes, F = model.num_features;
    const size_t nn = N;
    auto v = d.buffer<double>("fp_v", nn * F);
    auto U = d.buffer<double>("fp_U", nn * 4);
    auto A = model.nonlinear ? d.buffer<double>("fp_A_lin", nn * 4 * F) : nullptr;
    features_device(y, mu_pointer(y), v);
    update_block_device(v, U, A);
    d.at_solution = false;
    if (N) fp_cuda::residual_rows<<<fp_solver::grid_of(nn * 4), 256, 0, d.stream>>>(N, y, d.working<double>("fp_rho0"),
                                                                                    U, r);
    if (ensemble == "charge") {
        const fp_solver::Reducer reduce{d.buffer<double>("fp_partials", fp_solver::kBlocks), d.stream};
        if (d.all_fixed) {
            const double start = fp_is_nan(fermi_level_start) ? model.fermi_level_offset : fermi_level_start;
            fp_cuda::scalar_affine<<<1, 32, 0, d.stream>>>(y + nn * 4, 1.0, -start, r + nn * 4);
        } else {
            reduce.strided(nn, 4, 0, y, r + nn * 4, 1.0, -total_charge);
        }
    }
    check(cudaGetLastError(), "launch residual");
    d.linearised = true;
}

void MACEFixedPointCuda::jacobian_device(const double* w, double* out, bool single)
{
    auto& d = *device;
    const int N = num_nodes, F = model.num_features;
    const size_t nn = N;
    const bool charge = ensemble == "charge";
    if (N) {
        auto raw = d.buffer<double>("fp_jraw", nn * F);
        d.feature_mesh->apply(w, raw, d.stream, single);
        const double* A = model.nonlinear ? d.working<double>("fp_A_lin") : d.working<double>("fp_A");
        fp_cuda::jacobian_rows<<<fp_solver::grid_of(nn * 4), 256, 0, d.stream>>>(N, F, w, raw,
            charge ? w + nn * 4 : nullptr, d.working<double>("fp_phi"), d.working<double>("fp_norms"), A, out);
    }
    if (charge) {
        if (d.all_fixed) {
            fp_cuda::scalar_affine<<<1, 32, 0, d.stream>>>(w + nn * 4, 1.0, 0.0, out + nn * 4);
        } else {
            const fp_solver::Reducer reduce{d.buffer<double>("fp_partials", fp_solver::kBlocks), d.stream};
            reduce.strided(nn, 4, 0, w, out + nn * 4);
        }
    }
    check(cudaGetLastError(), "launch Jacobian product");
}

void MACEFixedPointCuda::jacobian_transpose_device(const double* lambda, double* out, bool single)
{
    auto& d = *device;
    const int N = num_nodes, F = model.num_features;
    const size_t nn = N;
    const bool charge = ensemble == "charge";
    auto t = d.buffer<double>("fp_jt_t", nn * F);
    if (N) {
        auto Gt = d.buffer<double>("fp_jt_Gt", nn * 4);
        const double* A = model.nonlinear ? d.working<double>("fp_A_lin") : d.working<double>("fp_A");
        fp_cuda::transpose_project<<<fp_solver::grid_of(nn * F), 256, 0, d.stream>>>(N, F, lambda, A,
            d.working<double>("fp_norms"), t);
        d.feature_mesh->apply_transpose(t, Gt, d.stream, single);
        fp_cuda::transpose_rows<<<fp_solver::grid_of(nn * 4), 256, 0, d.stream>>>(N, lambda, Gt,
            (charge and not d.all_fixed) ? lambda + nn * 4 : nullptr, out);
    }
    if (charge) {
        const fp_solver::Reducer reduce{d.buffer<double>("fp_partials", fp_solver::kBlocks), d.stream};
        reduce.broadcast_dot(nn, F, t, d.working<double>("fp_phi"), out + nn * 4, -1.0,
                             d.all_fixed ? lambda + nn * 4 : nullptr);
    }
    check(cudaGetLastError(), "launch Jacobian transpose product");
}

double MACEFixedPointCuda::norm_device(const double* x, size_t n)
{
    auto& d = *device;
    const fp_solver::Reducer reduce{d.buffer<double>("fp_partials", fp_solver::kBlocks), d.stream};
    auto scalar = d.buffer<double>("fp_norm_scalar", 1);
    reduce.norm(n, x, scalar);
    return fp_solver::read_scalar(scalar, d.stream);
}

// The mace-tools damped loop (fixed_point_scf converge_constant_charge / converge_constant_fermi; port plan 3.6),
// from rho = rho0 and mu = y[4N] (constant charge) or the fixed Fermi level. Writes the mixed density and the
// updated mu into y and returns the number of mixing steps. Used as the damped start of the non-linear family.
int MACEFixedPointCuda::damped_loop_device(double alpha, int steps, double loop_tol, double* y, bool* diverged_out)
{
    if (diverged_out) *diverged_out = false;
    auto& d = *device;
    const int N = num_nodes, F = model.num_features;
    const size_t nn = N;
    const bool charge = ensemble == "charge";
    if (N == 0 or steps < 2) return 0;
    const auto stream = d.stream;
    const fp_solver::Reducer reduce{d.buffer<double>("fp_partials", fp_solver::kBlocks), stream};
    auto mu_device = d.buffer<double>("fp_loop_mu", 1);
    auto v = d.buffer<double>("fp_v", nn * F);
    auto U = d.buffer<double>("fp_U", nn * 4);
    auto A = model.nonlinear ? d.buffer<double>("fp_A_lin", nn * 4 * F) : d.working<double>("fp_A");
    auto chi = d.buffer<double>("fp_chi", nn);
    auto rho_r = d.buffer<double>("fp_loop_rho_r", nn * 4);
    double* current = d.buffer<double>("fp_loop_rho_a", nn * 4);
    double* previous = d.buffer<double>("fp_loop_rho_b", nn * 4);
    auto scalars = d.buffer<double>("fp_loop_scalars", 4);
    const double* rho0 = d.working<double>("fp_rho0");
    const double* phi = d.working<double>("fp_phi");
    const double* norms = d.working<double>("fp_norms");
    const int grid4 = fp_solver::grid_of(nn * 4);
    double mu = charge ? fp_solver::read_scalar(y + nn * 4, stream) : fermi_level;
    auto set_mu = [&] {
        check(cudaMemcpyAsync(mu_device, &mu, sizeof(double), cudaMemcpyHostToDevice, stream), "upload loop mu");
    };
    auto read = [&](int count) {
        std::array<double, 4> host{};
        check(cudaMemcpyAsync(host.data(), scalars, count * sizeof(double), cudaMemcpyDeviceToHost, stream),
              "read loop scalars");
        check(cudaStreamSynchronize(stream), "complete loop step");
        return host;
    };
    check(cudaMemcpyAsync(previous, rho0, nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice, stream), "start density");
    set_mu();
    if (charge) {
        // Pre-loop response at v(rho^0, mu_0) and the first renormalisation.
        features_device(previous, mu_device, v);
        update_block_device(v, U, model.nonlinear ? A : nullptr);
        fp_cuda::onsite_response<<<(N + 127) / 128, 128, 0, stream>>>(N, F, A, phi, norms, chi);
        reduce.dot(nn, chi, nullptr, scalars + 1);
        reduce.strided(nn, 4, 0, previous, scalars + 0);
        const auto s = read(2);
        fp_cuda::renormalise<<<grid4, 256, 0, stream>>>(N, previous, chi, s[1], total_charge - s[0], d.all_fixed, rho_r);
    } else {
        check(cudaMemcpyAsync(rho_r, previous, nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice, stream), "start density");
    }
    int executed = 0;
    for (int k = 0; k < steps - 1; ++k) {
        ++executed;
        features_device(rho_r, mu_device, v);
        update_block_device(v, U, model.nonlinear ? A : nullptr);
        fp_cuda::mix_density<<<grid4, 256, 0, stream>>>(N, rho_r, rho0, U, alpha, current);
        reduce.strided(nn, 4, 0, current, scalars + 0);
        reduce.absdiff(nn * 4, current, previous, scalars + 2);
        if (charge) {
            fp_cuda::onsite_response<<<(N + 127) / 128, 128, 0, stream>>>(N, F, A, phi, norms, chi);
            reduce.dot(nn, chi, nullptr, scalars + 1);
        }
        const auto s = read(3);
        const double Qk = s[0], chi_T = s[1], change = s[2] / double(nn * 4);
        std::swap(current, previous);  // previous = the latest mixed density
        if (charge) {
            fp_cuda::renormalise<<<grid4, 256, 0, stream>>>(N, previous, chi, chi_T, total_charge - Qk, d.all_fixed, rho_r);
            if (change < loop_tol and std::fabs(Qk - total_charge) < 1e-3) break;
            // Size-aware divergence test (the mace-tools rule |Q_k| > 10 e is not: on large cells the early charge error
            // passes 10 e although it is small per atom, and the fallback cold start can reach a wrong root).
            const bool diverged = std::fabs(Qk - total_charge) > 10.0 + 0.01 * double(N) or change > 5.0;
            if (diverged and diverged_out) *diverged_out = true;
            double dmu = 0.0;
            if (d.all_fixed) dmu = 0.0;
            else if (std::fabs(chi_T) < 1e-6) dmu = -1.0;
            else dmu = (total_charge - Qk) / chi_T;
            if (diverged or k == steps - 2) {
                mu += dmu;
                break;
            }
            mu += std::clamp(dmu, -1.0, 1.0);
            set_mu();
        } else {
            check(cudaMemcpyAsync(rho_r, previous, nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice, stream),
                  "next loop density");
            if (change < loop_tol) break;
            if (std::fabs(Qk - total_charge) > 10.0 + 0.01 * double(N) or change > 1.0) {
                if (diverged_out) *diverged_out = true;
                break;
            }
        }
    }
    check(cudaMemcpyAsync(y, previous, nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice, stream), "loop density out");
    if (charge) check(cudaMemcpyAsync(y + nn * 4, &mu, sizeof(double), cudaMemcpyHostToDevice, stream), "loop mu out");
    check(cudaStreamSynchronize(stream), "complete damped loop");
    d.linearised = false;
    return executed;
}

// The unrolled mode (port plan 3.6): the mace-tools loop (fixed_point_scf converge_constant_charge /
// converge_constant_fermi) replicated in float64, every step kept for the reverse sweep (compute_forces_unrolled).
// Outputs as mace-tools: rho_out = the last mixed density, mu_out = the last Fermi level (updated or not), and v_out =
// the features of the last executed step (built from rho_r^k and mu_k); the energy uses rho_out and v_out.
void MACEFixedPointCuda::solve_unrolled()
{
    auto& d = *device;
    const auto start = Clock::now();
    const int N = num_nodes, F = model.num_features;
    const size_t nn = N, n = unknowns();
    const bool charge = ensemble == "charge";
    const auto stream = d.stream;
    const double alpha = fp_is_nan(mixing) ? model.mixing : mixing;
    const int K = force_num_steps > 0 ? force_num_steps + 1 : (num_scf_steps > 0 ? num_scf_steps : model.num_scf_steps);
    const double loop_tol = fp_is_nan(scf_tolerance) ? model.scf_tolerance : scf_tolerance;
    if (not (alpha > 0 and alpha <= 1))
        throw std::invalid_argument("MACEFixedPointCuda: mixing must satisfy 0 < mixing <= 1");
    if (num_scf_steps != -1 and num_scf_steps < 2)
        throw std::invalid_argument("MACEFixedPointCuda: num_scf_steps must be at least 2 (or -1: the model default)");
    if (K < 2) throw std::invalid_argument("MACEFixedPointCuda: the unrolled loop needs at least one mixing step");
    if (not (loop_tol > 0)) throw std::invalid_argument("MACEFixedPointCuda: scf_tolerance must be positive");
    if (force_num_steps < 0) throw std::invalid_argument("MACEFixedPointCuda: force_num_steps must be >= 0");
    if (initial_density != "local_guess" and initial_density != "given")
        throw std::invalid_argument("MACEFixedPointCuda: initial_density must be local_guess or given");
    const bool local_guess = initial_density == "local_guess";
    if (not local_guess and d.given_density.size() != nn * 4)
        throw std::invalid_argument("MACEFixedPointCuda: initial_density given needs set_initial_density for these N atoms");
    const bool early_stop = force_num_steps == 0;
    const int max_loop = K - 1;
    has_solution = false;
    has_forces = false;
    result = FixedPointSolveResult{};
    result.ensemble = ensemble;
    result.solver = "unrolled";
    auto& u = d.unrolled;
    u = {};
    u.alpha = alpha;
    u.tol = loop_tol;
    u.num_scf_steps = K;
    u.local_guess = local_guess;
    d.warm_valid = false;  // the Newton warm start does not apply to (or come from) the unrolled loop
    d.y_history.slots.clear();
    d.lambda_history.slots.clear();
    d.lambda_unknowns = 0;
    const fp_solver::Reducer reduce{d.buffer<double>("fp_partials", fp_solver::kBlocks), stream};
    auto mu_device = d.buffer<double>("fp_u_mu", 1);
    auto rho_init = d.buffer<double>("fp_u_rho_init", nn * 4);
    auto rho_hist = d.buffer<double>("fp_u_rho_r", size_t(max_loop + 1) * nn * 4);
    auto v_hist = d.buffer<double>("fp_u_v", size_t(max_loop) * nn * F);
    auto chi_hist = d.buffer<double>("fp_u_chi", size_t(max_loop + 1) * nn);
    auto v_pre = d.buffer<double>("fp_u_v_pre", nn * F);
    auto U = d.buffer<double>("fp_u_U", nn * 4);
    auto A = model.nonlinear ? d.buffer<double>("fp_u_A", nn * 4 * F) : d.working<double>("fp_A");
    double* current = d.buffer<double>("fp_u_rho_a", nn * 4);
    double* previous = d.buffer<double>("fp_u_rho_b", nn * 4);
    auto scalars = d.buffer<double>("fp_u_scalars", 4);
    const double* rho0 = d.working<double>("fp_rho0");
    const double* phi = d.working<double>("fp_phi");
    const double* norms = d.working<double>("fp_norms");
    const int grid4 = fp_solver::grid_of(nn * 4);
    double mu = charge ? (fp_is_nan(fermi_level_start) ? model.fermi_level_offset : fermi_level_start) : fermi_level;
    auto set_mu = [&] {
        check(cudaMemcpyAsync(mu_device, &mu, sizeof(double), cudaMemcpyHostToDevice, stream), "upload loop mu");
    };
    auto read = [&](int count) {
        std::array<double, 4> host{};
        check(cudaMemcpyAsync(host.data(), scalars, count * sizeof(double), cudaMemcpyDeviceToHost, stream),
              "read loop scalars");
        check(cudaStreamSynchronize(stream), "complete loop step");
        return host;
    };
    auto block = [&](const double* v) { update_block_device(v, U, model.nonlinear ? A : nullptr); };
    if (N) {
        if (local_guess)
            check(cudaMemcpyAsync(rho_init, rho0, nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice, stream), "rho^0");
        else
            check(cudaMemcpyAsync(rho_init, d.given_density.data(), nn * 4 * sizeof(double), cudaMemcpyHostToDevice,
                                  stream), "upload rho^0");
        check(cudaMemcpyAsync(previous, rho_init, nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice, stream), "rho^0");
    }
    set_mu();
    // rho_r^0: the pre-loop response at v(rho^0, mu_0) and the first renormalisation (constant charge).
    if (charge and N) {
        features_device(rho_init, mu_device, v_pre);
        block(v_pre);
        fp_cuda::onsite_response<<<(N + 127) / 128, 128, 0, stream>>>(N, F, A, phi, norms, chi_hist);
        reduce.dot(nn, chi_hist, nullptr, scalars + 1);
        reduce.strided(nn, 4, 0, rho_init, scalars + 0);
        const auto s = read(2);
        u.chi_total.push_back(s[1]);
        u.Q0 = s[0];
        fp_cuda::renormalise<<<grid4, 256, 0, stream>>>(N, rho_init, chi_hist, s[1], total_charge - s[0], d.all_fixed,
                                                        rho_hist);
    } else if (N) {
        check(cudaMemcpyAsync(rho_hist, rho_init, nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice, stream), "rho^0");
    }
    std::string status = "max_steps_reached";
    double final_change = std::numeric_limits<double>::infinity();
    for (int k = 0; k < max_loop and N; ++k) {
        const double* rho_r = rho_hist + size_t(k) * nn * 4;
        double* v = v_hist + size_t(k) * nn * F;
        double* chi = chi_hist + size_t(k + 1) * nn;
        features_device(rho_r, mu_device, v);
        block(v);
        fp_cuda::mix_density<<<grid4, 256, 0, stream>>>(N, rho_r, rho0, U, alpha, current);
        reduce.strided(nn, 4, 0, current, scalars + 0);
        reduce.absdiff(nn * 4, current, previous, scalars + 2);
        if (charge) {
            fp_cuda::onsite_response<<<(N + 127) / 128, 128, 0, stream>>>(N, F, A, phi, norms, chi);
            reduce.dot(nn, chi, nullptr, scalars + 1);
        }
        const auto s = read(3);
        const double Qk = s[0], chi_T = s[1], change = s[2] / double(nn * 4);
        std::swap(current, previous);  // previous = rho^{k+1}
        u.mu.push_back(mu);
        u.Q.push_back(Qk);
        u.change.push_back(change);
        u.steps = k + 1;
        final_change = change;
        double* next = rho_hist + size_t(k + 1) * nn * 4;
        int updated = 0, clamp = 0, branch = 0;
        double dmu = 0.0;
        bool stop = false;
        if (charge) {
            u.chi_total.push_back(chi_T);
            fp_cuda::renormalise<<<grid4, 256, 0, stream>>>(N, previous, chi, chi_T, total_charge - Qk, d.all_fixed, next);
            if (early_stop and change < loop_tol and std::fabs(Qk - total_charge) < 1e-3) {
                status = "converged";
                stop = true;
            } else {
                const bool diverged = early_stop and (std::fabs(Qk) > 10.0 or change > 5.0);
                if (diverged) status = "diverged";
                if (d.all_fixed) {
                    dmu = 0.0;
                    branch = 0;
                } else if (std::fabs(chi_T) < 1e-6) {
                    dmu = -1.0;  // mace-tools: -sign(safe_delta_Q) with safe_delta_Q = 1
                    branch = 1;
                } else {
                    dmu = (total_charge - Qk) / chi_T;
                    branch = 2;
                }
                updated = 1;
                if (diverged or k == max_loop - 1) {
                    mu += dmu;
                    stop = true;
                } else {
                    const double clamped = std::clamp(dmu, -1.0, 1.0);
                    clamp = clamped != dmu;
                    mu += clamped;
                    set_mu();
                }
            }
        } else {
            check(cudaMemcpyAsync(next, previous, nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice, stream),
                  "next loop density");
            if (early_stop and change < loop_tol) {
                status = "converged";
                stop = true;
            } else if (early_stop and (std::fabs(Qk) > 10.0 or change > 1.0)) {
                status = "diverged";
                stop = true;
            }
        }
        u.dmu_raw.push_back(updated ? dmu : 0.0);
        u.mu_updated.push_back(updated);
        u.clamp_active.push_back(clamp);
        u.branch.push_back(branch);
        if (stop) break;
    }
    u.status = status;
    u.mu_out = mu;
    // Outputs into fp_y (rho_out, mu_out) and fp_v (v_out), then the energy.
    double* y = d.buffer<double>("fp_y", n);
    auto v_out = d.buffer<double>("fp_v", nn * F);
    if (N) {
        check(cudaMemcpyAsync(y, previous, nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice, stream), "rho_out");
        check(cudaMemcpyAsync(v_out, v_hist + size_t(u.steps - 1) * nn * F, nn * F * sizeof(double),
                              cudaMemcpyDeviceToDevice, stream), "v_out");
    }
    if (charge) check(cudaMemcpyAsync(y + nn * 4, &mu, sizeof(double), cudaMemcpyHostToDevice, stream), "mu_out");
    check(cudaStreamSynchronize(stream), "complete unrolled loop");
    d.at_solution = false;  // fp_U / fp_A_lin are not linearised at fp_y
    d.linearised = false;
    d.solve_ensemble = ensemble;
    result.status = status;
    result.converged = status == "converged";
    result.scf_steps = u.steps;
    result.final_avg_abs_change = final_change;
    result.start = local_guess ? "local_guess" : "given";
    result.seconds_solve = seconds_since(start);
    const auto energy_start = Clock::now();
    energy_device(y);
    result.seconds_energy = seconds_since(energy_start);
    u.valid = true;
    has_solution = true;
}

void MACEFixedPointCuda::set_initial_density(std::span<const double> rho)
{
    for (double x : rho)
        if (not fp_is_finite(x)) throw std::invalid_argument("MACEFixedPointCuda: initial density must be finite");
    device->given_density.assign(rho.begin(), rho.end());
}

FixedPointUnrolledHistory MACEFixedPointCuda::unrolled_history() const
{
    return fp_cuda_errors([&] {
        const auto& d = *device;
        const auto& u = d.unrolled;
        if (not u.valid) throw std::runtime_error("MACEFixedPointCuda: no unrolled solve to report");
        const size_t nn = num_nodes, F = model.num_features, steps = u.steps;
        const bool charge = ensemble == "charge";
        FixedPointUnrolledHistory h;
        h.steps = u.steps;
        h.mixing = u.alpha;
        h.scf_tolerance = u.tol;
        h.num_scf_steps = u.num_scf_steps;
        h.status = u.status;
        h.rho_init = d.fetch(d.working<double>("fp_u_rho_init"), nn * 4);
        h.rho_r = d.fetch(d.working<double>("fp_u_rho_r"), steps * nn * 4);
        h.features = d.fetch(d.working<double>("fp_u_v"), steps * nn * F);
        if (charge) h.chi = d.fetch(d.working<double>("fp_u_chi"), (steps + 1) * nn);
        h.chi_total = u.chi_total;
        h.mu = u.mu;
        h.total_charge = u.Q;
        h.change = u.change;
        h.delta_mu_raw = u.dmu_raw;
        h.mu_updated = u.mu_updated;
        h.clamp_active = u.clamp_active;
        h.mu_branch = u.branch;
        h.mu_out = u.mu_out;
        return h;
    });
}

void MACEFixedPointCuda::solve()
{
    fp_cuda_errors([&] {
        if (not has_fixed_point_local) throw std::runtime_error("MACEFixedPointCuda: compute the local part first");
        auto& d = *device;
        if (not d.has_structure or d.positions.size() != size_t(num_nodes) * 3)
            throw std::runtime_error("MACEFixedPointCuda: call set_structure for this structure first");
        if (d.built_spacing != mesh_spacing or d.built_order != mesh_order)
            throw std::runtime_error("MACEFixedPointCuda: mesh_spacing / mesh_order changed: call set_structure again");
        if (ensemble != "charge" and ensemble != "fermi")
            throw std::invalid_argument("MACEFixedPointCuda: ensemble must be charge or fermi");
        if (not (tol > 0) or gmres_restart < 1 or max_iterations < 1 or max_newton < 1)
            throw std::invalid_argument("MACEFixedPointCuda: tol > 0, gmres_restart, max_iterations, max_newton >= 1");
        if (not (damped_start_mixing > 0 and damped_start_mixing <= 1))
            throw std::invalid_argument("MACEFixedPointCuda: damped_start_mixing must satisfy 0 < mixing <= 1");
        if (solver != "gmres" and solver != "unrolled")
            throw std::invalid_argument("MACEFixedPointCuda: solver must be gmres or unrolled");
        d.active();
        d.unrolled.valid = false;
        if (solver == "unrolled") {
            solve_unrolled();
            return 0;
        }
        const auto start = Clock::now();
        const int N = num_nodes;
        const size_t nn = N, n = unknowns();
        const bool charge = ensemble == "charge";
        const auto stream = d.stream;
        has_solution = false;
        has_forces = false;
        result = FixedPointSolveResult{};
        result.ensemble = ensemble;
        const double mu_start = fp_is_nan(fermi_level_start) ? model.fermi_level_offset : fermi_level_start;
        auto mu_fixed = d.buffer<double>("fp_mu_fixed", 1);
        check(cudaMemcpyAsync(mu_fixed, &fermi_level, sizeof(double), cudaMemcpyHostToDevice, stream), "upload Fermi level");
        // Cold start y = (rho0, mu_start) and its residual (the convergence scale).
        double* y = d.buffer<double>("fp_y", n);
        double* y_trial = d.buffer<double>("fp_y_trial", n);
        double* r = d.buffer<double>("fp_r", n);
        double* r_trial = d.buffer<double>("fp_r_trial", n);
        auto warm = d.buffer<double>("fp_y_warm", n);
        auto delta = d.buffer<double>("fp_delta", n);
        auto b = d.buffer<double>("fp_b", n);
        check(cudaMemcpyAsync(y, d.working<double>("fp_rho0"), nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice, stream),
              "cold start density");
        if (charge) check(cudaMemcpyAsync(y + nn * 4, &mu_start, sizeof(double), cudaMemcpyHostToDevice, stream),
                          "cold start mu");
        residual_device(y, r);
        const double cold = norm_device(r, n);
        result.cold_residual_norm = cold;
        const bool use_warm = warm_start and d.warm_valid and d.warm_unknowns == n and d.solve_ensemble == ensemble;
        const auto problem = warm_problem(ensemble, total_charge, fermi_level, d.field, fixed_charge_mask);
        const int damped = damped_start_steps >= 0 ? damped_start_steps : (model.nonlinear ? 10 : 0);
        // Absolute target, relative to the cold residual, with a floor for a (near) exact cold start.
        const double target = std::max(tol * cold, 1e-14 * (1.0 + cold));
        const double final_gmres = 0.5 * target;
        constexpr double eta_max = 0.1, gamma = 0.9;
        int total_iterations = 0;
        if (gmres_restart > 4096) throw std::invalid_argument("MACEFixedPointCuda: gmres_restart must be <= 4096");
        fp_solver::GMRESWorkspace ws;
        ws.basis = d.buffer<double>("fp_gmres_basis", size_t(gmres_restart + 1) * n);
        ws.w = d.buffer<double>("fp_gmres_w", n);
        ws.h = d.buffer<double>("fp_gmres_h", size_t(gmres_restart) + 2);
        ws.h2 = d.buffer<double>("fp_gmres_h2", size_t(gmres_restart) + 2);
        ws.y = d.buffer<double>("fp_gmres_y", size_t(gmres_restart));
        ws.scalar = d.buffer<double>("fp_gmres_scalar", 1);
        const fp_solver::Reducer reduce{d.buffer<double>("fp_partials", fp_solver::kBlocks), stream};
        if (krylov_precision != "float64" and krylov_precision != "float32")
            throw std::invalid_argument("MACEFixedPointCuda: krylov_precision must be float64 or float32");
        const bool single = krylov_precision == "float32";
        if (single and not (krylov_single_floor > 0 and krylov_single_floor < 1))
            throw std::invalid_argument("MACEFixedPointCuda: krylov_single_floor must be in (0, 1)");
        const fp_solver::DeviceApply apply = [&](const double* in, double* out) { jacobian_device(in, out, single); };
        // Newton from the iterate in y (residual r, norm); returns the status. y and r may be swapped.
        double norm = 0.0;
        auto newton = [&]() -> std::string {
            total_iterations = 0;  // each start (warm, damped, cold) gets the full GMRES budget
            norm = norm_device(r, n);
            double eta = eta_max;
            for (int step = 0;; ++step) {
                if (not fp_is_finite(norm)) return "newton_failed";
                if (norm <= target) return "converged";
                if (step >= max_newton) return "max_newton";
                if (total_iterations >= max_iterations) return "max_iterations";
                double gmres_target = model.nonlinear ? std::max(eta * norm, final_gmres) : final_gmres;
                if (single) gmres_target = std::max(gmres_target, krylov_single_floor * norm);
                fp_solver::axpby<<<fp_solver::grid_of(n), 256, 0, stream>>>(n, -1.0, r, 0.0, b);
                check(cudaMemsetAsync(delta, 0, n * sizeof(double), stream), "clear Newton step");
                const auto gm = fp_solver::gmres(apply, b, delta, true, n, gmres_target, gmres_restart,
                                                 max_iterations - total_iterations, ws, reduce, d.blas, stream);
                total_iterations += gm.iterations;
                result.gmres_iterations.push_back(gm.iterations);
                // Backtracking on |r| (halve the step up to 5 times).
                double t = 1.0, trial = 0.0;
                bool accepted = false;
                for (int attempt = 0; attempt <= 5; ++attempt) {
                    fp_solver::add_scaled<<<fp_solver::grid_of(n), 256, 0, stream>>>(n, y, t, delta, y_trial);
                    residual_device(y_trial, r_trial);
                    trial = norm_device(r_trial, n);
                    if (fp_is_finite(trial) and (trial < norm or trial <= target)) {
                        accepted = true;
                        break;
                    }
                    t *= 0.5;
                    ++result.backtracks;
                }
                ++result.newton_steps;
                if (not accepted) {
                    residual_device(y, r);  // restore v, U and A at the last accepted iterate
                    return "newton_failed";
                }
                std::swap(y, y_trial);
                std::swap(r, r_trial);
                // Eisenstat-Walker choice 2 (gamma 0.9, exponent 2) with the safeguard, eta <= eta_max.
                double next = gamma * (trial / norm) * (trial / norm);
                if (gamma * eta * eta > 0.1) next = std::max(next, gamma * eta * eta);
                eta = std::min(next, eta_max);
                norm = trial;
            }
        };
        auto cold_start = [&] {
            check(cudaMemcpyAsync(y, d.working<double>("fp_rho0"), nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice,
                                  stream), "cold start density");
            if (charge) check(cudaMemcpyAsync(y + nn * 4, &mu_start, sizeof(double), cudaMemcpyHostToDevice, stream),
                              "cold start mu");
            residual_device(y, r);
        };
        // Starts in order: warm (if valid), damped (non-linear family), cold. A start that fails (or a diverged /
        // worse-than-cold damped start) falls back to the next one.
        std::vector<std::string> starts;
        if (use_warm) starts.push_back("warm");
        if (damped > 0) starts.push_back("damped");
        starts.push_back("cold");
        for (size_t attempt = 0; attempt < starts.size(); ++attempt) {
            const auto& kind = starts[attempt];
            if (kind == "warm") {
                result.warm_order = warm_extrapolation_order >= 0
                    ? history_guess(d, d.y_history, y, n, warm_extrapolation_order, problem) : -2;
                if (result.warm_order == -2) {
                    check(cudaMemcpyAsync(y, warm, n * sizeof(double), cudaMemcpyDeviceToDevice, stream), "warm start");
                    result.warm_order = -1;
                }
                residual_device(y, r);
            } else if (kind == "damped") {
                bool diverged = false;
                result.damped_steps = damped_loop_device(damped_start_mixing, damped + 1, 1e-14, y, &diverged);
                residual_device(y, r);
                const double start_norm = norm_device(r, n);
                if (diverged or not fp_is_finite(start_norm) or start_norm > cold) {
                    result.start_fallbacks.push_back(diverged ? "damped start diverged" : "damped start worse than cold");
                    continue;
                }
            } else if (attempt > 0) {
                cold_start();  // the first attempt already holds the cold start and its residual
            }
            result.start = kind;
            result.start_residual_norm = norm_device(r, n);
            result.status = newton();
            if (result.status == "converged") break;
            if (attempt + 1 < starts.size()) result.start_fallbacks.push_back(kind + " start: " + result.status);
        }
        result.converged = result.status == "converged";
        d.at_solution = true;
        result.residual_norm = norm;
        // Keep the solution in fp_y (the pointers may have been swapped).
        if (y != d.working<double>("fp_y")) {
            check(cudaMemcpyAsync(d.working<double>("fp_y"), y, n * sizeof(double), cudaMemcpyDeviceToDevice, stream),
                  "store solution");
            check(cudaMemcpyAsync(d.working<double>("fp_r"), r, n * sizeof(double), cudaMemcpyDeviceToDevice, stream),
                  "store residual");
        }
        y = d.working<double>("fp_y");
        check(cudaMemcpyAsync(warm, y, n * sizeof(double), cudaMemcpyDeviceToDevice, stream), "keep warm start");
        if (result.converged and warm_extrapolation_order >= 0)
            history_push(d, d.y_history, y, n, warm_extrapolation_order, d.positions, problem);
        else
            d.y_history.slots.clear();
        d.warm_valid = result.converged;
        d.warm_unknowns = n;
        d.solve_ensemble = ensemble;
        check(cudaStreamSynchronize(stream), "complete fixed-point solve");
        result.seconds_solve = seconds_since(start);
        const auto energy_start = Clock::now();
        energy_device(y);
        result.seconds_energy = seconds_since(energy_start);
        has_solution = true;
        return 0;
    });
}

// Energy at y (section 3.4): E = E_bb + E_le + E_coulomb + E_slab + E . P; fp_v holds v(y) (the last residual).
void MACEFixedPointCuda::energy_device(const double* y)
{
    auto& d = *device;
    const int N = num_nodes, F = model.num_features, C = num_channels;
    const size_t nn = N;
    const auto stream = d.stream;
    const fp_solver::Reducer reduce{d.buffer<double>("fp_partials", fp_solver::kBlocks), stream};
    auto scalars = d.buffer<double>("fp_energy_scalars", 2);
    check(cudaMemsetAsync(scalars, 0, 2 * sizeof(double), stream), "clear energy scalars");
    // Local electron energy.
    d.electron_adjoint_ready = false;
    if (model.include_electron and N) {
        auto e = d.buffer<double>("fp_electron_energies", nn);
        const double* v = d.working<double>("fp_v");
        const double* rho0 = d.working<double>("fp_rho0");
        with_channels(C, [&](auto width) {
            constexpr int W = decltype(width)::value;
            if (model.electron_type == "OneBodyMLPFieldReadout" and d.fuse_electron_reverse) {
                fp_cuda::electron_mlpfield_reverse<W><<<N, W, fp_cuda::shared_bytes(fp_cuda::electron_mlpfield_reverse<W>, fp_cuda::electron_mlpfield_reverse_shared<W>), stream>>>(N, F, d.working<float>("H2"), y, rho0, v,
                    d.parameter<double>("fp.el.q"), d.parameter<double>("fp.el.q_bias"), d.parameter<double>("fp.el.v"),
                    d.parameter<double>("fp.el.v_bias"), d.parameter<double>("fp.el.dot_q"),
                    d.parameter<double>("fp.el.dot_v"), d.working<double>("fp_el_dot_q_t"),
                    d.working<double>("fp_el_dot_v_t"), d.electron_mlp, d.buffer<double>("fp_f_rho_le", nn * 4),
                    d.buffer<double>("fp_f_v_le", nn * F), d.buffer<double>("fp_f_H2_le", nn * 4 * C), e);
                d.electron_adjoint_ready = true;
            } else if (model.electron_type == "OneBodyMLPFieldReadout")
                fp_cuda::electron_mlpfield<W><<<N, W, 0, stream>>>(N, F, d.working<float>("H2"), y, rho0, v,
                    d.parameter<double>("fp.el.q"), d.parameter<double>("fp.el.q_bias"), d.parameter<double>("fp.el.v"),
                    d.parameter<double>("fp.el.v_bias"), d.parameter<double>("fp.el.dot_q"),
                    d.parameter<double>("fp.el.dot_v"), d.electron_mlp, e);
            else
                fp_cuda::electron_smoothdev<W><<<N, W, 0, stream>>>(N, d.working<int>("node_types"), d.working<float>("H2"),
                    y, rho0, d.parameter<double>("fp.el.scale"), model.el_has_scale, model.el_scale_clamp,
                    d.parameter<double>("fp.el.up_q"), d.parameter<double>("fp.el.nf"), d.parameter<double>("fp.el.nf_bias"),
                    d.parameter<double>("fp.el.tp"), d.parameter<double>("fp.el.scalar"),
                    d.parameter<double>("fp.el.scalar_bias"), d.electron_mlp, model.el_gate_epsilon, model.el_gate_offset, e);
        });
        check(cudaGetLastError(), "launch electron energy");
        reduce.dot(nn, e, nullptr, scalars + 0);
    }
    // Coulomb energy (LSCCudaMesh, as MACEVQCuda's mesh path) with its density and position gradients kept for the
    // force pass.
    auto gradient = d.buffer<double>("fp_coulomb_density_gradient", nn * 4);
    auto position_gradient = d.buffer<double>("fp_coulomb_position_gradient", nn * 3);
    auto strain = d.buffer<double>("fp_coulomb_strain", 9);
    check(cudaMemsetAsync(strain, 0, 9 * sizeof(double), stream), "clear Coulomb strain");
    if (N) {
        check(cudaMemsetAsync(gradient, 0, nn * 4 * sizeof(double), stream), "clear Coulomb gradient");
        check(cudaMemsetAsync(position_gradient, 0, nn * 3 * sizeof(double), stream), "clear Coulomb position gradient");
        d.coulomb_mesh->evaluate({nn, d.working<double>("fp_positions"), y, d.coulomb_context, stream},
                                 {scalars + 1, gradient, position_gradient, strain});
    }
    std::array<double, 2> host{};
    check(cudaMemcpyAsync(host.data(), scalars, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream), "read energies");
    result.density = d.fetch(y, nn * 4);
    result.local_density = d.fetch(d.working<double>("fp_rho0"), nn * 4);
    result.features = diagnostics ? d.fetch(d.working<double>("fp_v"), nn * F) : std::vector<double>{};
    result.fermi_level = ensemble == "charge" ? d.fetch(y + nn * 4, 1)[0] : fermi_level;
    result.electron_energy = host[0];
    result.electrostatic_energy = host[1];
    result.dipole = {};
    constexpr int cartesian[3] = {3, 1, 2};
    for (size_t i = 0; i < nn; ++i)
        for (int c = 0; c < 3; ++c)
            result.dipole[c] += result.density[4 * i] * d.positions[3 * i + c] + result.density[4 * i + cartesian[c]];
    result.field_energy = d.field[0] * result.dipole[0] + d.field[1] * result.dipole[1] + d.field[2] * result.dipole[2];
    result.slab_energy = d.slab ? 0.5 * d.electrostatic.field_constant * result.dipole[2] * result.dipole[2] / d.volume : 0.0;
    result.local_energy = local_energy;
    result.energy = local_energy + result.electron_energy + result.electrostatic_energy + result.slab_energy
                    + result.field_energy;
    if (not fp_is_finite(result.energy)) throw std::runtime_error("MACEFixedPointCuda: non-finite energy");
}

double MACEFixedPointCuda::compute_energy(std::span<const int> types, std::span<const int> senders,
                                          std::span<const int> receivers, std::span<const double> vectors,
                                          std::span<const double> positions, const std::array<double, 9>& cell,
                                          const std::array<bool, 3>& pbc, const std::array<double, 3>& external_field)
{
    compute_local(types, senders, receivers, vectors);
    set_structure(positions, cell, pbc, external_field);
    solve();
    return result.energy;
}

// ---- Test entries ----
std::vector<double> MACEFixedPointCuda::residual_host(std::span<const double> y)
{
    return fp_cuda_errors([&] {
        auto& d = *device;
        if (not d.has_structure) throw std::runtime_error("MACEFixedPointCuda: call set_structure first");
        d.active();
        const size_t n = unknowns();
        if (y.size() != n) throw std::invalid_argument("MACEFixedPointCuda: residual: expected y[4N (+1)]");
        auto mu_fixed = d.buffer<double>("fp_mu_fixed", 1);
        check(cudaMemcpyAsync(mu_fixed, &fermi_level, sizeof(double), cudaMemcpyHostToDevice, d.stream), "upload Fermi level");
        auto yd = d.buffer<double>("fp_test_y", n);
        auto rd = d.buffer<double>("fp_test_r", n);
        check(cudaMemcpyAsync(yd, y.data(), y.size_bytes(), cudaMemcpyHostToDevice, d.stream), "upload y");
        residual_device(yd, rd);
        return d.fetch(rd, n);
    });
}

std::vector<double> MACEFixedPointCuda::jacobian_vector_host(std::span<const double> w)
{
    return fp_cuda_errors([&] {
        auto& d = *device;
        if (not d.linearised) throw std::runtime_error("MACEFixedPointCuda: evaluate the residual first");
        d.active();
        const size_t n = unknowns();
        if (w.size() != n) throw std::invalid_argument("MACEFixedPointCuda: expected w[4N (+1)]");
        auto wd = d.buffer<double>("fp_test_w", n);
        auto od = d.buffer<double>("fp_test_out", n);
        check(cudaMemcpyAsync(wd, w.data(), w.size_bytes(), cudaMemcpyHostToDevice, d.stream), "upload w");
        jacobian_device(wd, od);
        return d.fetch(od, n);
    });
}

std::vector<double> MACEFixedPointCuda::jacobian_transpose_vector_host(std::span<const double> lambda)
{
    return fp_cuda_errors([&] {
        auto& d = *device;
        if (not d.linearised) throw std::runtime_error("MACEFixedPointCuda: evaluate the residual first");
        d.active();
        const size_t n = unknowns();
        if (lambda.size() != n) throw std::invalid_argument("MACEFixedPointCuda: expected lambda[4N (+1)]");
        auto wd = d.buffer<double>("fp_test_w", n);
        auto od = d.buffer<double>("fp_test_out", n);
        check(cudaMemcpyAsync(wd, lambda.data(), lambda.size_bytes(), cudaMemcpyHostToDevice, d.stream), "upload lambda");
        jacobian_transpose_device(wd, od);
        return d.fetch(od, n);
    });
}

std::vector<double> MACEFixedPointCuda::features_host(std::span<const double> rho, double mu)
{
    return fp_cuda_errors([&] {
        auto& d = *device;
        if (not d.has_structure) throw std::runtime_error("MACEFixedPointCuda: call set_structure first");
        d.active();
        const size_t nn = num_nodes, F = model.num_features;
        if (rho.size() != nn * 4) throw std::invalid_argument("MACEFixedPointCuda: expected rho[N][4]");
        auto rd = d.buffer<double>("fp_test_rho", nn * 4);
        auto mud = d.buffer<double>("fp_test_mu", 1);
        auto vd = d.buffer<double>("fp_test_v", nn * F);
        check(cudaMemcpyAsync(rd, rho.data(), rho.size_bytes(), cudaMemcpyHostToDevice, d.stream), "upload rho");
        check(cudaMemcpyAsync(mud, &mu, sizeof(double), cudaMemcpyHostToDevice, d.stream), "upload mu");
        features_device(rd, mud, vd);
        return d.fetch(vd, nn * F);
    });
}

std::vector<double> MACEFixedPointCuda::electron_energies_host(std::span<const double> rho, std::span<const double> v)
{
    return fp_cuda_errors([&] {
        if (not has_fixed_point_local) throw std::runtime_error("MACEFixedPointCuda: compute the local part first");
        auto& d = *device;
        d.active();
        const int N = num_nodes, F = model.num_features, C = num_channels;
        const size_t nn = N;
        if (rho.size() != nn * 4 or v.size() != nn * F)
            throw std::invalid_argument("MACEFixedPointCuda: expected rho[N][4] and v[N][F]");
        if (not model.include_electron) return std::vector<double>(nn, 0.0);
        auto rd = d.buffer<double>("fp_test_rho", nn * 4);
        auto vd = d.buffer<double>("fp_test_v", nn * F);
        auto e = d.buffer<double>("fp_test_e", nn);
        check(cudaMemcpyAsync(rd, rho.data(), rho.size_bytes(), cudaMemcpyHostToDevice, d.stream), "upload rho");
        check(cudaMemcpyAsync(vd, v.data(), v.size_bytes(), cudaMemcpyHostToDevice, d.stream), "upload v");
        const double* rho0 = d.working<double>("fp_rho0");
        if (N) with_channels(C, [&](auto width) {
            constexpr int W = decltype(width)::value;
            if (model.electron_type == "OneBodyMLPFieldReadout")
                fp_cuda::electron_mlpfield<W><<<N, W, 0, d.stream>>>(N, F, d.working<float>("H2"), rd, rho0, vd,
                    d.parameter<double>("fp.el.q"), d.parameter<double>("fp.el.q_bias"), d.parameter<double>("fp.el.v"),
                    d.parameter<double>("fp.el.v_bias"), d.parameter<double>("fp.el.dot_q"),
                    d.parameter<double>("fp.el.dot_v"), d.electron_mlp, e);
            else
                fp_cuda::electron_smoothdev<W><<<N, W, 0, d.stream>>>(N, d.working<int>("node_types"),
                    d.working<float>("H2"), rd, rho0, d.parameter<double>("fp.el.scale"), model.el_has_scale,
                    model.el_scale_clamp, d.parameter<double>("fp.el.up_q"), d.parameter<double>("fp.el.nf"),
                    d.parameter<double>("fp.el.nf_bias"), d.parameter<double>("fp.el.tp"),
                    d.parameter<double>("fp.el.scalar"), d.parameter<double>("fp.el.scalar_bias"), d.electron_mlp,
                    model.el_gate_epsilon, model.el_gate_offset, e);
        });
        check(cudaGetLastError(), "launch electron energy");
        return d.fetch(e, nn);
    });
}

std::array<double, 3> MACEFixedPointCuda::electrostatics_host(std::span<const double> rho)
{
    return fp_cuda_errors([&] {
        auto& d = *device;
        if (not d.has_structure) throw std::runtime_error("MACEFixedPointCuda: call set_structure first");
        d.active();
        const size_t nn = num_nodes;
        if (rho.size() != nn * 4) throw std::invalid_argument("MACEFixedPointCuda: expected rho[N][4]");
        auto rd = d.buffer<double>("fp_test_rho", nn * 4);
        auto energy = d.buffer<double>("fp_test_energy", 1);
        auto gradient = d.buffer<double>("fp_test_gradient", nn * 4);
        auto position_gradient = d.buffer<double>("fp_test_position_gradient", nn * 3);
        auto strain = d.buffer<double>("fp_test_strain", 9);
        check(cudaMemsetAsync(energy, 0, sizeof(double), d.stream), "clear energy");
        check(cudaMemsetAsync(strain, 0, 9 * sizeof(double), d.stream), "clear strain");
        if (nn) {
            check(cudaMemcpyAsync(rd, rho.data(), rho.size_bytes(), cudaMemcpyHostToDevice, d.stream), "upload rho");
            check(cudaMemsetAsync(gradient, 0, nn * 4 * sizeof(double), d.stream), "clear gradient");
            check(cudaMemsetAsync(position_gradient, 0, nn * 3 * sizeof(double), d.stream), "clear position gradient");
            d.coulomb_mesh->evaluate({nn, d.working<double>("fp_positions"), rd, d.coulomb_context, d.stream},
                                     {energy, gradient, position_gradient, strain});
        }
        const double coulomb = d.fetch(energy, 1)[0];
        std::array<double, 3> dipole{};
        constexpr int cartesian[3] = {3, 1, 2};
        for (size_t i = 0; i < nn; ++i)
            for (int c = 0; c < 3; ++c) dipole[c] += rho[4 * i] * d.positions[3 * i + c] + rho[4 * i + cartesian[c]];
        const double slab = d.slab ? 0.5 * d.electrostatic.field_constant * dipole[2] * dipole[2] / d.volume : 0.0;
        const double field = d.field[0] * dipole[0] + d.field[1] * dipole[1] + d.field[2] * dipole[2];
        return std::array<double, 3>{coulomb, slab, field};
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Adjoint forces (port plan section 3.5)
// ---------------------------------------------------------------------------------------------------------------
// out (rows x C) = in (rows x C) W (transpose: W^T), W = the float64 copy "<weight>" (row-major [in][out]).
void MACEFixedPointCuda::gemm64(const std::string& weight, int rows, const double* in, double* out, double beta,
                                bool transpose)
{
    auto& d = *device;
    if (rows == 0) return;
    const int C = num_channels;
    const double one = 1.0;
    check(cublasSetStream(d.blas, d.stream), "set cuBLAS stream");
    if (gemm32_active) {  // float32 product (stage 13): in -> float, SGEMM with the float32 weight copy, back to double
        const size_t count = size_t(rows) * C;
        const std::string name32 = weight.substr(0, weight.rfind(".w64.")) + ".w32." + weight.substr(weight.size() - 1);
        auto in32 = d.buffer<float>("fp_gemm32_in", count), out32 = d.buffer<float>("fp_gemm32_out", count);
        const int grid = fp_solver::grid_of(count);
        fp_cuda::to_float<<<grid, 256, 0, d.stream>>>(count, in, in32, false);
        const float onef = 1.f, zerof = 0.f;
        check(cublasSgemm(d.blas, transpose ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, C, rows, C, &onef,
                          d.parameter<float>(name32), C, in32, C, &zerof, out32, C), "FP32 fixed-point reverse map");
        fp_cuda::accumulate_float<<<grid, 256, 0, d.stream>>>(count, out32, beta, out);
        check(cudaGetLastError(), "float32 reverse map");
        return;
    }
    check(cublasDgemm(d.blas, transpose ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, C, rows, C, &one,
                      d.parameter<double>(weight), C, in, C, &beta, out, C), "FP64 fixed-point reverse map");
}

// Hidden layout (both l): out = in W_l^T per l (the reverse of fp_linear), float64.
void MACEFixedPointCuda::linear_t64(const std::string& name, const double* in, double* out, double beta)
{
    const int N = num_nodes, C = num_channels;
    gemm64(name + ".w64.0", N, in, out, beta, true);
    gemm64(name + ".w64.1", 3 * N, in + size_t(N) * C, out + size_t(N) * C, beta, true);
}

// xbar = (dU/dx)^T ubar at v (default fp_v, the solution), all double; ubar [N][4] already carries the mask rows D.
void MACEFixedPointCuda::update_block_reverse_x(const double* ubar, double* xbar, const double* v_in)
{
    auto& d = *device;
    const int N = num_nodes, C = num_channels, F = model.num_features;
    const size_t nn = N, hidden = nn * 4 * C, nc = nn * C;
    const auto stream = d.stream;
    const int grid_h = fp_solver::grid_of(hidden), grid_nc = fp_solver::grid_of(nc);
    const auto types = d.working<int>("node_types");
    const double* v = v_in ? v_in : d.working<double>("fp_v");
    // double copies of x and L x (head_precision network keeps them in float)
    auto as_double = [&](const char* name, const char* copy) -> const double* {
        if (d.local_double) return d.working<double>(name);
        auto out = d.buffer<double>(copy, hidden);
        fp_cuda::convert<<<grid_h, 256, 0, stream>>>(hidden, d.working<float>(name), out);
        return out;
    };
    const double* x = as_double("fp_x", "fp_rev_x64");
    const double* Lx = as_double("fp_Lx", "fp_rev_Lx64");
    auto g = d.buffer<double>("fp_rev_g", 2 * nc);
    auto gbar = d.buffer<double>("fp_rev_gbar", 2 * nc);
    auto newbar = d.buffer<double>("fp_rev_newbar", hidden);
    auto sbar_to_s = d.buffer<double>("fp_rev_sbar", nc);  // modulation input adjoint (inv or h)
    if (not model.nonlinear) {
        const double* Dm = as_double("fp_Dm", "fp_rev_Dm64");
        auto mD = d.buffer<double>("fp_rev_mD", hidden);
        auto inv = d.buffer<double>("fp_rev_inv", nc);
        auto mDbar = d.buffer<double>("fp_rev_mDbar", hidden);
        auto mbar = d.buffer<double>("fp_rev_mbar", hidden);
        fp_cuda::affine_mD<<<grid_h, 256, 0, stream>>>(N, C, F, types, Dm, d.parameter<double>("fp.P"), v, mD);
        fp_cuda::contract_lm<<<grid_nc, 256, 0, stream>>>(N, C, x, mD, inv);
        for (int l = 0; l < 2; ++l) gemm64("fp.R.w64." + std::to_string(l), N, inv, g + l * nc, 0.0, true);
        fp_cuda::select_reverse<<<grid_nc, 256, 0, stream>>>(N, C, types, ubar, d.parameter<double>("fp.select"), nullptr,
                                                             x, g, newbar, xbar, gbar);
        gemm64("fp.R.w64.0", N, gbar, sbar_to_s, 0.0, false);
        gemm64("fp.R.w64.1", N, gbar + nc, sbar_to_s, 1.0, false);
        fp_cuda::affine_back<<<grid_nc, 256, 0, stream>>>(N, C, sbar_to_s, mD, x, xbar, mDbar);
        linear_t64("fp.dot", mDbar, mbar, 0.0);
        linear_t64("fp.node", mbar, xbar, 1.0);
        check(cudaGetLastError(), "launch affine update-block reverse");
        return;
    }
    auto m = d.buffer<double>("fp_rev_m", hidden);
    auto mbar = d.buffer<double>("fp_rev_mbar", hidden);
    fp_cuda::embed_m<<<grid_h, 256, 0, stream>>>(N, C, F, types, Lx, d.parameter<double>("fp.Wz"), v, m);
    const double* h = m;  // no MLP: h = m0
    const size_t mlp_shared = size_t(d.mlp.layers + 2) * d.mlp.max_width * sizeof(double);
    auto launch_mlp = [&](const double* hbar, double* out) {
        with_channels(C, [&](auto width) {
            constexpr int W = decltype(width)::value;
            auto kernel = fp_cuda::mlp_atoms<W>;
            if (mlp_shared > 48 * 1024)
                check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(mlp_shared)),
                      "configure update MLP reverse shared memory");
            kernel<<<N, W, mlp_shared, stream>>>(N, m, d.mlp, hbar, out);
        });
    };
    if (d.mlp.layers > 0) {
        auto hbuf = d.buffer<double>("fp_rev_h", nc);
        launch_mlp(nullptr, hbuf);
        h = hbuf;
    }
    for (int l = 0; l < 2; ++l) gemm64("fp.R.w64." + std::to_string(l), N, h, g + l * nc, 0.0, true);
    fp_cuda::select_reverse<<<grid_nc, 256, 0, stream>>>(N, C, types, ubar, d.parameter<double>("fp.select"),
                                                         d.parameter<double>("fp.output_scale"), x, g, newbar, xbar, gbar);
    gemm64("fp.R.w64.0", N, gbar, sbar_to_s, 0.0, false);
    gemm64("fp.R.w64.1", N, gbar + nc, sbar_to_s, 1.0, false);
    check(cudaMemsetAsync(mbar, 0, hidden * sizeof(double), stream), "clear m adjoint");
    if (d.mlp.layers > 0) launch_mlp(sbar_to_s, mbar);  // m0bar = (dh/dm0)^T hbar
    else check(cudaMemcpyAsync(mbar, sbar_to_s, nc * sizeof(double), cudaMemcpyDeviceToDevice, stream), "h adjoint");
    // skip (uvu) reverse
    auto A1 = d.buffer<double>("fp_rev_A1", nc), A4 = d.buffer<double>("fp_rev_A4", nc);
    auto A2 = d.buffer<double>("fp_rev_A2", 3 * nc), A3 = d.buffer<double>("fp_rev_A3", 3 * nc);
    auto B1 = d.buffer<double>("fp_rev_B1", nc), B2 = d.buffer<double>("fp_rev_B2", nc);
    auto B3 = d.buffer<double>("fp_rev_B3", 3 * nc), B4 = d.buffer<double>("fp_rev_B4", 3 * nc);
    const double* m1 = m + nc;
    gemm64("fp.skipA.w64.0", N, m, A1, 0.0, true);       // W000
    gemm64("fp.skipA.w64.1", N, m, A4, 0.0, true);       // W101
    gemm64("fp.skipB.w64.0", 3 * N, m1, A2, 0.0, true);  // W011
    gemm64("fp.skipB.w64.1", 3 * N, m1, A3, 0.0, true);  // W110
    fp_cuda::skip_back<<<grid_nc, 256, 0, stream>>>(N, C, newbar, x, A1, A2, A3, A4, xbar, B1, B2, B3, B4);
    gemm64("fp.skipA.w64.0", N, B1, mbar, 1.0, false);
    gemm64("fp.skipA.w64.1", N, B2, mbar, 1.0, false);
    gemm64("fp.skipB.w64.1", 3 * N, B3, mbar + nc, 1.0, false);
    gemm64("fp.skipB.w64.0", 3 * N, B4, mbar + nc, 1.0, false);
    linear_t64("fp.node", mbar, xbar, 1.0);
    check(cudaGetLastError(), "launch non-linear update-block reverse");
}

void MACEFixedPointCuda::compute_forces()
{
    fp_cuda_errors([&] {
        if (not has_solution) throw std::runtime_error("MACEFixedPointCuda: solve first");
        auto& d = *device;
        d.active();
        const auto start = Clock::now();
        const int N = num_nodes, C = num_channels, F = model.num_features, E = num_edges;
        const size_t nn = N, n = unknowns(), hidden = nn * 4 * C, ne = E;
        const bool charge = ensemble == "charge";
        if (ensemble != result.ensemble) throw std::runtime_error("MACEFixedPointCuda: ensemble changed since solve");
        if (d.unrolled.valid) {
            compute_forces_unrolled();
            return 0;
        }
        const auto stream = d.stream;
        double* y = d.working<double>("fp_y");
        if (not d.at_solution) {  // a test entry moved the linearisation: back to the solution
            auto r = d.buffer<double>("fp_r", n);
            residual_device(y, r);
            d.at_solution = true;
            d.electron_adjoint_ready = false;  // fp_v recomputed: run the electron reverse here as before
        }
        const bool electron_fused = d.electron_adjoint_ready;  // false if a test entry moved the linearisation
        d.electron_adjoint_ready = false;
        force_result = FixedPointForceResult{};
        has_forces = false;
        const double* rho = y;
        const double* rho0 = d.working<double>("fp_rho0");
        const double* phi = d.working<double>("fp_phi");
        const double* norms = d.working<double>("fp_norms");
        const double* A = model.nonlinear ? d.working<double>("fp_A_lin") : d.working<double>("fp_A");
        const double* x = d.working<double>("fp_positions");
        const fp_solver::Reducer reduce{d.buffer<double>("fp_partials", fp_solver::kBlocks), stream};
        const int grid4 = fp_solver::grid_of(nn * 4), gridF = fp_solver::grid_of(nn * F);
        auto clear = [&](void* p, size_t bytes) {
            if (bytes) check(cudaMemsetAsync(p, 0, bytes, stream), "clear force buffer");
        };
        // 1. Electron readout reverse: dE_le / d rho, rho0, v and H2 (per-node layout).
        auto rho_le = d.buffer<double>("fp_f_rho_le", nn * 4);
        auto rho0_le = d.buffer<double>("fp_f_rho0_le", nn * 4);
        auto v_le = d.buffer<double>("fp_f_v_le", nn * F);
        auto H2_le = d.buffer<double>("fp_f_H2_le", hidden);
        auto zero_norms = d.buffer<int>("fp_f_zero_norms", 1);
        clear(rho0_le, nn * 4 * sizeof(double));
        clear(zero_norms, sizeof(int));
        if (not electron_fused) {
            clear(rho_le, nn * 4 * sizeof(double));
            clear(v_le, nn * F * sizeof(double));
            clear(H2_le, hidden * sizeof(double));
        }
        if (model.include_electron and N) {
            if (not electron_fused) with_channels(C, [&](auto width) {
                constexpr int W = decltype(width)::value;
                if (model.electron_type == "OneBodyMLPFieldReadout")
                    fp_cuda::electron_mlpfield_reverse<W><<<N, W, fp_cuda::shared_bytes(fp_cuda::electron_mlpfield_reverse<W>, fp_cuda::electron_mlpfield_reverse_shared<W>), stream>>>(N, F, d.working<float>("H2"), rho, rho0,
                        d.working<double>("fp_v"), d.parameter<double>("fp.el.q"), d.parameter<double>("fp.el.q_bias"),
                        d.parameter<double>("fp.el.v"), d.parameter<double>("fp.el.v_bias"),
                        d.parameter<double>("fp.el.dot_q"), d.parameter<double>("fp.el.dot_v"),
                        d.working<double>("fp_el_dot_q_t"), d.working<double>("fp_el_dot_v_t"), d.electron_mlp, rho_le,
                        v_le, H2_le);
                else
                    fp_cuda::electron_smoothdev_reverse<W><<<N, W, fp_cuda::shared_bytes(fp_cuda::electron_smoothdev_reverse<W>, fp_cuda::electron_smoothdev_reverse_shared<W>), stream>>>(N, d.working<int>("node_types"),
                        d.working<float>("H2"), rho, rho0, d.parameter<double>("fp.el.scale"), model.el_has_scale,
                        model.el_scale_clamp, d.parameter<double>("fp.el.up_q"), d.parameter<double>("fp.el.nf"),
                        d.parameter<double>("fp.el.nf_bias"), d.parameter<double>("fp.el.tp"),
                        d.parameter<double>("fp.el.scalar"), d.parameter<double>("fp.el.scalar_bias"), d.electron_mlp,
                        model.el_gate_epsilon, model.el_gate_offset, rho_le, H2_le, zero_norms);
            });
            check(cudaGetLastError(), "launch electron readout reverse");
            // OneBodyMLPFieldReadout uses rho + rho0 (same adjoint); SmoothDevReadout uses rho - rho0 (opposite).
            fp_solver::axpby<<<grid4, 256, 0, stream>>>(nn * 4,
                model.electron_type == "OneBodyMLPFieldReadout" ? 1.0 : -1.0, rho_le, 0.0, rho0_le);
        }
        // 2. g = dE/dy at fixed R and H; explicit position gradient (Coulomb, slab, field).
        auto g = d.buffer<double>("fp_f_g", n);
        auto position_gradient = d.buffer<double>("fp_f_position_gradient", nn * 3);
        auto t = d.buffer<double>("fp_f_t", nn * F);
        auto Gt = d.buffer<double>("fp_f_Gt", nn * 4);
        const double slab_field = d.slab ? d.electrostatic.field_constant * result.dipole[2] / d.volume : 0.0;
        if (N) {
            check(cudaMemcpyAsync(position_gradient, d.working<double>("fp_coulomb_position_gradient"),
                                  nn * 3 * sizeof(double), cudaMemcpyDeviceToDevice, stream), "seed position gradient");
            fp_cuda::feature_seed<<<gridF, 256, 0, stream>>>(N, F, nullptr, A, v_le, norms, t);  // t = v_le / norms
            d.feature_mesh->apply_transpose(t, Gt, stream);
            // g_rho = rho_le + G^T t + Coulomb density gradient, then the slab and field terms.
            fp_solver::add_scaled<<<grid4, 256, 0, stream>>>(nn * 4, rho_le, 1.0, Gt, g);
            fp_solver::axpby<<<grid4, 256, 0, stream>>>(nn * 4, 1.0, d.working<double>("fp_coulomb_density_gradient"),
                                                        1.0, g);
            fp_cuda::explicit_terms<<<(N + 127) / 128, 128, 0, stream>>>(N, x, rho,
                {d.field[0], d.field[1], d.field[2]}, slab_field, g, position_gradient);
        }
        if (charge) reduce.broadcast_dot(nn, F, t, phi, g + nn * 4);  // g_mu = sum_i phi . v_le_i / norms
        check(cudaGetLastError(), "launch dE/dy");
        // 3. Adjoint solve J^T lambda = g (absolute target adjoint_tol |g|), warm-started from the last lambda.
        auto lambda = d.buffer<double>("fp_f_lambda", n);
        const double g_norm = norm_device(g, n);
        const bool warm = warm_start_adjoint and d.lambda_unknowns == n and g_norm > 0.0;
        d.lambda_unknowns = 0;  // set again only at the end of a fully successful call
        if (not warm) clear(lambda, n * sizeof(double));
        const auto problem = warm_problem(ensemble, total_charge, fermi_level, d.field, fixed_charge_mask);
        if (warm and warm_extrapolation_order >= 0)
            history_guess(d, d.lambda_history, lambda, n, warm_extrapolation_order, problem);
        const double atol = (fp_is_nan(adjoint_tol) ? tol : adjoint_tol) * g_norm;
        fp_solver::GMRESWorkspace ws;
        ws.basis = d.buffer<double>("fp_gmres_basis", size_t(gmres_restart + 1) * n);
        ws.w = d.buffer<double>("fp_gmres_w", n);
        ws.h = d.buffer<double>("fp_gmres_h", size_t(gmres_restart) + 2);
        ws.h2 = d.buffer<double>("fp_gmres_h2", size_t(gmres_restart) + 2);
        ws.y = d.buffer<double>("fp_gmres_y", size_t(gmres_restart));
        ws.scalar = d.buffer<double>("fp_gmres_scalar", 1);
        if (krylov_precision != "float64" and krylov_precision != "float32")
            throw std::invalid_argument("MACEFixedPointCuda: krylov_precision must be float64 or float32");
        const bool single = krylov_precision == "float32";
        const fp_solver::DeviceApply apply = [&](const double* in, double* out) {
            jacobian_transpose_device(in, out, single);
        };
        bool keep_lambda = false;
        if (debug_zero_lambda or g_norm == 0.0) {
            clear(lambda, n * sizeof(double));
            force_result.adjoint_converged = true;
        } else if (not single) {
            const auto gm = fp_solver::gmres(apply, g, lambda, not warm, n, std::max(atol, 1e-300), gmres_restart,
                                             max_iterations, ws, reduce, d.blas, stream);
            force_result.adjoint_iterations = gm.iterations;
            force_result.adjoint_converged = gm.converged or g_norm == 0.0;
            force_result.adjoint_residual = gm.residual;
            keep_lambda = force_result.adjoint_converged;
        } else {
            // Iterative refinement: the float64 residual s = g - J^T lambda, a float32-mesh GMRES correction
            // J^T delta = s to max(atol, floor |s|), lambda += delta, until |s| <= atol.
            auto res = d.buffer<double>("fp_f_refine_r", n), corr = d.buffer<double>("fp_f_refine_d", n);
            const fp_solver::DeviceApply exact = [&](const double* in, double* out) {
                jacobian_transpose_device(in, out, false);
            };
            if (not warm) clear(lambda, n * sizeof(double));
            for (int pass = 0;; ++pass) {
                exact(lambda, res);
                fp_solver::axpby<<<fp_solver::grid_of(n), 256, 0, stream>>>(n, 1.0, g, -1.0, res);
                const double s_norm = norm_device(res, n);
                force_result.adjoint_residual = s_norm;
                if (not fp_is_finite(s_norm)) break;
                if (s_norm <= atol) {
                    force_result.adjoint_converged = true;
                    break;
                }
                if (pass >= max_adjoint_refinements or force_result.adjoint_iterations >= max_iterations) break;
                clear(corr, n * sizeof(double));  // gmres(x_is_zero = true) adds to x
                const auto gm = fp_solver::gmres(apply, res, corr, true, n,
                                                 std::max(std::max(atol, krylov_single_floor * s_norm), 1e-300),
                                                 gmres_restart, max_iterations - force_result.adjoint_iterations, ws,
                                                 reduce, d.blas, stream);
                force_result.adjoint_iterations += gm.iterations;
                ++force_result.adjoint_refinements;
                fp_solver::axpby<<<fp_solver::grid_of(n), 256, 0, stream>>>(n, 1.0, corr, 1.0, lambda);
            }
            keep_lambda = force_result.adjoint_converged;
        }
        // 4. Feature position terms with t = (A^T lambda + v_le) / norms: the mesh VJP and the external field.
        if (N) {
            fp_cuda::feature_seed<<<gridF, 256, 0, stream>>>(N, F, lambda, A, v_le, norms, t);
            d.feature_mesh->position_vjp(rho, t, position_gradient, true, stream);
            fp_cuda::external_positions<<<(N + 127) / 128, 128, 0, stream>>>(N, F, t,
                d.working<double>("fp_external_matrix"), {d.field[0], d.field[1], d.field[2]}, position_gradient);
        }
        // 5. Hidden-feature adjoints (double, backbone layout): rho0 seed through the local sources, the update-block
        // x-adjoint through the layer mixer, and the electron readout's H2 adjoint.
        auto H1bar = d.buffer<double>("fp_f_H1bar", hidden), H2bar = d.buffer<double>("fp_f_H2bar", hidden);
        if (N) {
            auto rho0bar = d.buffer<double>("fp_f_rho0bar", nn * 4), ubar = d.buffer<double>("fp_f_ubar", nn * 4);
            auto xbar = d.buffer<double>("fp_f_xbar", hidden);
            const bool fix_formal = model.fix_monopoles and model.fixed_monopole_formal;
            fp_cuda::seeds<<<grid4, 256, 0, stream>>>(N, lambda, rho0_le, d.working<double>("fp_D"),
                                                      d.working<int>("fp_mask"), fix_formal, rho0bar, ubar);
            if (force_gemm_precision != "float32" and force_gemm_precision != "float64")
                throw std::invalid_argument("MACEFixedPointCuda: force_gemm_precision must be float32 or float64");
            gemm32_active = force_gemm_precision == "float32" and precision != "float64";  // .w32 copies are float
            struct Reset {
                bool& flag;
                ~Reset() { flag = false; }
            } reset{gemm32_active};
            update_block_reverse_x(ubar, xbar);
            linear_t64("fp.mixer_0", xbar, H1bar, 0.0);
            linear_t64("fp.mixer_1", xbar, H2bar, 0.0);
            fp_cuda::local_density_reverse<<<fp_solver::grid_of(nn * C), 256, 0, stream>>>(N, C, num_elements,
                d.working<int>("node_types"), d.parameter<double>("fp.source.w"), d.parameter<double>("fp.source.scale"),
                rho0bar, H1bar, H2bar);
            fp_cuda::add_per_node<<<fp_solver::grid_of(hidden), 256, 0, stream>>>(N, C, H2_le, H2bar);
            check(cudaGetLastError(), "launch hidden-feature adjoints");
        }
        // 6. Backbone reverse (graph present) and the node forces.
        auto forces = d.buffer<double>("fp_f_forces", nn * 3);
        auto error = d.buffer<int>("fp_f_error", 1);
        clear(error, sizeof(int));
        force_result.with_backbone = d.backbone_geometry and has_local_results;
        if (N) {
            if (force_result.with_backbone) {
                auto h0 = d.buffer<float>("H1_adjoint", hidden), h1 = d.buffer<float>("H2_adjoint", hidden);
                fp_cuda::to_float<<<fp_solver::grid_of(hidden), 256, 0, stream>>>(hidden, H1bar, h0, false);
                fp_cuda::to_float<<<fp_solver::grid_of(hidden), 256, 0, stream>>>(hidden, H2bar, h1, false);
                const bool mixed = float32_mixed and tensor_cores;
                auto ones = d.buffer<float>("force_ones", nn);
                lsc_cuda::reverse_fill<<<(nn + 255) / 256, 256, 0, stream>>>(nn, 1.f, ones);
                d.readout_reverse(0, N, d.working<float>("H1"), ones, h0, mixed);
                d.readout_reverse(1, N, d.working<float>("H2"), ones, h1, mixed);
                auto edge_adj = d.buffer<double>("edge_gradient", ne * 3);
                clear(edge_adj, ne * 3 * sizeof(double));
                cuda_backbone_reverse_layer(*this, d, 1);
                cuda_backbone_reverse_layer(*this, d, 0);
                fp_cuda::assemble_forces<<<(N + 255) / 256, 256, 0, stream>>>(N, d.working<int>("incoming_starts"),
                    d.working<int>("incoming_edges"), d.working<int>("outgoing_starts"), d.working<int>("outgoing_edges"),
                    position_gradient, edge_adj, forces, error);
            } else {
                fp_cuda::assemble_forces<<<(N + 255) / 256, 256, 0, stream>>>(N, nullptr, nullptr, nullptr, nullptr,
                    position_gradient, nullptr, forces, error);
            }
            check(cudaGetLastError(), "launch force assembly");
        }
        force_result.forces = d.fetch(forces, nn * 3);
        force_result.lambda = d.fetch(lambda, n);
        if (diagnostics) {
            force_result.dE_dy = d.fetch(g, n);
            force_result.position_gradient = d.fetch(position_gradient, nn * 3);
            force_result.H1_adjoint = per_node_hidden(d.fetch(H1bar, hidden), N, C);
            force_result.H2_adjoint = per_node_hidden(d.fetch(H2bar, hidden), N, C);
        }
        force_result.zero_norm_channels = d.fetch(zero_norms, 1)[0];
        if (d.fetch(error, 1)[0]) throw std::runtime_error("MACEFixedPointCuda: non-finite forces");
        force_result.seconds = seconds_since(start);
        d.lambda_unknowns = keep_lambda ? n : 0;
        if (keep_lambda and warm_extrapolation_order >= 0)
            history_push(d, d.lambda_history, lambda, n, warm_extrapolation_order, d.positions, problem);
        else
            d.lambda_history.slots.clear();
        has_forces = true;
        return 0;
    });
}

// The chi (on-site response) chain of one step (port plan 3.6, items 1-3 of the non-linear changes): with
// chi_i = (D A(v) d)_i,q, d = Nrm^-1 phi, and ubar = (D_i,q chibar_i, 0, 0, 0) (chi_seed), adds
// xbar_acc += d/dx [ubar . A(x, v) d] and t_acc += Nrm^-1 d/dv [ubar . A(x, v) d].
// Affine family: A d = U(x, d) - U(x, 0), so the x part is reverse_x at v = d minus reverse_x at v = 0, and there is no
// v part. Non-linear family: forward-over-reverse of the update block along v in the direction d (exact, uses the
// second derivative of the update MLP).
void MACEFixedPointCuda::update_block_jvp_reverse(const double* ubar, const double* v, double* xbar_acc, double* t_acc)
{
    auto& d = *device;
    const int N = num_nodes, C = num_channels, F = model.num_features;
    const size_t nn = N, hidden = nn * 4 * C, nc = nn * C;
    if (N == 0) return;
    const auto stream = d.stream;
    const int grid_h = fp_solver::grid_of(hidden), grid_nc = fp_solver::grid_of(nc);
    auto direction = d.buffer<double>("fp_j_direction", nn * F);
    fp_cuda::fill_direction<<<fp_solver::grid_of(nn * F), 256, 0, stream>>>(N, F, d.working<double>("fp_phi"),
                                                                            d.working<double>("fp_norms"), direction);
    auto xtmp = d.buffer<double>("fp_j_xbar", hidden);
    if (not model.nonlinear) {
        auto zeros = d.buffer<double>("fp_j_zero_v", nn * F);
        auto xtmp0 = d.buffer<double>("fp_j_xbar0", hidden);
        check(cudaMemsetAsync(zeros, 0, nn * F * sizeof(double), stream), "clear zero features");
        update_block_reverse_x(ubar, xtmp, direction);
        update_block_reverse_x(ubar, xtmp0, zeros);
        fp_solver::axpby<<<grid_h, 256, 0, stream>>>(hidden, 1.0, xtmp, 1.0, xbar_acc);
        fp_solver::axpby<<<grid_h, 256, 0, stream>>>(hidden, -1.0, xtmp0, 1.0, xbar_acc);
        check(cudaGetLastError(), "launch affine chi reverse");
        return;
    }
    const auto types = d.working<int>("node_types");
    auto as_double = [&](const char* name, const char* copy) -> const double* {
        if (d.local_double) return d.working<double>(name);
        auto out = d.buffer<double>(copy, hidden);
        fp_cuda::convert<<<grid_h, 256, 0, stream>>>(hidden, d.working<float>(name), out);
        return out;
    };
    const double* x = as_double("fp_x", "fp_j_x64");
    const double* Lx = as_double("fp_Lx", "fp_j_Lx64");
    auto m = d.buffer<double>("fp_j_m", hidden);
    auto dm = d.buffer<double>("fp_j_dm", hidden);
    auto zero_hidden = d.buffer<double>("fp_j_zero_hidden", hidden);
    check(cudaMemsetAsync(zero_hidden, 0, hidden * sizeof(double), stream), "clear zero hidden");
    fp_cuda::embed_m<<<grid_h, 256, 0, stream>>>(N, C, F, types, Lx, d.parameter<double>("fp.Wz"), v, m);
    fp_cuda::embed_m<<<grid_h, 256, 0, stream>>>(N, C, F, types, zero_hidden, d.parameter<double>("fp.Wz"), direction,
                                                 dm);
    auto newbar = d.buffer<double>("fp_j_newbar", hidden);
    auto g = d.buffer<double>("fp_j_g", 2 * nc);
    auto gbar = d.buffer<double>("fp_j_gbar", 2 * nc);
    auto hbar = d.buffer<double>("fp_j_hbar", nc);
    auto dh = d.buffer<double>("fp_j_dh", nc);
    auto m0bar = d.buffer<double>("fp_j_m0bar", nc);
    // gbar (does not depend on g): select reverse with g = 0, then hbar = sum_l gbar_l R_l.
    check(cudaMemsetAsync(g, 0, 2 * nc * sizeof(double), stream), "clear g");
    fp_cuda::select_reverse<<<grid_nc, 256, 0, stream>>>(N, C, types, ubar, d.parameter<double>("fp.select"),
                                                         d.parameter<double>("fp.output_scale"), x, g, newbar, xtmp, gbar);
    gemm64("fp.R.w64.0", N, gbar, hbar, 0.0, false);
    gemm64("fp.R.w64.1", N, gbar + nc, hbar, 1.0, false);
    if (d.mlp.layers > 0) {
        if (d.mlp.max_width > 4 * C)
            throw std::runtime_error("MACEFixedPointCuda: update MLP wider than 4 x channels is not supported");
        const size_t shared = size_t(2 * (d.mlp.layers + 1) + 2) * d.mlp.max_width * sizeof(double);
        with_channels(C, [&](auto width) {
            constexpr int W = decltype(width)::value;
            auto kernel = fp_cuda::mlp_jvp_reverse<W>;
            if (shared > 48 * 1024)
                check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)),
                      "configure update MLP jvp-reverse shared memory");
            kernel<<<N, W, shared, stream>>>(N, m, dm, d.mlp, hbar, dh, m0bar);
        });
    } else {
        check(cudaMemcpyAsync(dh, dm, nc * sizeof(double), cudaMemcpyDeviceToDevice, stream), "h tangent (no MLP)");
        check(cudaMemsetAsync(m0bar, 0, nc * sizeof(double), stream), "clear m0 adjoint (no MLP)");
    }
    // x through x . dg (dg = dh R^T), then the skip product with dm (dm does not depend on x or v).
    for (int l = 0; l < 2; ++l) gemm64("fp.R.w64." + std::to_string(l), N, dh, g + l * nc, 0.0, true);
    fp_cuda::select_reverse<<<grid_nc, 256, 0, stream>>>(N, C, types, ubar, d.parameter<double>("fp.select"),
                                                         d.parameter<double>("fp.output_scale"), x, g, newbar, xtmp, gbar);
    auto A1 = d.buffer<double>("fp_j_A1", nc), A4 = d.buffer<double>("fp_j_A4", nc);
    auto A2 = d.buffer<double>("fp_j_A2", 3 * nc), A3 = d.buffer<double>("fp_j_A3", 3 * nc);
    auto B1 = d.buffer<double>("fp_j_B1", nc), B2 = d.buffer<double>("fp_j_B2", nc);
    auto B3 = d.buffer<double>("fp_j_B3", 3 * nc), B4 = d.buffer<double>("fp_j_B4", 3 * nc);
    const double* dm1 = dm + nc;
    gemm64("fp.skipA.w64.0", N, dm, A1, 0.0, true);
    gemm64("fp.skipA.w64.1", N, dm, A4, 0.0, true);
    gemm64("fp.skipB.w64.0", 3 * N, dm1, A2, 0.0, true);
    gemm64("fp.skipB.w64.1", 3 * N, dm1, A3, 0.0, true);
    fp_cuda::skip_back<<<grid_nc, 256, 0, stream>>>(N, C, newbar, x, A1, A2, A3, A4, xtmp, B1, B2, B3, B4);
    // m0 adjoint (second order) into x (m = L_node x + W_z v) and into v.
    auto mbar = d.buffer<double>("fp_j_mbar", hidden);
    check(cudaMemsetAsync(mbar, 0, hidden * sizeof(double), stream), "clear m adjoint");
    check(cudaMemcpyAsync(mbar, m0bar, nc * sizeof(double), cudaMemcpyDeviceToDevice, stream), "m0 adjoint");
    linear_t64("fp.node", mbar, xtmp, 1.0);
    fp_solver::axpby<<<grid_h, 256, 0, stream>>>(hidden, 1.0, xtmp, 1.0, xbar_acc);
    fp_cuda::wz_l0_transpose_add<<<fp_solver::grid_of(nn * F), 256, 0, stream>>>(N, C, F, types,
        d.parameter<double>("fp.Wz"), m0bar, d.working<double>("fp_norms"), t_acc);
    check(cudaGetLastError(), "launch non-linear chi reverse");
}

// Reverse sweep of the unrolled loop (port plan 3.6): exact gradient of the unrolled energy (mace-tools
// use_autograd_forces = True semantics), then the shared hidden-feature and backbone reverse.
void MACEFixedPointCuda::compute_forces_unrolled()
{
    auto& d = *device;
    const auto start = Clock::now();
    const auto& u = d.unrolled;
    const int N = num_nodes, C = num_channels, F = model.num_features, E = num_edges;
    const size_t nn = N, hidden = nn * 4 * C, ne = E;
    const bool charge = ensemble == "charge";
    const auto stream = d.stream;
    const int S = u.steps;
    force_result = FixedPointForceResult{};
    has_forces = false;
    const double* y = d.working<double>("fp_y");  // rho_out (, mu_out)
    const double* rho0 = d.working<double>("fp_rho0");
    const double* phi = d.working<double>("fp_phi");
    const double* norms = d.working<double>("fp_norms");
    const double* Dm = d.working<double>("fp_D");
    const double* x = d.working<double>("fp_positions");
    const double* rho_hist = d.working<double>("fp_u_rho_r");
    const double* v_hist = d.working<double>("fp_u_v");
    const double* chi_hist = charge ? d.working<double>("fp_u_chi") : nullptr;
    const fp_solver::Reducer reduce{d.buffer<double>("fp_partials", fp_solver::kBlocks), stream};
    const int grid4 = fp_solver::grid_of(nn * 4), gridF = fp_solver::grid_of(nn * F), gridN = (N + 127) / 128;
    auto clear = [&](void* p, size_t bytes) {
        if (bytes) check(cudaMemsetAsync(p, 0, bytes, stream), "clear force buffer");
    };
    auto scalar = d.buffer<double>("fp_ur_scalar", 1);
    auto read_scalar = [&] { return fp_solver::read_scalar(scalar, stream); };
    // 1. Energy seeds at (rho_out, v_out): electron readout, Coulomb, slab and field.
    auto rho_le = d.buffer<double>("fp_f_rho_le", nn * 4);
    auto rho0_le = d.buffer<double>("fp_f_rho0_le", nn * 4);
    auto v_le = d.buffer<double>("fp_f_v_le", nn * F);
    auto H2_le = d.buffer<double>("fp_f_H2_le", hidden);
    auto zero_norms = d.buffer<int>("fp_f_zero_norms", 1);
    const bool electron_fused = d.electron_adjoint_ready;  // the energy pass ran the electron reverse at (y, fp_v)
    d.electron_adjoint_ready = false;
    clear(rho0_le, nn * 4 * sizeof(double));
    clear(zero_norms, sizeof(int));
    if (not electron_fused) {
        clear(rho_le, nn * 4 * sizeof(double));
        clear(v_le, nn * F * sizeof(double));
        clear(H2_le, hidden * sizeof(double));
    }
    if (model.include_electron and N) {
        if (not electron_fused) with_channels(C, [&](auto width) {
            constexpr int W = decltype(width)::value;
            if (model.electron_type == "OneBodyMLPFieldReadout")
                fp_cuda::electron_mlpfield_reverse<W><<<N, W, fp_cuda::shared_bytes(fp_cuda::electron_mlpfield_reverse<W>, fp_cuda::electron_mlpfield_reverse_shared<W>), stream>>>(N, F, d.working<float>("H2"), y, rho0,
                    d.working<double>("fp_v"), d.parameter<double>("fp.el.q"), d.parameter<double>("fp.el.q_bias"),
                    d.parameter<double>("fp.el.v"), d.parameter<double>("fp.el.v_bias"),
                    d.parameter<double>("fp.el.dot_q"), d.parameter<double>("fp.el.dot_v"),
                    d.working<double>("fp_el_dot_q_t"), d.working<double>("fp_el_dot_v_t"), d.electron_mlp, rho_le,
                    v_le, H2_le);
            else
                fp_cuda::electron_smoothdev_reverse<W><<<N, W, fp_cuda::shared_bytes(fp_cuda::electron_smoothdev_reverse<W>, fp_cuda::electron_smoothdev_reverse_shared<W>), stream>>>(N, d.working<int>("node_types"),
                    d.working<float>("H2"), y, rho0, d.parameter<double>("fp.el.scale"), model.el_has_scale,
                    model.el_scale_clamp, d.parameter<double>("fp.el.up_q"), d.parameter<double>("fp.el.nf"),
                    d.parameter<double>("fp.el.nf_bias"), d.parameter<double>("fp.el.tp"),
                    d.parameter<double>("fp.el.scalar"), d.parameter<double>("fp.el.scalar_bias"), d.electron_mlp,
                    model.el_gate_epsilon, model.el_gate_offset, rho_le, H2_le, zero_norms);
        });
        check(cudaGetLastError(), "launch electron readout reverse");
        fp_solver::axpby<<<grid4, 256, 0, stream>>>(nn * 4,
            model.electron_type == "OneBodyMLPFieldReadout" ? 1.0 : -1.0, rho_le, 0.0, rho0_le);
    }
    auto rbar = d.buffer<double>("fp_ur_rbar", nn * 4);      // adjoint of rho^{k+1}
    auto rrbar = d.buffer<double>("fp_ur_rrbar", nn * 4);    // adjoint of rho_r^{k+1}, then of rho_r^k
    auto rho0bar = d.buffer<double>("fp_ur_rho0bar", nn * 4);
    auto mix_u = d.buffer<double>("fp_ur_u", nn * 4);
    auto mix_ublock = d.buffer<double>("fp_ur_ublock", nn * 4);
    auto chi_u = d.buffer<double>("fp_ur_chi_u", nn * 4);
    auto qbuf = d.buffer<double>("fp_ur_q", nn);
    auto t = d.buffer<double>("fp_ur_t", nn * F);
    auto Gt = d.buffer<double>("fp_ur_Gt", nn * 4);
    auto xbar = d.buffer<double>("fp_ur_xbar", hidden);
    auto xstep = d.buffer<double>("fp_ur_xstep", hidden);
    auto position_gradient = d.buffer<double>("fp_f_position_gradient", nn * 3);
    auto U = d.buffer<double>("fp_ur_U", nn * 4);
    auto A_step = model.nonlinear ? d.buffer<double>("fp_ur_A", nn * 4 * F) : d.working<double>("fp_A");
    const double slab_field = d.slab ? d.electrostatic.field_constant * result.dipole[2] / d.volume : 0.0;
    clear(rrbar, nn * 4 * sizeof(double));
    clear(rho0bar, nn * 4 * sizeof(double));
    clear(xbar, hidden * sizeof(double));
    if (N) {
        // rbar_S = dE/drho_out = rho_le + Coulomb density gradient + slab / field terms; positions: Coulomb + explicit.
        check(cudaMemcpyAsync(position_gradient, d.working<double>("fp_coulomb_position_gradient"),
                              nn * 3 * sizeof(double), cudaMemcpyDeviceToDevice, stream), "seed position gradient");
        fp_solver::add_scaled<<<grid4, 256, 0, stream>>>(nn * 4, rho_le, 1.0,
                                                         d.working<double>("fp_coulomb_density_gradient"), rbar);
        fp_cuda::explicit_terms<<<gridN, 128, 0, stream>>>(N, x, y, {d.field[0], d.field[1], d.field[2]}, slab_field,
                                                          rbar, position_gradient);
        fp_solver::axpby<<<grid4, 256, 0, stream>>>(nn * 4, 1.0, rho0_le, 1.0, rho0bar);
    }
    // 2. The steps, last to first. mubar_next = adjoint of mu_{k+1}.
    double mubar_next = 0.0;
    for (int k = S - 1; k >= 0 and N; --k) {
        const size_t kk = size_t(k);
        double mubar_k = 0.0, Qbar = 0.0, chiTbar = 0.0;
        const double dQ = total_charge - (charge ? u.Q[kk] : 0.0);
        const bool weights = charge and not d.all_fixed;
        if (charge) {
            // mu_{k+1} = mu_k + (clamped) dmu_k
            if (u.mu_updated[kk]) {
                mubar_k += mubar_next;
                const double dmubar = u.clamp_active[kk] ? 0.0 : mubar_next;
                if (u.branch[kk] == 2) {
                    const double chi_T = u.chi_total[kk + 1];
                    Qbar += -dmubar / chi_T;
                    chiTbar += -dmubar * dQ / (chi_T * chi_T);
                }
            }
        }
        // rho_r^{k+1} = rho^{k+1} + w^k e_q (Q - Q_k): rbar += rrbar; Qbar -= sum_i w_i rrbar_iq; wbar_i = rrbar_iq dQ.
        if (k < S - 1) check(cudaMemcpyAsync(rbar, rrbar, nn * 4 * sizeof(double), cudaMemcpyDeviceToDevice, stream),
                             "rho adjoint");
        if (weights) {
            const double* chi = chi_hist + (kk + 1) * nn;
            const double chi_T = u.chi_total[kk + 1];
            fp_cuda::monopoles<<<gridN, 128, 0, stream>>>(N, rrbar, qbuf);
            reduce.dot(nn, chi, qbuf, scalar);
            const double D1 = read_scalar();  // sum_i chi_i rrbar_iq
            Qbar += -D1 / chi_T;
            chiTbar += -dQ * D1 / (chi_T * chi_T);  // sum_i wbar_i (-chi_i / chi_T^2)
            // chibar_i = wbar_i / chi_T + chiTbar (from w = chi / chi_T and chi_T = sum chi)
            fp_cuda::chi_seed<<<gridN, 128, 0, stream>>>(N, rrbar, dQ, chi_T, chiTbar, Dm, chi_u);
        }
        // Q_k = sum_i rho^{k+1}_iq
        if (Qbar != 0.0) fp_cuda::add_to_monopoles<<<gridN, 128, 0, stream>>>(N, rbar, Qbar);
        // mixing: rrbar = (1 - alpha) rbar; u = alpha rbar; rho0bar += u; block reverse at v_k.
        fp_cuda::mixing_reverse<<<grid4, 256, 0, stream>>>(N, rbar, u.alpha, Dm, rrbar, mix_u, mix_ublock, rho0bar);
        const double* v_k = v_hist + kk * nn * F;
        if (model.nonlinear) update_block_device(v_k, U, A_step);
        // t = Nrm^-1 vbar_k = (A(v_k)^T u + [last step] dE_le/dv_out) / norms
        fp_cuda::feature_seed<<<gridF, 256, 0, stream>>>(N, F, mix_u, A_step, k == S - 1 ? v_le : nullptr, norms, t);
        update_block_reverse_x(mix_ublock, xstep, v_k);
        fp_solver::axpby<<<fp_solver::grid_of(hidden), 256, 0, stream>>>(hidden, 1.0, xstep, 1.0, xbar);
        // chi^k chain (x and v through A(v_k) d).
        if (weights) update_block_jvp_reverse(chi_u, v_k, xbar, t);
        // features v_k = Nrm^-1 [G rho_r^k + e + (mu_k - mu_off) phi]: t = Nrm^-1 vbar_k.
        const double* rho_r = rho_hist + kk * nn * 4;
        d.feature_mesh->apply_transpose(t, Gt, stream);
        fp_solver::axpby<<<grid4, 256, 0, stream>>>(nn * 4, 1.0, Gt, 1.0, rrbar);
        d.feature_mesh->position_vjp(rho_r, t, position_gradient, true, stream);
        fp_cuda::external_positions<<<gridN, 128, 0, stream>>>(N, F, t, d.working<double>("fp_external_matrix"),
            {d.field[0], d.field[1], d.field[2]}, position_gradient);
        if (charge) {
            reduce.broadcast_dot(nn, F, t, phi, scalar);
            mubar_k += read_scalar();
        }
        check(cudaGetLastError(), "launch unrolled reverse step");
        mubar_next = mubar_k;
    }
    // 3. The start: rho_r^0 = rho^0 + w^pre e_q (Q - Q^0) (constant charge), rho^0 = rho0 (local_guess).
    if (N) {
        if (charge and not d.all_fixed) {
            const double chi_T = u.chi_total[0], dQ = total_charge - u.Q0;
            fp_cuda::monopoles<<<gridN, 128, 0, stream>>>(N, rrbar, qbuf);
            reduce.dot(nn, chi_hist, qbuf, scalar);
            const double D1 = read_scalar();
            const double chiTbar = -dQ * D1 / (chi_T * chi_T);
            fp_cuda::chi_seed<<<gridN, 128, 0, stream>>>(N, rrbar, dQ, chi_T, chiTbar, Dm, chi_u);
            // rho^0 adjoint: rrbar - (sum_j w_j rrbar_jq) on the monopoles
            fp_cuda::add_to_monopoles<<<gridN, 128, 0, stream>>>(N, rrbar, -D1 / chi_T);
            // chi^pre at v_pre = v(rho^0, mu_0): x, v; then v_pre's features (rho^0 and positions; mu_0 is constant).
            clear(t, nn * F * sizeof(double));
            const double* v_pre = d.working<double>("fp_u_v_pre");
            update_block_jvp_reverse(chi_u, v_pre, xbar, t);
            if (model.nonlinear) {
                d.feature_mesh->apply_transpose(t, Gt, stream);
                fp_solver::axpby<<<grid4, 256, 0, stream>>>(nn * 4, 1.0, Gt, 1.0, rrbar);
                d.feature_mesh->position_vjp(d.working<double>("fp_u_rho_init"), t, position_gradient, true, stream);
                fp_cuda::external_positions<<<gridN, 128, 0, stream>>>(N, F, t,
                    d.working<double>("fp_external_matrix"), {d.field[0], d.field[1], d.field[2]}, position_gradient);
            }
        }
        if (u.local_guess) fp_solver::axpby<<<grid4, 256, 0, stream>>>(nn * 4, 1.0, rrbar, 1.0, rho0bar);
    }
    // 4. Hidden-feature adjoints (as compute_forces): rho0 through the local sources (monopole zeroed for atoms whose
    // monopole is the formal charge), x through the layer mixer, and the electron readout's H2 adjoint.
    auto H1bar = d.buffer<double>("fp_f_H1bar", hidden), H2bar = d.buffer<double>("fp_f_H2bar", hidden);
    if (N) {
        auto rho0bar_masked = d.buffer<double>("fp_ur_rho0bar_masked", nn * 4);
        auto scratch = d.buffer<double>("fp_ur_seed_scratch", nn * 4);
        const bool fix_formal = model.fix_monopoles and model.fixed_monopole_formal;
        fp_cuda::seeds<<<grid4, 256, 0, stream>>>(N, rho0bar, nullptr, Dm, d.working<int>("fp_mask"), fix_formal,
                                                  rho0bar_masked, scratch);
        linear_t64("fp.mixer_0", xbar, H1bar, 0.0);
        linear_t64("fp.mixer_1", xbar, H2bar, 0.0);
        fp_cuda::local_density_reverse<<<fp_solver::grid_of(nn * C), 256, 0, stream>>>(N, C, num_elements,
            d.working<int>("node_types"), d.parameter<double>("fp.source.w"), d.parameter<double>("fp.source.scale"),
            rho0bar_masked, H1bar, H2bar);
        fp_cuda::add_per_node<<<fp_solver::grid_of(hidden), 256, 0, stream>>>(N, C, H2_le, H2bar);
        check(cudaGetLastError(), "launch hidden-feature adjoints");
    }
    // 5. Backbone reverse (graph present) and the node forces.
    auto forces = d.buffer<double>("fp_f_forces", nn * 3);
    auto error = d.buffer<int>("fp_f_error", 1);
    clear(error, sizeof(int));
    force_result.with_backbone = d.backbone_geometry and has_local_results;
    if (N) {
        if (force_result.with_backbone) {
            auto h0 = d.buffer<float>("H1_adjoint", hidden), h1 = d.buffer<float>("H2_adjoint", hidden);
            fp_cuda::to_float<<<fp_solver::grid_of(hidden), 256, 0, stream>>>(hidden, H1bar, h0, false);
            fp_cuda::to_float<<<fp_solver::grid_of(hidden), 256, 0, stream>>>(hidden, H2bar, h1, false);
            const bool mixed = float32_mixed and tensor_cores;
            auto ones = d.buffer<float>("force_ones", nn);
            lsc_cuda::reverse_fill<<<(nn + 255) / 256, 256, 0, stream>>>(nn, 1.f, ones);
            d.readout_reverse(0, N, d.working<float>("H1"), ones, h0, mixed);
            d.readout_reverse(1, N, d.working<float>("H2"), ones, h1, mixed);
            auto edge_adj = d.buffer<double>("edge_gradient", ne * 3);
            clear(edge_adj, ne * 3 * sizeof(double));
            cuda_backbone_reverse_layer(*this, d, 1);
            cuda_backbone_reverse_layer(*this, d, 0);
            fp_cuda::assemble_forces<<<(N + 255) / 256, 256, 0, stream>>>(N, d.working<int>("incoming_starts"),
                d.working<int>("incoming_edges"), d.working<int>("outgoing_starts"), d.working<int>("outgoing_edges"),
                position_gradient, edge_adj, forces, error);
        } else {
            fp_cuda::assemble_forces<<<(N + 255) / 256, 256, 0, stream>>>(N, nullptr, nullptr, nullptr, nullptr,
                position_gradient, nullptr, forces, error);
        }
        check(cudaGetLastError(), "launch force assembly");
    }
    force_result.forces = d.fetch(forces, nn * 3);
    force_result.adjoint_converged = true;
    if (diagnostics) {
        force_result.position_gradient = d.fetch(position_gradient, nn * 3);
        force_result.H1_adjoint = per_node_hidden(d.fetch(H1bar, hidden), N, C);
        force_result.H2_adjoint = per_node_hidden(d.fetch(H2bar, hidden), N, C);
    }
    force_result.zero_norm_channels = d.fetch(zero_norms, 1)[0];
    if (d.fetch(error, 1)[0]) throw std::runtime_error("MACEFixedPointCuda: non-finite forces");
    force_result.seconds = seconds_since(start);
    has_forces = true;
}

double MACEFixedPointCuda::compute_energy_forces(std::span<const int> types, std::span<const int> senders,
                                                 std::span<const int> receivers, std::span<const double> vectors,
                                                 std::span<const double> positions, const std::array<double, 9>& cell,
                                                 const std::array<bool, 3>& pbc,
                                                 const std::array<double, 3>& external_field)
{
    {
        auto& d = *device;
        d.fuse_electron_reverse = true;  // the forward electron energy comes from the reverse kernel (stage 13)
        struct Reset {
            bool& flag;
            ~Reset() { flag = false; }
        } reset{d.fuse_electron_reverse};
        compute_energy(types, senders, receivers, vectors, positions, cell, pbc, external_field);
    }
    compute_forces();
    return result.energy;
}

double MACEFixedPointCuda::compute_energy_forces_device_graph(std::span<const int> types, const int* device_types,
    int edges, const int* device_senders, const int* device_receivers, const double* device_vectors,
    std::span<const double> positions, const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
    const std::array<double, 3>& external_field)
{
    if (edges < 0 or (not types.empty() and not device_types)
        or (edges and (not device_senders or not device_receivers or not device_vectors)))
        throw std::invalid_argument("MACEFixedPointCuda: invalid device graph buffers");
    auto& g = device->device_graph;
    g.active = true;
    g.types = device_types;
    g.senders = device_senders;
    g.receivers = device_receivers;
    g.vectors = device_vectors;
    g.edges = edges;
    struct Reset {
        decltype(g)& graph;
        ~Reset() { graph = {}; }
    } reset{g};
    return compute_energy_forces(types, {}, {}, {}, positions, cell, pbc, external_field);
}

const double* MACEFixedPointCuda::forces_device() const
{
    if (not has_forces) throw std::runtime_error("MACEFixedPointCuda: no forces computed");
    return device->working<double>("fp_f_forces");
}

double MACEFixedPointCuda::compute_energy_forces_device_graph_test(std::span<const int> types,
    std::span<const int> senders, std::span<const int> receivers, std::span<const double> vectors,
    std::span<const double> positions, const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
    const std::array<double, 3>& external_field)
{
    const size_t ne = senders.size();
    if (receivers.size() != ne or vectors.size() != 3 * ne)
        throw std::invalid_argument("MACEFixedPointCuda: device-graph test: inconsistent graph arrays");
    auto& d = *device;
    fp_cuda_errors([&] {
        d.active();
        auto upload = [&](const char* name, auto values) {
            using T = typename decltype(values)::value_type;
            auto p = d.buffer<std::remove_const_t<T>>(name, std::max<size_t>(values.size(), 1));
            if (not values.empty())
                check(cudaMemcpyAsync(p, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice, d.stream),
                      "upload test graph");
            return p;
        };
        upload("fp_test_graph_types", types);
        upload("fp_test_graph_senders", senders);
        upload("fp_test_graph_receivers", receivers);
        upload("fp_test_graph_vectors", vectors);
        check(cudaStreamSynchronize(d.stream), "complete test graph upload");
        return 0;
    });
    return compute_energy_forces_device_graph(types, d.working<int>("fp_test_graph_types"), int(ne),
                                              d.working<int>("fp_test_graph_senders"),
                                              d.working<int>("fp_test_graph_receivers"),
                                              d.working<double>("fp_test_graph_vectors"), positions, cell, pbc,
                                              external_field);
}

void MACEFixedPointCuda::set_warm_start(std::span<const double> y, std::span<const double> lambda)
{
    fp_cuda_errors([&] {
        auto& d = *device;
        d.active();
        const size_t n = y.size();
        if (n % 4 > 1) throw std::invalid_argument("MACEFixedPointCuda: warm start: expected 4N or 4N + 1 values");
        if (not lambda.empty() and lambda.size() != n)
            throw std::invalid_argument("MACEFixedPointCuda: warm start: lambda must match y");
        for (double value : y)
            if (not fp_is_finite(value)) throw std::invalid_argument("MACEFixedPointCuda: warm start must be finite");
        for (double value : lambda)
            if (not fp_is_finite(value)) throw std::invalid_argument("MACEFixedPointCuda: warm start must be finite");
        d.warm_valid = false;
        d.lambda_unknowns = 0;
        d.y_history.slots.clear();  // a new start (e.g. atoms reordered) or none: the history restarts
        d.lambda_history.slots.clear();
        if (n == 0) return 0;
        auto warm = d.buffer<double>("fp_y_warm", n);
        check(cudaMemcpyAsync(warm, y.data(), n * sizeof(double), cudaMemcpyHostToDevice, d.stream), "upload warm start");
        if (not lambda.empty()) {
            auto l = d.buffer<double>("fp_f_lambda", n);
            check(cudaMemcpyAsync(l, lambda.data(), n * sizeof(double), cudaMemcpyHostToDevice, d.stream),
                  "upload adjoint warm start");
        }
        check(cudaStreamSynchronize(d.stream), "complete warm start upload");
        d.warm_valid = true;
        d.warm_unknowns = n;
        d.solve_ensemble = n % 4 == 1 ? "charge" : "fermi";
        d.lambda_unknowns = lambda.empty() ? 0 : n;
        return 0;
    });
}
