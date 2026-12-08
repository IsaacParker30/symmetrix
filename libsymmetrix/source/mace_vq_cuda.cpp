#include "mace_vq_cuda.hpp"
#include "mace_lsc_cuda_mesh.hpp"
#include "mace_vq_solver.hpp"
#include "mace_vq_solver_device.cuh"

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cusolverDn.h>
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

// Two-level preconditioner. Q (N x C, column-major): column 0 the uniform pattern, columns 1..w cos(k_c . x),
// w+1..2w sin(k_c . x), on the free monopoles only (free[i] = keep[4 i]); each column is normalised afterwards.
__global__ void coarse_patterns(int N, int waves, const double* k, const double* x, const double* keep, double* Q)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (i >= N) return;
    const double free = keep[4 * size_t(i)];
    double value = 1.0;
    if (c > 0) {
        const int w = (c - 1) % waves;
        const double phase = k[3 * w] * x[3 * size_t(i)] + k[3 * w + 1] * x[3 * size_t(i) + 1] + k[3 * w + 2] * x[3 * size_t(i) + 2];
        value = c <= waves ? cos(phase) : sin(phase);
    }
    Q[size_t(c) * N + i] = free * value;
}

// Normalise every column of Q (N x C) to unit length (a zero column stays zero). One block per column.
__global__ void normalise_columns(int N, double* Q)
{
    __shared__ double partial[256];
    double* column = Q + size_t(blockIdx.x) * N;
    double sum = 0.0;
    for (int i = threadIdx.x; i < N; i += blockDim.x) sum += column[i] * column[i];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    const double norm = sqrt(partial[0]);
    if (norm > 0)
        for (int i = threadIdx.x; i < N; i += blockDim.x) column[i] /= norm;
}

// v (4N) = monopole vector q (N) in the q slots, zero elsewhere.
__global__ void expand_monopoles(int N, const double* q, double* v)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    v[4 * size_t(i)] = q[i];
    v[4 * size_t(i) + 1] = v[4 * size_t(i) + 2] = v[4 * size_t(i) + 3] = 0.0;
}

// AQ0 (N x C) = the monopole rows of AQ (4N x C), both column-major.
__global__ void monopole_rows(int N, int C, const double* AQ, double* AQ0)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * C) return;
    const size_t c = k / N, i = k % N;
    AQ0[k] = AQ[c * 4 * N + 4 * i];
}

// E (C x C) = (E + E^T)/2 + shift I, written as the right-hand side identity B for the inverse as well.
__global__ void symmetrise_shift(int C, double shift, double* E, double* B)
{
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (a >= C or a > b) return;
    const double value = 0.5 * (E[size_t(b) * C + a] + E[size_t(a) * C + b]) + (a == b ? shift : 0.0);
    E[size_t(b) * C + a] = E[size_t(a) * C + b] = value;
    B[size_t(b) * C + a] = B[size_t(a) * C + b] = a == b ? 1.0 : 0.0;
}

// y_i = D_i t_i (D: per-atom 4x4 inverse blocks, row-major).
__global__ void block_apply(int N, const double* D, const double* t, double* y)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double* d = D + size_t(i) * 16;
    const double* v = t + size_t(i) * 4;
    for (int r = 0; r < 4; ++r) y[4 * size_t(i) + r] = d[4 * r] * v[0] + d[4 * r + 1] * v[1] + d[4 * r + 2] * v[2] + d[4 * r + 3] * v[3];
}

// out = keep * (y + [u_i, 0, 0, 0]) (u may be null).
__global__ void finish_preconditioner(int N, const double* keep, const double* y, const double* u, double* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    for (int r = 0; r < 4; ++r) {
        double value = y[4 * size_t(i) + r];
        if (r == 0 and u) value += u[i];
        out[4 * size_t(i) + r] = keep[4 * size_t(i) + r] * value;
    }
}

// Float32 coarse space (cg_coarse_float32): conversion and gemvs with a float matrix, double vectors, double
// accumulation. M is column-major rows x C.
__global__ void to_float(size_t n, const double* in, float* out)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < n) out[k] = float(in[k]);
}

// out[c] = sum_i M[i, c] x[i * stride]; one block per column, deterministic block reduction.
__global__ void gemv_t_f32(int rows, const float* M, const double* x, int stride, double* out)
{
    using Reduce = cub::BlockReduce<double, 256>;
    __shared__ typename Reduce::TempStorage storage;
    const float* column = M + size_t(blockIdx.x) * rows;
    double sum = 0.0;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) sum += double(column[i]) * x[size_t(i) * stride];
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) out[blockIdx.x] = sum;
}

// out[i] = (y ? y[i] : 0) + alpha sum_c M[i, c] a[c]. Block (32, 8): 32 rows (coalesced in each column), the 8
// threads of a row split the columns, then a fixed-order shared-memory sum (deterministic).
constexpr int kGemvRows = 32, kGemvSplit = 8;
__global__ void gemv_n_f32(int rows, int C, const float* M, const double* a, double alpha, const double* y, double* out)
{
    __shared__ double partial[kGemvSplit][kGemvRows];
    const int i = blockIdx.x * kGemvRows + threadIdx.x;
    double sum = 0.0;
    if (i < rows)
        for (int c = threadIdx.y; c < C; c += kGemvSplit) sum += double(M[i + size_t(c) * rows]) * a[c];
    partial[threadIdx.y][threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.y != 0 or i >= rows) return;
    for (int g = 1; g < kGemvSplit; ++g) sum += partial[g][threadIdx.x];
    out[i] = (y ? y[i] : 0.0) + alpha * sum;
}

// Slab term of the device CG operator: partials of M_z = sum_i (kv[4i] z_i + kv[4i+2]) (kv already masked), then
// out += keep * (field_constant/V) M_z [z_i, 0, 1, 0] with M_z from the finished reduction (s->dot).
__global__ void slab_moment_partial(int N, const double* kv, const double* x, double* partials)
{
    using Reduce = cub::BlockReduce<double, vq_device_solver::kThreads>;
    __shared__ typename Reduce::TempStorage storage;
    double sum = 0.0;
    for (int i = blockIdx.x * vq_device_solver::kThreads + threadIdx.x; i < N; i += vq_device_solver::kBlocks * vq_device_solver::kThreads)
        sum += kv[4 * size_t(i)] * x[3 * size_t(i) + 2] + kv[4 * size_t(i) + 2];
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

__global__ void slab_add(int N, const double* keep, const double* x, const vq_device_solver::Scalars* s, double factor, double* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double k = factor * s->dot;
    out[4 * size_t(i)] += keep[4 * size_t(i)] * k * x[3 * size_t(i) + 2];
    out[4 * size_t(i) + 2] += keep[4 * size_t(i) + 2] * k;
}

} // namespace
} // namespace vq_cuda

struct MACEVQCuda::DeviceData : CudaBackbone {
    int hidden = 0, mid = 0;
    std::vector<int> types;          // species of the last graph
    std::vector<double> positions;   // positions of the charge stage
    struct {  // set only during compute_energy_forces_device_graph
        bool active = false;
        const int *types = nullptr, *senders = nullptr, *receivers = nullptr;
        const double* vectors = nullptr;
        int edges = 0;
    } device_graph;
    std::shared_ptr<LSCCudaMesh> mesh;
    // Bumped whenever device positions or the cell change: the mesh reuses its B-spline weights while it matches.
    unsigned long long geometry_version = 0;
    // Electrostatics resolved for the last cell (prepare_electrostatics).
    std::string mode;
    bool slab = false, hooked = false;
    double volume = 0;
    int k_count = 0;
    LSCElectrostaticsContext context;
    // Last energy evaluation.
    std::array<double, 3> external_field{}, total_field{};
    VQWarmHistory warm;
    // Preconditioner: per-atom inverse blocks (device "vq_jacobi"), J_ii, and the cached coarse space
    // (device "vq_coarse_Q" N x C, "vq_coarse_AQ" 4N x C, "vq_coarse_Einv" C x C).
    std::array<double, 16> self_block{};
    bool coarse_valid = false, coarse_ready = false;
    int coarse_uses = 0, coarse_C = 0;
    int coarse_best_its = -1, coarse_slow_solves = 0;  // adaptive rebuild: fewest iterations since the build
    std::vector<double> coarse_positions;                // positions at the build (relabelling check)
    std::vector<int> coarse_types;
    std::vector<double> coarse_keep;
    std::array<double, 9> coarse_cell{};
    std::string coarse_preconditioner, coarse_mode;
    bool coarse_slab = false;
    int coarse_waves = 0;
    bool coarse_float32 = false;  // float32 copies Qf, AQf made at the build
    cusolverDnHandle_t solver = nullptr;
    ~DeviceData()
    {
        if (solver) cusolverDnDestroy(solver);
    }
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
    device->warm.clear();
}

void MACEVQCuda::set_vq_warm_start(std::span<const double> dp, std::span<const int> types)
{
    if (dp.size() != 4 * types.size())
        throw std::invalid_argument("MACEVQCuda: set_vq_warm_start: expected 4 coefficients per atom");
    for (double value : dp)
        if (not finite_value(value)) throw std::invalid_argument("MACEVQCuda: set_vq_warm_start: expected finite values");
    device->warm.reset(std::vector<double>(dp.begin(), dp.end()), std::vector<int>(types.begin(), types.end()));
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
            // Every write of the device positions must bump geometry_version: the mesh reuses its B-spline
            // weights while (positions pointer, N, version, cell) match (LSCCudaMesh::apply_potential).
            ++d.geometry_version;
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
    ++d.geometry_version;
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
        // Potential only, with the B-spline weights cached for this geometry (positions and cell fixed in a solve).
        d.mesh->apply_potential({nn, positions, v, d.context, stream}, out, d.geometry_version);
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

namespace {
void check_solver(cusolverStatus_t status, const char* what)
{
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string("MACEVQCuda: cuSOLVER failed to ") + what + " (status " + std::to_string(int(status)) + ")");
}

// The `count` shortest nonzero reciprocal-lattice vectors of cell (rows = lattice vectors), one of each +-k pair,
// growing the search radius until enough fit (as mace-tools' plane_wave_kvectors).
std::vector<double> plane_wave_vectors(const std::array<double, 9>& cell, int count)
{
    std::vector<double> out;
    if (count <= 0) return out;
    const double* a = cell.data();
    const double det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6]);
    // Reciprocal vectors b_i (rows) with a_i . b_j = 2 pi delta_ij.
    std::array<double, 9> b{};
    const double s = 2.0 * M_PI / det;
    b[0] = s * (a[4] * a[8] - a[5] * a[7]);
    b[1] = s * (a[5] * a[6] - a[3] * a[8]);
    b[2] = s * (a[3] * a[7] - a[4] * a[6]);
    b[3] = s * (a[2] * a[7] - a[1] * a[8]);
    b[4] = s * (a[0] * a[8] - a[2] * a[6]);
    b[5] = s * (a[1] * a[6] - a[0] * a[7]);
    b[6] = s * (a[1] * a[5] - a[2] * a[4]);
    b[7] = s * (a[2] * a[3] - a[0] * a[5]);
    b[8] = s * (a[0] * a[4] - a[1] * a[3]);
    double lengths[3];
    for (int d = 0; d < 3; ++d) lengths[d] = std::sqrt(a[3 * d] * a[3 * d] + a[3 * d + 1] * a[3 * d + 1] + a[3 * d + 2] * a[3 * d + 2]);
    double radius = 1.5 * std::cbrt(3.0 * 2 * count * std::pow(2 * M_PI, 3) / (4 * M_PI * std::abs(det)));
    while (true) {
        int n[3];
        for (int d = 0; d < 3; ++d) n[d] = int(std::ceil(radius * lengths[d] / (2 * M_PI)));
        std::vector<std::pair<double, std::array<double, 3>>> found;
        for (int i = -n[0]; i <= n[0]; ++i)
            for (int j = -n[1]; j <= n[1]; ++j)
                for (int k = -n[2]; k <= n[2]; ++k) {
                    const int first = i != 0 ? i : (j != 0 ? j : k);
                    if (first <= 0) continue;  // half space, no k = 0
                    std::array<double, 3> v;
                    for (int d = 0; d < 3; ++d) v[d] = i * b[d] + j * b[3 + d] + k * b[6 + d];
                    const double norm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                    if (norm <= radius) found.push_back({norm, v});
                }
        if (int(found.size()) >= count) {
            std::stable_sort(found.begin(), found.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
            for (int c = 0; c < count; ++c) out.insert(out.end(), found[c].second.begin(), found[c].second.end());
            return out;
        }
        radius *= 1.5;
    }
}

// Inverse of a symmetric positive definite 4x4 (row-major) by Gauss-Jordan with partial pivoting.
// Inverse of a 3x3 cell (rows = lattice vectors, row-major): fractional coordinates f = x C^-1.
std::array<double, 9> inverse_cell(const std::array<double, 9>& c)
{
    const double det = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6])
        + c[2] * (c[3] * c[7] - c[4] * c[6]);
    return {(c[4] * c[8] - c[5] * c[7]) / det, (c[2] * c[7] - c[1] * c[8]) / det, (c[1] * c[5] - c[2] * c[4]) / det,
            (c[5] * c[6] - c[3] * c[8]) / det, (c[0] * c[8] - c[2] * c[6]) / det, (c[2] * c[3] - c[0] * c[5]) / det,
            (c[3] * c[7] - c[4] * c[6]) / det, (c[1] * c[6] - c[0] * c[7]) / det, (c[0] * c[4] - c[1] * c[3]) / det};
}

std::array<double, 16> inverse4(std::array<double, 16> a)
{
    std::array<double, 16> inv{};
    for (int r = 0; r < 4; ++r) inv[5 * r] = 1.0;
    for (int c = 0; c < 4; ++c) {
        int pivot = c;
        for (int r = c + 1; r < 4; ++r)
            if (std::abs(a[4 * r + c]) > std::abs(a[4 * pivot + c])) pivot = r;
        if (pivot != c)
            for (int k = 0; k < 4; ++k) {
                std::swap(a[4 * c + k], a[4 * pivot + k]);
                std::swap(inv[4 * c + k], inv[4 * pivot + k]);
            }
        const double p = a[5 * c];
        if (not (std::abs(p) > 0)) throw std::runtime_error("MACEVQCuda: singular block in the Jacobi preconditioner");
        for (int k = 0; k < 4; ++k) {
            a[4 * c + k] /= p;
            inv[4 * c + k] /= p;
        }
        for (int r = 0; r < 4; ++r) {
            if (r == c) continue;
            const double f = a[4 * r + c];
            for (int k = 0; k < 4; ++k) {
                a[4 * r + k] -= f * a[4 * c + k];
                inv[4 * r + k] -= f * inv[4 * c + k];
            }
        }
    }
    return inv;
}
} // namespace

bool MACEVQCuda::prepare_preconditioner(const std::vector<double>& keep, const std::array<double, 9>& cell)
{
    auto& d = *device;
    if (cg_preconditioner == "none") return false;
    if (cg_preconditioner != "block_jacobi" and cg_preconditioner != "two_level")
        throw std::invalid_argument("MACEVQCuda: cg_preconditioner must be 'none', 'block_jacobi' or 'two_level'");
    if (cg_coarse_waves < 1 or cg_coarse_rebuild_every < 1)
        throw std::invalid_argument("MACEVQCuda: cg_coarse_waves and cg_coarse_rebuild_every must be >= 1");
    const int N = num_nodes;
    const size_t nn = N;
    if (N == 0) return false;
    // A stale coarse space keeps the solution exact and only costs iterations, so besides the changes that alter its
    // shape or meaning, rebuild only after cg_coarse_rebuild_every solves, on a cell change above 2% (a barostat moves
    // the cell every step), or when the solves slow down (see note_coarse_iterations).
    double cell_change = 0.0, cell_size = 0.0;
    for (int k = 0; k < 9; ++k) {
        cell_change = std::max(cell_change, std::abs(cell[k] - d.coarse_cell[k]));
        cell_size = std::max(cell_size, std::abs(cell[k]));
    }
    // RMS minimum-image displacement of the atoms carrying free monopoles since the build. A relabelling of the atoms
    // (LAMMPS atom sorting, a reordered ASE Atoms) scrambles the per-atom plane-wave values of Q, and such a coarse
    // space is far worse than none (703 vs 35 iterations, check_adaptive.py): rebuild at once above 1 A. Thermal
    // motion stays well below; diffusing free atoms rebuild every few hundred steps at most.
    bool moved = false;
    if (d.coarse_ready and d.coarse_positions.size() == d.positions.size() and d.volume > 0) {
        const auto inverse = inverse_cell(d.coarse_cell);
        double sum = 0.0;
        int count = 0;
        for (int i = 0; i < N; ++i) {
            if (not (keep[4 * i] > 0)) continue;
            double delta[3], fractional[3];
            for (int a = 0; a < 3; ++a) delta[a] = d.positions[3 * i + a] - d.coarse_positions[3 * i + a];
            for (int b = 0; b < 3; ++b) {
                fractional[b] = delta[0] * inverse[3 * 0 + b] + delta[1] * inverse[3 * 1 + b] + delta[2] * inverse[3 * 2 + b];
                // periodic directions only (a slab's z is not periodic, and its atoms stay inside the cell)
                if (b < 2 or not d.slab) fractional[b] -= std::nearbyint(fractional[b]);
            }
            for (int a = 0; a < 3; ++a) {
                const double r = fractional[0] * d.coarse_cell[3 * 0 + a] + fractional[1] * d.coarse_cell[3 * 1 + a]
                    + fractional[2] * d.coarse_cell[3 * 2 + a];
                sum += r * r;
            }
            ++count;
        }
        moved = count > 0 and sum / count > 1.0;
        if (moved) ++coarse_relabel_rebuilds;
    }
    const bool rebuild = not d.coarse_valid or moved or d.coarse_uses >= cg_coarse_rebuild_every or d.coarse_types != d.types
        or d.coarse_keep != keep or cell_change > 0.02 * cell_size or d.coarse_preconditioner != cg_preconditioner
        or d.coarse_waves != cg_coarse_waves or d.coarse_mode != d.mode or d.coarse_slab != d.slab
        or d.coarse_float32 != cg_coarse_float32;
    if (rebuild) build_coarse_space(keep, cell);
    ++d.coarse_uses;
    // Per-atom inverse blocks of K (J_ii + F_i) K + (1 - K) for this solve's hardness.
    std::vector<double> blocks(nn * 16);
    for (int i = 0; i < N; ++i) {
        std::array<double, 16> a;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                const double kr = keep[4 * i + r], kc = keep[4 * i + c];
                a[4 * r + c] = kr * (hardness[16 * size_t(i) + 4 * r + c] + d.self_block[4 * r + c]) * kc + (r == c ? 1.0 - kr : 0.0);
            }
        const auto inv = inverse4(a);
        std::copy(inv.begin(), inv.end(), blocks.begin() + 16 * size_t(i));
    }
    auto D = d.buffer<double>("vq_jacobi", nn * 16);
    check(cudaMemcpyAsync(D, blocks.data(), blocks.size() * sizeof(double), cudaMemcpyHostToDevice, d.stream),
          "upload Jacobi blocks");
    return true;
}

void MACEVQCuda::build_coarse_space(const std::vector<double>& keep, const std::array<double, 9>& cell)
{
    auto& d = *device;
    const int N = num_nodes;
    const size_t nn = N, m = nn * 4;
    const auto stream = d.stream;
    d.coarse_valid = false;
    d.coarse_ready = false;
    d.coarse_C = 0;
    coarse_columns = 0;
    // J_ii: the on-site Coulomb block, the same for every atom of a periodic cell (probe atom 0).
    {
        auto probe = d.buffer<double>("vq_probe", m);
        auto column = d.buffer<double>("vq_probe_out", m);
        for (int c = 0; c < 4; ++c) {
            check(cudaMemsetAsync(probe, 0, m * sizeof(double), stream), "clear probe");
            const double one = 1.0;
            check(cudaMemcpyAsync(probe + c, &one, sizeof(double), cudaMemcpyHostToDevice, stream), "set probe");
            coulomb_device(probe, column);
            double out[4];
            check(cudaMemcpyAsync(out, column, 4 * sizeof(double), cudaMemcpyDeviceToHost, stream), "read probe");
            check(cudaStreamSynchronize(stream), "complete probe");
            for (int r = 0; r < 4; ++r) d.self_block[4 * r + c] = out[r];
        }
        for (int r = 0; r < 4; ++r)
            for (int c = r + 1; c < 4; ++c)
                d.self_block[4 * r + c] = d.self_block[4 * c + r] = 0.5 * (d.self_block[4 * r + c] + d.self_block[4 * c + r]);
    }
    d.coarse_types = d.types;
    d.coarse_keep = keep;
    d.coarse_cell = cell;
    d.coarse_preconditioner = cg_preconditioner;
    d.coarse_waves = cg_coarse_waves;
    d.coarse_float32 = cg_coarse_float32;
    d.coarse_mode = d.mode;
    d.coarse_slab = d.slab;
    d.coarse_uses = 0;
    d.coarse_best_its = -1;
    d.coarse_slow_solves = 0;
    d.coarse_positions = d.positions;
    d.coarse_valid = true;
    ++coarse_builds;
    // Plane waves need a periodic cell (pbc T T T, or a slab with its 3D reciprocal sum); clusters: block Jacobi.
    if (cg_preconditioner != "two_level" or d.mode == "realspace" or not (d.volume > 0)) return;
    int n_free = 0;
    for (int i = 0; i < N; ++i) n_free += keep[4 * i] > 0;
    // C = 2 waves + 1 columns: at most the free monopoles and within the CUDA grid limit of the column kernels.
    const int waves = std::max(0, std::min({cg_coarse_waves, (n_free - 1) / 2, 32767}));
    if (n_free == 0) return;  // no free monopole: block Jacobi alone
    const int C = 2 * waves + 1;
    const auto k = plane_wave_vectors(cell, waves);
    auto kd = d.buffer<double>("vq_coarse_k", std::max<size_t>(1, k.size()));
    auto keep_device = d.buffer<double>("vq_coarse_keep", m);
    if (not k.empty()) check(cudaMemcpyAsync(kd, k.data(), k.size() * sizeof(double), cudaMemcpyHostToDevice, stream), "upload coarse k");
    check(cudaMemcpyAsync(keep_device, keep.data(), m * sizeof(double), cudaMemcpyHostToDevice, stream), "upload coarse keep");
    auto Q = d.buffer<double>("vq_coarse_Q", nn * C);
    auto AQ = d.buffer<double>("vq_coarse_AQ", m * C);
    vq_cuda::coarse_patterns<<<dim3((N + 255) / 256, C), 256, 0, stream>>>(N, std::max(waves, 1), kd,
        d.working<double>("positions"), keep_device, Q);
    vq_cuda::normalise_columns<<<C, 256, 0, stream>>>(N, Q);
    check(cudaGetLastError(), "build coarse patterns");
    // A Q column by column (A = K (J + F) K without the slab term: preconditioner only).
    auto v = d.buffer<double>("vq_coarse_v", m), kv = d.buffer<double>("vq_coarse_kv", m), jv = d.buffer<double>("vq_coarse_jv", m);
    const auto F = d.working<double>("vq_hardness");
    for (int c = 0; c < C; ++c) {
        vq_cuda::expand_monopoles<<<(N + 255) / 256, 256, 0, stream>>>(N, Q + size_t(c) * nn, v);
        vq_cuda::mask_vector<<<(m + 255) / 256, 256, 0, stream>>>(m, keep_device, v, kv);
        coulomb_device(kv, jv);
        vq_cuda::hardness_apply<<<(N + 127) / 128, 128, 0, stream>>>(N, keep_device, F, kv, jv, AQ + size_t(c) * m);
    }
    check(cudaGetLastError(), "build A Q");
    // E = Q^T (A Q)_monopoles, symmetrised; E^+ from its eigendecomposition, keeping eigenvalues above 1e-6 of the
    // largest. Plane waves that coincide on the free atoms (small or crystalline cells: e.g. 29 patterns of rank 21 on
    // a 30-atom slab) make E singular; a shifted Cholesky inverse then amplifies rounding by ~1e8 and the
    // preconditioner loses positive definiteness. Dropping those directions only removes redundant coarse modes.
    auto AQ0 = d.buffer<double>("vq_coarse_AQ0", nn * C);
    vq_cuda::monopole_rows<<<(nn * C + 255) / 256, 256, 0, stream>>>(N, C, AQ, AQ0);
    auto E = d.buffer<double>("vq_coarse_E", size_t(C) * C), Einv = d.buffer<double>("vq_coarse_Einv", size_t(C) * C);
    auto scaled = d.buffer<double>("vq_coarse_scaled", size_t(C) * C);
    const double one = 1.0, zero = 0.0;
    check(cublasDgemm(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, C, C, N, &one, Q, N, AQ0, N, &zero, E, C), "form E");
    vq_cuda::symmetrise_shift<<<dim3((C + 255) / 256, C), 256, 0, stream>>>(C, 0.0, E, Einv);
    check(cudaGetLastError(), "symmetrise E");
    if (not d.solver) {
        check_solver(cusolverDnCreate(&d.solver), "create a handle");
    }
    check_solver(cusolverDnSetStream(d.solver, stream), "set the stream");
    auto eigenvalues = d.buffer<double>("vq_coarse_eigenvalues", C);
    int work = 0;
    check_solver(cusolverDnDsyevd_bufferSize(d.solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, C, E, C,
                                             eigenvalues, &work), "size the eigendecomposition");
    auto workspace = d.buffer<double>("vq_coarse_work", std::max(1, work));
    auto info = d.buffer<int>("vq_coarse_info", 1);
    check_solver(cusolverDnDsyevd(d.solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, C, E, C, eigenvalues,
                                  workspace, work, info), "eigendecompose E");
    int status = 0;
    std::vector<double> lambda(C);
    check(cudaMemcpyAsync(&status, info, sizeof(int), cudaMemcpyDeviceToHost, stream), "read eigendecomposition status");
    check(cudaMemcpyAsync(lambda.data(), eigenvalues, C * sizeof(double), cudaMemcpyDeviceToHost, stream), "read eigenvalues");
    check(cudaStreamSynchronize(stream), "complete eigendecomposition");
    if (status != 0 or not (lambda[C - 1] > 0)) return;  // no usable coarse space: block Jacobi alone
    int rank = 0;
    for (double& value : lambda) {
        const bool kept = value > 1e-6 * lambda[C - 1];
        rank += kept;
        value = kept ? 1.0 / value : 0.0;
    }
    check(cudaMemcpyAsync(eigenvalues, lambda.data(), C * sizeof(double), cudaMemcpyHostToDevice, stream), "upload inverse eigenvalues");
    // E^+ = V diag(1/lambda) V^T (V in E, column-major).
    check(cublasDdgmm(d.blas, CUBLAS_SIDE_RIGHT, C, C, E, C, eigenvalues, 1, scaled, C), "scale eigenvectors");
    check(cublasDgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_T, C, C, C, &one, scaled, C, E, C, &zero, Einv, C), "form E^+");
    if (cg_coarse_float32) {  // float32 copies only when they are used (changing the flag rebuilds)
        auto Qf = d.buffer<float>("vq_coarse_Qf", nn * C);
        auto AQf = d.buffer<float>("vq_coarse_AQf", m * C);
        vq_cuda::to_float<<<(nn * C + 255) / 256, 256, 0, stream>>>(nn * C, Q, Qf);
        vq_cuda::to_float<<<(m * C + 255) / 256, 256, 0, stream>>>(m * C, AQ, AQf);
        check(cudaGetLastError(), "convert the coarse space to float32");
    }
    check(cudaStreamSynchronize(stream), "complete E^+");
    d.coarse_C = C;
    d.coarse_ready = true;
    coarse_columns = rank;
}

void MACEVQCuda::apply_preconditioner(const std::vector<double>& r, std::vector<double>& z)
{
    auto& d = *device;
    const size_t m = size_t(num_nodes) * 4;
    z.resize(m);
    auto rd = d.buffer<double>("vq_pc_r", m), out = d.buffer<double>("vq_pc_out", m);
    check(cudaMemcpyAsync(rd, r.data(), m * sizeof(double), cudaMemcpyHostToDevice, d.stream), "upload preconditioner input");
    apply_preconditioner_device(rd, out);
    check(cudaMemcpyAsync(z.data(), out, m * sizeof(double), cudaMemcpyDeviceToHost, d.stream), "read preconditioner output");
    check(cudaStreamSynchronize(d.stream), "complete the preconditioner");
}

// out = M rd on the device, no copies or syncs (rd, out: device vectors of 4N; out must not alias rd).
void MACEVQCuda::apply_preconditioner_device(const double* rd, double* out)
{
    auto& d = *device;
    const int N = num_nodes, C = d.coarse_C;
    const size_t nn = N, m = nn * 4;
    const auto stream = d.stream;
    auto y = d.buffer<double>("vq_pc_y", m);
    const auto keep_device = d.working<double>("vq_solve_keep");
    const auto D = d.working<double>("vq_jacobi");
    if (not d.coarse_ready) {
        vq_cuda::block_apply<<<(N + 255) / 256, 256, 0, stream>>>(N, D, rd, y);
        vq_cuda::finish_preconditioner<<<(N + 255) / 256, 256, 0, stream>>>(N, keep_device, y, nullptr, out);
    } else {
        // P r = W^T D^-1 W r + Q E^-1 Q^T r, W = I - A Q E^-1 Q^T (Q has monopole entries only).
        const auto Q = d.working<double>("vq_coarse_Q"), AQ = d.working<double>("vq_coarse_AQ");
        const auto Einv = d.working<double>("vq_coarse_Einv");
        auto g = d.buffer<double>("vq_pc_g", C), a = d.buffer<double>("vq_pc_a", C), h = d.buffer<double>("vq_pc_h", C);
        auto bb = d.buffer<double>("vq_pc_b", C), t = d.buffer<double>("vq_pc_t", m), u = d.buffer<double>("vq_pc_u", nn);
        const double one = 1.0, zero = 0.0, minus = -1.0;
        if (cg_coarse_float32) {
            // The same products with the float32 copies (bandwidth-bound: half the bytes).
            const auto Qf = d.working<float>("vq_coarse_Qf"), AQf = d.working<float>("vq_coarse_AQf");
            vq_cuda::gemv_t_f32<<<C, 256, 0, stream>>>(N, Qf, rd, 4, g);
            check(cublasDgemv(d.blas, CUBLAS_OP_N, C, C, &one, Einv, C, g, 1, &zero, a, 1), "E^-1 Q^T r");
            vq_cuda::gemv_n_f32<<<(int(m) + vq_cuda::kGemvRows - 1) / vq_cuda::kGemvRows, dim3(vq_cuda::kGemvRows, vq_cuda::kGemvSplit), 0, stream>>>(int(m), C, AQf, a, -1.0, rd, t);
            vq_cuda::block_apply<<<(N + 255) / 256, 256, 0, stream>>>(N, D, t, y);
            vq_cuda::gemv_t_f32<<<C, 256, 0, stream>>>(int(m), AQf, y, 1, h);
            check(cublasDgemv(d.blas, CUBLAS_OP_N, C, C, &one, Einv, C, h, 1, &zero, bb, 1), "E^-1 (A Q)^T y");
            check(cublasDaxpy(d.blas, C, &minus, bb, 1, a, 1), "a - b");
            vq_cuda::gemv_n_f32<<<(N + vq_cuda::kGemvRows - 1) / vq_cuda::kGemvRows, dim3(vq_cuda::kGemvRows, vq_cuda::kGemvSplit), 0, stream>>>(N, C, Qf, a, 1.0, nullptr, u);
        } else {
        check(cublasDgemv(d.blas, CUBLAS_OP_T, N, C, &one, Q, N, rd, 4, &zero, g, 1), "Q^T r");
        check(cublasDgemv(d.blas, CUBLAS_OP_N, C, C, &one, Einv, C, g, 1, &zero, a, 1), "E^-1 Q^T r");
        check(cudaMemcpyAsync(t, rd, m * sizeof(double), cudaMemcpyDeviceToDevice, stream), "copy r");
        check(cublasDgemv(d.blas, CUBLAS_OP_N, int(m), C, &minus, AQ, int(m), a, 1, &one, t, 1), "W r");
        vq_cuda::block_apply<<<(N + 255) / 256, 256, 0, stream>>>(N, D, t, y);
        check(cublasDgemv(d.blas, CUBLAS_OP_T, int(m), C, &one, AQ, int(m), y, 1, &zero, h, 1), "(A Q)^T y");
        check(cublasDgemv(d.blas, CUBLAS_OP_N, C, C, &one, Einv, C, h, 1, &zero, bb, 1), "E^-1 (A Q)^T y");
        check(cublasDaxpy(d.blas, C, &minus, bb, 1, a, 1), "a - b");
        check(cublasDgemv(d.blas, CUBLAS_OP_N, N, C, &one, Q, N, a, 1, &zero, u, 1), "Q (a - b)");
        }
        vq_cuda::finish_preconditioner<<<(N + 255) / 256, 256, 0, stream>>>(N, keep_device, y, u, out);
    }
    check(cudaGetLastError(), "apply the preconditioner");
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
        {
            std::vector<double> signature(keep.begin(), keep.end());
            signature.push_back(t);
            signature.insert(signature.end(), external_field.begin(), external_field.end());
            d.warm.set_problem(std::move(signature));
        }
        std::vector<double> dp;
        if (not (cg_warm_start and d.warm.guess(d.types, cg_extrapolation_order, m, dp))) dp.assign(m, 0.0);
        // Device-resident CG (cg_device_loop): every vector stays on the GPU, one status read per iteration
        // (mace_vq_solver_device.cuh). The host loops above/below remain for cg_device_loop = false.
        const auto positions_device = d.working<double>("positions");
        auto slab_partials = d.buffer<double>("vq_slab_partials", vq_device_solver::kBlocks);
        auto slab_scalars = d.buffer<vq_device_solver::Scalars>("vq_slab_scalars", 1);
        vq_device_solver::DeviceApply apply_device = [&](const double* v, double* out) {
            vq_cuda::mask_vector<<<(m + 255) / 256, 256, 0, d.stream>>>(m, keep_device, v, kv_device);
            coulomb_device(kv_device, jv_device);
            vq_cuda::hardness_apply<<<(n + 127) / 128, 128, 0, d.stream>>>(n, keep_device, F_device, kv_device,
                                                                         jv_device, out);
            if (d.slab) {
                // Slab term on kv (as the host apply): keep * (field_constant/V) M_z [z_i, 0, 1, 0].
                vq_cuda::slab_moment_partial<<<vq_device_solver::kBlocks, vq_device_solver::kThreads, 0, d.stream>>>(
                    n, kv_device, positions_device, slab_partials);
                vq_device_solver::dot_finish<<<1, vq_device_solver::kThreads, 0, d.stream>>>(slab_partials, slab_scalars,
                                                                                         vq_device_solver::STORE_DOT);
                vq_cuda::slab_add<<<(n + 255) / 256, 256, 0, d.stream>>>(n, keep_device, positions_device, slab_scalars,
                                                                       d.electrostatic.field_constant / d.volume, out);
            }
            check(cudaGetLastError(), "apply the solve operator");
        };
        // dp changes only on success, so a failed preconditioned solve leaves the guess for the fallback.
        auto device_solve = [&](bool preconditioned) {
            vq_device_solver::Buffers w{};
            w.x = d.buffer<double>("vq_dcg_x", m);
            w.b = d.buffer<double>("vq_dcg_b", m);
            w.e = d.buffer<double>("vq_dcg_e", m);
            w.r = d.buffer<double>("vq_dcg_r", m);
            w.pr = d.buffer<double>("vq_dcg_pr", m);
            w.z = d.buffer<double>("vq_dcg_z", m);
            w.d = d.buffer<double>("vq_dcg_d", m);
            w.q = d.buffer<double>("vq_dcg_q", m);
            w.pb = d.buffer<double>("vq_dcg_pb", m);
            w.me = d.buffer<double>("vq_dcg_me", m);
            w.partials = d.buffer<double>("vq_dcg_partials", vq_device_solver::kBlocks);
            w.scalars = d.buffer<vq_device_solver::Scalars>("vq_dcg_scalars", 1);
            w.keep = keep_device;
            if (m) {
                check(cudaMemcpyAsync(w.x, dp.data(), m * sizeof(double), cudaMemcpyHostToDevice, d.stream), "upload CG guess");
                check(cudaMemcpyAsync(w.b, b.data(), m * sizeof(double), cudaMemcpyHostToDevice, d.stream), "upload CG rhs");
                check(cudaMemcpyAsync(w.e, e.data(), m * sizeof(double), cudaMemcpyHostToDevice, d.stream), "upload CG constraint");
            }
            vq_device_solver::DeviceApply precondition;
            if (preconditioned) precondition = [&](const double* r, double* z) { apply_preconditioner_device(r, z); };
            auto result = vq_device_solver::projected_pcg(apply_device, precondition, m, t, w, cg_tol, cg_max_iter, d.stream);
            if (m) {
                check(cudaMemcpyAsync(dp.data(), w.x, m * sizeof(double), cudaMemcpyDeviceToHost, d.stream), "read CG solution");
                check(cudaStreamSynchronize(d.stream), "complete the CG solve");
            }
            return result;
        };
        const bool device_loop = cg_device_loop and n >= cg_device_loop_min_atoms;
        auto solve_pcg = [&]() {
            if (device_loop) return device_solve(true);
            return vq_projected_pcg(apply, [&](const std::vector<double>& r, std::vector<double>& z) { apply_preconditioner(r, z); },
                                    b, e, keep, t, dp, cg_tol, cg_max_iter);
        };
        auto solve_cg = [&]() {
            if (device_loop) return device_solve(false);
            return vq_projected_cg(apply, b, e, keep, t, dp, cg_tol, cg_max_iter);
        };
        VQSolveResult solve;
        if (prepare_preconditioner(keep, cell)) {
            const auto guess = dp;
            try {
                solve = solve_pcg();
                // Adaptive rebuild: two consecutive solves slower than 1.25 x the fastest since the build (+2) mean the
                // coarse space has gone stale (atoms carrying free monopoles moved); rebuild before the next solve.
                if (d.coarse_ready) {
                    const int best = d.coarse_best_its;
                    if (best < 0 or solve.iterations < best) d.coarse_best_its = solve.iterations;
                    d.coarse_slow_solves = best >= 0 and solve.iterations > 1.25 * best + 2 ? d.coarse_slow_solves + 1 : 0;
                    if (d.coarse_slow_solves >= 2) {
                        d.coarse_valid = false;
                        ++coarse_adaptive_rebuilds;
                    }
                }
            } catch (const std::runtime_error&) {
                // Breakdown of the preconditioned recurrence (preconditioner not positive definite on this
                // problem, e.g. an indefinite hardness block): solve again without it and rebuild next time.
                d.coarse_valid = false;
                ++preconditioner_fallbacks;
                dp = guess;
                solve = solve_cg();
            }
        } else {
            solve = solve_cg();
        }
        for (double value : dp)
            if (not finite_value(value)) throw std::invalid_argument("MACEVQCuda: delta_density: nonfinite solution");
        d.warm.push(dp, d.types, cg_extrapolation_order, d.positions);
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

void MACEVQCuda::compute_energy_forces_device_graph(std::span<const int> types, const int* device_types, int edges,
    const int* device_senders, const int* device_receivers, const double* device_vectors,
    std::span<const double> positions, const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
    const std::string& pbc_handling, const std::array<double, 3>& external_field, bool compute_stress)
{
    if (edges < 0 or (not types.empty() and not device_types)
        or (edges and (not device_senders or not device_receivers or not device_vectors)))
        throw std::invalid_argument("MACEVQCuda: invalid device graph buffers");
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
    compute_energy_forces(types, {}, {}, {}, positions, cell, pbc, pbc_handling, external_field, compute_stress);
}

const double* MACEVQCuda::forces_device() const
{
    if (not has_force_results) throw std::runtime_error("MACEVQCuda: no forces computed");
    return device->working<double>("forces");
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
    device->coarse_valid = false;  // the operator changed: rebuild the preconditioner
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
