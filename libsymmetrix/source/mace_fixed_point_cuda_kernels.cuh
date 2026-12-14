#pragma once
// Kernels of MACEFixedPointCuda (the mace-tools FixedPointCore model by Chuck Witt, Niamh O'Neill and William J Baldwin).
// Per-atom work runs one block per atom with C threads (one per channel; C a multiple of 32 up to 256). Hidden features use the
// backbone layout [l][node][m][channel]: l = 0 block N x C, then the l = 1 block N x 3 x C. T is the storage type of
// the hidden-feature intermediates (float: head_precision "network", double: "float64"); arithmetic is float64.
#include <cuda_runtime.h>

namespace fp_cuda {
namespace {

constexpr int max_mlp_layers = 6;

struct MLPDevice {
    int layers = 0, max_width = 0;
    int in[max_mlp_layers] = {}, out[max_mlp_layers] = {}, activation[max_mlp_layers] = {};
    double scale[max_mlp_layers] = {};
    const double* weights[max_mlp_layers] = {};
    const float* weights32[max_mlp_layers] = {};  // float32 copies (tangent streams of nonlinear_update_mixed)
};

__device__ __forceinline__ double warp_sum(double value)
{
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(~0u, value, offset);
    return value;
}

// Sums K values over the block (C threads); thread 0 holds the results. shared: K * C / 32 doubles.
template <int C, int K>
__device__ __forceinline__ void block_sum(double (&value)[K], double* shared)
{
    constexpr int warps = C / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const double s = warp_sum(value[k]);
        if (lane == 0) shared[k * warps + warp] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int k = 0; k < K; ++k) {
            double s = 0;
            for (int w = 0; w < warps; ++w) s += shared[k * warps + w];
            value[k] = s;
        }
    }
    __syncthreads();
}

// Index of component lm (0: l = 0; 1..3: l = 1, m) of node i, channel u, in the backbone layout.
__device__ __forceinline__ size_t hidden_index(int N, int C, int i, int lm, int u)
{
    return lm == 0 ? size_t(i) * C + u : size_t(N) * C + (size_t(i) * 3 + (lm - 1)) * C + u;
}

template <class A, class B>
__global__ void convert(size_t n, const A* in, B* out)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = B(in[i]);
}

// rho0_i = sum_t scale_t[z] L_t(H_t)_i + [formal_z, 0, 0, 0]; the monopole of a masked atom is the formal charge
// (fixed_monopole_value "formal"). w: [2 layers][2 l][C]; scale: [2][species].
template <int C>
__global__ void local_density(int N, int species, const int* types, const float* H1, const float* H2, const double* w,
                              const double* scale, const double* formal, const int* mask, bool fix_formal, double* rho0)
{
    __shared__ double shared[4 * C / 32];
    const int i = blockIdx.x, u = threadIdx.x, z = types[i];
    double acc[4] = {0, 0, 0, 0};
    for (int t = 0; t < 2; ++t) {
        const float* H = t == 0 ? H1 : H2;
        const double s = scale[t * species + z];
        acc[0] += s * double(H[hidden_index(N, C, i, 0, u)]) * w[(t * 2 + 0) * C + u];
        for (int m = 0; m < 3; ++m) acc[1 + m] += s * double(H[hidden_index(N, C, i, 1 + m, u)]) * w[(t * 2 + 1) * C + u];
    }
    block_sum<C, 4>(acc, shared);
    if (u == 0) {
        rho0[size_t(i) * 4] = (mask != nullptr and fix_formal and mask[i] != 0) ? formal[z] : acc[0] + formal[z];
        for (int m = 0; m < 3; ++m) rho0[size_t(i) * 4 + 1 + m] = acc[1 + m];
    }
}

// yA = [S0 x0 | S1 x1], yB = [S1 x0 | S0 x1] (S: element-select columns [species][2][C]).
template <class T>
__global__ void select_inputs(int N, int C, const int* types, const T* x, const double* S, T* yA, T* yB)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * 4 * C) return;
    const size_t scalars = size_t(N) * C;
    const bool vector = k >= scalars;
    const int i = vector ? int((k - scalars) / (3 * C)) : int(k / C), u = int(k % C);
    const double* s = S + size_t(types[i]) * 2 * C;
    const double value = double(x[k]);
    yA[k] = T(value * s[vector ? C + u : u]);
    yB[k] = T(value * s[vector ? u : C + u]);
}

// Affine family: c_i = D_i R_i . inv0_i and A_i[:, j] = D_i R_i . inv_ij with inv0 = sum_lm x (Lx D), inv_ij =
// sum_lm x P[z][j] and R_i[c] = M_{l_c} (x_i[l_c, m_c] S_z[c]) (R holds R_i in the hidden layout).
template <int C, class T>
__global__ void affine_blocks(int N, int F, const int* types, const T* x, const T* Dm, const T* R, const double* P,
                              const double* D, double* A, double* c)
{
    __shared__ double shared[4 * C / 32];
    const int i = blockIdx.x, u = threadIdx.x, z = types[i];
    double xv[4], r[4];
    for (int lm = 0; lm < 4; ++lm) {
        xv[lm] = double(x[hidden_index(N, C, i, lm, u)]);
        r[lm] = double(R[hidden_index(N, C, i, lm, u)]);
    }
    double inv = 0;
    for (int lm = 0; lm < 4; ++lm) inv += xv[lm] * double(Dm[hidden_index(N, C, i, lm, u)]);
    double acc[4];
    for (int k = 0; k < 4; ++k) acc[k] = r[k] * inv;
    block_sum<C, 4>(acc, shared);
    if (u == 0)
        for (int k = 0; k < 4; ++k) c[size_t(i) * 4 + k] = D[size_t(i) * 4 + k] * acc[k];
    for (int j = 0; j < F; ++j) {
        const double* p = P + (size_t(z) * F + j) * 4 * C;
        double invj = 0;
        for (int lm = 0; lm < 4; ++lm) invj += xv[lm] * p[lm * C + u];
        for (int k = 0; k < 4; ++k) acc[k] = r[k] * invj;
        block_sum<C, 4>(acc, shared);
        if (u == 0)
            for (int k = 0; k < 4; ++k) A[(size_t(i) * 4 + k) * F + j] = D[size_t(i) * 4 + k] * acc[k];
    }
}

// Non-linear family, per structure: the skip part select(tp_skip(x, m)) = K_i . m (KA = yA [W_000 | W_101],
// KB = yB [W_011 | W_110]) gives A_skip[:, j] = K_i . (W_z e_j) and c_skip = K_i . Lx; scaled by D_i s_z, as is
// Rs_i = D_i s_z R_i ([N][4][C], for U_mlp = Rs h and A_mlp = Rs dh/dv).
template <int C, class T>
__global__ void nonlinear_blocks(int N, int F, const int* types, const T* Lx, const T* KA, const T* KB, const T* R,
                                 const double* Wz, const double* scale, const double* D, double* A_skip, double* c_skip,
                                 double* Rs)
{
    __shared__ double shared[4 * C / 32];
    const int i = blockIdx.x, u = threadIdx.x, z = types[i];
    double ka[4], kb[4], d[4];
    for (int lm = 0; lm < 4; ++lm) {
        ka[lm] = double(KA[hidden_index(N, C, i, lm, u)]);
        kb[lm] = double(KB[hidden_index(N, C, i, lm, u)]);
        d[lm] = D[size_t(i) * 4 + lm] * scale[z];
        Rs[(size_t(i) * 4 + lm) * C + u] = d[lm] * double(R[hidden_index(N, C, i, lm, u)]);
    }
    // U_skip[0] = ka0 . m0 + sum_m kb[1+m] . m1[m];  U_skip[1+m] = kb0 . m1[m] + ka[1+m] . m0
    auto contract = [&](const double (&m)[4], double (&out)[4]) {
        out[0] = ka[0] * m[0] + kb[1] * m[1] + kb[2] * m[2] + kb[3] * m[3];
        for (int k = 0; k < 3; ++k) out[1 + k] = kb[0] * m[1 + k] + ka[1 + k] * m[0];
    };
    double m[4], acc[4];
    for (int lm = 0; lm < 4; ++lm) m[lm] = double(Lx[hidden_index(N, C, i, lm, u)]);
    contract(m, acc);
    block_sum<C, 4>(acc, shared);
    if (u == 0)
        for (int k = 0; k < 4; ++k) c_skip[size_t(i) * 4 + k] = d[k] * acc[k];
    for (int j = 0; j < F; ++j) {
        const double* w = Wz + (size_t(z) * F + j) * 4 * C;
        for (int lm = 0; lm < 4; ++lm) m[lm] = w[lm * C + u];
        contract(m, acc);
        block_sum<C, 4>(acc, shared);
        if (u == 0)
            for (int k = 0; k < 4; ++k) A_skip[(size_t(i) * 4 + k) * F + j] = d[k] * acc[k];
    }
}

// Non-linear family, per field-feature vector v: m0 = Lx0 + W_z,0 v, h = MLP(m0) with forward-mode tangents along the F
// unit vectors, U = c_skip + A_skip v + Rs h and A = A_skip + Rs dh/dv. Dynamic shared memory: 2 (1 + F) max_width
// doubles. Without an MLP, h = m0.
template <int C, class T>
__global__ void nonlinear_update(int N, int F, const int* types, const double* v, const T* Lx, const double* Wz,
                                 MLPDevice mlp, const double* A_skip, const double* c_skip, const double* Rs, double* U,
                                 double* A)
{
    extern __shared__ double buffers[];
    __shared__ double shared[4 * C / 32];
    const int i = blockIdx.x, u = threadIdx.x, z = types[i], streams = 1 + F;
    const int width = mlp.layers > 0 ? mlp.max_width : C;
    double* in = buffers;
    double* out = buffers + size_t(streams) * width;
    const double* vi = v + size_t(i) * F;
    {
        double m0 = double(Lx[hidden_index(N, C, i, 0, u)]);
        for (int j = 0; j < F; ++j) {
            const double w = Wz[(size_t(z) * F + j) * 4 * C + u];
            m0 += vi[j] * w;
            in[(1 + j) * width + u] = w;
        }
        in[u] = m0;
    }
    __syncthreads();
    for (int layer = 0; layer < mlp.layers; ++layer) {
        const int n_in = mlp.in[layer], n_out = mlp.out[layer];
        const double* W = mlp.weights[layer];
        for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
            for (int s = 0; s < streams; ++s) {
                double acc = 0;
                for (int k = 0; k < n_in; ++k) acc += in[s * width + k] * W[size_t(k) * n_out + o];
                out[s * width + o] = acc;
            }
            if (mlp.activation[layer]) {
                const double zv = out[o], sig = 1.0 / (1.0 + exp(-zv)), scale = mlp.scale[layer];
                const double derivative = scale * sig * (1.0 + zv * (1.0 - sig));
                out[o] = scale * zv * sig;
                for (int s = 1; s < streams; ++s) out[s * width + o] *= derivative;
            }
        }
        __syncthreads();
        double* swap = in;
        in = out;
        out = swap;
    }
    double r[4];
    for (int k = 0; k < 4; ++k) r[k] = Rs[(size_t(i) * 4 + k) * C + u];
    double acc[4];
    for (int k = 0; k < 4; ++k) acc[k] = r[k] * in[u];
    block_sum<C, 4>(acc, shared);
    if (u == 0)
        for (int k = 0; k < 4; ++k) {
            double value = c_skip[size_t(i) * 4 + k] + acc[k];
            for (int j = 0; j < F; ++j) value += A_skip[(size_t(i) * 4 + k) * F + j] * vi[j];
            U[size_t(i) * 4 + k] = value;
        }
    for (int j = 0; j < F; ++j) {
        for (int k = 0; k < 4; ++k) acc[k] = r[k] * in[(1 + j) * width + u];
        block_sum<C, 4>(acc, shared);
        if (u == 0)
            for (int k = 0; k < 4; ++k)
                A[(size_t(i) * 4 + k) * F + j] = A_skip[(size_t(i) * 4 + k) * F + j] + acc[k];
    }
}

// nonlinear_update with the F tangent streams (the Jacobian A) in float32 and the value stream (U, hence the Newton
// residual) in float64 (stage 13: the float64 kernel is bound by the float64 rate of consumer GPUs, 9 streams of
// MLP products per atom). A only steers GMRES and the adjoint, whose refinement residual uses the float64 U path
// derivatives through A: float32-accurate A changes forces at the 1e-7 relative level. Dynamic shared memory:
// 2 width doubles + 2 F width floats.
template <int C, class T>
__global__ void nonlinear_update_mixed(int N, int F, const int* types, const double* v, const T* Lx, const double* Wz,
                                       MLPDevice mlp, const double* A_skip, const double* c_skip, const double* Rs,
                                       double* U, double* A)
{
    extern __shared__ double buffers[];
    __shared__ double shared[4 * C / 32];
    const int i = blockIdx.x, u = threadIdx.x, z = types[i];
    const int width = mlp.layers > 0 ? mlp.max_width : C;
    double* in = buffers;
    double* out = buffers + width;
    float* tin = reinterpret_cast<float*>(buffers + 2 * width);
    float* tout = tin + size_t(F) * width;
    const double* vi = v + size_t(i) * F;
    {
        double m0 = double(Lx[hidden_index(N, C, i, 0, u)]);
        for (int j = 0; j < F; ++j) {
            const double w = Wz[(size_t(z) * F + j) * 4 * C + u];
            m0 += vi[j] * w;
            tin[j * width + u] = float(w);
        }
        in[u] = m0;
    }
    __syncthreads();
    for (int layer = 0; layer < mlp.layers; ++layer) {
        const int n_in = mlp.in[layer], n_out = mlp.out[layer];
        const double* W = mlp.weights[layer];
        const float* W32 = mlp.weights32[layer];
        for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
            double acc = 0;
            for (int k = 0; k < n_in; ++k) acc += in[k] * W[size_t(k) * n_out + o];
            out[o] = acc;
            for (int s = 0; s < F; ++s) {
                float t = 0;
                for (int k = 0; k < n_in; ++k) t += tin[s * width + k] * W32[size_t(k) * n_out + o];
                tout[s * width + o] = t;
            }
            if (mlp.activation[layer]) {
                const double zv = acc, sig = 1.0 / (1.0 + exp(-zv)), scale = mlp.scale[layer];
                const float derivative = float(scale * sig * (1.0 + zv * (1.0 - sig)));
                out[o] = scale * zv * sig;
                for (int s = 0; s < F; ++s) tout[s * width + o] *= derivative;
            }
        }
        __syncthreads();
        double* swap = in;
        in = out;
        out = swap;
        float* tswap = tin;
        tin = tout;
        tout = tswap;
    }
    double r[4];
    for (int k = 0; k < 4; ++k) r[k] = Rs[(size_t(i) * 4 + k) * C + u];
    double acc[4];
    for (int k = 0; k < 4; ++k) acc[k] = r[k] * in[u];
    block_sum<C, 4>(acc, shared);
    if (u == 0)
        for (int k = 0; k < 4; ++k) {
            double value = c_skip[size_t(i) * 4 + k] + acc[k];
            for (int j = 0; j < F; ++j) value += A_skip[(size_t(i) * 4 + k) * F + j] * vi[j];
            U[size_t(i) * 4 + k] = value;
        }
    for (int j = 0; j < F; ++j) {
        for (int k = 0; k < 4; ++k) acc[k] = r[k] * double(tin[j * width + u]);
        block_sum<C, 4>(acc, shared);
        if (u == 0)
            for (int k = 0; k < 4; ++k)
                A[(size_t(i) * 4 + k) * F + j] = A_skip[(size_t(i) * 4 + k) * F + j] + acc[k];
    }
}

// Affine family: U = c + A v.
__global__ void affine_update(int N, int F, const double* v, const double* A, const double* c, double* U)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= 4 * N) return;
    const int i = k / 4;
    double value = c[k];
    for (int j = 0; j < F; ++j) value += A[size_t(k) * F + j] * v[size_t(i) * F + j];
    U[k] = value;
}

// ---- Solver per-atom kernels (section 3.3 of the port plan) ----
struct Vec3 {
    double x, y, z;
};

// e_i[f] = sum_c M[f][c] node_i[order[c]], node_i = [r_i . E, E_x, E_y, E_z] (external potential 0).
__global__ void external_features(int N, int F, const double* positions, Vec3 E, const double* M, int4 order,
                                  double* e)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double* r = positions + size_t(i) * 3;
    const double node[4] = {r[0] * E.x + r[1] * E.y + r[2] * E.z, E.x, E.y, E.z};
    const double permuted[4] = {node[order.x], node[order.y], node[order.z], node[order.w]};
    for (int f = 0; f < F; ++f) {
        double value = 0;
        for (int c = 0; c < 4; ++c) value += M[f * 4 + c] * permuted[c];
        e[size_t(i) * F + f] = value;
    }
}

// v = (raw + e + (mu - offset) phi) / norms, mu = *mu_device.
__global__ void finish_features(int N, int F, const double* raw, const double* e, const double* mu_device, double offset,
                                const double* phi, const double* norms, double* v)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * F) return;
    const int f = int(k % F);
    v[k] = (raw[k] + e[k] + (*mu_device - offset) * phi[f]) / norms[f];
}

// r = rho - rho0 - U (4N).
__global__ void residual_rows(int N, const double* rho, const double* rho0, const double* U, double* r)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < size_t(N) * 4) r[k] = rho[k] - rho0[k] - U[k];
}

// (J w)_rho = w - A Nrm^-1 (G w + w_mu phi), with raw = G w; w_mu = *w_mu_device (nullptr: 0).
__global__ void jacobian_rows(int N, int F, const double* w, const double* raw, const double* w_mu_device,
                              const double* phi, const double* norms, const double* A, double* out)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * 4) return;
    const size_t i = k / 4;
    const double w_mu = w_mu_device ? *w_mu_device : 0.0;
    double value = w[k];
    for (int f = 0; f < F; ++f) value -= A[k * F + f] * (raw[i * F + f] + w_mu * phi[f]) / norms[f];
    out[k] = value;
}

// t_i[f] = sum_c A_i[c][f] lambda_i[c] / norms[f].
__global__ void transpose_project(int N, int F, const double* lambda, const double* A, const double* norms, double* t)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * F) return;
    const size_t i = k / F;
    const int f = int(k % F);
    double value = 0;
    for (int c = 0; c < 4; ++c) value += A[(i * 4 + c) * F + f] * lambda[i * 4 + c];
    t[k] = value / norms[f];
}

// (J^T lambda)_rho = lambda - G^T t (+ lambda_mu on the monopoles when lambda_mu_device is given).
__global__ void transpose_rows(int N, const double* lambda, const double* Gt, const double* lambda_mu_device, double* out)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * 4) return;
    double value = lambda[k] - Gt[k];
    if (lambda_mu_device and k % 4 == 0) value += *lambda_mu_device;
    out[k] = value;
}

// chi_i = (A_i Nrm^-1 phi)_q.
__global__ void onsite_response(int N, int F, const double* A, const double* phi, const double* norms, double* chi)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double value = 0;
    for (int f = 0; f < F; ++f) value += A[size_t(i) * 4 * F + f] * phi[f] / norms[f];
    chi[i] = value;
}

// *out = scale * *in + constant (one thread).
__global__ void scalar_affine(const double* in, double scale, double constant, double* out)
{
    if (threadIdx.x == 0 and blockIdx.x == 0) *out = scale * *in + constant;
}

// rho = rho_r + alpha (rho0 + U - rho_r).
__global__ void mix_density(int N, const double* rho_r, const double* rho0, const double* U, double alpha, double* rho)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < size_t(N) * 4) rho[k] = rho_r[k] + alpha * (rho0[k] + U[k] - rho_r[k]);
}

// rho_r = rho, rho_r[i, q] += (chi_i / chi_T) dQ (weights 0 if all atoms are fixed).
__global__ void renormalise(int N, const double* rho, const double* chi, double chi_T, double dQ, bool all_fixed,
                            double* rho_r)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * 4) return;
    double value = rho[k];
    if (k % 4 == 0 and not all_fixed) value += chi[k / 4] / chi_T * dQ;
    rho_r[k] = value;
}

// ---- Local electron energy (mace-tools OneBodyMLPFieldReadout / SmoothDevReadout), forward ----
// shared buffers of the electron readout MLP: fixed_point_electron_width(C) doubles each (256 up to C = 128)
template <int C>
constexpr int electron_width = int(fixed_point_electron_width(C));

struct ElectronMLP {
    int layers = 0;
    int in[max_mlp_layers] = {}, out[max_mlp_layers] = {}, activation[max_mlp_layers] = {};
    double scale[max_mlp_layers] = {};
    const double* weights[max_mlp_layers] = {};
    const double* bias[max_mlp_layers] = {};
    const double* weights_t[max_mlp_layers] = {};  // transposed copies [out][in] (coalesced reverse, stage 13)
};

// out[b][c][r] = in[b][r][c] for count matrices of rows x cols.
__global__ void transpose_matrices(int count, int rows, int cols, const double* in, double* out)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t size = size_t(rows) * cols;
    if (k >= size * count) return;
    const size_t b = k / size, r = (k % size) / cols, c = k % cols;
    out[b * size + c * rows + r] = in[k];
}

// Block-wide MLP on shared buffers (in, out: Width doubles each); returns the buffer holding the result.
// pre[layer][o] (optional, [layers][Width]) keeps the pre-activations for the reverse.
template <int Width>
__device__ double* electron_mlp(const ElectronMLP& mlp, double* in, double* out, double* pre = nullptr)
{
    for (int layer = 0; layer < mlp.layers; ++layer) {
        const int n_in = mlp.in[layer], n_out = mlp.out[layer];
        const double* W = mlp.weights[layer];
        for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
            double acc = mlp.bias[layer][o];
            for (int k = 0; k < n_in; ++k) acc += in[k] * W[size_t(k) * n_out + o];
            if (pre) pre[layer * Width + o] = acc;
            if (mlp.activation[layer]) acc = mlp.scale[layer] * acc / (1.0 + exp(-acc));
            out[o] = acc;
        }
        __syncthreads();
        double* swap = in;
        in = out;
        out = swap;
    }
    return in;
}

// OneBodyMLPFieldReadout: q_up = Linear_q(rho + rho0), v_up = Dense_v(v), inv[u] = sum_lm H2[lm][u] ((q_up Dq_l)[lm][u]
// + (v_up Dv_l)[lm][u]), e = MLP(inv). H2: float, backbone layout. q [2][C], qb [C], Vw [F][4C], vb [4C],
// Dq, Dv [2][C][C] (W[in][out]).
template <int C>
__global__ void electron_mlpfield(int N, int F, const float* H2, const double* rho, const double* rho0, const double* v,
                                  const double* q, const double* qb, const double* Vw, const double* vb,
                                  const double* Dq, const double* Dv, ElectronMLP mlp, double* energy)
{
    __shared__ double qup[4 * C], vup[4 * C], buf_a[electron_width<C>], buf_b[electron_width<C>];
    const int i = blockIdx.x, u = threadIdx.x;
    for (int lm = 0; lm < 4; ++lm) {
        const double s = rho[size_t(i) * 4 + lm] + rho0[size_t(i) * 4 + lm];
        qup[lm * C + u] = s * q[(lm > 0) * C + u] + (lm == 0 ? qb[u] : 0.0);
        double acc = vb[lm * C + u];
        for (int f = 0; f < F; ++f) acc += v[size_t(i) * F + f] * Vw[size_t(f) * 4 * C + lm * C + u];
        vup[lm * C + u] = acc;
    }
    __syncthreads();
    double inv = 0;
    for (int lm = 0; lm < 4; ++lm) {
        const double* dq = Dq + size_t(lm > 0) * C * C;
        const double* dv = Dv + size_t(lm > 0) * C * C;
        double acc = 0;
        for (int w = 0; w < C; ++w) acc += qup[lm * C + w] * dq[size_t(w) * C + u] + vup[lm * C + w] * dv[size_t(w) * C + u];
        inv += double(H2[hidden_index(N, C, i, lm, u)]) * acc;
    }
    buf_a[u] = inv;
    __syncthreads();
    const double* result = electron_mlp<electron_width<C>>(mlp, buf_a, buf_b);
    if (u == 0) energy[i] = result[0];
}

// SmoothDevReadout: Delta = (rho - rho0) / max(scale_z, clamp); m = Linear_nf(H2) + Linear_up_q(Delta) (no bias);
// t = uvu(m, m) (paths 000, 110, 011, 101; T[path][v][u] = W[u][v]); raw = MLP([Linear_s(t0), |t1|]);
// e = (sqrt(|Delta|^2 + eps) - offset) raw.
template <int C>
__global__ void electron_smoothdev(int N, const int* types, const float* H2, const double* rho, const double* rho0,
                                   const double* scale, bool has_scale, double clamp, const double* upq,
                                   const double* nf, const double* nfb, const double* T, const double* Ws,
                                   const double* bs, ElectronMLP mlp, double eps, double offset, double* energy)
{
    __shared__ double h[4 * C], m[4 * C], t[4 * C], buf_a[electron_width<C>], buf_b[electron_width<C>];
    const int i = blockIdx.x, u = threadIdx.x, z = types[i];
    const double inv_scale = has_scale ? 1.0 / fmax(scale[z], clamp) : 1.0;
    double delta[4];
    for (int lm = 0; lm < 4; ++lm) {
        delta[lm] = (rho[size_t(i) * 4 + lm] - rho0[size_t(i) * 4 + lm]) * inv_scale;
        h[lm * C + u] = double(H2[hidden_index(N, C, i, lm, u)]);
    }
    __syncthreads();
    for (int lm = 0; lm < 4; ++lm) {
        const double* W = nf + size_t(lm > 0) * C * C;
        double acc = (lm == 0 ? nfb[u] : 0.0) + delta[lm] * upq[(lm > 0) * C + u];
        for (int w = 0; w < C; ++w) acc += h[lm * C + w] * W[size_t(w) * C + u];
        m[lm * C + u] = acc;
    }
    __syncthreads();
    const double *T000 = T, *T110 = T + size_t(C) * C, *T011 = T + 2 * size_t(C) * C, *T101 = T + 3 * size_t(C) * C;
    double a000 = 0, a101 = 0, a110[3] = {}, a011[3] = {};
    for (int w = 0; w < C; ++w) {
        const size_t k = size_t(w) * C + u;
        a000 += T000[k] * m[w];
        a101 += T101[k] * m[w];
        for (int mm = 0; mm < 3; ++mm) {
            a110[mm] += T110[k] * m[(1 + mm) * C + w];
            a011[mm] += T011[k] * m[(1 + mm) * C + w];
        }
    }
    double t0 = m[u] * a000;
    for (int mm = 0; mm < 3; ++mm) t0 += m[(1 + mm) * C + u] * a110[mm];
    t[u] = t0;
    for (int mm = 0; mm < 3; ++mm) t[(1 + mm) * C + u] = m[u] * a011[mm] + m[(1 + mm) * C + u] * a101;
    __syncthreads();
    double scalar = bs[u];
    for (int w = 0; w < C; ++w) scalar += t[w] * Ws[size_t(w) * C + u];
    double norm2 = 0;
    for (int mm = 0; mm < 3; ++mm) norm2 += t[(1 + mm) * C + u] * t[(1 + mm) * C + u];
    buf_a[u] = scalar;
    buf_a[C + u] = sqrt(norm2);
    __syncthreads();
    const double* result = electron_mlp<electron_width<C>>(mlp, buf_a, buf_b);
    if (u == 0) {
        double d2 = 0;
        for (int lm = 0; lm < 4; ++lm) d2 += delta[lm] * delta[lm];
        energy[i] = (sqrt(d2 + eps) - offset) * result[0];
    }
}

// ---- Reverse of the local electron energy (stage 6): d(sum_i e_i)/d inputs ----
// Block-wide MLP forward keeping the pre-activations pre[layer][o], then the reverse from a scalar seed 1 on the
// (single) output: returns the input adjoint in `adjoint` (width in[0]). Buffers: in/out Width doubles each.
template <int Width>
__device__ void electron_mlp_reverse(const ElectronMLP& mlp, double* in, double* out, double* pre, double* adjoint,
                                     double* value = nullptr)
{
    // forward (pre-activations), the input stays in pre-layer buffer 'in' only for layer 0: keep inputs per layer
    // implicitly through pre (activations recomputed from pre). value (optional): the MLP output (the energy).
    const double* result = electron_mlp<Width>(mlp, in, out, pre);
    if (value and threadIdx.x == 0) *value = result[0];  // read before the seed below overwrites it (same thread)
    // reverse: g = d e / d(output of layer) starting with 1 at the single output.
    double* g = out;
    double* h = in;
    const int last = mlp.layers - 1;
    for (int o = threadIdx.x; o < mlp.out[last]; o += blockDim.x) g[o] = 1.0;
    __syncthreads();
    for (int layer = last; layer >= 0; --layer) {
        const int n_in = mlp.in[layer], n_out = mlp.out[layer];
        // through the activation of this layer
        if (mlp.activation[layer])
            for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
                const double z = pre[layer * Width + o], sig = 1.0 / (1.0 + exp(-z));
                g[o] *= mlp.scale[layer] * sig * (1.0 + z * (1.0 - sig));
            }
        __syncthreads();
        const double* WT = mlp.weights_t[layer];  // [out][in]: consecutive threads read consecutive k
        for (int k = threadIdx.x; k < n_in; k += blockDim.x) {
            double acc = 0;
            for (int o = 0; o < n_out; ++o) acc += WT[size_t(o) * n_in + k] * g[o];
            h[k] = acc;
        }
        __syncthreads();
        double* swap = g;
        g = h;
        h = swap;
    }
    for (int k = threadIdx.x; k < mlp.in[0]; k += blockDim.x) adjoint[k] = g[k];
    __syncthreads();
}

// Returns bytes, after allowing kernel that much dynamic shared memory when it is above the default 48 KB (0: none).
template <class Kernel>
size_t shared_bytes(Kernel kernel, size_t bytes)
{
    if (bytes > 48 * 1024 and cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) != cudaSuccess)
        throw std::runtime_error("MACEFixedPointCuda: cannot allow " + std::to_string(bytes) +
                                 " bytes of shared memory for the electron readout reverse (channel width too large)");
    return bytes;
}

// Shared memory (bytes) of the two electron readout reverse kernels below. Up to 48 KB (C <= 160) it is a static array
// (as before stage 12: dynamic shared memory measured 0.7% slower per call at C = 128); above, from C = 192 on, it is
// dynamic shared memory, and the launch raises the limit with cudaFuncAttributeMaxDynamicSharedMemorySize.
constexpr size_t static_shared_limit = 48 * 1024;
template <int C>
constexpr size_t electron_mlpfield_reverse_bytes = (5 * 4 * C + (3 + max_mlp_layers) * electron_width<C>) * sizeof(double);
template <int C>
constexpr size_t electron_smoothdev_reverse_bytes = (6 * 4 * C + (3 + max_mlp_layers) * electron_width<C>) * sizeof(double);
// the dynamic shared memory to launch with: 0 when the static array is used
template <int C>
constexpr size_t electron_mlpfield_reverse_shared =
    electron_mlpfield_reverse_bytes<C> <= static_shared_limit ? 0 : electron_mlpfield_reverse_bytes<C>;
template <int C>
constexpr size_t electron_smoothdev_reverse_shared =
    electron_smoothdev_reverse_bytes<C> <= static_shared_limit ? 0 : electron_smoothdev_reverse_bytes<C>;

// OneBodyMLPFieldReadout reverse: rho_adj = rho0_adj = d e/d(rho + rho0) [N][4] (written), v_adj [N][F] (written),
// H2_adj [N][4C] per-node layout [lm][u] as double, written in the backbone layout through hidden_index.
template <int C>
__device__ __forceinline__ void electron_mlpfield_reverse_body(int N, int F, const float* H2, const double* rho, const double* rho0,
                                          const double* v, const double* q, const double* qb, const double* Vw,
                                          const double* vb, const double* Dq, const double* Dv, const double* DqT,
                                          const double* DvT, ElectronMLP mlp,
                                          double* rho_adj, double* v_adj, double* H2_adj, double* energy, double* qup, double* vup, double* h2, double* qbar, double* vbar, double* buf_a, double* buf_b, double* inv_adj, double* pre)
{
    const int i = blockIdx.x, u = threadIdx.x;
    for (int lm = 0; lm < 4; ++lm) {
        const double s = rho[size_t(i) * 4 + lm] + rho0[size_t(i) * 4 + lm];
        qup[lm * C + u] = s * q[(lm > 0) * C + u] + (lm == 0 ? qb[u] : 0.0);
        double acc = vb[lm * C + u];
        for (int f = 0; f < F; ++f) acc += v[size_t(i) * F + f] * Vw[size_t(f) * 4 * C + lm * C + u];
        vup[lm * C + u] = acc;
        h2[lm * C + u] = double(H2[hidden_index(N, C, i, lm, u)]);
    }
    __syncthreads();
    double sum[4];
    double inv = 0;
    for (int lm = 0; lm < 4; ++lm) {
        const double* dq = Dq + size_t(lm > 0) * C * C;
        const double* dv = Dv + size_t(lm > 0) * C * C;
        double acc = 0;
        for (int w = 0; w < C; ++w) acc += qup[lm * C + w] * dq[size_t(w) * C + u] + vup[lm * C + w] * dv[size_t(w) * C + u];
        sum[lm] = acc;
        inv += h2[lm * C + u] * acc;
    }
    buf_a[u] = inv;
    __syncthreads();
    electron_mlp_reverse<electron_width<C>>(mlp, buf_a, buf_b, pre, inv_adj, energy ? energy + i : nullptr);
    const double ia = inv_adj[u];
    for (int lm = 0; lm < 4; ++lm) {
        H2_adj[size_t(i) * 4 * C + lm * C + u] = ia * sum[lm];
        qbar[lm * C + u] = ia * h2[lm * C + u];  // adjoint of (q_up D_l)[lm][u] and of (v_up D_l)[lm][u]
    }
    __syncthreads();
    // q_up_adj[lm][w] = sum_u qbar[lm][u] Dq_l[w][u]; v_up_adj likewise with Dv. DqT[l][k][u] = Dq[l][u][k] (coalesced).
    for (int lm = 0; lm < 4; ++lm) {
        const double* dq = DqT + size_t(lm > 0) * C * C;
        const double* dv = DvT + size_t(lm > 0) * C * C;
        double aq = 0, av = 0;
        for (int k = 0; k < C; ++k) {
            aq += qbar[lm * C + k] * dq[size_t(k) * C + u];
            av += qbar[lm * C + k] * dv[size_t(k) * C + u];
        }
        vbar[lm * C + u] = av;
        qup[lm * C + u] = aq * q[(lm > 0) * C + u];  // reuse: per-channel terms of d e/d s_lm
    }
    __syncthreads();
    if (u < 4) {
        double acc = 0;
        for (int k = 0; k < C; ++k) acc += qup[u * C + k];
        rho_adj[size_t(i) * 4 + u] = acc;
    }
    for (int f = u; f < F; f += C) {
        double acc = 0;
        for (int k = 0; k < 4 * C; ++k) acc += vbar[k] * Vw[size_t(f) * 4 * C + k];
        v_adj[size_t(i) * F + f] = acc;
    }
}

// Shared arrays: static up to 48 KB (C <= 160), else dynamic (electron_mlpfield_reverse_bytes<C> bytes), passed to the
// inlined body as pointers.
template <int C>
__global__ void electron_mlpfield_reverse(int N, int F, const float* H2, const double* rho, const double* rho0,
                                          const double* v, const double* q, const double* qb, const double* Vw,
                                          const double* vb, const double* Dq, const double* Dv, const double* DqT,
                                          const double* DvT, ElectronMLP mlp, double* rho_adj, double* v_adj,
                                          double* H2_adj, double* energy = nullptr)
{
    if constexpr (electron_mlpfield_reverse_bytes<C> <= static_shared_limit) {
        __shared__ double qup[4 * C], vup[4 * C], h2[4 * C], buf_a[electron_width<C>], buf_b[electron_width<C>];
        __shared__ double pre[max_mlp_layers * electron_width<C>], inv_adj[electron_width<C>];
        __shared__ double qbar[4 * C], vbar[4 * C];
        electron_mlpfield_reverse_body<C>(N, F, H2, rho, rho0, v, q, qb, Vw, vb, Dq, Dv, DqT, DvT, mlp, rho_adj, v_adj, H2_adj, energy, qup, vup, h2, qbar, vbar, buf_a, buf_b, inv_adj, pre);
    } else {
        extern __shared__ double buffers[];
        double* qup = buffers;
        double* vup = qup + 4 * C;
        double* h2 = vup + 4 * C;
        double* qbar = h2 + 4 * C;
        double* vbar = qbar + 4 * C;
        double* buf_a = vbar + 4 * C;
        double* buf_b = buf_a + electron_width<C>;
        double* inv_adj = buf_b + electron_width<C>;
        double* pre = inv_adj + electron_width<C>;
        electron_mlpfield_reverse_body<C>(N, F, H2, rho, rho0, v, q, qb, Vw, vb, Dq, Dv, DqT, DvT, mlp, rho_adj, v_adj, H2_adj, energy, qup, vup, h2, qbar, vbar, buf_a, buf_b, inv_adj, pre);
    }
}

// SmoothDevReadout reverse: rho_adj [N][4] = d e/d rho (rho0_adj = -rho_adj), H2_adj [N][4C] per-node layout.
// Channels whose |t_l=1| norm is exactly 0 get derivative 0 (torch gives NaN there); counted in zero_norms.
template <int C>
__device__ __forceinline__ void electron_smoothdev_reverse_body(int N, const int* types, const float* H2, const double* rho,
                                           const double* rho0, const double* scale, bool has_scale, double clamp,
                                           const double* upq, const double* nf, const double* nfb, const double* T,
                                           const double* Ws, const double* bs, ElectronMLP mlp, double eps,
                                           double offset, double* rho_adj, double* H2_adj, int* zero_norms, double* h, double* m, double* t, double* tbar, double* mbar, double* prod, double* buf_a, double* buf_b, double* in_adj, double* pre)
{
    const int i = blockIdx.x, u = threadIdx.x, z = types[i];
    const double inv_scale = has_scale ? 1.0 / fmax(scale[z], clamp) : 1.0;
    double delta[4];
    for (int lm = 0; lm < 4; ++lm) {
        delta[lm] = (rho[size_t(i) * 4 + lm] - rho0[size_t(i) * 4 + lm]) * inv_scale;
        h[lm * C + u] = double(H2[hidden_index(N, C, i, lm, u)]);
    }
    __syncthreads();
    for (int lm = 0; lm < 4; ++lm) {
        const double* W = nf + size_t(lm > 0) * C * C;
        double acc = (lm == 0 ? nfb[u] : 0.0) + delta[lm] * upq[(lm > 0) * C + u];
        for (int w = 0; w < C; ++w) acc += h[lm * C + w] * W[size_t(w) * C + u];
        m[lm * C + u] = acc;
    }
    __syncthreads();
    const double *T000 = T, *T110 = T + size_t(C) * C, *T011 = T + 2 * size_t(C) * C, *T101 = T + 3 * size_t(C) * C;
    double a000 = 0, a101 = 0, a110[3] = {}, a011[3] = {};
    for (int w = 0; w < C; ++w) {
        const size_t k = size_t(w) * C + u;
        a000 += T000[k] * m[w];
        a101 += T101[k] * m[w];
        for (int mm = 0; mm < 3; ++mm) {
            a110[mm] += T110[k] * m[(1 + mm) * C + w];
            a011[mm] += T011[k] * m[(1 + mm) * C + w];
        }
    }
    double t0 = m[u] * a000;
    for (int mm = 0; mm < 3; ++mm) t0 += m[(1 + mm) * C + u] * a110[mm];
    t[u] = t0;
    for (int mm = 0; mm < 3; ++mm) t[(1 + mm) * C + u] = m[u] * a011[mm] + m[(1 + mm) * C + u] * a101;
    __syncthreads();
    double scalar = bs[u];
    for (int w = 0; w < C; ++w) scalar += t[w] * Ws[size_t(w) * C + u];
    double norm2 = 0;
    for (int mm = 0; mm < 3; ++mm) norm2 += t[(1 + mm) * C + u] * t[(1 + mm) * C + u];
    const double norm = sqrt(norm2);
    buf_a[u] = scalar;
    buf_a[C + u] = norm;
    __syncthreads();
    // raw and its input adjoint (seed 1 on raw), then scale by the gate (e = gate raw).
    const double raw = electron_mlp<electron_width<C>>(mlp, buf_a, buf_b)[0];
    __syncthreads();
    buf_a[u] = scalar;
    buf_a[C + u] = norm;
    __syncthreads();
    electron_mlp_reverse<electron_width<C>>(mlp, buf_a, buf_b, pre, in_adj);
    double d2 = 0;
    for (int lm = 0; lm < 4; ++lm) d2 += delta[lm] * delta[lm];
    const double root = sqrt(d2 + eps), gate = root - offset;
    // t adjoints: scalars -> t0 through Ws; norms -> t1.
    const double norm_adj = gate * in_adj[C + u];
    if (norm > 0) {
        for (int mm = 0; mm < 3; ++mm) tbar[(1 + mm) * C + u] = norm_adj * t[(1 + mm) * C + u] / norm;
    } else {
        for (int mm = 0; mm < 3; ++mm) tbar[(1 + mm) * C + u] = 0.0;
        if (norm_adj != 0.0) atomicAdd(zero_norms, 1);
    }
    prod[u] = gate * in_adj[u];  // scalars adjoint
    __syncthreads();
    {
        double acc = 0;
        for (int k = 0; k < C; ++k) acc += prod[k] * Ws[size_t(u) * C + k];
        tbar[u] = acc;
    }
    __syncthreads();
    // m adjoints from t (uvu paths).
    double mb[4];
    mb[0] = tbar[u] * a000;
    for (int mm = 0; mm < 3; ++mm) {
        mb[1 + mm] = tbar[u] * a110[mm] + tbar[(1 + mm) * C + u] * a101;
        mb[0] += tbar[(1 + mm) * C + u] * a011[mm];
    }
    // the parts through the a's: m0[w] += sum_u T000[w][u] (tbar0 m0)[u] + T101[w][u] sum_m (tbar1 m1)[m][u];
    // m1[m][w] += sum_u T110[w][u] (tbar0 m1[m])[u] + T011[w][u] (tbar1[m] m0)[u].
    prod[u] = tbar[u] * m[u];
    {
        double s = 0;
        for (int mm = 0; mm < 3; ++mm) s += tbar[(1 + mm) * C + u] * m[(1 + mm) * C + u];
        prod[C + u] = s;
    }
    __syncthreads();
    {
        double acc = 0;
        for (int k = 0; k < C; ++k) acc += T000[size_t(u) * C + k] * prod[k] + T101[size_t(u) * C + k] * prod[C + k];
        mb[0] += acc;
    }
    __syncthreads();
    for (int mm = 0; mm < 3; ++mm) {
        prod[u] = tbar[u] * m[(1 + mm) * C + u];
        prod[C + u] = tbar[(1 + mm) * C + u] * m[u];
        __syncthreads();
        double acc = 0;
        for (int k = 0; k < C; ++k) acc += T110[size_t(u) * C + k] * prod[k] + T011[size_t(u) * C + k] * prod[C + k];
        mb[1 + mm] += acc;
        __syncthreads();
    }
    for (int lm = 0; lm < 4; ++lm) mbar[lm * C + u] = mb[lm];
    __syncthreads();
    // H2 and delta adjoints (m = Linear_nf(H2) + delta Linear_up_q).
    for (int lm = 0; lm < 4; ++lm) {
        const double* W = nf + size_t(lm > 0) * C * C;
        double acc = 0;
        for (int k = 0; k < C; ++k) acc += mbar[lm * C + k] * W[size_t(u) * C + k];
        H2_adj[size_t(i) * 4 * C + lm * C + u] = acc;
        prod[lm * C + u] = mbar[lm * C + u] * upq[(lm > 0) * C + u];
    }
    __syncthreads();
    if (u < 4) {
        double acc = 0;
        for (int k = 0; k < C; ++k) acc += prod[u * C + k];
        if (root > 0) acc += raw * delta[u] / root;  // through the gate (0 at a zero deviation with eps = 0)
        rho_adj[size_t(i) * 4 + u] = acc * inv_scale;
    }
}

// Shared arrays: static up to 48 KB (C <= 160), else dynamic (electron_smoothdev_reverse_bytes<C> bytes), passed to the
// inlined body as pointers.
template <int C>
__global__ void electron_smoothdev_reverse(int N, const int* types, const float* H2, const double* rho,
                                           const double* rho0, const double* scale, bool has_scale, double clamp,
                                           const double* upq, const double* nf, const double* nfb, const double* T,
                                           const double* Ws, const double* bs, ElectronMLP mlp, double eps,
                                           double offset, double* rho_adj, double* H2_adj, int* zero_norms)
{
    if constexpr (electron_smoothdev_reverse_bytes<C> <= static_shared_limit) {
        __shared__ double h[4 * C], m[4 * C], t[4 * C], buf_a[electron_width<C>], buf_b[electron_width<C>];
        __shared__ double pre[max_mlp_layers * electron_width<C>], in_adj[electron_width<C>];
        __shared__ double tbar[4 * C], mbar[4 * C], prod[4 * C];
        electron_smoothdev_reverse_body<C>(N, types, H2, rho, rho0, scale, has_scale, clamp, upq, nf, nfb, T, Ws, bs, mlp, eps, offset, rho_adj, H2_adj, zero_norms, h, m, t, tbar, mbar, prod, buf_a, buf_b, in_adj, pre);
    } else {
        extern __shared__ double buffers[];
        double* h = buffers;
        double* m = h + 4 * C;
        double* t = m + 4 * C;
        double* tbar = t + 4 * C;
        double* mbar = tbar + 4 * C;
        double* prod = mbar + 4 * C;
        double* buf_a = prod + 4 * C;
        double* buf_b = buf_a + electron_width<C>;
        double* in_adj = buf_b + electron_width<C>;
        double* pre = in_adj + electron_width<C>;
        electron_smoothdev_reverse_body<C>(N, types, H2, rho, rho0, scale, has_scale, clamp, upq, nf, nfb, T, Ws, bs, mlp, eps, offset, rho_adj, H2_adj, zero_norms, h, m, t, tbar, mbar, prod, buf_a, buf_b, in_adj, pre);
    }
}

// ---- Reverse of the update block with respect to x at fixed v (stage 6). All double, backbone hidden layout. ----
// mD[lm][u] = Dm[lm][u] + sum_j v_j P[z][j][lm][u] (affine: (L_node x + W_z v) D_l).
__global__ void affine_mD(int N, int C, int F, const int* types, const double* Dm, const double* P, const double* v,
                          double* mD)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * 4 * C) return;
    const size_t scalars = size_t(N) * C;
    const bool vector = k >= scalars;
    const int i = vector ? int((k - scalars) / (3 * C)) : int(k / C), u = int(k % C);
    const int lm = vector ? 1 + int(((k - scalars) / C) % 3) : 0;
    double value = Dm[k];
    const double* p = P + size_t(types[i]) * F * 4 * C + lm * C + u;
    for (int j = 0; j < F; ++j) value += v[size_t(i) * F + j] * p[size_t(j) * 4 * C];
    mD[k] = value;
}

// m[lm][u] = Lx[lm][u] + sum_j v_j W_z[j][lm][u].
__global__ void embed_m(int N, int C, int F, const int* types, const double* Lx, const double* Wz, const double* v,
                        double* m)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * 4 * C) return;
    const size_t scalars = size_t(N) * C;
    const bool vector = k >= scalars;
    const int i = vector ? int((k - scalars) / (3 * C)) : int(k / C), u = int(k % C);
    const int lm = vector ? 1 + int(((k - scalars) / C) % 3) : 0;
    double value = Lx[k];
    const double* w = Wz + size_t(types[i]) * F * 4 * C + lm * C + u;
    for (int j = 0; j < F; ++j) value += v[size_t(i) * F + j] * w[size_t(j) * 4 * C];
    m[k] = value;
}

// inv[i][u] = sum_lm x[lm][u] y[lm][u].
__global__ void contract_lm(int N, int C, const double* x, const double* y, double* inv)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * C) return;
    const int i = int(k / C), u = int(k % C);
    double value = 0;
    for (int lm = 0; lm < 4; ++lm) value += x[hidden_index(N, C, i, lm, u)] * y[hidden_index(N, C, i, lm, u)];
    inv[k] = value;
}

// newbar[c][u] = ubar_c sc_z S_z[l(c)][u]; xbar[c][u] = newbar g_{l(c)}[u] (written); gbar_l[u] = sum_{c in l}
// newbar[c][u] x[c][u]. g, gbar: [2][N][C]. newbar (hidden layout) is kept for the skip reverse.
__global__ void select_reverse(int N, int C, const int* types, const double* ubar, const double* S, const double* scale,
                               const double* x, const double* g, double* newbar, double* xbar, double* gbar)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * C) return;
    const int i = int(k / C), u = int(k % C), z = types[i];
    const double sc = scale ? scale[z] : 1.0;
    const double* s = S + size_t(z) * 2 * C;
    double gb[2] = {0, 0};
    for (int c = 0; c < 4; ++c) {
        const int l = c > 0;
        const size_t h = hidden_index(N, C, i, c, u);
        const double nb = ubar[size_t(i) * 4 + c] * sc * s[l * C + u];
        newbar[h] = nb;
        xbar[h] = nb * g[size_t(l) * N * C + k];
        gb[l] += nb * x[h];
    }
    gbar[k] = gb[0];
    gbar[size_t(N) * C + k] = gb[1];
}

// xbar[lm][u] += invbar[u] mD[lm][u]; mDbar[lm][u] = invbar[u] x[lm][u].
__global__ void affine_back(int N, int C, const double* invbar, const double* mD, const double* x, double* xbar,
                            double* mDbar)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * C) return;
    const int i = int(k / C), u = int(k % C);
    const double a = invbar[k];
    for (int lm = 0; lm < 4; ++lm) {
        const size_t h = hidden_index(N, C, i, lm, u);
        xbar[h] += a * mD[h];
        mDbar[h] = a * x[h];
    }
}

// Skip (uvu) reverse, elementwise part: with sbar = newbar, A1 = m0 W000^T, A4 = m0 W101^T ([N][C]), A2 = m1 W011^T,
// A3 = m1 W110^T ([3N][C], hidden l = 1 block order):
//   xbar0 += sbar0 A1 + sum_m sbar1[m] A2[m];  xbar1[m] += sbar0 A3[m] + sbar1[m] A4
//   B1 = sbar0 x0, B2 = sum_m sbar1[m] x1[m] ([N][C]); B3[m] = sbar0 x1[m], B4[m] = sbar1[m] x0 ([3N][C]).
__global__ void skip_back(int N, int C, const double* sbar, const double* x, const double* A1, const double* A2,
                          const double* A3, const double* A4, double* xbar, double* B1, double* B2, double* B3, double* B4)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * C) return;
    const int i = int(k / C), u = int(k % C);
    const size_t h0 = hidden_index(N, C, i, 0, u);
    const double s0 = sbar[h0], x0 = x[h0];
    double acc0 = s0 * A1[k], b2 = 0;
    for (int mm = 0; mm < 3; ++mm) {
        const size_t h = hidden_index(N, C, i, 1 + mm, u);
        const size_t r = (size_t(i) * 3 + mm) * C + u;  // row in the [3N][C] blocks
        const double s1 = sbar[h], x1 = x[h];
        acc0 += s1 * A2[r];
        xbar[h] += s0 * A3[r] + s1 * A4[k];
        b2 += s1 * x1;
        B3[r] = s0 * x1;
        B4[r] = s1 * x0;
    }
    xbar[h0] += acc0;
    B1[k] = s0 * x0;
    B2[k] = b2;
}

// Per-atom e3nn MLP (no biases, scale silu) on m0 = m[l = 0] (hidden layout): h_out [N][C]; with hbar given, the
// reverse instead: m0bar [N][C] = (dh/dm0)^T hbar (forward recomputed). Dynamic shared memory:
// (layers + 2) max_width doubles.
template <int C>
__global__ void mlp_atoms(int N, const double* m, MLPDevice mlp, const double* hbar, double* out)
{
    extern __shared__ double buffers[];
    const int i = blockIdx.x, u = threadIdx.x, width = mlp.max_width;
    double* acts = buffers;                       // [layers + 1][width]: inputs of each layer
    double* g = buffers + size_t(mlp.layers + 1) * width;
    acts[u] = m[size_t(i) * C + u];
    __syncthreads();
    for (int layer = 0; layer < mlp.layers; ++layer) {
        const int n_in = mlp.in[layer], n_out = mlp.out[layer];
        const double* W = mlp.weights[layer];
        const double* in = acts + size_t(layer) * width;
        double* next = acts + size_t(layer + 1) * width;
        for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
            double acc = 0;
            for (int k = 0; k < n_in; ++k) acc += in[k] * W[size_t(k) * n_out + o];
            if (mlp.activation[layer]) acc = mlp.scale[layer] * acc / (1.0 + exp(-acc));
            next[o] = acc;
        }
        __syncthreads();
    }
    if (hbar == nullptr) {
        out[size_t(i) * C + u] = acts[size_t(mlp.layers) * width + u];
        return;
    }
    g[u] = hbar[size_t(i) * C + u];
    __syncthreads();
    for (int layer = mlp.layers - 1; layer >= 0; --layer) {
        const int n_in = mlp.in[layer], n_out = mlp.out[layer];
        const double* W = mlp.weights[layer];
        const double* in = acts + size_t(layer) * width;
        if (mlp.activation[layer])
            for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
                double zv = 0;
                for (int k = 0; k < n_in; ++k) zv += in[k] * W[size_t(k) * n_out + o];
                const double sig = 1.0 / (1.0 + exp(-zv));
                g[o] *= mlp.scale[layer] * sig * (1.0 + zv * (1.0 - sig));
            }
        __syncthreads();
        double value[4] = {0, 0, 0, 0};  // up to 4 inputs per thread (width <= 4 C)
        int count = 0;
        for (int k = threadIdx.x; k < n_in; k += blockDim.x) {
            double acc = 0;
            for (int o = 0; o < n_out; ++o) acc += W[size_t(k) * n_out + o] * g[o];
            value[count++] = acc;
        }
        __syncthreads();
        count = 0;
        for (int k = threadIdx.x; k < n_in; k += blockDim.x) g[k] = value[count++];
        __syncthreads();
    }
    out[size_t(i) * C + u] = g[u];
}

// rho0 adjoint into the local sources: Hbar_t[lm][u] += scale_t[z] rho0bar[lm] w_t[l][u] (double, hidden layout).
__global__ void local_density_reverse(int N, int C, int species, const int* types, const double* w, const double* scale,
                                      const double* rho0bar, double* H1bar, double* H2bar)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * C) return;
    const int i = int(k / C), u = int(k % C), z = types[i];
    for (int t = 0; t < 2; ++t) {
        double* Hb = t == 0 ? H1bar : H2bar;
        const double s = scale[t * species + z];
        for (int lm = 0; lm < 4; ++lm)
            Hb[hidden_index(N, C, i, lm, u)] += s * rho0bar[size_t(i) * 4 + lm] * w[(t * 2 + (lm > 0)) * C + u];
    }
}

// Per-node [lm][u] layout -> backbone hidden layout, accumulated.
__global__ void add_per_node(int N, int C, const double* per_node, double* hidden)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * 4 * C) return;
    const int i = int(k / (4 * C)), lm = int((k / C) % 4), u = int(k % C);
    hidden[hidden_index(N, C, i, lm, u)] += per_node[k];
}

// out[k] = float(a[k]) (+ out[k] when accumulate).
// out = a + beta out (float32 product back into the float64 buffer)
__global__ void accumulate_float(size_t n, const float* a, double beta, double* out)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < n) out[k] = beta == 0.0 ? double(a[k]) : double(a[k]) + beta * out[k];
}

__global__ void to_float(size_t n, const double* a, float* out, bool accumulate)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < n) out[k] = accumulate ? out[k] + float(a[k]) : float(a[k]);
}

// ---- Force pass: density seeds and explicit position terms (stage 6) ----
// g_rho += slab + field terms: q_i: (FC P_z/V) z_i + E.r_i; p_z (index 2): FC P_z/V; p_c: E_c (cartesian x->3,
// y->1, z->2). Position gradient += q_i (E + [0, 0, FC P_z/V]).
__global__ void explicit_terms(int N, const double* positions, const double* rho, Vec3 E, double slab_field,
                               double* g_rho, double* position_gradient)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double* r = positions + size_t(i) * 3;
    const double q = rho[size_t(i) * 4];
    g_rho[size_t(i) * 4] += slab_field * r[2] + E.x * r[0] + E.y * r[1] + E.z * r[2];
    g_rho[size_t(i) * 4 + 1] += E.y;
    g_rho[size_t(i) * 4 + 2] += E.z + slab_field;
    g_rho[size_t(i) * 4 + 3] += E.x;
    position_gradient[size_t(i) * 3] += q * E.x;
    position_gradient[size_t(i) * 3 + 1] += q * E.y;
    position_gradient[size_t(i) * 3 + 2] += q * (E.z + slab_field);
}

// External-feature position term: grad_i += (sum_f t_if M[f][0]) E (e_i[f] = M[f][0] r_i.E + const).
__global__ void external_positions(int N, int F, const double* t, const double* M, Vec3 E, double* position_gradient)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double s = 0;
    for (int f = 0; f < F; ++f) s += t[size_t(i) * F + f] * M[f * 4];
    position_gradient[size_t(i) * 3] += s * E.x;
    position_gradient[size_t(i) * 3 + 1] += s * E.y;
    position_gradient[size_t(i) * 3 + 2] += s * E.z;
}

// t[i][f] = (sum_c A_i[c][f] lambda_i[c] + vbar[i][f]) / norms[f]  (lambda or vbar may be null).
__global__ void feature_seed(int N, int F, const double* lambda, const double* A, const double* vbar,
                             const double* norms, double* t)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * F) return;
    const size_t i = k / F;
    const int f = int(k % F);
    double value = vbar ? vbar[k] : 0.0;
    if (lambda)
        for (int c = 0; c < 4; ++c) value += A[(i * 4 + c) * F + f] * lambda[i * 4 + c];
    t[k] = value / norms[f];
}

// rho0bar = lambda_rho + e_rho0bar, with the monopole zeroed for atoms whose monopole is the formal charge; ubar =
// lambda_rho (U already carries the mask rows D, so the unmasked block gets D lambda: done by multiplying here).
__global__ void seeds(int N, const double* lambda, const double* rho0bar_le, const double* D, const int* mask,
                      bool fix_formal, double* rho0bar, double* ubar)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * 4) return;
    const size_t i = k / 4;
    double value = lambda[k] + (rho0bar_le ? rho0bar_le[k] : 0.0);
    if (k % 4 == 0 and fix_formal and mask[i]) value = 0.0;
    rho0bar[k] = value;
    ubar[k] = D[k] * lambda[k];
}

// forces_i = -position_gradient_i - sum_incoming edge_adj + sum_outgoing edge_adj (as MACEVQCuda::force_nodes).
__global__ void assemble_forces(int N, const int* incoming_starts, const int* incoming_edges, const int* outgoing_starts,
                                const int* outgoing_edges, const double* position_gradient, const double* edge_adj,
                                double* forces, int* error)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    for (int d = 0; d < 3; ++d) {
        double f = -position_gradient[size_t(i) * 3 + d];
        if (edge_adj) {
            for (int j = incoming_starts[i]; j < incoming_starts[i + 1]; ++j) f -= edge_adj[size_t(incoming_edges[j]) * 3 + d];
            for (int j = outgoing_starts[i]; j < outgoing_starts[i + 1]; ++j) f += edge_adj[size_t(outgoing_edges[j]) * 3 + d];
        }
        forces[size_t(i) * 3 + d] = f;
        if (not isfinite(f)) atomicOr(error, 1);
    }
}

// ---- Unrolled reverse (stage 9, port plan 3.6) ----
// Per-atom e3nn MLP (as mlp_atoms) with a forward tangent and the reverse of the tangent output: with a_0 = m0,
// da_0 = dm0 (both hidden layout, l = 0 rows [N][C]), dh = J_h(m0) dm0 is written, and m0bar = d/dm0 [hbar . J_h(m0)
// dm0] (forward-over-reverse; uses the second derivative of the scaled SiLU). Dynamic shared memory:
// (2 (layers + 1) + 2) max_width doubles.
template <int C>
__global__ void mlp_jvp_reverse(int N, const double* m, const double* dm, MLPDevice mlp, const double* hbar, double* dh,
                                double* m0bar)
{
    extern __shared__ double buffers[];
    const int i = blockIdx.x, u = threadIdx.x, width = mlp.max_width, L = mlp.layers;
    double* acts = buffers;                             // [L + 1][width]
    double* tans = buffers + size_t(L + 1) * width;     // [L + 1][width]
    double* ga = tans + size_t(L + 1) * width;          // primal adjoint
    double* gt = ga + width;                            // tangent adjoint
    acts[u] = m[size_t(i) * C + u];
    tans[u] = dm[size_t(i) * C + u];
    __syncthreads();
    for (int layer = 0; layer < L; ++layer) {
        const int n_in = mlp.in[layer], n_out = mlp.out[layer];
        const double* W = mlp.weights[layer];
        const double* in = acts + size_t(layer) * width;
        const double* tin = tans + size_t(layer) * width;
        double* next = acts + size_t(layer + 1) * width;
        double* tnext = tans + size_t(layer + 1) * width;
        for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
            double z = 0, zd = 0;
            for (int k = 0; k < n_in; ++k) {
                z += in[k] * W[size_t(k) * n_out + o];
                zd += tin[k] * W[size_t(k) * n_out + o];
            }
            if (mlp.activation[layer]) {
                const double sig = 1.0 / (1.0 + exp(-z)), sc = mlp.scale[layer];
                next[o] = sc * z * sig;
                tnext[o] = sc * sig * (1.0 + z * (1.0 - sig)) * zd;
            } else {
                next[o] = z;
                tnext[o] = zd;
            }
        }
        __syncthreads();
    }
    dh[size_t(i) * C + u] = tans[size_t(L) * width + u];
    gt[u] = hbar[size_t(i) * C + u];
    ga[u] = 0.0;
    __syncthreads();
    for (int layer = L - 1; layer >= 0; --layer) {
        const int n_in = mlp.in[layer], n_out = mlp.out[layer];
        const double* W = mlp.weights[layer];
        const double* in = acts + size_t(layer) * width;
        const double* tin = tans + size_t(layer) * width;
        if (mlp.activation[layer])
            for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
                double z = 0, zd = 0;
                for (int k = 0; k < n_in; ++k) {
                    z += in[k] * W[size_t(k) * n_out + o];
                    zd += tin[k] * W[size_t(k) * n_out + o];
                }
                const double sig = 1.0 / (1.0 + exp(-z)), sc = mlp.scale[layer];
                const double d1 = sc * sig * (1.0 + z * (1.0 - sig));
                const double d2 = sc * sig * (1.0 - sig) * (2.0 + z * (1.0 - 2.0 * sig));
                const double t = gt[o], a = ga[o];
                gt[o] = d1 * t;
                ga[o] = d2 * zd * t + d1 * a;
            }
        __syncthreads();
        double vt[4] = {0, 0, 0, 0}, va[4] = {0, 0, 0, 0};  // up to 4 inputs per thread (width <= 4 C)
        int count = 0;
        for (int k = threadIdx.x; k < n_in; k += blockDim.x) {
            double acc_t = 0, acc_a = 0;
            for (int o = 0; o < n_out; ++o) {
                acc_t += W[size_t(k) * n_out + o] * gt[o];
                acc_a += W[size_t(k) * n_out + o] * ga[o];
            }
            vt[count] = acc_t;
            va[count++] = acc_a;
        }
        __syncthreads();
        count = 0;
        for (int k = threadIdx.x; k < n_in; k += blockDim.x) {
            gt[k] = vt[count];
            ga[k] = va[count++];
        }
        __syncthreads();
    }
    m0bar[size_t(i) * C + u] = ga[u];
}

// t[i][j] += (sum_u W_z[z][j][l = 0][u] m0bar[i][u]) / norms[j] (the v adjoint of m0 = Lx0 + sum_j v_j W_z[j][0]).
__global__ void wz_l0_transpose_add(int N, int C, int F, const int* types, const double* Wz, const double* m0bar,
                                    const double* norms, double* t)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * F) return;
    const int i = int(k / F), j = int(k % F);
    const double* w = Wz + (size_t(types[i]) * F + j) * 4 * C;
    double value = 0;
    for (int u = 0; u < C; ++u) value += w[u] * m0bar[size_t(i) * C + u];
    t[k] += value / norms[j];
}

// out[i][f] = phi[f] / norms[f] (the Fermi direction of the features, per atom).
__global__ void fill_direction(int N, int F, const double* phi, const double* norms, double* out)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * F) return;
    const int f = int(k % F);
    out[k] = phi[f] / norms[f];
}

// out[i] = x[i][0] (monopoles of [N][4]).
__global__ void monopoles(int N, const double* x, double* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = x[size_t(i) * 4];
}

// The chi adjoint of the renormalisation weights w = chi / chi_T, as a block seed: chibar_i = rr_i,q dQ / chi_T +
// chiTbar, ubar_i = (D_i,q chibar_i, 0, 0, 0) (chi_i = (D A d)_i,q: the unmasked block gets D).
__global__ void chi_seed(int N, const double* rr, double dQ, double chi_T, double chiTbar, const double* D, double* ubar)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double s = rr[size_t(i) * 4] * dQ / chi_T + chiTbar;
    ubar[size_t(i) * 4] = D[size_t(i) * 4] * s;
    ubar[size_t(i) * 4 + 1] = 0.0;
    ubar[size_t(i) * 4 + 2] = 0.0;
    ubar[size_t(i) * 4 + 3] = 0.0;
}

// Reverse of rho^{k+1} = (1 - alpha) rho_r^k + alpha (rho0 + U(v_k)): rrbar = (1 - alpha) rbar, u = alpha rbar
// (for A^T u with the masked A), ublock = D u (the unmasked block), rho0bar += u.
__global__ void mixing_reverse(int N, const double* rbar, double alpha, const double* D, double* rrbar, double* u,
                               double* ublock, double* rho0bar)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(N) * 4) return;
    const double value = alpha * rbar[k];
    rrbar[k] = (1.0 - alpha) * rbar[k];
    u[k] = value;
    ublock[k] = D[k] * value;
    rho0bar[k] += value;
}

// x[i][0] += value.
__global__ void add_to_monopoles(int N, double* x, double value)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) x[size_t(i) * 4] += value;
}

} // namespace
} // namespace fp_cuda
