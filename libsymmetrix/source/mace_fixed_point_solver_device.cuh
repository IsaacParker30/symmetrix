#pragma once
// Device restarted GMRES(m) for the FixedPoint (self-consistent field) Newton solver (MACEFixedPointCuda; the
// mace-tools FixedPointCore model by Chuck Witt, Niamh O'Neill and William J Baldwin).
//
// GMRES: Y. Saad and M. H. Schultz, "GMRES: A generalized minimal residual algorithm for solving nonsymmetric linear
// systems", SIAM J. Sci. Stat. Comput. 7, 856-869 (1986). Arnoldi with classical Gram-Schmidt applied twice
// (cuBLAS gemv on the [m+1][n] float64 Krylov block; as stable as modified Gram-Schmidt and two launches per pass
// instead of j), Givens rotations and the small least-squares problem on the host: one host read of the new
// Hessenberg column per iteration. Every reduction is deterministic (fixed grid, block reductions, no atomics).
#include "mace_fixed_point_cuda_mesh.hpp"  // fp_is_finite

#include <cublas_v2.h>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fp_solver {

constexpr int kBlocks = 160, kThreads = 256;

inline void solver_check(cudaError_t status, const char* what)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("MACEFixedPointCuda: ") + what + ": " + cudaGetErrorString(status));
}

inline void solver_check(cublasStatus_t status, const char* what)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("MACEFixedPointCuda: ") + what + ": cuBLAS error " + std::to_string(int(status)));
}

namespace {

// partials[block] = sum over a grid-stride slice of a[k] * b[k] (b == nullptr: a[k]).
__global__ void partial_dot(size_t n, const double* a, const double* b, double* partials)
{
    using Reduce = cub::BlockReduce<double, kThreads>;
    __shared__ typename Reduce::TempStorage storage;
    double sum = 0.0;
    for (size_t k = size_t(blockIdx.x) * kThreads + threadIdx.x; k < n; k += size_t(kBlocks) * kThreads)
        sum += b ? a[k] * b[k] : a[k];
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

// partials of sum_k x[k * stride + offset], k < n.
__global__ void partial_strided(size_t n, int stride, int offset, const double* x, double* partials)
{
    using Reduce = cub::BlockReduce<double, kThreads>;
    __shared__ typename Reduce::TempStorage storage;
    double sum = 0.0;
    for (size_t k = size_t(blockIdx.x) * kThreads + threadIdx.x; k < n; k += size_t(kBlocks) * kThreads)
        sum += x[k * stride + offset];
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

// partials of sum_k |a[k] - b[k]|.
__global__ void partial_absdiff(size_t n, const double* a, const double* b, double* partials)
{
    using Reduce = cub::BlockReduce<double, kThreads>;
    __shared__ typename Reduce::TempStorage storage;
    double sum = 0.0;
    for (size_t k = size_t(blockIdx.x) * kThreads + threadIdx.x; k < n; k += size_t(kBlocks) * kThreads)
        sum += fabs(a[k] - b[k]);
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

// partials of sum_i sum_f t[i][f] phi[f] (t [N][F]).
__global__ void partial_broadcast_dot(size_t N, int F, const double* t, const double* phi, double* partials)
{
    using Reduce = cub::BlockReduce<double, kThreads>;
    __shared__ typename Reduce::TempStorage storage;
    double sum = 0.0;
    const size_t n = N * F;
    for (size_t k = size_t(blockIdx.x) * kThreads + threadIdx.x; k < n; k += size_t(kBlocks) * kThreads)
        sum += t[k] * phi[k % F];
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

// *out = scale * sum(partials) + constant (+ *add if add); root: store sqrt instead.
__global__ void finish(const double* partials, double* out, double scale, double constant, const double* add, bool root)
{
    using Reduce = cub::BlockReduce<double, kThreads>;
    __shared__ typename Reduce::TempStorage storage;
    double value = threadIdx.x < kBlocks ? partials[threadIdx.x] : 0.0;
    value = Reduce(storage).Sum(value);
    if (threadIdx.x != 0) return;
    value = scale * value + constant + (add ? *add : 0.0);
    *out = root ? sqrt(value) : value;
}

// out = x / *s (s > 0), else 0.
__global__ void scale_by_inverse(size_t n, const double* x, const double* s, double* out)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const double d = *s;
    out[k] = d > 0 ? x[k] / d : 0.0;
}

// y = a x + b y.
__global__ void axpby(size_t n, double a, const double* x, double b, double* y)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    // b == 0 must not read y: a fresh (uninitialised) buffer may hold NaN bit patterns, and 0 * NaN = NaN.
    if (k < n) y[k] = b == 0.0 ? a * x[k] : a * x[k] + b * y[k];
}

// z = x + a y.
__global__ void add_scaled(size_t n, const double* x, double a, const double* y, double* z)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < n) z[k] = x[k] + a * y[k];
}

} // namespace

inline int grid_of(size_t n) { return int((n + 255) / 256); }

// Deterministic reductions into a device scalar.
struct Reducer {
    double* partials = nullptr;
    cudaStream_t stream = nullptr;
    void dot(size_t n, const double* a, const double* b, double* out, double scale = 1.0, double constant = 0.0,
             const double* add = nullptr, bool root = false) const
    {
        partial_dot<<<kBlocks, kThreads, 0, stream>>>(n, a, b, partials);
        finish<<<1, kThreads, 0, stream>>>(partials, out, scale, constant, add, root);
    }
    void norm(size_t n, const double* a, double* out) const { dot(n, a, a, out, 1.0, 0.0, nullptr, true); }
    void strided(size_t n, int stride, int offset, const double* x, double* out, double scale = 1.0,
                 double constant = 0.0, const double* add = nullptr) const
    {
        partial_strided<<<kBlocks, kThreads, 0, stream>>>(n, stride, offset, x, partials);
        finish<<<1, kThreads, 0, stream>>>(partials, out, scale, constant, add, false);
    }
    void absdiff(size_t n, const double* a, const double* b, double* out) const
    {
        partial_absdiff<<<kBlocks, kThreads, 0, stream>>>(n, a, b, partials);
        finish<<<1, kThreads, 0, stream>>>(partials, out, 1.0, 0.0, nullptr, false);
    }
    void broadcast_dot(size_t N, int F, const double* t, const double* phi, double* out, double scale = 1.0,
                       const double* add = nullptr) const
    {
        partial_broadcast_dot<<<kBlocks, kThreads, 0, stream>>>(N, F, t, phi, partials);
        finish<<<1, kThreads, 0, stream>>>(partials, out, scale, 0.0, add, false);
    }
};

inline double read_scalar(const double* device, cudaStream_t stream)
{
    double value = 0;
    solver_check(cudaMemcpyAsync(&value, device, sizeof(double), cudaMemcpyDeviceToHost, stream), "read solver scalar");
    solver_check(cudaStreamSynchronize(stream), "complete solver scalar read");
    return value;
}

using DeviceApply = std::function<void(const double* in, double* out)>;

struct GMRESWorkspace {
    double* basis = nullptr;     // [(m + 1)][n]
    double* w = nullptr;         // [n]
    double* h = nullptr;         // [m + 2] (device Hessenberg column)
    double* h2 = nullptr;        // [m + 2]
    double* y = nullptr;         // [m]
    double* scalar = nullptr;    // [1]
};

struct GMRESResult {
    int iterations = 0;
    double residual = 0;  // recurrence estimate of |b - A x| at exit
    bool converged = false;
};

// Solves A x = b to |b - A x| <= target (absolute), starting from x (device, length n). restart m >= 1.
inline GMRESResult gmres(const DeviceApply& apply, const double* b, double* x, bool x_is_zero, size_t n,
                         double target, int restart, int max_iterations, const GMRESWorkspace& ws,
                         const Reducer& reduce, cublasHandle_t blas, cudaStream_t stream)
{
    GMRESResult result;
    if (n == 0) {
        result.converged = true;
        return result;
    }
    const int m = restart;
    const double one = 1.0, zero = 0.0, minus_one = -1.0;
    std::vector<double> H(size_t(m + 1) * m), cs(m), sn(m), g(m + 1), col(m + 2), y(m);
    cublasPointerMode_t mode;
    solver_check(cublasGetPointerMode(blas, &mode), "query cuBLAS pointer mode");
    solver_check(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST), "set cuBLAS pointer mode");
    solver_check(cublasSetStream(blas, stream), "set cuBLAS stream");
    auto restore = [&] { cublasSetPointerMode(blas, mode); };
    try {
        bool zero_guess = x_is_zero;
        while (true) {
            // r0 = b - A x into basis column 0.
            double* v0 = ws.basis;
            if (zero_guess) {
                solver_check(cudaMemcpyAsync(v0, b, n * sizeof(double), cudaMemcpyDeviceToDevice, stream), "copy GMRES rhs");
            } else {
                apply(x, ws.w);
                add_scaled<<<grid_of(n), 256, 0, stream>>>(n, b, -1.0, ws.w, v0);
            }
            zero_guess = false;
            reduce.norm(n, v0, ws.scalar);
            const double beta = read_scalar(ws.scalar, stream);
            result.residual = beta;
            if (not fp_is_finite(beta)) throw std::runtime_error("MACEFixedPointCuda: GMRES: non-finite residual");
            if (beta <= target) {
                result.converged = true;
                break;
            }
            if (result.iterations >= max_iterations) break;
            scale_by_inverse<<<grid_of(n), 256, 0, stream>>>(n, v0, ws.scalar, v0);
            std::fill(g.begin(), g.end(), 0.0);
            g[0] = beta;
            int k = 0;
            double estimate = beta;
            for (int j = 0; j < m and result.iterations < max_iterations; ++j) {
                double* vj = ws.basis + size_t(j) * n;
                apply(vj, ws.w);
                const int cols = j + 1;
                // Classical Gram-Schmidt, twice.
                solver_check(cublasDgemv(blas, CUBLAS_OP_T, int(n), cols, &one, ws.basis, int(n), ws.w, 1, &zero, ws.h, 1),
                             "GMRES projection");
                solver_check(cublasDgemv(blas, CUBLAS_OP_N, int(n), cols, &minus_one, ws.basis, int(n), ws.h, 1, &one, ws.w, 1),
                             "GMRES orthogonalisation");
                solver_check(cublasDgemv(blas, CUBLAS_OP_T, int(n), cols, &one, ws.basis, int(n), ws.w, 1, &zero, ws.h2, 1),
                             "GMRES reprojection");
                solver_check(cublasDgemv(blas, CUBLAS_OP_N, int(n), cols, &minus_one, ws.basis, int(n), ws.h2, 1, &one, ws.w, 1),
                             "GMRES reorthogonalisation");
                axpby<<<grid_of(size_t(cols)), 256, 0, stream>>>(size_t(cols), 1.0, ws.h2, 1.0, ws.h);
                reduce.norm(n, ws.w, ws.h + cols);
                solver_check(cudaMemcpyAsync(col.data(), ws.h, size_t(cols + 1) * sizeof(double), cudaMemcpyDeviceToHost,
                                             stream), "read GMRES Hessenberg column");
                solver_check(cudaStreamSynchronize(stream), "complete GMRES iteration");
                ++result.iterations;
                const double hn = col[cols];
                if (j + 1 < m + 1) {
                    double* next = ws.basis + size_t(j + 1) * n;
                    scale_by_inverse<<<grid_of(n), 256, 0, stream>>>(n, ws.w, ws.h + cols, next);
                }
                // Previous rotations, then a new one.
                for (int i = 0; i < j; ++i) {
                    const double a = col[i], bb = col[i + 1];
                    col[i] = cs[i] * a + sn[i] * bb;
                    col[i + 1] = -sn[i] * a + cs[i] * bb;
                }
                const double a = col[j], bb = col[j + 1];
                const double r = std::hypot(a, bb);
                cs[j] = r > 0 ? a / r : 1.0;
                sn[j] = r > 0 ? bb / r : 0.0;
                col[j] = r;
                col[j + 1] = 0.0;
                for (int i = 0; i <= j; ++i) H[size_t(i) * m + j] = col[i];
                g[j + 1] = -sn[j] * g[j];
                g[j] = cs[j] * g[j];
                estimate = std::fabs(g[j + 1]);
                k = j + 1;
                if (not fp_is_finite(estimate)) throw std::runtime_error("MACEFixedPointCuda: GMRES: non-finite Hessenberg entry");
                if (estimate <= target or not (hn > 0)) break;
            }
            // y = H^-1 g (upper triangular, k x k), x += V y.
            for (int i = k - 1; i >= 0; --i) {
                double s = g[i];
                for (int l = i + 1; l < k; ++l) s -= H[size_t(i) * m + l] * y[l];
                y[i] = H[size_t(i) * m + i] != 0 ? s / H[size_t(i) * m + i] : 0.0;
            }
            if (k > 0) {
                solver_check(cudaMemcpyAsync(ws.y, y.data(), size_t(k) * sizeof(double), cudaMemcpyHostToDevice, stream),
                             "upload GMRES coefficients");
                solver_check(cublasDgemv(blas, CUBLAS_OP_N, int(n), k, &one, ws.basis, int(n), ws.y, 1, &one, x, 1),
                             "GMRES update");
            }
            result.residual = estimate;
            if (estimate <= target) {
                result.converged = true;
                break;
            }
            if (result.iterations >= max_iterations) break;
        }
        solver_check(cudaGetLastError(), "launch GMRES kernels");
    } catch (...) {
        restore();
        throw;
    }
    restore();
    return result;
}

} // namespace fp_solver
