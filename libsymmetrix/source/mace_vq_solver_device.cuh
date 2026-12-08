#pragma once

// Device-resident projected (preconditioned) CG for the VQ charge solve: the algorithm, stopping test and error
// messages of vq_projected_pcg / vq_projected_cg (mace_vq_solver.hpp), with every vector on the GPU and the CG
// scalars (alpha, beta, rho) kept in device memory. Per iteration the host reads one small status block (|P r|^2 and
// breakdown flags) to test convergence; everything else is launched asynchronously on one stream.
// The solver's own reductions are deterministic (fixed grid, block reductions, no atomics). Repeated solves are
// still not bitwise identical because the mesh operator spreads with double atomics (as before this loop:
// repeat differences of dp ~1e-10 with the host loop too).
//
// Order of operations as in the host template: start from the masked guess moved onto the constraint, r = b - A x,
// P r, z = M r - M e (e.M r)/(e.M e), d = z, rho = (P r).z; per iteration q = A d, alpha = rho / d.q, x += alpha d,
// r -= alpha q (true residual every `refresh` iterations), stop when |P r| <= tol |P b|, beta = rho_new / rho.
// Without a preconditioner z = P r and rho = z.z (vq_projected_cg). mu = e.r / n_e from the recurrence residual.
// d.Ad <= 0 is reported in the same iteration as on the host (after the update has been applied); r.Mr <= 0 one
// iteration later, at the next status read (in the last allowed iteration it surfaces as "no convergence"). Both
// are runtime_errors and the caller restores its guess, so only the message and its timing can differ.

#include "mace_vq_solver.hpp"
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <functional>
#include <stdexcept>
#include <string>

namespace vq_device_solver {

constexpr int kBlocks = 160, kThreads = 256;

struct Scalars {
    double n_e = 0, scale2 = 0, e_me = 0;
    double dot = 0, er = 0, ez = 0, ex = 0;
    double pr2 = 0, rz = 0, dq = 0, alpha = 0, beta = 0, rz_new = 0;
    int bad_dq = 0, bad_rz = 0;
};

enum Op { STORE_NE, STORE_SCALE2, STORE_EME, STORE_ER, STORE_EZ, STORE_EX, STORE_PR2, STORE_RZ, UPDATE_DQ, UPDATE_RZ, STORE_DOT };

namespace {

// partials[block] = sum over a grid-stride slice of a[k] * b[k].
__global__ void dot_partial(size_t n, const double* a, const double* b, double* partials)
{
    using Reduce = cub::BlockReduce<double, kThreads>;
    __shared__ typename Reduce::TempStorage storage;
    double sum = 0.0;
    for (size_t k = size_t(blockIdx.x) * kThreads + threadIdx.x; k < n; k += size_t(kBlocks) * kThreads) sum += a[k] * b[k];
    sum = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

// Sums the partials and applies op to the scalars (one block).
__global__ void dot_finish(const double* partials, Scalars* s, Op op)
{
    using Reduce = cub::BlockReduce<double, kThreads>;
    __shared__ typename Reduce::TempStorage storage;
    double value = threadIdx.x < kBlocks ? partials[threadIdx.x] : 0.0;
    value = Reduce(storage).Sum(value);
    if (threadIdx.x != 0) return;
    switch (op) {
    case STORE_NE: s->n_e = value; break;
    case STORE_SCALE2: s->scale2 = value; break;
    case STORE_EME: s->e_me = value; break;
    case STORE_ER: s->er = value; break;
    case STORE_EZ: s->ez = value; break;
    case STORE_EX: s->ex = value; break;
    case STORE_PR2: s->pr2 = value; break;
    case STORE_RZ: s->rz = value; break;
    case STORE_DOT: s->dot = value; break;
    case UPDATE_DQ:
        s->dq = value;
        s->bad_dq = not (value > 0);
        s->alpha = s->rz / value;
        break;
    case UPDATE_RZ:
        s->rz_new = value;
        s->bad_rz = s->bad_rz or not (value > 0);
        s->beta = value / s->rz;
        s->rz = value;
        break;
    }
}

__global__ void mask_inplace(size_t m, const double* keep, double* x)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < m) x[k] *= keep[k];
}

// x += ((t - e.x) / n_e) e (no constraint without free monopoles).
__global__ void move_onto_constraint(size_t m, const Scalars* s, double t, const double* e, double* x)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= m or not (s->n_e > 0)) return;
    x[k] += (t - s->ex) / s->n_e * e[k];
}

// out = r - e (e.r) / n_e, with e.r in s->er.
__global__ void project(size_t m, const Scalars* s, const double* r, const double* e, double* out)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= m) return;
    const double c = s->n_e > 0 ? s->er / s->n_e : 0.0;
    out[k] = r[k] - c * e[k];
}

// z -= me (e.z) / (e.M e), with e.z in s->ez.
__global__ void correct_direction(size_t m, const Scalars* s, const double* me, double* z)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= m or not (s->n_e > 0)) return;
    z[k] -= s->ez / s->e_me * me[k];
}

__global__ void residual(size_t m, const double* b, const double* q, double* r)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < m) r[k] = b[k] - q[k];
}

__global__ void step(size_t m, const Scalars* s, const double* d, const double* q, double* x, double* r)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= m) return;
    const double alpha = s->alpha;
    x[k] += alpha * d[k];
    r[k] -= alpha * q[k];
}

__global__ void new_direction(size_t m, const Scalars* s, const double* z, double* d)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < m) d[k] = z[k] + s->beta * d[k];
}

} // namespace

// Device buffers of length m (x holds the guess on entry and the solution on exit; b, e, keep are inputs), plus
// partials (kBlocks doubles) and scalars (one Scalars). All on `stream`.
struct Buffers {
    double *x, *b, *e, *r, *pr, *z, *d, *q, *pb, *me, *partials;
    const double* keep;
    Scalars* scalars;
};

using DeviceApply = std::function<void(const double* v, double* out)>;

inline void dot(size_t m, const double* a, const double* b, const Buffers& w, Op op, cudaStream_t stream)
{
    dot_partial<<<kBlocks, kThreads, 0, stream>>>(m, a, b, w.partials);
    dot_finish<<<1, kThreads, 0, stream>>>(w.partials, w.scalars, op);
}

inline Scalars read_scalars(const Buffers& w, cudaStream_t stream)
{
    Scalars s;
    if (cudaMemcpyAsync(&s, w.scalars, sizeof(Scalars), cudaMemcpyDeviceToHost, stream) != cudaSuccess
        or cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("VQ solve: reading the device CG scalars failed");
    return s;
}

// precondition empty: unpreconditioned projected CG (as vq_projected_cg).
inline VQSolveResult projected_pcg(const DeviceApply& apply, const DeviceApply& precondition, size_t m, double t,
                                   const Buffers& w, double tol, int max_iter, cudaStream_t stream, int refresh = 50)
{
    VQSolveResult result;
    if (m == 0) return result;
    const int grid = int((m + 255) / 256);
    const bool preconditioned = bool(precondition);
    if (cudaMemsetAsync(w.scalars, 0, sizeof(Scalars), stream) != cudaSuccess)
        throw std::runtime_error("VQ solve: clearing the device CG scalars failed");
    dot(m, w.e, w.e, w, STORE_NE, stream);
    // M e and e.M e (the M-orthogonal projection of the preconditioned residual).
    if (preconditioned) {
        precondition(w.e, w.me);
        dot(m, w.e, w.me, w, STORE_EME, stream);
    }
    // Masked guess on the constraint surface.
    mask_inplace<<<grid, 256, 0, stream>>>(m, w.keep, w.x);
    dot(m, w.e, w.x, w, STORE_EX, stream);
    move_onto_constraint<<<grid, 256, 0, stream>>>(m, w.scalars, t, w.e, w.x);
    // |P b| and the initial residual.
    dot(m, w.e, w.b, w, STORE_ER, stream);
    project<<<grid, 256, 0, stream>>>(m, w.scalars, w.b, w.e, w.pb);
    dot(m, w.pb, w.pb, w, STORE_SCALE2, stream);
    apply(w.x, w.q);
    residual<<<grid, 256, 0, stream>>>(m, w.b, w.q, w.r);
    dot(m, w.e, w.r, w, STORE_ER, stream);
    project<<<grid, 256, 0, stream>>>(m, w.scalars, w.r, w.e, w.pr);
    dot(m, w.pr, w.pr, w, STORE_PR2, stream);
    Scalars s = read_scalars(w, stream);
    if (preconditioned and s.n_e > 0 and not (s.e_me > 0))
        throw std::runtime_error("VQ solve: the preconditioner is not positive definite (e.M e <= 0)");
    const double scale = s.scale2 > 0 ? std::sqrt(s.scale2) : 1.0;
    // z = M r - M e (e.M r)/(e.M e), or z = P r without a preconditioner; d = z, rho = (P r).z.
    auto precondition_projected = [&]() {
        if (preconditioned) {
            precondition(w.r, w.z);
            dot(m, w.e, w.z, w, STORE_EZ, stream);
            correct_direction<<<grid, 256, 0, stream>>>(m, w.scalars, w.me, w.z);
        } else if (cudaMemcpyAsync(w.z, w.pr, m * sizeof(double), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("VQ solve: copying the projected residual failed");
        }
    };
    double pr_norm = std::sqrt(s.pr2);
    if (pr_norm > tol * scale) {
        precondition_projected();
        if (cudaMemcpyAsync(w.d, w.z, m * sizeof(double), cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            throw std::runtime_error("VQ solve: copying the first search direction failed");
        dot(m, w.pr, w.z, w, STORE_RZ, stream);
        int k = 1;
        for (; k <= max_iter; ++k) {
            apply(w.d, w.q);
            dot(m, w.d, w.q, w, UPDATE_DQ, stream);
            step<<<grid, 256, 0, stream>>>(m, w.scalars, w.d, w.q, w.x, w.r);
            if (k % refresh == 0) {  // true residual against drift
                apply(w.x, w.q);
                residual<<<grid, 256, 0, stream>>>(m, w.b, w.q, w.r);
            }
            dot(m, w.e, w.r, w, STORE_ER, stream);
            project<<<grid, 256, 0, stream>>>(m, w.scalars, w.r, w.e, w.pr);
            dot(m, w.pr, w.pr, w, STORE_PR2, stream);
            s = read_scalars(w, stream);
            if (s.bad_rz)
                throw std::runtime_error(preconditioned ? "VQ solve: r.Mr <= 0; the preconditioner is not positive definite"
                                                        : "VQ solve: z.z <= 0 in the projected CG");
            if (s.bad_dq)
                throw std::runtime_error("VQ solve: d.Ad = " + std::to_string(s.dq) + " <= 0 at iteration "
                                         + std::to_string(k) + "; the operator is not positive definite");
            pr_norm = std::sqrt(s.pr2);
            if (pr_norm <= tol * scale) break;
            precondition_projected();
            dot(m, w.pr, w.z, w, UPDATE_RZ, stream);
            new_direction<<<grid, 256, 0, stream>>>(m, w.scalars, w.z, w.d);
        }
        if (k > max_iter)
            throw std::runtime_error("VQ solve: no convergence in " + std::to_string(max_iter)
                                     + " iterations (relative residual " + std::to_string(pr_norm / scale) + ")");
        result.iterations = k;
    }
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("VQ solve: a device CG kernel failed to launch");
    result.relative_residual = pr_norm / scale;
    if (s.n_e > 0) result.mu = s.er / s.n_e;
    return result;
}

} // namespace vq_device_solver
