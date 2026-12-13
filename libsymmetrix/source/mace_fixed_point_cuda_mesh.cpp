/*
   FixedPoint field-feature mesh (see mace_fixed_point_cuda_mesh.hpp). Adapted from LSCCudaMesh
   (mace_lsc_cuda_mesh.cpp), whose B-splines, spreading, cuFFT and gathering were adapted from
   pair_symmetrix_mace_polar_cuda_kokkos.cpp, wcwitt/symmetrix commit b907f04026f2dda4c43d66511a7c37db8a82a7d4.
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   Copyright (2003) Sandia Corporation. Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software. Distributed under the GNU General Public
   License; see pair_symmetrix/LICENSE in this repository.
*/
#include "mace_fixed_point_cuda_mesh.hpp"
#include "mace_lsc_mesh_common.hpp"
#include <cuda_runtime.h>
#include <cufft.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace {
constexpr int MAX_WIDTHS = 4;
constexpr int MAX_FEATURES = 4 * MAX_WIDTHS;

void check(cudaError_t status, const char* what)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("FixedPointCudaMesh: ") + what + ": " + cudaGetErrorString(status));
}
void fft_check(cufftResult status, const char* what)
{
    if (status != CUFFT_SUCCESS)
        throw std::runtime_error(std::string("FixedPointCudaMesh: ") + what + ": cuFFT error " + std::to_string(status));
}
void require(bool valid, const std::string& message)
{
    if (!valid) throw std::invalid_argument("FixedPointCudaMesh: " + message);
}

// Everything the kernels need, passed by value.
struct Grid {
    int shape[3], bounds[3], order, S, F;
    double b[9], J[9], volume, cutoff2, prefactor, sigma_d2;
    double sigma_s2[MAX_WIDTHS], a0s[MAX_WIDTHS], a1s[MAX_WIDTHS], a0d, a1d;
    bool slab, include_self;
    double self[MAX_FEATURES * 4], internal[MAX_FEATURES * 4];
    int potential_slot, field_z_slot;  // positions of V and E_z in the permuted node vector
};

// Same reversed cardinal stencil as Polar, the CPU mesh and LSCCudaMesh.
__device__ void cardinal(int P, double f, double* t)
{
    double M[11][11] = {};
    M[1][0] = 1;
    for (int n = 2; n <= P; ++n)
        for (int j = 0; j < n; ++j)
            M[n][j] = ((f + j) * M[n - 1][j] + (n - f - j) * (j > 0 ? M[n - 1][j - 1] : 0.0)) / (n - 1);
    for (int k = 0; k < P; ++k) {
        const int j = P - 1 - k;
        t[k] = M[P][j];
        t[P + k] = M[P - 1][j] - (j > 0 ? M[P - 1][j - 1] : 0.0);
        t[2 * P + k] = M[P - 2][j] - 2 * (j > 0 ? M[P - 2][j - 1] : 0.0) + (j > 1 ? M[P - 2][j - 2] : 0.0);
    }
}
__device__ __forceinline__ int wrap(int x, int n) { return (x % n + n) % n; }
__device__ __forceinline__ size_t index(const Grid& g, int x, int y, int z)
{
    return (size_t(wrap(z, g.shape[2])) * g.shape[1] + wrap(y, g.shape[1])) * g.shape[0] + wrap(x, g.shape[0]);
}
// Cartesian dipole (x, y, z) of the density layout (q, p_y, p_z, p_x).
__device__ __forceinline__ void cartesian_dipole(const double* r, double* m)
{
    m[0] = r[3];
    m[1] = r[1];
    m[2] = r[2];
}
// e3nn order (y, z, x) -> Cartesian component.
__device__ constexpr int E3NN_TO_CART[3] = {1, 2, 0};
// Cartesian component -> density layout index.
__device__ constexpr int CART_TO_DENSITY[3] = {3, 1, 2};

__global__ void particles(int N, Grid g, const double* xyz, int* base, double* theta)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    for (int d = 0; d < 3; ++d) {
        double f = 0;
        for (int a = 0; a < 3; ++a) f += xyz[3 * size_t(i) + a] * g.b[3 * d + a] / (2 * lsc_mesh::PI);
        f -= floor(f);
        const double u = f * g.shape[d];
        const int i0 = int(floor(u));
        base[3 * i + d] = i0 - (g.order - 1) + g.order / 2;
        cardinal(g.order, u - i0, theta + (size_t(i) * 9 + 3 * d) * g.order);
    }
}
__global__ void to_float(size_t n, const double* in, float* out)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < n) out[k] = float(in[k]);
}
__global__ void spline_modulus(Grid g, double* mod)
{
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= g.shape[0] + g.shape[1] + g.shape[2]) return;
    int d = 0, k = slot;
    while (k >= g.shape[d]) k -= g.shape[d++];
    double t[30];
    cardinal(g.order, 0, t);
    double re = 0, im = 0;
    for (int j = 0; j <= g.order - 2; ++j) {
        const double phase = 2 * lsc_mesh::PI * k * j / g.shape[d];
        re += t[g.order - 2 - j] * cos(phase);
        im += t[g.order - 2 - j] * sin(phase);
    }
    mod[slot] = re * re + im * im;
}
__device__ bool active_mode(const int* mode, const Grid& g)
{
    int first = 0;
    while (first < 3 && mode[first] == 0) ++first;
    if (first == 3) return false;
    int n[3];
    for (int a = 0; a < 3; ++a) n[a] = mode[first] < 0 ? -mode[a] : mode[a];
    return n[0] >= 0 && n[0] < g.bounds[0] && n[1] >= (n[0] == 0 ? 0 : -g.bounds[1]) && n[1] < g.bounds[1]
        && n[2] >= (n[0] == 0 && n[1] == 0 ? 1 : -g.bounds[2]) && n[2] < g.bounds[2];
}
// Influence function of each feature width on the half spectrum (shape[0]/2+1) x shape[1] x shape[2]; real and even
// in k (see LSCCudaMesh's influence), so every FFT pair below gives the real symmetric circular convolution.
__global__ void influence(int half, Grid g, const double* mod, double* factor)
{
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= half) return;
    const int hx = g.shape[0] / 2 + 1;
    const int ix = slot % hx, iy = slot / hx % g.shape[1], iz = slot / (hx * g.shape[1]);
    int mode[3] = {ix, iy, iz};
    for (int d = 0; d < 3; ++d)
        if (2 * mode[d] > g.shape[d]) mode[d] -= g.shape[d];
    double k[3] = {};
    for (int a = 0; a < 3; ++a)
        for (int d = 0; d < 3; ++d) k[a] += mode[d] * g.b[3 * d + a];
    const double norm = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    const bool active = active_mode(mode, g) && norm > 0 && norm <= g.cutoff2;
    const double spline = mod[ix] * mod[g.shape[0] + iy] * mod[g.shape[0] + g.shape[1] + iz];
    for (int s = 0; s < g.S; ++s)
        factor[size_t(s) * half + slot] =
            active ? g.prefactor * exp(-0.5 * (g.sigma_d2 + g.sigma_s2[s]) * norm) / norm / spline : 0.0;
}
// One thread per (atom, y, z) stencil row: the density basis (amplitudes a0_d, a1_d) on one real grid.
// T: grid / B-spline precision (double, or float for the float32 inner Krylov products; stage 10).
template <class T>
__global__ void spread_density(size_t work, Grid g, const double* rho, const int* base, const T* theta, T* grid)
{
    const size_t slot = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (slot >= work) return;
    const int P = g.order, i = int(slot / (P * P)), z = int(slot / P % P), y = int(slot % P);
    const double* r = rho + 4 * size_t(i);
    double m[3];
    cartesian_dipole(r, m);
    const T c = T(g.a0d * r[0]);
    T mu[3];
    for (int d = 0; d < 3; ++d) {
        double value = 0;
        for (int a = 0; a < 3; ++a) value += g.J[3 * d + a] * g.a1d * m[a];
        mu[d] = T(value);
    }
    const T* tx = theta + size_t(i) * 9 * P;
    const T *ty = tx + 3 * P, *tz = ty + 3 * P;
    const T c_yz = c * ty[y] * tz[z], x_yz = mu[0] * ty[y] * tz[z], y_yz = mu[1] * ty[P + y] * tz[z],
            z_yz = mu[2] * ty[y] * tz[P + z];
    for (int x = 0; x < P; ++x) {
        const T value = (c_yz + y_yz + z_yz) * tx[x] + x_yz * tx[P + x];
        atomicAdd(grid + index(g, base[3 * i] + x, base[3 * i + 1] + y, base[3 * i + 2] + z), value);
    }
}
// Transpose of gather_features: each width's features (amplitudes a0_s, a1_s) on its own real grid.
template <class T>
__global__ void spread_features(size_t work, Grid g, const double* w, const int* base, const T* theta, T* grids,
                                size_t points)
{
    const size_t slot = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (slot >= work) return;
    const int P = g.order, i = int(slot / (P * P)), z = int(slot / P % P), y = int(slot % P);
    const double* wi = w + size_t(g.F) * i;
    const T* tx = theta + size_t(i) * 9 * P;
    const T *ty = tx + 3 * P, *tz = ty + 3 * P;
    for (int s = 0; s < g.S; ++s) {
        double m[3];
        for (int k = 0; k < 3; ++k) m[E3NN_TO_CART[k]] = g.a1s[s] * wi[g.S + 3 * s + k];
        const T c = T(g.a0s[s] * wi[s]);
        T mu[3];
        for (int d = 0; d < 3; ++d) {
            double value = 0;
            for (int a = 0; a < 3; ++a) value += g.J[3 * d + a] * m[a];
            mu[d] = T(value);
        }
        const T c_yz = c * ty[y] * tz[z], x_yz = mu[0] * ty[y] * tz[z], y_yz = mu[1] * ty[P + y] * tz[z],
                z_yz = mu[2] * ty[y] * tz[P + z];
        T* target = grids + size_t(s) * points;
        for (int x = 0; x < P; ++x) {
            const T value = (c_yz + y_yz + z_yz) * tx[x] + x_yz * tx[P + x];
            atomicAdd(target + index(g, base[3 * i] + x, base[3 * i + 1] + y, base[3 * i + 2] + z), value);
        }
    }
}
// spectra[s] = spectrum * factor[s] (C: cufftDoubleComplex or cufftComplex)
template <class C>
__global__ void widen(int half, int S, const double* factor, const C* spectrum, C* spectra)
{
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= half) return;
    using R = decltype(C{}.x);
    const C value = spectrum[slot];
    for (int s = 0; s < S; ++s) {
        const R f = R(factor[size_t(s) * half + slot]);
        spectra[size_t(s) * half + slot] = C{value.x * f, value.y * f};
    }
}
// spectrum = sum_s spectra[s] * factor[s]
template <class C>
__global__ void narrow(int half, int S, const double* factor, const C* spectra, C* spectrum)
{
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= half) return;
    using R = decltype(C{}.x);
    R re = 0, im = 0;
    for (int s = 0; s < S; ++s) {
        const R f = R(factor[size_t(s) * half + slot]);
        re += spectra[size_t(s) * half + slot].x * f;
        im += spectra[size_t(s) * half + slot].y * f;
    }
    spectrum[slot] = C{re, im};
}
// Per-atom terms of the slab sums: P_z = sum_j q_j z_j + p_z,j (density) or T = sum_i u_i z_i + t_i (features,
// u, t: the internal-field matrix columns of V and E_z contracted with w_i).
__global__ void slab_terms_density(int N, const double* xyz, const double* rho, double* terms)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    terms[i] = rho[4 * size_t(i)] * xyz[3 * size_t(i) + 2] + rho[4 * size_t(i) + 2];
}
__device__ __forceinline__ void slab_columns(const Grid& g, const double* wi, double& u, double& t)
{
    u = 0;
    t = 0;
    for (int f = 0; f < g.F; ++f) {
        u += wi[f] * g.internal[4 * f + g.potential_slot];
        t += wi[f] * g.internal[4 * f + g.field_z_slot];
    }
}
__global__ void slab_terms_features(int N, Grid g, const double* xyz, const double* w, double* terms)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double u, t;
    slab_columns(g, w + size_t(g.F) * i, u, t);
    terms[i] = u * xyz[3 * size_t(i) + 2] + t;
}
// One warp per atom; lanes split the P^3 stencil. Feature output as the mace-tools order, plus the slab correction
// (pz: device P_z) and minus the on-site term when the model excludes it.
template <class T>
__global__ void gather_features(int N, Grid g, const T* grids, size_t points, const int* base,
                                const T* theta, const double* xyz, const double* rho, const double* pz,
                                double* features)
{
    const int i = int((size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32), lane = threadIdx.x % 32;
    if (i >= N) return;
    const int P = g.order, P2 = P * P, P3 = P2 * P;
    const T* tx = theta + size_t(i) * 9 * P;
    const T *ty = tx + 3 * P, *tz = ty + 3 * P;
    const int bx = base[3 * i], by = base[3 * i + 1], bz = base[3 * i + 2];
    T q[MAX_WIDTHS] = {}, grad[MAX_WIDTHS][3] = {};
    for (int t = lane; t < P3; t += 32) {
        const int x = t % P, y = t / P % P, z = t / P2;
        const size_t at = index(g, bx + x, by + y, bz + z);
        const T w0 = tx[x] * ty[y] * tz[z], wx = tx[P + x] * ty[y] * tz[z], wy = tx[x] * ty[P + y] * tz[z],
                wz = tx[x] * ty[y] * tz[P + z];
#pragma unroll
        for (int s = 0; s < MAX_WIDTHS; ++s) {
            if (s >= g.S) break;
            const T v = grids[size_t(s) * points + at];
            q[s] += w0 * v;
            grad[s][0] += wx * v;
            grad[s][1] += wy * v;
            grad[s][2] += wz * v;
        }
    }
#pragma unroll
    for (int s = 0; s < MAX_WIDTHS; ++s) {
        if (s >= g.S) break;
        for (int offset = 16; offset > 0; offset >>= 1) {
            q[s] += __shfl_down_sync(0xffffffffu, q[s], offset);
            for (int d = 0; d < 3; ++d) grad[s][d] += __shfl_down_sync(0xffffffffu, grad[s][d], offset);
        }
    }
    if (lane) return;
    double* out = features + size_t(g.F) * i;
    for (int s = 0; s < g.S; ++s) {
        out[s] = g.a0s[s] * q[s];
        double cart[3];
        for (int a = 0; a < 3; ++a) {
            cart[a] = 0;
            for (int d = 0; d < 3; ++d) cart[a] += g.J[3 * d + a] * grad[s][d];
        }
        for (int k = 0; k < 3; ++k) out[g.S + 3 * s + k] = g.a1s[s] * cart[E3NN_TO_CART[k]];
    }
    const double* r = rho + 4 * size_t(i);
    if (!g.include_self)
        for (int f = 0; f < g.F; ++f)
            for (int c = 0; c < 4; ++c) out[f] -= g.self[4 * f + c] * r[c];
    if (g.slab) {
        const double Ez = g.prefactor * (*pz);
        for (int f = 0; f < g.F; ++f)
            out[f] += g.internal[4 * f + g.potential_slot] * Ez * xyz[3 * size_t(i) + 2]
                + g.internal[4 * f + g.field_z_slot] * Ez;
    }
}
// Transpose of spread_density: one warp per atom on one grid; plus the transposed on-site and slab terms.
template <class T>
__global__ void gather_density(int N, Grid g, const T* grid, const int* base, const T* theta,
                               const double* xyz, const double* w, const double* slab_total, double* out)
{
    const int i = int((size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32), lane = threadIdx.x % 32;
    if (i >= N) return;
    const int P = g.order, P2 = P * P, P3 = P2 * P;
    const T* tx = theta + size_t(i) * 9 * P;
    const T *ty = tx + 3 * P, *tz = ty + 3 * P;
    const int bx = base[3 * i], by = base[3 * i + 1], bz = base[3 * i + 2];
    T q = 0, grad[3] = {};
    for (int t = lane; t < P3; t += 32) {
        const int x = t % P, y = t / P % P, z = t / P2;
        const T v = grid[index(g, bx + x, by + y, bz + z)];
        q += tx[x] * ty[y] * tz[z] * v;
        grad[0] += tx[P + x] * ty[y] * tz[z] * v;
        grad[1] += tx[x] * ty[P + y] * tz[z] * v;
        grad[2] += tx[x] * ty[y] * tz[P + z] * v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        q += __shfl_down_sync(0xffffffffu, q, offset);
        for (int d = 0; d < 3; ++d) grad[d] += __shfl_down_sync(0xffffffffu, grad[d], offset);
    }
    if (lane) return;
    double* o = out + 4 * size_t(i);
    o[0] = g.a0d * q;
    for (int a = 0; a < 3; ++a) {
        double value = 0;
        for (int d = 0; d < 3; ++d) value += g.J[3 * d + a] * grad[d];
        o[CART_TO_DENSITY[a]] = g.a1d * value;
    }
    const double* wi = w + size_t(g.F) * i;
    if (!g.include_self)
        for (int c = 0; c < 4; ++c)
            for (int f = 0; f < g.F; ++f) o[c] -= g.self[4 * f + c] * wi[f];
    if (g.slab) {
        const double factor = g.prefactor * (*slab_total);
        o[0] += factor * xyz[3 * size_t(i) + 2];
        o[2] += factor;
    }
}
// d/dr_i of <source_i, field> for a source (c, Cartesian dipole m) spread with the B-splines at r_i:
// c grad(field) + H(field) m (LSCCudaMesh's gather dx).
__device__ __forceinline__ void source_force(const Grid& g, double c, const double* m, const double* grad,
                                             const double* hu, double* force)
{
    // hu: xx yy zz xy xz yz in grid coordinates
    const double H[3][3] = {{hu[0], hu[3], hu[4]}, {hu[3], hu[1], hu[5]}, {hu[4], hu[5], hu[2]}};
    for (int a = 0; a < 3; ++a) {
        double gc = 0;
        for (int d = 0; d < 3; ++d) gc += g.J[3 * d + a] * grad[d];
        double value = c * gc;
        for (int b = 0; b < 3; ++b) {
            double hab = 0;
            for (int d = 0; d < 3; ++d)
                for (int e = 0; e < 3; ++e) hab += g.J[3 * d + a] * H[d][e] * g.J[3 * e + b];
            value += hab * m[b];
        }
        force[a] += value;
    }
}
// position_vjp: one warp per atom; psi: the transposed field (sum_s Conv_s spread_s(w)) seen by the density
// source; phi[s]: Conv_s spread_d(rho) seen by the width-s feature source. Plus the slab term (z only).
__global__ void gather_forces(int N, Grid g, const double* psi, const double* phi, size_t points, const int* base,
                              const double* theta, const double* xyz, const double* rho, const double* w,
                              const double* pz, const double* slab_total, double* gradient, bool accumulate)
{
    const int i = int((size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32), lane = threadIdx.x % 32;
    if (i >= N) return;
    const int P = g.order, P2 = P * P, P3 = P2 * P;
    const double* tx = theta + size_t(i) * 9 * P;
    const double *ty = tx + 3 * P, *tz = ty + 3 * P;
    const int bx = base[3 * i], by = base[3 * i + 1], bz = base[3 * i + 2];
    // acc[k][0..2]: gradient, acc[k][3..8]: Hessian (xx yy zz xy xz yz); k = 0: psi, 1 + s: phi[s]
    double acc[1 + MAX_WIDTHS][9] = {};
    for (int t = lane; t < P3; t += 32) {
        const int x = t % P, y = t / P % P, z = t / P2;
        const size_t at = index(g, bx + x, by + y, bz + z);
        const double w9[9] = {tx[P + x] * ty[y] * tz[z],     tx[x] * ty[P + y] * tz[z],     tx[x] * ty[y] * tz[P + z],
                              tx[2 * P + x] * ty[y] * tz[z], tx[x] * ty[2 * P + y] * tz[z], tx[x] * ty[y] * tz[2 * P + z],
                              tx[P + x] * ty[P + y] * tz[z], tx[P + x] * ty[y] * tz[P + z], tx[x] * ty[P + y] * tz[P + z]};
        const double v0 = psi[at];
        for (int k = 0; k < 9; ++k) acc[0][k] += w9[k] * v0;
#pragma unroll
        for (int s = 0; s < MAX_WIDTHS; ++s) {
            if (s >= g.S) break;
            const double v = phi[size_t(s) * points + at];
            for (int k = 0; k < 9; ++k) acc[1 + s][k] += w9[k] * v;
        }
    }
#pragma unroll
    for (int s = 0; s <= MAX_WIDTHS; ++s) {
        if (s > g.S) break;
        for (int offset = 16; offset > 0; offset >>= 1)
            for (int k = 0; k < 9; ++k) acc[s][k] += __shfl_down_sync(0xffffffffu, acc[s][k], offset);
    }
    if (lane) return;
    double force[3] = {};
    const double* r = rho + 4 * size_t(i);
    double m[3];
    cartesian_dipole(r, m);
    for (int a = 0; a < 3; ++a) m[a] *= g.a1d;
    source_force(g, g.a0d * r[0], m, acc[0], acc[0] + 3, force);
    const double* wi = w + size_t(g.F) * i;
    for (int s = 0; s < g.S; ++s) {
        double ms[3];
        for (int k = 0; k < 3; ++k) ms[E3NN_TO_CART[k]] = g.a1s[s] * wi[g.S + 3 * s + k];
        source_force(g, g.a0s[s] * wi[s], ms, acc[1 + s], acc[1 + s] + 3, force);
    }
    if (g.slab) {
        double u, t;
        slab_columns(g, wi, u, t);
        force[2] += g.prefactor * (r[0] * (*slab_total) + (*pz) * u);
    }
    double* out = gradient + 3 * size_t(i);
    for (int a = 0; a < 3; ++a) out[a] = accumulate ? out[a] + force[a] : force[a];
}
} // namespace

bool fixed_point_cuda_mesh_compiled() { return true; }

struct FixedPointCudaMesh::Workspace {
    struct Allocation {
        void* pointer = nullptr;
        size_t capacity = 0;
    };
    std::mutex mutex;
    int device_id = -1;
    cudaStream_t last_stream = nullptr, diagnostic_stream = nullptr;
    bool used = false;
    std::map<std::string, Allocation> arrays;
    // Geometry cache.
    bool grid_valid = false, weights_valid = false;
    std::array<double, 9> cell{};
    std::array<bool, 3> pbc{};
    std::array<int, 3> fft_shape{};
    int fft_widths = 0;
    const double* positions = nullptr;
    int num_nodes = 0;
    unsigned long long version = 0, host_version = 0;
    Grid grid{};
    cufftHandle forward = 0, inverse = 0, forward_many = 0, inverse_many = 0;
    // float32 plans and B-spline weights for the inner Krylov products (created on first use; stage 10).
    cufftHandle forward32 = 0, inverse32 = 0, forward_many32 = 0, inverse_many32 = 0;
    bool theta32_valid = false;

    explicit Workspace(int device) : device_id(device)
    {
        check(cudaStreamCreateWithFlags(&diagnostic_stream, cudaStreamNonBlocking), "create diagnostic stream");
    }
    void active() { check(cudaSetDevice(device_id), "select mesh device"); }
    void wait()
    {
        if (used) check(cudaStreamSynchronize(last_stream), "finish previous mesh work");
    }
    void begin(cudaStream_t stream)
    {
        active();
        if (used && stream != last_stream) wait();
        last_stream = stream;
        used = true;
    }
    void destroy_plans()
    {
        for (auto* plan : {&forward, &inverse, &forward_many, &inverse_many, &forward32, &inverse32, &forward_many32,
                           &inverse_many32})
            if (*plan) {
                cufftDestroy(*plan);
                *plan = 0;
            }
    }
    ~Workspace()
    {
        int old = -1;
        cudaGetDevice(&old);
        cudaSetDevice(device_id);
        if (used) cudaStreamSynchronize(last_stream);
        destroy_plans();
        for (auto& [name, a] : arrays)
            if (a.pointer) cudaFree(a.pointer);
        if (diagnostic_stream) cudaStreamDestroy(diagnostic_stream);
        if (old >= 0) cudaSetDevice(old);
    }
    template <class T> T* buffer(const char* name, size_t count)
    {
        auto& a = arrays[name];
        require(count <= std::numeric_limits<size_t>::max() / sizeof(T), "excessive buffer size");
        const size_t bytes = std::max<size_t>(count, 1) * sizeof(T);
        if (bytes > a.capacity) {
            wait();
            if (a.pointer) check(cudaFree(a.pointer), "free mesh buffer");
            a.pointer = nullptr;
            a.capacity = 0;
            check(cudaMalloc(&a.pointer, bytes), "allocate mesh buffer");
            a.capacity = bytes;
        }
        return static_cast<T*>(a.pointer);
    }
    // x (shape[0]) is the fastest cuFFT axis, so the half spectrum is (shape[0]/2+1) x shape[1] x shape[2].
    void configure(const std::array<int, 3>& dims, int S)
    {
        if (fft_shape == dims && fft_widths == S && forward) return;
        wait();
        destroy_plans();
        int n[3] = {dims[2], dims[1], dims[0]};
        fft_check(cufftPlan3d(&forward, dims[2], dims[1], dims[0], CUFFT_D2Z), "create D2Z plan");
        fft_check(cufftPlan3d(&inverse, dims[2], dims[1], dims[0], CUFFT_Z2D), "create Z2D plan");
        // Batched plans over the S feature widths, contiguous batches (basic layout).
        const int points = dims[0] * dims[1] * dims[2], half = (dims[0] / 2 + 1) * dims[1] * dims[2];
        fft_check(cufftPlanMany(&forward_many, 3, n, nullptr, 1, points, nullptr, 1, half, CUFFT_D2Z, S),
                  "create batched D2Z plan");
        fft_check(cufftPlanMany(&inverse_many, 3, n, nullptr, 1, half, nullptr, 1, points, CUFFT_Z2D, S),
                  "create batched Z2D plan");
        fft_shape = dims;
        fft_widths = S;
    }
    void configure32()
    {
        if (forward32) return;
        const auto& dims = fft_shape;
        const int S = fft_widths;
        int n[3] = {dims[2], dims[1], dims[0]};
        fft_check(cufftPlan3d(&forward32, dims[2], dims[1], dims[0], CUFFT_R2C), "create R2C plan");
        fft_check(cufftPlan3d(&inverse32, dims[2], dims[1], dims[0], CUFFT_C2R), "create C2R plan");
        const int points = dims[0] * dims[1] * dims[2], half = (dims[0] / 2 + 1) * dims[1] * dims[2];
        fft_check(cufftPlanMany(&forward_many32, 3, n, nullptr, 1, points, nullptr, 1, half, CUFFT_R2C, S),
                  "create batched R2C plan");
        fft_check(cufftPlanMany(&inverse_many32, 3, n, nullptr, 1, half, nullptr, 1, points, CUFFT_C2R, S),
                  "create batched C2R plan");
    }
    void sum(const double* input, double* output, int count, cudaStream_t stream)
    {
        if (!count) {
            check(cudaMemsetAsync(output, 0, sizeof(double), stream), "clear empty sum");
            return;
        }
        size_t bytes = 0;
        check(cub::DeviceReduce::Sum(nullptr, bytes, input, output, count, stream), "size mesh reduction");
        auto temp = buffer<char>("reduce_temp", bytes);
        check(cub::DeviceReduce::Sum(temp, bytes, input, output, count, stream), "mesh reduction");
    }
};

FixedPointCudaMesh::FixedPointCudaMesh(const FixedPointMeshParameters& p, double mesh_spacing, int spline_order)
    : spacing(mesh_spacing), order(spline_order), parameters(p)
{
    require(fp_is_finite(spacing) && spacing > 0, "spacing must be finite and positive");
    require(order >= 4 && order <= 10, "order must be between 4 and 10");
    S = int(p.feature_sigmas.size());
    require(S >= 1 && S <= MAX_WIDTHS, "between 1 and 4 feature widths are supported");
    require(p.feature_a.size() == size_t(2 * S), "feature_a must be [S][2]");
    require(p.internal_field_matrix.size() == size_t(16 * S), "internal_field_matrix must be [F][4]");
    require(p.include_self_interaction || p.self_interaction_matrix.size() == size_t(16 * S),
            "self_interaction_matrix must be [F][4]");
    require(fp_is_finite(p.field_constant) && p.field_constant > 0, "invalid field constant");
    require(fp_is_finite(p.kspace_cutoff) && p.kspace_cutoff > 0, "invalid reciprocal cutoff");
    require(fp_is_finite(p.density_sigma) && p.density_sigma > 0, "invalid density width");
    std::array<bool, 4> seen{};
    for (int c : p.node_vector_order) {
        require(c >= 0 && c < 4 && !seen[c], "node_vector_order must be a permutation of 0..3");
        seen[c] = true;
    }
    int device = 0;
    check(cudaGetDevice(&device), "get mesh device");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device), "get mesh device properties");
    device_name = prop.name;
    workspace = std::make_unique<Workspace>(device);
}
FixedPointCudaMesh::~FixedPointCudaMesh() = default;

void FixedPointCudaMesh::set_geometry(const double* positions, int N, const std::array<double, 9>& cell,
                                      const std::array<bool, 3>& pbc, unsigned long long version,
                                      CUstream_st* stream_)
{
    require(N >= 0 && size_t(N) <= size_t(std::numeric_limits<int>::max() / 100), "invalid number of atoms");
    require(pbc[0] && pbc[1], "the mesh needs periodic x and y (pbc T T T or T T F)");
    require(!N || positions, "missing device positions");
    std::lock_guard<std::mutex> lock(workspace->mutex);
    auto& w = *workspace;
    const cudaStream_t stream = stream_;
    w.begin(stream);
    const auto& p = parameters;
    if (!w.grid_valid || w.cell != cell || w.pbc != pbc) {
        w.grid_valid = false;
        w.weights_valid = false;
        LSCElectrostaticsContext context;
        context.cell = cell;
        context.pbc = {true, true, true};  // the mesh is always 3D periodic; T T F adds the slab correction
        context.mode = "pbc";
        context.parameters.field_constant = p.field_constant;
        context.parameters.kspace_cutoff = p.kspace_cutoff;
        context.parameters.sigma2 = p.density_sigma * p.density_sigma;
        context.parameters.a = p.density_a;
        const auto geometry = lsc_mesh::geometry(context, spacing, order);
        Grid& g = w.grid;
        g = Grid{};
        g.order = order;
        g.S = S;
        g.F = 4 * S;
        g.volume = geometry.volume;
        g.cutoff2 = p.kspace_cutoff * p.kspace_cutoff;
        g.prefactor = p.field_constant / geometry.volume;
        g.sigma_d2 = p.density_sigma * p.density_sigma;
        g.a0d = p.density_a[0] * lsc_mesh::Y00;
        g.a1d = p.density_a[1] * lsc_mesh::Y1;
        for (int s = 0; s < S; ++s) {
            g.sigma_s2[s] = p.feature_sigmas[s] * p.feature_sigmas[s];
            g.a0s[s] = p.feature_a[2 * s] * lsc_mesh::Y00;
            g.a1s[s] = p.feature_a[2 * s + 1] * lsc_mesh::Y1;
        }
        for (int d = 0; d < 3; ++d) {
            g.shape[d] = geometry.shape[d];
            g.bounds[d] = geometry.bounds[d];
            for (int a = 0; a < 3; ++a) {
                g.b[3 * d + a] = geometry.reciprocal[d][a];
                g.J[3 * d + a] = geometry.J[d][a];
            }
        }
        g.slab = !pbc[2];
        g.include_self = p.include_self_interaction;
        for (size_t k = 0; k < p.internal_field_matrix.size(); ++k) g.internal[k] = p.internal_field_matrix[k];
        if (!g.include_self)
            for (size_t k = 0; k < p.self_interaction_matrix.size(); ++k) g.self[k] = p.self_interaction_matrix[k];
        for (int c = 0; c < 4; ++c) {
            if (p.node_vector_order[c] == 0) g.potential_slot = c;
            if (p.node_vector_order[c] == 3) g.field_z_slot = c;
        }
        w.configure(geometry.shape, S);
        grid_shape = geometry.shape;
        const int half = (g.shape[0] / 2 + 1) * g.shape[1] * g.shape[2];
        const int moduli = g.shape[0] + g.shape[1] + g.shape[2];
        auto mod = w.buffer<double>("modulus", moduli);
        auto factor = w.buffer<double>("influence", size_t(S) * half);
        spline_modulus<<<(moduli + 127) / 128, 128, 0, stream>>>(g, mod);
        influence<<<(half + 127) / 128, 128, 0, stream>>>(half, g, mod, factor);
        check(cudaGetLastError(), "launch influence function");
        w.cell = cell;
        w.pbc = pbc;
        w.grid_valid = true;
    }
    if (!w.weights_valid || w.positions != positions || w.num_nodes != N || w.version != version) {
        auto theta = w.buffer<double>("theta", size_t(N) * 9 * order);
        auto base = w.buffer<int>("base", size_t(N) * 3);
        if (N) particles<<<(N + 127) / 128, 128, 0, stream>>>(N, w.grid, positions, base, theta);
        check(cudaGetLastError(), "launch B-spline weights");
        w.positions = positions;
        w.num_nodes = N;
        w.version = version;
        w.weights_valid = true;
        w.theta32_valid = false;
    }
}

namespace {
// FFT traits: double (D2Z / Z2D) or float (R2C / C2R) grids.
template <class T> struct Fft;
template <> struct Fft<double> {
    using Complex = cufftDoubleComplex;
    static cufftResult forward(cufftHandle plan, double* in, Complex* out) { return cufftExecD2Z(plan, in, out); }
    static cufftResult inverse(cufftHandle plan, Complex* in, double* out) { return cufftExecZ2D(plan, in, out); }
};
template <> struct Fft<float> {
    using Complex = cufftComplex;
    static cufftResult forward(cufftHandle plan, float* in, Complex* out) { return cufftExecR2C(plan, in, out); }
    static cufftResult inverse(cufftHandle plan, Complex* in, float* out) { return cufftExecC2R(plan, in, out); }
};
} // namespace

// B-spline weights in the grid precision T (the float copy is made once per geometry).
template <class T>
static const T* mesh_theta(FixedPointCudaMesh::Workspace& w, int N, int order, cudaStream_t stream)
{
    const size_t count = size_t(N) * 9 * order;
    auto theta = w.buffer<double>("theta", count);
    if constexpr (std::is_same_v<T, double>) {
        return theta;
    } else {
        auto theta32 = w.buffer<float>("theta32", count);
        if (!w.theta32_valid) {
            to_float<<<(count + 255) / 256, 256, 0, stream>>>(count, theta, theta32);
            w.theta32_valid = true;
        }
        w.configure32();
        return theta32;
    }
}

template <class T>
static void mesh_apply(FixedPointCudaMesh::Workspace& w, int S, int order, const double* rho, double* features,
                       cudaStream_t stream)
{
    using C = typename Fft<T>::Complex;
    const Grid& g = w.grid;
    const int N = w.num_nodes;
    const bool single = std::is_same_v<T, float>;
    const size_t points = size_t(g.shape[0]) * g.shape[1] * g.shape[2];
    const int half = (g.shape[0] / 2 + 1) * g.shape[1] * g.shape[2];
    const T* theta = mesh_theta<T>(w, N, order, stream);
    auto base = w.buffer<int>("base", size_t(N) * 3);
    auto real = w.buffer<T>(single ? "real32" : "real", points);
    auto spectrum = w.buffer<C>(single ? "spectrum32" : "spectrum", half);
    auto spectra = w.buffer<C>(single ? "spectra32" : "spectra", size_t(S) * half);
    auto reals = w.buffer<T>(single ? "reals32" : "reals", size_t(S) * points);
    auto factor = w.buffer<double>("influence", size_t(S) * half);
    auto terms = w.buffer<double>("terms", N);
    auto pz = w.buffer<double>("pz", 1);
    check(cudaMemsetAsync(real, 0, points * sizeof(T), stream), "clear mesh");
    const size_t work = size_t(N) * order * order;
    spread_density<T><<<(work + 127) / 128, 128, 0, stream>>>(work, g, rho, base, theta, real);
    const cufftHandle forward = single ? w.forward32 : w.forward, inverse_many = single ? w.inverse_many32 : w.inverse_many;
    fft_check(cufftSetStream(forward, stream), "set forward FFT stream");
    fft_check(Fft<T>::forward(forward, real, spectrum), "forward FFT");
    widen<C><<<(half + 127) / 128, 128, 0, stream>>>(half, S, factor, spectrum, spectra);
    fft_check(cufftSetStream(inverse_many, stream), "set batched inverse FFT stream");
    fft_check(Fft<T>::inverse(inverse_many, spectra, reals), "batched inverse FFT");
    if (g.slab) {
        slab_terms_density<<<(N + 127) / 128, 128, 0, stream>>>(N, w.positions, rho, terms);
        w.sum(terms, pz, N, stream);
    }
    gather_features<T><<<(size_t(N) * 32 + 127) / 128, 128, 0, stream>>>(N, g, reals, points, base, theta,
                                                                          w.positions, rho, pz, features);
    check(cudaGetLastError(), "launch feature kernels");
}

template <class T>
static void mesh_apply_transpose(FixedPointCudaMesh::Workspace& w, int S, int order, const double* wf, double* out,
                                 cudaStream_t stream)
{
    using C = typename Fft<T>::Complex;
    const Grid& g = w.grid;
    const int N = w.num_nodes;
    const bool single = std::is_same_v<T, float>;
    const size_t points = size_t(g.shape[0]) * g.shape[1] * g.shape[2];
    const int half = (g.shape[0] / 2 + 1) * g.shape[1] * g.shape[2];
    const T* theta = mesh_theta<T>(w, N, order, stream);
    auto base = w.buffer<int>("base", size_t(N) * 3);
    auto real = w.buffer<T>(single ? "real32" : "real", points);
    auto spectrum = w.buffer<C>(single ? "spectrum32" : "spectrum", half);
    auto spectra = w.buffer<C>(single ? "spectra32" : "spectra", size_t(S) * half);
    auto reals = w.buffer<T>(single ? "reals32" : "reals", size_t(S) * points);
    auto factor = w.buffer<double>("influence", size_t(S) * half);
    auto terms = w.buffer<double>("terms", N);
    auto total = w.buffer<double>("slab_total", 1);
    check(cudaMemsetAsync(reals, 0, size_t(S) * points * sizeof(T), stream), "clear meshes");
    const size_t work = size_t(N) * order * order;
    spread_features<T><<<(work + 127) / 128, 128, 0, stream>>>(work, g, wf, base, theta, reals, points);
    const cufftHandle forward_many = single ? w.forward_many32 : w.forward_many, inverse = single ? w.inverse32 : w.inverse;
    fft_check(cufftSetStream(forward_many, stream), "set batched forward FFT stream");
    fft_check(Fft<T>::forward(forward_many, reals, spectra), "batched forward FFT");
    narrow<C><<<(half + 127) / 128, 128, 0, stream>>>(half, S, factor, spectra, spectrum);
    fft_check(cufftSetStream(inverse, stream), "set inverse FFT stream");
    fft_check(Fft<T>::inverse(inverse, spectrum, real), "inverse FFT");
    if (g.slab) {
        slab_terms_features<<<(N + 127) / 128, 128, 0, stream>>>(N, g, w.positions, wf, terms);
        w.sum(terms, total, N, stream);
    }
    gather_density<T><<<(size_t(N) * 32 + 127) / 128, 128, 0, stream>>>(N, g, real, base, theta, w.positions, wf,
                                                                         total, out);
    check(cudaGetLastError(), "launch transposed feature kernels");
}

void FixedPointCudaMesh::apply(const double* rho, double* features, CUstream_st* stream_, bool single)
{
    std::lock_guard<std::mutex> lock(workspace->mutex);
    auto& w = *workspace;
    require(w.grid_valid && w.weights_valid, "set_geometry must be called first");
    const cudaStream_t stream = stream_;
    w.begin(stream);
    if (!w.num_nodes) return;
    if (single)
        mesh_apply<float>(w, S, order, rho, features, stream);
    else
        mesh_apply<double>(w, S, order, rho, features, stream);
}

void FixedPointCudaMesh::apply_transpose(const double* wf, double* out, CUstream_st* stream_, bool single)
{
    std::lock_guard<std::mutex> lock(workspace->mutex);
    auto& w = *workspace;
    require(w.grid_valid && w.weights_valid, "set_geometry must be called first");
    const cudaStream_t stream = stream_;
    w.begin(stream);
    if (!w.num_nodes) return;
    if (single)
        mesh_apply_transpose<float>(w, S, order, wf, out, stream);
    else
        mesh_apply_transpose<double>(w, S, order, wf, out, stream);
}

void FixedPointCudaMesh::position_vjp(const double* rho, const double* wf, double* gradient, bool accumulate,
                                      CUstream_st* stream_)
{
    std::lock_guard<std::mutex> lock(workspace->mutex);
    auto& w = *workspace;
    require(w.grid_valid && w.weights_valid, "set_geometry must be called first");
    const cudaStream_t stream = stream_;
    w.begin(stream);
    const Grid& g = w.grid;
    const int N = w.num_nodes;
    if (!N) return;
    const size_t points = size_t(g.shape[0]) * g.shape[1] * g.shape[2];
    const int half = (g.shape[0] / 2 + 1) * g.shape[1] * g.shape[2];
    auto theta = w.buffer<double>("theta", size_t(N) * 9 * order);
    auto base = w.buffer<int>("base", size_t(N) * 3);
    auto real = w.buffer<double>("real", points);
    auto spectrum = w.buffer<cufftDoubleComplex>("spectrum", half);
    auto spectra = w.buffer<cufftDoubleComplex>("spectra", size_t(S) * half);
    auto reals = w.buffer<double>("reals", size_t(S) * points);
    auto phi = w.buffer<double>("phi", size_t(S) * points);
    auto factor = w.buffer<double>("influence", size_t(S) * half);
    auto terms = w.buffer<double>("terms", N);
    auto pz = w.buffer<double>("pz", 1);
    auto total = w.buffer<double>("slab_total", 1);
    const size_t work = size_t(N) * order * order;
    // phi_s = Conv_s spread_d(rho)
    check(cudaMemsetAsync(real, 0, points * sizeof(double), stream), "clear mesh");
    spread_density<<<(work + 127) / 128, 128, 0, stream>>>(work, g, rho, base, theta, real);
    fft_check(cufftSetStream(w.forward, stream), "set D2Z stream");
    fft_check(cufftExecD2Z(w.forward, real, spectrum), "forward FFT");
    widen<<<(half + 127) / 128, 128, 0, stream>>>(half, S, factor, spectrum, spectra);
    fft_check(cufftSetStream(w.inverse_many, stream), "set batched Z2D stream");
    fft_check(cufftExecZ2D(w.inverse_many, spectra, phi), "batched inverse FFT");
    // psi = sum_s Conv_s spread_s(w)
    check(cudaMemsetAsync(reals, 0, size_t(S) * points * sizeof(double), stream), "clear meshes");
    spread_features<<<(work + 127) / 128, 128, 0, stream>>>(work, g, wf, base, theta, reals, points);
    fft_check(cufftSetStream(w.forward_many, stream), "set batched D2Z stream");
    fft_check(cufftExecD2Z(w.forward_many, reals, spectra), "batched forward FFT");
    narrow<<<(half + 127) / 128, 128, 0, stream>>>(half, S, factor, spectra, spectrum);
    fft_check(cufftSetStream(w.inverse, stream), "set Z2D stream");
    fft_check(cufftExecZ2D(w.inverse, spectrum, real), "inverse FFT");
    if (g.slab) {
        slab_terms_density<<<(N + 127) / 128, 128, 0, stream>>>(N, w.positions, rho, terms);
        w.sum(terms, pz, N, stream);
        auto terms2 = w.buffer<double>("terms2", N);
        slab_terms_features<<<(N + 127) / 128, 128, 0, stream>>>(N, g, w.positions, wf, terms2);
        w.sum(terms2, total, N, stream);
    }
    gather_forces<<<(size_t(N) * 32 + 127) / 128, 128, 0, stream>>>(N, g, real, phi, points, base, theta, w.positions,
                                                                     rho, wf, pz, total, gradient, accumulate);
    check(cudaGetLastError(), "launch position-derivative kernels");
}

namespace {
template <class T> void upload(T* device, std::span<const T> host, cudaStream_t stream, const char* what)
{
    if (!host.empty()) check(cudaMemcpyAsync(device, host.data(), host.size_bytes(), cudaMemcpyHostToDevice, stream), what);
}
void validate_host(std::span<const double> positions, size_t per_atom, std::span<const double> values,
                   const char* name)
{
    require(positions.size() % 3 == 0, "positions must be [N][3]");
    require(values.size() == positions.size() / 3 * per_atom, std::string(name) + " has the wrong size");
    for (double x : positions) require(fp_is_finite(x), "positions must be finite");
    for (double x : values) require(fp_is_finite(x), std::string(name) + " must be finite");
}
} // namespace

std::vector<double> FixedPointCudaMesh::apply_host(std::span<const double> xyz, std::span<const double> rho,
                                                   const std::array<double, 9>& cell, const std::array<bool, 3>& pbc)
{
    validate_host(xyz, 4, rho, "rho");
    const int N = int(xyz.size() / 3);
    auto stream = workspace->diagnostic_stream;
    double *positions, *density, *out;
    {
        std::lock_guard<std::mutex> lock(workspace->mutex);
        workspace->begin(stream);
        positions = workspace->buffer<double>("host_positions", xyz.size());
        density = workspace->buffer<double>("host_rho", rho.size());
        out = workspace->buffer<double>("host_out", size_t(N) * 4 * S);
        upload(positions, xyz, stream, "upload positions");
        upload(density, rho, stream, "upload density");
    }
    set_geometry(positions, N, cell, pbc, ++workspace->host_version, stream);
    apply(density, out, stream);
    std::vector<double> result(size_t(N) * 4 * S);
    if (N) check(cudaMemcpyAsync(result.data(), out, result.size() * sizeof(double), cudaMemcpyDeviceToHost, stream),
                 "download features");
    check(cudaStreamSynchronize(stream), "finish features");
    return result;
}

std::vector<double> FixedPointCudaMesh::apply_transpose_host(std::span<const double> xyz, std::span<const double> wf,
                                                             const std::array<double, 9>& cell,
                                                             const std::array<bool, 3>& pbc)
{
    validate_host(xyz, 4 * S, wf, "w");
    const int N = int(xyz.size() / 3);
    auto stream = workspace->diagnostic_stream;
    double *positions, *weights, *out;
    {
        std::lock_guard<std::mutex> lock(workspace->mutex);
        workspace->begin(stream);
        positions = workspace->buffer<double>("host_positions", xyz.size());
        weights = workspace->buffer<double>("host_w", wf.size());
        out = workspace->buffer<double>("host_out", size_t(N) * 4 * S);
        upload(positions, xyz, stream, "upload positions");
        upload(weights, wf, stream, "upload feature weights");
    }
    set_geometry(positions, N, cell, pbc, ++workspace->host_version, stream);
    apply_transpose(weights, out, stream);
    std::vector<double> result(size_t(N) * 4);
    if (N) check(cudaMemcpyAsync(result.data(), out, result.size() * sizeof(double), cudaMemcpyDeviceToHost, stream),
                 "download density adjoint");
    check(cudaStreamSynchronize(stream), "finish transpose");
    return result;
}

std::vector<double> FixedPointCudaMesh::position_vjp_host(std::span<const double> xyz, std::span<const double> rho,
                                                          std::span<const double> wf, const std::array<double, 9>& cell,
                                                          const std::array<bool, 3>& pbc)
{
    validate_host(xyz, 4, rho, "rho");
    validate_host(xyz, 4 * S, wf, "w");
    const int N = int(xyz.size() / 3);
    auto stream = workspace->diagnostic_stream;
    double *positions, *density, *weights, *out;
    {
        std::lock_guard<std::mutex> lock(workspace->mutex);
        workspace->begin(stream);
        positions = workspace->buffer<double>("host_positions", xyz.size());
        density = workspace->buffer<double>("host_rho", rho.size());
        weights = workspace->buffer<double>("host_w", wf.size());
        out = workspace->buffer<double>("host_out", std::max<size_t>(size_t(N) * 4 * S, xyz.size()));
        upload(positions, xyz, stream, "upload positions");
        upload(density, rho, stream, "upload density");
        upload(weights, wf, stream, "upload feature weights");
    }
    set_geometry(positions, N, cell, pbc, ++workspace->host_version, stream);
    position_vjp(density, weights, out, false, stream);
    std::vector<double> result(xyz.size());
    if (N) check(cudaMemcpyAsync(result.data(), out, result.size() * sizeof(double), cudaMemcpyDeviceToHost, stream),
                 "download position gradient");
    check(cudaStreamSynchronize(stream), "finish position gradient");
    return result;
}

std::array<double, 3> FixedPointCudaMesh::time_host(std::span<const double> xyz, const std::array<double, 9>& cell,
                                                    const std::array<bool, 3>& pbc, int repeats)
{
    require(repeats >= 1, "repeats must be positive");
    const int N = int(xyz.size() / 3);
    std::vector<double> rho(size_t(N) * 4), wf(size_t(N) * 4 * S);
    for (size_t k = 0; k < rho.size(); ++k) rho[k] = std::sin(0.37 * double(k) + 0.1);
    for (size_t k = 0; k < wf.size(); ++k) wf[k] = std::cos(0.23 * double(k) + 0.2);
    validate_host(xyz, 4, rho, "rho");
    auto stream = workspace->diagnostic_stream;
    double *positions, *density, *weights, *features, *adjoint, *forces;
    {
        std::lock_guard<std::mutex> lock(workspace->mutex);
        workspace->begin(stream);
        positions = workspace->buffer<double>("time_positions", xyz.size());
        density = workspace->buffer<double>("time_rho", rho.size());
        weights = workspace->buffer<double>("time_w", wf.size());
        features = workspace->buffer<double>("time_features", wf.size());
        adjoint = workspace->buffer<double>("time_adjoint", rho.size());
        forces = workspace->buffer<double>("time_forces", xyz.size());
        upload(positions, xyz, stream, "upload positions");
        upload(density, std::span<const double>(rho), stream, "upload density");
        upload(weights, std::span<const double>(wf), stream, "upload feature weights");
    }
    set_geometry(positions, N, cell, pbc, ++workspace->host_version, stream);
    // Warm-up (allocations, plans).
    apply(density, features, stream);
    apply_transpose(weights, adjoint, stream);
    position_vjp(density, weights, forces, false, stream);
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "create event");
    check(cudaEventCreate(&stop), "create event");
    std::array<double, 3> ms{};
    for (int op = 0; op < 3; ++op) {
        check(cudaEventRecord(start, stream), "record event");
        for (int r = 0; r < repeats; ++r) {
            if (op == 0) apply(density, features, stream);
            if (op == 1) apply_transpose(weights, adjoint, stream);
            if (op == 2) position_vjp(density, weights, forces, false, stream);
        }
        check(cudaEventRecord(stop, stream), "record event");
        check(cudaEventSynchronize(stop), "finish timing");
        float elapsed = 0;
        check(cudaEventElapsedTime(&elapsed, start, stop), "read timing");
        ms[op] = double(elapsed) / repeats;
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms;
}
