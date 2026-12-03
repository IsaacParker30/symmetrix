#pragma once

// Projected conjugate gradient for the VQ charge/dipole response at constant total charge.
// Method follows LAMMPS: fix electrode/conp "algo cg" (ELECTRODE package; Ahrens-Iwers et al.,
// J. Chem. Phys. 157, 084801 (2022); projection after Gingrich, MSc thesis 2010) and the total-charge
// treatment and warm starts of fix qeq/reaxff (Aktulga et al., Parallel Computing 38, 245 (2012)).
// No LAMMPS code is copied.
//
// Solves  A x = b - mu e  subject to  e.x = t,  with A symmetric positive definite on {v : e.v = 0}.
// Here A = K (J + F) K on the free density coefficients (K: 1 free, 0 frozen), e = 1 on the free
// monopoles, t = total charge minus the frozen/starting charge. All vectors are zero on frozen
// coefficients. The projection P r = r - e (e.r)/n_e keeps every search direction on the constraint
// surface; at the solution r = b - A x = mu e, so mu = e.r / n_e. Without free monopoles (n_e = 0)
// there is no constraint (P = identity) and mu is NaN.
//
// rz uses z.z, not r.z: equal in exact arithmetic, but r carries a large mu*e part, and r.z then has
// rounding ~ eps*|mu e||z| that stalls the iteration near |z| ~ 1e-7 (found in the numpy prototype).

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

struct VQSolveResult {
    int iterations = 0;
    double mu = std::numeric_limits<double>::quiet_NaN();
    double relative_residual = 0.0;  // |P r| / |P b| (absolute |P r| if P b = 0)
};

// x: on input the starting guess (any vector; it is masked and projected here), on output the solution.
// keep: 1 on free coefficients, 0 on frozen ones. apply(v, out) must write out = A v for masked v.
template <class Apply>
VQSolveResult vq_projected_cg(Apply&& apply, const std::vector<double>& b, const std::vector<double>& e,
                              const std::vector<double>& keep, double t, std::vector<double>& x,
                              double tol, int max_iter, int refresh = 50)
{
    const size_t m = b.size();
    if (e.size() != m or keep.size() != m)
        throw std::invalid_argument("vq_projected_cg: inconsistent vector sizes");
    auto dot = [m](const std::vector<double>& u, const std::vector<double>& v) {
        double s = 0.0;
        for (size_t k = 0; k < m; ++k) s += u[k] * v[k];
        return s;
    };
    const double n_e = dot(e, e);
    auto project = [&](const std::vector<double>& r, std::vector<double>& z) {
        const double c = n_e > 0 ? dot(e, r) / n_e : 0.0;
        for (size_t k = 0; k < m; ++k) z[k] = r[k] - c * e[k];
    };
    x.resize(m, 0.0);
    for (size_t k = 0; k < m; ++k) x[k] *= keep[k];
    if (n_e > 0) {
        const double c = (t - dot(e, x)) / n_e;
        for (size_t k = 0; k < m; ++k) x[k] += c * e[k];
    }
    std::vector<double> r(m), z(m), d(m), q(m), pb(m);
    project(b, pb);
    const double pb_norm = std::sqrt(dot(pb, pb));
    const double scale = pb_norm > 0 ? pb_norm : 1.0;
    auto residual = [&]() {
        apply(x, q);
        for (size_t k = 0; k < m; ++k) r[k] = b[k] - q[k];
    };
    VQSolveResult result;
    residual();
    project(r, z);
    double z_norm = std::sqrt(dot(z, z));
    if (z_norm > tol * scale) {
        d = z;
        double rz = z_norm * z_norm;
        int k = 1;
        for (; k <= max_iter; ++k) {
            apply(d, q);
            const double dq = dot(d, q);
            if (not (dq > 0))
                throw std::runtime_error("VQ solve: d.Ad = " + std::to_string(dq) + " <= 0 at iteration "
                                         + std::to_string(k) + "; the operator is not positive definite");
            const double alpha = rz / dq;
            for (size_t i = 0; i < m; ++i) {
                x[i] += alpha * d[i];
                r[i] -= alpha * q[i];
            }
            if (k % refresh == 0) residual();  // true residual against drift
            project(r, z);
            const double rz_new = dot(z, z);
            z_norm = std::sqrt(rz_new);
            if (z_norm <= tol * scale) break;
            const double beta = rz_new / rz;
            for (size_t i = 0; i < m; ++i) d[i] = z[i] + beta * d[i];
            rz = rz_new;
        }
        if (k > max_iter)
            throw std::runtime_error("VQ solve: no convergence in " + std::to_string(max_iter)
                                     + " iterations (relative residual " + std::to_string(z_norm / scale) + ")");
        result.iterations = k;
    }
    result.relative_residual = z_norm / scale;
    if (n_e > 0) result.mu = dot(e, r) / n_e;
    return result;
}
