#pragma once

// Projected conjugate gradient for the VQ charge/dipole response at constant total charge.
// Method follows LAMMPS: fix electrode/conp "algo cg" (ELECTRODE package; Ahrens-Iwers et al.,
// J. Chem. Phys. 157, 084801 (2022); projection after Gingrich, MSc thesis 2010) and the total-charge
// treatment and warm starts of fix qeq/reaxff (Aktulga et al., Parallel Computing 38, 245 (2012)).
// No LAMMPS code is copied. vq_projected_pcg adds a preconditioner (the GPU class uses the two-level balancing
// Neumann-Neumann preconditioner of mace-tools' vq_preconditioner.py); VQWarmHistory is Kolafa's always-stable
// predictor-corrector warm start (J. Kolafa, J. Comput. Chem. 25, 335 (2004); as mace-tools' "warm_kolafa").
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

#include <algorithm>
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

// Preconditioned projected CG: as vq_projected_cg, with a symmetric positive definite preconditioner M
// (precondition(r, z) writes z = M r; z must be zero on frozen coefficients). The search directions stay on the
// constraint surface through the M-orthogonal projection z = M r - M e (e.M r)/(e.M e) (M e computed once), and
// rho = (P r).z. Convergence is tested on |P r| exactly as in vq_projected_cg, so the tolerance means the same.
template <class Apply, class Precondition>
VQSolveResult vq_projected_pcg(Apply&& apply, Precondition&& precondition, const std::vector<double>& b,
                               const std::vector<double>& e, const std::vector<double>& keep, double t,
                               std::vector<double>& x, double tol, int max_iter, int refresh = 50)
{
    const size_t m = b.size();
    if (e.size() != m or keep.size() != m)
        throw std::invalid_argument("vq_projected_pcg: inconsistent vector sizes");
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
    std::vector<double> me(m, 0.0);
    double e_me = 0.0;
    if (n_e > 0) {
        precondition(e, me);
        e_me = dot(e, me);
        if (not (e_me > 0)) throw std::runtime_error("VQ solve: the preconditioner is not positive definite (e.M e <= 0)");
    }
    auto precondition_projected = [&](const std::vector<double>& r, std::vector<double>& z) {
        precondition(r, z);
        if (n_e > 0) {
            const double c = dot(e, z) / e_me;
            for (size_t k = 0; k < m; ++k) z[k] -= c * me[k];
        }
    };
    x.resize(m, 0.0);
    for (size_t k = 0; k < m; ++k) x[k] *= keep[k];
    if (n_e > 0) {
        const double c = (t - dot(e, x)) / n_e;
        for (size_t k = 0; k < m; ++k) x[k] += c * e[k];
    }
    std::vector<double> r(m), pr(m), z(m), d(m), q(m), pb(m);
    project(b, pb);
    const double pb_norm = std::sqrt(dot(pb, pb));
    const double scale = pb_norm > 0 ? pb_norm : 1.0;
    auto residual = [&]() {
        apply(x, q);
        for (size_t k = 0; k < m; ++k) r[k] = b[k] - q[k];
    };
    VQSolveResult result;
    residual();
    project(r, pr);
    double pr_norm = std::sqrt(dot(pr, pr));
    if (pr_norm > tol * scale) {
        precondition_projected(r, z);
        d = z;
        double rz = dot(pr, z);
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
            if (k % refresh == 0) residual();
            project(r, pr);
            pr_norm = std::sqrt(dot(pr, pr));
            if (pr_norm <= tol * scale) break;
            precondition_projected(r, z);
            const double rz_new = dot(pr, z);
            if (not (rz_new > 0))
                throw std::runtime_error("VQ solve: r.Mr <= 0; the preconditioner is not positive definite");
            const double beta = rz_new / rz;
            for (size_t i = 0; i < m; ++i) d[i] = z[i] + beta * d[i];
            rz = rz_new;
        }
        if (k > max_iter)
            throw std::runtime_error("VQ solve: no convergence in " + std::to_string(max_iter)
                                     + " iterations (relative residual " + std::to_string(pr_norm / scale) + ")");
        result.iterations = k;
    }
    result.relative_residual = pr_norm / scale;
    if (n_e > 0) result.mu = dot(e, r) / n_e;
    return result;
}

// Warm-start history for MD: the last solutions dp (most recent first) for one species list. guess() returns the
// previous solution (order < 0) or Kolafa's always-stable predictor (ASPC) of order k over the last k + 2
// solutions, x = sum_j B_j x_{n+1-j}, B_j = (-1)^(j+1) j C(2k+4, k+2-j) / C(2k+2, k+1) (k = 0: 2, -1;
// k = 1: 5/2, -2, 1/2), using the highest order the history supports (J. Kolafa, J. Comput. Chem. 25, 335 (2004);
// as mace-tools' warm_kolafa). No code is copied.
struct VQWarmHistory {
    std::vector<std::vector<double>> solutions;
    std::vector<int> types;
    std::vector<double> problem;  // signature of the solve inputs other than positions (mask, total charge, field)
    bool stale = false;           // solutions belong to an earlier problem: guess = latest, push restarts
    std::vector<double> geometry; // positions of the latest solution

    void clear()
    {
        solutions.clear();
        types.clear();
        problem.clear();
        stale = false;
        geometry.clear();
    }
    // A change of the mask, total charge or field moves the solution discontinuously: extrapolating across it is
    // worse than the previous solution. The latest solution stays as this solve's guess only (stale) and the history
    // restarts at the next push.
    void set_problem(std::vector<double> signature)
    {
        if (signature != problem and not solutions.empty()) stale = true;
        problem = std::move(signature);
    }
    // Starts a new history from one solution (e.g. a guess carried across a reordering of the atoms).
    void reset(const std::vector<double>& dp, const std::vector<int>& node_types)
    {
        solutions.assign(1, dp);
        types = node_types;
        problem.clear();
        stale = false;
    }
    // A repeat of the latest geometry (ASE re-evaluation, rejected optimiser step) replaces the latest solution
    // instead of adding a duplicate, which would degrade the extrapolation.
    void push(const std::vector<double>& dp, const std::vector<int>& node_types, int order,
              const std::vector<double>& positions)
    {
        if (not stale and node_types == types and not solutions.empty() and positions == geometry) {
            solutions.front() = dp;
            return;
        }
        geometry = positions;
        if (node_types != types or stale) {
            const auto signature = problem;
            clear();
            problem = signature;
        }
        types = node_types;
        solutions.insert(solutions.begin(), dp);
        const size_t depth = order < 0 ? 1 : size_t(order) + 2;
        if (solutions.size() > depth) solutions.resize(depth);
    }
    static std::vector<double> weights(int k)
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
    // false (and x untouched) if there is no history for these species.
    bool guess(const std::vector<int>& node_types, int order, size_t m, std::vector<double>& x) const
    {
        if (solutions.empty() or node_types != types or solutions.front().size() != m) return false;
        const int k = stale ? -1 : std::min(order, int(solutions.size()) - 2);
        if (k < 0) {
            x = solutions.front();
            return true;
        }
        const auto w = weights(k);
        x.assign(m, 0.0);
        for (size_t j = 0; j < w.size(); ++j)
            for (size_t i = 0; i < m; ++i) x[i] += w[j] * solutions[j][i];
        return true;
    }
};
