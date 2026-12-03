#pragma once

// CPU backbone shared by the LSC (mace_lsc.cpp) and VariationalQuadratic (mace_vq.cpp) evaluators: JSON readers,
// the two MACE interaction layers (forward and reverse), energy readouts, and the direct (real-space and
// reciprocal) electrostatic sums. Moved here from mace_lsc.cpp without logic changes.
//
// Everything is in an anonymous namespace, deliberately: each evaluator translation unit gets its own copy with
// internal linkage, exactly as when this code lived in mace_lsc.cpp. Inlining and code generation therefore stay
// the same (the build uses -ffast-math, and LSC results are required to stay bit-identical). No type defined
// here is shared between translation units, so there is no one-definition-rule issue.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "mace_lsc_electrostatics.hpp"
#include "mace_polar.hpp"  // no include guard: include it only through this header
#include "nlohmann/json.hpp"
#include "sphericart.hpp"

namespace {
using json = nlohmann::json;
using Matrix = std::vector<std::vector<double>>;
constexpr int C = 128;
const std::vector<int> hidden = {C, C};
const std::vector<int> target = {C, C, C, C};

[[noreturn]] void fail(const std::string& path, const std::string& message)
{
    throw std::invalid_argument("MACELSC: " + path + ": " + message);
}

void require(bool condition, const std::string& path, const std::string& message)
{
    if (not condition) fail(path, message);
}

const json& field(const json& j, const std::string& key, const std::string& path = "")
{
    const auto name = path.empty() ? key : path + "." + key;
    require(j.is_object() and j.contains(key), name, "missing required field");
    return j.at(key);
}

int length(const json& j, const std::string& path)
{
    require(j.is_array() and j.size() <= std::numeric_limits<int>::max(), path, "expected an array");
    return static_cast<int>(j.size());
}

int integer(const json& j, const std::string& path, int minimum = 0,
            int maximum = std::numeric_limits<int>::max())
{
    require(j.is_number_integer(), path, "expected an integer");
    if (j.is_number_unsigned()) {
        const auto value = j.get<std::uint64_t>();
        require(value <= static_cast<std::uint64_t>(maximum), path, "integer is out of range");
        require(value >= static_cast<std::uint64_t>(minimum), path, "integer is out of range");
        return static_cast<int>(value);
    }
    const auto value = j.get<std::int64_t>();
    require(value >= minimum and value <= maximum, path, "integer is out of range");
    return static_cast<int>(value);
}

bool finite_value(double value)
{
    // The project enables -ffast-math. Inspect bits so validation cannot be
    // optimized away by its assumption that all floating-point inputs are finite.
    const auto bits = std::bit_cast<std::uint64_t>(value);
    return (bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}

double number(const json& j, const std::string& path, bool positive = false)
{
    require(j.is_number(), path, "expected a finite number");
    const double value = j.get<double>();
    require(finite_value(value), path, "expected a finite number");
    require(not positive or value > 0, path, "expected a positive number");
    return value;
}

std::string text(const json& j, const std::string& path)
{
    require(j.is_string(), path, "expected a string");
    return j.get<std::string>();
}

void expect(const json& j, const std::string& path, const std::string& expected)
{
    require(text(j, path) == expected, path, "expected " + expected);
}

bool boolean(const json& j, const std::string& path)
{
    require(j.is_boolean(), path, "expected a boolean");
    return j.get<bool>();
}

std::vector<int> integers(const json& j, const std::string& path, int size)
{
    require(length(j, path) == size, path, "incorrect array length");
    std::vector<int> out;
    for (int i = 0; i < size; ++i) out.push_back(integer(j[i], path + "[" + std::to_string(i) + "]"));
    return out;
}

std::vector<double> numbers(const json& j, const std::string& path, int size)
{
    require(length(j, path) == size, path, "incorrect array length");
    std::vector<double> out;
    out.reserve(size);
    for (int i = 0; i < size; ++i) out.push_back(number(j[i], path + "[" + std::to_string(i) + "]"));
    return out;
}

Matrix matrix(const json& j, const std::string& path, int rows, int columns)
{
    require(length(j, path) == rows, path, "incorrect number of rows");
    Matrix out;
    for (int i = 0; i < rows; ++i) out.push_back(numbers(j[i], path + "[" + std::to_string(i) + "]", columns));
    return out;
}

std::vector<int> offsets(const std::vector<int>& mul)
{
    std::vector<int> out = {0};
    for (int l = 0; l < mul.size(); ++l) out.push_back(out.back() + (2 * l + 1) * mul[l]);
    return out;
}

MACEPolar::Linear linear(const json& j, const std::string& path,
                         const std::vector<int>& in, const std::vector<int>& out)
{
    MACEPolar::Linear result;
    result.in = integers(field(j, "in", path), path + ".in", in.size());
    result.out = integers(field(j, "out", path), path + ".out", out.size());
    require(result.in == in and result.out == out, path, "incompatible linear-map dimensions");
    result.off_in = offsets(in);
    result.off_out = offsets(out);
    const auto& weights = field(j, "weights", path);
    require(length(weights, path + ".weights") == out.size(), path + ".weights", "incorrect l blocks");
    for (int l = 0; l < out.size(); ++l) {
        result.weights.push_back(numbers(weights[l], path + ".weights[" + std::to_string(l) + "]", in[l] * out[l]));
        result.weights_trans.push_back(std::vector<double>(in[l] * out[l]));
        for (int a = 0; a < in[l]; ++a)
            for (int b = 0; b < out[l]; ++b)
                result.weights_trans[l][b * in[l] + a] = result.weights[l][a * out[l] + b];
    }
    result.bias = numbers(field(j, "bias", path), path + ".bias", out[0]);
    return result;
}

struct Convolution {
    std::vector<int> in, out;
    int num_weights;
    std::vector<std::array<int, 4>> spec;
    std::vector<double> coefficients;
};

Convolution convolution(const json& j, const std::string& path,
                        const std::vector<int>& in, const std::vector<int>& out, int weights)
{
    require(integer(field(j, "num_channels", path), path + ".num_channels") == C, path, "expected 128 channels");
    Convolution result;
    result.in = integers(field(j, "in", path), path + ".in", in.size());
    result.out = integers(field(j, "out", path), path + ".out", out.size());
    result.num_weights = integer(field(j, "num_weights", path), path + ".num_weights");
    require(result.in == in and result.out == out and result.num_weights == weights, path, "incompatible convolution dimensions");
    const auto& spec = field(j, "spec", path);
    const int count = length(spec, path + ".spec");
    require(count > 0, path + ".spec", "expected convolution terms");
    for (int i = 0; i < count; ++i) {
        const auto name = path + ".spec[" + std::to_string(i) + "]";
        const auto term = integers(spec[i], name, 4);
        require(term[0] <= offsets(out).back() - C and term[1] <= offsets(in).back() - C
                and term[2] < 16 and term[3] <= weights - C
                and term[0] % C == 0 and term[1] % C == 0 and term[3] % C == 0,
                name, "invalid channelwise convolution indices");
        result.spec.push_back({term[0], term[1], term[2], term[3]});
    }
    result.coefficients = numbers(field(j, "coefficients", path), path + ".coefficients", count);
    return result;
}

struct Radial {
    int functions, knots, outputs;
    Matrix weights;
    std::unique_ptr<CubicSplineSet<double>> splines;
    std::unique_ptr<CubicSplineSet<double>> projected_splines;
};

Radial radial(const json& values, const json& derivatives, const json& projection,
              const std::string& path, int knots, int outputs, double r_min, double r_cut)
{
    const int functions = length(values, path + ".values");
    require(functions > 0, path + ".values", "expected radial functions");
    auto v = matrix(values, path + ".values", functions, knots);
    auto d = matrix(derivatives, path + ".derivs", functions, knots);
    auto w = matrix(projection, path + ".weights", functions, outputs);
    return {functions, knots, outputs, std::move(w),
            std::make_unique<CubicSplineSet<double>>(r_min, r_cut, std::move(v), std::move(d)), nullptr};
}

struct Product {
    std::vector<std::array<int, 3>> basis_spec, output_spec;
    std::vector<double> coefficients, weights;
};

Product product(const json& file, int layer, int elements)
{
    const auto B = "B" + std::to_string(layer), M = "M" + std::to_string(layer);
    const auto& spec = field(file, B + "_spec");
    Product result;
    std::set<int> defined;
    for (int i = 0; i < 16; ++i) defined.insert(i);
    const int count = length(spec, B + "_spec");
    for (int i = 0; i < count; ++i) {
        const auto name = B + "_spec[" + std::to_string(i) + "]";
        const auto term = integers(spec[i], name, 3);
        require(term[0] >= 16 and term[0] - 16 < count and term[1] < term[0] and term[2] < term[0]
                and defined.contains(term[1]) and defined.contains(term[2]), name, "invalid product dependency indices");
        result.basis_spec.push_back({term[0], term[1], term[2]});
        defined.insert(term[0]);
    }
    result.coefficients = numbers(field(file, B + "_coefficients"), B + "_coefficients", count);
    const auto& outputs = field(file, M + "_spec");
    const int terms = length(outputs, M + "_spec");
    require(terms > 0, M + "_spec", "expected product outputs");
    for (int i = 0; i < terms; ++i) {
        const auto name = M + "_spec[" + std::to_string(i) + "]";
        const auto term = integers(outputs[i], name, 3);
        require((term[0] == 0 and term[2] == 1) or (term[0] == 1 and term[2] == 3), name, "incompatible scalar/vector product output");
        for (int m = 0; m < term[2]; ++m)
            require(term[1] <= std::numeric_limits<int>::max() - m and defined.contains(term[1] + m), name, "undefined product basis value");
        result.output_spec.push_back({term[0], term[1], term[2]});
    }
    const auto& weights = field(file, M + "_weights");
    require(length(weights, M + "_weights") == elements, M + "_weights", "incorrect species count");
    for (int e = 0; e < elements; ++e)
        for (const auto& row : matrix(weights[e], M + "_weights[" + std::to_string(e) + "]", terms, C))
            result.weights.insert(result.weights.end(), row.begin(), row.end());
    return result;
}

// Energy readout of one layer from the scalar channels of its features: either
// MACE's LinearReadoutBlock, or (last layer) its NonLinearReadoutBlock
// E = linear_2(act * silu(linear_1(h))). The reverse recomputes the small
// hidden layer from the features instead of keeping forward state.
struct EnergyReadout {
    bool nonlinear = false;
    MACEPolar::Linear linear, linear_2;
    double act = 0.0;

    void forward(int n, const double* x, int ldx, double* out) const
    {
        if (not nonlinear) {
            linear.forward(n, x, ldx, out, 1, false);
            return;
        }
        const int h = linear.out[0];
        std::vector<double> a(long(n) * h);
        linear.forward(n, x, ldx, a.data(), h, false);
        for (auto& v : a) v = act * v / (1.0 + std::exp(-v));
        linear_2.forward(n, a.data(), h, out, 1, false);
    }

    // Accumulates d(sum_i out_adj[i] * E_i)/dx into x_adj.
    void reverse(int n, const double* x, int ldx, const double* out_adj, double* x_adj, int ldx_adj) const
    {
        if (not nonlinear) {
            linear.reverse(n, out_adj, 1, x_adj, ldx_adj);
            return;
        }
        const int h = linear.out[0];
        std::vector<double> z(long(n) * h), g(long(n) * h, 0.0);
        linear.forward(n, x, ldx, z.data(), h, false);
        linear_2.reverse(n, out_adj, 1, g.data(), h);
        for (long k = 0; k < long(n) * h; ++k) {
            const double s = 1.0 / (1.0 + std::exp(-z[k]));
            g[k] *= act * s * (1.0 + z[k] * (1.0 - s));
        }
        linear.reverse(n, g.data(), h, x_adj, ldx_adj);
    }
};

EnergyReadout energy_readout(const json& file, const json& info, int t)
{
    const auto suffix = "_" + std::to_string(t);
    const auto layer_path = "architecture.layers[" + std::to_string(t) + "]";
    const auto name = "readout" + suffix;
    const auto type = text(field(info, "energy_readout", layer_path), layer_path + ".energy_readout");
    EnergyReadout result;
    if (type == "LinearReadoutBlock") {
        result.linear = linear(field(file, name), name, {C}, {1});
        return result;
    }
    require(t == 1 and type == "NonLinearReadoutBlock", layer_path + ".energy_readout",
            "expected LinearReadoutBlock (or NonLinearReadoutBlock for the last layer)");
    const auto& j = field(file, name);
    const auto& first = field(j, "linear_1", name);
    const auto& widths = field(first, "out", name + ".linear_1");
    require(length(widths, name + ".linear_1.out") == 1, name + ".linear_1.out", "expected scalar hidden channels");
    const int h = integer(widths[0], name + ".linear_1.out[0]", 1);
    result.nonlinear = true;
    result.linear = linear(first, name + ".linear_1", {C}, {h});
    result.linear_2 = linear(field(j, "linear_2", name), name + ".linear_2", {h}, {1});
    result.act = number(field(j, "act", name), name + ".act", true);
    return result;
}

struct Layer {
    MACEPolar::Linear up, output, product_linear;
    EnergyReadout readout;
    std::vector<MACEPolar::Linear> skip;
    Convolution conv;
    Radial radial;
    Product product;
    std::vector<double> up_features;
};

// Polar's CPU evaluator folds the radial projection into spline tables. Prepare
// that representation lazily, once, retaining the compact export for later GPU work.
void prepare_radial(Radial& radial, double r_min, double r_cut)
{
    if (radial.projected_splines) return;
    Matrix hidden(radial.functions, std::vector<double>(radial.knots));
    Matrix hidden_derivs = hidden;
    std::vector<double> values(radial.functions), derivs(radial.functions);
    const double h = (r_cut - r_min) / (radial.knots - 1);
    for (int k = 0; k < radial.knots; ++k) {
        const double r = k == radial.knots - 1 ? r_cut : r_min + k * h;
        radial.splines->evaluate_derivs(r, values, derivs);
        for (int f = 0; f < radial.functions; ++f) {
            hidden[f][k] = values[f];
            hidden_derivs[f][k] = derivs[f];
        }
    }
    Matrix projected(radial.outputs, std::vector<double>(radial.knots, 0.0));
    Matrix projected_derivs = projected;
    #pragma omp parallel for
    for (int o = 0; o < radial.outputs; ++o)
        for (int f = 0; f < radial.functions; ++f)
            for (int k = 0; k < radial.knots; ++k) {
                projected[o][k] += radial.weights[f][o] * hidden[f][k];
                projected_derivs[o][k] += radial.weights[f][o] * hidden_derivs[f][k];
            }
    radial.projected_splines = std::make_unique<CubicSplineSet<double>>(
        r_min, r_cut, std::move(projected), std::move(projected_derivs));
}

void compute_layer(Layer& layer, std::span<const int> node_types,
                   std::span<const int> senders, const std::vector<int>& starts,
                   const std::vector<int>& edges, const std::vector<double>& radii,
                   const std::vector<double>& Y, const std::vector<double>& input,
                   std::vector<double>& A, std::vector<double>& M, std::vector<double>& H, int input_nodes=-1)
{
    const int n = node_types.size();
    const int input_width = layer.up.off_in.back();
    const int up_width = layer.up.off_out.back();
    const int message_width = layer.output.off_in.back();
    if(input_nodes<0)input_nodes=n;
    layer.up_features.resize(long(input_nodes) * up_width);
    auto& up = layer.up_features;
    layer.up.forward(input_nodes, input.data(), input_width, up.data(), up_width, false);
    std::vector<double> message(long(n) * message_width, 0.0);
    // Group by receiver so each thread owns a message row; preserve the input
    // order within each row and avoid races/atomic additions on shared atoms.
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n; ++i) {
        std::vector<double> R(layer.radial.outputs);
        auto out = message.data() + long(i) * message_width;
        for (int position = starts[i]; position < starts[i + 1]; ++position) {
            const int edge = edges[position];
            layer.radial.projected_splines->evaluate(radii[edge], R);
            const auto x = up.data() + long(senders[edge]) * up_width;
            for (int t = 0; t < layer.conv.spec.size(); ++t) {
                const auto [q, a, b, w] = layer.conv.spec[t];
                const double coefficient = layer.conv.coefficients[t] * Y[long(edge) * 16 + b];
                for (int u = 0; u < C; ++u) out[q + u] += coefficient * x[a + u] * R[w + u];
            }
        }
    }
    A.resize(long(n) * 16 * C);
    // The export already folds division by avg_num_neighbors into this map.
    layer.output.forward(n, message.data(), message_width, A.data(), 16 * C, false);

    int basis_size = 16;
    for (const auto& term : layer.product.basis_spec) basis_size = std::max(basis_size, term[0] + 1);
    M.assign(long(n) * 4 * C, 0.0);
    #pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        std::vector<double> B(long(basis_size) * C, 0.0);
        std::copy_n(A.data() + long(i) * 16 * C, 16 * C, B.data());
        for (int t = 0; t < layer.product.basis_spec.size(); ++t) {
            const auto [q, a, b] = layer.product.basis_spec[t];
            for (int u = 0; u < C; ++u)
                B[q * C + u] += layer.product.coefficients[t] * B[a * C + u] * B[b * C + u];
        }
        auto out = M.data() + long(i) * 4 * C;
        for (int t = 0; t < layer.product.output_spec.size(); ++t) {
            const auto [q, a, count] = layer.product.output_spec[t];
            const auto weights = layer.product.weights.data()
                                 + (long(node_types[i]) * layer.product.output_spec.size() + t) * C;
            for (int m = 0; m < count; ++m)
                for (int u = 0; u < C; ++u) out[(q + m) * C + u] += weights[u] * B[(a + m) * C + u];
        }
    }
    H.resize(long(n) * 4 * C);
    layer.product_linear.forward(n, M.data(), 4 * C, H.data(), 4 * C, false);
    // Batch each species through Polar's linear operator, which is vectorized
    // across atoms. The residual maps remain element-dependent in LSC.
    for (int type = 0; type < layer.skip.size(); ++type) {
        std::vector<int> rows;
        std::vector<double> gathered;
        for (int i = 0; i < n; ++i)
            if (node_types[i] == type) {
                rows.push_back(i);
                const auto first = input.data() + long(i) * input_width;
                gathered.insert(gathered.end(), first, first + input_width);
            }
        if (rows.empty()) continue;
        std::vector<double> residual(long(rows.size()) * 4 * C);
        layer.skip[type].forward(rows.size(), gathered.data(), input_width, residual.data(), 4 * C, false);
        for (int r = 0; r < rows.size(); ++r)
            for (int u = 0; u < 4 * C; ++u) H[long(rows[r]) * 4 * C + u] += residual[long(r) * 4 * C + u];
    }
}

void reverse_edge_geometry(int e, double radial_adj, const std::array<double, 16>& angular_adj,
                            const std::vector<double>& radii, const std::vector<double>& Y_grad,
                            std::span<const double> vectors, std::vector<double>& edge_adj)
{
    for (int d = 0; d < 3; ++d) {
        double gradient = radial_adj * vectors[3*e+d] / radii[e];
        for (int m = 0; m < 16; ++m) gradient += angular_adj[m] * Y_grad[(long(e)*3+d)*16+m];
        edge_adj[3*e+d] += gradient;
    }
}

void reverse_layer(Layer& layer, std::span<const int> node_types,
                    std::span<const int> receivers, const std::vector<int>& outgoing_starts,
                    const std::vector<int>& outgoing_edges, const std::vector<double>& radii,
                    const std::vector<double>& Y, const std::vector<double>& Y_grad,
                    std::span<const double> vectors, const std::vector<double>& A,
                    const std::vector<double>& H_adj, std::vector<double>& input_adj,
                    std::vector<double>& edge_adj, int input_nodes=-1)
{
    const int n = node_types.size(), input_width = layer.up.off_in.back();
    const int up_width = layer.up.off_out.back(), message_width = layer.output.off_in.back();
    const int all = input_nodes<0?n:input_nodes;
    std::vector<double> M_adj(long(n)*4*C, 0.0), A_adj(long(n)*16*C, 0.0);
    layer.product_linear.reverse(n, H_adj.data(), 4*C, M_adj.data(), 4*C);
    for (int type = 0; type < layer.skip.size(); ++type) {
        std::vector<int> rows;
        std::vector<double> gathered;
        for (int i = 0; i < n; ++i)
            if (node_types[i] == type) {
                rows.push_back(i);
                const auto begin = H_adj.data() + long(i)*4*C;
                gathered.insert(gathered.end(), begin, begin+4*C);
            }
        if (rows.empty()) continue;
        std::vector<double> residual(long(rows.size())*input_width, 0.0);
        layer.skip[type].reverse(rows.size(), gathered.data(), 4*C, residual.data(), input_width);
        for (int r = 0; r < rows.size(); ++r)
            for (int u = 0; u < input_width; ++u) input_adj[long(rows[r])*input_width+u] += residual[long(r)*input_width+u];
    }
    int basis_size = 16;
    for (const auto& term : layer.product.basis_spec) basis_size = std::max(basis_size, term[0]+1);
    #pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        // Reconstruct one atom's recursive basis from saved A. This follows
        // Polar's reverse recursion without retaining a large all-atom B cache.
        std::vector<double> B(long(basis_size)*C, 0.0), B_adj(B.size(), 0.0);
        std::copy_n(A.data()+long(i)*16*C, 16*C, B.data());
        for (int t = 0; t < layer.product.basis_spec.size(); ++t) {
            const auto [q, a, b] = layer.product.basis_spec[t];
            for (int u = 0; u < C; ++u) B[q*C+u] += layer.product.coefficients[t] * B[a*C+u] * B[b*C+u];
        }
        const auto g = M_adj.data()+long(i)*4*C;
        for (int t = 0; t < layer.product.output_spec.size(); ++t) {
            const auto [q, a, count] = layer.product.output_spec[t];
            const auto weights = layer.product.weights.data() + (long(node_types[i])*layer.product.output_spec.size()+t)*C;
            for (int m = 0; m < count; ++m)
                for (int u = 0; u < C; ++u) B_adj[(a+m)*C+u] += weights[u] * g[(q+m)*C+u];
        }
        for (int t = int(layer.product.basis_spec.size())-1; t >= 0; --t) {
            const auto [q, a, b] = layer.product.basis_spec[t];
            for (int u = 0; u < C; ++u) {
                const double g = layer.product.coefficients[t] * B_adj[q*C+u];
                B_adj[a*C+u] += g * B[b*C+u];
                B_adj[b*C+u] += g * B[a*C+u];
            }
        }
        std::copy_n(B_adj.data(), 16*C, A_adj.data()+long(i)*16*C);
    }
    std::vector<double> message_adj(long(n)*message_width, 0.0), up_adj(long(all)*up_width, 0.0);
    layer.output.reverse(n, A_adj.data(), 16*C, message_adj.data(), message_width);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < all; ++i) {
        std::vector<double> R(layer.radial.outputs), dR(layer.radial.outputs);
        const auto x = layer.up_features.data()+long(i)*up_width;
        auto adj = up_adj.data()+long(i)*up_width;
        for (int p = outgoing_starts[i]; p < outgoing_starts[i+1]; ++p) {
            const int e = outgoing_edges[p];
            const auto message = message_adj.data()+long(receivers[e])*message_width;
            layer.radial.projected_splines->evaluate_derivs(radii[e], R, dR);
            double radial_adj = 0;
            std::array<double, 16> angular_adj = {};
            for (int t = 0; t < layer.conv.spec.size(); ++t) {
                const auto [q, a, b, w] = layer.conv.spec[t];
                const double coefficient = layer.conv.coefficients[t];
                double dY = 0, dr = 0;
                for (int u = 0; u < C; ++u) {
                    const double g = message[q+u] * coefficient;
                    adj[a+u] += g * Y[long(e)*16+b] * R[w+u];
                    dY += g * x[a+u] * R[w+u];
                    dr += g * x[a+u] * dR[w+u];
                }
                angular_adj[b] += dY;
                radial_adj += Y[long(e)*16+b] * dr;
            }
            reverse_edge_geometry(e, radial_adj, angular_adj, radii, Y_grad, vectors, edge_adj);
        }
    }
    layer.up.reverse(all, up_adj.data(), up_width, input_adj.data(), input_width);
}

struct Electrostatics {
    double field_constant, sigma2, sigma, offset, epsilon;
    std::vector<double> a, reciprocal_self, realspace_self;
    Matrix displacements;
};

Electrostatics energy_parameters(const json& j)
{
    const std::string path = "electrostatics.energy_parameters";
    require(integer(field(j, "format_version", path), path + ".format_version") == 1,
            path + ".format_version", "requires version 1");
    Electrostatics result;
    result.field_constant = number(field(j, "field_constant", path), path + ".field_constant", true);
    const auto& reciprocal = field(j, "reciprocal", path);
    const auto rp = path + ".reciprocal";
    result.sigma2 = number(field(reciprocal, "sigma2", rp), rp + ".sigma2", true);
    result.a = numbers(field(reciprocal, "a", rp), rp + ".a", 2);
    require(result.a[0] > 0 and result.a[1] > 0, rp + ".a", "requires positive amplitudes");
    result.reciprocal_self = numbers(field(reciprocal, "self_overlap", rp), rp + ".self_overlap", 4);
    const auto& real = field(j, "realspace", path);
    const auto sp = path + ".realspace";
    result.sigma = number(field(real, "sigma", sp), sp + ".sigma", true);
    result.offset = number(field(real, "offset", sp), sp + ".offset", true);
    result.epsilon = number(field(real, "distance_epsilon", sp), sp + ".distance_epsilon", true);
    result.displacements = matrix(field(real, "offset_vectors", sp), sp + ".offset_vectors", 3, 3);
    result.realspace_self = numbers(field(real, "self_overlap", sp), sp + ".self_overlap", 4);
    for (int m = 0; m < 4; ++m)
        require(result.realspace_self[m] > 0 and result.reciprocal_self[m] > 0, path, "requires positive self overlaps");
    return result;
}

double self_energy(const std::vector<double>& density, const std::vector<double>& overlap)
{
    double result = 0;
    for (size_t i = 0; i < density.size(); ++i) result += 0.5 * density[i] * density[i] * overlap[i % 4];
    return result;
}

double realspace_energy(const Electrostatics& p, std::span<const double> xyz,
                        const std::vector<double>& density, bool include_self)
{
    const int n = xyz.size() / 3;
    // MACE-SCF represents each dipole by three displaced charges. Interactions
    // within one original atom are excluded, then Gaussian self terms are added.
    std::vector<std::array<double, 4>> charges(n);
    for (int i = 0; i < n; ++i) {
        auto& q = charges[i];
        q[1] = density[4 * i + 3] / p.offset;
        q[2] = density[4 * i + 1] / p.offset;
        q[3] = density[4 * i + 2] / p.offset;
        q[0] = density[4 * i] - q[1] - q[2] - q[3];
    }
    std::vector<double> rows(n, 0.0);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    std::array<double, 3> delta;
                    for (int d = 0; d < 3; ++d)
                        delta[d] = xyz[3 * i + d] - xyz[3 * j + d]
                                   + (a == 0 ? 0 : p.displacements[a - 1][d])
                                   - (b == 0 ? 0 : p.displacements[b - 1][d]);
                    const double r = std::hypot(delta[0], delta[1], delta[2]);
                    rows[i] += charges[i][a] * charges[j][b] * std::erf(r * 0.5 / p.sigma) / (r + p.epsilon);
                }
    // i<j counts both directed half-weighted reference edges exactly once.
    double result = p.field_constant / (4 * std::numbers::pi) * std::accumulate(rows.begin(), rows.end(), 0.0);
    if (include_self) result += self_energy(density, p.realspace_self);
    return result;
}

struct ReciprocalCell {
    std::array<std::array<double, 3>, 3> basis;
    std::array<int, 3> bounds;
    double volume;
};

ReciprocalCell reciprocal_cell(const std::array<double, 9>& cell, double cutoff)
{
    ReciprocalCell result;
    auto cross = [&cell](int a, int b) {
        return std::array<double, 3>{cell[3*a+1]*cell[3*b+2]-cell[3*a+2]*cell[3*b+1],
                                    cell[3*a+2]*cell[3*b]-cell[3*a]*cell[3*b+2],
                                    cell[3*a]*cell[3*b+1]-cell[3*a+1]*cell[3*b]};
    };
    const auto c = cross(1, 2);
    const double det = cell[0]*c[0] + cell[1]*c[1] + cell[2]*c[2];
    require(finite_value(det) and std::abs(det) > 0, "cell", "periodic cell must be nonsingular");
    result.volume = std::abs(det);
    long long candidates = 1;
    for (int i = 0; i < 3; ++i) {
        auto b = cross((i+1)%3, (i+2)%3);
        for (int d = 0; d < 3; ++d) {
            b[d] *= 2 * std::numbers::pi / det;
            require(finite_value(b[d]), "cell", "invalid reciprocal cell");
        }
        result.basis[i] = b;
        // Match graph_longrange's half-space enumeration, including endpoints.
        const double bound = std::ceil(cutoff * std::hypot(cell[3*i], cell[3*i+1], cell[3*i+2]) / (2 * std::numbers::pi));
        require(finite_value(bound) and bound >= 1 and bound <= 1000000, "cell", "excessive reciprocal-space bounds");
        result.bounds[i] = static_cast<int>(bound);
        candidates *= 2LL * result.bounds[i];
        require(candidates <= std::numeric_limits<int>::max(), "cell", "excessive reciprocal-space grid");
    }
    return result;
}

std::vector<std::array<double, 3>> reciprocal_vectors(const ReciprocalCell& cell, double cutoff)
{
    std::vector<std::array<double, 3>> vectors;
    const auto& bounds = cell.bounds;
    for (int a = 0; a < bounds[0]; ++a)
        for (int b = a == 0 ? 0 : -bounds[1]; b < bounds[1]; ++b)
            for (int c = a == 0 and b == 0 ? 1 : -bounds[2]; c < bounds[2]; ++c) {
                std::array<double, 3> k;
                double norm2 = 0;
                for (int d = 0; d < 3; ++d) {
                    k[d] = a * cell.basis[0][d] + b * cell.basis[1][d] + c * cell.basis[2][d];
                    norm2 += k[d] * k[d];
                }
                if (norm2 <= cutoff * cutoff) vectors.push_back(k);
            }
    return vectors;
}

double reciprocal_energy(const Electrostatics& p, const ReciprocalCell& cell, double cutoff,
                         std::span<const double> xyz, const std::vector<double>& density, bool include_self)
{
    const auto vectors = reciprocal_vectors(cell, cutoff);
    std::vector<double> terms(vectors.size());
    #pragma omp parallel for
    for (long t = 0; t < vectors.size(); ++t) {
        const auto& k = vectors[t];
        const double norm2 = k[0]*k[0] + k[1]*k[1] + k[2]*k[2];
        const double gaussian = std::exp(-0.5 * p.sigma2 * norm2);
        const double monopole = p.a[0] * gaussian / std::sqrt(4 * std::numbers::pi);
        const double dipole = -p.a[1] * gaussian * std::sqrt(3 / (4 * std::numbers::pi));
        double re = 0, im = 0;
        for (size_t i = 0; i < xyz.size() / 3; ++i) {
            const double phase = xyz[3*i]*k[0] + xyz[3*i+1]*k[1] + xyz[3*i+2]*k[2];
            const double A = monopole * density[4*i];
            const double B = dipole * (density[4*i+3]*k[0] + density[4*i+1]*k[1] + density[4*i+2]*k[2]);
            const double cosine = std::cos(phase), sine = std::sin(phase);
            re += A * cosine + B * sine;
            im += B * cosine - A * sine;
        }
        terms[t] = (re*re + im*im) / norm2;
    }
    // Half reciprocal space removes the explicit 1/2, as in MACE-POLAR.
    double result = p.field_constant / cell.volume * std::accumulate(terms.begin(), terms.end(), 0.0);
    if (not include_self) result -= self_energy(density, p.reciprocal_self);
    return result;
}
// Analytic electrostatic adjoints. Density coefficients are held independent
// here; reverse_source below propagates their dependence on the local network.
void reverse_realspace(const Electrostatics& p, std::span<const double> xyz,
                       const std::vector<double>& density, bool include_self,
                       std::vector<double>& density_adj, std::vector<double>& position_adj,
                       std::array<double, 9>& strain)
{
    const int n = xyz.size() / 3;
    std::vector<std::array<double, 4>> charges(n);
    for (int i = 0; i < n; ++i) {
        auto& q = charges[i];
        q[1] = density[4*i+3] / p.offset;
        q[2] = density[4*i+1] / p.offset;
        q[3] = density[4*i+2] / p.offset;
        q[0] = density[4*i] - q[1] - q[2] - q[3];
    }
    const double prefactor = p.field_constant / (4 * std::numbers::pi);
    // Each worker owns an atom's density/position adjoints. All other original
    // atoms contribute; there is no 1/2 in a derivative of a pair energy.
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n; ++i) {
        std::array<double, 4> charge_adj = {};
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    std::array<double, 3> delta;
                    for (int d = 0; d < 3; ++d)
                        delta[d] = xyz[3*i+d] - xyz[3*j+d]
                                   + (a == 0 ? 0 : p.displacements[a-1][d])
                                   - (b == 0 ? 0 : p.displacements[b-1][d]);
                    const double r = std::hypot(delta[0], delta[1], delta[2]);
                    const double smooth = std::erf(r * 0.5 / p.sigma);
                    const double denominator = r + p.epsilon;
                    charge_adj[a] += prefactor * smooth / denominator * charges[j][b];
                    if (r > 0) {
                        const double smooth_deriv = std::exp(-r*r / (4*p.sigma*p.sigma))
                                                    / (p.sigma * std::sqrt(std::numbers::pi));
                        const double radial = prefactor * charges[i][a] * charges[j][b]
                                              * (smooth_deriv / denominator - smooth / (denominator*denominator)) / r;
                        for (int d = 0; d < 3; ++d) position_adj[3*i+d] += radial * delta[d];
                    }
                }
        }
        density_adj[4*i] += charge_adj[0];
        density_adj[4*i+3] += (charge_adj[1] - charge_adj[0]) / p.offset;
        density_adj[4*i+1] += (charge_adj[2] - charge_adj[0]) / p.offset;
        density_adj[4*i+2] += (charge_adj[3] - charge_adj[0]) / p.offset;
        if (include_self)
            for (int m = 0; m < 4; ++m) density_adj[4*i+m] += density[4*i+m] * p.realspace_self[m];
    }
    // The Cartesian finite-displacement buffers stay fixed under strain, just
    // as in the reference; only original atom positions are deformed.
    for (int i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) strain[3*a+b] += xyz[3*i+a] * position_adj[3*i+b];
}

void reverse_reciprocal(const Electrostatics& p, const ReciprocalCell& cell, double cutoff,
                        std::span<const double> xyz, const std::vector<double>& density, bool include_self,
                        std::vector<double>& density_adj, std::vector<double>& position_adj,
                        std::array<double, 9>& strain)
{
    struct Term {
        std::array<double, 3> k;
        double norm2, monopole, dipole, re, im;
        std::array<double, 9> strain;
    };
    const auto vectors = reciprocal_vectors(cell, cutoff);
    std::vector<Term> terms(vectors.size());
    const double prefactor = p.field_constant / cell.volume;
    const int n = xyz.size() / 3;
    #pragma omp parallel for
    for (long t = 0; t < vectors.size(); ++t) {
        auto& term = terms[t];
        const auto& k = vectors[t];
        term.k = k;
        term.norm2 = k[0]*k[0] + k[1]*k[1] + k[2]*k[2];
        const double gaussian = std::exp(-0.5 * p.sigma2 * term.norm2);
        term.monopole = p.a[0] * gaussian / std::sqrt(4 * std::numbers::pi);
        term.dipole = -p.a[1] * gaussian * std::sqrt(3 / (4 * std::numbers::pi));
        term.re = term.im = 0;
        std::array<double, 3> dipole_re = {}, dipole_im = {};
        constexpr int cartesian[3] = {3, 1, 2};
        for (int i = 0; i < n; ++i) {
            const double phase = xyz[3*i]*k[0] + xyz[3*i+1]*k[1] + xyz[3*i+2]*k[2];
            const double cosine = std::cos(phase), sine = std::sin(phase);
            const double A = term.monopole * density[4*i];
            const double B = term.dipole * (density[4*i+3]*k[0] + density[4*i+1]*k[1] + density[4*i+2]*k[2]);
            term.re += A*cosine + B*sine;
            term.im += B*cosine - A*sine;
            for (int d = 0; d < 3; ++d) {
                dipole_re[d] += term.dipole * density[4*i+cartesian[d]] * sine;
                dipole_im[d] += term.dipole * density[4*i+cartesian[d]] * cosine;
            }
        }
        const double magnitude = term.re*term.re + term.im*term.im;
        const double e = prefactor * magnitude / term.norm2;
        for (int a = 0; a < 3; ++a) {
            // Under a common deformation of positions and cell, k.r is
            // invariant. Only the basis, inverse k^2 and inverse volume vary.
            const double dre = dipole_re[a] - p.sigma2 * k[a] * term.re;
            const double dim = dipole_im[a] - p.sigma2 * k[a] * term.im;
            const double dk = 2 * prefactor / term.norm2 * (term.re*dre + term.im*dim)
                              - 2 * e * k[a] / term.norm2;
            for (int b = 0; b < 3; ++b) term.strain[3*a+b] = -dk*k[b] - (a == b ? e : 0.0);
        }
    }
    // Node-owned accumulation avoids atomics and atom-by-k tensor storage.
    #pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        for (const auto& term : terms) {
            const auto& k = term.k;
            const double phase = xyz[3*i]*k[0] + xyz[3*i+1]*k[1] + xyz[3*i+2]*k[2];
            const double cosine = std::cos(phase), sine = std::sin(phase);
            const double weight = 2 * prefactor / term.norm2;
            const double dA = weight * (term.re*cosine - term.im*sine);
            const double dB = weight * (term.re*sine + term.im*cosine);
            density_adj[4*i] += dA * term.monopole;
            constexpr int cartesian[3] = {3, 1, 2};
            for (int d = 0; d < 3; ++d) density_adj[4*i+cartesian[d]] += dB * term.dipole * k[d];
            const double A = term.monopole * density[4*i];
            const double B = term.dipole * (density[4*i+3]*k[0] + density[4*i+1]*k[1] + density[4*i+2]*k[2]);
            const double re = A*cosine + B*sine, im = B*cosine - A*sine;
            const double dphase = weight * (term.re*im - term.im*re);
            for (int d = 0; d < 3; ++d) position_adj[3*i+d] += dphase * k[d];
        }
        if (not include_self)
            for (int m = 0; m < 4; ++m) density_adj[4*i+m] -= density[4*i+m] * p.reciprocal_self[m];
    }
    for (const auto& term : terms)
        for (int d = 0; d < 9; ++d) strain[d] += term.strain[d];
}

// A slab is periodic in x and y and open in z, as graph_longrange's mixed_periodic is_slab test.
// Its reciprocal energy is the 3D sum over the full cell (plus, for mixed_periodic, the z dipole
// correction added by the energy evaluation), so electrostatics see a fully periodic cell.
bool slab_pbc(const std::array<bool, 3>& pbc)
{
    return pbc[0] and pbc[1] and not pbc[2];
}

// ---- Shared loading and electrostatics glue. Model is MACELSC or MACEVQ (same public member names). ----

struct BackboneHeader {
    const json* layers;  // architecture.layers
    int knots;           // export_options.num_spline_points
};

// Model header, species tables and architecture checks (formerly the first part of MACELSC::load_parameters).
template <class Model>
BackboneHeader load_backbone_header(const json& file, Model& m, const std::string& expected_model_type)
{
    m.format_version = integer(field(file, "format_version"), "format_version");
    require(m.format_version == 3, "format_version", "expected version 3; extract the model again");
    m.model_type = text(field(file, "model_type"), "model_type");
    require(m.model_type == expected_model_type, "model_type", "expected " + expected_model_type);
    m.export_status = text(field(file, "export_status"), "export_status");
    require(m.export_status == "parameters_and_splines", "export_status", "requires parameters_and_splines; architecture-only files cannot be loaded");
    m.num_channels = integer(field(file, "num_channels"), "num_channels");
    m.l_max = integer(field(file, "l_max"), "l_max");
    m.L_max = integer(field(file, "L_max"), "L_max");
    require(m.num_channels == C and m.l_max == 3 and m.L_max == 1, "architecture", "requires 128 channels, l_max=3 and L_max=1");
    m.feature_layout = text(field(file, "feature_layout"), "feature_layout");
    require(m.feature_layout == "[l][m][channel]", "feature_layout", "unsupported feature order");
    m.r_cut = number(field(file, "r_cut"), "r_cut", true);
    m.radial_spline_r_min = number(field(file, "radial_spline_r_min"), "radial_spline_r_min", true);
    require(m.radial_spline_r_min < m.r_cut, "radial_spline_r_min", "must be smaller than r_cut");
    m.radial_spline_scale = number(field(file, "radial_spline_scale"), "radial_spline_scale", true);
    require(std::abs(m.radial_spline_scale - 2 * std::sqrt(std::numbers::pi)) < 1e-12, "radial_spline_scale", "expected 2*sqrt(pi)");
    require(not boolean(field(file, "radial_pair_dependent"), "radial_pair_dependent"), "radial_pair_dependent", "requires shared radial tables");
    const auto& options = field(file, "export_options");
    const int knots = integer(field(options, "num_spline_points", "export_options"), "export_options.num_spline_points", 2);
    require(number(field(options, "r_min", "export_options"), "export_options.r_min") == m.radial_spline_r_min,
            "export_options.r_min", "does not match radial_spline_r_min");
    m.num_elements = integer(field(file, "num_elements"), "num_elements", 1, 118);
    m.source_num_elements = integer(field(file, "source_num_elements"), "source_num_elements", m.num_elements, 118);
    m.atomic_numbers = integers(field(file, "atomic_numbers"), "atomic_numbers", m.num_elements);
    m.source_element_indices = integers(field(file, "source_element_indices"), "source_element_indices", m.num_elements);
    std::set<int> indices;
    for (int i = 0; i < m.num_elements; ++i) {
        require(m.atomic_numbers[i] >= 1 and m.atomic_numbers[i] <= 118 and (i == 0 or m.atomic_numbers[i - 1] < m.atomic_numbers[i]),
                "atomic_numbers", "expected sorted unique atomic numbers from 1 to 118");
        require(m.source_element_indices[i] < m.source_num_elements and indices.insert(m.source_element_indices[i]).second,
                "source_element_indices", "expected unique indices within the source species table");
    }
    m.atomic_energies = numbers(field(file, "atomic_energies"), "atomic_energies", m.num_elements);
    m.formal_charges = numbers(field(file, "formal_charges"), "formal_charges", m.num_elements);
    m.node_embedding = matrix(field(file, "node_embedding"), "node_embedding", m.num_elements, C);
    m.head = text(field(file, "head"), "head");
    require(not m.head.empty(), "head", "expected a single named head");

    const auto& architecture = field(file, "architecture");
    m.num_interactions = integer(field(architecture, "num_interactions", "architecture"), "architecture.num_interactions");
    require(m.num_interactions == 2, "architecture.num_interactions", "requires two layers");
    expect(field(architecture, "hidden_irreps", "architecture"), "architecture.hidden_irreps", "128x0e+128x1o");
    const auto& radial_info = field(architecture, "radial_embedding", "architecture");
    expect(field(radial_info, "basis", "architecture.radial_embedding"), "architecture.radial_embedding.basis", "BesselBasis");
    expect(field(radial_info, "cutoff", "architecture.radial_embedding"), "architecture.radial_embedding.cutoff", "PolynomialCutoff");
    require(integer(field(radial_info, "num_basis", "architecture.radial_embedding"), "architecture.radial_embedding.num_basis") == 8
            and integer(field(radial_info, "p", "architecture.radial_embedding"), "architecture.radial_embedding.p") == 5,
            "architecture.radial_embedding", "requires eight Bessel functions and cutoff p=5");
    const auto& layers = field(architecture, "layers", "architecture");
    require(length(layers, "architecture.layers") == 2, "architecture.layers", "requires two layers");
    return {&layers, knots};
}

// One interaction layer t (formerly in the loop of MACELSC::load_parameters).
template <class Model>
void load_backbone_layer(const json& file, const json& info, int t, Model& m, int knots, Layer& layer)
{
    const auto suffix = "_" + std::to_string(t);
    const auto layer_path = "architecture.layers[" + std::to_string(t) + "]";
    expect(field(info, "interaction", layer_path), layer_path + ".interaction", "RealAgnosticResidualInteractionBlock");
    expect(field(info, "input_irreps", layer_path), layer_path + ".input_irreps", t == 0 ? "128x0e" : "128x0e+128x1o");
    expect(field(info, "target_irreps", layer_path), layer_path + ".target_irreps", "128x0e+128x1o+128x2e+128x3o");
    expect(field(info, "output_irreps", layer_path), layer_path + ".output_irreps", "128x0e+128x1o");
    require(integer(field(info, "correlation", layer_path), layer_path + ".correlation") == 3, layer_path + ".correlation", "requires order three");
    number(field(info, "avg_num_neighbors", layer_path), layer_path + ".avg_num_neighbors", true);
    const std::vector<int> input = t == 0 ? std::vector<int>{C} : hidden;
    const std::vector<int> mid = t == 0 ? target : std::vector<int>{2 * C, 3 * C, 3 * C, 2 * C};
    const int outputs = t == 0 ? 4 * C : 10 * C;
    layer.up = linear(field(file, "linear_up" + suffix), "linear_up" + suffix, input, input);
    layer.conv = convolution(field(file, "conv_tp" + suffix), "conv_tp" + suffix, input, mid, outputs);
    layer.output = linear(field(file, "linear" + suffix), "linear" + suffix, mid, target);
    const auto& skip = field(file, "skip" + suffix);
    require(length(skip, "skip" + suffix) == m.num_elements, "skip" + suffix, "incorrect species count");
    for (int e = 0; e < m.num_elements; ++e)
        layer.skip.push_back(linear(skip[e], "skip" + suffix + "[" + std::to_string(e) + "]", t == 0 ? std::vector<int>{C, 0} : hidden, hidden));
    layer.product = product(file, t, m.num_elements);
    layer.product_linear = linear(field(file, "product_linear" + suffix), "product_linear" + suffix, hidden, hidden);
    layer.readout = energy_readout(file, info, t);
    const auto& values = field(file, "radial_spline_values" + suffix);
    const auto& derivs = field(file, "radial_spline_derivs" + suffix);
    require(length(values, "radial_spline_values" + suffix) == 1 and length(derivs, "radial_spline_derivs" + suffix) == 1,
            "radial_spline" + suffix, "requires one shared table");
    layer.radial = radial(values[0], derivs[0], field(file, "radial_weights" + suffix), "radial_spline" + suffix,
                          knots, outputs, m.radial_spline_r_min, m.r_cut);
    m.interaction_radial_shapes.push_back({layer.radial.functions, knots, outputs});
}

// kspace cutoff and electrostatics section (formerly the end of MACELSC::load_parameters).
template <class Model>
void load_backbone_electrostatics(const json& file, Model& m, std::unique_ptr<Electrostatics>& out)
{
    m.kspace_cutoff = number(field(file, "kspace_cutoff"), "kspace_cutoff", true);
    const auto& electrostatics = field(file, "electrostatics");
    require(integer(field(electrostatics, "density_max_l", "electrostatics"), "electrostatics.density_max_l") == 1,
            "electrostatics.density_max_l", "requires charge and dipole density");
    m.density_smearing_width = number(field(electrostatics, "density_smearing_width", "electrostatics"), "electrostatics.density_smearing_width", true);
    m.include_self_interaction = boolean(field(electrostatics, "include_self_interaction", "electrostatics"), "electrostatics.include_self_interaction");
    m.default_pbc_handling = text(field(electrostatics, "default_pbc_handling", "electrostatics"), "electrostatics.default_pbc_handling");
    const std::set<std::string> modes = {"realspace", "pbc", "slab", "molecule_in_box", "mixed_periodic", "auto"};
    require(modes.contains(m.default_pbc_handling), "electrostatics.default_pbc_handling", "unknown boundary mode");
    // Older exports remain usable for local/source tests, but cannot silently
    // invent the constants needed for an electrostatic energy evaluation.
    if (electrostatics.contains("energy_parameters"))
        out = std::make_unique<Electrostatics>(energy_parameters(electrostatics.at("energy_parameters")));
    const auto& order = field(electrostatics, "density_coefficient_order", "electrostatics");
    require(order == json({"q", "dipole_y", "dipole_z", "dipole_x"}), "electrostatics.density_coefficient_order", "unsupported density component order");
}

// Formerly the body of MACELSC::electrostatics_context.
template <class Model>
LSCElectrostaticsContext backbone_electrostatics_context(const Model& m, const Electrostatics* electrostatics,
    const std::array<double, 9>& cell, const std::array<bool, 3>& pbc, const std::string& requested_mode)
{
    require(m.can_evaluate_energy(), "electrostatics.energy_parameters", "missing; re-export the checkpoint to enable energy evaluation");
    for (double value : cell) require(finite_value(value), "cell", "expected finite coordinates");
    std::string mode = requested_mode.empty() ? m.default_pbc_handling : requested_mode;
    const int periodic = std::count(pbc.begin(), pbc.end(), true);
    if (mode == "auto") mode = periodic == 0 ? "realspace" : "mixed_periodic";
    require(mode == "realspace" or mode == "pbc" or mode == "mixed_periodic", "pbc_handling", "supported modes: realspace, pbc, mixed_periodic, auto");
    require(mode == "realspace" or periodic == 3 or slab_pbc(pbc), "pbc",
            "reciprocal energy requires three periodic directions or a slab (pbc T T F)");
    const bool slab = mode != "realspace" and slab_pbc(pbc);
    LSCElectrostaticsContext result{cell, slab ? std::array<bool, 3>{true, true, true} : pbc, mode, {}};
    const auto& p = *electrostatics;
    auto& out = result.parameters;
    out.field_constant = p.field_constant; out.kspace_cutoff = m.kspace_cutoff; out.sigma2 = p.sigma2;
    std::copy_n(p.a.begin(), 2, out.a.begin());
    std::copy_n(p.reciprocal_self.begin(), 4, out.reciprocal_self.begin());
    std::copy_n(p.realspace_self.begin(), 4, out.realspace_self.begin());
    out.sigma = p.sigma; out.offset = p.offset; out.epsilon = p.epsilon;
    for (int i = 0; i < 3; ++i) std::copy_n(p.displacements[i].begin(), 3, out.displacements.begin() + 3*i);
    out.include_self = m.include_self_interaction;
    return result;
}

// Formerly the body of MACELSC::evaluate_direct_electrostatics.
template <class Model>
LSCElectrostaticsResult backbone_direct_electrostatics(const Model& m, const Electrostatics* electrostatics,
    std::span<const double> positions, std::span<const double> density,
    const std::array<double, 9>& cell, const std::array<bool, 3>& pbc, const std::string& mode)
{
    require(positions.size() % 3 == 0 and density.size() == positions.size()/3*4,
            "electrostatics", "expected positions[N,3] and density[N,4]");
    for (double x : positions) require(finite_value(x), "positions", "expected finite coordinates");
    for (double x : density) require(finite_value(x), "density", "expected finite coefficients");
    const auto context = m.electrostatics_context(cell, pbc, mode);
    const auto& p = *electrostatics;
    const std::vector<double> rho(density.begin(), density.end());
    LSCElectrostaticsResult result;
    result.density_gradient.assign(density.size(), 0);
    result.position_gradient.assign(positions.size(), 0);
    if (context.mode == "realspace") {
        result.energy = realspace_energy(p, positions, rho, m.include_self_interaction);
        reverse_realspace(p, positions, rho, m.include_self_interaction, result.density_gradient,
                         result.position_gradient, result.strain_derivative);
    } else {
        const auto reciprocal = reciprocal_cell(cell, m.kspace_cutoff);
        result.energy = reciprocal_energy(p, reciprocal, m.kspace_cutoff, positions, rho, m.include_self_interaction);
        reverse_reciprocal(p, reciprocal, m.kspace_cutoff, positions, rho, m.include_self_interaction,
                          result.density_gradient, result.position_gradient, result.strain_derivative);
    }
    return result;
}

// ---- Single-process pipeline of the two interaction layers on one graph (no MPI ghosts). Used by MACEVQ.
// MACELSC keeps its own staged version (prepare_graph, compute_first/second_layer, compute_readouts in
// mace_lsc.cpp), which does the same operations in the same order. Templates, so they add no code where unused. ----

struct BackboneGraph {
    int n = 0, count = 0;
    std::vector<int> types, senders, receivers;
    std::vector<double> vectors, radii, Y;
    // Edges grouped by receiver (starts/edges) and by sender (outgoing_starts/outgoing_edges).
    std::vector<int> starts, edges, outgoing_starts, outgoing_edges;
};

// Validate a one-process graph (senders and receivers are atom indices in [0, N)), and prepare edge lengths,
// spherical harmonics and the projected radial splines. Checks as in MACELSC::prepare_graph.
template <class Model>
BackboneGraph prepare_backbone_graph(const Model& m, std::array<Layer, 2>& layers, std::span<const int> node_types,
    std::span<const int> senders, std::span<const int> receivers, std::span<const double> edge_vectors)
{
    require(node_types.size() <= std::numeric_limits<int>::max(), "node_types", "too many nodes");
    require(senders.size() == receivers.size() and senders.size() <= std::numeric_limits<int>::max(),
            "edge_index", "inconsistent or excessive edge counts");
    require(edge_vectors.size() == 3 * senders.size(), "edge_vectors", "expected one xyz vector per edge");
    BackboneGraph g;
    g.n = node_types.size();
    g.count = senders.size();
    const int n = g.n, count = g.count;
    for (int type : node_types) require(type >= 0 and type < m.num_elements, "node_types", "species index is out of range");
    g.types.assign(node_types.begin(), node_types.end());
    g.senders.assign(senders.begin(), senders.end());
    g.receivers.assign(receivers.begin(), receivers.end());
    g.vectors.assign(edge_vectors.begin(), edge_vectors.end());
    g.radii.resize(count);
    g.starts.assign(size_t(n) + 1, 0);
    g.outgoing_starts.assign(size_t(n) + 1, 0);
    for (int e = 0; e < count; ++e) {
        require(senders[e] >= 0 and senders[e] < n and receivers[e] >= 0 and receivers[e] < n,
                "edge_index", "atom index is out of range");
        for (int d = 0; d < 3; ++d)
            require(finite_value(edge_vectors[long(e) * 3 + d]), "edge_vectors", "expected finite coordinates");
        g.radii[e] = std::hypot(edge_vectors[long(e) * 3], edge_vectors[long(e) * 3 + 1], edge_vectors[long(e) * 3 + 2]);
        require(finite_value(g.radii[e]) and g.radii[e] >= m.radial_spline_r_min and g.radii[e] <= m.r_cut,
                "edge_vectors", "edge distance is outside [r_min, r_cut]");
        ++g.starts[receivers[e] + 1];
        ++g.outgoing_starts[senders[e] + 1];
    }
    std::partial_sum(g.starts.begin(), g.starts.end(), g.starts.begin());
    std::partial_sum(g.outgoing_starts.begin(), g.outgoing_starts.end(), g.outgoing_starts.begin());
    g.edges.resize(count);
    g.outgoing_edges.resize(count);
    std::vector<int> cursor = g.starts, outgoing_cursor = g.outgoing_starts;
    for (int e = 0; e < count; ++e) {
        g.edges[cursor[receivers[e]]++] = e;
        g.outgoing_edges[outgoing_cursor[senders[e]]++] = e;
    }
    g.Y.resize(long(count) * 16);
    if (count > 0) {
        sphericart::SphericalHarmonics<double> harmonics(3);
        harmonics.compute_array(edge_vectors.data(), edge_vectors.size(), g.Y.data(), g.Y.size());
        // sphericart's integral harmonics with xyz match e3nn's harmonics with the model's [y,z,x] permutation;
        // the exported radial scale 2*sqrt(pi) supplies e3nn's component normalization (as in MACELSC).
        for (auto& layer : layers) prepare_radial(layer.radial, m.radial_spline_r_min, m.r_cut);
    }
    return g;
}

// Both layers and the energy readouts. initial_features = species embedding (+ species_offset[type] if given,
// num_elements x C). Writes m.initial_features, A0, A1, M0, M1, H1, H2, layer_node_energies, local_node_energies
// and local_energy.
template <class Model>
void backbone_forward(Model& m, std::array<Layer, 2>& layers, const BackboneGraph& g,
                      const std::vector<double>& species_offset = {})
{
    const int n = g.n;
    m.initial_features.clear(); m.A0.clear(); m.A1.clear(); m.M0.clear(); m.M1.clear(); m.H1.clear(); m.H2.clear();
    m.local_node_energies.clear();
    for (auto& energies : m.layer_node_energies) energies.clear();
    m.local_energy = 0.0;
    if (n == 0) return;
    m.initial_features.resize(long(n) * C);
    for (int i = 0; i < n; ++i)
        for (int u = 0; u < C; ++u)
            m.initial_features[long(i) * C + u] = m.node_embedding[g.types[i]][u]
                + (species_offset.empty() ? 0.0 : species_offset[g.types[i] * C + u]);
    compute_layer(layers[0], g.types, g.senders, g.starts, g.edges, g.radii, g.Y, m.initial_features, m.A0, m.M0, m.H1);
    compute_layer(layers[1], g.types, g.senders, g.starts, g.edges, g.radii, g.Y, m.H1, m.A1, m.M1, m.H2);
    m.layer_node_energies[0].resize(n);
    m.layer_node_energies[1].resize(n);
    layers[0].readout.forward(n, m.H1.data(), 4 * C, m.layer_node_energies[0].data());
    layers[1].readout.forward(n, m.H2.data(), 4 * C, m.layer_node_energies[1].data());
    m.local_node_energies.resize(n);
    for (int i = 0; i < n; ++i)
        m.local_node_energies[i] = m.atomic_energies[g.types[i]] + m.layer_node_energies[0][i] + m.layer_node_energies[1][i];
    m.local_energy = std::accumulate(m.local_node_energies.begin(), m.local_node_energies.end(), 0.0);
    require(finite_value(m.local_energy), "local_energy", "nonfinite local prediction");
}

// Reverse of backbone_forward (after it, on the same graph). H_adj[t] holds extra adjoints dE/dH1, dE/dH2 (an
// empty vector means zero); the energy readouts are added here. Accumulates dE/d(edge vector) into edge_adj (3E).
// Same order as MACELSC reverse_charges (readout part), reverse_second_layer and reverse_first_layer.
template <class Model>
void backbone_reverse(const Model& m, std::array<Layer, 2>& layers, const BackboneGraph& g,
                      std::array<std::vector<double>, 2>& H_adj, std::vector<double>& edge_adj)
{
    const int n = g.n, count = g.count;
    edge_adj.resize(size_t(count) * 3, 0.0);
    if (n == 0) return;
    std::vector<double> Y(long(count) * 16), Y_grad(long(count) * 3 * 16);
    if (count > 0) {
        sphericart::SphericalHarmonics<double> harmonics(3);
        harmonics.compute_array_with_gradients(g.vectors.data(), g.vectors.size(), Y.data(), Y.size(),
                                               Y_grad.data(), Y_grad.size());
    }
    const std::vector<double> readout_adj(n, 1.0);
    for (int t = 0; t < 2; ++t) {
        if (H_adj[t].empty()) H_adj[t].assign(long(n) * 4 * C, 0.0);
        layers[t].readout.reverse(n, (t == 0 ? m.H1 : m.H2).data(), 4 * C, readout_adj.data(), H_adj[t].data(), 4 * C);
    }
    reverse_layer(layers[1], g.types, g.receivers, g.outgoing_starts, g.outgoing_edges, g.radii, g.Y, Y_grad,
                  g.vectors, m.A1, H_adj[1], H_adj[0], edge_adj);
    // Initial species embeddings are independent of geometry.
    std::vector<double> initial_adj(long(n) * C, 0.0);
    reverse_layer(layers[0], g.types, g.receivers, g.outgoing_starts, g.outgoing_edges, g.radii, g.Y, Y_grad,
                  g.vectors, m.A0, H_adj[0], initial_adj, edge_adj);
}

// Forces -dE/dr from position adjoints (3N) and edge-vector adjoints (3E); strain (in: all non-edge terms) gets
// the edge terms and is symmetrised, as electrostatic_strain; virial [xx,yy,zz,xy,xz,yz] (eV, Polar/LAMMPS sign)
// and, if compute_stress, ASE stress [xx,yy,zz,yz,xz,xy] (eV/A^3). As MACELSC::finalize_forces.
template <class Graph>
void backbone_forces(const Graph& g, const std::vector<double>& position_adj, const std::vector<double>& edge_adj,
                     const std::array<double, 9>& cell, bool compute_stress, std::array<double, 9>& strain,
                     std::array<double, 9>& electrostatic_strain, std::vector<double>& forces,
                     std::array<double, 6>& virial, std::array<double, 6>& stress)
{
    const int n = g.n, count = g.count;
    double volume = 0;
    if (compute_stress) {
        volume = std::abs(cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) - cell[1] * (cell[3] * cell[8] - cell[5] * cell[6])
                          + cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]));
        require(finite_value(volume) and volume > 0, "cell", "stress requires a nonsingular cell");
    }
    forces.resize(long(n) * 3);
    for (long k = 0; k < long(n) * 3; ++k) forces[k] = -position_adj[k];
    for (int e = 0; e < count; ++e)
        for (int d = 0; d < 3; ++d) {
            const double f = -edge_adj[3 * e + d];
            forces[3 * g.receivers[e] + d] += f;
            forces[3 * g.senders[e] + d] -= f;
            for (int a = 0; a < 3; ++a) strain[3 * a + d] += g.vectors[3 * e + a] * edge_adj[3 * e + d];
        }
    const auto unsymmetrized = strain;
    const auto electrostatic_unsymmetrized = electrostatic_strain;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            strain[3 * a + b] = 0.5 * (unsymmetrized[3 * a + b] + unsymmetrized[3 * b + a]);
            electrostatic_strain[3 * a + b] = 0.5 * (electrostatic_unsymmetrized[3 * a + b] + electrostatic_unsymmetrized[3 * b + a]);
        }
    constexpr int polar_order[6] = {0, 4, 8, 1, 2, 5};
    constexpr int ase_order[6] = {0, 4, 8, 5, 2, 1};
    stress = {};
    for (int k = 0; k < 6; ++k) {
        virial[k] = -strain[polar_order[k]];
        if (compute_stress) stress[k] = strain[ase_order[k]] / volume;
    }
    for (double value : forces) require(finite_value(value), "forces", "nonfinite prediction");
    for (double value : strain) require(finite_value(value), "strain_derivative", "nonfinite prediction");
    for (double value : stress) require(finite_value(value), "stress", "nonfinite prediction");
}
} // namespace
