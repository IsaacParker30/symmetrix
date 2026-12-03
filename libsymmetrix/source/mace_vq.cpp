#include "mace_vq.hpp"

#include <fstream>

#include "mace_lsc_backbone.hpp"
#include "mace_lsc_mesh.hpp"

namespace {

// The shared readers report "MACELSC: path: message"; report errors of this evaluator as "MACEVQ: ...".
[[noreturn]] void rethrow_as_vq(const std::invalid_argument& error)
{
    const std::string message = error.what();
    if (message.starts_with("MACELSC: ")) throw std::invalid_argument("MACEVQ: " + message.substr(9));
    throw error;
}

template <class F>
auto vq_errors(F&& f)
{
    try {
        return f();
    } catch (const std::invalid_argument& error) {
        rethrow_as_vq(error);
    }
}

// VQ hardness head and linear drive on the last-layer features H2 (mace-tools QuadraticHardnessHead and
// chi_readout). Per atom: s = scalars(H2); raw = W2 silu(W1 [s, onehot] + b1) + b2; a = softplus(raw0) + eps;
// b = softplus(raw1) + eps; order 1: w = w_readout(H2), b += |w|^2/a; F = [[a, w^T], [w, b I3]] in the density
// order [q, d_y, d_z, d_x]; chi = chi_readout(H2) or 0.
struct VQHeads {
    int order = 0, width = 0, mid = 0, inputs = 0, onehot_size = 0;
    double eps = 0.0;
    bool drive = false;
    MACEPolar::Linear scalars, w_readout, chi;
    std::vector<double> w1, b1, w2, b2;  // [in][out] row-major: y = x W + b
    std::vector<int> onehot_index;       // model one-hot slot of each exported species

    static double softplus(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }
    static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

    // Per-atom outputs: a, b (with the |w|^2/a shift), w[3], chi[4]; F as N x 16 and chi as N x 4.
    // raw (N x 2) and z1 (N x mid) are kept for the reverse pass.
    void forward(int n, std::span<const int> types, const double* H, std::vector<double>& a,
                 std::vector<double>& b, std::vector<double>& w, std::vector<double>& chi_out,
                 std::vector<double>& raw, std::vector<double>& z1, std::vector<double>& F) const
    {
        std::vector<double> s(long(n) * width);
        scalars.forward(n, H, 4 * C, s.data(), width, false);
        a.assign(n, 0.0);
        b.assign(n, 0.0);
        w.assign(long(n) * 3, 0.0);
        chi_out.assign(long(n) * 4, 0.0);
        raw.assign(long(n) * 2, 0.0);
        z1.assign(long(n) * mid, 0.0);
        F.assign(long(n) * 16, 0.0);
        if (order == 1) w_readout.forward(n, H, 4 * C, w.data(), 3, false);
        if (drive) chi.forward(n, H, 4 * C, chi_out.data(), 4, false);
        #pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            double* z = z1.data() + long(i) * mid;
            for (int o = 0; o < mid; ++o) z[o] = b1[o];
            const double* si = s.data() + long(i) * width;
            for (int k = 0; k < width; ++k)
                for (int o = 0; o < mid; ++o) z[o] += si[k] * w1[long(k) * mid + o];
            const double* onehot_row = w1.data() + long(width + onehot_index[types[i]]) * mid;
            for (int o = 0; o < mid; ++o) z[o] += onehot_row[o];
            for (int c = 0; c < 2; ++c) {
                double r = b2[c];
                for (int o = 0; o < mid; ++o) r += z[o] * sigmoid(z[o]) * w2[long(o) * 2 + c];
                raw[2 * i + c] = r;
            }
            a[i] = softplus(raw[2 * i]) + eps;
            b[i] = softplus(raw[2 * i + 1]) + eps;
            const double* wi = w.data() + 3 * long(i);
            if (order == 1) b[i] += (wi[0] * wi[0] + wi[1] * wi[1] + wi[2] * wi[2]) / a[i];
            double* f = F.data() + 16 * long(i);
            f[0] = a[i];
            for (int d = 0; d < 3; ++d) {
                f[1 + d] = f[4 * (1 + d)] = wi[d];
                f[5 * (1 + d)] = b[i];
            }
        }
    }
};

VQHeads vq_heads(const json& j, int num_elements, int source_num_elements, const std::vector<int>& source_indices)
{
    const std::string path = "vq";
    require(integer(field(j, "format_version", path), "vq.format_version") == 1, "vq.format_version", "expected version 1");
    VQHeads h;
    h.order = integer(field(j, "hardness_max_l", path), "vq.hardness_max_l", 0, 1);
    h.eps = number(field(j, "hardness_eps", path), "vq.hardness_eps", true);
    h.width = integer(field(j, "hidden", path), "vq.hidden", 1);
    const auto& softplus = field(j, "softplus", path);
    require(number(field(softplus, "beta", "vq.softplus"), "vq.softplus.beta") == 1.0
            and number(field(softplus, "threshold", "vq.softplus"), "vq.softplus.threshold") == 20.0,
            "vq.softplus", "expected torch's default softplus (beta 1, threshold 20)");
    h.scalars = linear(field(j, "scalars", path), "vq.scalars", {C}, {h.width});
    const auto& mlp = field(j, "mlp", path);
    h.onehot_size = integer(field(j, "onehot_size", path), "vq.onehot_size", 1);
    require(h.onehot_size == source_num_elements, "vq.onehot_size", "must equal the model's species count");
    h.inputs = integer(field(mlp, "in", "vq.mlp"), "vq.mlp.in", 1);
    h.mid = integer(field(mlp, "mid", "vq.mlp"), "vq.mlp.mid", 1);
    require(h.inputs == h.width + h.onehot_size and integer(field(mlp, "out", "vq.mlp"), "vq.mlp.out") == 2,
            "vq.mlp", "expected inputs = scalars + one-hot and two outputs");
    h.w1 = numbers(field(mlp, "weights_1", "vq.mlp"), "vq.mlp.weights_1", h.inputs * h.mid);
    h.b1 = numbers(field(mlp, "bias_1", "vq.mlp"), "vq.mlp.bias_1", h.mid);
    h.w2 = numbers(field(mlp, "weights_2", "vq.mlp"), "vq.mlp.weights_2", h.mid * 2);
    h.b2 = numbers(field(mlp, "bias_2", "vq.mlp"), "vq.mlp.bias_2", 2);
    h.onehot_index = integers(field(j, "onehot_index", path), "vq.onehot_index", num_elements);
    for (int e = 0; e < num_elements; ++e)
        require(h.onehot_index[e] == source_indices[e], "vq.onehot_index", "must equal source_element_indices");
    if (h.order == 1) h.w_readout = linear(field(j, "w_readout", path), "vq.w_readout", {C, C}, {0, 1});
    h.drive = boolean(field(j, "linear_drive", path), "vq.linear_drive");
    if (h.drive) h.chi = linear(field(j, "chi_readout", path), "vq.chi_readout", {C, C}, {1, 1});
    return h;
}

} // namespace

struct MACEVQ::Parameters {
    std::array<Layer, 2> layers;
    std::unique_ptr<Electrostatics> electrostatics;
    VQHeads heads;
    LSCElectrostaticsHook electrostatics_hook;
    BackboneGraph graph;
    std::vector<double> positions;
    // Per-atom head outputs of the last charge stage (kept for the reverse pass).
    std::vector<double> a, b, w, raw, z1;
};

MACEVQ::MACEVQ(std::string filename) : parameters(std::make_unique<Parameters>())
{
    vq_errors([&] { load(filename); return 0; });
}

MACEVQ::~MACEVQ() = default;

void MACEVQ::load(const std::string& filename)
{
    std::ifstream stream(filename);
    if (not stream) throw std::runtime_error("MACEVQ: cannot open " + filename);
    json file;
    try {
        file = json::parse(stream);
    } catch (const json::exception& error) {
        fail("JSON", "cannot parse " + filename + ": " + error.what());
    }
    auto& P = *parameters;
    const auto header = load_backbone_header(file, *this, "VariationalQuadratic");
    charge_baseline = text(field(file, "charge_baseline"), "charge_baseline");
    require(charge_baseline == "formal", "charge_baseline", "only the formal charge baseline is supported");
    require(not file.contains("sources") and not file.contains("oxidation_state_mixer"), "charge_baseline",
            "a formal-baseline file must not contain sources or an oxidation_state_mixer");
    for (int t = 0; t < 2; ++t) load_backbone_layer(file, (*header.layers)[t], t, *this, header.knots, P.layers[t]);
    load_backbone_electrostatics(file, *this, P.electrostatics);
    require(P.electrostatics != nullptr, "electrostatics.energy_parameters",
            "required (the solve needs the Coulomb operator)");
    require(include_self_interaction, "electrostatics.include_self_interaction", "the self-interaction is required");
    const auto& j = field(file, "vq");
    P.heads = vq_heads(j, num_elements, source_num_elements, source_element_indices);
    hardness_max_l = P.heads.order;
    hardness_eps = P.heads.eps;
    linear_drive = P.heads.drive;
    fermi_level_offset = number(field(j, "fermi_level_offset", "vq"), "vq.fermi_level_offset");
    fix_monopoles = boolean(field(j, "fix_monopoles", "vq"), "vq.fix_monopoles");
    require(boolean(field(j, "constant_charge", "vq"), "vq.constant_charge"), "vq.constant_charge",
            "only constant total charge is supported");
}

std::array<std::vector<double>, 2> MACEVQ::energy_readout_weights() const
{
    std::array<std::vector<double>, 2> out;
    for (int t = 0; t < 2; ++t) {
        const auto& readout = parameters->layers[t].readout;
        if (readout.nonlinear)
            throw std::invalid_argument("MACEVQ: energy_readout_weights: layer " + std::to_string(t)
                                        + " has a NonLinearReadoutBlock energy readout, which has no single weight vector");
        out[t] = readout.linear.weights[0];
    }
    return out;
}

bool MACEVQ::can_evaluate_energy() const
{
    return bool(parameters->electrostatics);
}

void MACEVQ::clear_charge_results()
{
    has_charge_results = false;
    formal_density.clear();
    hardness.clear();
    drive.clear();
}

void MACEVQ::compute_local(std::span<const int> node_types, std::span<const int> senders,
                           std::span<const int> receivers, std::span<const double> edge_vectors)
{
    vq_errors([&] {
        clear_charge_results();
        has_local_results = false;
        auto& P = *parameters;
        P.graph = prepare_backbone_graph(*this, P.layers, node_types, senders, receivers, edge_vectors);
        backbone_forward(*this, P.layers, P.graph);
        has_local_results = true;
        return 0;
    });
}

void MACEVQ::compute_charges(std::span<const int> node_types, std::span<const int> senders,
                             std::span<const int> receivers, std::span<const double> edge_vectors,
                             std::span<const double> positions)
{
    vq_errors([&] {
        require(positions.size() == 3 * node_types.size(), "positions", "expected one xyz position per atom");
        for (double value : positions) require(finite_value(value), "positions", "expected finite coordinates");
        compute_local(node_types, senders, receivers, edge_vectors);
        auto& P = *parameters;
        const int n = P.graph.n;
        P.positions.assign(positions.begin(), positions.end());
        formal_density.assign(long(n) * 4, 0.0);
        for (int i = 0; i < n; ++i) formal_density[long(i) * 4] = formal_charges[P.graph.types[i]];
        P.heads.forward(n, P.graph.types, H2.data(), P.a, P.b, P.w, drive, P.raw, P.z1, hardness);
        for (double value : hardness) require(finite_value(value), "hardness", "nonfinite prediction");
        for (double value : drive) require(finite_value(value), "drive", "nonfinite prediction");
        has_charge_results = true;
        return 0;
    });
}

void MACEVQ::set_electrostatics_hook(LSCElectrostaticsHook hook)
{
    parameters->electrostatics_hook = std::move(hook);
}

bool MACEVQ::has_electrostatics_hook() const
{
    return bool(parameters->electrostatics_hook);
}

void MACEVQ::set_mesh_electrostatics(double spacing, int order)
{
    // In builds without the CPU mesh, the LSCCPUMesh constructor throws.
    auto mesh = std::make_shared<LSCCPUMesh>(spacing, order);
    set_electrostatics_hook([mesh](const LSCElectrostaticsInput& input) { return mesh->evaluate(input); });
}

LSCElectrostaticsContext MACEVQ::electrostatics_context(const std::array<double, 9>& cell,
    const std::array<bool, 3>& pbc, const std::string& mode) const
{
    return vq_errors([&] {
        return backbone_electrostatics_context(*this, parameters->electrostatics.get(), cell, pbc, mode);
    });
}

LSCElectrostaticsResult MACEVQ::evaluate_direct_electrostatics(std::span<const double> positions,
    std::span<const double> density, const std::array<double, 9>& cell, const std::array<bool, 3>& pbc,
    const std::string& mode) const
{
    return vq_errors([&] {
        return backbone_direct_electrostatics(*this, parameters->electrostatics.get(), positions, density, cell, pbc, mode);
    });
}

std::vector<double> MACEVQ::coulomb_apply(std::span<const double> v, const std::array<double, 9>& cell,
    const std::array<bool, 3>& pbc, const std::string& pbc_handling) const
{
    return vq_errors([&] {
        require(has_charge_results, "stages", "evaluate charges before coulomb_apply (positions of the charge stage)");
        const auto& positions = parameters->positions;
        const size_t n = positions.size() / 3;
        require(v.size() == 4 * n, "coulomb_apply", "expected v[N,4] for the atoms of the charge stage");
        const auto context = electrostatics_context(cell, pbc, pbc_handling);
        std::vector<double> out;
        if (parameters->electrostatics_hook) {
            // The hook returns full derivatives of E_Coul(p = v).
            auto result = parameters->electrostatics_hook({positions, v, context});
            validate_lsc_electrostatics_result(result, n);
            out = std::move(result.density_gradient);
        } else {
            out = evaluate_direct_electrostatics(positions, v, cell, pbc, context.mode).density_gradient;
        }
        // graph_longrange mixed_periodic slab term, (field_constant/2V) M_z^2 with M_z = sum_i (q_i z_i + d_z,i):
        // its gradient is (field_constant/V) M_z [z_i, 0, 1, 0] (density order [q, dy, dz, dx]).
        if (context.mode == "mixed_periodic" and slab_pbc(pbc)) {
            const double volume = reciprocal_cell(cell, kspace_cutoff).volume;
            double moment = 0.0;
            for (size_t i = 0; i < n; ++i) moment += v[4 * i] * positions[3 * i + 2] + v[4 * i + 2];
            const double k = parameters->electrostatics->field_constant * moment / volume;
            for (size_t i = 0; i < n; ++i) {
                out[4 * i] += k * positions[3 * i + 2];
                out[4 * i + 2] += k;
            }
        }
        return out;
    });
}
