#include "mace_vq.hpp"

#include <cmath>
#include <fstream>
#include <limits>

#include "mace_lsc_backbone.hpp"
#include "mace_lsc_mesh.hpp"
#include "mace_vq_solver.hpp"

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

    // Accumulates d(sum_i G_i)/dH into H_adj (N x 4C), G_i = 1/2 dp_i F_i dp_i + chi_i . dp_i at fixed dp
    // (PLAN.md section 3 item 10; same formulas as the numpy adjoint checked against autograd in stage 3).
    void reverse(int n, const std::vector<double>& dp, const std::vector<double>& a, const std::vector<double>& w,
                 const std::vector<double>& raw, const std::vector<double>& z1, double* H_adj) const
    {
        std::vector<double> gs(long(n) * width, 0.0), gw(long(n) * 3, 0.0);
        #pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            const double* p = dp.data() + 4 * long(i);
            const double dq = p[0];
            const double* wi = w.data() + 3 * long(i);
            const double gb = 0.5 * (p[1] * p[1] + p[2] * p[2] + p[3] * p[3]);
            double ga = 0.5 * dq * dq;
            if (order == 1) {
                ga -= gb * (wi[0] * wi[0] + wi[1] * wi[1] + wi[2] * wi[2]) / (a[i] * a[i]);
                for (int d = 0; d < 3; ++d) gw[3 * long(i) + d] = dq * p[1 + d] + gb * 2.0 * wi[d] / a[i];
            }
            // softplus' = sigmoid, and 1 above torch's threshold 20.
            const double graw[2] = {ga * (raw[2 * i] > 20.0 ? 1.0 : sigmoid(raw[2 * i])),
                                    gb * (raw[2 * i + 1] > 20.0 ? 1.0 : sigmoid(raw[2 * i + 1]))};
            const double* z = z1.data() + long(i) * mid;
            std::vector<double> gz(mid);
            for (int o = 0; o < mid; ++o) {
                const double sz = sigmoid(z[o]);
                gz[o] = (graw[0] * w2[long(o) * 2] + graw[1] * w2[long(o) * 2 + 1]) * sz * (1.0 + z[o] * (1.0 - sz));
            }
            // Back to the scalar inputs (the one-hot inputs have no gradient).
            double* g = gs.data() + long(i) * width;
            for (int k = 0; k < width; ++k) {
                double sum = 0.0;
                for (int o = 0; o < mid; ++o) sum += gz[o] * w1[long(k) * mid + o];
                g[k] = sum;
            }
        }
        scalars.reverse(n, gs.data(), width, H_adj, 4 * C);
        if (order == 1) w_readout.reverse(n, gw.data(), 3, H_adj, 4 * C);
        if (drive) chi.reverse(n, dp.data(), 4, H_adj, 4 * C);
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
    // Set by set_mesh_electrostatics: the solver's operator uses the mesh's energy-only path (density gradient
    // without position gradients or strain); the final density still goes through the full hook.
    std::shared_ptr<LSCCPUMesh> mesh;
    BackboneGraph graph;
    std::vector<double> positions;
    // Per-atom head outputs of the last charge stage (kept for the reverse pass).
    std::vector<double> a, b, w, raw, z1;
    // Last energy evaluation: electrostatics of the final density (energy and full derivatives, reused by the
    // reverse pass), cell, pbc, resolved context, whether the slab correction applies, and the total field
    // (external + slab field (0, 0, c M_z / V)) acting on D(p).
    LSCElectrostaticsResult final_electrostatics;
    std::array<double, 9> energy_cell{};
    std::array<bool, 3> energy_pbc{};
    LSCElectrostaticsContext energy_context;
    bool energy_slab = false;
    std::array<double, 3> external_field{}, total_field{};
    // Warm start: previous solutions and the species list they belong to.
    VQWarmHistory warm;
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
    clear_energy_results();
    has_charge_results = false;
    formal_density.clear();
    hardness.clear();
    drive.clear();
}

void MACEVQ::clear_force_results()
{
    has_force_results = has_stress_results = false;
    forces.clear();
    strain_derivative = {};
    electrostatic_strain_derivative = {};
    virial = {};
    stress = {};
}

void MACEVQ::clear_energy_results()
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

void MACEVQ::set_vq_inputs(std::span<const int> mask, double charge)
{
    vq_errors([&] {
        for (int value : mask) require(value == 0 or value == 1, "fixed_charge_mask", "expected 0 or 1 per atom");
        require(finite_value(charge), "total_charge", "expected a finite number");
        fixed_charge_mask.assign(mask.begin(), mask.end());
        total_charge = charge;
        return 0;
    });
}

void MACEVQ::reset_vq_warm_start()
{
    parameters->warm.clear();
}

void MACEVQ::set_vq_warm_start(std::span<const double> dp, std::span<const int> types)
{
    if (dp.size() != 4 * types.size())
        throw std::invalid_argument("MACEVQ: set_vq_warm_start: expected 4 coefficients per atom");
    for (double value : dp)
        if (not finite_value(value)) throw std::invalid_argument("MACEVQ: set_vq_warm_start: expected finite values");
    parameters->warm.reset(std::vector<double>(dp.begin(), dp.end()), std::vector<int>(types.begin(), types.end()));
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
    parameters->mesh.reset();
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
    parameters->mesh = mesh;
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

void MACEVQ::coulomb_operator(std::span<const double> v, const std::array<double, 9>& cell,
    const std::array<bool, 3>& pbc, const LSCElectrostaticsContext& context, bool slab, std::vector<double>& out) const
{
    const auto& positions = parameters->positions;
    const size_t n = positions.size() / 3;
    if (parameters->mesh) {
        auto result = parameters->mesh->evaluate_energy({positions, v, context});
        require(result.density_gradient.size() == 4 * n, "electrostatics", "mesh density gradient has the wrong size");
        out = std::move(result.density_gradient);
    } else if (parameters->electrostatics_hook) {
        // The hook returns full derivatives of E_Coul(p = v).
        auto result = parameters->electrostatics_hook({positions, v, context});
        validate_lsc_electrostatics_result(result, n);
        out = std::move(result.density_gradient);
    } else {
        out = backbone_direct_electrostatics(*this, parameters->electrostatics.get(), positions, v, cell, pbc,
                                             context.mode).density_gradient;
    }
    // graph_longrange mixed_periodic slab term, (field_constant/2V) M_z^2 with M_z = sum_i (q_i z_i + d_z,i):
    // its gradient is (field_constant/V) M_z [z_i, 0, 1, 0] (density order [q, dy, dz, dx]).
    if (slab) {
        const double volume = reciprocal_cell(cell, kspace_cutoff).volume;
        double moment = 0.0;
        for (size_t i = 0; i < n; ++i) moment += v[4 * i] * positions[3 * i + 2] + v[4 * i + 2];
        const double k = parameters->electrostatics->field_constant * moment / volume;
        for (size_t i = 0; i < n; ++i) {
            out[4 * i] += k * positions[3 * i + 2];
            out[4 * i + 2] += k;
        }
    }
}

std::vector<double> MACEVQ::coulomb_apply(std::span<const double> v, const std::array<double, 9>& cell,
    const std::array<bool, 3>& pbc, const std::string& pbc_handling) const
{
    return vq_errors([&] {
        require(has_charge_results, "stages", "evaluate charges before coulomb_apply (positions of the charge stage)");
        require(v.size() == parameters->positions.size() / 3 * 4, "coulomb_apply",
                "expected v[N,4] for the atoms of the charge stage");
        const auto context = backbone_electrostatics_context(*this, parameters->electrostatics.get(), cell, pbc,
                                                             pbc_handling);
        std::vector<double> out;
        coulomb_operator(v, cell, pbc, context, context.mode == "mixed_periodic" and slab_pbc(pbc), out);
        return out;
    });
}

void MACEVQ::compute_energy(std::span<const int> node_types, std::span<const int> senders,
    std::span<const int> receivers, std::span<const double> edge_vectors, std::span<const double> positions,
    const std::array<double, 9>& cell, const std::array<bool, 3>& pbc, const std::string& pbc_handling,
    const std::array<double, 3>& external_field)
{
    vq_errors([&] {
        for (double value : external_field) require(finite_value(value), "external_field", "expected finite components");
        compute_charges(node_types, senders, receivers, edge_vectors, positions);
        auto& P = *parameters;
        const int n = P.graph.n;
        const size_t m = size_t(n) * 4;
        const auto context = backbone_electrostatics_context(*this, P.electrostatics.get(), cell, pbc, pbc_handling);
        const bool slab = context.mode == "mixed_periodic" and slab_pbc(pbc);
        const bool use_mask = fix_monopoles and not fixed_charge_mask.empty();
        require(not use_mask or fixed_charge_mask.size() == size_t(n), "fixed_charge_mask",
                "expected one entry per atom (set_vq_inputs)");

        // keep: 1 on free coefficients; e: 1 on free monopoles; t: charge to distribute over the free monopoles.
        std::vector<double> keep(m, 1.0), e(m, 0.0), b(m), v_ext(m), Jp0;
        for (int i = 0; i < n; ++i) {
            if (use_mask and fixed_charge_mask[i]) keep[4 * i] = 0.0;
            e[4 * i] = keep[4 * i];
            // v_ext = dE_ext/dp with E_ext = field . (sum_i q_i r_i + sum_i d_i): [E.r_i, E_y, E_z, E_x].
            v_ext[4 * i] = external_field[0] * positions[3 * i] + external_field[1] * positions[3 * i + 1]
                           + external_field[2] * positions[3 * i + 2];
            v_ext[4 * i + 1] = external_field[1];
            v_ext[4 * i + 2] = external_field[2];
            v_ext[4 * i + 3] = external_field[0];
        }
        double t = total_charge;
        for (int i = 0; i < n; ++i) t -= formal_density[4 * i];
        coulomb_operator(formal_density, cell, pbc, context, slab, Jp0);
        for (size_t k = 0; k < m; ++k) b[k] = -keep[k] * (Jp0[k] + v_ext[k] + drive[k]);

        // A v = K (J + F) K v.
        std::vector<double> kv(m), Jv;
        auto apply = [&](const std::vector<double>& v, std::vector<double>& out) {
            for (size_t k = 0; k < m; ++k) kv[k] = keep[k] * v[k];
            coulomb_operator(kv, cell, pbc, context, slab, Jv);
            out.resize(m);
            #pragma omp parallel for
            for (int i = 0; i < n; ++i) {
                const double* f = hardness.data() + 16 * long(i);
                for (int r = 0; r < 4; ++r) {
                    double fv = 0.0;
                    for (int c = 0; c < 4; ++c) fv += f[4 * r + c] * kv[4 * i + c];
                    out[4 * i + r] = keep[4 * i + r] * (Jv[4 * i + r] + fv);
                }
            }
        };
        {
            std::vector<double> signature(keep.begin(), keep.end());
            signature.push_back(t);
            signature.insert(signature.end(), external_field.begin(), external_field.end());
            P.warm.set_problem(std::move(signature));
        }
        std::vector<double> dp;
        if (not (cg_warm_start and P.warm.guess(P.graph.types, cg_extrapolation_order, m, dp))) dp.assign(m, 0.0);
        const auto solve = vq_projected_cg(apply, b, e, keep, t, dp, cg_tol, cg_max_iter);
        for (double value : dp) require(finite_value(value), "delta_density", "nonfinite solution");
        P.warm.push(dp, P.graph.types, cg_extrapolation_order, std::vector<double>(positions.begin(), positions.end()));
        cg_iterations = solve.iterations;
        cg_residual = solve.relative_residual;
        vq_mu = solve.mu;
        fermi_level = solve.mu + fermi_level_offset;

        // Outputs at p = p0 + dp.
        delta_density = dp;
        density_coefficients.resize(m);
        for (size_t k = 0; k < m; ++k) density_coefficients[k] = formal_density[k] + dp[k];
        partial_charges.resize(n);
        partial_dipoles.resize(size_t(n) * 3);
        dipole = {};
        constexpr int cartesian[3] = {3, 1, 2};
        for (int i = 0; i < n; ++i) {
            partial_charges[i] = density_coefficients[4 * i];
            for (int d = 0; d < 3; ++d) {
                partial_dipoles[3 * i + d] = density_coefficients[4 * i + cartesian[d]];
                dipole[d] += partial_charges[i] * positions[3 * i + d] + partial_dipoles[3 * i + d];
            }
        }
        if (P.electrostatics_hook) {
            P.final_electrostatics = P.electrostatics_hook({P.positions, density_coefficients, context});
            validate_lsc_electrostatics_result(P.final_electrostatics, n);
        } else {
            P.final_electrostatics = backbone_direct_electrostatics(*this, P.electrostatics.get(), P.positions,
                                                                    density_coefficients, cell, pbc, context.mode);
        }
        electrostatic_energy = P.final_electrostatics.energy;
        field_energy = external_field[0] * dipole[0] + external_field[1] * dipole[1] + external_field[2] * dipole[2];
        P.total_field = external_field;
        slab_energy = 0.0;
        if (slab) {
            // graph_longrange slab_dipole_correction_energy = field_constant M_z^2 / (2V); its gradient is that of
            // a constant field (0, 0, field_constant M_z / V) on D(p).
            const double slab_field = P.electrostatics->field_constant * dipole[2] / reciprocal_cell(cell, kspace_cutoff).volume;
            slab_energy = 0.5 * slab_field * dipole[2];
            P.total_field[2] += slab_field;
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
        require(finite_value(energy), "energy", "nonfinite prediction");
        P.energy_cell = cell;
        P.energy_pbc = pbc;
        P.energy_context = context;
        P.energy_slab = slab;
        P.external_field = external_field;
        has_energy_results = true;
        return 0;
    });
}

void MACEVQ::compute_energy_forces(std::span<const int> node_types, std::span<const int> senders,
    std::span<const int> receivers, std::span<const double> edge_vectors, std::span<const double> positions,
    const std::array<double, 9>& cell, const std::array<bool, 3>& pbc, const std::string& pbc_handling,
    const std::array<double, 3>& external_field, bool compute_stress)
{
    compute_energy(node_types, senders, receivers, edge_vectors, positions, cell, pbc, pbc_handling, external_field);
    vq_errors([&] {
        auto& P = *parameters;
        const int n = P.graph.n;
        // (a) Electrostatics at fixed p: position gradient and strain derivative of the hook / direct sum.
        std::vector<double> position_adj = P.final_electrostatics.position_gradient;
        electrostatic_strain_derivative = P.final_electrostatics.strain_derivative;
        strain_derivative = electrostatic_strain_derivative;
        // (b) Field terms with the full charges: E_tot . sum_i q_i r_i (E_tot = external + slab field). The slab
        // correction c M_z^2/(2V) also has an explicit 1/V: dE/dstrain_aa = -slab_energy. No LSC slab_shear here:
        // with the full charge this term already equals graph_longrange's sum q_i r_i under strain.
        const auto& field = P.total_field;
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < 3; ++d) {
                const double g = partial_charges[i] * field[d];
                position_adj[3 * i + d] += g;
                for (int a = 0; a < 3; ++a) strain_derivative[3 * a + d] += positions[3 * i + a] * g;
            }
        for (int a = 0; a < 3; ++a) strain_derivative[4 * a] -= slab_energy;
        // (c) Hardness and drive heads at fixed dp, then the backbone.
        std::array<std::vector<double>, 2> H_adj;
        H_adj[1].assign(long(n) * 4 * C, 0.0);
        if (n > 0) P.heads.reverse(n, delta_density, P.a, P.w, P.raw, P.z1, H_adj[1].data());
        std::vector<double> edge_adj;
        backbone_reverse(*this, P.layers, P.graph, H_adj, edge_adj);
        backbone_forces(P.graph, position_adj, edge_adj, cell, compute_stress, strain_derivative,
                        electrostatic_strain_derivative, forces, virial, stress);
        has_force_results = true;
        has_stress_results = compute_stress;
        return 0;
    });
}

std::vector<double> MACEVQ::node_energies() const
{
    return vq_errors([&] {
        require(has_energy_results, "energies", "evaluate the energy before partitioning it");
        const auto& P = *parameters;
        const int n = P.graph.n;
        // Field partition: external field plus half the slab field (the slab energy is quadratic in M_z).
        auto field = P.external_field;
        field[2] += 0.5 * (P.total_field[2] - P.external_field[2]);
        const auto& positions = P.positions;
        const auto& gradient = P.final_electrostatics.density_gradient;
        std::vector<double> out = local_node_energies;
        constexpr int cartesian[3] = {3, 1, 2};
        for (int i = 0; i < n; ++i) {
            const double* p = density_coefficients.data() + 4 * long(i);
            const double* dp = delta_density.data() + 4 * long(i);
            const double* f = hardness.data() + 16 * long(i);
            for (int r = 0; r < 4; ++r) {
                out[i] += 0.5 * p[r] * gradient[4 * long(i) + r];
                double fv = 0.0;
                for (int c = 0; c < 4; ++c) fv += f[4 * r + c] * dp[c];
                out[i] += 0.5 * dp[r] * fv + drive[4 * long(i) + r] * dp[r];
            }
            for (int d = 0; d < 3; ++d) out[i] += field[d] * (p[0] * positions[3 * i + d] + p[cartesian[d]]);
        }
        return out;
    });
}
