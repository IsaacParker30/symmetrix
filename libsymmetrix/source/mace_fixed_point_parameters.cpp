#include "mace_cuda_packing.hpp"
#include "mace_fixed_point_parameters.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <map>

// FixedPoint packing: the shared backbone arrays (initial node features = node_embedding; channel width a multiple of 32 from 32 to 256),
// then the fixed-point local part and update block. Validated here (the CPU LSC/VQ readers are not used).
namespace {

[[noreturn]] void fp_error(const std::string& message)
{
    throw std::invalid_argument("MACEFixedPointCuda: " + message);
}

void require(bool condition, const std::string& message)
{
    if (not condition) fp_error(message);
}

void put64(LSCCudaParameters& model, const std::string& name, PackedShape shape, std::vector<double> values)
{
    for (double x : values)
        if (not fp_is_finite(x)) fp_error(name + ": expected finite values");
    put(model, name, "float64", std::move(shape), std::move(values));
}

// A per-l square matrix pair (float64 and float32 copies) "name.w64.<l>" / "name.w32.<l>", [C][C], y = x W.
void square_pair(LSCCudaParameters& model, const std::string& name, int l, const std::vector<double>& W, size_t C)
{
    require(W.size() == C * C, name + ": expected a " + std::to_string(C) + " x " + std::to_string(C) + " matrix");
    real(model, name + ".w32." + std::to_string(l), {C, C}, W);
    put64(model, name + ".w64." + std::to_string(l), {C, C}, W);
}

// An exported _linear Cx0e+Cx1o -> Cx0e+Cx1o (no bias) as a w64/w32 pair.
void hidden_linear(LSCCudaParameters& model, const std::string& name, const json& j, size_t C, bool allow_bias = false)
{
    require(j.at("in").size() == 2 and j.at("out").size() == 2 and j.at("in")[0] == C and j.at("in")[1] == C
                and j.at("out")[0] == C and j.at("out")[1] == C,
            name + ": expected a Cx0e+Cx1o -> Cx0e+Cx1o linear map");
    if (not allow_bias)
        for (double b : numbers(j.at("bias"))) require(b == 0.0, name + ": a bias is not supported");
    for (int l = 0; l < 2; ++l) square_pair(model, name, l, numbers(j.at("weights")[l]), C);
}

// An exported _linear Cx0e+Cx1o -> 1x0e+1x1o: the two weight columns [2][C].
std::vector<double> charge_columns(const json& j, size_t C, const std::string& name)
{
    require(j.at("in").size() == 2 and j.at("in")[0] == C and j.at("in")[1] == C and j.at("out").size() == 2
                and j.at("out")[0] == 1 and j.at("out")[1] == 1,
            name + ": expected a Cx0e+Cx1o -> 1x0e+1x1o linear map");
    for (double b : numbers(j.at("bias"))) require(b == 0.0, name + ": a bias is not supported");
    std::vector<double> out;
    for (int l = 0; l < 2; ++l) {
        const auto w = numbers(j.at("weights")[l]);
        require(w.size() == C, name + ": unexpected weight size");
        out.insert(out.end(), w.begin(), w.end());
    }
    return out;
}

std::vector<double> square(const json& value, size_t C, const std::string& name)
{
    auto out = numbers(value);
    require(out.size() == C * C, name + ": expected a " + std::to_string(C) + " x " + std::to_string(C) + " matrix");
    return out;
}

std::vector<double> transpose(const std::vector<double>& W, size_t C)
{
    std::vector<double> out(C * C);
    for (size_t a = 0; a < C; ++a)
        for (size_t b = 0; b < C; ++b) out[b * C + a] = W[a * C + b];
    return out;
}

} // namespace

FixedPointCudaParameters prepare_fixed_point_cuda_parameters(const std::string& filename, const std::string& precision)
{
    if (precision != "float32" and precision != "float32-mixed")
        fp_error("precision must be float32 or float32-mixed");
    std::ifstream stream(filename);
    if (not stream) throw std::runtime_error("MACEFixedPointCuda: cannot open " + filename);
    const auto j = json::parse(stream);
    require(j.value("model_type", std::string()) == "FixedPoint",
            "expected a FixedPoint export (model_type \"FixedPoint\"); found " + j.value("model_type", std::string("none")));
    require(j.value("export_status", std::string()) == "parameters_and_splines", "the export is not runnable");
    const auto& f = j.at("fixed_point");
    require(f.at("format_version") == 1, "unsupported fixed_point format_version");
    const size_t C = j.at("num_channels").get<size_t>();
    require(f.at("num_channels").get<size_t>() == C, "fixed_point.num_channels differs from num_channels");
    require(supported_cuda_channels(long(C)), "channel width must be a multiple of 32 from 32 to 256");

    FixedPointCudaParameters out;
    out.arrays = pack_cuda_backbone(j, precision, numbers(j.at("node_embedding")));
    auto& model = out.arrays;
    auto& p = out.model;
    const size_t species = model.num_elements;
    p.num_channels = int(C);
    p.num_species = int(species);

    // Local part.
    require(f.at("charge_baseline") == "local", "only charge_baseline \"local\" is supported");
    const auto& sources = f.at("local_sources");
    require(sources.size() == 2, "expected one charge-source map per interaction layer");
    std::vector<double> source_w, source_scale;
    for (size_t t = 0; t < 2; ++t) {
        const auto w = charge_columns(sources[t].at("linear"), C, "local_sources");
        source_w.insert(source_w.end(), w.begin(), w.end());
        const auto s = numbers(sources[t].at("scale"));
        require(s.size() == species, "local_sources.scale: one value per species");
        source_scale.insert(source_scale.end(), s.begin(), s.end());
    }
    put64(model, "fp.source.w", {2, 2, C}, source_w);
    put64(model, "fp.source.scale", {2, species}, source_scale);
    p.formal_charges = numbers(f.at("formal_charges"));
    require(p.formal_charges.size() == species, "formal_charges: one value per species");
    put64(model, "fp.formal", {species}, p.formal_charges);
    p.fix_monopoles = f.at("fix_monopoles").get<bool>();
    p.mask_to_local_dipoles_only = f.at("mask_to_local_dipoles_only").get<bool>();
    const std::string fixed_value = f.at("fixed_monopole_value");
    require(fixed_value == "formal" or fixed_value == "baseline", "unsupported fixed_monopole_value " + fixed_value);
    p.fixed_monopole_formal = fixed_value == "formal";
    const auto& mixer = f.at("layer_mixer");
    require(mixer.size() == 2, "expected one layer-mixer map per interaction layer");
    for (int t = 0; t < 2; ++t) hidden_linear(model, "fp.mixer_" + std::to_string(t), mixer[t], C);

    // Field features (used from stage 4 on; validated here).
    const auto& ff = f.at("field_features");
    p.widths = numbers(ff.at("widths"));
    p.num_widths = int(p.widths.size());
    p.num_features = ff.at("num_features").get<int>();
    require(p.num_features == 4 * p.num_widths and ff.at("max_l") == 1, "field features must be l <= 1, 4 per width");
    const size_t F = p.num_features;
    p.norms = numbers(ff.at("norms"));
    p.fermi_direction = numbers(ff.at("fermi_direction"));
    p.external_field_matrix = numbers(ff.at("external_field_matrix"));
    p.internal_field_matrix = numbers(ff.at("internal_field_matrix"));
    p.self_interaction_matrix = numbers(ff.at("self_interaction_matrix"));
    require(p.norms.size() == F and p.fermi_direction.size() == F, "field-feature norms/direction: one per feature");
    for (double x : p.norms) require(fp_is_finite(x) and x > 0, "field-feature norms must be positive");
    require(p.external_field_matrix.size() == 4 * F and p.internal_field_matrix.size() == 4 * F
                and p.self_interaction_matrix.size() == 4 * F, "field-feature matrices must be F x 4");
    require(ff.at("node_vector_order") == json({0, 3, 1, 2}), "unsupported field node-vector order");
    require(ff.at("normalisation") == "receiver" and ff.at("pbc_handling") == "mixed_periodic",
            "field features must use receiver normalisation and mixed_periodic");
    p.fermi_level_offset = ff.at("fermi_level_offset");
    p.kspace_cutoff = ff.at("kspace_cutoff");
    p.field_constant = ff.at("field_constant");
    p.include_self_interaction = ff.at("include_self_interaction");
    p.coulomb_include_self_interaction = ff.at("coulomb_include_self_interaction");
    p.density_sigmas = numbers(ff.at("density_basis").at("sigmas"));
    p.density_a = numbers(ff.at("density_basis").at("a"));
    p.feature_sigmas = numbers(ff.at("feature_basis").at("sigmas"));
    p.feature_a = numbers(ff.at("feature_basis").at("a"));
    require(p.feature_sigmas.size() == size_t(p.num_widths), "one feature basis width per feature width");
    require(p.feature_a.size() == size_t(2 * p.num_widths), "feature basis amplitudes must be [S][2]");
    require(p.density_sigmas.size() == 1 and p.density_a.size() == 2, "one density basis width (l0, l1 amplitudes)");

    // Update block.
    const auto& up = f.at("update");
    p.update_type = up.at("type");
    require(p.update_type == "OneBodyVariableUpdate" or p.update_type == "OneBodyScaledNonLinearUpdate",
            "unsupported update block " + p.update_type);
    require(up.at("embedding_type") == "BiasedLinearPotentialEmbedding", "unsupported potential embedding");
    p.nonlinear = p.update_type == "OneBodyScaledNonLinearUpdate";
    const std::string nonlinearity = up.at("nonlinearity");
    require(nonlinearity == "none" or (p.nonlinear and nonlinearity == "mlp"), "unsupported update nonlinearity");
    p.has_mlp = nonlinearity == "mlp";
    hidden_linear(model, "fp.node", up.at("node"), C);
    const auto& potential = up.at("potential");
    const auto& select = up.at("select");
    require(potential.size() == species and select.size() == species, "update: one potential/select map per species");
    std::vector<double> Wz, S;
    for (size_t z = 0; z < species; ++z) {
        require(potential[z].at("in") == F and potential[z].at("out") == 4 * C, "update.potential: expected F -> 4C");
        for (double b : numbers(potential[z].at("bias"))) require(b == 0.0, "update.potential: a bias is not supported");
        const auto w = numbers(potential[z].at("weights"));
        require(w.size() == F * 4 * C, "update.potential: unexpected weight size");
        Wz.insert(Wz.end(), w.begin(), w.end());
        const auto s = charge_columns(select[z], C, "update.select");
        S.insert(S.end(), s.begin(), s.end());
    }
    put64(model, "fp.Wz", {species, F, 4 * C}, Wz);
    put64(model, "fp.select", {species, 2, C}, S);
    const auto& modulation = p.nonlinear ? up.at("tp_out") : up.at("out");
    require(modulation.size() == 2, "update: expected an l = 0 and an l = 1 output modulation");
    for (int l = 0; l < 2; ++l) square_pair(model, "fp.R", l, transpose(square(modulation[l], C, "update modulation"), C), C);
    if (not p.nonlinear) {
        const auto& dot = up.at("dot");
        require(dot.size() == 2, "update: expected an l = 0 and an l = 1 dot product");
        std::array<std::vector<double>, 2> D;
        for (int l = 0; l < 2; ++l) {
            D[l] = square(dot[l], C, "update.dot");
            square_pair(model, "fp.dot", l, D[l], C);
        }
        // P[z][j][(l, m)][u] = sum_v (W_z e_j)[l, m, v] D_l[v][u]: the dot product of a unit potential.
        std::vector<double> P(species * F * 4 * C, 0.0);
        for (size_t z = 0; z < species; ++z)
            for (size_t k = 0; k < F; ++k)
                for (size_t lm = 0; lm < 4; ++lm) {
                    const auto& Dl = D[lm > 0];
                    const double* w = Wz.data() + (z * F + k) * 4 * C + lm * C;
                    double* out_row = P.data() + (z * F + k) * 4 * C + lm * C;
                    for (size_t v = 0; v < C; ++v)
                        for (size_t u = 0; u < C; ++u) out_row[u] += w[v] * Dl[v * C + u];
                }
        put64(model, "fp.P", {species, F, 4 * C}, P);
    } else {
        const auto& skip = up.at("tp_skip");
        require(skip.at("channels") == C, "update.tp_skip: unexpected channel count");
        // Paths (l1, l2, l3): (0,0,0) and (1,0,1) act on yA = [S0 x0 | S1 x1]; (0,1,1) and (1,1,0) on yB = [S1 x0 | S0 x1].
        std::map<std::array<int, 3>, std::vector<double>> paths;
        for (const auto& path : skip.at("paths")) {
            const std::array<int, 3> l = {path.at("l")[0], path.at("l")[1], path.at("l")[2]};
            require(not paths.contains(l), "update.tp_skip: duplicate path");
            paths[l] = square(path.at("weights"), C, "update.tp_skip");
        }
        for (const auto& [l, W] : paths)
            require(l == std::array<int, 3>{0, 0, 0} or l == std::array<int, 3>{1, 1, 0}
                        or l == std::array<int, 3>{0, 1, 1} or l == std::array<int, 3>{1, 0, 1},
                    "update.tp_skip: unsupported path");
        auto path = [&](std::array<int, 3> l) {
            return paths.contains(l) ? paths.at(l) : std::vector<double>(C * C, 0.0);
        };
        square_pair(model, "fp.skipA", 0, path({0, 0, 0}), C);
        square_pair(model, "fp.skipA", 1, path({1, 0, 1}), C);
        square_pair(model, "fp.skipB", 0, path({0, 1, 1}), C);
        square_pair(model, "fp.skipB", 1, path({1, 1, 0}), C);
        const auto scale = numbers(up.at("output_scale"));
        require(scale.size() == species, "update.output_scale: one value per species");
        put64(model, "fp.output_scale", {species}, scale);
        if (p.has_mlp) {
            const auto& layers = up.at("mlp").at("layers");
            require(layers.size() >= 1 and layers.size() <= 6, "update MLP: 1 to 6 layers are supported");
            size_t width = C;
            for (size_t k = 0; k < layers.size(); ++k) {
                const auto& L = layers[k];
                const size_t in = L.at("in"), out_width = L.at("out");
                require(in == width and in <= 256 and out_width <= 256, "update MLP: inconsistent widths (<= 256)");
                require(not L.contains("bias"), "update MLP: e3nn layers have no bias");
                p.mlp_in.push_back(int(in));
                p.mlp_out.push_back(int(out_width));
                p.mlp_activation.push_back(L.at("activation").get<bool>() ? 1 : 0);
                p.mlp_scale.push_back(L.at("scale").get<double>());
                const auto w = numbers(L.at("weights"));
                require(w.size() == in * out_width, "update MLP: unexpected weight size");
                put64(model, "fp.mlp." + std::to_string(k), {in, out_width}, w);
                width = out_width;
            }
            require(width == C and not p.mlp_activation.back(), "update MLP: must end with a linear layer of width C");
        }
    }

    // Electron readout (float64 arrays "fp.el.*"; per-l weights W[in][out], y = x W, as np_linear/np_dense).
    const auto& e = f.at("electron");
    p.include_electron = e.at("include_local_electron_energy").get<bool>();
    p.electron_type = p.include_electron ? e.at("type").get<std::string>() : "none";
    require(p.electron_type == "none" or p.electron_type == "OneBodyMLPFieldReadout"
                or p.electron_type == "SmoothDevReadout", "unsupported electron readout " + p.electron_type);
    // A scalar/vector _linear 1x0e+1x1o -> Cx0e+Cx1o: the two rows [2][C] and the l = 0 bias [C].
    auto charge_rows = [&](const json& j, const std::string& name, std::vector<double>& bias) {
        require(j.at("in").size() == 2 and j.at("in")[0] == 1 and j.at("in")[1] == 1 and j.at("out").size() == 2
                    and j.at("out")[0] == C and j.at("out")[1] == C,
                name + ": expected a 1x0e+1x1o -> Cx0e+Cx1o linear map");
        std::vector<double> out;
        for (int l = 0; l < 2; ++l) {
            const auto w = numbers(j.at("weights")[l]);
            require(w.size() == C, name + ": unexpected weight size");
            out.insert(out.end(), w.begin(), w.end());
        }
        bias = numbers(j.at("bias"));
        if (bias.empty()) bias.assign(C, 0.0);
        require(bias.size() == C, name + ": unexpected bias size");
        return out;
    };
    auto electron_mlp = [&](const json& layers, size_t in_width) {
        require(layers.size() >= 1 and layers.size() <= 6, "electron MLP: 1 to 6 layers are supported");
        size_t width = in_width;
        for (size_t k = 0; k < layers.size(); ++k) {
            const auto& L = layers[k];
            const size_t in = L.at("in"), out_width = L.at("out");
            const size_t limit = size_t(fixed_point_electron_width(long(C)));
            require(in == width and in <= limit and out_width <= limit,
                    "electron MLP: inconsistent widths (<= " + std::to_string(limit) + ")");
            p.el_mlp_in.push_back(int(in));
            p.el_mlp_out.push_back(int(out_width));
            p.el_mlp_activation.push_back(L.at("activation").get<bool>() ? 1 : 0);
            p.el_mlp_scale.push_back(L.at("scale").get<double>());
            const auto w = numbers(L.at("weights"));
            require(w.size() == in * out_width, "electron MLP: unexpected weight size");
            put64(model, "fp.el.mlp." + std::to_string(k), {in, out_width}, w);
            std::vector<double> bias(out_width, 0.0);
            if (L.contains("bias")) bias = numbers(L.at("bias"));
            require(bias.size() == out_width, "electron MLP: unexpected bias size");
            put64(model, "fp.el.mlp_bias." + std::to_string(k), {out_width}, bias);
            width = out_width;
        }
        require(width == 1 and not p.el_mlp_activation.back(), "electron MLP: must end with a linear layer of width 1");
    };
    if (p.electron_type == "OneBodyMLPFieldReadout") {
        std::vector<double> bias;
        put64(model, "fp.el.q", {2, C}, charge_rows(e.at("q"), "electron.q", bias));
        put64(model, "fp.el.q_bias", {C}, bias);
        const auto& v = e.at("v");
        require(v.at("in") == F and v.at("out") == 4 * C, "electron.v: expected F -> 4C");
        put64(model, "fp.el.v", {F, 4 * C}, numbers(v.at("weights")));
        auto vb = numbers(v.at("bias"));
        if (vb.empty()) vb.assign(4 * C, 0.0);
        require(vb.size() == 4 * C, "electron.v: unexpected bias size");
        put64(model, "fp.el.v_bias", {4 * C}, vb);
        for (const std::string name : {"dot_q", "dot_v"}) {
            require(e.at(name).size() == 2, "electron." + name + ": expected l = 0 and l = 1 matrices");
            std::vector<double> D;
            for (int l = 0; l < 2; ++l) {
                const auto w = square(e.at(name)[l], C, "electron." + name);
                D.insert(D.end(), w.begin(), w.end());
            }
            put64(model, "fp.el." + name, {2, C, C}, D);
        }
        electron_mlp(e.at("mlp").at("layers"), C);
    } else if (p.electron_type == "SmoothDevReadout") {
        std::vector<double> unused;
        put64(model, "fp.el.up_q", {2, C}, charge_rows(e.at("linear_up_q"), "electron.linear_up_q", unused));
        const auto& nf = e.at("linear_nf");
        require(nf.at("in").size() == 2 and nf.at("out").size() == 2 and nf.at("in")[0] == C and nf.at("in")[1] == C
                    and nf.at("out")[0] == C and nf.at("out")[1] == C, "electron.linear_nf: expected C -> C per l");
        std::vector<double> Wnf;
        for (int l = 0; l < 2; ++l) {
            const auto w = square(nf.at("weights")[l], C, "electron.linear_nf");
            Wnf.insert(Wnf.end(), w.begin(), w.end());
        }
        put64(model, "fp.el.nf", {2, C, C}, Wnf);
        auto nfb = numbers(nf.at("bias"));
        if (nfb.empty()) nfb.assign(C, 0.0);
        require(nfb.size() == C, "electron.linear_nf: unexpected bias size");
        put64(model, "fp.el.nf_bias", {C}, nfb);
        // conv_tp 'uvu' paths as WT[v][u] (out[u] = sum_v W[u][v] y[v]), order 000, 110, 011, 101 (absent: 0).
        const auto& tp = e.at("conv_tp");
        require(tp.at("channels") == C, "electron.conv_tp: unexpected channel count");
        std::map<std::array<int, 3>, std::vector<double>> paths;
        for (const auto& path : tp.at("paths")) {
            const std::array<int, 3> l = {path.at("l")[0], path.at("l")[1], path.at("l")[2]};
            require(not paths.contains(l), "electron.conv_tp: duplicate path");
            require(l == std::array<int, 3>{0, 0, 0} or l == std::array<int, 3>{1, 1, 0}
                        or l == std::array<int, 3>{0, 1, 1} or l == std::array<int, 3>{1, 0, 1},
                    "electron.conv_tp: unsupported path");
            paths[l] = transpose(square(path.at("weights"), C, "electron.conv_tp"), C);
        }
        std::vector<double> T;
        for (const auto& l : {std::array<int, 3>{0, 0, 0}, std::array<int, 3>{1, 1, 0}, std::array<int, 3>{0, 1, 1},
                              std::array<int, 3>{1, 0, 1}}) {
            const auto w = paths.contains(l) ? paths.at(l) : std::vector<double>(C * C, 0.0);
            T.insert(T.end(), w.begin(), w.end());
        }
        put64(model, "fp.el.tp", {4, C, C}, T);
        const auto& sl = e.at("scalar_linear");
        require(sl.at("in").size() == 1 and sl.at("in")[0] == C and sl.at("out").size() == 1 and sl.at("out")[0] == C,
                "electron.scalar_linear: expected Cx0e -> Cx0e");
        put64(model, "fp.el.scalar", {C, C}, square(sl.at("weights")[0], C, "electron.scalar_linear"));
        auto sb = numbers(sl.at("bias"));
        if (sb.empty()) sb.assign(C, 0.0);
        require(sb.size() == C, "electron.scalar_linear: unexpected bias size");
        put64(model, "fp.el.scalar_bias", {C}, sb);
        p.el_has_scale = not e.at("density_scale").is_null();
        std::vector<double> scale(species, 1.0);
        if (p.el_has_scale) scale = numbers(e.at("density_scale"));
        require(scale.size() == species, "electron.density_scale: one value per species");
        put64(model, "fp.el.scale", {species}, scale);
        p.el_gate_epsilon = e.at("gate_epsilon");
        p.el_gate_offset = e.at("gate_offset");
        p.el_scale_clamp = e.at("scale_clamp");
        electron_mlp(e.at("mlp").at("layers"), 2 * C);
    }

    const auto& defaults = f.at("scf_defaults");
    p.num_scf_steps = defaults.at("num_scf_steps");
    p.mixing = defaults.at("mixing");
    p.scf_tolerance = defaults.at("tolerance");
    p.constant_charge = defaults.at("constant_charge");
    p.scf_defaults_source = defaults.at("source");
    require(p.mixing > 0 and p.mixing <= 1, "scf_defaults.mixing must satisfy 0 < mixing <= 1");
    require(f.at("pbc_handling") == "mixed_periodic", "only pbc_handling mixed_periodic is supported");
    return out;
}

FixedPointMeshParameters fixed_point_mesh_parameters(const FixedPointParameters& p)
{
    FixedPointMeshParameters m;
    m.field_constant = p.field_constant;
    m.kspace_cutoff = p.kspace_cutoff;
    m.density_sigma = p.density_sigmas.at(0);
    m.density_a = {p.density_a.at(0), p.density_a.at(1)};
    m.feature_sigmas = p.feature_sigmas;
    m.feature_a = p.feature_a;
    m.include_self_interaction = p.include_self_interaction;
    m.self_interaction_matrix = p.self_interaction_matrix;
    m.internal_field_matrix = p.internal_field_matrix;
    m.node_vector_order = {0, 3, 1, 2};  // checked when the JSON is read
    return m;
}
