#include "mace_cuda_packing.hpp"
#include "mace_vq.hpp"
#include "mace_vq_cuda.hpp"

#include <algorithm>
#include <array>
#include <fstream>

// VQ packing: validate through the CPU reader (MACEVQ), then the shared backbone arrays with initial node features
// = node_embedding (formal baseline: no oxidation embedding), then the heads. Linear heads use the backbone's
// linear layout, so the device evaluator calls the same GEMM helpers; the small MLP and the scalars are float64.
// vq.settings = [hardness_max_l, linear_drive, hardness_eps, fermi_level_offset, fix_monopoles, hidden, mid].
LSCCudaParameters prepare_vq_cuda_parameters(const std::string& filename, const std::string& precision)
{
    if (precision != "float32" and precision != "float32-mixed")
        throw std::invalid_argument("MACEVQCuda: precision must be float32 or float32-mixed");
    const MACEVQ validated(filename);
    std::ifstream stream(filename);
    if (not stream) throw std::runtime_error("MACEVQCuda: cannot open " + filename);
    const auto j = json::parse(stream);
    auto model = pack_cuda_backbone(j, precision, numbers(j.at("node_embedding")));
    const auto& vq = j.at("vq");
    const auto& mlp = vq.at("mlp");
    const int hidden = vq.at("hidden"), mid = mlp.at("mid");
    linear(model, "vq.scalars", vq.at("scalars"));
    if (validated.hardness_max_l == 1) linear(model, "vq.w_readout", vq.at("w_readout"));
    if (validated.linear_drive) linear(model, "vq.chi_readout", vq.at("chi_readout"));
    for (const std::string name : {"weights_1", "bias_1", "weights_2", "bias_2"}) {
        auto values = numbers(mlp.at(name));
        const size_t count = values.size();
        put(model, "vq.mlp." + name, "float64", {count}, std::move(values));
    }
    integer(model, "vq.onehot_index", {size_t(model.num_elements)}, vq.at("onehot_index"));
    put(model, "vq.formal_charges", "float64", {size_t(model.num_elements)}, validated.formal_charges);
    // Model default for an empty pbc_handling, as for the CPU evaluator: 0 auto, 1 realspace, 2 pbc, 3 mixed_periodic.
    const std::array<std::string, 4> modes = {"auto", "realspace", "pbc", "mixed_periodic"};
    const auto mode = std::find(modes.begin(), modes.end(), validated.default_pbc_handling);
    if (mode == modes.end()) throw std::invalid_argument("MACEVQCuda: unsupported default_pbc_handling " + validated.default_pbc_handling);
    put(model, "vq.default_pbc_handling", "int32", {1}, std::vector<std::int32_t>{std::int32_t(mode - modes.begin())});
    put(model, "vq.settings", "float64", {7}, std::vector<double>{double(validated.hardness_max_l),
        validated.linear_drive ? 1.0 : 0.0, validated.hardness_eps, validated.fermi_level_offset,
        validated.fix_monopoles ? 1.0 : 0.0, double(hidden), double(mid)});
    return model;
}
