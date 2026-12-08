#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "mace_vq.hpp"
#include "mace_vq_cuda.hpp"
#include "mace_lsc_electrostatics_bindings.hpp"
#include "mace_lsc_graph_input.hpp"

namespace py = pybind11;

namespace {
using namespace lsc_binding;

std::array<double, 9> cell_input(const py::array& cell)
{
    if (cell.ndim() != 2 or cell.shape(0) != 3 or cell.shape(1) != 3)
        throw py::value_error("MACEVQ: expected cell[3,3]");
    const auto lattice = real_array(cell, "cell");
    std::array<double, 9> box;
    std::copy_n(lattice.data(), 9, box.begin());
    return box;
}

std::array<bool, 3> pbc_input(const py::array& pbc)
{
    if (pbc.ndim() != 1 or pbc.size() != 3 or pbc.dtype().kind() != 'b')
        throw py::value_error("MACEVQ: expected pbc[3] with boolean dtype");
    const auto periodic = py::array_t<bool, py::array::c_style | py::array::forcecast>::ensure(pbc);
    std::array<bool, 3> flags;
    std::copy_n(periodic.data(), 3, flags.begin());
    return flags;
}

RealArray positions_input(const py::array& positions, py::ssize_t n)
{
    if (positions.ndim() != 2 or positions.shape(0) != n or positions.shape(1) != 3)
        throw py::value_error("MACEVQ: expected positions[N,3]");
    return real_array(positions, "positions");
}

py::array_t<double> per_atom(const std::vector<double>& values, std::vector<py::ssize_t> trailing)
{
    py::ssize_t width = 1;
    for (auto t : trailing) width *= t;
    std::vector<py::ssize_t> shape = {py::ssize_t(values.size()) / width};
    shape.insert(shape.end(), trailing.begin(), trailing.end());
    py::array_t<double> out(shape);
    std::copy(values.begin(), values.end(), out.mutable_data());
    return out;
}
py::array numpy_array(const LSCCudaArray& array)
{
    std::vector<py::ssize_t> shape(array.shape.begin(), array.shape.end());
    py::array out(py::dtype(array.dtype), shape);
    if (array.bytes() > 0) std::memcpy(out.mutable_data(), array.data(), array.bytes());
    return out;
}
} // namespace

void bind_mace_vq(py::module_& m)
{
    auto cls = py::class_<MACEVQ>(m, "MACEVQ",
        "Native VariationalQuadratic (formal charge baseline) MACE evaluator, CPU float64, one process.");
    cls.def(py::init<std::string>(), py::arg("filename"))
        .def_readonly("format_version", &MACEVQ::format_version)
        .def_readonly("model_type", &MACEVQ::model_type)
        .def_readonly("charge_baseline", &MACEVQ::charge_baseline)
        .def_readonly("export_status", &MACEVQ::export_status)
        .def_readonly("head", &MACEVQ::head)
        .def_readonly("num_elements", &MACEVQ::num_elements)
        .def_readonly("source_num_elements", &MACEVQ::source_num_elements)
        .def_readonly("source_element_indices", &MACEVQ::source_element_indices)
        .def_readonly("num_channels", &MACEVQ::num_channels)
        .def_readonly("num_interactions", &MACEVQ::num_interactions)
        .def_readonly("l_max", &MACEVQ::l_max)
        .def_readonly("L_max", &MACEVQ::L_max)
        .def_readonly("feature_layout", &MACEVQ::feature_layout)
        .def_readonly("atomic_numbers", &MACEVQ::atomic_numbers)
        .def_readonly("atomic_energies", &MACEVQ::atomic_energies)
        .def_readonly("formal_charges", &MACEVQ::formal_charges)
        .def_readonly("node_embedding", &MACEVQ::node_embedding)
        .def_readonly("r_cut", &MACEVQ::r_cut)
        .def_readonly("radial_spline_r_min", &MACEVQ::radial_spline_r_min)
        .def_readonly("radial_spline_scale", &MACEVQ::radial_spline_scale)
        .def_readonly("interaction_radial_shapes", &MACEVQ::interaction_radial_shapes)
        .def_readonly("kspace_cutoff", &MACEVQ::kspace_cutoff)
        .def_readonly("density_smearing_width", &MACEVQ::density_smearing_width)
        .def_readonly("include_self_interaction", &MACEVQ::include_self_interaction)
        .def_readonly("default_pbc_handling", &MACEVQ::default_pbc_handling)
        .def_readonly("hardness_max_l", &MACEVQ::hardness_max_l)
        .def_readonly("linear_drive", &MACEVQ::linear_drive)
        .def_readonly("fix_monopoles", &MACEVQ::fix_monopoles)
        .def_readonly("hardness_eps", &MACEVQ::hardness_eps)
        .def_readonly("fermi_level_offset", &MACEVQ::fermi_level_offset)
        .def_property_readonly("energy_readout_weights", &MACEVQ::energy_readout_weights)
        .def_property_readonly("can_evaluate_energy", &MACEVQ::can_evaluate_energy)
        .def_readonly("has_local_results", &MACEVQ::has_local_results)
        .def_readonly("has_charge_results", &MACEVQ::has_charge_results)
        .def_readonly("initial_features", &MACEVQ::initial_features)
        .def_readonly("A0", &MACEVQ::A0)
        .def_readonly("A1", &MACEVQ::A1)
        .def_readonly("M0", &MACEVQ::M0)
        .def_readonly("M1", &MACEVQ::M1)
        .def_readonly("H1", &MACEVQ::H1)
        .def_readonly("H2", &MACEVQ::H2)
        .def_readonly("local_node_energies", &MACEVQ::local_node_energies)
        .def_readonly("layer_node_energies", &MACEVQ::layer_node_energies)
        .def_readonly("local_energy", &MACEVQ::local_energy)
        .def_property_readonly("formal_density", [](const MACEVQ& self) { return per_atom(self.formal_density, {4}); },
            "p0 = [formal charge, 0, 0, 0] per atom [N,4] of the last charge stage.")
        .def_property_readonly("hardness", [](const MACEVQ& self) { return per_atom(self.hardness, {4, 4}); },
            "Hardness F_i [N,4,4] (density order q, dy, dz, dx) of the last charge stage.")
        .def_property_readonly("drive", [](const MACEVQ& self) { return per_atom(self.drive, {4}); },
            "Linear drive chi_i [N,4] (zero without a drive) of the last charge stage.")
        .def("compute_local", [](MACEVQ& self, py::array node_types, py::array edge_index, py::array edge_vectors) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            py::gil_scoped_release release;
            self.compute_local(graph.types, graph.senders(), graph.receivers(),
                               std::span<const double>(graph.vectors.data(), graph.vectors.size()));
            return self.local_energy;
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"),
        "Atomic reference plus local readout energies on a one-process directed graph; no electrostatics.")
        .def("compute_charges", [](MACEVQ& self, py::array node_types, py::array edge_index,
                                   py::array edge_vectors, py::array positions) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            const auto xyz = positions_input(positions, node_types.size());
            py::gil_scoped_release release;
            self.compute_charges(graph.types, graph.senders(), graph.receivers(),
                                 std::span<const double>(graph.vectors.data(), graph.vectors.size()),
                                 std::span<const double>(xyz.data(), xyz.size()));
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"), py::arg("positions"),
        "Local part, p0 and the hardness/drive heads for these positions. No solve.")
        .def("coulomb_apply", [](const MACEVQ& self, const py::array& v, const py::array& cell,
                                 const py::array& pbc, const std::string& mode) {
            if (v.ndim() != 2 or v.shape(1) != 4) throw py::value_error("MACEVQ: expected v[N,4]");
            const auto values = real_array(v, "v");
            const auto box = cell_input(cell);
            const auto flags = pbc_input(pbc);
            std::vector<double> result;
            {
                py::gil_scoped_release release;
                result = self.coulomb_apply({values.data(), size_t(values.size())}, box, flags, mode);
            }
            return per_atom(result, {4});
        }, py::arg("v"), py::arg("cell"), py::arg("pbc"), py::arg("pbc_handling") = "",
        "J v = dE_Coul/dp at p = v [N,4] for the positions of the last charge stage (with the mixed_periodic slab term).")
        .def("set_vq_inputs", [](MACEVQ& self, const py::object& mask, double total_charge) {
            std::vector<int> values;
            if (not mask.is_none()) values = indices(py::array(mask), "fixed_charge_mask");
            self.set_vq_inputs(values, total_charge);
        }, py::arg("fixed_charge_mask"), py::arg("total_charge") = 0.0,
        "Inputs of the next solves: fixed_charge_mask (0/1 per atom, or None/empty = nothing frozen; applied only for "
        "fix_monopoles models) and the total charge (e).")
        .def("reset_vq_warm_start", &MACEVQ::reset_vq_warm_start)
        .def("set_vq_warm_start", [](MACEVQ& self, py::array dp, py::array node_types) {
            const auto values = real_array(dp, "dp");
            const auto types = indices(node_types, "node_types");
            self.set_vq_warm_start(std::span<const double>(values.data(), size_t(values.size())), types);
        }, py::arg("dp"), py::arg("node_types"),
        "Warm start dp [N,4] for the next solve, used if the next species list equals node_types.")
        .def_readonly("total_charge", &MACEVQ::total_charge)
        .def_readonly("fixed_charge_mask", &MACEVQ::fixed_charge_mask)
        .def_readwrite("cg_tol", &MACEVQ::cg_tol, "Stop at |P r| <= cg_tol |P b| (default 1e-6).")
        .def_readwrite("cg_max_iter", &MACEVQ::cg_max_iter)
        .def_readwrite("cg_warm_start", &MACEVQ::cg_warm_start)
        .def_readwrite("cg_extrapolation_order", &MACEVQ::cg_extrapolation_order,
                       "Warm start: < 0 the previous dp; k >= 0 Kolafa ASPC of order k over the last k + 2 solves.")
        .def("compute_energy", [](MACEVQ& self, py::array node_types, py::array edge_index, py::array edge_vectors,
                                  py::array positions, py::array cell, py::array pbc, const std::string& pbc_handling,
                                  const std::array<double, 3>& external_field) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            const auto xyz = positions_input(positions, node_types.size());
            const auto box = cell_input(cell);
            const auto flags = pbc_input(pbc);
            py::gil_scoped_release release;
            self.compute_energy(graph.types, graph.senders(), graph.receivers(),
                                std::span<const double>(graph.vectors.data(), graph.vectors.size()),
                                std::span<const double>(xyz.data(), xyz.size()), box, flags, pbc_handling, external_field);
            return self.energy;
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"), py::arg("positions"),
        py::arg("cell"), py::arg("pbc"), py::arg("pbc_handling") = "",
        py::arg("external_field") = std::array<double, 3>{0, 0, 0},
        "Charges stage, constant-charge solve and total energy (eV).")
        .def("compute_energy_forces", [](MACEVQ& self, py::array node_types, py::array edge_index,
                                         py::array edge_vectors, py::array positions, py::array cell, py::array pbc,
                                         const std::string& pbc_handling, const std::array<double, 3>& external_field,
                                         bool compute_stress) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            const auto xyz = positions_input(positions, node_types.size());
            const auto box = cell_input(cell);
            const auto flags = pbc_input(pbc);
            py::gil_scoped_release release;
            self.compute_energy_forces(graph.types, graph.senders(), graph.receivers(),
                                       std::span<const double>(graph.vectors.data(), graph.vectors.size()),
                                       std::span<const double>(xyz.data(), xyz.size()), box, flags, pbc_handling,
                                       external_field, compute_stress);
            return self.energy;
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"), py::arg("positions"),
        py::arg("cell"), py::arg("pbc"), py::arg("pbc_handling") = "",
        py::arg("external_field") = std::array<double, 3>{0, 0, 0}, py::arg("compute_stress") = false,
        "Energy (eV) and Hellmann-Feynman forces; optionally ASE-order stress for a nonsingular cell.")
        .def_property_readonly("forces", [](const MACEVQ& self) { return per_atom(self.forces, {3}); },
            "Forces [N,3] (eV/A) of the last compute_energy_forces.")
        .def_readonly("strain_derivative", &MACEVQ::strain_derivative)
        .def_readonly("electrostatic_strain_derivative", &MACEVQ::electrostatic_strain_derivative)
        .def_readonly("virial", &MACEVQ::virial)
        .def_readonly("stress", &MACEVQ::stress)
        .def_readonly("has_force_results", &MACEVQ::has_force_results)
        .def_readonly("has_stress_results", &MACEVQ::has_stress_results)
        .def("download_node_energies", [](const MACEVQ& self) {
            std::vector<double> values;
            {
                py::gil_scoped_release release;
                values = self.node_energies();
            }
            py::array_t<double> out(values.size());
            std::copy(values.begin(), values.end(), out.mutable_data());
            return out;
        }, "Per-atom partition of the total energy (sums to energy).")
        .def_readonly("energy", &MACEVQ::energy)
        .def_readonly("electrostatic_energy", &MACEVQ::electrostatic_energy)
        .def_readonly("slab_energy", &MACEVQ::slab_energy)
        .def_readonly("field_energy", &MACEVQ::field_energy)
        .def_readonly("hardness_energy", &MACEVQ::hardness_energy)
        .def_readonly("has_energy_results", &MACEVQ::has_energy_results)
        .def_property_readonly("density_coefficients",
            [](const MACEVQ& self) { return per_atom(self.density_coefficients, {4}); }, "p = p0 + dp [N,4].")
        .def_property_readonly("delta_density",
            [](const MACEVQ& self) { return per_atom(self.delta_density, {4}); }, "dp [N,4].")
        .def_readonly("partial_charges", &MACEVQ::partial_charges)
        .def_property_readonly("partial_dipoles",
            [](const MACEVQ& self) { return per_atom(self.partial_dipoles, {3}); }, "Atomic dipoles [N,3] (xyz).")
        .def_readonly("dipole", &MACEVQ::dipole)
        .def_readonly("vq_mu", &MACEVQ::vq_mu)
        .def_readonly("fermi_level", &MACEVQ::fermi_level)
        .def_readonly("cg_iterations", &MACEVQ::cg_iterations)
        .def_readonly("cg_residual", &MACEVQ::cg_residual)
        .def_property_readonly("has_electrostatics_hook", &MACEVQ::has_electrostatics_hook)
        .def("set_mesh_electrostatics", &MACEVQ::set_mesh_electrostatics, py::arg("spacing") = .7, py::arg("order") = 8,
             "Use the native CPU mesh for the Coulomb operator, energy and derivatives (periodic cells and slabs).")
        .def("set_electrostatics_hook", [](MACEVQ& self, const py::object& callback) {
            self.set_electrostatics_hook(electrostatics_python_hook(callback));
        }, py::arg("callback"),
        "Replace electrostatics with callback(request)->result (full derivatives, as for MACELSC); None restores direct.")
        .def("evaluate_direct_electrostatics", [](const MACEVQ& self, py::array positions, py::array density,
                                                  py::array cell, py::array pbc, const std::string& mode) {
            if (density.ndim() != 2 or density.shape(1) != 4)
                throw py::value_error("MACEVQ: expected density[N,4]");
            const auto xyz = positions_input(positions, density.shape(0));
            const auto rho = real_array(density, "density");
            const auto box = cell_input(cell);
            const auto flags = pbc_input(pbc);
            LSCElectrostaticsResult result;
            {
                py::gil_scoped_release release;
                result = self.evaluate_direct_electrostatics({xyz.data(), size_t(xyz.size())},
                                                             {rho.data(), size_t(rho.size())}, box, flags, mode);
            }
            return electrostatics_result(result, size_t(positions.shape(0)));
        }, py::arg("positions"), py::arg("density_coefficients"), py::arg("cell"), py::arg("pbc"),
        py::arg("pbc_handling") = "",
        "Direct electrostatic energy and gradients at fixed density, without changing model state or using a hook.");

    // GPU evaluator: same calls and outputs as MACEVQ (float32 or float32-mixed network, float64 solve).
    auto gpu = py::class_<MACEVQCuda>(m, "MACEVQCuda",
        "VariationalQuadratic (formal charge baseline) MACE evaluator on one GPU; outputs as MACEVQ.");
    gpu.def(py::init<std::string, std::string>(), py::arg("filename"), py::arg("precision") = "float32")
        .def_readonly("precision", &MACEVQCuda::precision)
        .def_readonly("device_name", &MACEVQCuda::device_name)
        .def_readonly("device_id", &MACEVQCuda::device_id)
        .def_readonly("num_elements", &MACEVQCuda::num_elements)
        .def_readonly("num_channels", &MACEVQCuda::num_channels)
        .def_readonly("atomic_numbers", &MACEVQCuda::atomic_numbers)
        .def_readonly("formal_charges", &MACEVQCuda::formal_charges)
        .def_readonly("r_cut", &MACEVQCuda::r_cut)
        .def_readonly("float32_mixed", &MACEVQCuda::float32_mixed)
        .def_readonly("tensor_cores", &MACEVQCuda::tensor_cores)
        .def_readonly("device_parameter_bytes", &MACEVQCuda::device_parameter_bytes)
        .def_readwrite("use_batched_reverse", &MACEVQCuda::use_batched_reverse)
        .def_readwrite("use_compact_first_layer", &MACEVQCuda::use_compact_first_layer)
        .def_readonly("can_compact_first_layer", &MACEVQCuda::can_compact_first_layer)
        .def_readonly("hardness_max_l", &MACEVQCuda::hardness_max_l)
        .def_readonly("linear_drive", &MACEVQCuda::linear_drive)
        .def_readonly("fix_monopoles", &MACEVQCuda::fix_monopoles)
        .def_readonly("hardness_eps", &MACEVQCuda::hardness_eps)
        .def_readonly("fermi_level_offset", &MACEVQCuda::fermi_level_offset)
        .def_readonly("default_pbc_handling", &MACEVQCuda::default_pbc_handling)
        .def_readonly("num_nodes", &MACEVQCuda::num_nodes)
        .def_readonly("num_edges", &MACEVQCuda::num_edges)
        .def_property_readonly("sgemm_calls", &MACEVQCuda::sgemm_calls)
        .def_property_readonly("tensor_core_gemm_calls", &MACEVQCuda::tensor_core_gemm_calls)
        .def_property_readonly("workspace_bytes", &MACEVQCuda::workspace_bytes)
        .def("download_parameter", [](const MACEVQCuda& self, const std::string& name) {
            LSCCudaArray out;
            {
                py::gil_scoped_release release;
                out = self.download_parameter(name);
            }
            return numpy_array(out);
        }, py::arg("name"))
        .def_readonly("has_local_results", &MACEVQCuda::has_local_results)
        .def_readonly("has_charge_results", &MACEVQCuda::has_charge_results)
        .def_readonly("local_energy", &MACEVQCuda::local_energy)
        .def("download_local", [](const MACEVQCuda& self, bool diagnostics) {
            std::map<std::string, LSCCudaArray> arrays;
            {
                py::gil_scoped_release release;
                arrays = self.download_local(diagnostics);
            }
            py::dict out;
            for (const auto& [name, array] : arrays) out[py::str(name)] = numpy_array(array);
            return out;
        }, py::arg("diagnostics") = true, "Local features ([node][l][m][channel]) and node energies.")
        .def_property_readonly("formal_density", [](const MACEVQCuda& self) { return per_atom(self.formal_density, {4}); })
        .def_property_readonly("hardness", [](const MACEVQCuda& self) { return per_atom(self.hardness, {4, 4}); })
        .def_property_readonly("drive", [](const MACEVQCuda& self) { return per_atom(self.drive, {4}); })
        .def("compute_local", [](MACEVQCuda& self, py::array node_types, py::array edge_index, py::array edge_vectors) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            py::gil_scoped_release release;
            return self.compute_local(graph.types, graph.senders(), graph.receivers(),
                                      std::span<const double>(graph.vectors.data(), graph.vectors.size()));
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"))
        .def("compute_charges", [](MACEVQCuda& self, py::array node_types, py::array edge_index,
                                   py::array edge_vectors, py::array positions) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            const auto xyz = positions_input(positions, node_types.size());
            py::gil_scoped_release release;
            self.compute_charges(graph.types, graph.senders(), graph.receivers(),
                                 std::span<const double>(graph.vectors.data(), graph.vectors.size()),
                                 std::span<const double>(xyz.data(), xyz.size()));
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"), py::arg("positions"))
        .def("coulomb_apply", [](MACEVQCuda& self, const py::array& v, const py::array& cell,
                                 const py::array& pbc, const std::string& mode) {
            if (v.ndim() != 2 or v.shape(1) != 4) throw py::value_error("MACEVQCuda: expected v[N,4]");
            const auto values = real_array(v, "v");
            const auto box = cell_input(cell);
            const auto flags = pbc_input(pbc);
            std::vector<double> result;
            {
                py::gil_scoped_release release;
                result = self.coulomb_apply({values.data(), size_t(values.size())}, box, flags, mode);
            }
            return per_atom(result, {4});
        }, py::arg("v"), py::arg("cell"), py::arg("pbc"), py::arg("pbc_handling") = "")
        .def("set_vq_inputs", [](MACEVQCuda& self, const py::object& mask, double total_charge) {
            std::vector<int> values;
            if (not mask.is_none()) values = indices(py::array(mask), "fixed_charge_mask");
            self.set_vq_inputs(values, total_charge);
        }, py::arg("fixed_charge_mask"), py::arg("total_charge") = 0.0)
        .def("reset_vq_warm_start", &MACEVQCuda::reset_vq_warm_start)
        .def("set_vq_warm_start", [](MACEVQCuda& self, py::array dp, py::array node_types) {
            const auto values = real_array(dp, "dp");
            const auto types = indices(node_types, "node_types");
            self.set_vq_warm_start(std::span<const double>(values.data(), size_t(values.size())), types);
        }, py::arg("dp"), py::arg("node_types"),
        "Warm start dp [N,4] for the next solve, used if the next species list equals node_types.")
        .def_readonly("total_charge", &MACEVQCuda::total_charge)
        .def_readonly("fixed_charge_mask", &MACEVQCuda::fixed_charge_mask)
        .def_readwrite("cg_tol", &MACEVQCuda::cg_tol)
        .def_readwrite("cg_max_iter", &MACEVQCuda::cg_max_iter)
        .def_readwrite("cg_warm_start", &MACEVQCuda::cg_warm_start)
        .def_readwrite("cg_extrapolation_order", &MACEVQCuda::cg_extrapolation_order)
        .def_readwrite("cg_preconditioner", &MACEVQCuda::cg_preconditioner,
                       "'none', 'block_jacobi' or 'two_level' (coarse plane-wave correction).")
        .def_readwrite("cg_coarse_waves", &MACEVQCuda::cg_coarse_waves)
        .def_readwrite("cg_coarse_float32", &MACEVQCuda::cg_coarse_float32)
        .def_readwrite("cg_device_loop", &MACEVQCuda::cg_device_loop)
        .def_readwrite("cg_device_loop_min_atoms", &MACEVQCuda::cg_device_loop_min_atoms)
        .def_readwrite("cg_coarse_rebuild_every", &MACEVQCuda::cg_coarse_rebuild_every)
        .def_readonly("coarse_builds", &MACEVQCuda::coarse_builds)
        .def_readonly("coarse_columns", &MACEVQCuda::coarse_columns)
        .def_readonly("preconditioner_fallbacks", &MACEVQCuda::preconditioner_fallbacks)
        .def_readonly("coarse_adaptive_rebuilds", &MACEVQCuda::coarse_adaptive_rebuilds)
        .def_readonly("coarse_relabel_rebuilds", &MACEVQCuda::coarse_relabel_rebuilds)
        .def("compute_energy", [](MACEVQCuda& self, py::array node_types, py::array edge_index, py::array edge_vectors,
                                  py::array positions, py::array cell, py::array pbc, const std::string& pbc_handling,
                                  const std::array<double, 3>& external_field) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            const auto xyz = positions_input(positions, node_types.size());
            const auto box = cell_input(cell);
            const auto flags = pbc_input(pbc);
            py::gil_scoped_release release;
            self.compute_energy(graph.types, graph.senders(), graph.receivers(),
                                std::span<const double>(graph.vectors.data(), graph.vectors.size()),
                                std::span<const double>(xyz.data(), xyz.size()), box, flags, pbc_handling, external_field);
            return self.energy;
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"), py::arg("positions"),
        py::arg("cell"), py::arg("pbc"), py::arg("pbc_handling") = "",
        py::arg("external_field") = std::array<double, 3>{0, 0, 0})
        .def("compute_energy_forces", [](MACEVQCuda& self, py::array node_types, py::array edge_index,
                                         py::array edge_vectors, py::array positions, py::array cell, py::array pbc,
                                         const std::string& pbc_handling, const std::array<double, 3>& external_field,
                                         bool compute_stress) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            const auto xyz = positions_input(positions, node_types.size());
            const auto box = cell_input(cell);
            const auto flags = pbc_input(pbc);
            py::gil_scoped_release release;
            self.compute_energy_forces(graph.types, graph.senders(), graph.receivers(),
                                       std::span<const double>(graph.vectors.data(), graph.vectors.size()),
                                       std::span<const double>(xyz.data(), xyz.size()), box, flags, pbc_handling,
                                       external_field, compute_stress);
            return self.energy;
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"), py::arg("positions"),
        py::arg("cell"), py::arg("pbc"), py::arg("pbc_handling") = "",
        py::arg("external_field") = std::array<double, 3>{0, 0, 0}, py::arg("compute_stress") = false)
        .def_property_readonly("forces", [](const MACEVQCuda& self) { return per_atom(self.forces, {3}); })
        .def_readonly("strain_derivative", &MACEVQCuda::strain_derivative)
        .def_readonly("virial", &MACEVQCuda::virial)
        .def_readonly("stress", &MACEVQCuda::stress)
        .def_readonly("has_force_results", &MACEVQCuda::has_force_results)
        .def_readonly("has_stress_results", &MACEVQCuda::has_stress_results)
        .def("download_node_energies", [](MACEVQCuda& self) {
            std::vector<double> values;
            {
                py::gil_scoped_release release;
                values = self.node_energies();
            }
            py::array_t<double> out(values.size());
            std::copy(values.begin(), values.end(), out.mutable_data());
            return out;
        }, "Per-atom partition of the total energy (sums to energy).")
        .def_readonly("energy", &MACEVQCuda::energy)
        .def_readonly("electrostatic_energy", &MACEVQCuda::electrostatic_energy)
        .def_readonly("slab_energy", &MACEVQCuda::slab_energy)
        .def_readonly("field_energy", &MACEVQCuda::field_energy)
        .def_readonly("hardness_energy", &MACEVQCuda::hardness_energy)
        .def_readonly("has_energy_results", &MACEVQCuda::has_energy_results)
        .def_property_readonly("density_coefficients",
            [](const MACEVQCuda& self) { return per_atom(self.density_coefficients, {4}); })
        .def_property_readonly("delta_density", [](const MACEVQCuda& self) { return per_atom(self.delta_density, {4}); })
        .def_property_readonly("partial_charges", [](const MACEVQCuda& self) { return per_atom(self.partial_charges, {}); })
        .def_property_readonly("partial_dipoles", [](const MACEVQCuda& self) { return per_atom(self.partial_dipoles, {3}); })
        .def_readonly("dipole", &MACEVQCuda::dipole)
        .def_readonly("vq_mu", &MACEVQCuda::vq_mu)
        .def_readonly("fermi_level", &MACEVQCuda::fermi_level)
        .def_readonly("cg_iterations", &MACEVQCuda::cg_iterations)
        .def_readonly("cg_residual", &MACEVQCuda::cg_residual)
        .def_property_readonly("has_electrostatics_hook", &MACEVQCuda::has_electrostatics_hook)
        .def("set_mesh_electrostatics", &MACEVQCuda::set_mesh_electrostatics, py::arg("spacing") = .7,
             py::arg("order") = 8, "Use the native CUDA mesh (periodic cells and slabs).")
        .def("set_electrostatics_hook", [](MACEVQCuda& self, const py::object& callback) {
            self.set_electrostatics_host_hook(electrostatics_python_hook(callback));
        }, py::arg("callback"),
        "Host callback(request)->result for electrostatics (copies device buffers); None restores direct sums.");
}
