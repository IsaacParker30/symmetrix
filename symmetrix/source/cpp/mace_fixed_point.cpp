#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "mace_fixed_point_cuda.hpp"
#include "mace_fixed_point_cuda_mesh.hpp"
#include "mace_fixed_point_parameters.hpp"
#include "mace_lsc_graph_input.hpp"

namespace py = pybind11;

namespace {
using namespace lsc_binding;

py::array fp_numpy(const LSCCudaArray& array)
{
    std::vector<py::ssize_t> shape(array.shape.begin(), array.shape.end());
    py::array out(py::dtype(array.dtype), shape);
    if (array.bytes() > 0) std::memcpy(out.mutable_data(), array.data(), array.bytes());
    return out;
}

py::dict fp_dict(const std::map<std::string, LSCCudaArray>& arrays)
{
    py::dict out;
    for (const auto& [name, array] : arrays) out[py::str(name)] = fp_numpy(array);
    return out;
}

std::vector<float> float_rows(const py::array& input, py::ssize_t n, py::ssize_t width, const char* name)
{
    if (input.ndim() != 2 or input.shape(0) != n or input.shape(1) != width)
        throw py::value_error(std::string("MACEFixedPointCuda: expected ") + name + "[N, 4C]");
    auto values = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(input);
    return std::vector<float>(values.data(), values.data() + values.size());
}

std::array<double, 9> mesh_cell(const py::array& cell)
{
    const auto values = real_array(cell, "cell");
    if (values.size() != 9) throw py::value_error("FixedPointCudaMesh: expected cell[3, 3]");
    std::array<double, 9> out;
    std::copy(values.data(), values.data() + 9, out.begin());
    return out;
}

std::array<bool, 3> mesh_pbc(const py::array& pbc)
{
    auto values = py::array_t<bool, py::array::c_style | py::array::forcecast>::ensure(pbc);
    if (!values or values.size() != 3) throw py::value_error("FixedPointCudaMesh: expected pbc[3]");
    return {values.data()[0], values.data()[1], values.data()[2]};
}

py::array_t<double> rows(const std::vector<double>& values, py::ssize_t n, py::ssize_t width)
{
    py::array_t<double> out({n, width});
    if (!values.empty()) std::copy(values.begin(), values.end(), out.mutable_data());
    return out;
}

py::dict solve_result(const MACEFixedPointCuda& self)
{
    const auto& r = self.result;
    const py::ssize_t n = self.num_nodes;
    py::dict out;
    out["energy"] = r.energy;
    out["local_energy"] = r.local_energy;
    out["electron_energy"] = r.electron_energy;
    out["electrostatic_energy"] = r.electrostatic_energy;
    out["slab_energy"] = r.slab_energy;
    out["field_energy"] = r.field_energy;
    out["density_coefficients"] = rows(r.density, n, 4);
    out["local_density"] = rows(r.local_density, n, 4);
    out["features"] = rows(r.features, n, self.model.num_features);
    out["fermi_level"] = r.fermi_level;
    out["dipole"] = py::array_t<double>(3, r.dipole.data());
    out["ensemble"] = r.ensemble;
    out["status"] = r.status;
    out["start"] = r.start;
    out["warm_order"] = r.warm_order;
    out["start_fallbacks"] = r.start_fallbacks;
    out["converged"] = r.converged;
    out["newton_steps"] = r.newton_steps;
    out["damped_steps"] = r.damped_steps;
    out["backtracks"] = r.backtracks;
    out["gmres_iterations"] = r.gmres_iterations;
    out["residual_norm"] = r.residual_norm;
    out["cold_residual_norm"] = r.cold_residual_norm;
    out["start_residual_norm"] = r.start_residual_norm;
    out["seconds_solve"] = r.seconds_solve;
    out["seconds_energy"] = r.seconds_energy;
    out["solver"] = r.solver;
    out["scf_steps"] = r.scf_steps;
    out["final_avg_abs_change"] = r.final_avg_abs_change;
    return out;
}

py::dict unrolled_history_dict(const MACEFixedPointCuda& self)
{
    FixedPointUnrolledHistory h;
    {
        py::gil_scoped_release release;
        h = self.unrolled_history();
    }
    const py::ssize_t n = self.num_nodes, F = self.model.num_features, steps = h.steps;
    auto array = [](const std::vector<double>& values, std::vector<py::ssize_t> shape) {
        py::array_t<double> out(shape);
        std::copy(values.begin(), values.end(), out.mutable_data());
        return out;
    };
    auto ints = [](const std::vector<int>& values) {
        py::array_t<int> out(py::ssize_t(values.size()));
        std::copy(values.begin(), values.end(), out.mutable_data());
        return out;
    };
    py::dict out;
    out["steps"] = h.steps;
    out["mixing"] = h.mixing;
    out["scf_tolerance"] = h.scf_tolerance;
    out["num_scf_steps"] = h.num_scf_steps;
    out["status"] = h.status;
    out["rho_init"] = array(h.rho_init, {n, 4});
    out["rho_r"] = array(h.rho_r, {steps, n, 4});
    out["features"] = array(h.features, {steps, n, F});
    out["chi"] = h.chi.empty() ? py::array_t<double>(0) : array(h.chi, {steps + 1, n});
    out["chi_total"] = array(h.chi_total, {py::ssize_t(h.chi_total.size())});
    out["mu"] = array(h.mu, {steps});
    out["total_charge"] = array(h.total_charge, {steps});
    out["change"] = array(h.change, {steps});
    out["delta_mu_raw"] = array(h.delta_mu_raw, {steps});
    out["mu_updated"] = ints(h.mu_updated);
    out["clamp_active"] = ints(h.clamp_active);
    out["mu_branch"] = ints(h.mu_branch);
    out["mu_out"] = h.mu_out;
    return out;
}

py::dict force_dict(const MACEFixedPointCuda& self)
{
    const auto& r = self.force_result;
    const py::ssize_t n = self.num_nodes, width = 4 * self.num_channels;
    py::dict out;
    out["forces"] = rows(r.forces, n, 3);
    out["lambda"] = py::array_t<double>(py::ssize_t(r.lambda.size()), r.lambda.data());
    out["dE_dy"] = py::array_t<double>(py::ssize_t(r.dE_dy.size()), r.dE_dy.data());
    out["position_gradient"] = rows(r.position_gradient, n, 3);
    out["H1_adjoint"] = rows(r.H1_adjoint, n, width);
    out["H2_adjoint"] = rows(r.H2_adjoint, n, width);
    out["adjoint_iterations"] = r.adjoint_iterations;
    out["adjoint_converged"] = r.adjoint_converged;
    out["adjoint_residual"] = r.adjoint_residual;
    out["adjoint_refinements"] = r.adjoint_refinements;
    out["zero_norm_channels"] = r.zero_norm_channels;
    out["with_backbone"] = r.with_backbone;
    out["seconds"] = r.seconds;
    return out;
}

std::array<double, 3> field3(const py::array& field)
{
    const auto values = real_array(field, "external_field");
    if (values.size() != 3) throw py::value_error("MACEFixedPointCuda: expected external_field[3]");
    return {values.data()[0], values.data()[1], values.data()[2]};
}

std::vector<double> flat(const py::array& input, const char* name)
{
    const auto values = real_array(input, name);
    return std::vector<double>(values.data(), values.data() + values.size());
}

} // namespace

void bind_mace_fixed_point(py::module_& m)
{
    py::class_<FixedPointParameters>(m, "FixedPointParameters", "Fixed-point model settings from the JSON.")
        .def_readonly("num_channels", &FixedPointParameters::num_channels)
        .def_readonly("num_features", &FixedPointParameters::num_features)
        .def_readonly("num_widths", &FixedPointParameters::num_widths)
        .def_readonly("update_type", &FixedPointParameters::update_type)
        .def_readonly("nonlinear", &FixedPointParameters::nonlinear)
        .def_readonly("has_mlp", &FixedPointParameters::has_mlp)
        .def_readonly("electron_type", &FixedPointParameters::electron_type)
        .def_readonly("include_electron", &FixedPointParameters::include_electron)
        .def_readonly("fix_monopoles", &FixedPointParameters::fix_monopoles)
        .def_readonly("mask_to_local_dipoles_only", &FixedPointParameters::mask_to_local_dipoles_only)
        .def_readonly("fixed_monopole_formal", &FixedPointParameters::fixed_monopole_formal)
        .def_readonly("formal_charges", &FixedPointParameters::formal_charges)
        .def_readonly("widths", &FixedPointParameters::widths)
        .def_readonly("norms", &FixedPointParameters::norms)
        .def_readonly("fermi_direction", &FixedPointParameters::fermi_direction)
        .def_readonly("fermi_level_offset", &FixedPointParameters::fermi_level_offset)
        .def_readonly("kspace_cutoff", &FixedPointParameters::kspace_cutoff)
        .def_readonly("num_scf_steps", &FixedPointParameters::num_scf_steps)
        .def_readonly("mixing", &FixedPointParameters::mixing)
        .def_readonly("scf_tolerance", &FixedPointParameters::scf_tolerance)
        .def_readonly("constant_charge", &FixedPointParameters::constant_charge)
        .def_readonly("scf_defaults_source", &FixedPointParameters::scf_defaults_source);

    py::class_<MACEFixedPointCuda>(m, "MACEFixedPointCuda",
        "FixedPoint (self-consistent field) MACE evaluator on one GPU: the mace-tools FixedPointCore model by Chuck "
        "Witt, Niamh O'Neill and William J Baldwin.")
        .def(py::init<std::string, std::string>(), py::arg("filename"), py::arg("precision") = "float32")
        .def_readonly("precision", &MACEFixedPointCuda::precision)
        .def_readonly("device_name", &MACEFixedPointCuda::device_name)
        .def_readonly("device_id", &MACEFixedPointCuda::device_id)
        .def_readonly("num_elements", &MACEFixedPointCuda::num_elements)
        .def_readonly("num_channels", &MACEFixedPointCuda::num_channels)
        .def_readonly("atomic_numbers", &MACEFixedPointCuda::atomic_numbers)
        .def_readonly("formal_charges", &MACEFixedPointCuda::formal_charges)
        .def_readonly("r_cut", &MACEFixedPointCuda::r_cut)
        .def_readonly("float32_mixed", &MACEFixedPointCuda::float32_mixed)
        .def_readonly("tensor_cores", &MACEFixedPointCuda::tensor_cores)
        .def_readonly("device_parameter_bytes", &MACEFixedPointCuda::device_parameter_bytes)
        .def_readwrite("use_batched_reverse", &MACEFixedPointCuda::use_batched_reverse)
        .def_readwrite("use_compact_first_layer", &MACEFixedPointCuda::use_compact_first_layer)
        .def_readonly("can_compact_first_layer", &MACEFixedPointCuda::can_compact_first_layer)
        .def_readonly("compact_first_forward_calls", &MACEFixedPointCuda::compact_first_forward_calls)
        .def_readonly("model", &MACEFixedPointCuda::model)
        .def_readwrite("head_precision", &MACEFixedPointCuda::head_precision)
        .def_readonly("num_nodes", &MACEFixedPointCuda::num_nodes)
        .def_readonly("num_edges", &MACEFixedPointCuda::num_edges)
        .def_readonly("local_energy", &MACEFixedPointCuda::local_energy)
        .def_readonly("has_local_results", &MACEFixedPointCuda::has_local_results)
        .def_readonly("has_fixed_point_local", &MACEFixedPointCuda::has_fixed_point_local)
        .def_property_readonly("sgemm_calls", &MACEFixedPointCuda::sgemm_calls)
        .def_property_readonly("tensor_core_gemm_calls", &MACEFixedPointCuda::tensor_core_gemm_calls)
        .def_property_readonly("workspace_bytes", &MACEFixedPointCuda::workspace_bytes)
        .def("download_parameter", [](const MACEFixedPointCuda& self, const std::string& name) {
            LSCCudaArray out;
            {
                py::gil_scoped_release release;
                out = self.download_parameter(name);
            }
            return fp_numpy(out);
        }, py::arg("name"))
        .def("set_fixed_charge_mask", [](MACEFixedPointCuda& self, py::array mask) {
            const auto values = indices(mask, "fixed_charge_mask");
            self.set_fixed_charge_mask(values);
        }, py::arg("mask"))
        .def("compute_local", [](MACEFixedPointCuda& self, py::array node_types, py::array edge_index,
                                 py::array edge_vectors) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            py::gil_scoped_release release;
            return self.compute_local(graph.types, graph.senders(), graph.receivers(),
                                      std::span<const double>(graph.vectors.data(), graph.vectors.size()));
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"),
           "Backbone and fixed-point local part (rho0, x, update-block precompute); returns the local energy.")
        .def("compute_local_injected", [](MACEFixedPointCuda& self, py::array node_types, py::array H1, py::array H2) {
            const auto types = indices(node_types, "node_types");
            const py::ssize_t n = py::ssize_t(types.size()), width = 4 * self.num_channels;
            const auto h1 = float_rows(H1, n, width, "H1");
            const auto h2 = float_rows(H2, n, width, "H2");
            py::gil_scoped_release release;
            self.compute_local_injected(types, h1, h2);
        }, py::arg("node_types"), py::arg("H1"), py::arg("H2"),
           "Test entry: the fixed-point local part from given H1/H2 ([N][l][m][channel], rounded to float32).")
        .def("download_local", [](const MACEFixedPointCuda& self, bool diagnostics) {
            std::map<std::string, LSCCudaArray> arrays;
            {
                py::gil_scoped_release release;
                arrays = self.download_local(diagnostics);
            }
            return fp_dict(arrays);
        }, py::arg("diagnostics") = true, "Backbone features ([node][l][m][channel]) and node energies.")
        .def("download_fixed_point_local", [](const MACEFixedPointCuda& self) {
            std::map<std::string, LSCCudaArray> arrays;
            {
                py::gil_scoped_release release;
                arrays = self.download_fixed_point_local();
            }
            return fp_dict(arrays);
        }, "rho0, x, D and the update-block precompute (A, c or A_skip, c_skip, Rs).")
        .def("update_block", [](MACEFixedPointCuda& self, py::array v) {
            const auto values = real_array(v, "v");
            const py::ssize_t n = self.num_nodes, F = self.model.num_features;
            if (values.ndim() != 2 or values.shape(0) != n or values.shape(1) != F)
                throw py::value_error("MACEFixedPointCuda: expected v[N, F]");
            std::vector<double> U, A;
            {
                py::gil_scoped_release release;
                self.update_block(std::span<const double>(values.data(), values.size()), U, A);
            }
            py::array_t<double> u({n, py::ssize_t(4)}), a({n, py::ssize_t(4), F});
            std::copy(U.begin(), U.end(), u.mutable_data());
            std::copy(A.begin(), A.end(), a.mutable_data());
            return py::make_tuple(u, a);
        }, py::arg("v"), "U(x, z, v) [N,4] and A(v) = dU/dv [N,4,F] (masked).")
        // ---- fixed point (stage 5) ----
        .def_readwrite("ensemble", &MACEFixedPointCuda::ensemble)
        .def_readwrite("total_charge", &MACEFixedPointCuda::total_charge)
        .def_readwrite("fermi_level", &MACEFixedPointCuda::fermi_level)
        .def_readwrite("fermi_level_start", &MACEFixedPointCuda::fermi_level_start)
        .def_readwrite("tol", &MACEFixedPointCuda::tol)
        .def_readwrite("krylov_precision", &MACEFixedPointCuda::krylov_precision,
                       "Mesh precision inside the GMRES products: float64 or float32 (float64 residuals and refinement).")
        .def_readwrite("krylov_single_floor", &MACEFixedPointCuda::krylov_single_floor)
        .def_readwrite("update_jacobian_precision", &MACEFixedPointCuda::update_jacobian_precision,
                       "Update-block Jacobian (non-linear family): float32 tangent streams (default) or float64.")
        .def_readwrite("force_gemm_precision", &MACEFixedPointCuda::force_gemm_precision,
                       "Per-node linear maps of the force pass (update-block and mixer reverse): float32 (default) or float64.")
        .def_readwrite("max_adjoint_refinements", &MACEFixedPointCuda::max_adjoint_refinements)
        .def_readwrite("gmres_restart", &MACEFixedPointCuda::gmres_restart)
        .def_readwrite("max_iterations", &MACEFixedPointCuda::max_iterations)
        .def_readwrite("max_newton", &MACEFixedPointCuda::max_newton)
        .def_readwrite("damped_start_steps", &MACEFixedPointCuda::damped_start_steps)
        .def_readwrite("damped_start_mixing", &MACEFixedPointCuda::damped_start_mixing)
        .def_readwrite("mesh_spacing", &MACEFixedPointCuda::mesh_spacing)
        .def_readwrite("mesh_order", &MACEFixedPointCuda::mesh_order)
        .def_readwrite("warm_start", &MACEFixedPointCuda::warm_start)
        .def_readwrite("solver", &MACEFixedPointCuda::solver, "gmres (Newton-GMRES) or unrolled (the mace-tools loop).")
        .def_readwrite("mixing", &MACEFixedPointCuda::mixing, "Unrolled: mixing parameter (NaN: the model default).")
        .def_readwrite("num_scf_steps", &MACEFixedPointCuda::num_scf_steps,
                       "Unrolled: mace-tools num_scf_steps (>= 2; -1: the model default).")
        .def_readwrite("scf_tolerance", &MACEFixedPointCuda::scf_tolerance,
                       "Unrolled: convergence tolerance on the mean |change| (NaN: the model default).")
        .def_readwrite("initial_density", &MACEFixedPointCuda::initial_density, "Unrolled: local_guess or given.")
        .def_readwrite("force_num_steps", &MACEFixedPointCuda::force_num_steps,
                       "Test only: > 0 runs exactly this many mixing steps (no early stop).")
        .def("set_initial_density", [](MACEFixedPointCuda& self, py::array rho) {
            const auto values = flat(rho, "initial density");
            // The size is checked against the atoms at the solve (the ASE front end sets this before the local part).
            if (values.size() % 4 != 0) throw std::invalid_argument("set_initial_density: expected [N, 4]");
            self.set_initial_density(values);
        }, py::arg("rho"), "Unrolled: the start density [N, 4] for initial_density 'given'. It is held constant in the backward pass, "
           "so the forces miss its position dependence (accurate only for a tightly converged loop).")
        .def("unrolled_history", &unrolled_history_dict, "Per-step record of the last unrolled solve (dict).")
        .def_readonly("has_solution", &MACEFixedPointCuda::has_solution)
        .def_property_readonly("result", &solve_result, "Results of the last solve (dict).")
        .def("set_structure", [](MACEFixedPointCuda& self, py::array positions, py::array cell, py::array pbc,
                                 py::array external_field) {
            const auto x = flat(positions, "positions");
            const auto c = mesh_cell(cell);
            const auto p = mesh_pbc(pbc);
            const auto e = field3(external_field);
            py::gil_scoped_release release;
            self.set_structure(x, c, p, e);
        }, py::arg("positions"), py::arg("cell"), py::arg("pbc"), py::arg("external_field"),
           "Positions [N,3], cell [3,3], pbc [3] (T T T or T T F) and the external field [3] for the solver.")
        .def("solve", [](MACEFixedPointCuda& self) {
            {
                py::gil_scoped_release release;
                self.solve();
            }
            return solve_result(self);
        }, "Newton-GMRES fixed point and the energy; returns the result dict.")
        .def("compute_energy", [](MACEFixedPointCuda& self, py::array node_types, py::array edge_index,
                                  py::array edge_vectors, py::array positions, py::array cell, py::array pbc,
                                  py::array external_field) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            const auto x = flat(positions, "positions");
            const auto c = mesh_cell(cell);
            const auto p = mesh_pbc(pbc);
            const auto e = field3(external_field);
            {
                py::gil_scoped_release release;
                self.compute_energy(graph.types, graph.senders(), graph.receivers(),
                                    std::span<const double>(graph.vectors.data(), graph.vectors.size()), x, c, p, e);
            }
            return solve_result(self);
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"), py::arg("positions"),
           py::arg("cell"), py::arg("pbc"), py::arg("external_field"),
           "Backbone, local part, fixed point and energy; returns the result dict.")
        .def_readwrite("adjoint_tol", &MACEFixedPointCuda::adjoint_tol)
        .def_readwrite("warm_start_adjoint", &MACEFixedPointCuda::warm_start_adjoint)
        .def_readwrite("warm_extrapolation_order", &MACEFixedPointCuda::warm_extrapolation_order,
                       "Warm start: < 0 the previous solution; k >= 0 Kolafa ASPC of order k (y and lambda).")
        .def_readwrite("debug_zero_lambda", &MACEFixedPointCuda::debug_zero_lambda)
        .def_readwrite("diagnostics", &MACEFixedPointCuda::diagnostics,
                       "Download per-atom diagnostics (features, dE_dy, position_gradient, H adjoints) each call.")
        .def("set_warm_start", [](MACEFixedPointCuda& self, py::array y, py::array lambda) {
            const auto yy = flat(y, "y");
            const auto ll = flat(lambda, "lambda");
            py::gil_scoped_release release;
            self.set_warm_start(yy, ll);
        }, py::arg("y"), py::arg("lambda_"),
           "Warm start in a new atom order: y = [rho (4N), mu (charge ensemble)], lambda the same size or empty.")
        .def_readonly("has_forces", &MACEFixedPointCuda::has_forces)
        .def_property_readonly("force_result", &force_dict, "Results of the last compute_forces (dict).")
        .def("compute_forces", [](MACEFixedPointCuda& self) {
            {
                py::gil_scoped_release release;
                self.compute_forces();
            }
            return force_dict(self);
        }, "Adjoint forces at the last solution; returns the force dict (forces, lambda, dE_dy, ...).")
        .def("compute_energy_forces", [](MACEFixedPointCuda& self, py::array node_types, py::array edge_index,
                                         py::array edge_vectors, py::array positions, py::array cell, py::array pbc,
                                         py::array external_field) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            const auto x = flat(positions, "positions");
            const auto c = mesh_cell(cell);
            const auto p = mesh_pbc(pbc);
            const auto e = field3(external_field);
            {
                py::gil_scoped_release release;
                self.compute_energy_forces(graph.types, graph.senders(), graph.receivers(),
                                           std::span<const double>(graph.vectors.data(), graph.vectors.size()), x, c,
                                           p, e);
            }
            py::dict out = solve_result(self);
            out["forces"] = rows(self.force_result.forces, self.num_nodes, 3);
            out["adjoint_iterations"] = self.force_result.adjoint_iterations;
            out["adjoint_converged"] = self.force_result.adjoint_converged;
            return out;
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"), py::arg("positions"),
           py::arg("cell"), py::arg("pbc"), py::arg("external_field"),
           "Backbone, local part, fixed point, energy and adjoint forces; returns the result dict with forces.")
        .def("compute_energy_forces_device_graph_test", [](MACEFixedPointCuda& self, py::array node_types,
                                                           py::array edge_index, py::array edge_vectors,
                                                           py::array positions, py::array cell, py::array pbc,
                                                           py::array external_field) {
            const auto graph = graph_input(node_types, edge_index, edge_vectors);
            const auto x = flat(positions, "positions");
            const auto c = mesh_cell(cell);
            const auto p = mesh_pbc(pbc);
            const auto e = field3(external_field);
            {
                py::gil_scoped_release release;
                self.compute_energy_forces_device_graph_test(graph.types, graph.senders(), graph.receivers(),
                    std::span<const double>(graph.vectors.data(), graph.vectors.size()), x, c, p, e);
            }
            py::dict out = solve_result(self);
            out["forces"] = rows(self.force_result.forces, self.num_nodes, 3);
            return out;
        }, py::arg("node_types"), py::arg("edge_index"), py::arg("edge_vectors"), py::arg("positions"),
           py::arg("cell"), py::arg("pbc"), py::arg("external_field"),
           "Test entry: the host graph uploaded to device buffers, then the device-graph path (as the KOKKOS pair).")
        .def("residual", [](MACEFixedPointCuda& self, py::array y) {
            const auto v = flat(y, "y");
            std::vector<double> out;
            {
                py::gil_scoped_release release;
                out = self.residual_host(v);
            }
            return py::array_t<double>(py::ssize_t(out.size()), out.data());
        }, py::arg("y"), "Test entry: r(y), y = [rho (4N), mu (constant charge)]; linearises at y.")
        .def("jacobian_vector", [](MACEFixedPointCuda& self, py::array w) {
            const auto v = flat(w, "w");
            std::vector<double> out;
            {
                py::gil_scoped_release release;
                out = self.jacobian_vector_host(v);
            }
            return py::array_t<double>(py::ssize_t(out.size()), out.data());
        }, py::arg("w"), "Test entry: J w at the last linearisation point.")
        .def("jacobian_transpose_vector", [](MACEFixedPointCuda& self, py::array lam) {
            const auto v = flat(lam, "lambda");
            std::vector<double> out;
            {
                py::gil_scoped_release release;
                out = self.jacobian_transpose_vector_host(v);
            }
            return py::array_t<double>(py::ssize_t(out.size()), out.data());
        }, py::arg("lam"), "Test entry: J^T lambda at the last linearisation point.")
        .def("features", [](MACEFixedPointCuda& self, py::array rho, double mu) {
            const auto r = flat(rho, "rho");
            std::vector<double> out;
            {
                py::gil_scoped_release release;
                out = self.features_host(r, mu);
            }
            return rows(out, self.num_nodes, self.model.num_features);
        }, py::arg("rho"), py::arg("mu"), "Test entry: v(rho, mu) [N, F] (normalised).")
        .def("electron_energies", [](MACEFixedPointCuda& self, py::array rho, py::array v) {
            const auto r = flat(rho, "rho");
            const auto f = flat(v, "v");
            std::vector<double> out;
            {
                py::gil_scoped_release release;
                out = self.electron_energies_host(r, f);
            }
            return py::array_t<double>(py::ssize_t(out.size()), out.data());
        }, py::arg("rho"), py::arg("v"), "Test entry: per-atom local electron energies [N].")
        .def("electrostatics", [](MACEFixedPointCuda& self, py::array rho) {
            const auto r = flat(rho, "rho");
            std::array<double, 3> out;
            {
                py::gil_scoped_release release;
                out = self.electrostatics_host(r);
            }
            return py::make_tuple(out[0], out[1], out[2]);
        }, py::arg("rho"), "Test entry: (Coulomb, slab, external-field) energies of a density.");

    m.def("fixed_point_cuda_mesh_compiled", &fixed_point_cuda_mesh_compiled);
    py::class_<FixedPointCudaMesh>(m, "FixedPointCudaMesh",
        "GPU particle-mesh field-feature operator G of a FixedPoint model (float64): features = G rho, its "
        "transpose and its position derivative. Host test entry points.")
        .def(py::init([](const std::string& filename, double spacing, int order) {
            const auto prepared = prepare_fixed_point_cuda_parameters(filename, "float32");
            return std::make_unique<FixedPointCudaMesh>(fixed_point_mesh_parameters(prepared.model), spacing, order);
        }), py::arg("model_file"), py::arg("mesh_spacing"), py::arg("mesh_order"))
        .def_readonly("spacing", &FixedPointCudaMesh::spacing)
        .def_readonly("order", &FixedPointCudaMesh::order)
        .def_readonly("grid_shape", &FixedPointCudaMesh::grid_shape)
        .def_readonly("device_name", &FixedPointCudaMesh::device_name)
        .def_property_readonly("num_features", &FixedPointCudaMesh::num_features)
        .def("apply", [](FixedPointCudaMesh& self, py::array positions, py::array rho, py::array cell, py::array pbc) {
            const auto x = real_array(positions, "positions");
            const auto r = real_array(rho, "rho");
            const auto c = mesh_cell(cell);
            const auto p = mesh_pbc(pbc);
            const py::ssize_t n = x.size() / 3;
            std::vector<double> out;
            {
                py::gil_scoped_release release;
                out = self.apply_host({x.data(), size_t(x.size())}, {r.data(), size_t(r.size())}, c, p);
            }
            py::array_t<double> result({n, py::ssize_t(self.num_features())});
            std::copy(out.begin(), out.end(), result.mutable_data());
            return result;
        }, py::arg("positions"), py::arg("rho"), py::arg("cell"), py::arg("pbc"), "G rho [N, F] (before the norms).")
        .def("apply_transpose", [](FixedPointCudaMesh& self, py::array positions, py::array w, py::array cell,
                                   py::array pbc) {
            const auto x = real_array(positions, "positions");
            const auto v = real_array(w, "w");
            const auto c = mesh_cell(cell);
            const auto p = mesh_pbc(pbc);
            const py::ssize_t n = x.size() / 3;
            std::vector<double> out;
            {
                py::gil_scoped_release release;
                out = self.apply_transpose_host({x.data(), size_t(x.size())}, {v.data(), size_t(v.size())}, c, p);
            }
            py::array_t<double> result({n, py::ssize_t(4)});
            std::copy(out.begin(), out.end(), result.mutable_data());
            return result;
        }, py::arg("positions"), py::arg("w"), py::arg("cell"), py::arg("pbc"), "G^T w [N, 4].")
        .def("position_vjp", [](FixedPointCudaMesh& self, py::array positions, py::array rho, py::array w,
                                py::array cell, py::array pbc) {
            const auto x = real_array(positions, "positions");
            const auto r = real_array(rho, "rho");
            const auto v = real_array(w, "w");
            const auto c = mesh_cell(cell);
            const auto p = mesh_pbc(pbc);
            const py::ssize_t n = x.size() / 3;
            std::vector<double> out;
            {
                py::gil_scoped_release release;
                out = self.position_vjp_host({x.data(), size_t(x.size())}, {r.data(), size_t(r.size())},
                                             {v.data(), size_t(v.size())}, c, p);
            }
            py::array_t<double> result({n, py::ssize_t(3)});
            std::copy(out.begin(), out.end(), result.mutable_data());
            return result;
        }, py::arg("positions"), py::arg("rho"), py::arg("w"), py::arg("cell"), py::arg("pbc"),
           "d<w, G(R) rho>/dR [N, 3].")
        .def("time", [](FixedPointCudaMesh& self, py::array positions, py::array cell, py::array pbc, int repeats) {
            const auto x = real_array(positions, "positions");
            const auto c = mesh_cell(cell);
            const auto p = mesh_pbc(pbc);
            std::array<double, 3> ms;
            {
                py::gil_scoped_release release;
                ms = self.time_host({x.data(), size_t(x.size())}, c, p, repeats);
            }
            return py::make_tuple(ms[0], ms[1], ms[2]);
        }, py::arg("positions"), py::arg("cell"), py::arg("pbc"), py::arg("repeats"),
           "ms per apply, apply_transpose and position_vjp (device events, fixed geometry).");
}
