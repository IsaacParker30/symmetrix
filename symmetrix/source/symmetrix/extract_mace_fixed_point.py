"""FixedPoint (self-consistent field) MACE parameters and splines (mace-tools ``FixedPointCore``).

The model is the mace-tools FixedPointCore model by Chuck Witt, Niamh O'Neill and William J Baldwin. The backbone,
radial splines, energy readouts and electrostatic energy are exported exactly as for the LSC and VariationalQuadratic
models (shared helpers in ``extract_mace_common``). The FixedPoint model adds:

* a local (field-independent) density rho0 from the per-layer charge-source maps,
* a layer mixer x = sum_t L_t(H_t),
* an on-site update block U(x_i, z_i, v_i) that maps the 4 * n_widths field features v_i of an atom to a correction of
  its 4 density coefficients [q, p_y, p_z, p_x], solved self-consistently by the evaluator,
* the field-feature constants (Gaussian bases, norms, external-field and Fermi-level projections),
* an optional local electron energy read out after the solve.

Supported (the exporter refuses anything else, naming the block):
  update     OneBodyVariableUpdate (affine) or OneBodyScaledNonLinearUpdate, with BiasedLinearPotentialEmbedding and
             NoNonLinearity or (scaled update only) MLPNonLinearity
  electron   OneBodyMLPFieldReadout or SmoothDevReadout (with ZeroOffsetScalarNormReadout), or no electron energy
  channels   any multiple of 32 from 32 to 256 (Cx0e+Cx1o), density and feature max_l 1, receiver normalisation,
             mixed_periodic

Conventions of the JSON ``fixed_point`` section:
  * Hidden features (H1, H2, x and every hidden intermediate) use the Symmetrix layout [l][m][channel].
  * Density 4-vectors are [q, p_y, p_z, p_x] (e3nn 1x0e+1x1o order).
  * Field-feature vectors (4 * n_widths per atom) keep the mace-tools order: [l0 sigma_1 .. l0 sigma_S,
    l1 sigma_1 (y, z, x), .., l1 sigma_S (y, z, x)] (= e3nn order of the potential irreps Sx0e+Sx1o).
  * Dense maps are stored row-major as [in][out]: y = x W (+ b).
  * Per-species arrays follow the exported species order (``atomic_numbers``).

The numpy functions at the end evaluate the update block, its Jacobian and the electron readout from the JSON alone; the
exporter checks them against the torch modules, and the Python reference harness of the port uses them too.
"""

import math

import numpy as np
import torch

from .extract_mace_common import (
    _backbone_parameters_and_splines,
    _export_header,
    _require,
    _require_type,
    _validate_backbone,
)

with torch.serialization.safe_globals([slice]):
    from e3nn.o3 import Irreps

# the CUDA backbone instantiates every multiple of 32 from 32 to 256 (supported_cuda_channels, mace_lsc_cuda.hpp)
SUPPORTED_CHANNELS = tuple(range(32, 257, 32))
DEFAULT_SCF_SETTINGS = {
    "num_scf_steps": 200,
    "mixing": 0.1,
    "tolerance": 1e-7,
    "constant_charge": True,
    "initial_density": "local_guess",
    "source": "exporter default (the mace-tools training stage-3 loop; not stored in the model, not the mace-tools library defaults 100 / 0.25 / 1e-6)",
}
# Constants of SmoothDevReadout (mace-tools field_blocks.py), asserted against the module in _check_smooth_dev_constants.
SMOOTH_DEV_GATE_EPSILON = 1e-10
SMOOTH_DEV_GATE_OFFSET = 1e-5
SMOOTH_DEV_SCALE_CLAMP = 1e-8
RECONSTRUCTION_TOLERANCE = 1e-10


# ---------------------------------------------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------------------------------------------
def _layout_perm(irreps):
    """perm such that h_symmetrix = h_e3nn[..., perm] (extract_mace_polar._layout)."""
    from .extract_mace_polar import _layout

    return _layout(irreps)[0]


def _attrs(model, index, rows=1):
    num = len(model.atomic_numbers)
    attrs = torch.zeros(rows, num, dtype=torch.float64)
    attrs[:, index] = 1.0
    return attrs


def _relative_error(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    scale = max(np.abs(b).max(initial=0.0), 1e-300)
    return float(np.abs(a - b).max(initial=0.0) / scale)


def _check(label, value, reference, tolerance=RECONSTRUCTION_TOLERANCE):
    error = _relative_error(value, reference)
    if not error <= tolerance:
        raise ValueError(f"FixedPoint export: {label} reconstruction error {error:.2e} > {tolerance:.0e}")
    return error


# ---------------------------------------------------------------------------------------------------------------
# Exported pieces (each probes the torch module, never re-derives its normalisation)
# ---------------------------------------------------------------------------------------------------------------
def _dense(f, dim_in, irreps_out=None, sym_out=True):
    """A map R^dim_in -> features: weights [dim_in][dim_out] (row-major) and bias, the output permuted to the Symmetrix
    layout when irreps_out is given. f takes [batch, dim_in] float64 tensors."""
    with torch.no_grad():
        bias = f(torch.zeros(1, dim_in, dtype=torch.float64))[0]
        weights = f(torch.eye(dim_in, dtype=torch.float64)) - bias
    if irreps_out is not None and sym_out:
        perm = _layout_perm(irreps_out)
        bias = bias[perm]
        weights = weights[:, perm]
    return {
        "in": int(dim_in),
        "out": int(weights.shape[1]),
        "weights": weights.numpy().flatten().tolist(),
        "bias": bias.numpy().tolist(),
    }


def _uvu_bilinear(tp, channels):
    """A bilinear e3nn TensorProduct of two Cx0e+Cx1o inputs into Cx0e+Cx1o with 'uvu' paths and l <= 1:
        out[l3][m3][u] += sum_v W_p[u][v] * B_p(x[l1][.][u], y[l2][.][v])[m3]
    with B for (l1, l2, l3) = (0,0,0): x y; (1,1,0): sum_m x_m y_m; (0,1,1): x y_m3; (1,0,1): x_m3 y.
    W_p includes the path weight and the Clebsch-Gordan constant (probed). Returns the paths in the Symmetrix layout."""
    hidden = Irreps(f"{channels}x0e+{channels}x1o")
    _require(
        Irreps(tp.irreps_in1) == hidden and Irreps(tp.irreps_in2) == hidden and Irreps(tp.irreps_out) == hidden,
        f"bilinear tensor product must map {hidden} x {hidden} -> {hidden}; found {tp}",
    )
    p = _layout_perm(hidden)
    seen = set()
    paths = []
    for instruction in tp.instructions:
        i, j, k = instruction.i_in1, instruction.i_in2, instruction.i_out
        l1, l2, l3 = tp.irreps_in1[i].ir.l, tp.irreps_in2[j].ir.l, tp.irreps_out[k].ir.l
        _require(
            instruction.connection_mode == "uvu" and instruction.has_weight,
            "bilinear tensor products need weighted 'uvu' paths",
        )
        _require((l1, l2, l3) in {(0, 0, 0), (1, 1, 0), (0, 1, 1), (1, 0, 1)}, f"unsupported path {(l1, l2, l3)}")
        _require((l1, l2) not in seen, "one path per input pair (l1, l2) is required")
        seen.add((l1, l2))
        # one-hot inputs: x at (l1, m=0, u), y at (l2, m=0, v), all (u, v)
        u, v = np.meshgrid(np.arange(channels), np.arange(channels), indexing="ij")
        u, v = u.ravel(), v.ravel()
        x = torch.zeros(len(u), hidden.dim, dtype=torch.float64)
        y = torch.zeros(len(u), hidden.dim, dtype=torch.float64)
        x_offset = 0 if l1 == 0 else channels
        y_offset = 0 if l2 == 0 else channels
        x[np.arange(len(u)), p[x_offset + u]] = 1.0
        y[np.arange(len(u)), p[y_offset + v]] = 1.0
        with torch.no_grad():
            out = tp(x, y)[:, p].numpy()  # Symmetrix layout
        out_offset = 0 if l3 == 0 else channels  # m3 = 0 of l3 = 1 (only for (0,1,1), (1,0,1): m3 follows m = 0)
        W = out[np.arange(len(u)), out_offset + u].reshape(channels, channels)
        paths.append({"l": [int(l1), int(l2), int(l3)], "weights": W.flatten().tolist()})
    spec = {"channels": int(channels), "paths": paths}
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(5, hidden.dim, dtype=torch.float64, generator=generator)
    y = torch.randn(5, hidden.dim, dtype=torch.float64, generator=generator)
    with torch.no_grad():
        reference = tp(x, y)[:, p].numpy()
    _check("bilinear tensor product", np_bilinear(spec, x[:, p].numpy(), y[:, p].numpy()), reference)
    return spec


def _e3nn_fc(net):
    """e3nn FullyConnectedNet: per layer the effective weights [in][out] (1/sqrt(fan_in) and variances folded in) and,
    for hidden layers, the output scale (normalize2mom constant * sqrt(var_out)); activation x * sigmoid(x)."""
    _require_type(net, "FullyConnectedNet", "MLP")
    layers = []
    children = list(net.children())
    for index, layer in enumerate(children):
        last = index == len(children) - 1
        weight = layer.weight.detach().double()
        if layer.act is None:
            _require(last, "only the last FullyConnectedNet layer may be linear")
            w = weight / (layer.h_in * layer.var_in / layer.var_out) ** 0.5
            layers.append({"in": int(layer.h_in), "out": int(layer.h_out), "weights": w.flatten().tolist(),
                           "activation": False, "scale": 1.0})
            continue
        _require(not last, "the last FullyConnectedNet layer must be linear")
        act = layer.act
        cst = 1.0 if getattr(act, "_is_id", False) else float(act.cst)
        x = torch.linspace(-6, 6, 25, dtype=torch.float64)
        with torch.no_grad():
            y = act(x)
        _require(
            torch.allclose(y, cst * x * torch.sigmoid(x), rtol=1e-12, atol=1e-14),
            "FullyConnectedNet activations must be (normalised) x * sigmoid(x)",
        )
        w = weight / (layer.h_in * layer.var_in) ** 0.5
        layers.append({"in": int(layer.h_in), "out": int(layer.h_out), "weights": w.flatten().tolist(),
                       "activation": True, "scale": cst * float(layer.var_out) ** 0.5})
    spec = {"layers": layers}
    generator = torch.Generator().manual_seed(4)
    x = torch.randn(7, layers[0]["in"], dtype=torch.float64, generator=generator)
    with torch.no_grad():
        reference = net(x).numpy()
    _check("FullyConnectedNet", np_mlp(spec, x.numpy()), reference)
    return spec


def _torch_mlp(sequential):
    """torch Sequential Linear, SiLU, ..., Linear: weights [in][out] and biases as stored."""
    modules = list(sequential.children())
    layers = []
    for index, module in enumerate(modules):
        if index % 2 == 1:
            _require_type(module, "SiLU", "SmoothDevReadout MLP activation")
            continue
        _require_type(module, "Linear", "SmoothDevReadout MLP layer")
        _require(module.bias is not None, "SmoothDevReadout MLP layers need biases")
        layers.append({
            "in": int(module.in_features),
            "out": int(module.out_features),
            "weights": module.weight.detach().double().T.flatten().tolist(),
            "bias": module.bias.detach().double().tolist(),
            "activation": index < len(modules) - 1,
            "scale": 1.0,
        })
    _require(len(modules) % 2 == 1 and not layers[-1]["activation"], "the MLP must end with a Linear layer")
    spec = {"layers": layers}
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(7, layers[0]["in"], dtype=torch.float64, generator=generator)
    with torch.no_grad():
        reference = sequential(x).numpy()
    _check("SmoothDevReadout MLP", np_mlp(spec, x.numpy()), reference)
    return spec


# ---------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------
def validate_fixed_point_architecture(model):
    """Validate the supported FixedPoint family and return the descriptive sections."""
    _require_type(model, "FixedPointCore", "model")
    backbone = _validate_backbone(model, allowed_channels=SUPPORTED_CHANNELS)
    channels = backbone["channels"]
    hidden = backbone["hidden"]
    charges = Irreps("1x0e+1x1o")
    if hasattr(model, "n_c"):
        _require(int(model.n_c) == 4, "density coefficients must be [q, p_y, p_z, p_x] (n_c = 4)")
    _require(
        model.resolved_charge_baseline() == "local",
        f"charge_baseline must be 'local'; found {model.resolved_charge_baseline()!r}",
    )
    _require(not getattr(model, "local_split_charges_baseline", False), "split-charge baselines are not supported")
    _require(not hasattr(model, "oxidation_state_mixer"), "oxidation-state mixers are not supported")
    _require(
        not getattr(model, "formal_charges_from_data", False),
        "formal charges read from the data are not supported (per-species formal charges only)",
    )
    for index, source in enumerate(model.lr_source_maps):
        _require_type(source, "ScaledEnvironmentDependentSourceBlock", f"layer {index} charge-source map")
        _require(
            Irreps(source.linear.irreps_in) == hidden and Irreps(source.linear.irreps_out) == charges,
            f"layer {index} charge-source map must map {hidden} -> {charges}",
        )
        _require(not bool(source.zero_charges), f"layer {index} charge-source map with zero_charges is not supported")

    mixer = model.layer_feature_mixer
    _require_type(mixer, "MultiLayerFeatureMixer", "layer mixer")
    _require(len(mixer.linears) == 2, "the layer mixer must have one linear map per layer")

    update = model.field_dependent_charges_map
    update_type = type(update).__name__
    _require(
        update_type in ("OneBodyVariableUpdate", "OneBodyScaledNonLinearUpdate"),
        f"update block must be OneBodyVariableUpdate or OneBodyScaledNonLinearUpdate; found {update_type}",
    )
    _require_type(update.potential_embedding, "BiasedLinearPotentialEmbedding", "update potential embedding")
    nonlinearity = type(update.nonlinearity).__name__
    allowed = ("NoNonLinearity",) if update_type == "OneBodyVariableUpdate" else ("NoNonLinearity", "MLPNonLinearity")
    _require(nonlinearity in allowed, f"{update_type} nonlinearity must be {' or '.join(allowed)}; found {nonlinearity}")
    _require(Irreps(update.node_feats_irreps) == hidden, "the update block must act on the hidden features")
    _require(Irreps(update.charges_irreps) == charges, "the update block must output [q, p_y, p_z, p_x]")

    electron = model.local_electron_energy
    electron_type = type(electron).__name__
    include_electron = bool(getattr(model, "add_local_electron_energy", False))
    if include_electron:
        _require(
            electron_type in ("OneBodyMLPFieldReadout", "SmoothDevReadout"),
            f"electron readout must be OneBodyMLPFieldReadout or SmoothDevReadout; found {electron_type}",
        )
        if electron_type == "SmoothDevReadout":
            _require_type(electron.readout, "ZeroOffsetScalarNormReadout", "SmoothDevReadout readout")

    fd = model.electric_potential_descriptor
    _require_type(fd, "GTOElectrostaticFeatures", "field-feature descriptor")
    _require(fd.density_basis.max_l == 1 and fd.feature_basis.max_l == 1, "density and feature max_l must be 1")
    _require(fd.feature_basis.normalize == "receiver", "feature normalisation must be 'receiver'")
    _require(fd.density_basis.normalize == "multipoles", "density normalisation must be 'multipoles'")
    self_field = fd.non_periodic_correction_terms.self_field
    _require(
        # graph_longrange stores the option as include_quadrupole_corrections; also refuse the constructor name.
        not any(bool(getattr(self_field, name, False))
                for name in ("include_quadrupole_corrections", "quadrupole_feature_corrections")),
        "quadrupole feature corrections are not supported",
    )
    _require(fd.pbc_handling == "mixed_periodic", f"feature pbc_handling must be 'mixed_periodic'; found {fd.pbc_handling!r}")
    _require(
        model.coulomb_energy.pbc_handling == "mixed_periodic",
        f"energy pbc_handling must be 'mixed_periodic'; found {model.coulomb_energy.pbc_handling!r}",
    )
    _require(
        bool(model.coulomb_energy.include_self_interaction),
        "the electrostatic-energy self-interaction must be included (the shared Symmetrix energy path)",
    )
    _require(
        abs(float(fd.kspace_cutoff) - float(model.kspace_cutoff)) == 0.0,
        "the descriptor and the model must use the same k-space cutoff",
    )
    _require_type(model.external_field_contribution, "DisplacedGTOExternalFieldBlock", "external-field block")
    _require_type(
        model.external_field_contribution_internal, "GTOInternalFieldtoFeaturesBlock", "internal-field block"
    )
    widths = fd.feature_basis.radial_spline.sigma2.sqrt().tolist()
    num_features = 4 * len(widths)
    _require(model.field_feature_norms.numel() == num_features, "one field-feature norm per feature is required")
    _require(
        Irreps(update.potential_irreps) == Irreps(f"{len(widths)}x0e+{len(widths)}x1o"),
        "the update block's potential irreps must match the feature widths",
    )
    fixed_monopole_value = str(getattr(model, "fixed_monopole_value", "formal"))
    _require(fixed_monopole_value in ("formal", "baseline"), f"unsupported fixed_monopole_value {fixed_monopole_value!r}")
    _require(
        not (bool(getattr(model, "mask_to_local_dipoles_only", False)) and not bool(getattr(model, "fix_monopoles", False))),
        "mask_to_local_dipoles_only without fix_monopoles is not supported",
    )
    return {
        "channels": channels,
        "hidden": hidden,
        "charges": charges,
        "widths": widths,
        "architecture": backbone["architecture"],
        "electrostatics": backbone["electrostatics"],
        "update_type": update_type,
        "nonlinearity": "mlp" if nonlinearity == "MLPNonLinearity" else "none",
        "electron_type": electron_type if include_electron else "none",
        "include_electron": include_electron,
        "fixed_monopole_value": fixed_monopole_value,
    }


# ---------------------------------------------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------------------------------------------
def _field_feature_parameters(model, widths):
    from graph_longrange.utils import FIELD_CONSTANT

    fd = model.electric_potential_descriptor

    def basis(g):
        rs = g.radial_spline
        a = (torch.stack([rs.pref0, rs.pref1], -1) * g.cl_scale).tolist()
        _require(g.real_phase_factors.tolist() == [1, 0, 0, 0], "unsupported Fourier phase factors")
        _require(g.imag_phase_factors.tolist() == [0, -1, -1, -1], "unsupported Fourier phase factors")
        return {"sigmas": rs.sigma2.sqrt().tolist(), "a": a}

    num_features = 4 * len(widths)
    # Self-interaction term of the features, in the output (mace-tools) order: v_si = S rho_i, S [num_features][4].
    with torch.no_grad():
        si = fd.self_interaction_terms(torch.eye(4, dtype=torch.float64))  # [4 (input), num_features]
    _require(si.shape == (4, num_features), "unexpected self-interaction block shape")
    external = model.external_field_contribution.matrix.detach().double()
    internal = model.external_field_contribution_internal.matrix.detach().double()
    slab = fd.non_periodic_correction_terms.displaced_interactions.matrix.detach().double()
    _require(external.shape == (num_features, 4), "unexpected external-field matrix shape")
    _require(torch.equal(internal, slab), "the slab and internal-field projections must be the same block")
    # Fermi direction: the internal-field features of a node vector [mu_c, 0, 0, 0] per unit mu_c, before the norms.
    with torch.no_grad():
        fermi = model.external_field_contribution_internal(
            torch.zeros(1, dtype=torch.long), torch.zeros(1, 3, dtype=torch.float64),
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64),
        )[0]
    return {
        "widths": [float(w) for w in widths],
        "max_l": 1,
        "num_features": num_features,
        "feature_order": "[l0 sigma_1..sigma_S, l1 sigma_1 (y,z,x), .., l1 sigma_S (y,z,x)] (mace-tools)",
        "kspace_cutoff": float(model.kspace_cutoff),
        "field_constant": float(FIELD_CONSTANT),
        "density_basis": basis(fd.density_basis),
        "feature_basis": basis(fd.feature_basis),
        "normalisation": "receiver",
        "include_self_interaction": bool(fd.include_self_interaction),
        "self_interaction_matrix": si.T.numpy().tolist(),
        "coulomb_include_self_interaction": bool(model.coulomb_energy.include_self_interaction),
        "norms": model.field_feature_norms.detach().double().reshape(-1).tolist(),
        "fermi_level_offset": float(model.fermi_level_offset),
        "fermi_direction": fermi.numpy().tolist(),
        # node vector n = [V + r.E, E_x, E_y, E_z] (external) or [V, E_x, E_y, E_z] (internal / slab);
        # features = matrix @ n[[0, 3, 1, 2]] (the block's own reordering).
        "external_field_matrix": external.numpy().tolist(),
        "internal_field_matrix": internal.numpy().tolist(),
        "node_vector_order": [0, 3, 1, 2],
        "pbc_handling": "mixed_periodic",
    }


def _update_parameters(model, sections, indices):
    from .extract_mace_polar import _dot, _linear, _modulation

    update = model.field_dependent_charges_map
    hidden = sections["hidden"]
    charges = sections["charges"]
    channels = sections["channels"]
    num_features = 4 * len(sections["widths"])
    embedding = update.potential_embedding
    potential = []
    for index in indices:
        potential.append(_dense(
            lambda v, a=index: embedding.prod(v, _attrs(model, a, len(v))), num_features, hidden))
        _require(max(abs(b) for b in potential[-1]["bias"]) == 0.0, "the potential embedding must have no bias")
    node = _linear(embedding.node_feats_linear, hidden, hidden)
    _require(max((abs(b) for b in node["bias"]), default=0.0) == 0.0, "the node embedding must have no bias")
    select = [
        _linear(lambda x, a=index: update.element_select_out(x, _attrs(model, a, len(x))), hidden, charges)
        for index in indices
    ]
    for item in select:
        _require(max((abs(b) for b in item["bias"]), default=0.0) == 0.0, "the element select must have no bias")
    out = {
        "type": sections["update_type"],
        "embedding_type": "BiasedLinearPotentialEmbedding",
        "nonlinearity": sections["nonlinearity"],
        "potential": potential,
        "node": node,
        "select": select,
    }
    if sections["update_type"] == "OneBodyVariableUpdate":
        out["dot"] = _dot(update.dot_products, hidden)
        out["out"] = _modulation(update.tp_out, hidden)
        out["output_scale"] = None
    else:
        out["tp_skip"] = _uvu_bilinear(update.tp_skip, channels)
        out["tp_out"] = _modulation(update.tp_out, hidden)
        out["mlp"] = _e3nn_fc(update.nonlinearity.mlp) if sections["nonlinearity"] == "mlp" else None
        _require(int(update.num_channels) == channels, "the update MLP must act on the scalar channels")
        scale = update.atom_density_scale.detach().double().reshape(-1)
        out["output_scale"] = [float(scale[i]) for i in indices]
    return out


def _electron_parameters(model, sections, indices):
    from .extract_mace_polar import _dot, _linear

    hidden = sections["hidden"]
    charges = sections["charges"]
    channels = sections["channels"]
    num_features = 4 * len(sections["widths"])
    out = {"type": sections["electron_type"], "include_local_electron_energy": sections["include_electron"]}
    if not sections["include_electron"]:
        return out
    e = model.local_electron_energy
    if sections["electron_type"] == "OneBodyMLPFieldReadout":
        out["q"] = _linear(e.linear_up_q, charges, hidden)
        out["v"] = _dense(lambda v: e.linear_up_v(v), num_features, hidden)
        out["dot_q"] = _dot(e.dot_products_q, hidden)
        out["dot_v"] = _dot(e.dot_products_v, hidden)
        out["mlp"] = _e3nn_fc(e.mlp)
        return out
    _check_smooth_dev_constants(e)
    scale = getattr(e, "atom_density_scale", None)
    out["density_scale"] = None if scale is None else [float(scale.detach().double().reshape(-1)[i]) for i in indices]
    out["linear_up_q"] = _linear(e.linear_up_q, charges, hidden)
    _require(max((abs(b) for b in out["linear_up_q"]["bias"]), default=0.0) == 0.0, "linear_up_q must have no bias")
    out["linear_nf"] = _linear(e.linear_nf, hidden, hidden)
    out["conv_tp"] = _uvu_bilinear(e.conv_tp, channels)
    readout = e.readout
    _require(int(readout.invar_mult) == channels, "the norm readout must use every scalar channel")
    out["scalar_linear"] = _linear(readout.scalar_linear, hidden, f"{channels}x0e")
    out["mlp"] = _torch_mlp(readout.mlp)
    _require(out["mlp"]["layers"][0]["in"] == 2 * channels, "the norm readout MLP takes [scalars, vector norms]")
    out["gate_epsilon"] = SMOOTH_DEV_GATE_EPSILON
    out["gate_offset"] = SMOOTH_DEV_GATE_OFFSET
    out["scale_clamp"] = SMOOTH_DEV_SCALE_CLAMP
    return out


def _check_smooth_dev_constants(readout):
    """The gate sqrt(|d|^2 + eps) - offset and the clamp of the species scale, read from the module's behaviour."""
    d = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.3, -0.2, 0.1, 0.5]], dtype=torch.float64)
    with torch.no_grad():
        gate = readout._charge_amplitude_gate(d).reshape(-1).numpy()
    expected = np.sqrt((d.numpy() ** 2).sum(-1) + SMOOTH_DEV_GATE_EPSILON) - SMOOTH_DEV_GATE_OFFSET
    _check("SmoothDevReadout gate", gate, expected, 1e-15)
    if getattr(readout, "atom_density_scale", None) is not None:
        num = readout.atom_density_scale.numel()
        attrs = torch.eye(num, dtype=torch.float64)
        saved = readout.atom_density_scale.clone()
        try:
            readout.atom_density_scale.fill_(0.0)
            with torch.no_grad():
                value = readout._species_scale(attrs, torch.ones(num, 4, dtype=torch.float64))
        finally:
            readout.atom_density_scale.copy_(saved)
        _check("SmoothDevReadout scale clamp", value.numpy(), np.full((num, 4), 1.0 / SMOOTH_DEV_SCALE_CLAMP), 1e-15)


def _local_parameters(model, sections, indices):
    from .extract_mace_polar import _linear

    hidden = sections["hidden"]
    charges = sections["charges"]
    sources = []
    for source in model.lr_source_maps:
        linear = _linear(source.linear, hidden, charges)
        _require(max((abs(b) for b in linear["bias"]), default=0.0) == 0.0, "charge-source maps must have no bias")
        scale = source.atom_density_scale.detach().double().reshape(-1)
        sources.append({"linear": linear, "scale": [float(scale[i]) for i in indices]})
    mixer = []
    for linear in model.layer_feature_mixer.linears:
        item = _linear(linear, hidden, hidden)
        _require(max((abs(b) for b in item["bias"]), default=0.0) == 0.0, "the layer mixer must have no bias")
        mixer.append(item)
    return sources, mixer


def extract_mace_data_fixed_point(
    model,
    atomic_numbers,
    num_spline_points=1024,
    r_min=0.5,
    head=None,
    compression_margin=None,
    scf_defaults=None,
):
    """Export a supported FixedPoint model. scf_defaults: optional dict of the unrolled-loop defaults (num_scf_steps,
    mixing, tolerance, constant_charge) recorded as a user setting; otherwise DEFAULT_SCF_SETTINGS (200, 0.1, 1e-7, constant charge: the mace-tools
    training stage-3 loop; the checkpoint stores none of these, and the mace-tools library defaults are 100, 0.25, 1e-6)."""
    sections = validate_fixed_point_architecture(model)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid FixedPoint model: nonfinite learned parameters")
    output = _export_header(
        model,
        atomic_numbers,
        num_spline_points,
        r_min,
        head,
        compression_margin,
        "FixedPoint",
        num_channels=sections["channels"],
    )
    output["architecture"] = sections["architecture"]
    output["electrostatics"] = sections["electrostatics"]
    output["charge_baseline"] = "local"
    hidden = sections["hidden"]
    _backbone_parameters_and_splines(model, output, num_spline_points, r_min, hidden)
    indices = output["source_element_indices"]
    sources, mixer = _local_parameters(model, sections, indices)
    if scf_defaults is None:
        defaults = dict(DEFAULT_SCF_SETTINGS)
    else:
        defaults = dict(DEFAULT_SCF_SETTINGS)
        defaults.update(scf_defaults)
        defaults["source"] = "user setting (exporter option)"
    _require(0 < float(defaults["mixing"]) <= 1, "the mixing parameter must satisfy 0 < mixing <= 1")
    _require(
        float(defaults["num_scf_steps"]) == int(defaults["num_scf_steps"]) and int(defaults["num_scf_steps"]) >= 2,
        "num_scf_steps must be an integer >= 2 (the mace-tools loop runs num_scf_steps - 1 updates)",
    )
    defaults["num_scf_steps"] = int(defaults["num_scf_steps"])
    _require(np.isfinite(float(defaults["tolerance"])) and float(defaults["tolerance"]) > 0,
             "the SCF tolerance must be finite and positive")
    _require(isinstance(defaults["constant_charge"], (bool, np.bool_)), "constant_charge must be a boolean")
    output["fixed_point"] = {
        "format_version": 1,
        "num_channels": sections["channels"],
        "charge_baseline": "local",
        "local_sources": sources,
        "formal_charges": list(output["formal_charges"]),
        "fix_monopoles": bool(getattr(model, "fix_monopoles", False)),
        "mask_to_local_dipoles_only": bool(getattr(model, "mask_to_local_dipoles_only", False)),
        "fixed_monopole_value": sections["fixed_monopole_value"],
        "layer_mixer": mixer,
        "update": _update_parameters(model, sections, indices),
        "field_features": _field_feature_parameters(model, sections["widths"]),
        "electron": _electron_parameters(model, sections, indices),
        "pbc_handling": "mixed_periodic",
        "scf_defaults": defaults,
    }
    _check_against_modules(model, output, indices)
    output["export_status"] = "parameters_and_splines"
    return output


# ---------------------------------------------------------------------------------------------------------------
# Numpy evaluation from the JSON (used by the exporter's self-check and by the port's Python reference harness)
# ---------------------------------------------------------------------------------------------------------------
def np_linear(spec, x, bias=True):
    """Equivariant linear map in the layout [l][m][channel]; x [N, dim_in]."""
    x = np.asarray(x, dtype=float)
    out_blocks = []
    offset_in = 0
    for l, n_out in enumerate(spec["out"]):
        n_in = spec["in"][l]
        W = np.asarray(spec["weights"][l], dtype=float).reshape(n_in, n_out) if n_in else None
        for m in range(2 * l + 1):
            if n_in:
                block = x[:, offset_in + m * n_in: offset_in + (m + 1) * n_in] @ W
            else:
                block = np.zeros((x.shape[0], n_out))
            if l == 0 and bias and len(spec["bias"]):
                block = block + np.asarray(spec["bias"], dtype=float)
            out_blocks.append(block)
        offset_in += (2 * l + 1) * n_in
    return np.concatenate(out_blocks, axis=1)


def np_dense(spec, x, bias=True):
    W = np.asarray(spec["weights"], dtype=float).reshape(spec["in"], spec["out"])
    y = np.asarray(x, dtype=float) @ W
    if bias:
        y = y + np.asarray(spec["bias"], dtype=float)
    return y


def np_dot(D, x, y, channels):
    """out[u] = sum_lm x[l][m][u] sum_v y[l][m][v] D_l[v][u] (l <= 1)."""
    D0 = np.asarray(D[0], dtype=float).reshape(channels, channels)
    D1 = np.asarray(D[1], dtype=float).reshape(channels, channels)
    out = x[:, :channels] * (y[:, :channels] @ D0)
    for m in range(3):
        s = slice(channels * (1 + m), channels * (2 + m))
        out = out + x[:, s] * (y[:, s] @ D1)
    return out


def np_modulation(M, x, s, channels):
    """out[l][m][u] = x[l][m][u] sum_v s[v] M_l[v][u] (l <= 1)."""
    M0 = np.asarray(M[0], dtype=float).reshape(channels, channels)
    M1 = np.asarray(M[1], dtype=float).reshape(channels, channels)
    g0 = s @ M0
    g1 = s @ M1
    return np.concatenate([x[:, :channels] * g0] + [x[:, channels * (1 + m): channels * (2 + m)] * g1 for m in range(3)],
                          axis=1)


def np_bilinear(spec, x, y):
    """The 'uvu' bilinear tensor product of _uvu_bilinear, Symmetrix layout."""
    C = spec["channels"]
    out = np.zeros((x.shape[0], 4 * C))
    x0 = x[:, :C]
    y0 = y[:, :C]
    x1 = x[:, C:].reshape(-1, 3, C)
    y1 = y[:, C:].reshape(-1, 3, C)
    for path in spec["paths"]:
        W = np.asarray(path["weights"], dtype=float).reshape(C, C)
        l1, l2, l3 = path["l"]
        if (l1, l2, l3) == (0, 0, 0):
            out[:, :C] += x0 * (y0 @ W.T)
        elif (l1, l2, l3) == (1, 1, 0):
            out[:, :C] += np.einsum("nmu,nmv,uv->nu", x1, y1, W)
        elif (l1, l2, l3) == (0, 1, 1):
            out[:, C:] += (x0[:, None, :] * np.einsum("nmv,uv->nmu", y1, W)).reshape(-1, 3 * C)
        elif (l1, l2, l3) == (1, 0, 1):
            out[:, C:] += (x1 * (y0 @ W.T)[:, None, :]).reshape(-1, 3 * C)
    return out


def np_sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def np_silu(x):
    return x * np_sigmoid(x)


def np_mlp(spec, x):
    for layer in spec["layers"]:
        W = np.asarray(layer["weights"], dtype=float).reshape(layer["in"], layer["out"])
        x = x @ W
        if "bias" in layer:
            x = x + np.asarray(layer["bias"], dtype=float)
        if layer["activation"]:
            x = layer["scale"] * np_silu(x)
    return x


def np_mlp_jvp(spec, x, dx):
    """(f(x), J_f(x) dx) for the MLP; dx [N, in] or [N, k, in] (several directions)."""
    single = dx.ndim == 2
    if single:
        dx = dx[:, None, :]
    for layer in spec["layers"]:
        W = np.asarray(layer["weights"], dtype=float).reshape(layer["in"], layer["out"])
        x = x @ W
        dx = dx @ W
        if "bias" in layer:
            x = x + np.asarray(layer["bias"], dtype=float)
        if layer["activation"]:
            sig = np_sigmoid(x)
            dsilu = sig * (1.0 + x * (1.0 - sig))
            dx = layer["scale"] * dsilu[:, None, :] * dx
            x = layer["scale"] * x * sig
    return x, (dx[:, 0, :] if single else dx)


def np_update_embedding(fp, x, species, v):
    """m = W_z v + L x, Symmetrix layout [N, 4C]."""
    up = fp["update"]
    m = np_linear(up["node"], x, bias=False)
    v = np.asarray(v, dtype=float)
    for index, spec in enumerate(up["potential"]):
        rows = species == index
        if rows.any():
            m[rows] += np_dense(spec, v[rows], bias=False)
    return m


def np_update(fp, x, species, v):
    """U(x, z, v) [N, 4] before the mask (mace-tools field_dependent_charges_map)."""
    up = fp["update"]
    C = fp["num_channels"]
    m = np_update_embedding(fp, x, species, v)
    if up["type"] == "OneBodyVariableUpdate":
        inv = np_dot(up["dot"], x, m, C)
        new = np_modulation(up["out"], x, inv, C)
    else:
        skip = np_bilinear(up["tp_skip"], x, m)
        h = m[:, :C] if up["mlp"] is None else np_mlp(up["mlp"], m[:, :C])
        new = np_modulation(up["tp_out"], x, h, C) + skip
    out = np.zeros((x.shape[0], 4))
    for index, spec in enumerate(up["select"]):
        rows = species == index
        if rows.any():
            out[rows] = np_linear(spec, new[rows], bias=False)
    if up["output_scale"] is not None:
        out = out * np.asarray(up["output_scale"], dtype=float)[species][:, None]
    return out


def np_update_jacobian(fp, x, species, v):
    """A(v) = dU/dv [N, 4, F] by forward mode along the F unit directions (before the mask)."""
    up = fp["update"]
    C = fp["num_channels"]
    F = fp["field_features"]["num_features"]
    n = x.shape[0]
    m = np_update_embedding(fp, x, species, v)
    A = np.zeros((n, 4, F))
    for j in range(F):
        dv = np.zeros((n, F))
        dv[:, j] = 1.0
        dm = np.zeros_like(m)
        for index, spec in enumerate(up["potential"]):
            rows = species == index
            if rows.any():
                dm[rows] = np_dense(spec, dv[rows], bias=False)
        if up["type"] == "OneBodyVariableUpdate":
            dnew = np_modulation(up["out"], x, np_dot(up["dot"], x, dm, C), C)
        else:
            dskip = np_bilinear(up["tp_skip"], x, dm)
            if up["mlp"] is None:
                dh = dm[:, :C]
            else:
                _, dh = np_mlp_jvp(up["mlp"], m[:, :C], dm[:, :C])
            dnew = np_modulation(up["tp_out"], x, dh, C) + dskip
        for index, spec in enumerate(up["select"]):
            rows = species == index
            if rows.any():
                A[rows, :, j] = np_linear(spec, dnew[rows], bias=False)
    if up["output_scale"] is not None:
        A = A * np.asarray(up["output_scale"], dtype=float)[species][:, None, None]
    return A


def np_local_density(fp, H, species, formal, mask=None):
    """rho0 [N, 4] = sum_t scale_t[z] L_t(H_t) + [formal, 0, 0, 0]; masked monopoles -> formal (fixed_monopole_value
    'formal'). H: list of the per-layer features [N, 4C], Symmetrix layout."""
    rho0 = np.zeros((H[0].shape[0], 4))
    for source, h in zip(fp["local_sources"], H):
        rho0 += np.asarray(source["scale"], dtype=float)[species][:, None] * np_linear(source["linear"], h, bias=False)
    formal_atoms = np.asarray(formal, dtype=float)[species]
    rho0[:, 0] += formal_atoms
    if mask is not None and fp["fix_monopoles"] and fp["fixed_monopole_value"] == "formal":
        mask = np.asarray(mask, dtype=bool)
        rho0[mask, 0] = formal_atoms[mask]
    return rho0


def np_mixed_features(fp, H):
    return sum(np_linear(spec, h, bias=False) for spec, h in zip(fp["layer_mixer"], H))


def np_mask_rows(fp, mask, n):
    """D as a per-atom 4-vector of 0/1 (mace-tools zero_fixed_monopole_contributions)."""
    D = np.ones((n, 4))
    if mask is None or not fp["fix_monopoles"]:
        return D
    mask = np.asarray(mask, dtype=bool)
    if fp["mask_to_local_dipoles_only"]:
        D[mask] = 0.0
    else:
        D[mask, 0] = 0.0
    return D


def np_electron_energy(fp, H2, species, rho, rho0, v):
    """Per-atom local electron energies [N] (0 if the model does not include them)."""
    e = fp["electron"]
    C = fp["num_channels"]
    n = H2.shape[0]
    if not e["include_local_electron_energy"]:
        return np.zeros(n)
    if e["type"] == "OneBodyMLPFieldReadout":
        q_up = np_linear(e["q"], rho + rho0)
        v_up = np_dense(e["v"], v)
        inv = np_dot(e["dot_q"], H2, q_up, C) + np_dot(e["dot_v"], H2, v_up, C)
        return np_mlp(e["mlp"], inv)[:, 0]
    delta = rho - rho0
    if e["density_scale"] is not None:
        scale = np.maximum(np.asarray(e["density_scale"], dtype=float)[species], e["scale_clamp"])
        delta = delta / scale[:, None]
    q_up = np_linear(e["linear_up_q"], delta, bias=False)
    mixed = np_linear(e["linear_nf"], H2) + q_up
    t = np_bilinear(e["conv_tp"], mixed, mixed)
    scalars = np_linear(e["scalar_linear"], t)
    norms = np.sqrt((t[:, C:].reshape(n, 3, C) ** 2).sum(axis=1))
    raw = np_mlp(e["mlp"], np.concatenate([scalars, norms], axis=1))[:, 0]
    gate = np.sqrt((delta ** 2).sum(axis=1) + e["gate_epsilon"]) - e["gate_offset"]
    return gate * raw


# ---------------------------------------------------------------------------------------------------------------
# Self-check of the exported blocks against the torch modules
# ---------------------------------------------------------------------------------------------------------------
def _check_against_modules(model, output, indices):
    fp = output["fixed_point"]
    C = fp["num_channels"]
    hidden = Irreps(f"{C}x0e+{C}x1o")
    p = _layout_perm(hidden)
    F = fp["field_features"]["num_features"]
    n = 3 * len(indices)
    generator = torch.Generator().manual_seed(11)
    species = np.arange(n) % len(indices)
    attrs = torch.zeros(n, len(model.atomic_numbers), dtype=torch.float64)
    attrs[np.arange(n), [indices[s] for s in species]] = 1.0
    x = torch.randn(n, hidden.dim, dtype=torch.float64, generator=generator)
    h2 = torch.randn(n, hidden.dim, dtype=torch.float64, generator=generator)
    v = 0.5 * torch.randn(n, F, dtype=torch.float64, generator=generator)
    rho = 0.2 * torch.randn(n, 4, dtype=torch.float64, generator=generator)
    rho0 = 0.2 * torch.randn(n, 4, dtype=torch.float64, generator=generator)
    update = model.field_dependent_charges_map
    empty = torch.zeros(0, dtype=torch.float64)

    def module_update(potential):
        return update(node_attrs=attrs, node_feats=x, edge_attrs=empty, edge_feats=empty,
                      edge_index=torch.zeros(2, 0, dtype=torch.long), potential_features=potential,
                      local_charges=rho0, total_charges=rho)

    with torch.no_grad():
        reference = module_update(v).numpy()
    _check("update block", np_update(fp, x[:, p].numpy(), species, v.numpy()), reference)
    v_var = v.clone().requires_grad_(True)
    out = module_update(v_var)
    jac = np.stack([torch.autograd.grad(out[:, c].sum(), v_var, retain_graph=True)[0].numpy() for c in range(4)], axis=1)
    _check("update Jacobian", np_update_jacobian(fp, x[:, p].numpy(), species, v.numpy()), jac)

    if fp["electron"]["include_local_electron_energy"]:
        e = model.local_electron_energy
        with torch.no_grad():
            reference = e(node_attrs=attrs, node_feats=h2, edge_attrs=empty, edge_feats=empty,
                          edge_index=torch.zeros(2, 0, dtype=torch.long), field_feats=v, charges_0=rho0,
                          charges_induced=rho).numpy()
        value = np_electron_energy(fp, h2[:, p].numpy(), species, rho.numpy(), rho0.numpy(), v.numpy())
        _check("electron readout", value, reference)

    # local sources and mixer
    with torch.no_grad():
        hs = [torch.randn(n, hidden.dim, dtype=torch.float64, generator=generator) for _ in range(2)]
        ref_rho0 = sum(source(node_attrs=attrs, node_feats=h).reshape(n, 4) for source, h in zip(model.lr_source_maps, hs))
        ref_x = model.layer_feature_mixer(torch.stack(hs, dim=0))[:, p]
    zero_formal = [0.0] * len(indices)
    _check("local sources", np_local_density(fp, [h[:, p].numpy() for h in hs], species, zero_formal), ref_rho0.numpy())
    _check("layer mixer", np_mixed_features(fp, [h[:, p].numpy() for h in hs]), ref_x.numpy())
    if not math.isfinite(sum(fp["field_features"]["norms"])) or min(fp["field_features"]["norms"]) <= 0:
        raise ValueError("Invalid FixedPoint field_feature_norms: expected positive finite values")
