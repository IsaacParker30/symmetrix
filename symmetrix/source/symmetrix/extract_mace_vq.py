"""VariationalQuadratic (VQ) MACE parameters and splines (mace-tools ``VariationalQuadraticCore``).

The backbone, radial splines, energy readouts and electrostatics are exported exactly as for the LSC models
(shared helpers in ``extract_mace_common``). The VQ model adds per-atom hardness blocks F_i and a linear drive chi_i
read out from the last-layer features; the charge/dipole response is then a constrained linear solve done by the
evaluator. Supported: the formal charge baseline only (p0 = formal monopoles, no dipoles, no charge-source stage,
no oxidation-state mixer), hardness order 0 or 1, constant total charge.
"""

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


def _check_zero_source_dipoles(model, hidden):
    """With the formal baseline, mace-tools replaces the p0 monopoles by the formal charges but keeps the
    dipoles summed over every layer's lr_source_maps (fixed_point_core.py, local_part). Symmetrix sets the p0
    dipoles to zero, so require every map to give exactly zero dipoles (no 1o path)."""
    num_elements = len(model.atomic_numbers)
    generator = torch.Generator().manual_seed(0)
    feats = torch.randn(64, hidden.dim, dtype=torch.float64, generator=generator)
    attrs = torch.eye(num_elements, dtype=torch.float64)[torch.arange(64) % num_elements]
    for index, source in enumerate(model.lr_source_maps):
        with torch.no_grad():
            out = source(node_attrs=attrs, node_feats=feats).reshape(64, -1)
        _require(
            out.shape[1] == 4 and bool(torch.all(out[:, 1:] == 0)),
            f"layer {index} charge-source map gives non-zero p0 dipoles; the formal baseline "
            "export assumes p0 = [formal charge, 0, 0, 0]",
        )


def validate_vq_architecture(model):
    """Validate the supported VQ family and return the descriptive sections."""
    _require_type(model, "VariationalQuadraticCore", "model")
    backbone = _validate_backbone(model)
    hidden = backbone["hidden"]
    _require(
        model.resolved_charge_baseline() == "formal",
        f"charge_baseline must be 'formal'; found {model.resolved_charge_baseline()!r}",
    )
    _require(int(model.n_c) == 4, "density coefficients must be [q, d_y, d_z, d_x] (n_c = 4)")
    _require(
        not getattr(model, "formal_charges_from_data", False),
        "formal charges read from the data are not supported (per-species formal charges only)",
    )
    _require(
        not getattr(model, "mask_to_local_dipoles_only", False),
        "mask_to_local_dipoles_only (frozen dipoles) is not supported",
    )
    _require(
        bool(model.coulomb_energy.include_self_interaction),
        "the electrostatic self-interaction must be included",
    )
    _require(
        model.coulomb_energy.pbc_handling == "mixed_periodic",
        f"pbc_handling must be 'mixed_periodic'; found {model.coulomb_energy.pbc_handling!r}",
    )
    _check_zero_source_dipoles(model, hidden)

    head = model.hardness_head
    _require_type(head, "QuadraticHardnessHead", "hardness head")
    _require(int(head.max_l) == 1, "the hardness head must act on charges and dipoles (max_l = 1)")
    order = int(head.hardness_max_l)
    _require(order in (0, 1), f"hardness_max_l must be 0 or 1; found {order} (order 2 needs 2e features)")
    scalars_out = Irreps(head.scalars.irreps_out)
    _require(
        Irreps(head.scalars.irreps_in) == hidden
        and len(scalars_out) == 1
        and scalars_out[0].ir == Irreps("0e")[0].ir,
        "the hardness scalars must map the hidden features to scalar channels",
    )
    width = scalars_out.dim
    mlp = head.mlp
    num_elements = len(model.atomic_numbers)
    _require(
        len(mlp) == 3
        and type(mlp[0]).__name__ == "Linear"
        and type(mlp[1]).__name__ == "SiLU"
        and type(mlp[2]).__name__ == "Linear"
        and mlp[0].in_features == width + num_elements
        and mlp[0].bias is not None
        and mlp[2].in_features == mlp[0].out_features
        and mlp[2].out_features == 2
        and mlp[2].bias is not None,
        "the hardness MLP must be Linear(scalars + one-hot -> hidden), SiLU, Linear(hidden -> 2)",
    )
    if order == 1:
        _require(
            Irreps(head.w_readout.irreps_in) == hidden
            and Irreps(head.w_readout.irreps_out) == Irreps("1x1o"),
            "the hardness w readout must map the hidden features to one vector",
        )
    chi = getattr(model, "chi_readout", None)
    if chi is not None:
        _require(
            Irreps(chi.irreps_in) == hidden and Irreps(chi.irreps_out) == Irreps("1x0e+1x1o"),
            "the linear drive readout must map the hidden features to 1x0e+1x1o",
        )
    return {
        "architecture": backbone["architecture"],
        "electrostatics": backbone["electrostatics"],
        "charge_baseline": "formal",
        "vq": {
            "format_version": 1,
            "hardness_max_l": order,
            "hardness_eps": float(head.eps),
            "hidden": width,
            "mlp_hidden": int(mlp[0].out_features),
            "softplus": {"beta": 1.0, "threshold": 20.0},
            "linear_drive": chi is not None,
            "fermi_level_offset": float(model.fermi_level_offset),
            "fix_monopoles": bool(getattr(model, "fix_monopoles", False)),
            "fixed_monopole_value": str(getattr(model, "fixed_monopole_value", "formal")),
            # The evaluator always solves at constant total charge; this records the model's default
            # ensemble (mace-tools constant_charge only sets forward()'s default).
            "constant_charge": True,
            "model_default_constant_charge": bool(getattr(model, "constant_charge", True)),
        },
    }


def _vq_parameters(model, output, hidden):
    from .extract_mace_polar import _linear

    head = model.hardness_head
    vq = output["vq"]
    width = vq["hidden"]
    vq["scalars"] = _linear(head.scalars, hidden, f"{width}x0e")
    first, last = head.mlp[0], head.mlp[2]
    vq["mlp"] = {
        # [in][out] row-major, as the other weights: y = x W + b
        "in": int(first.in_features),
        "mid": int(first.out_features),
        "out": int(last.out_features),
        "weights_1": first.weight.detach().double().T.flatten().tolist(),
        "bias_1": first.bias.detach().double().tolist(),
        "weights_2": last.weight.detach().double().T.flatten().tolist(),
        "bias_2": last.bias.detach().double().tolist(),
    }
    # The one-hot in the MLP input follows the model's element order, for every exported species.
    vq["onehot_index"] = list(output["source_element_indices"])
    vq["onehot_size"] = len(model.atomic_numbers)
    vq["w_readout"] = _linear(head.w_readout, hidden, "1x1o") if vq["hardness_max_l"] == 1 else None
    chi = getattr(model, "chi_readout", None)
    vq["chi_readout"] = None if chi is None else _linear(chi, hidden, "1x0e+1x1o")


def extract_mace_data_vq(
    model,
    atomic_numbers,
    num_spline_points=1024,
    r_min=0.5,
    head=None,
    compression_margin=None,
):
    """Export a supported VariationalQuadratic model (formal charge baseline)."""
    sections = validate_vq_architecture(model)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid VQ model: nonfinite learned parameters")
    output = _export_header(
        model,
        atomic_numbers,
        num_spline_points,
        r_min,
        head,
        compression_margin,
        "VariationalQuadratic",
    )
    output.update(sections)
    hidden = Irreps(output["architecture"]["hidden_irreps"])
    _backbone_parameters_and_splines(model, output, num_spline_points, r_min, hidden)
    _vq_parameters(model, output, hidden)
    output["export_status"] = "parameters_and_splines"
    return output
