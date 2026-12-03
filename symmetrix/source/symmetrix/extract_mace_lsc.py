"""LSC-MACE parameters and splines, following the PolarMACE JSON conventions.

This stage exports the local neural model. A native LSC evaluator and its
electrostatics implementation are still required before the file is runnable.
"""

import torch

from .extract_mace_common import (
    _backbone_parameters_and_splines,
    _export_header,
    _positive,
    _radial_spline,
    _require,
    _require_type,
    _uvu_spec,
    _validate_backbone,
)

with torch.serialization.safe_globals([slice]):
    from e3nn.o3 import Irreps


def _oxidation_embedding(block):
    bounds = block.oxidation_state_range.detach().cpu()
    if (
        bounds.shape != (2,)
        or not torch.isfinite(bounds).all()
        or bounds[0] >= bounds[1]
    ):
        raise ValueError(
            "Invalid LSC oxidation_state_range: expected two increasing finite values"
        )
    _require_type(block.oxidation_basis, "ChebychevBasis", "oxidation basis")
    linear = block.oxidation_state_linear
    _require(
        Irreps(linear.irreps_in) == Irreps("8x0e"),
        "eight oxidation basis functions are required",
    )
    _require(
        Irreps(linear.irreps_out) == Irreps("128x0e"),
        "oxidation embeddings must have 128 scalar channels",
    )
    # Read each block's buffers. This checkpoint's initial and transfer
    # embeddings have different ranges; global training defaults are unsafe.
    return {
        "basis": "ChebychevBasis",
        "num_basis": 8,
        "range": bounds.tolist(),
        "factor": _positive(block.factor, "oxidation embedding factor"),
    }


def validate_lsc_architecture(model):
    """Validate the first supported LSC family and return descriptive sections.

    Validation uses explicit exceptions, so Python's ``-O`` cannot disable it.
    This is intentionally narrower than all architectures MACE-SCF can train.
    """
    _require_type(model, "LocalSplitCharges", "model")
    backbone = _validate_backbone(model)
    hidden = backbone["hidden"]
    angular = backbone["angular"]
    charges = backbone["charges"]
    _require(
        Irreps(model.hidden_irreps) == hidden, "hidden irreps must be 128x0e+128x1o"
    )
    _require(
        Irreps(model.sh_irreps) == angular,
        "natural-parity spherical harmonics through l=3 are required",
    )
    _require_type(
        model.oxidation_state_mixer, "SumOxidationStateMixer", "oxidation-state mixer"
    )
    initial_oxidation = _oxidation_embedding(model.oxidation_state_mixer.ox_embedding)
    sources = []
    for index, source in enumerate(model.lr_source_maps):
        label = f"layer {index}"
        _require_type(
            source,
            "OxidationDependentSymmetricPredictionSourceBlock",
            f"{label} charge source",
        )
        _require(
            all(
                Irreps(linear.irreps_in) == hidden
                and Irreps(linear.irreps_out) == hidden
                for linear in (source.linear1, source.linear2)
            ),
            f"{label} sender and receiver maps must preserve the hidden irreps",
        )
        _require(
            Irreps(source.oxidation_state_tp.irreps_in1) == hidden
            and Irreps(source.oxidation_state_tp.irreps_in2) == Irreps("128x0e")
            and Irreps(source.oxidation_state_tp.irreps_out) == hidden,
            f"{label} oxidation tensor-product irreps are unsupported",
        )
        _require(
            Irreps(source.conv_tp.irreps_in1) == hidden
            and Irreps(source.conv_tp.irreps_in2) == angular
            and Irreps(source.conv_tp.irreps_out) == Irreps("128x0e"),
            f"{label} transfer tensor-product irreps are unsupported",
        )
        _require(
            source.conv_tp.weight_numel == 256,
            f"{label} transfer requires 256 radial weights",
        )
        _require(
            list(source.conv_tp_weights.hs) == [8, 32, 32, 32, 256],
            f"{label} transfer radial network must be 8/32/32/32/256",
        )
        _require(
            Irreps(source.linear.irreps_in) == Irreps("128x0e")
            and Irreps(source.linear.irreps_out) == Irreps("0e"),
            f"{label} transfer readout must map the scalar channels to one scalar",
        )
        _require(
            Irreps(source.multipole_block.linear.irreps_in) == hidden
            and Irreps(source.multipole_block.linear.irreps_out) == charges
            and source.multipole_block.zero_charges,
            f"{label} requires a charge-free local dipole readout",
        )
        sources.append(
            {
                "type": type(source).__name__,
                "oxidation_embedding": _oxidation_embedding(source),
                "radial_mlp": list(source.conv_tp_weights.hs),
                "num_radial_weights": 256,
                "transfer_scale": 1.0 / 40.0,
                "multipole_irreps": str(charges),
            }
        )
    return {
        "architecture": backbone["architecture"],
        "oxidation_state_mixer": {
            "type": "SumOxidationStateMixer",
            "embedding": initial_oxidation,
        },
        "sources": sources,
        "electrostatics": backbone["electrostatics"],
    }


def _learned_parameters_and_splines(model, output, num_spline_points, r_min):
    from .extract_mace_polar import _linear, _modulation

    hidden = model.hidden_irreps
    radii = _backbone_parameters_and_splines(
        model, output, num_spline_points, r_min, hidden
    )
    embedding = model.oxidation_state_mixer.ox_embedding
    output["oxidation_state_mixer"]["embedding"]["linear"] = _linear(
        embedding.oxidation_state_linear, "8x0e", "128x0e"
    )
    for t, source in enumerate(model.lr_source_maps):
        exported_source = output["sources"][t]
        exported_source["oxidation_embedding"]["linear"] = _linear(
            source.oxidation_state_linear, "8x0e", "128x0e"
        )
        # Polar's probing helper uses random test inputs. Preserve caller RNG.
        with torch.random.fork_rng(devices=[]):
            exported_source["oxidation"] = _modulation(
                source.oxidation_state_tp, hidden
            )
        for name in ("linear1", "linear2"):
            exported_source[name] = _linear(getattr(source, name), hidden, hidden)
        exported_source["conv_tp"] = _uvu_spec(source.conv_tp)
        exported_source.update(_radial_spline(model, source.conv_tp_weights, radii))
        exported_source["transfer_readout"] = _linear(source.linear, "128x0e", "0e")
        exported_source["multipoles"] = _linear(
            source.multipole_block.linear, hidden, model.charges_irreps
        )
        exported_source["zero_charges"] = bool(source.multipole_block.zero_charges)
    output["export_status"] = "parameters_and_splines"


def extract_mace_data_lsc(
    model,
    atomic_numbers,
    num_spline_points=1024,
    r_min=0.5,
    head=None,
    compression_margin=None,
):
    """Export the supported LSC local neural model using Polar's conventions."""
    sections = validate_lsc_architecture(model)
    output = _export_header(
        model,
        atomic_numbers,
        num_spline_points,
        r_min,
        head,
        compression_margin,
        "LocalSplitCharges",
    )
    output.update(sections)
    _learned_parameters_and_splines(model, output, num_spline_points, r_min)
    return output
