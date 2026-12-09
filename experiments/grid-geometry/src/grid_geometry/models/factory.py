"""Architecture selection and strict reconstruction of phase checkpoints."""

from .axial import PhaseGridUNetAxial
from .dilated import PhaseGridUNetDilated, validate_dilated_parameters
from .directional import PhaseGridUNetDirectional, validate_directional_kernel_size
from .hybrid_lite import PhaseGridUNetHybridLite
from .lattice import PhaseGridUNetLattice
from .unet import BASELINE_MODEL_ID, REPRESENTATION_ID, PhaseGridUNet

AXIAL_MODEL_ID = "PhaseGridUNetAxial"
DILATED_MODEL_ID = "PhaseGridUNetDilated"
DIRECTIONAL_MODEL_ID = "PhaseGridUNetDirectional"
LATTICE_MODEL_ID = "PhaseGridUNetLattice"
HYBRID_LITE_MODEL_ID = "PhaseGridUNetHybridLite"


def architecture_spec(architecture=BASELINE_MODEL_ID, parameters=None):
    if architecture not in (
        BASELINE_MODEL_ID,
        AXIAL_MODEL_ID,
        DILATED_MODEL_ID,
        DIRECTIONAL_MODEL_ID,
        LATTICE_MODEL_ID,
        HYBRID_LITE_MODEL_ID,
    ):
        raise ValueError(f"unknown phase architecture: {architecture!r}")
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict):
        raise ValueError("architecture parameters must be a dictionary")
    defaults = {}
    if architecture == AXIAL_MODEL_ID:
        defaults = {"max_relative_distance": 47}
    if architecture in (DILATED_MODEL_ID, LATTICE_MODEL_ID, HYBRID_LITE_MODEL_ID):
        defaults.update(context_channels=40, dilations=[1, 2, 4, 8])
    if architecture in (DIRECTIONAL_MODEL_ID, LATTICE_MODEL_ID, HYBRID_LITE_MODEL_ID):
        defaults["directional_kernel_size"] = 15
    if set(parameters) - set(defaults):
        raise ValueError(f"unknown {architecture} architecture parameter")
    params = {**defaults, **parameters}
    if architecture == AXIAL_MODEL_ID:
        value = params["max_relative_distance"]
        if type(value) is not int or value < 0:
            raise ValueError("max_relative_distance must be a nonnegative integer")
    if architecture in (DILATED_MODEL_ID, LATTICE_MODEL_ID, HYBRID_LITE_MODEL_ID):
        channels, dilations = validate_dilated_parameters(params["context_channels"], params["dilations"])
        params.update(context_channels=channels, dilations=dilations)
    if architecture in (DIRECTIONAL_MODEL_ID, LATTICE_MODEL_ID, HYBRID_LITE_MODEL_ID):
        validate_directional_kernel_size(params["directional_kernel_size"])
    return architecture, params


def create_model(architecture=BASELINE_MODEL_ID, parameters=None):
    architecture, params = architecture_spec(architecture, parameters)
    if architecture == BASELINE_MODEL_ID:
        return PhaseGridUNet()
    if architecture == AXIAL_MODEL_ID:
        return PhaseGridUNetAxial(**params)
    if architecture == DILATED_MODEL_ID:
        return PhaseGridUNetDilated(**params)
    if architecture == DIRECTIONAL_MODEL_ID:
        return PhaseGridUNetDirectional(**params)
    if architecture == LATTICE_MODEL_ID:
        return PhaseGridUNetLattice(**params)
    return PhaseGridUNetHybridLite(**params)


def checkpoint_spec(checkpoint):
    if not isinstance(checkpoint, dict) or checkpoint.get("representation_id") != REPRESENTATION_ID:
        raise ValueError("incompatible phase checkpoint representation")
    model_id = checkpoint.get("model_id")
    _, defaults = architecture_spec(model_id)
    params = checkpoint.get("architecture_parameters", {} if model_id == BASELINE_MODEL_ID else None)
    if not isinstance(params, dict) or set(params) != set(defaults):
        raise ValueError("checkpoint requires explicit architecture parameters")
    spec = architecture_spec(model_id, params)
    config = checkpoint.get("config")
    if isinstance(config, dict):
        configured = architecture_spec(config.get("architecture", BASELINE_MODEL_ID), config.get("architecture_parameters"))
        if configured != spec:
            raise ValueError("checkpoint architecture and training configuration differ")
    return spec


def load_checkpoint_model(checkpoint, *, expected_spec=None):
    spec = checkpoint_spec(checkpoint)
    if expected_spec is not None and spec != architecture_spec(*expected_spec):
        raise ValueError("checkpoint architecture differs from requested architecture")
    model = create_model(*spec)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model
