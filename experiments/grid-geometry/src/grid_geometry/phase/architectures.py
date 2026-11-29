"""Architecture selection and strict reconstruction of phase checkpoints."""
from .model import MODEL_ID, REPRESENTATION_ID, PhaseGridUNet
from .model_v2 import PhaseGridUNetV2

V2_MODEL_ID = 'PhaseGridUNetV2'


def architecture_spec(architecture=MODEL_ID, parameters=None):
    if architecture not in (MODEL_ID, V2_MODEL_ID):
        raise ValueError(f'unknown phase architecture: {architecture!r}')
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict):
        raise ValueError('architecture parameters must be a dictionary')
    params = dict(parameters)
    if architecture == MODEL_ID:
        if params:
            raise ValueError('PhaseGridUNet does not accept architecture parameters')
    else:
        if set(params) - {'max_relative_distance'}:
            raise ValueError('unknown PhaseGridUNetV2 architecture parameter')
        params.setdefault('max_relative_distance', 47)
        value = params['max_relative_distance']
        if type(value) is not int or value < 0:
            raise ValueError('max_relative_distance must be a nonnegative integer')
    return architecture, params


def create_model(architecture=MODEL_ID, parameters=None):
    architecture, params = architecture_spec(architecture, parameters)
    return PhaseGridUNet() if architecture == MODEL_ID else PhaseGridUNetV2(**params)


def checkpoint_spec(checkpoint):
    if not isinstance(checkpoint, dict) or checkpoint.get('representation_id') != REPRESENTATION_ID:
        raise ValueError('incompatible phase checkpoint representation')
    model_id = checkpoint.get('model_id')
    if model_id == MODEL_ID:
        params = checkpoint.get('architecture_parameters', {})
    elif model_id == V2_MODEL_ID:
        params = checkpoint.get('architecture_parameters')
        if not isinstance(params, dict) or set(params) != {'max_relative_distance'}:
            raise ValueError('V2 checkpoint requires explicit architecture parameters')
    else:
        raise ValueError(f'unknown phase checkpoint architecture: {model_id!r}')
    spec = architecture_spec(model_id, params)
    config = checkpoint.get('config')
    if isinstance(config, dict):
        configured = architecture_spec(config.get('architecture', MODEL_ID), config.get('architecture_parameters'))
        if configured != spec:
            raise ValueError('checkpoint architecture and training configuration differ')
    return spec


def load_checkpoint_model(checkpoint, *, expected_spec=None):
    spec = checkpoint_spec(checkpoint)
    if expected_spec is not None and spec != architecture_spec(*expected_spec):
        raise ValueError('checkpoint architecture differs from requested architecture')
    model = create_model(*spec)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model
