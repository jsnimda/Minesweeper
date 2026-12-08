"""Select observation intent once before sampling independent sources."""
from synthetic_scenes.sampling.utils import choose

from .policy import ObservationPolicy


def select_observation(rng, policy):
    """Draw a fixed objective and scale reference for one output sample."""
    if not isinstance(policy, ObservationPolicy):
        raise ValueError("policy must be an ObservationPolicy")
    negative = rng.random() < policy.negative_probability
    if negative:
        kind = choose(rng, policy.negative_objective_weights)
    else:
        objective = "boundary" if rng.random() < policy.boundary_probability else "interior"
    band = choose(rng, policy.pitch_distribution)
    pitch = rng.uniform(*band)
    if negative:
        return {
            "objective": "negative" if kind == "ordinary" else "hard_negative",
            "pitch_band": band,
            "reference_pitch": pitch,
            "reference_cell_size": rng.randint(12, 64),
        }
    return {
        "objective": objective,
        "pitch_band": band,
        "desired_pitch": pitch,
    }


def select_source_mode(rng, policy, objective):
    """Draw a scene mode conditional on the fixed observation objective."""
    key = "negative" if objective in ("negative", "hard_negative") else objective
    if key not in policy.source_mode_weights:
        raise ValueError("invalid observation objective")
    return choose(rng, policy.source_mode_weights[key])
