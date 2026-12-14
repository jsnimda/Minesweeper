"""Renderer-independent validation of the cell-specific gameplay mixture."""


def validate_normal_options(probability, density, standard_counts):
    if type(probability) not in (int, float) or not 0 <= probability <= 1:
        raise ValueError("Invalid normal_probability")
    if (not isinstance(density, (tuple, list)) or len(density) != 2
            or any(type(v) not in (int, float) for v in density)
            or not 0 < density[0] <= density[1] < 1):
        raise ValueError("Invalid normal_mine_density_range")
    if type(standard_counts) is not bool:
        raise ValueError("Invalid normal_use_standard_mine_counts")
    return tuple(density)


def validate_random_probability(normal_probability, random_probability):
    if (type(random_probability) not in (int, float) or not 0 <= random_probability <= 1
            or normal_probability + random_probability > 1):
        raise ValueError("Invalid random_probability")
