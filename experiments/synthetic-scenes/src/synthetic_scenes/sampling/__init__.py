"""Reusable policy-based sampling. All random draws use the supplied generator."""
from collections.abc import Mapping
import colorsys
from datetime import date, timedelta
import math


MINE_DENSITY = (.12, .20)
PROGRESS_POLICY = {
    "lost_progress_range": (0.20, 0.95),
    "elapsed_seconds": (1, 999),
    "game_progress": {
        "hidden": 20,
        "early": 25,
        "mid": 30,
        "late": 20,
        "finished": 5,
    },
    "progress_range": {
        "early": (0.05, 0.25),
        "mid": (0.25, 0.65),
        "late": (0.65, 0.95),
    },
    "finished_status": {
        "won": 40,
        "lost": 60,
    },

}

DESKTOP_APPEARANCE = {
    'shell': {'taskbar': 60, 'dock': 25, 'top_panel': 15},
    'shell_styles': {'taskbar': {'modern': 75, 'classic': 25},
                     'dock': {'modern': 95, 'classic': 5},
                     'top_panel': {'modern': 80, 'classic': 20}},
    'color_scheme': {'modern': {'light': 55, 'dark': 45},
                     'classic': {'default': 70, 'dark': 30}},
    'visibility': {'show_taskbar': .90, 'show_dock': .85,
                   'show_status_bar': .95, 'show_top_panel': .95},
    'dock_height': {'small': {'range': (32, 47), 'weight': 10},
                    'medium': {'range': (48, 63), 'weight': 25},
                    'normal': {'range': (64, 80), 'weight': 45},
                    'large': {'range': (81, 96), 'weight': 15},
                    'extra_large': {'range': (97, 120), 'weight': 5}},
}


def validate_weights(weights, allowed, label):
    if not isinstance(weights, Mapping) or not weights or not set(weights) <= allowed:
        raise ValueError(f'invalid {label} choices')
    try:
        valid = all(type(w) in (int, float) and math.isfinite(w) and w >= 0 for w in weights.values())
        total = sum(weights.values()) if valid else 0
        valid = valid and math.isfinite(total) and total > 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f'{label} weights must be finite, nonnegative and have a positive total')


def validate_desktop_appearance(config):
    if not isinstance(config, Mapping) or set(config) != {'shell', 'shell_styles', 'color_scheme', 'visibility', 'dock_height'}:
        raise ValueError('desktop appearance must contain shell, style, color, visibility and dock policies')
    shells = {'taskbar', 'dock', 'top_panel'}
    validate_weights(config['shell'], shells, 'shell')
    styles = config['shell_styles']
    if not isinstance(styles, Mapping) or set(styles) != shells:
        raise ValueError('shell styles must specify every supported shell')
    for weights in styles.values():
        validate_weights(weights, {'modern', 'classic'}, 'shell style')
    schemes = config['color_scheme']
    if not isinstance(schemes, Mapping) or set(schemes) != {'modern', 'classic'}:
        raise ValueError('color schemes must specify both desktop styles')
    for style, allowed in (('modern', {'light', 'dark'}), ('classic', {'default', 'dark'})):
        validate_weights(schemes[style], allowed, 'color scheme')
    visibility = config['visibility']
    if not isinstance(visibility, Mapping) or set(visibility) != {'show_taskbar', 'show_dock', 'show_status_bar', 'show_top_panel'}:
        raise ValueError('visibility must specify every component')
    for probability in visibility.values():
        try:
            valid = type(probability) in (int, float) and math.isfinite(probability) and 0 <= probability <= 1
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError('visibility probabilities must be finite numbers in 0..1')
    groups = config['dock_height']
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError('dock height groups must be a nonempty mapping')
    weights = {}
    for name, group in groups.items():
        if not isinstance(group, Mapping) or set(group) != {'range', 'weight'}:
            raise ValueError('dock height groups require range and weight')
        bounds = group['range']
        if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                or any(type(v) is not int for v in bounds)
                or not 32 <= bounds[0] <= bounds[1] <= 120):
            raise ValueError('dock height ranges must be integers within 32..120')
        weights[name] = group['weight']
    validate_weights(weights, set(groups), 'dock height')


def scale_choices(weights):
    """Validate a scale distribution and return its positive-weight choices."""
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError('scale distribution must be a nonempty mapping')
    choices = {}
    for scale, weight in weights.items():
        try:
            valid_scale = type(scale) in (int, float) and math.isfinite(scale) and scale > 0
            valid_weight = type(weight) in (int, float) and math.isfinite(weight) and weight >= 0
        except OverflowError:
            valid_scale = valid_weight = False
        if not valid_scale or not valid_weight:
            raise ValueError('scale factors and weights must be finite; scales must be positive and weights nonnegative')
        if weight > 0:
            choices[scale] = weight
    try:
        valid_total = bool(choices) and math.isfinite(sum(choices.values()))
    except OverflowError:
        valid_total = False
    if not valid_total:
        raise ValueError('scale distribution must have a finite positive total weight')
    return choices



def choose(rng, weights, *, keys=None):
    if not isinstance(weights, Mapping):
        raise ValueError('distribution must be a weight mapping')
    validate_weights(weights, set(weights), "distribution")
    if keys is None:
        keys = sorted(weights)
    else:
        keys = tuple(keys)
        if len(keys) != len(weights) or set(keys) != set(weights):
            raise ValueError('distribution order must contain each choice exactly once')
    return rng.choices(keys, weights=[weights[key] for key in keys], k=1)[0]


def sample_scale(rng, weights):
    choices = scale_choices(weights)
    return next(iter(choices)) if len(choices) == 1 else choose(rng, choices)


def _bounds(bounds, label, *, integer=False, minimum=None, maximum=None):
    types = (int,) if integer else (int, float)
    try:
        valid = (isinstance(bounds, (tuple, list)) and len(bounds) == 2
                 and all(type(value) in types and math.isfinite(value) for value in bounds)
                 and bounds[0] <= bounds[1]
                 and (minimum is None or bounds[0] >= minimum)
                 and (maximum is None or bounds[1] <= maximum))
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f'Invalid {label} bounds')


def sample_dimensions(rng, row_range, column_range):
    _bounds(row_range, 'row', integer=True, minimum=1)
    _bounds(column_range, 'column', integer=True, minimum=1)
    return rng.randint(*row_range), rng.randint(*column_range)


def sample_mine_count(rng, rows, columns, density=MINE_DENSITY):
    _bounds(density, 'mine density', minimum=0, maximum=1)
    if (type(rows) is not int or type(columns) is not int or rows < 1 or columns < 1
            or rows * columns < 2 or not 0 < density[0] <= density[1] < 1):
        raise ValueError("Mine density requires at least two cells and bounds inside (0, 1)")
    area = rows * columns
    return max(1, min(area - 1, round(area * rng.uniform(*density))))


def sample_board(rng, groups, density):
    category = choose(rng, {name: group["weight"] for name, group in groups.items()})
    group = groups[category]
    if "size" in group:
        size = group["size"]
        if (not isinstance(size, (tuple, list)) or len(size) != 2
                or any(type(value) is not int or value < 1 for value in size)
                or size[0] * size[1] < 2):
            raise ValueError('Invalid board size')
        rows, columns = size
    else:
        rows, columns = sample_dimensions(rng, group["rows"], group["columns"])
    if "mines" in group:
        mines = group["mines"]
        if type(mines) is not int or not 0 < mines < rows * columns:
            raise ValueError("Infeasible fixed mine count")
    else:
        mines = sample_mine_count(rng, rows, columns, density)
    return rows, columns, mines


def sample_progress(rng, policy):
    validate_weights(policy['game_progress'], {'hidden', 'early', 'mid', 'late', 'finished'}, 'game progress')
    validate_weights(policy['finished_status'], {'won', 'lost'}, 'finished status')
    _bounds(policy['lost_progress_range'], 'lost progress', minimum=0, maximum=1)
    for category in ('early', 'mid', 'late'):
        _bounds(policy['progress_range'][category], 'active progress', minimum=0, maximum=1)
    category = choose(rng, policy["game_progress"])
    if category == "hidden":
        return category, "new", 0.
    if category == "finished":
        status = choose(rng, policy["finished_status"])
        progress = 1. if status == "won" else rng.uniform(*policy["lost_progress_range"])
        return category, status, progress
    return category, "active", rng.uniform(*policy["progress_range"][category])


def sample_elapsed(rng, status, bounds=(1, 999)):
    _bounds(bounds, 'elapsed time', integer=True, minimum=0)
    if status not in {'new', 'active', 'won', 'lost'}:
        raise ValueError('Invalid game status')
    return 0 if status == "new" else rng.randint(*bounds)


def sample_target_and_markers(rng, status, *, targeted_fraction, new_fraction, target_weights,
                              marker_probability, marker_range):
    if status not in {'new', 'active', 'won', 'lost'}:
        raise ValueError('Invalid game status')
    if (type(targeted_fraction) not in (int, float) or type(new_fraction) not in (int, float)
            or not 0 <= targeted_fraction <= 1 or not 0 <= new_fraction <= 1
            or targeted_fraction + new_fraction > 1):
        raise ValueError('Invalid target or new-game fraction')
    if status != 'new' and new_fraction == 1:
        raise ValueError('Non-new status is impossible with new_fraction=1')
    if not isinstance(target_weights, Mapping):
        raise ValueError('Invalid target weights')
    validate_weights(target_weights, set(target_weights), 'target')
    if (not isinstance(marker_probability, Mapping)
            or not set(marker_probability) <= {'active', 'lost'}
            or any(type(value) not in (int, float) or not 0 <= value <= 1
                   for value in marker_probability.values())):
        raise ValueError('Invalid marker probabilities')
    _bounds(marker_range, 'marker count', integer=True, minimum=1)
    target = None
    if status != "new" and rng.random() < targeted_fraction / (1 - new_fraction):
        target = choose(rng, target_weights)
    count = 0
    if status in marker_probability and rng.random() < marker_probability[status]:
        count = rng.randint(*marker_range)
    return target, count


def sample_desktop(rng, config, *, accents=None):
    validate_desktop_appearance(config)
    if accents is not None:
        policies = accents['custom_accent']
        if not isinstance(policies, Mapping) or set(policies) != {'modern', 'classic'}:
            raise ValueError('Invalid accent styles')
        for weights in policies.values():
            if not isinstance(weights, Mapping) or any(type(key) is not bool for key in weights):
                raise ValueError('Invalid accent choices')
            validate_weights(weights, {False, True}, 'accent')
        _bounds(accents['accent_saturation'], 'accent saturation', minimum=0, maximum=1)
        _bounds(accents['accent_lightness'], 'accent lightness', minimum=0, maximum=1)
    shell = choose(rng, config['shell'])
    style = choose(rng, config['shell_styles'][shell])
    desktop = {'shell': shell, 'style': style, 'color_scheme': choose(rng, config['color_scheme'][style]),
               'accent_color': None, 'clock_time': '10:08', 'clock_date': '2025/06/12'}
    if accents is not None:
        if choose(rng, accents["custom_accent"][style]):
            hue = rng.random()
            saturation = rng.uniform(*accents["accent_saturation"])
            lightness = rng.uniform(*accents["accent_lightness"])
            rgb = colorsys.hls_to_rgb(hue, lightness, saturation)
            desktop["accent_color"] = "#{:02X}{:02X}{:02X}".format(*(round(v * 255) for v in rgb))
        day = date(2020, 1, 1) + timedelta(days=rng.randrange(365 * 7))
        desktop.update(clock_date=day.strftime("%m/%d/%Y"),
                       clock_time=f"{rng.randrange(24):02d}:{rng.randrange(60):02d}")
    relevant = {'taskbar': ('show_taskbar',), 'dock': ('show_dock', 'show_status_bar'),
                'top_panel': ('show_top_panel',)}[shell]
    for name in relevant:
        desktop[name] = rng.random() < config['visibility'][name]
    if shell == 'dock' and desktop['show_dock']:
        groups = config['dock_height']
        group = choose(rng, {name: value['weight'] for name, value in groups.items()})
        desktop['dock_height'] = rng.randint(*groups[group]['range'])
    return desktop


def typed_weights(weights, kind):
    """Restore JSON's stringified scale, count and boolean distribution keys."""
    if not isinstance(weights, Mapping):
        raise ValueError("Expected a weight mapping")
    result = {}
    for key, value in weights.items():
        original = None
        if isinstance(key, str):
            if kind is bool:
                if key not in ("true", "false"):
                    raise ValueError(f"Invalid boolean weight key: {key}")
                key = key == "true"
            elif kind is int:
                key = int(key)
            else:
                original = key
                key = float(key)
        if type(key) is not kind and not (kind is float and type(key) is int):
            raise ValueError(f"Invalid or duplicate distribution key: {key}")
        key = kind(key)
        if key in result:
            raise ValueError(f"Invalid or duplicate distribution key: {key}")
        # JSON snapshots stringify float keys using their canonical form.
        if original is not None and str(key) != original:
            raise ValueError(f"Invalid scale distribution key: {original}")
        result[key] = value
    return result


def sample_attempt_seed(seed, split, index, attempt, stream):
    return f"{seed}:{split}:{index}:{attempt}:{stream}"
