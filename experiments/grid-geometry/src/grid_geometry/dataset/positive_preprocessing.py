"""Prepare one positive geometry tile using the inference observation path."""
from dataclasses import asdict
import math

from .targets import PhaseGeometry
from synthetic_scenes.source_rejection import SourceRejected


def rendered_geometry(board, *, scale=(1., 1.), parameters=None):
    """Recover ideal lattice geometry using rendered coordinates and native style parameters."""
    sx, sy = scale
    if not all(math.isfinite(v) and v > 0 for v in (sx, sy)):
        raise ValueError('invalid capture scale')
    params = board['style_parameters'] if parameters is None else parameters
    left, top, right, bottom = board['boxes']['grid']
    gap = params['gap']
    return PhaseGeometry(left - gap * sx / 2, top - gap * sy / 2,
                         params['pitch_x'] * sx, params['pitch_y'] * sy,
                         (left, top, right, bottom))


def captured_geometry(annotations, provenance):
    """Recover captured geometry from the native renderer and capture transform."""
    boards = annotations['boards']
    native = provenance['native_annotations']['boards']
    if len(boards) != 1 or len(native) != 1 or boards[0]['board_id'] != native[0]['board_id']:
        raise ValueError('positive source must contain one matching board')
    return rendered_geometry(boards[0], scale=provenance['capture_transform']['actual_scale'],
                             parameters=native[0]['style_parameters'])


def preprocess_positive(image, annotations, provenance, rng):
    """Return one prepared image, tile geometry and metadata.

    Raises ValueError when the source has no supported scale or eligible tile.
    The caller is responsible for retrying with an independent screenshot.
    """
    from .observation_layout import OBSERVATION_TILE_SIZE, OBSERVATION_OVERLAP
    from ..recognition.adaptive_search import SearchSettings
    from ..recognition.frequency import LatticeSettings
    from ..recognition.observation_planning import known_rectangle, prepare_observations

    geometry = captured_geometry(annotations, provenance)
    left, top, right, bottom = geometry.visible_box
    if left < 0 or top < 0 or right > image.width or bottom > image.height:
        raise SourceRejected('positive board extends outside the screenshot')
    px, py = math.ceil(geometry.pitch_x), math.ceil(geometry.pitch_y)
    crop = (math.floor(left - px), math.floor(top - py),
            math.ceil(right + px), math.ceil(bottom + py))
    width, height = crop[2] - crop[0], crop[3] - crop[1]
    settings = SearchSettings()
    lattice = LatticeSettings()
    scale = None
    for index in range(settings.max_trials):
        candidate = settings.initial_scale * settings.scale_multiplier ** index
        sx = max(1, round(width * candidate)) / width
        sy = max(1, round(height * candidate)) / height
        if (lattice.min_pitch <= geometry.pitch_x * sx <= lattice.max_pitch
                and lattice.min_pitch <= geometry.pitch_y * sy <= lattice.max_pitch):
            scale = candidate
            break
    if scale is None:
        raise SourceRejected('no inference scale supports both source pitches')
    plan = prepare_observations(image, crop, scale=scale,
                                tile_size=OBSERVATION_TILE_SIZE, overlap=OBSERVATION_OVERLAP)
    eligible = []
    for tile in plan.tiles:
        origin = tile.screen_to_input((geometry.origin_x, geometry.origin_y))
        pitch = tile.pitch_to_input((geometry.pitch_x, geometry.pitch_y))
        box = tile.screen_to_input(geometry.visible_box)
        transformed = PhaseGeometry(float(origin[0]), float(origin[1]), float(pitch[0]), float(pitch[1]),
                                    tuple(float(v) for v in box))
        known_box = known_rectangle(tile.known_mask)
        if known_box is None:
            continue
        x0, y0 = max(known_box[0], box[0]), max(known_box[1], box[1])
        x1, y1 = min(known_box[2], box[2]), min(known_box[3], box[3])
        periods = (max(0., x1 - x0) / pitch[0], max(0., y1 - y0) / pitch[1])
        if min(periods) >= 3:
            eligible.append((tile, transformed, tuple(float(v) for v in periods)))
    if not eligible:
        raise SourceRejected('no tile has three visible grid periods on both axes')
    tile, transformed, periods = rng.choice(eligible)
    box = transformed.visible_box
    known_box = known_rectangle(tile.known_mask)
    kl, kt, kr, kb = known_box
    overlap_width = max(0., min(kr, box[2]) - max(kl, box[0]))
    overlap_height = max(0., min(kb, box[3]) - max(kt, box[1]))
    sides = {'left': kl <= box[0] < kr, 'top': kt <= box[1] < kb,
             'right': kl <= box[2] < kr, 'bottom': kt <= box[3] < kb}
    truncated = {'left': box[0] < kl, 'top': box[1] < kt,
                 'right': box[2] >= kr, 'bottom': box[3] >= kb}
    metadata = {'known_box': known_box, 'known_pixel_fraction': float(tile.known_mask.mean()),
                'objective': 'positive', 'captured_geometry': asdict(geometry), 'requested_crop': crop,
                'nominal_scale': scale, 'actual_scale': (plan.transform.scale_x, plan.transform.scale_y),
                'tile_layout': plan.layout, 'selected_tile_box': tile.box, 'eligible_tiles': len(eligible),
                'effective_pitch': (transformed.pitch_x, transformed.pitch_y), 'visible_periods': periods,
                'visible_sides': sides, 'truncated_sides': truncated,
                'board_coverage_fraction': overlap_width * overlap_height / ((box[2] - box[0]) * (box[3] - box[1]))}
    return tile.image, transformed, metadata
