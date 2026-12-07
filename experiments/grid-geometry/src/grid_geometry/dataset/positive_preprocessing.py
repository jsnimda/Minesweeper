"""Prepare one positive geometry tile using the inference observation path."""
from dataclasses import asdict
import math

from ..phase.adaptive_recognition import AdaptiveSettings
from ..phase.decoder import DecoderSettings
from ..phase.observation_planning import prepare_observations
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
    geometry = captured_geometry(annotations, provenance)
    left, top, right, bottom = geometry.visible_box
    if left < 0 or top < 0 or right > image.width or bottom > image.height:
        raise SourceRejected('positive board extends outside the screenshot')
    px, py = math.ceil(geometry.pitch_x), math.ceil(geometry.pitch_y)
    crop = (math.floor(left - px), math.floor(top - py),
            math.ceil(right + px), math.ceil(bottom + py))
    width, height = crop[2] - crop[0], crop[3] - crop[1]
    settings = AdaptiveSettings()
    decoder = DecoderSettings()
    scale = None
    for index in range(settings.search.max_trials):
        candidate = settings.search.initial_scale * settings.search.scale_multiplier ** index
        sx = max(1, round(width * candidate)) / width
        sy = max(1, round(height * candidate)) / height
        if (decoder.min_pitch <= geometry.pitch_x * sx <= decoder.max_pitch
                and decoder.min_pitch <= geometry.pitch_y * sy <= decoder.max_pitch):
            scale = candidate
            break
    if scale is None:
        raise SourceRejected('no inference scale supports both source pitches')
    # Leave room for the existing soft occupancy transition at screenshot
    # edges where the requested crop contains black off-image padding.
    if ((crop[0] < 0 and left < geometry.pitch_x / 2)
            or (crop[1] < 0 and top < geometry.pitch_y / 2)
            or (crop[2] > image.width and image.width - right < geometry.pitch_x / 2)
            or (crop[3] > image.height and image.height - bottom < geometry.pitch_y / 2)):
        raise SourceRejected('positive board is too close to off-image padding')
    plan = prepare_observations(image, crop, scale=scale,
                                tile_size=settings.tile_size, overlap=settings.overlap)
    eligible = []
    for tile in plan.tiles:
        origin = tile.screen_to_input((geometry.origin_x, geometry.origin_y))
        pitch = tile.pitch_to_input((geometry.pitch_x, geometry.pitch_y))
        box = tile.screen_to_input(geometry.visible_box)
        transformed = PhaseGeometry(float(origin[0]), float(origin[1]), float(pitch[0]), float(pitch[1]),
                                    tuple(float(v) for v in box))
        x0, y0 = max(0, box[0]), max(0, box[1])
        x1, y1 = min(tile.box[2] - tile.box[0], box[2]), min(tile.box[3] - tile.box[1], box[3])
        periods = (max(0., x1 - x0) / pitch[0], max(0., y1 - y0) / pitch[1])
        if min(periods) >= 3:
            eligible.append((tile, transformed, tuple(float(v) for v in periods)))
    if not eligible:
        raise SourceRejected('no tile has three visible grid periods on both axes')
    tile, transformed, periods = rng.choice(eligible)
    box = transformed.visible_box
    tile_width, tile_height = tile.box[2] - tile.box[0], tile.box[3] - tile.box[1]
    overlap_width = max(0., min(tile_width, box[2]) - max(0, box[0]))
    overlap_height = max(0., min(tile_height, box[3]) - max(0, box[1]))
    sides = {'left': 0 <= box[0] <= tile_width, 'top': 0 <= box[1] <= tile_height,
             'right': 0 <= box[2] <= tile_width, 'bottom': 0 <= box[3] <= tile_height}
    truncated = {'left': box[0] < 0, 'top': box[1] < 0,
                 'right': box[2] > tile_width, 'bottom': box[3] > tile_height}
    metadata = {'objective': 'positive', 'captured_geometry': asdict(geometry), 'requested_crop': crop,
                'nominal_scale': scale, 'actual_scale': (plan.transform.scale_x, plan.transform.scale_y),
                'tile_layout': plan.layout, 'selected_tile_box': tile.box, 'eligible_tiles': len(eligible),
                'effective_pitch': (transformed.pitch_x, transformed.pitch_y), 'visible_periods': periods,
                'visible_sides': sides, 'truncated_sides': truncated,
                'board_coverage_fraction': overlap_width * overlap_height / ((box[2] - box[0]) * (box[3] - box[1]))}
    return tile.image, transformed, metadata
