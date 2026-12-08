"""Prepare a single ordinary or application-focused negative observation."""
import math

from synthetic_scenes.sampling.utils import choose

from ..recognition.adaptive_recognition import AdaptiveSettings
from ..recognition.observation_planning import known_rectangle, prepare_observations
from synthetic_scenes.source_rejection import SourceRejected


def _axis_start(rng, image_length, crop_length, visible_start, visible_end):
    # At least half of the smaller of the crop and visible window on this axis.
    overlap = min(crop_length, visible_end - visible_start) / 2
    low = max(0, math.ceil(visible_start + overlap - crop_length))
    high = min(image_length - crop_length, math.floor(visible_end - overlap))
    if low > high:
        raise SourceRejected('hard-negative application cannot be sampled')
    return rng.randint(low, high)


def preprocess_negative(image, annotations, provenance, rng):
    """Return a negative tile, no geometry, and observation provenance."""
    objective = provenance['objective']
    if objective not in ('negative', 'hard_negative') or annotations['boards']:
        raise ValueError('negative source must have a negative objective and no boards')
    settings = AdaptiveSettings()
    scale = choose(rng, {1.0: 80, .5: 20})
    width = min(image.width, math.floor(settings.tile_size[0] / scale))
    height = min(image.height, math.floor(settings.tile_size[1] / scale))
    if width <= 0 or height <= 0:
        raise SourceRejected('negative screenshot has no content')
    app = provenance.get('designated_application')
    if objective == 'hard_negative':
        if app is None:
            raise ValueError('hard-negative application is missing')
        left, top, right, bottom = app['captured_visible_bounds']
        left, top = max(0., left), max(0., top)
        right, bottom = min(image.width, right), min(image.height, bottom)
        if right - left < 16 or bottom - top < 16:
            raise SourceRejected('hard-negative application has insufficient visible content')
        x = _axis_start(rng, image.width, width, left, right)
        y = _axis_start(rng, image.height, height, top, bottom)
    else:
        x = rng.randint(0, image.width - width)
        y = rng.randint(0, image.height - height)
    crop = (x, y, x + width, y + height)
    plan = prepare_observations(image, crop, scale=scale, tile_size=settings.tile_size, overlap=settings.overlap)
    if len(plan.tiles) != 1:
        raise ValueError('negative crop does not fit one tile')
    tile = plan.tiles[0]
    known_box = known_rectangle(tile.known_mask)
    if known_box is None:
        raise SourceRejected('negative observation has no known pixels')
    metadata = {'known_box': known_box, 'known_pixel_fraction': float(tile.known_mask.mean()),
                'objective': objective, 'requested_crop': crop, 'nominal_scale': scale,
                'actual_scale': (plan.transform.scale_x, plan.transform.scale_y),
                'selected_tile_box': tile.box}
    if objective == 'hard_negative':
        overlap_width = max(0., min(crop[2], right) - max(crop[0], left))
        overlap_height = max(0., min(crop[3], bottom) - max(crop[1], top))
        metadata['designated_application'] = dict(app)
        metadata['visible_application_box_in_tile'] = tuple(
            float(value) for value in tile.screen_to_input((left, top, right, bottom)))
        metadata['visible_application_coverage'] = overlap_width * overlap_height / ((right-left) * (bottom-top))
        metadata['application_fraction_of_crop'] = overlap_width * overlap_height / (width * height)
    return tile.image, None, metadata
