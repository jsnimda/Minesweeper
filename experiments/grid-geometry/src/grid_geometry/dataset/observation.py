"""Sample and resample one continuous geometry observation."""
from dataclasses import asdict
import math

from PIL import Image
from synthetic_scenes.source_rejection import SourceRejected
from synthetic_scenes.sampling.capture import resolve_downsampling

from ..sampling.planning import anchor_interval, interior_interval, minimize_padding, overlap_interval
from .positive_preprocessing import captured_geometry


INPUT_SIZE = (384, 384)


def _support(method, scale):
    radius = {
        Image.Resampling.NEAREST: 0.0,
        Image.Resampling.BILINEAR: 1.0,
        Image.Resampling.BICUBIC: 2.0,
        Image.Resampling.LANCZOS: 3.0,
    }
    if method not in radius:
        raise ValueError("unsupported observation interpolation")
    return radius[method] * max(1.0, 1.0 / scale)


def resample_observation(image, crop, method, size=INPUT_SIZE):
    """Resize one fractional source box; return a conservative known rectangle."""
    left, top, right, bottom = crop
    width, height = size
    sx = width / (right - left)
    sy = height / (bottom - top)
    margin_x = _support(method, sx)
    margin_y = _support(method, sy)
    pad_left = max(0, math.ceil(-left + margin_x))
    pad_top = max(0, math.ceil(-top + margin_y))
    pad_right = max(0, math.ceil(right - image.width + margin_x))
    pad_bottom = max(0, math.ceil(bottom - image.height + margin_y))
    # Crop to the needed native region before padding, keeping the resize box fractional.
    x0 = max(0, math.floor(left - margin_x))
    y0 = max(0, math.floor(top - margin_y))
    x1 = min(image.width, math.ceil(right + margin_x))
    y1 = min(image.height, math.ceil(bottom + margin_y))
    if x0 >= x1 or y0 >= y1:
        raise SourceRejected("observation contains no source pixels")
    origin_x = min(x0, math.floor(left - margin_x), 0) if pad_left else x0
    origin_y = min(y0, math.floor(top - margin_y), 0) if pad_top else y0
    end_x = max(x1, math.ceil(right + margin_x), image.width) if pad_right else x1
    end_y = max(y1, math.ceil(bottom + margin_y), image.height) if pad_bottom else y1
    padded = Image.new(image.mode, (end_x - origin_x, end_y - origin_y), 0)
    padded.paste(image.crop((x0, y0, x1, y1)), (x0 - origin_x, y0 - origin_y))
    box = (left - origin_x, top - origin_y, right - origin_x, bottom - origin_y)
    result = padded.resize(size, resample=method, box=box)

    def axis_known(start, length, scale, count, margin):
        # Nearest selects the source pixel containing the mapped output center.
        low = math.ceil((margin - start) * scale - 0.5)
        high = math.ceil((length - margin - start) * scale - 0.5)
        return (max(0, low), min(count, high))

    kl, kr = axis_known(left, image.width, sx, width, margin_x)
    kt, kb = axis_known(top, image.height, sy, height, margin_y)
    if kl >= kr or kt >= kb:
        raise SourceRejected("observation contains no known pixels")
    known = (kl, kt, kr, kb)
    return result, known, (sx, sy)


def _draw(rng, interval, source_size, crop_size):
    low, high = minimize_padding(interval, source_size, crop_size)
    return rng.uniform(low, high)


def _known_bounds(image, scale, method):
    margin = _support(method, scale)
    return (margin, margin, image.width - margin, image.height - margin)


def preprocess_observation(image, annotations, provenance, rng, selection, policy):
    """Plan and render a positive or negative observation from one source."""
    objective = selection["objective"]
    method = provenance["capture_parameters"]["resampling"]
    positive = objective in ("boundary", "interior")
    geometry = captured_geometry(annotations, provenance) if positive else None
    scale = (selection["desired_pitch"] / geometry.pitch_x if positive else
             selection["reference_pitch"] / selection["reference_cell_size"])
    method = resolve_downsampling(rng, method, scale=scale,
                                  downsampling_weights=provenance.get("observation_downsampling_weights"))
    provenance["observation_interpolation"] = method.name
    crop_width = INPUT_SIZE[0] / scale
    crop_height = INPUT_SIZE[1] / scale
    known_source = _known_bounds(image, scale, method)
    anchor = None
    if positive:
        left, top, right, bottom = geometry.visible_box
        kl, kt, kr, kb = known_source
        if objective == "interior":
            x_interval = interior_interval(left, right, crop_width)
            y_interval = interior_interval(top, bottom, crop_height)
        else:
            candidates = []
            for side in ("left", "right", "top", "bottom"):
                vertical = side in ("left", "right")
                start, end = (left, right) if vertical else (top, bottom)
                known_start, known_end = (kl, kr) if vertical else (kt, kb)
                extent = crop_width if vertical else crop_height
                pitch = geometry.pitch_x if vertical else geometry.pitch_y
                primary = anchor_interval(start, end, extent, known_start, known_end, pitch,
                    policy.boundary_position_range, policy.min_interior_periods,
                    policy.min_exterior_periods, leading=side in ("left", "top"))
                free_start, free_end = ((max(top, kt), min(bottom, kb)) if vertical else
                                        (max(left, kl), min(right, kr)))
                free_crop = crop_height if vertical else crop_width
                free_pitch = geometry.pitch_y if vertical else geometry.pitch_x
                free_min = max(policy.min_free_axis_fraction * free_crop,
                               policy.min_interior_periods * free_pitch)
                free = (overlap_interval(free_start, free_end, free_crop, free_min)
                        if free_start < free_end else None)
                if primary is not None and free is not None:
                    candidates.append((side, primary if vertical else free, free if vertical else primary))
            if not candidates:
                raise SourceRejected("no feasible boundary anchor")
            anchor, x_interval, y_interval = rng.choice(candidates)
    else:
        if annotations["boards"]:
            raise ValueError("negative source contains a board")
        app = provenance.get("designated_application")
        if objective == "hard_negative":
            if app is None:
                raise ValueError("hard negative lacks application")
            left, top, right, bottom = app["captured_visible_bounds"]
            if right - left < 16 or bottom - top < 16:
                raise SourceRejected("hard-negative application has insufficient visible content")
            x_interval = overlap_interval(left, right, crop_width,
                policy.hard_negative_min_overlap_ratio * min(crop_width, right - left))
            y_interval = overlap_interval(top, bottom, crop_height,
                policy.hard_negative_min_overlap_ratio * min(crop_height, bottom - top))
        else:
            x_interval = (min(0.0, image.width - crop_width), max(0.0, image.width - crop_width))
            y_interval = (min(0.0, image.height - crop_height), max(0.0, image.height - crop_height))
    x = _draw(rng, x_interval, image.width, crop_width)
    y = _draw(rng, y_interval, image.height, crop_height)
    crop = (x, y, x + crop_width, y + crop_height)
    tile, known, actual_scale = resample_observation(image, crop, method)
    sx, sy = actual_scale
    metadata = {
        "objective": objective,
        "source_crop": crop,
        "nominal_scale": scale,
        "actual_scale": actual_scale,
        "interpolation": method.name,
        "known_box": known,
        "known_pixel_fraction": (known[2] - known[0]) * (known[3] - known[1]) / (INPUT_SIZE[0] * INPUT_SIZE[1]),
        "anchor_side": anchor,
    }
    if not positive:
        if objective == "hard_negative":
            known_source_box = (x + known[0] / sx, y + known[1] / sy,
                                x + known[2] / sx, y + known[3] / sy)
            visible_width = max(0.0, min(right, known_source_box[2]) - max(left, known_source_box[0]))
            visible_height = max(0.0, min(bottom, known_source_box[3]) - max(top, known_source_box[1]))
            if (visible_width < policy.hard_negative_min_overlap_ratio * min(crop_width, right - left)
                    or visible_height < policy.hard_negative_min_overlap_ratio * min(crop_height, bottom - top)):
                raise SourceRejected("hard-negative overlap lost after resampling")
            metadata["visible_application_overlap"] = (visible_width, visible_height)
        return tile, None, metadata
    transformed = geometry.transformed(sx, sy, -x * sx, -y * sy)
    left, top, right, bottom = transformed.visible_box
    kl, kt, kr, kb = known
    periods = (max(0.0, min(right, kr) - max(left, kl)) / transformed.pitch_x,
               max(0.0, min(bottom, kb) - max(top, kt)) / transformed.pitch_y)
    if min(periods) + 1e-9 < policy.min_interior_periods:
        raise SourceRejected("insufficient visible interior periods")
    sides = {
        "left": kl <= left < kr,
        "right": kl <= right < kr,
        "top": kt <= top < kb,
        "bottom": kt <= bottom < kb,
    }
    truncated = {
        "left": left < kl,
        "right": right >= kr,
        "top": top < kt,
        "bottom": bottom >= kb,
    }
    metadata.update({
        "captured_geometry": asdict(geometry),
        "effective_pitch": (transformed.pitch_x, transformed.pitch_y),
        "visible_periods": periods,
        "visible_sides": sides,
        "truncated_sides": truncated,
        "board_coverage_fraction": (periods[0] * transformed.pitch_x * periods[1] * transformed.pitch_y
                                    / ((right - left) * (bottom - top))),
    })
    if anchor:
        position = {"left": left / INPUT_SIZE[0], "right": right / INPUT_SIZE[0],
                    "top": top / INPUT_SIZE[1], "bottom": bottom / INPUT_SIZE[1]}[anchor]
        exterior = {"left": (left - kl) / transformed.pitch_x,
                    "right": (kr - right) / transformed.pitch_x,
                    "top": (top - kt) / transformed.pitch_y,
                    "bottom": (kb - bottom) / transformed.pitch_y}[anchor]
        if (not sides[anchor] or exterior + 1e-9 < policy.min_exterior_periods
                or not policy.boundary_position_range[0] <= position <= policy.boundary_position_range[1]):
            raise SourceRejected("boundary evidence lost after resampling")
        free_extent = periods[1] * transformed.pitch_y if anchor in ("left", "right") else periods[0] * transformed.pitch_x
        if free_extent + 1e-9 < policy.min_free_axis_fraction * INPUT_SIZE[0]:
            raise SourceRejected("insufficient free-axis extent")
        metadata["anchor_position"] = position
        metadata["anchor_exterior_periods"] = exterior
    return tile, transformed, metadata
