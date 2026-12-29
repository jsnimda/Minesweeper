"""Extend a physical grid to its full regular lattice before capture resizing."""
from PIL import Image

from synthetic_scenes.coordinates import transform_board

from .augmentation import augment_scene
from .image_geometry import capture_size, within_image_budget
from .sampling.board import sample_target_pitch
from .sampling.capture import resolve_downsampling
from .source_rejection import SourceRejected


def padded_size(grid_size, gap):
    pad = (gap + 1) // 2
    return tuple(n + 2 * pad for n in grid_size)


def lattice_edges(count, pitch, gap, scale):
    origin = (gap + 1) // 2 - gap / 2
    return [(origin + i * pitch) * scale for i in range(count + 1)]


def pad_grid(image, annotations, *, background):
    """Add at most ceil(gap/2) pixels per side, without resizing cell pixels.

    A one-pixel odd-gap surplus leaves a half-pixel lattice inset on each side.
    The renderer's physical grid box stays distinct from the extraction lattice.
    """
    board, = annotations['boards']
    params = board['style_parameters']
    gap = params['gap']
    pad = (gap + 1) // 2
    size = padded_size(image.size, gap)
    if pad:
        padded = Image.new('RGB', size, background)
        padded.paste(image, (pad, pad))
        image = padded
    full = transform_board(board, dx=pad, dy=pad)
    full['x_edges'] = lattice_edges(board['columns'], params['pitch_x'], gap, 1.)
    full['y_edges'] = lattice_edges(board['rows'], params['pitch_y'], gap, 1.)
    full['grid_origin'] = (full['x_edges'][0], full['y_edges'][0])
    return image, dict(annotations, size=size, boards=[full])


def capture_grid(image, annotations, *, rng, policy, sampled, budget, rerender=None, target_pitch=None):
    """Capture a rendered grid once, with optional lattice padding and target pitch."""
    board, = annotations["boards"]
    params = board["style_parameters"]
    target = target_pitch
    if target is None:
        target = sample_target_pitch(rng, policy=policy, rows=board["rows"], columns=board["columns"])
    capture = sampled["capture"]
    metadata = sampled["metadata"]["capture"]
    if not within_image_budget(image.size, budget):
        raise SourceRejected("Native source exceeds image budget", reason="source_budget")
    if target is not None:
        pitch = params["pitch_x"]
        gap = params["gap"]
        if (pitch != params["pitch_y"] or pitch <= gap or gap < 0 or
                image.size != (board["columns"] * pitch - gap, board["rows"] * pitch - gap)):
            raise SourceRejected("Expected a positive square native pitch")
        size = padded_size(image.size, params["gap"])
        factor = target / pitch
        captured = capture_size(size, factor)
        if not within_image_budget(size, budget) or not within_image_budget(captured, budget):
            raise SourceRejected("Padded or captured source exceeds image budget", reason="source_budget")
        scales = tuple(after / before for before, after in zip(size, captured, strict=True))
        if rerender is not None and scales != (1., 1.):
            image, annotations = rerender(scales)
            updated = annotations["boards"][0]["style_parameters"]
            if any(updated[key] != params[key] for key in ("pitch_x", "pitch_y", "gap")):
                raise SourceRejected("Capture-scale adjustment changed native geometry")
        background = None
        if params["gap"]:
            from .minesweeper.styles import microsoft, rounded
            module = {"microsoft": microsoft, "rounded": rounded}[board["style"]]
            palette = params.get("effective_palette", {}).get("surfaces")
            color = int(module.background_color(palette=palette))
            background = tuple((color >> shift) & 255 for shift in (16, 8, 0))
        image, annotations = pad_grid(image, annotations, background=background)
        method = resolve_downsampling(rng, capture["resampling"], scale=min(scales),
                                      downsampling_weights=policy.capture.downsampling_weights)
        capture.update(resize_factor=factor, resampling=method)
        metadata.update(resize_factor=factor, resampling=method)
    if not within_image_budget(capture_size(image.size, capture["resize_factor"]), budget):
        raise SourceRejected("Captured source exceeds image budget", reason="source_budget")
    image, annotations = augment_scene(image, annotations, **capture)
    return image, annotations, target
