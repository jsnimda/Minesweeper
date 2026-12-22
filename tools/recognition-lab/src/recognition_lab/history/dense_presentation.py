"""Resolve and decode recorded diagnostic evidence for the shared viewer."""

from dataclasses import dataclass

from numbers import Integral

import numpy as np
from PIL import Image

from grid_geometry.preprocessing import ImageTransform
from grid_geometry.recognition.observation_planning import (
    PreparedTile, TileCoordinates, render_tile_canvas, resize_requested_crop,
)

from ..inspection.dense_inspection import CHANNEL_NAMES
from .result_snapshots import DenseInspectionSnapshot


def dense_outputs(state, observation_id):
    if observation_id is None:
        return ()
    return tuple(item for item in state.results_for(observation_id)
                 if item.reference.artifact_type == 'dense_inspection'
                 and 'output' in item.roles and item.available)


def dense_snapshot(repository, artifact):
    try:
        value = repository.payload(artifact.reference.id)
    except (KeyError, ValueError):
        return None
    if (isinstance(value, DenseInspectionSnapshot)
            and value.selection_kind in ('trial', 'observation')
            and value.selection_index >= 0 and value.selection_subindex is not None
            and value.selection_subindex >= 0):
        return value
    return None


@dataclass(frozen=True)
class RecordedSampling(TileCoordinates):
    box: tuple[int, int, int, int]
    known_mask: np.ndarray
    crop_transform: ImageTransform
    requested_box: tuple[int, int, int, int]


@dataclass(eq=False, frozen=True)
class RecordedDenseEvidence:
    snapshot: DenseInspectionSnapshot
    fields: np.ndarray
    known_mask: np.ndarray
    tile: PreparedTile | RecordedSampling | None

    @property
    def model_input(self):
        return self.tile.image if isinstance(self.tile, PreparedTile) else None

    @classmethod
    def decode(cls, snapshot, source=None):
        try:
            if snapshot.channel_names != CHANNEL_NAMES or len(snapshot.shape) != 3:
                return None
            fields, mask = snapshot.fields(), snapshot.known_mask()
            if fields.shape[0] != len(CHANNEL_NAMES) or fields.dtype.kind != 'f':
                return None
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        fields.setflags(write=False)
        mask.setflags(write=False)
        sampling = cls._sampling_tile(snapshot, mask)
        tile = cls._reconstruct(source, sampling) if sampling is not None else None
        return cls(snapshot, fields, mask, tile if tile is not None else sampling)

    @staticmethod
    def _sampling_tile(snapshot, mask):
        try:
            vectors = (snapshot.tile_box, snapshot.requested_box, snapshot.source_size,
                       snapshot.resized_size, snapshot.canvas_size, snapshot.offset)
            if any(not isinstance(vector, tuple) or any(
                    not isinstance(value, Integral) or isinstance(value, bool) for value in vector)
                   for vector in vectors):
                return None
            x0, y0, x1, y1 = snapshot.tile_box
            left, top, right, bottom = snapshot.requested_box
            width, height = snapshot.source_size
            resized_width, resized_height = snapshot.resized_size
            canvas_width, canvas_height = snapshot.canvas_size
            dx, dy = snapshot.offset
            if not (width > 0 and height > 0 and right > left and bottom > top
                    and resized_width > 0 and resized_height > 0
                    and 0 <= dx <= canvas_width - resized_width
                    and 0 <= dy <= canvas_height - resized_height
                    and 0 <= x0 < x1 <= canvas_width and 0 <= y0 < y1 <= canvas_height
                    and x1 - x0 <= mask.shape[1] and y1 - y0 <= mask.shape[0]):
                return None
            transform = ImageTransform(snapshot.source_size, snapshot.resized_size,
                                       snapshot.canvas_size, snapshot.offset)
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        return RecordedSampling(snapshot.tile_box, mask, transform, snapshot.requested_box)

    @staticmethod
    def _reconstruct(source, sampling):
        if source is None or source.mode != 'RGB':
            return None
        transform = sampling.crop_transform
        left, top, right, bottom = sampling.requested_box
        width, height = transform.source_size
        rw, rh = transform.resized_size
        x0, y0, x1, y1 = sampling.box
        th, tw = sampling.known_mask.shape
        # Observation preparation maps into the resized crop. The fixed model
        # canvas comes from the mask, and tile pixels start at its origin.
        if (transform.source_size != (right - left, bottom - top)
                or transform.canvas_size != transform.resized_size
                or transform.offset != (0, 0) or rw > width or rh > height
                or (x1, y1) != (min(x0 + tw, rw), min(y0 + th, rh))
                or sampling.known_mask[y1-y0:, :].any()
                or sampling.known_mask[:, x1-x0:].any()):
            return None
        try:
            scaled = resize_requested_crop(source, sampling.requested_box, transform.resized_size)
            image = render_tile_canvas(scaled, sampling.box, (tw, th))
        except (ValueError, OSError, OverflowError, MemoryError, Image.DecompressionBombError):
            return None
        return PreparedTile(sampling.box, image, sampling.known_mask, transform, sampling.requested_box)
