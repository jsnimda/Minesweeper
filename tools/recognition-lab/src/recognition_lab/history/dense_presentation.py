"""Resolve and decode recorded diagnostic evidence for the shared viewer."""

from dataclasses import dataclass

import numpy as np

from grid_geometry.preprocessing import ImageTransform
from grid_geometry.recognition.observation_planning import PreparedTile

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


@dataclass(eq=False, frozen=True)
class RecordedDenseEvidence:
    snapshot: DenseInspectionSnapshot
    fields: np.ndarray
    known_mask: np.ndarray
    tile: PreparedTile | None

    @classmethod
    def decode(cls, snapshot):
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
        return cls(snapshot, fields, mask, cls._sampling_tile(snapshot, mask))

    @staticmethod
    def _sampling_tile(snapshot, mask):
        try:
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
        # PreparedTile supplies Live's coordinate methods. RGB was never retained.
        return PreparedTile(snapshot.tile_box, None, mask, transform, snapshot.requested_box)
