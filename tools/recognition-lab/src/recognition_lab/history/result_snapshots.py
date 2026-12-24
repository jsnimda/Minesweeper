"""Value-only snapshots for recognition results; no runtime owners are retained.

These functions do not register artifacts or choose which outputs a workflow
produced. The caller must make that distinction at the result delivery boundary.
"""
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class NumericResultSnapshot:
    detection_index: int
    text: str
    original_size: tuple[int, int]
    input_size: tuple[int, int]
    frame_path: tuple[int, ...]
    crop_box: tuple[int, ...]
    crop_clipped: bool
    model_id: int
    detection_name: str | None = None


def numeric_result_snapshot(result):
    inference = result.inference
    return NumericResultSnapshot(result.detection_index, inference.text, tuple(inference.original_size),
                                 tuple(inference.input_size), tuple(inference.frame_path),
                                 tuple(result.crop.box), result.crop.clipped, result.model_id,
                                 getattr(getattr(result, 'detection', None), 'name', None))


@dataclass(frozen=True, slots=True)
class NumericResultsSnapshot:
    """Returned numeric values whose individual producing attempt is unknown."""
    results: tuple[NumericResultSnapshot, ...]
    detection_artifact: str | None = None
