"""Resolve original observations or reuse the selected grid's established total."""
from dataclasses import dataclass

from .game_association import associate_games
from .results import CellEvidence, NumericEvidence


@dataclass(frozen=True)
class GlobalMineCount:
    reason: str | None
    numeric: NumericEvidence | None = None
    placed_flags: int | None = None
    total: int | None = None

    original_cell: CellEvidence | None = None
    carried: bool = False
    restored: bool = False

    @property
    def counter(self):
        return self.numeric.value if self.numeric is not None else None


def established_count(selection, frame, recognition):
    cell = recognition.evidence
    result = recognition.source_result
    if cell is None or cell.source is not frame or cell.geometry.detection is not result.detection_result:
        return GlobalMineCount('Incompatible cell or detection evidence.')
    if result.carried_geometry:
        count = result.carried_mine_count
        if (count is not None and result.carried_frame is frame
                and count.original_cell.geometry is cell.geometry
                and count.original_cell.geometry_index == cell.geometry_index
                and count.original_cell.original_detection_index == cell.original_detection_index
                and (count.restored or selection.numeric_model_current(count.numeric))):
            return count
        return GlobalMineCount('No compatible established total for recapture.')
    detected = cell.geometry.detection
    if detected.source is not frame:
        return GlobalMineCount('Stale detection evidence.')
    detections = detected.detections
    game = next((g for g in associate_games(detections).games
                 if cell.original_detection_index in g.detection_indices), None)
    if game is None:
        return GlobalMineCount('No associated mine-counter detection.')
    indices = game.detection_indices
    counters = [i for i in indices if detections[i].name == 'mine_counter']
    if not counters:
        return GlobalMineCount('No associated mine-counter detection.')
    if len(counters) != 1 or sum(detections[i].name == 'grid' for i in indices) != 1:
        return GlobalMineCount('Ambiguous mine-counter association.')
    original = counters[0]
    mapping = result.detection_indices
    if mapping is not None and mapping.count(original) != 1:
        return GlobalMineCount('No unique current mine-counter detection.')
    index = original if mapping is None else mapping.index(original)
    value = selection.current_numeric_result(index, frame.image)
    if value is None:
        return GlobalMineCount('Numeric recognition unavailable or incompatible.')
    numeric = value.evidence
    if (numeric is None or numeric.source is not frame or numeric.detection is not detected
            or numeric.original_detection_index != original):
        return GlobalMineCount('Incompatible or stale numeric evidence.')
    if numeric.value is None:
        return GlobalMineCount('Unparsed mine counter.')
    from cell_recognition.labels import VISIBLE_CLASSES

    classes = cell.board.visible_predictions
    flags = int((classes == VISIBLE_CLASSES.index('flag')).sum())
    total = numeric.value + flags
    if not 0 <= total <= classes.size:
        return GlobalMineCount('Derived mine count outside board area.')
    return GlobalMineCount(None, numeric, flags, total, cell, restored=selection.is_restored_numeric(index, value))
