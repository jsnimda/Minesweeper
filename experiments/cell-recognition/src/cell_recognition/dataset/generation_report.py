"""Board-attempt and cell-supervision summaries for the export sidecar.

The requested distributions count all draws, including retries. Accepted
distributions and cell counts describe published observations only.
"""

from collections import Counter, defaultdict

import numpy as np

from ..labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES
from .sampling_config import SPLITS, SamplingConfig


def _progress_bin(value):
    lower = int(value * 10) * 10
    return "100%" if lower == 100 else f"[{lower}%,{lower + 10}%)"


def _request_fields(request):
    fields = {
        "board_category": request.board_category,
        "dimensions": f"{request.rows}x{request.columns}",
        "requested_pitch_bin": str(request.pitch_bin),
        "requested_pitch": str(request.requested_pitch),
        "style": request.style,
        "appearance_policy": request.appearance_policy,
        "status": request.status,
        "progress_category": request.progress_category or "not_applicable",
        "requested_progress": _progress_bin(request.requested_progress),
        "target_category": request.target_category or "ordinary",
        "requested_question_marks": str(request.requested_question_marks),
    }
    relationship = getattr(request, "palette_relationship", None)
    if relationship is not None:
        fields["requested_palette_relationship"] = relationship
    return fields


def _class_counts(counter, values, names):
    counts = np.bincount(np.asarray(values).ravel(), minlength=len(names))
    counter.update({name: int(count) for name, count in zip(names, counts, strict=True)})


class GenerationReport:
    def __init__(self, config: SamplingConfig):
        self.splits = {
            split: {
                "requested_boards": getattr(config, split),
                "exported_boards": 0,
                "attempts": 0,
                "rejections": 0,
                "rejection_reasons": Counter(),
                "palette_candidates": {"requests": 0, "total": 0, "per_request": Counter()},
                "board_distributions": {stage: defaultdict(Counter)
                                        for stage in ("requested", "rejected", "accepted")},
                "cell_counts": {
                    "visible": Counter(dict.fromkeys(VISIBLE_CLASSES, 0)),
                    "surface": Counter(dict.fromkeys(SURFACE_CLASSES, 0)),
                    "content": Counter(dict.fromkeys(CONTENT_CLASSES, 0)),
                    "surface_valid": 0,
                    "surface_ignored": 0,
                },
            }
            for split in SPLITS
        }
        self.board_splits = {}
        self.game_states = set()
        self.duplicate_boards = 0
        self.duplicate_game_states = 0
        self.cross_split_rejections = 0

    def _observe(self, split, stage, request, **extra):
        histograms = self.splits[split]["board_distributions"][stage]
        for name, value in (_request_fields(request) | extra).items():
            histograms[name][value] += 1

    def attempt(self, split, request):
        self.splits[split]["attempts"] += 1
        self._observe(split, "requested", request)

    def reject(self, split, request, reason):
        counts = self.splits[split]
        counts["rejections"] += 1
        counts["rejection_reasons"][reason] += 1
        if reason == "cross_split_board":
            self.cross_split_rejections += 1
        self._observe(split, "rejected", request)

    def observe_palette_candidates(self, split, count):
        counts = self.splits[split]["palette_candidates"]
        counts["requests"] += 1
        counts["total"] += count
        counts["per_request"][str(count)] += 1

    def accept(self, split, request, annotation):
        source = annotation["source"]
        board_id, game_state_id = source["board_id"], source["game_state_id"]
        self.duplicate_boards += board_id in self.board_splits
        self.duplicate_game_states += game_state_id in self.game_states
        self.board_splits[board_id] = split
        self.game_states.add(game_state_id)
        provenance = annotation["provenance"]
        self._observe(
            split, "accepted", request,
            realized_pitch_bin=str(provenance["pitch_bin"]),
            realized_progress=_progress_bin(provenance["realized_progress"]),
            realized_dimensions=f'{source["rows"]}x{source["columns"]}',
            visible_question_marks=str(provenance["visible_question_marks"]),
        )
        if provenance["target_observed"] is True:
            accepted = self.splits[split]["board_distributions"]["accepted"]
            accepted["observed_target"][provenance["target_category"]] += 1
        if "strong_palette" in provenance:
            accepted = self.splits[split]["board_distributions"]["accepted"]
            palette = provenance["strong_palette"]
            accepted["realized_palette_relationship"][palette["realized_relationship"]] += 1
            accepted["digit_palette_mode"][palette["digit_mode"]] += 1
            accepted["accepted_palette_candidates"][str(palette["candidates"])] += 1
        counts = self.splits[split]
        counts["exported_boards"] += 1
        targets, cells = annotation["targets"], counts["cell_counts"]
        valid = np.asarray(targets["surface_valid"], dtype=bool)
        _class_counts(cells["visible"], source["cell_states"], VISIBLE_CLASSES)
        _class_counts(cells["surface"], np.asarray(targets["surface"])[valid], SURFACE_CLASSES)
        _class_counts(cells["content"], targets["content"], CONTENT_CLASSES)
        cells["surface_valid"] += int(valid.sum())
        cells["surface_ignored"] += int(valid.size - valid.sum())

    def summary(self, status, fingerprint, failure=None):
        totals = {name: sum(counts[name] for counts in self.splits.values())
                  for name in ("requested_boards", "exported_boards", "attempts", "rejections")}
        return {
            "status": status,
            "config_sha256": fingerprint,
            "totals": totals,
            "splits": self.splits,
            "identities": {
                "unique_boards": len(self.board_splits),
                "unique_game_states": len(self.game_states),
                "accepted_duplicate_boards": self.duplicate_boards,
                "accepted_duplicate_game_states": self.duplicate_game_states,
                "rejected_cross_split_boards": self.cross_split_rejections,
                "cross_split_isolated": True,
            },
            "failure": failure,
        }
