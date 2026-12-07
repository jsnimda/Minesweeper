"""Compact statistics recomputed from validated, stored board annotations."""

from collections import Counter, defaultdict

import numpy as np

from ..labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES
from .loader import BoardMetadata
from .schema import source_pitch


def _progress_bin(value):
    lower = int(value * 10) * 10
    return "100%" if lower == 100 else f"[{lower}%,{lower + 10}%)"


def _counts(values, classes):
    counts = np.bincount(values.ravel(), minlength=len(classes))
    return dict(zip(classes, counts.tolist(), strict=True))


def _proportions(counts, denominator):
    return {
        "denominator": denominator,
        "counts": dict(counts),
        "proportions": {name: count / denominator if denominator else None for name, count in counts.items()},
        "absent_classes": [name for name, count in counts.items() if not count],
    }


class _VisibleCoverage:
    def __init__(self):
        self.boards = self.cells = 0
        self.visible = Counter(dict.fromkeys(VISIBLE_CLASSES, 0))
        self.coverage = Counter(dict.fromkeys(VISIBLE_CLASSES, 0))

    def observe(self, counts, cells):
        self.boards += 1
        self.cells += cells
        self.visible.update(counts)
        self.coverage.update(name for name, count in counts.items() if count)

    def summary(self):
        return {
            "boards": self.boards, "cells": self.cells,
            "visible_counts": dict(self.visible), "visible_board_coverage": dict(self.coverage),
        }


def _accepted_fields(metadata):
    """Project stored fields onto the accepted-observation report vocabulary."""
    annotation = metadata.annotation
    source, provenance = annotation["source"], metadata.provenance
    if annotation['schema_version'] == 3:
        sampling = provenance['sampling']['games'][0]
        board = sampling['board']
        request = provenance['requested_scene']['windows'][0]['content']
        fitted = provenance['fitted_scene']['windows'][0]['content']
        rendering = source['rendering']
        params = rendering['style_parameters']
        capture = provenance['capture_transform']
        status = source['status']
        fields = {
            'rows': str(metadata.rows), 'columns': str(metadata.columns),
            'board_branch': board['branch'], 'board_area': str(metadata.rows * metadata.columns),
            'mine_count': str(provenance['mine_count']), 'mine_density': f"{provenance['mine_density']:.6f}",
            'status': status, 'requested_progress': _progress_bin(provenance['requested_progress']),
            'realized_progress': _progress_bin(provenance['realized_progress']),
            'logical_cell_size': str(request['appearance']['cell_size']),
            'fitted_cell_size': str(fitted['appearance']['cell_size']),
            'native_size': 'x'.join(map(str, rendering['native_size'])),
            'final_size': 'x'.join(map(str, source['image_size'])),
            'appearance_mode': sampling['appearance']['appearance_mode'],
            'style': rendering['style'], 'theme': rendering['theme'],
            'font_family': params['font_family'], 'font_bold': str(params['bold']).lower(),
            'mine_variant': str(params['mine_variant']),
            'capture_resize_factor': f"{capture['resize_factor']:.6f}",
            'jpeg_quality': str(capture['jpeg_quality']),
        }
        for key in ('flag_design', 'flag_base', 'mine_design'):
            if key in params or key in fitted['appearance']:
                fields[key] = str(params.get(key, fitted['appearance'].get(key)))
        if status in ('active', 'lost'):
            delta = provenance['realized_progress'] - provenance['requested_progress']
            fields['progress_difference'] = f'{delta:.3f}'
        return fields
    dimensions = f"{metadata.rows}x{metadata.columns}"
    pitch_bin = str(provenance["pitch_bin"])
    fields = {
        "board_category": provenance["board_category"],
        "dimensions": dimensions,
        "requested_pitch_bin": pitch_bin,
        "requested_pitch": str(provenance["requested_pitch"]),
        "style": source["rendering"]["style"],
        "appearance_policy": provenance["appearance_policy"],
        "status": source["status"],
        "progress_category": provenance["progress_category"] or "not_applicable",
        "requested_progress": _progress_bin(provenance["requested_progress"]),
        "target_category": provenance["target_category"] or "ordinary",
        "requested_question_marks": str(provenance["requested_question_marks"]),
        "realized_dimensions": dimensions, "realized_pitch_bin": pitch_bin,
        "realized_progress": _progress_bin(provenance["realized_progress"]),
        "visible_question_marks": str(provenance["visible_question_marks"]),
    }
    if provenance["target_observed"]:
        fields["observed_target"] = provenance["target_category"]
    if "strong_palette" in provenance:
        palette = provenance["strong_palette"]
        fields.update(
            requested_palette_relationship=palette["requested_relationship"],
            realized_palette_relationship=palette["realized_relationship"],
            digit_palette_mode=palette["digit_mode"],
            accepted_palette_candidates=str(palette["candidates"]),
        )
    return fields


class DatasetStatistics:
    """Accumulate board and cell counts without keeping imagery or label grids."""

    def __init__(self):
        self.visible = _VisibleCoverage()
        self.surface = Counter(dict.fromkeys(SURFACE_CLASSES, 0))
        self.content = Counter(dict.fromkeys(CONTENT_CLASSES, 0))
        self.surface_valid = 0
        self.min_cells = self.max_cells = None
        self.accepted = defaultdict(Counter)
        self.pitch = Counter()
        self.context = Counter(dict.fromkeys(
            ("no_numbered_cells", "both", "only_revealed", "only_unrevealed", "no_valid_surface"), 0,
        ))
        self.context_distributions = defaultdict(Counter)
        self.strata = {name: defaultdict(_VisibleCoverage)
                       for name in ("style", "pitch_bin", "status", "appearance_policy", "palette_relationship")}
        self.extraction_masks = 0
        self.extraction_valid = self.extraction_invalid = 0
        self.attempts = 0

    def observe(self, metadata: BoardMetadata) -> None:
        if metadata.annotation['schema_version'] == 3:
            self.attempts += metadata.provenance['attempt'] + 1
        cell_count = int(metadata.visible.size)
        visible = _counts(metadata.visible, VISIBLE_CLASSES)
        surface = _counts(metadata.surface[metadata.surface_valid], SURFACE_CLASSES)
        self.visible.observe(visible, cell_count)
        self.surface.update(surface)
        self.content.update(_counts(metadata.content, CONTENT_CLASSES))
        self.surface_valid += sum(surface.values())
        self.min_cells = cell_count if self.min_cells is None else min(self.min_cells, cell_count)
        self.max_cells = cell_count if self.max_cells is None else max(self.max_cells, cell_count)

        fields = _accepted_fields(metadata)
        for name, value in fields.items():
            self.accepted[name][value] += 1
        pitch_x, pitch_y = source_pitch(metadata.annotation["source"])
        self.pitch[f"{pitch_x:.6f}x{pitch_y:.6f}"] += 1
        if metadata.annotation['schema_version'] == 3:
            strata = [("style", fields["style"]), ("status", fields["status"]),
                      ("appearance_policy", fields["appearance_mode"])]
        else:
            strata = [("style", fields["style"]), ("pitch_bin", fields["realized_pitch_bin"]),
                      ("status", fields["status"]), ("appearance_policy", fields["appearance_policy"])]
        if "realized_palette_relationship" in fields:
            strata.append(("palette_relationship", fields["realized_palette_relationship"]))
        for name, value in strata:
            self.strata[name][value].observe(visible, cell_count)

        numbered = sum(visible[name] for name in VISIBLE_CLASSES[1:9])
        unrevealed, revealed = (surface[name] for name in SURFACE_CLASSES)
        if not numbered:
            self.context["no_numbered_cells"] += 1
        if revealed and unrevealed:
            self.context["both"] += 1
        elif revealed:
            self.context["only_revealed"] += 1
        elif unrevealed:
            self.context["only_unrevealed"] += 1
        else:
            self.context["no_valid_surface"] += 1
        for name, value in (("numbered_cells", str(numbered)),
                            ("numbered_proportion", _progress_bin(numbered / cell_count)),
                            ("revealed_surface_cells", str(revealed)),
                            ("unrevealed_surface_cells", str(unrevealed))):
            self.context_distributions[name][value] += 1

    def observe_extraction_mask(self, valid, invalid):
        self.extraction_masks += 1
        self.extraction_valid += valid
        self.extraction_invalid += invalid

    def accepted_distributions(self) -> dict:
        return {name: dict(counts) for name, counts in self.accepted.items()}

    def cell_counts(self) -> dict:
        return {
            "visible": dict(self.visible.visible), "surface": dict(self.surface),
            "content": dict(self.content), "surface_valid": self.surface_valid,
            "surface_ignored": self.visible.cells - self.surface_valid,
        }

    def summary(self, *, extraction_requested):
        boards, cells = self.visible.boards, self.visible.cells
        return {
            "boards": boards,
            "cells": cells,
            "cells_per_board": {"min": self.min_cells, "max": self.max_cells,
                                "mean": cells / boards if boards else None},
            "board_distributions": self.accepted_distributions(),
            "realized_pitch_xy_px_rounded_6dp": dict(self.pitch),
            "supervision": {
                "visible": _proportions(self.visible.visible, cells),
                "surface": _proportions(self.surface, self.surface_valid),
                "content": _proportions(self.content, cells),
                "surface_valid": self.surface_valid,
                "surface_ignored": cells - self.surface_valid,
                "surface_valid_proportion": self.surface_valid / cells if cells else None,
                "extraction": (
                    {"masks_checked": self.extraction_masks, "valid": self.extraction_valid,
                     "invalid": self.extraction_invalid}
                    if extraction_requested else None
                ),
            },
            "visible_board_coverage": dict(self.visible.coverage),
            "visible_classes_on_one_board": [name for name, count in self.visible.coverage.items() if count == 1],
            "board_context": {
                "counts": dict(self.context),
                "distributions": {name: dict(counts) for name, counts in self.context_distributions.items()},
            },
            "strata": {name: {key: value.summary() for key, value in strata.items()}
                       for name, strata in self.strata.items()},
        }
