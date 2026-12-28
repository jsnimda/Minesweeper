"""Compact statistics recomputed from validated, stored board annotations."""

from collections import Counter, defaultdict

import numpy as np

from ..labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES
from .loader import BoardMetadata
from .schema import source_input_size, source_pitch


STATISTICS_REVISION = 3
# Stable report bands, independent of the configurable requested sampling weights.
_PITCH_EDGES = (8, 10, 12, 16, 24, 32, 48, 64)
PITCH_BIN_LABELS = ("<8", *[f"[{lo},{hi})" for lo, hi in zip(_PITCH_EDGES[:-1], _PITCH_EDGES[1:])], ">=64")
_LEGACY_STRATA = ("style", "pitch_bin", "status", "appearance_policy", "palette_relationship")
_EXTRA_STRATA = ("extraction_size", "generation_mode", "gameplay_state")


def pitch_bin(pitch):
    """Use half-open pixel intervals; exact upper boundaries enter the next bin."""
    return next((label for label, edge in zip(PITCH_BIN_LABELS, _PITCH_EDGES) if pitch < edge),
                PITCH_BIN_LABELS[-1])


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
    if status is not None:
        fields.update(mine_count=str(provenance['mine_count']),
                      mine_density=f"{provenance['mine_density']:.6f}", status=status,
                      requested_progress=_progress_bin(provenance['requested_progress']),
                      realized_progress=_progress_bin(provenance['realized_progress']))
    if 'symbol_legibility_enabled' in sampling:
        fields['symbol_legibility_enabled'] = 'yes' if sampling['symbol_legibility_enabled'] else 'no'
    if 'min_flag_size' in sampling or 'symbol_legibility_enabled' in sampling:
        fields['symbol_legibility_enlarged'] = 'yes' if any(
            record['multiplier'] > 1 for record in params.get('symbol_legibility', {}).values()) else 'no'
    for kind, record in params.get('symbol_legibility', {}).items():
        fields[f'{kind}_legibility'] = ('minimum met' if record['minimum_met'] else 'minimum unmet')
        fields[f'{kind}_enlarged'] = 'yes' if record['multiplier'] > 1 else 'no'
    for key in ('flag_design', 'flag_base', 'mine_design'):
        if key in params or key in fitted['appearance']:
            fields[key] = str(params.get(key, fitted['appearance'].get(key)))
    if status in ('active', 'lost'):
        delta = provenance['realized_progress'] - provenance['requested_progress']
        fields['progress_difference'] = f'{delta:.3f}'
    return fields


def _coverage_fields(metadata, pitch_x, pitch_y, all_hidden):
    """Additional categories derived solely from the saved observation."""
    provenance = metadata.provenance
    source = metadata.annotation["source"]
    sampling = provenance["sampling"]["games"][0]
    appearance = sampling["appearance"]
    pitch = provenance["pitch_sampling"]
    params = source["rendering"]["style_parameters"]
    native_pitch = (params["pitch_x"] + params["pitch_y"]) / 2
    status = source["status"]
    fallback = "not applicable" if appearance["appearance_mode"] == "default" else "unavailable"

    def recorded_category(key):
        value = appearance.get(key)
        return value if isinstance(value, str) and value else fallback

    color_mode = recorded_category("color_mode")
    # Use saved primary colors to identify shared surfaces while preserving old records.
    fitted = provenance["fitted_scene"]["windows"][0]["content"]["appearance"]
    palette = fitted.get("palette_override") or {}
    covered, revealed = palette.get("covered"), palette.get("revealed")
    relationship = ("same" if isinstance(covered, str) and covered == revealed
                    else {"light": "revealed_lighter", "dark": "covered_lighter"}.get(color_mode, fallback))
    result = {
        "requested_pitch_bin": pitch_bin(pitch["requested_pitch"]),
        "fitted_pitch_bin": pitch_bin(native_pitch),
        "pitch_bin": pitch_bin((pitch_x + pitch_y) / 2),
        "extraction_size": str(source_input_size(source)[0]),
        "generation_mode": provenance["generation_mode"],
        "capture_resampling": (provenance["capture_transform"]["resampling"]
                               if tuple(provenance["capture_transform"]["actual_scale"]) != (1., 1.) else "not applied"),
        "color_mode": color_mode,
        "colorfulness": recorded_category("colorfulness"),
        "palette_relationship": relationship,
        "all_hidden": "yes" if all_hidden else "no",
    }
    if status is not None:
        result["gameplay_state"] = sampling["gameplay_category"] if status == "active" else status
    return result


class DatasetStatistics:
    """Accumulate board and cell counts without keeping imagery or label grids."""

    def __init__(self):
        self.visible = _VisibleCoverage()
        self.surface = Counter(dict.fromkeys(SURFACE_CLASSES, 0))
        self.content = Counter(dict.fromkeys(CONTENT_CLASSES, 0))
        self.surface_valid = 0
        self.min_cells = self.max_cells = None
        self.accepted = defaultdict(Counter)
        self.extra_accepted = defaultdict(Counter)
        self.cell_distributions = defaultdict(Counter)
        self.legacy_capture_boards = Counter()
        self.legacy_capture_cells = Counter()
        self.pitch = Counter()
        self.cell_pitch = Counter()
        self.context = Counter(dict.fromkeys(
            ("no_numbered_cells", "both", "only_revealed", "only_unrevealed", "no_valid_surface"), 0,
        ))
        self.context_distributions = defaultdict(Counter)
        self.strata = {name: defaultdict(_VisibleCoverage)
                       for name in (*_LEGACY_STRATA, *_EXTRA_STRATA)}
        self.extraction_masks = 0
        self.extraction_valid = self.extraction_invalid = 0
        self.attempts = 0

    def observe(self, metadata: BoardMetadata) -> None:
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
        pitch_key = f"{pitch_x:.6f}x{pitch_y:.6f}"
        self.pitch[pitch_key] += 1
        self.cell_pitch[pitch_key] += cell_count
        extra = _coverage_fields(metadata, pitch_x, pitch_y, visible["hidden"] == cell_count)
        historical_path = metadata.provenance["pitch_sampling"].get("path")
        if historical_path is not None:
            extra["pitch_path"] = historical_path
            self.strata.setdefault("pitch_path", defaultdict(_VisibleCoverage))
        legacy_method = (metadata.provenance["capture_transform"]["resampling"]
                         if historical_path == "scaled" or (historical_path is None and
                            metadata.provenance["capture_transform"]["resize_factor"] != 1) else "not applied")
        self.legacy_capture_boards[legacy_method] += 1
        self.legacy_capture_cells[legacy_method] += cell_count
        for name, value in extra.items():
            self.extra_accepted[name][value] += 1
        for name, value in (fields | extra).items():
            self.cell_distributions[name][value] += cell_count
        strata = [("style", fields["style"]), ("appearance_policy", fields["appearance_mode"]),
                  *((name, extra[name]) for name in ("pitch_bin", "palette_relationship", *_EXTRA_STRATA) if name in extra)]
        if historical_path is not None:
            strata.append(("pitch_path", historical_path))
        if "status" in fields:
            strata.append(("status", fields["status"]))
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

    def accepted_distributions(self, *, legacy=False) -> dict:
        values = self.accepted if legacy else self.accepted | self.extra_accepted
        return {name: dict(counts) for name, counts in values.items()}

    def cell_counts(self) -> dict:
        return {
            "visible": dict(self.visible.visible), "surface": dict(self.surface),
            "content": dict(self.content), "surface_valid": self.surface_valid,
            "surface_ignored": self.visible.cells - self.surface_valid,
        }

    def summary(self, *, extraction_requested, legacy=False, legacy_capture=False):
        """Revision 1/2 projections are used only to verify pre-existing reports."""
        boards, cells = self.visible.boards, self.visible.cells
        board_distributions = self.accepted_distributions(legacy=legacy)
        cell_distributions = {name: dict(counts) for name, counts in self.cell_distributions.items()}
        if legacy_capture and not legacy and boards:
            board_distributions["capture_resampling"] = dict(self.legacy_capture_boards)
            cell_distributions["capture_resampling"] = dict(self.legacy_capture_cells)
        return {
            "boards": boards,
            "cells": cells,
            "cells_per_board": {"min": self.min_cells, "max": self.max_cells,
                                "mean": cells / boards if boards else None},
            "board_distributions": board_distributions,
            **({} if legacy else {
                "cell_distributions": cell_distributions,
                "realized_pitch_xy_px_rounded_6dp_cell_counts": dict(self.cell_pitch),
            }),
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
            "strata": {name: ({} if legacy and name in ("pitch_bin", "palette_relationship") else
                              {key: value.summary() for key, value in strata.items()})
                       for name, strata in self.strata.items() if not legacy or name in _LEGACY_STRATA},
        }
