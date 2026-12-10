"""CPU-only presentation of saved predictions and selected board evidence."""

from base64 import b64encode
from html import escape
from io import BytesIO
from math import ceil, floor

import numpy as np
from PIL import Image, ImageDraw

from .data import NativeBoardDataset, collate_native_boards, prepare_native_batch
from .dataset.schema import source_pitch
from .evaluation_diagnostics import evaluated_metadata
from .evaluation_reporting import confusion_matrix, metadata_categories
from .labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES

VISIBLE_COLORS = ("#f4f4f4", "#9ecae1", "#a1d99b", "#fb9a99", "#bcbddc", "#fdae6b", "#80cdc1",
                  "#bebada", "#bdbdbd", "#c7c7c7", "#fc9272", "#636363", "#e31a1c", "#fdbf6f", "#fdd0a2", "#756bb1")
SURFACE_COLORS = ("#b3cde3", "#ccebc5")
CONTENT_COLORS = ("#f2f2f2", "#a6cee3", "#b2df8a", "#fb9a99", "#cab2d6", "#fdbf6f", "#ffff99",
                  "#8dd3c7", "#bebada", "#e78ac3", "#80b1d3", "#fb8072", "#b3de69", "#fccde5", "#756bb1")


def _image_html(image, *, max_width=480, alt="image"):
    image = image if isinstance(image, Image.Image) else Image.fromarray(image)
    stream = BytesIO()
    image.save(stream, format="PNG")
    data = b64encode(stream.getvalue()).decode("ascii")
    return (f'<img src="data:image/png;base64,{data}" alt="{escape(alt, quote=True)}" '
            f'style="image-rendering:pixelated;max-width:{max_width}px;width:auto;height:auto">')


def _palette_grid(title, values, valid, names, colors, *, ignored=None):
    if len(colors) != len(names):
        raise ValueError("Palette requires one color per class")
    rgb = np.empty((*values.shape, 3), dtype=np.uint8)
    for index, color in enumerate(colors):
        rgb[values == index] = tuple(bytes.fromhex(color[1:]))
    rgb[~valid] = (160, 160, 160)
    if ignored is not None:
        rgb[ignored & valid] = (235, 215, 140)
    image = Image.fromarray(rgb).resize((values.shape[1] * 8, values.shape[0] * 8), Image.Resampling.NEAREST)
    used = sorted(set(int(v) for v in values[valid] if 0 <= v < len(names)))
    legend = " ".join(f'<span style="white-space:nowrap"><span style="background:{colors[i]}">&nbsp;&nbsp;</span> '
                      f'{escape(names[i])}</span>' for i in used)
    return (f'<div><strong>{escape(title)}</strong><br>{_image_html(image, alt=title)}<br>{legend} '
            '<span style="background:#a0a0a0">&nbsp;&nbsp;</span> invalid extraction'
            + (' <span style="background:#ebd78c">&nbsp;&nbsp;</span> ignored target' if ignored is not None else "")
            + '</div>')


def show_confusion(result, split, kind="visible", *, normalized=False):
    """Return an HTML matrix; unsupported true rows are shown as unavailable."""
    data = confusion_matrix(result, split, kind, normalized=normalized)
    if data is None:
        return "<p>Factorized confusion matrix unavailable for this model.</p>"
    labels, values = data
    header = "".join(f"<th>{escape(label)}</th>" for label in labels)
    rows = []
    for label, row in zip(labels, values, strict=True):
        cells = "".join(f'<td>{"—" if np.isnan(value) else f"{value:.1%}" if normalized else str(int(value))}</td>'
                        for value in row)
        rows.append(f"<tr><th>{escape(label)}</th>{cells}</tr>")
    title = f"{kind.capitalize()} confusion: true rows, predicted columns"
    return (f"<strong>{escape(title)}</strong><div style='overflow:auto'><table><tr><th>True / predicted</th>"
            f"{header}</tr>{''.join(rows)}</table></div>")


class EvaluationGallery:
    """Bounded one-board cache for saved image and reconstructed CPU input."""

    def __init__(self, result, split, *, dataset_root=None):
        self.result = result
        self.split = split
        self.predictions = result.predictions[split]
        self.source, self.metadata = evaluated_metadata(result, split, dataset_root)
        self.indices = {sample_id: index for index, sample_id in enumerate(self.source.sample_ids)}
        self._cached_index = None
        self._board = None
        self._packed = None

    def _load(self, board_index, *, extract=False):
        if type(board_index) is not int or not 0 <= board_index < len(self.metadata):
            raise ValueError("Invalid evaluated board index")
        if board_index != self._cached_index:
            self._cached_index = board_index
            self._packed = None
            index = self.indices[self.metadata[board_index].sample_id]
            self._board = self.source[index]
        if extract and self._packed is None:
            prep = self.result.provenance["preprocessing"]
            native = NativeBoardDataset(
                self.source, output_height=prep["height"], output_width=prep["width"],
                extraction_mode="adaptive" if prep["extractor"] == "adaptive-lattice-v1" else "fixed",
                extraction_method=prep.get("extraction_method", "fractional"),
            )
            # Reuse the already decoded board while keeping the production collator and extraction pipeline.
            from .data.native import NativeBoardSample
            height, width = native.resolution_for_metadata(self._board.metadata)
            sample = NativeBoardSample(self._board, height, width, native.extraction_method)
            self._packed = prepare_native_batch(collate_native_boards([sample]), "cpu")
        return self._board

    def board_html(self, board_index):
        board = self._load(board_index)
        metadata = board.metadata
        cells = self.predictions.board(board_index)
        valid = cells["extraction_valid"]
        errors = valid & (cells["visible_true"] != cells["visible_pred"])
        correct = valid & ~errors
        accuracy = int(correct.sum()) / int(valid.sum()) if valid.any() else None
        pitch = source_pitch(metadata.annotation["source"])
        categories = metadata_categories(metadata)
        appearance = metadata.provenance["sampling"]["games"][0]["appearance"]["appearance_mode"]
        description = (f"{metadata.split}/{metadata.sample_id}; board {metadata.board_id}; game {metadata.game_state_id}; "
                       f"{metadata.rows}×{metadata.columns}; {metadata.rendering['style']}; appearance {appearance}; "
                       f"color {categories['color_mode']}; pitch {pitch[0]:.2f}×{pitch[1]:.2f} px; ")
        description += f"accuracy {accuracy:.1%}" if accuracy is not None else "accuracy unavailable"
        panels = [_image_html(board.image, alt="Saved RGB board"),
                  _palette_grid("Ground truth", cells["visible_true"], valid, VISIBLE_CLASSES, VISIBLE_COLORS),
                  _palette_grid("Predicted", cells["visible_pred"], valid, VISIBLE_CLASSES, VISIBLE_COLORS)]
        mask = np.where(~valid, 2, np.where(errors, 1, 0))
        panels.append(_palette_grid("Recognition errors", mask, np.ones_like(valid),
                                    ("correct", "error", "invalid extraction"), ("#cde9c9", "#e67a7a", "#a0a0a0")))
        if "surface_true" in cells:
            panels.extend((
                _palette_grid("Surface target", cells["surface_true"], valid, SURFACE_CLASSES, SURFACE_COLORS,
                              ignored=~cells["surface_valid"]),
                _palette_grid("Surface prediction", cells["surface_pred"], valid, SURFACE_CLASSES, SURFACE_COLORS),
                _palette_grid("Content target", cells["content_true"], valid, CONTENT_CLASSES, CONTENT_COLORS),
                _palette_grid("Content prediction", cells["content_pred"], valid, CONTENT_CLASSES, CONTENT_COLORS),
            ))
            mass = np.clip(np.rint(cells["invalid_mass"] * 255), 0, 255).astype(np.uint8)
            rgb = np.stack((mass, np.zeros_like(mass), 255 - mass), axis=-1)
            rgb[~valid] = 160
            panels.append("<strong>Invalid-combination mass (blue 0 to red 1)</strong><br>" + _image_html(
                Image.fromarray(rgb).resize((rgb.shape[1] * 8, rgb.shape[0] * 8), Image.Resampling.NEAREST)))
        return (f'<p>{escape(description)}; errors {int(errors.sum())}; invalid slots {int((~valid).sum())}</p>'
                '<div style="display:flex;flex-wrap:wrap;gap:16px;align-items:start">'
                + "".join(f"<div>{panel}</div>" for panel in panels) + "</div>")

    def cell_html(self, example):
        """Show a saved crop and a CPU reconstruction; no model is loaded or run."""
        board = self._load(example.board_index, extract=True)
        metadata = board.metadata
        if (example.split, example.sample_id, example.board_id) != (metadata.split, metadata.sample_id, metadata.board_id):
            raise ValueError("Cell example does not match evaluated board")
        row, column = example.row, example.column
        if not (0 <= row < metadata.rows and 0 <= column < metadata.columns):
            raise ValueError("Cell coordinates are outside the board")
        cells = self.predictions.board(example.board_index)
        x0, x1 = metadata.x_edges[column:column + 2]
        y0, y1 = metadata.y_edges[row:row + 2]
        image = Image.fromarray(board.image)
        box = (max(0, floor(x0)), max(0, floor(y0)), min(image.width, ceil(x1)), min(image.height, ceil(y1)))
        crop = image.crop(box)
        highlighted = image.copy()
        ImageDraw.Draw(highlighted).rectangle(box, outline="red", width=max(1, round(min(image.size) / 200)))
        position = row * metadata.columns + column
        tensor = self._packed.images[position].detach().cpu().permute(1, 2, 0).numpy()
        ready = np.clip(np.rint(tensor * 255), 0, 255).astype(np.uint8)
        ready = Image.fromarray(ready).resize((ready.shape[1] * 4, ready.shape[0] * 4), Image.Resampling.NEAREST)
        pitch = source_pitch(metadata.annotation["source"])
        categories = metadata_categories(metadata)
        appearance = metadata.provenance["sampling"]["games"][0]["appearance"]["appearance_mode"]
        description = (f"{metadata.split}/{metadata.sample_id} · board {metadata.board_id} · game {metadata.game_state_id} · "
                       f"{metadata.rows}×{metadata.columns} · {metadata.rendering['style']} · "
                       f"appearance {appearance} · color {categories['color_mode']} · font {categories['font_family']} · "
                       f"pitch {pitch[0]:.2f}×{pitch[1]:.2f} px · row {row}, column {column} · "
                       f"true {VISIBLE_CLASSES[int(cells['visible_true'][row, column])]} · "
                       f"predicted {VISIBLE_CLASSES[int(cells['visible_pred'][row, column])]} · "
                       f"confidence {cells['confidence'][row, column]:.4f}")
        if "surface_true" in cells:
            target = (SURFACE_CLASSES[int(cells["surface_true"][row, column])]
                      if cells["surface_valid"][row, column] else "ignored")
            description += (f" · surface {target} → {SURFACE_CLASSES[int(cells['surface_pred'][row, column])]}"
                            f" · content {CONTENT_CLASSES[int(cells['content_true'][row, column])]} → "
                            f"{CONTENT_CLASSES[int(cells['content_pred'][row, column])]}"
                            f" · invalid mass {cells['invalid_mass'][row, column]:.4f}")
        return (f'<p>{escape(description)}</p><p>Confidence is a model score, not a calibration guarantee. '
                'The integer crop is a preview; the model input uses the saved extraction policy reconstructed on CPU '
                'and may differ at the bit level from extraction on another device.</p>'
                '<div style="display:flex;gap:16px;flex-wrap:wrap">'
                f'<div>Integer crop<br>{_image_html(crop)}</div>'
                f'<div>Model-ready cell<br>{_image_html(ready)}</div>'
                f'<div>Board context<br>{_image_html(highlighted)}</div></div>')
