"""Deterministic held-out crop evaluation with per-sequence diagnostics."""

from collections import defaultdict
import math
from random import Random
from time import perf_counter

import torch
from tqdm.auto import tqdm

from .data import make_numeric_loader
from .dataset.crops import input_size
from .decoding import decode_greedy
from .labels import CTC_BLANK_INDEX
from .loss import ctc_loss
from .metrics import SequenceMetrics, align_text, displayed_value
from .training import synchronize


class IndexedCrops:
    """Preserve manifest order and the metadata interface of NumericDataset."""

    def __init__(self, source, indices):
        self.source = source
        self.directory = source.directory
        self.indices = tuple(indices)
        self.records = [source.records[i] for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.source[self.indices[index]]


def select_indices(count, limit=None, seed=42):
    if type(count) is not int or count < 0:
        raise ValueError('count must be a nonnegative integer')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('limit must be a positive integer or None')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    if limit is None or count <= limit:
        return tuple(range(count))
    return tuple(sorted(Random(seed).sample(range(count), limit)))


def _height_band(height):
    for lo, hi in ((6, 7), (8, 11), (12, 19), (20, 31), (32, 48), (49, 72)):
        if lo <= height <= hi:
            return f'{lo}-{hi}'
    raise ValueError('Unsupported crop height')


_UNAVAILABLE = object()


def prediction_record(record, predicted, loss, blank_frames, *, last_nonblank_column=_UNAVAILABLE):
    """Keep literal text and distinguish formatting errors from value errors."""
    target = record['text']
    component, style = record['component'], record['style']
    source = record['source']
    appearance = source.get('appearance', {})
    numeric = appearance.get('numeric_appearance')
    typography = (numeric or {}).get('typography') or {}
    width, height = input_size(record['size'])
    value = displayed_value(predicted, component, style)
    pairs = align_text(target, predicted)
    ink_heights = [char['ink_box'][3] - char['ink_box'][1]
                   for char in record['characters'] if char['character'].isdigit()]
    result = {
        'id': record['id'], 'image': record['image'], 'split': record['split'],
        'style': style, 'component': component, 'text': target, 'prediction': predicted,
        'value': record['value'], 'predicted_value': value,
        'exact': predicted == target, 'value_correct': value == record['value'],
        'edits': sum(a != b for a, b in pairs), 'loss': loss,
        'size': list(record['size']), 'input_size': [width, height],
        'blank_frames': blank_frames,
        'appearance': ('unknown' if 'appearance' not in source else 'mixed' if numeric is not None else 'native'),
        'font_family': typography.get('font_family'),
        'crop_mode': source.get('crop_mode', 'unknown'),
        'sequence_mode': source.get('sequence_mode', 'unknown'),
        'min_digit_ink_height': min(ink_heights) if ink_heights else None,
        'alignment': pairs,
    }
    if last_nonblank_column is not _UNAVAILABLE:
        # Model column centers are in preprocessed, not captured, coordinates.
        result['last_nonblank_column'] = last_nonblank_column
        result['final_ink_right'] = record['characters'][-1]['ink_box'][2] * width / record['size'][0]
        _validate_spatial_record(result)
    return result


def _validate_spatial_record(row):
    width = row['input_size'][0]
    column = row['last_nonblank_column']
    right = row['final_ink_right']
    if (not math.isfinite(right) or not 0 < right <= width + 1e-6
            or (column is None) != (row['prediction'] == '')
            or (column is None) != (row['blank_frames'] == width)
            or (column is not None and (type(column) is not int or not 0 <= column < width))):
        raise ValueError('Invalid spatial prediction diagnostic')


def summarize_predictions(predictions):
    """Micro-aggregate all groups using the same metrics as training."""
    overall = SequenceMetrics()
    groups = defaultdict(lambda: defaultdict(SequenceMetrics))
    losses = frames = blanks = 0
    spatial = boundary = beyond_ink = 0
    for row in predictions:
        target, pred = row['text'], row['prediction']
        overall.update(target, pred, row)
        categories = {
            'style': row['style'], 'component': row['component'],
            'style_component': f'{row["style"]}/{row["component"]}',
            'appearance': row['appearance'], 'crop_mode': row['crop_mode'],
            'sequence_mode': row['sequence_mode'], 'length': str(len(target)),
            'captured_height': _height_band(row['size'][1]),
            'repeated': 'yes' if any(a == b for a, b in zip(target, target[1:])) else 'no',
            'signed': 'yes' if target.startswith('-') else 'no',
            'colon': 'yes' if ':' in target else 'no',
        }
        if row['font_family'] is not None:
            categories['custom_font'] = row['font_family']
        for category, label in categories.items():
            groups[category][label].update(target, pred, row)
        losses += row['loss']
        frames += row['input_size'][0]
        blanks += row['blank_frames']
        if 'last_nonblank_column' in row or 'final_ink_right' in row:
            _validate_spatial_record(row)
            spatial += 1
            column = row['last_nonblank_column']
            boundary += column == row['input_size'][0] - 1
            beyond_ink += column is not None and column + .5 > row['final_ink_right'] + 1.
    if not predictions:
        return {'samples': 0, 'metrics': None, 'groups': {}}
    metrics = overall.to_dict()
    metrics.update(mean_loss=losses / len(predictions), blank_frame_fraction=blanks / frames)
    if spatial:
        if spatial != len(predictions):
            raise ValueError('Spatial diagnostics must cover the complete evaluated subset')
        metrics.update(last_column_emission_rate=boundary / spatial,
                       right_of_final_ink_rate=beyond_ink / spatial)
    return {'samples': len(predictions), 'metrics': metrics,
            'groups': {name: {label: metric.to_dict() for label, metric in sorted(values.items())}
                       for name, values in sorted(groups.items())}}


def evaluate_split(model, dataset, device, *, batch_size=128, workers=0, progress=True):
    """Evaluate each selected crop once; return predictions in manifest order."""
    if not len(dataset):
        return [], {'samples': 0, 'metrics': None, 'groups': {}, 'performance': None}
    loader = make_numeric_loader(dataset, batch_size=batch_size, shuffle=False,
                                 workers=workers, pin_memory=device.type == 'cuda')
    model.eval()
    predictions = []
    allocated = valid = batches = 0
    synchronize(device)
    started = perf_counter()
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f'Evaluate {dataset.directory.name}', disable=not progress, leave=False):
            batch = batch.to(device, non_blocking=device.type == 'cuda')
            logits = model(batch.images, batch.widths)
            losses = ctc_loss(logits, batch.texts, batch.widths, reduction='none').cpu().tolist()
            decoded = decode_greedy(logits, batch.widths)
            paths = logits.argmax(dim=-1).cpu()
            positions = torch.arange(paths.shape[1])
            nonblank = (paths != CTC_BLANK_INDEX) & (positions < batch.widths[:, None])
            last_columns = torch.where(nonblank, positions, -1).amax(dim=1).tolist()
            for i, (record, pred, loss, width) in enumerate(zip(batch.records, decoded, losses,
                                                                batch.widths.tolist(), strict=True)):
                if not math.isfinite(loss):
                    raise FloatingPointError('Nonfinite evaluation CTC loss')
                predictions.append(prediction_record(record, pred, loss / max(1, len(record['text'])),
                                      int((paths[i, :width] == CTC_BLANK_INDEX).sum()),
                                      last_nonblank_column=last_columns[i] if last_columns[i] >= 0 else None))
            height = batch.images.shape[2]
            valid += int(batch.widths.sum()) * height
            allocated += batch.num_samples * batch.images.shape[3] * height
            batches += 1
    synchronize(device)
    elapsed = perf_counter() - started
    predictions.sort(key=lambda row: row['id'])
    if [row['id'] for row in predictions] != [record['id'] for record in dataset.records]:
        raise RuntimeError('Evaluation did not cover the selected records exactly once')
    report = summarize_predictions(predictions)
    report['performance'] = {'seconds': elapsed, 'samples_per_second': len(predictions) / elapsed if elapsed else None,
                             'batches': batches, 'valid_pixels': valid, 'allocated_pixels': allocated,
                             'padding_fraction': 1 - valid / allocated}
    return predictions, report
