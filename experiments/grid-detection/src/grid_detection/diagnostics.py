"""Deterministic, reusable matching and failure analysis for detection diagnostics."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import random
from statistics import mean, median

from grid_detection.dataset.yolo import YOLO_CLASSES
from grid_detection.dataset.geometry import capture_scale, effective_geometry


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def _pair(gt, predictions, candidates, minimum):
    pairs = sorted(((box_iou(gt[g][1], predictions[p][1]), predictions[p][2], g, p)
                    for g, p in candidates), key=lambda x: (-x[0], -x[1], x[2], x[3]))
    used_g, used_p, result = set(), set(), []
    for overlap, _, g, p in pairs:
        if overlap >= minimum and g not in used_g and p not in used_p:
            used_g.add(g); used_p.add(p)
            result.append((g, p, overlap))
    return result


def match_image(gt, predictions, match_iou=0.5):
    """Greedy highest-IoU matching; ties use confidence, then input indices.

    Low-IoU pairs and confusion are diagnostic associations, never true positives.
    Confusion requires two unmatched objects and excludes duplicate predictions.
    """
    if not 0 <= match_iou <= 1:
        raise ValueError('match_iou must be between 0 and 1')
    same = [(g, p) for g in range(len(gt)) for p in range(len(predictions)) if gt[g][0] == predictions[p][0]]
    matches = _pair(gt, predictions, same, match_iou)
    mg, mp = {g for g, _, _ in matches}, {p for _, p, _ in matches}
    unmatched_g = set(range(len(gt))) - mg
    unmatched_p = set(range(len(predictions))) - mp
    duplicates = []
    for p in sorted(unmatched_p):
        candidates = [(box_iou(gt[g][1], predictions[p][1]), g) for g in mg if gt[g][0] == predictions[p][0]]
        if candidates:
            overlap, g = min(candidates, key=lambda v: (-v[0], v[1]))
            if overlap >= match_iou:
                duplicates.append((g, p, overlap))
    duplicate_p = {p for _, p, _ in duplicates}
    low = _pair(gt, predictions, [(g, p) for g, p in same if g in unmatched_g and p in unmatched_p
                                   and p not in duplicate_p and box_iou(gt[g][1], predictions[p][1]) < match_iou], 0.1)
    # An unmatched prediction with a plausible same-class object is not class confusion.
    confusion_candidates = [(g, p) for g in unmatched_g for p in unmatched_p - duplicate_p
                            if gt[g][0] != predictions[p][0]
                            and not any(gt[k][0] == predictions[p][0] and box_iou(gt[k][1], predictions[p][1]) >= 0.1
                                        for k in range(len(gt)))]
    confusion = _pair(gt, predictions, confusion_candidates, max(0.5, match_iou))
    return {'matches': matches, 'missed': sorted(unmatched_g), 'false_positives': sorted(unmatched_p),
            'low_iou': low, 'confusion': confusion, 'duplicates': duplicates}


def read_labels(root, record):
    labels = []
    for line in (Path(root) / record['label']).read_text().splitlines():
        cls, x, y, w, h = map(float, line.split())
        labels.append((int(cls), (x-w/2, y-h/2, x+w/2, y+h/2)))
    return labels


def collect_diagnostics(records, root, predictions, split, match_iou=0.5):
    """Match previously exported and filtered predictions to saved labels."""
    if not 0 <= match_iou <= 1: raise ValueError('Invalid diagnostic threshold')
    examples = [record for record in records if record.get('split') == split]
    result = []
    if set(predictions) != {record['image'] for record in examples}: raise ValueError('Prediction image coverage mismatch')
    for record in examples:
        gt = read_labels(root, record); pred = predictions[record['image']]
        result.append({'record': record, 'gt': gt, 'predictions': pred,
                       'matching': match_image(gt, pred, match_iou)})
    return result


def failure_events(item, category, class_id=None, *, localization_iou=0.9):
    m, gt, pred = item['matching'], item['gt'], item['predictions']
    if not 0 <= localization_iou <= 1:
        raise ValueError('localization_iou must be between 0 and 1')
    if category == 'missed': return [g for g in m['missed'] if class_id is None or gt[g][0] == class_id]
    if category == 'false_positives': return [p for p in m[category] if class_id is None or pred[p][0] == class_id]
    if category == 'localization':
        pairs = [pair for pair in m['matches'] if pair[2] < localization_iou] + m['low_iou']
    elif category in ('confusion', 'duplicates'):
        pairs = m[category]
    else:
        raise ValueError(f'Unknown failure category: {category}')
    return [pair for pair in pairs if class_id is None or gt[pair[0]][0] == class_id]


def rank_failures(items, category, limit, class_id=None, *, localization_iou=0.9):
    if type(limit) is not int or limit < 0:
        raise ValueError('limit must be a nonnegative integer')
    ranked = []
    for item in items:
        m, gt, pred = item['matching'], item['gt'], item['predictions']
        if class_id is not None:
            events = failure_events(item, category, class_id, localization_iou=localization_iou)
            if not events: continue
            if category == 'missed': key = (-len(events),)
            elif category == 'false_positives': key = (-max(pred[p][2] for p in events),)
            elif category == 'localization': key = (min(pair[2] for pair in events),)
            else: key = (-max(pred[p][2] for _, p, _ in events), -max(iou for _, _, iou in events))
            ranked.append((key, item['record']['image'], item))
            continue
        if category == 'missed':
            missed = m['missed']
            if not missed: continue
            key = (-sum(gt[g][0] == YOLO_CLASSES.index('grid') for g in missed), -len(missed))
        elif category == 'false_positives':
            if not m[category]: continue
            key = (-max(pred[p][2] for p in m[category]),)
        elif category == 'localization':
            pairs = failure_events(item, category, localization_iou=localization_iou)
            if not pairs: continue
            key = (min(x[2] for x in pairs),)
        elif category in ('confusion', 'duplicates'):
            if not m[category]: continue
            key = (-max(pred[p][2] for _, p, _ in m[category]), -max(iou for _, _, iou in m[category]))
        else:
            raise ValueError(f'Unknown failure category: {category}')
        ranked.append((key, item['record']['image'], item))
    return [item for _, _, item in sorted(ranked, key=lambda entry: (entry[0], entry[1]))[:limit]]


def class_summary(items):
    totals = {name: Counter() for name in YOLO_CLASSES}
    for item in items:
        m = item['matching']
        for g, _, _ in m['matches']: totals[YOLO_CLASSES[item['gt'][g][0]]]['tp'] += 1
        for g in m['missed']: totals[YOLO_CLASSES[item['gt'][g][0]]]['fn'] += 1
        for p in m['false_positives']: totals[YOLO_CLASSES[item['predictions'][p][0]]]['fp'] += 1
    rows = []
    for name, counts in totals.items():
        tp, fp, fn = (counts[k] for k in ('tp', 'fp', 'fn'))
        rows.append((name, tp, fp, fn, tp/(tp+fp) if tp+fp else None, tp/(tp+fn) if tp+fn else None))
    return rows


def operating_point_summary(items):
    """Summarize fixed-threshold matches, including micro-averaged IoU."""
    overlaps = {name: [] for name in YOLO_CLASSES}
    for item in items:
        for g, _, iou in item['matching']['matches']:
            overlaps[YOLO_CLASSES[item['gt'][g][0]]].append(iou)
    counts = class_summary(items)
    all_overlaps = [value for values in overlaps.values() for value in values]
    def row(name, tp, fp, fn, values):
        return (name, tp + fn, tp + fp, tp, fp, fn,
                tp / (tp + fp) if tp + fp else None,
                tp / (tp + fn) if tp + fn else None,
                2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                mean(values) if values else None, median(values) if values else None)
    rows = [row(name, tp, fp, fn, overlaps[name]) for name, tp, fp, fn, _, _ in counts]
    rows.append(row('Overall (micro)', *(sum(r[i] for r in counts) for i in (1, 2, 3)), all_overlaps))
    return rows


def diagnostic_distributions(items):
    """Return matched IoUs by class and confidence scores by match outcome."""
    overlaps = {name: [] for name in YOLO_CLASSES}
    confidence = {'TP': [], 'FP': []}
    for item in items:
        for g, p, iou in item['matching']['matches']:
            overlaps[YOLO_CLASSES[item['gt'][g][0]]].append(iou)
            confidence['TP'].append(item['predictions'][p][2])
        confidence['FP'].extend(item['predictions'][p][2] for p in item['matching']['false_positives'])
    return overlaps, confidence


def representative(items, count):
    if type(count) is not int or count < 0: raise ValueError('count must be a nonnegative integer')
    rng = random.Random(42)
    shuffled = rng.sample(items, len(items))
    selected = {x['record']['image']: x for x in shuffled[:count]}
    for predicate in (lambda r: not r.get('board_ids'), lambda r: len(r.get('board_ids', [])) > 1):
        item = next((x for x in shuffled if predicate(x['record'])), None)
        if item: selected[item['record']['image']] = item
    grids = [((box[2]-box[0])*(box[3]-box[1]), x['record']['image'], x)
             for x in items for cls, box in x['gt'] if YOLO_CLASSES[cls] == 'grid']
    if grids:
        x = min(grids, key=lambda a: (a[0], a[1]))[-1]
        selected[x['record']['image']] = x
    return list(selected.values())


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _fixed(value, width, *, endpoint=None):
    if not _number(value) or value < 0: return (1, 0, 'unavailable')
    if endpoint is not None and value == endpoint: return (0, value, f'{value:g}%')
    index = math.floor(value / width + 1e-10)
    low, high = index * width, (index + 1) * width
    return (0, low, f'{low:g}–<{high:g}')


def _log_bin(value, *, base=10, centered=False):
    if not _number(value) or value <= 0: return (1, 0, 'unavailable')
    shift = .5 if centered else 0
    index = math.floor(math.log(value, base) + shift + 1e-10)
    low, high = base ** (index - shift), base ** (index + 1 - shift)
    return (0, index, f'{low:.3g}–<{high:.3g}')


def _category(value):
    return (1, '', 'unavailable') if value is None or value == '' else (0, str(value), str(value))


def _board_associations(item):
    record = item['record']; size = record.get('final_size'); boards = record.get('boards') or []
    grids = [g for g, (cls, _) in enumerate(item['gt']) if cls == YOLO_CLASSES.index('grid')]
    boxes = []
    for board in boards:
        box = board.get('final_grid_box')
        if box and len(box) == 4 and size and len(size) == 2 and all(_number(v) and v > 0 for v in size):
            boxes.append(tuple(v / size[i % 2] for i, v in enumerate(box)))
        else:
            boxes.append((0, 0, 0, 0))
    candidates = [(box_iou(item['gt'][g][1], box), g, b) for g in grids for b, box in enumerate(boxes)]
    return {g: boards[b] for overlap, g, b in candidates if overlap >= .99
            and sum(v >= .99 for v, other_g, _ in candidates if other_g == g) == 1
            and sum(v >= .99 for v, _, other_b in candidates if other_b == b) == 1}


def _group_rows(groups):
    return {dimension: [(key[2], total, len(ious), total - len(ious), len(ious) / total,
                         mean(ious) if ious else None)
                        for key, (total, ious) in sorted(values.items())]
            for dimension, values in groups.items()}


def _add_group(groups, dimension, key, iou):
    entry = groups[dimension][key]
    entry[0] += 1
    if iou is not None: entry[1].append(iou)


def grid_recall_groups(items):
    """Group each ground-truth grid by saved metadata and existing matches."""
    groups = defaultdict(lambda: defaultdict(lambda: [0, []]))
    for item in items:
        record = item['record']; associations = _board_associations(item)
        matches = {g: iou for g, _, iou in item['matching']['matches']}
        scale = capture_scale(record)
        capture = 'unavailable' if scale is None else 'native' if scale == (1., 1.) else 'resized'
        aug = record.get('augmentation') or {}
        jpeg = 'no JPEG' if record.get('augmentation_enabled') is False else (
            'no JPEG' if 'jpeg_quality' in aug and aug['jpeg_quality'] is None else aug.get('jpeg_quality'))
        for g, (cls, box) in enumerate(item['gt']):
            if cls != YOLO_CLASSES.index('grid'): continue
            board = associations.get(g, {}); rows = board.get('rows'); cols = board.get('columns')
            rows = rows if type(rows) is int and rows > 0 else None
            cols = cols if type(cols) is int and cols > 0 else None
            cells = rows * cols if rows and cols else None
            mines = board.get('mine_count'); progress = board.get('progress')
            appearance = (board.get('sampling') or {}).get('appearance') or {}
            area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
            dimensions = {
                'Rows': _fixed(rows, 5), 'Columns': _fixed(cols, 5),
                'Total cells': _log_bin(cells), 'Aspect ratio': _log_bin(cols / rows if cells else None, base=2, centered=True),
                'Effective cell size (px)': _fixed(effective_geometry(record, board, 'cell_width', 'cell_height'), 5),
                'Effective grid pitch (px)': _fixed(effective_geometry(record, board, 'pitch_x', 'pitch_y'), 5),
                'Relative grid area': _log_bin(area),
                'Rendering style': _category(board.get('style')),
                'Sampled appearance mode': _category(appearance.get('appearance_mode')),
                'Sampled color mode': _category(appearance.get('color_mode')),
                'Scene mode': _category(record.get('scene_mode')),
                'Board count': _fixed(record.get('board_count'), 1),
                'Game status': _category(board.get('status')),
                'Sampled progress (%)': _fixed(progress * 100 if _number(progress) and 0 <= progress <= 1 else None, 10, endpoint=100),
                'Mine density (%)': _fixed(100 * mines / cells if type(mines) is int and mines >= 0 and cells else None, 5),
                'Native / resized': _category(capture),
                'Capture scale': _fixed(min(scale) if scale else None, .1),
                'JPEG quality': ((0, jpeg, str(jpeg)) if _number(jpeg) else
                                 (1, 0, 'no JPEG') if jpeg == 'no JPEG' else (2, 0, 'unavailable')),
            }
            if capture == 'resized': dimensions['Applied resampling'] = _category(aug.get('resampling'))
            for dimension, value in dimensions.items(): _add_group(groups, dimension, value, matches.get(g))
    return _group_rows(groups)


def object_size_groups(items):
    """Group all ground truths by common logarithmic normalized-area bins."""
    groups = defaultdict(lambda: defaultdict(lambda: [0, []]))
    for name in YOLO_CLASSES: groups[name]  # Keep all classes in detection order.
    for item in items:
        matches = {g: iou for g, _, iou in item['matching']['matches']}
        for g, (cls, box) in enumerate(item['gt']):
            area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
            _add_group(groups, YOLO_CLASSES[cls], _log_bin(area), matches.get(g))
    return _group_rows(groups)


def negative_scene_summary(items):
    negatives = [item for item in items if not item['gt']]
    counts = Counter(YOLO_CLASSES[item['predictions'][p][0]] for item in negatives
                     for p in item['matching']['false_positives'])
    images = len(negatives)
    alarms = sum(bool(item['matching']['false_positives']) for item in negatives)
    return {'images': images, 'false_alarm_images': alarms,
            'false_alarm_rate': alarms / images if images else None,
            'mean_false_positives': sum(counts.values()) / images if images else None,
            'per_class': {name: counts[name] for name in YOLO_CLASSES}}
