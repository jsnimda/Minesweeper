"""Deterministic, reusable matching and failure analysis for detection diagnostics."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import random

from grid_detection.dataset.yolo import YOLO_CLASSES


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


def failure_events(item, category, class_id):
    m, gt, pred = item['matching'], item['gt'], item['predictions']
    if category == 'missed': return [g for g in m['missed'] if gt[g][0] == class_id]
    if category == 'false_positives': return [p for p in m[category] if pred[p][0] == class_id]
    if category == 'localization': return [pair for pair in m['matches'] + m['low_iou'] if gt[pair[0]][0] == class_id]
    if category in ('confusion', 'duplicates'): return [pair for pair in m[category] if gt[pair[0]][0] == class_id]
    raise ValueError(f'Unknown failure category: {category}')


def rank_failures(items, category, limit, class_id=None):
    if type(limit) is not int or limit < 0:
        raise ValueError('limit must be a nonnegative integer')
    ranked = []
    for item in items:
        m, gt, pred = item['matching'], item['gt'], item['predictions']
        if class_id is not None:
            events = failure_events(item, category, class_id)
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
            pairs = m['matches'] + m['low_iou']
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


def _bucket(value, edges, labels):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value): return 'unavailable'
    for edge, label in zip(edges, labels):
        if value < edge: return label
    return labels[-1]


def grid_recall_groups(items):
    """Summarize each ground-truth grid once; join boards by normalized box, not order."""
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    grid_id = YOLO_CLASSES.index('grid')
    surface_fields = {'classic_bevel_ratio', 'classic_border_ratio', 'microsoft_gap_ratio',
                      'microsoft_elevation_ratio', 'flat_border_ratio', 'rounded_gap_ratio',
                      'rounded_radius_ratio', 'boundary_ratio'}
    for item in items:
        record = item['record']; size = record.get('final_size'); boards = record.get('boards') or []
        grids = [g for g, (cls, _) in enumerate(item['gt']) if cls == grid_id]
        board_boxes = []
        for board in boards:
            box = board.get('final_grid_box')
            if box and size and len(size) == 2 and size[0] and size[1]:
                board_boxes.append(tuple(v / size[i % 2] for i, v in enumerate(box)))
            else: board_boxes.append((0, 0, 0, 0))
        candidates = [(box_iou(item['gt'][g][1], box), g, b) for g in grids for b, box in enumerate(board_boxes)]
        board_for, used = {}, set()
        for overlap, g, b in sorted(candidates, key=lambda x: (-x[0], x[1], x[2])):
            if (overlap >= 0.99 and g not in board_for and b not in used
                    and sum(v >= 0.99 for v, other_g, _ in candidates if other_g == g) == 1
                    and sum(v >= 0.99 for v, _, other_b in candidates if other_b == b) == 1):
                board_for[g] = boards[b]; used.add(b)
        matched = {g for g, _, _ in item['matching']['matches']}
        for g in grids:
            board = board_for.get(g, {}); box = item['gt'][g][1]
            area = max(0, box[2]-box[0]) * max(0, box[3]-box[1])
            cols = board.get('columns'); final_box = board.get('final_grid_box')
            pitch = (final_box[2]-final_box[0])/cols if final_box and isinstance(cols, int) and cols > 0 else None
            appearance = board.get('appearance')
            surface = ('geometry override recorded' if surface_fields.intersection(appearance) else 'no geometry override recorded') if isinstance(appearance, dict) else 'unavailable'
            enabled = record.get('augmentation_enabled')
            dimensions = {
                'Board style': board.get('style') or 'unavailable',
                'Effective cell pitch (pixels)': _bucket(pitch, (12, 20, 32, 48), ('<12', '12–<20', '20–<32', '32–<48', '≥48')),
                'Relative grid area': _bucket(area, (.01, .05, .2, .5), ('<1%', '1–<5%', '5–<20%', '20–<50%', '≥50%')),
                'Scene type': record.get('scene_mode') or 'unavailable',
                'Board count': str(record['board_count']) if record.get('board_count') is not None else 'unavailable',
                'Game progress': _bucket(board.get('progress'), (.25, .5, .75, 1.01), ('<25%', '25–<50%', '50–<75%', '75–100%', '>100%')),
                'Surface customization': surface,
                'Capture augmentation': 'enabled' if enabled is True else 'disabled' if enabled is False else 'unavailable',
            }
            for dimension, value in dimensions.items():
                groups[dimension][str(value)][1] += 1
                groups[dimension][str(value)][0] += g in matched
    return {dimension: [(name, tp, total, tp/total if total else None)
                        for name, (tp, total) in sorted(values.items())]
            for dimension, values in groups.items()}
