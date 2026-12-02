"""Prediction diagnostic galleries built from a shared inference cache."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from PIL import Image
from grid_detection.dataset.yolo import YOLO_CLASSES
from grid_detection.diagnostics import class_summary, failure_events, grid_recall_groups, rank_failures, representative
from grid_detection.notebook_display import show_table


def show_diagnostic_summary(items):
    show_table('Operating-point counts', ('Class', 'TP', 'FP', 'FN', 'Precision', 'Recall'), class_summary(items))
    print('Precision and recall use the diagnostic confidence and IoU thresholds; they may differ from Ultralytics summary metrics.')


def show_grid_recall(items):
    groups = grid_recall_groups(items)
    if not groups:
        print('No ground-truth grids available.')
        return
    print('Each denominator is ground-truth grids. Geometry override recorded indicates an explicit surface ratio, not necessarily a change from renderer defaults; unavailable includes historical metadata that cannot be joined reliably.')
    for title, rows in groups.items():
        show_table(title, ('Group', 'Detected grids', 'Ground-truth grids', 'Recall'), rows)


def show_pr_curves(evaluation_root, splits):
    for split in splits:
        path = evaluation_root / split / 'BoxPR_curve.png'
        if path.is_file():
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.imshow(plt.imread(path)); ax.set_title(f'{split}: saved precision–recall curve'); ax.axis('off')
            plt.show()


def show_gallery(items, root, *, category=None, class_id=None, limit=10, random_examples=5):
    selected = representative(items, random_examples) if category is None else rank_failures(items, category, limit, class_id)
    if category is not None and class_id is not None:
        total = sum(len(failure_events(item, category, class_id)) for item in items)
        affected = sum(bool(failure_events(item, category, class_id)) for item in items)
        print(f'{total} associated objects across {affected} images; displaying {len(selected)} images.')
    if not selected:
        print('No examples available for this section.')
        return
    colors = [f'C{i}' for i in range(len(YOLO_CLASSES))]
    for item in selected:
        record, gt, pred, m = item['record'], item['gt'], item['predictions'], item['matching']
        pairs = m['matches'] + m['low_iou'] + m['confusion'] + m['duplicates']
        g_iou = {}; p_iou = {}
        for g, p, overlap in pairs:
            g_iou.setdefault(g, []).append(overlap); p_iou[p] = overlap
        if category == 'missed': highlight_g, highlight_p = set(m['missed']), set()
        elif category == 'false_positives': highlight_g, highlight_p = set(), set(m['false_positives'])
        elif category == 'localization':
            highlight_g = {g for g, _, _ in m['matches'] + m['low_iou']}
            highlight_p = {p for _, p, _ in m['matches'] + m['low_iou']}
        elif category in ('confusion', 'duplicates'):
            highlight_g = {g for g, _, _ in m[category]}; highlight_p = {p for _, p, _ in m[category]}
        else: highlight_g, highlight_p = set(), set()
        if category is not None and class_id is not None:
            events = failure_events(item, category, class_id)
            if category == 'missed': highlight_g, highlight_p = set(events), set()
            elif category == 'false_positives': highlight_g, highlight_p = set(), set(events)
            else:
                highlight_g = {g for g, _, _ in events}; highlight_p = {p for _, p, _ in events}
        with Image.open(root / record['image']) as im:
            image = im.convert('RGB'); width, height = image.size
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        for ax, objects, title, highlights, overlaps in ((axes[0], gt, 'Ground truth', highlight_g, g_iou),
                                                         (axes[1], pred, 'Predictions', highlight_p, p_iou)):
            ax.imshow(image)
            for index, obj in enumerate(objects):
                cls, (x1, y1, x2, y2) = obj[:2]; color = colors[cls]
                ax.add_patch(Rectangle((x1*width, y1*height), (x2-x1)*width, (y2-y1)*height,
                                       fill=False, edgecolor='yellow' if index in highlights else color,
                                       linewidth=3 if index in highlights else 1.5))
                values = overlaps.get(index); values = values if isinstance(values, list) else [values] if values is not None else []
                label = YOLO_CLASSES[cls] + (f' {obj[2]:.2f}' if len(obj) > 2 else '')
                label += ' IoU ' + '/'.join(f'{v:.2f}' for v in values) if values else ' IoU —'
                ax.text(x1*width, y1*height, label, color='white', backgroundcolor=color, fontsize=6)
            ax.set_title(title); ax.axis('off')
        fig.suptitle(f"{record['image']} | TP {len(m['matches'])}  FN {len(m['missed'])}  FP {len(m['false_positives'])}  low IoU {len(m['low_iou'])}  confusion {len(m['confusion'])}  duplicates {len(m['duplicates'])}")
        fig.legend(handles=[Patch(color=colors[i], label=name) for i, name in enumerate(YOLO_CLASSES)] +
                   [Patch(color='yellow', label='highlighted')], loc='lower center', ncol=len(YOLO_CLASSES)+1, fontsize=8)
        fig.tight_layout(rect=(0, .05, 1, .95)); plt.show()
