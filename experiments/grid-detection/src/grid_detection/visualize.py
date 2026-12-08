"""Prediction diagnostic galleries built from a shared inference cache."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from PIL import Image
from grid_detection.dataset.yolo import YOLO_CLASSES
from grid_detection.diagnostics import diagnostic_distributions, operating_point_summary, failure_events, grid_recall_groups, negative_scene_summary, object_size_groups, rank_failures, representative
from grid_detection.notebook_display import show_table


def show_diagnostic_summary(items):
    show_table('Fixed-threshold operating-point metrics',
               ('Class', 'Ground truth', 'Predicted', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1',
                'Mean matched IoU', 'Median matched IoU'), operating_point_summary(items))
    print('These metrics use the diagnostic confidence and IoU thresholds; native Ultralytics metrics use different evaluation conventions.')


def show_diagnostic_distributions(items):
    overlaps, confidence = diagnostic_distributions(items)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    present = [(name, values) for name, values in overlaps.items() if values]
    if present:
        axes[0].boxplot([values for _, values in present], orientation='horizontal',
                        tick_labels=[f'{name} (n={len(values)})' for name, values in present])
        axes[0].set(xlim=(0, 1), xlabel='Matched IoU', title='Matched IoU by class')
    else:
        axes[0].text(.5, .5, 'No matched objects', ha='center', va='center', transform=axes[0].transAxes)
        axes[0].set_axis_off()
    if any(confidence.values()):
        for label, values in confidence.items():
            axes[1].hist(values, bins=[i / 20 for i in range(21)], alpha=.5, label=f'{label} (n={len(values)})')
        axes[1].set(xlim=(0, 1), xlabel='Confidence', ylabel='Predictions', title='Prediction confidence by outcome')
        axes[1].legend()
    else:
        axes[1].text(.5, .5, 'No predictions', ha='center', va='center', transform=axes[1].transAxes)
        axes[1].set_axis_off()
    fig.tight_layout()
    plt.show()


def show_per_class_ap(reports):
    splits_to_compare = tuple(reports)
    split_labels = {"val": "Validation", "test": "Test"}
    classes = [name for name in YOLO_CLASSES if any(name in reports[s]["per_class"] for s in splits_to_compare)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (key, title) in zip(axes, (("ap50", "AP50"), ("ap75", "AP75"), ("ap50_95", "AP50–95"))):
        for i, split in enumerate(splits_to_compare):
            label, color = split_labels[split], {"val": "#648bc5", "test": "#54a68b"}[split]
            for x, name in enumerate(classes):
                value = reports[split]["per_class"].get(name, {}).get(key)
                if value is not None:
                    ax.bar(x + (i-.5)*.36, value*100, .36, color=color, label=label if x == 0 else None)
                else:
                    ax.text(x + (i-.5)*.36, 2, "—", ha="center")
        ax.set(title=title, ylabel="AP (%)", ylim=(0, 100))
        ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    fig.legend(handles=[Patch(color={"val": "#648bc5", "test": "#54a68b"}[s], label=split_labels[s]) for s in splits_to_compare], loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, .93))
    plt.show()


def show_grouped_metrics(groups, dimensions):
    """Show compact tables and combined recall/IoU plots for requested dimensions."""
    rows = [(dimension, *row) for dimension in dimensions
            for row in (groups.get(dimension) or [('unavailable', 0, 0, 0, None, None)])]
    populated = [name for name in dimensions if groups.get(name)]
    show_table('Grouped ground-truth metrics',
               ('Dimension', 'Group', 'Ground truth', 'TP', 'FN', 'Recall', 'Mean matched IoU'), rows)
    if not populated:
        return
    columns = min(2, len(populated))
    rows = (len(populated) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 3 * rows), squeeze=False)
    for ax, dimension in zip(axes.flat, populated):
        data = groups[dimension]
        positions = range(len(data))
        ax.plot(positions, [row[4] for row in data], 'o-', label='Recall')
        ax.plot(positions, [row[5] if row[5] is not None else float('nan') for row in data], 's--', label='Mean matched IoU')
        ax.set_xticks(list(positions), [f'{row[0]} (n={row[1]})' for row in data], rotation=35, ha='right', fontsize=7)
        ax.set(title=dimension, ylim=(0, 1.05), ylabel='Value')
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(populated):]:
        ax.set_visible(False)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def show_negative_scenes(items):
    summary = negative_scene_summary(items)
    show_table('Negative images (no ground-truth objects)',
               ('Images', 'Images with false positives', 'False alarm rate', 'Mean false positives / image'),
               [(summary['images'], summary['false_alarm_images'], summary['false_alarm_rate'], summary['mean_false_positives'])])
    show_table('False positives on negative images', ('Class', 'False positives'), summary['per_class'].items())



def show_pr_curves(evaluation_root, splits):
    for split in splits:
        path = evaluation_root / split / 'BoxPR_curve.png'
        if path.is_file():
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.imshow(plt.imread(path)); ax.set_title(f'{split}: saved precision–recall curve'); ax.axis('off')
            plt.show()


def show_gallery(items, root, *, category=None, class_id=None, limit=10, random_examples=5, localization_iou=0.9):
    selected = representative(items, random_examples) if category is None else rank_failures(items, category, limit, class_id, localization_iou=localization_iou)
    if category is not None:
        events_by_image = [failure_events(item, category, class_id, localization_iou=localization_iou) for item in items]
        total = sum(len(events) for events in events_by_image)
        affected = sum(bool(events) for events in events_by_image)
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
            events = failure_events(item, category, localization_iou=localization_iou)
            highlight_g = {g for g, _, _ in events}
            highlight_p = {p for _, p, _ in events}
        elif category in ('confusion', 'duplicates'):
            highlight_g = {g for g, _, _ in m[category]}; highlight_p = {p for _, p, _ in m[category]}
        else: highlight_g, highlight_p = set(), set()
        if category is not None and class_id is not None:
            events = failure_events(item, category, class_id, localization_iou=localization_iou)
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
            label_positions = []
            for index, obj in enumerate(objects):
                cls, (x1, y1, x2, y2) = obj[:2]; color = colors[cls]
                ax.add_patch(Rectangle((x1*width, y1*height), (x2-x1)*width, (y2-y1)*height,
                                       fill=False, edgecolor='yellow' if index in highlights else color,
                                       linewidth=3 if index in highlights else 1.5))
                values = overlaps.get(index); values = values if isinstance(values, list) else [values] if values is not None else []
                label = YOLO_CLASSES[cls] + (f' {obj[2]:.2f}' if len(obj) > 2 else '')
                label += ' IoU ' + '/'.join(f'{v:.2f}' for v in values) if values else ' IoU —'
                x, y = x1*width, y1*height
                offset = sum(abs(x - px) < width * .12 and abs(y - py) < height * .04
                             for px, py in label_positions)
                label_positions.append((x, y))
                ax.annotate(label, (x, y), xytext=(0, -9 * offset), textcoords='offset points',
                            color='white', backgroundcolor=color, fontsize=6)
            ax.set_title(title); ax.axis('off')
        fig.suptitle(f"{record['image']} | TP {len(m['matches'])}  FN {len(m['missed'])}  FP {len(m['false_positives'])}  low IoU {len(m['low_iou'])}  confusion {len(m['confusion'])}  duplicates {len(m['duplicates'])}")
        fig.legend(handles=[Patch(color=colors[i], label=name) for i, name in enumerate(YOLO_CLASSES)] +
                   [Patch(color='yellow', label='highlighted')], loc='lower center', ncol=len(YOLO_CLASSES)+1, fontsize=8)
        fig.tight_layout(rect=(0, .05, 1, .95))
        try:
            plt.show()
        finally:
            plt.close(fig)
