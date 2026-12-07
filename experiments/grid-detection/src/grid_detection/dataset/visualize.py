"""Visualize saved detection samples and annotations."""
import random
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from PIL import Image
from grid_detection.dataset.yolo import YOLO_CLASSES

def visualize_samples(records, destination, seed=42, random_count=3, representative_count=1):
    if type(random_count) is not int or random_count < 0 or type(representative_count) is not int or representative_count < 0:
        raise ValueError("Sample counts must be nonnegative integers")
    rng = random.Random(seed)
    selected = {}
    def choose(label, record):
        if record is None:
            print(f"Unavailable: {label}")
        else:
            selected.setdefault(record["image"], {"record": record, "reasons": []})["reasons"].append(label)

    def box_areas(record):
        size = record.get("final_size")
        if not size or not size[0] or not size[1]: return []
        return [(b["final_grid_box"][2]-b["final_grid_box"][0]) *
                (b["final_grid_box"][3]-b["final_grid_box"][1]) / (size[0]*size[1])
                for b in record.get("boards", []) if b.get("final_grid_box")]

    def fitted(record):
        return any(b.get("sampled_cell_size") is not None and b.get("resolved_cell_size") is not None
                   and b["sampled_cell_size"] > b["resolved_cell_size"] for b in record.get("boards", []))

    for record in rng.sample(records, min(random_count, len(records))): choose("random", record)
    def select_many(label, candidates):
        if not candidates and representative_count:
            choose(label, None)
        for record in candidates[:representative_count]: choose(label, record)

    modes = ("desktop", "game") + (("grid",) if any(r.get("scene_mode") == "grid" for r in records) else ())
    for mode in modes:
        select_many(mode, [r for r in records if r.get("scene_mode") == mode])
    select_many("negative", [r for r in records if not r.get("board_ids")])
    select_many("multi-board", [r for r in records if len(r.get("board_ids", [])) > 1])
    select_many("fitted board", [r for r in records if fitted(r)])
    scaled = [r for r in records if (r.get("desktop") or {}).get("screen", {}).get("scale") is not None]
    select_many("highest desktop scale", sorted(scaled, key=lambda r: -r["desktop"]["screen"]["scale"]))
    with_boxes = [r for r in records if box_areas(r)]
    select_many("smallest grid box", sorted(with_boxes, key=lambda r: min(box_areas(r))))
    select_many("largest grid box", sorted(with_boxes, key=lambda r: -max(box_areas(r))))

    items = list(selected.values())
    for item in items:
        batch = [item]
        fig, axes = plt.subplots(1, 1, figsize=(14, 8), squeeze=False)
        for ax, item in zip(axes.flat, batch):
            record = item["record"]
            with Image.open(destination / record["image"]) as image:
                ax.imshow(image)
                width, height = image.size
            for line in (destination / record["label"]).read_text().splitlines():
                class_id, x, y, w, h = map(float, line.split())
                class_id = int(class_id)
                left, top = (x-w/2)*width, (y-h/2)*height
                color = f"C{class_id}"
                ax.add_patch(Rectangle((left, top), w*width, h*height, fill=False, edgecolor=color, linewidth=1.5))
                rgb = to_rgb(color)
                text_color = 'black' if sum(v*w for v, w in zip(rgb, (.2126, .7152, .0722))) > .55 else 'white'
                at_top = top <= height * .025
                ax.annotate(YOLO_CLASSES[class_id], xy=(left, top), xytext=(0, -2 if at_top else 2),
                            textcoords='offset points', ha='right' if left > width * .9 else 'left',
                            va='top' if at_top else 'bottom', color=text_color, fontsize=7,
                            annotation_clip=False, bbox=dict(facecolor=color, edgecolor='none', pad=1))
            scale = (record.get("desktop") or {}).get("screen", {}).get("scale")
            scale_text = f" | desktop scale={scale:g}" if scale is not None else ""
            ax.set_title(f"{', '.join(item['reasons'])}\n{record['split']}/{Path(record['image']).name} | {record.get('scene_mode')} | boards={len(record.get('board_ids', []))}{scale_text}", fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        plt.show()
