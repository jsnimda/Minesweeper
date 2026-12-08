"""Select and display evaluated phase-grid diagnostic samples."""
import random
import matplotlib.pyplot as plt
from grid_geometry.dataset.loader import PhaseDataset
from grid_geometry.models.factory import load_checkpoint_model
from grid_geometry.evaluation.visualize import plot_sample
from grid_geometry.training.device import select_device

def visualize_predictions(reports, metadata_by_split, saved_root, best_state, DEVICE, EVALUATION_LIMIT, EVALUATION_SEED, DIAGNOSTIC_SPLIT):
    records = reports[DIAGNOSTIC_SPLIT]["records"]
    metadata = metadata_by_split[DIAGNOSTIC_SPLIT]
    rng = random.Random(42)
    shuffled = rng.sample(records, len(records))
    selected = {}
    def select(record, reason):
        if record is not None:
            selected.setdefault(record["sample_id"], []).append(reason)
    def first(predicate):
        return next((r for r in shuffled if predicate(r, metadata[r["sample_id"]])), None)
    for category in ("complete", "interior", "side", "corner", "negative", "hard_negative"):
        select(first(lambda r, m, category=category: m.get("category") == category), category)
    positive = [r for r in records if metadata[r["sample_id"]].get("geometry")]
    if positive:
        pitch = lambda r: metadata[r["sample_id"]]["geometry"]["pitch_x"]
        select(min(positive, key=pitch), "smallest horizontal pitch")
        select(max(positive, key=pitch), "largest horizontal pitch")
    for label, predicate in (
        ("upsampled", lambda m: max((m.get("transform") or {}).get("scale_x", 1), (m.get("transform") or {}).get("scale_y", 1)) > 1),
        ("downsampled", lambda m: min((m.get("transform") or {}).get("scale_x", 1), (m.get("transform") or {}).get("scale_y", 1)) < 1),
    ):
        select(first(lambda r, m, predicate=predicate: predicate(m)), label)
    select(first(lambda r, m: r["positive"] and r.get("local_geometry_correct") is not True), "local geometry failure")
    select(first(lambda r, m: r["positive"] and r.get("local_geometry_correct") is True and not r["local_accepted"]), "correct local geometry rejected")
    select(first(lambda r, m: r["positive"] and r.get("local_geometry_correct") is False and r["local_accepted"]), "incorrect local geometry accepted")
    select(first(lambda r, m: not r["positive"] and (r["local_accepted"] or r["global"]["accepted"])), "false acceptance")
    print(f"Visualization split: {DIAGNOSTIC_SPLIT}; failure selection: {len(records)} evaluated samples, limit={EVALUATION_LIMIT}, seed={EVALUATION_SEED}")
    print(f"Selected {len(selected)} distinct samples")
    dataset = PhaseDataset(saved_root, DIAGNOSTIC_SPLIT, require_nonempty=True)
    indices = {name: i for i, name in enumerate(dataset.names)}
    device = select_device(DEVICE)
    model = load_checkpoint_model(best_state).to(device).eval()
    for sample_id, reasons in selected.items():
        print(f"{sample_id}: {', '.join(reasons)}")
        plot_sample(model, dataset.load_sample(indices[sample_id]), device=device)
        plt.show()


def load_evaluated_metadata(root, split, records):
    """Read metadata only for records present in the saved report."""
    import json
    from pathlib import Path
    return {r["sample_id"]: json.loads((Path(root) / split / (r["sample_id"] + ".json")).read_text())
            for r in records}



def crop_category(metadata):
    """Use recorded crop category or the saved truncation flags in newer samples."""
    category = metadata.get("category")
    if category not in ("positive", "boundary", "interior"):
        return category
    sides = (metadata.get("preprocessing") or {}).get("truncated_sides")
    if not isinstance(sides, dict) or set(sides) != {"left", "right", "top", "bottom"}:
        return None
    if not all(type(value) is bool for value in sides.values()):
        return None
    count = sum(sides.values())
    if count == 0:
        return "complete"
    if count == 4:
        return "interior"
    if count == 3:
        return "side"
    if count == 2 and sides["left"] != sides["right"] and sides["top"] != sides["bottom"]:
        return "corner"
    return None

def representative_selection(records, metadata, *, seed=42, random_examples=5):
    if type(random_examples) is not int or random_examples < 0:
        raise ValueError("random_examples must be a nonnegative integer")
    shuffled = random.Random(seed).sample(sorted(records, key=lambda r: r["sample_id"]), len(records))
    chosen, unavailable = {}, []
    def add(record, reason):
        if record is None:
            unavailable.append(reason)
        else:
            chosen.setdefault(record["sample_id"], []).append(reason)
    for record in shuffled[:random_examples]:
        add(record, "random")
    for category in ("complete", "interior", "side", "corner", "negative", "hard_negative"):
        add(next((r for r in shuffled if crop_category(metadata[r["sample_id"]]) == category), None), category)
    positive = [r for r in records if isinstance((metadata[r["sample_id"]].get("geometry") or {}).get("pitch_x"), (int, float))]
    for label, reverse in (("smallest horizontal pitch", False), ("largest horizontal pitch", True)):
        ordered = sorted(positive, key=lambda r: ((-1 if reverse else 1) * metadata[r["sample_id"]]["geometry"]["pitch_x"], r["sample_id"]))
        add(ordered[0] if ordered else None, label)
    for label, predicate in (("upsampled", lambda s: max(s) > 1), ("downsampled", lambda s: min(s) < 1)):
        def matches(r):
            m = metadata[r["sample_id"]]
            transform = m.get("transform") or {}
            scales = (m.get("preprocessing") or {}).get("actual_scale") or [transform.get("scale_x"), transform.get("scale_y")]
            return len(scales) == 2 and all(isinstance(x, (int, float)) for x in scales) and predicate(scales)
        add(next((r for r in shuffled if matches(r)), None), label)
    if len(shuffled) < random_examples:
        unavailable.append(f"{random_examples - len(shuffled)} random samples")
    return chosen, unavailable


def failure_selection(records, metadata, category):
    """Select known failures; None correctness is never treated as False."""
    predicates = {
        "lattice_rejected": lambda r: r["positive"] and r.get("local_correct") is True and not r["local_accepted"],
        "geometry_rejected": lambda r: r["positive"] and r.get("local_geometry_correct") is True and not r["local_accepted"],
        "complete_rejected": lambda r: r["positive"] and r.get("complete") and not r["global"]["accepted"],
        "lattice_incorrect": lambda r: r["positive"] and r["local_accepted"] and r.get("local_correct") is False,
        "geometry_incorrect": lambda r: r["positive"] and r["local_accepted"] and r.get("local_geometry_correct") is False,
        "complete_incorrect": lambda r: r["positive"] and r.get("complete") and r["global"]["accepted"] and r["global"].get("correct") is False,
        "negative": lambda r: not r["positive"] and r.get("category") == "negative" and (r["local_accepted"] or r["global"]["accepted"]),
        "hard_negative": lambda r: not r["positive"] and r.get("category") == "hard_negative" and (r["local_accepted"] or r["global"]["accepted"]),
        "partial": lambda r: r["positive"] and not r.get("complete") and r["global"]["accepted"],
    }
    def severity(r):
        if category == "lattice_incorrect":
            g = metadata[r["sample_id"]].get("geometry") or {}
            values = [(r.get(f"{kind}_error_{axis}"), g.get(f"pitch_{axis}")) for kind in ("pitch", "alignment") for axis in ("x", "y")]
            if all(isinstance(v, (int, float)) and isinstance(p, (int, float)) and p > 0 for v, p in values):
                return max(v / p for v, p in values)
        if category == "geometry_incorrect":
            sides = (r.get("equivalent_boundaries") or {}).get("sides", {})
            values = [v.get("error_cells") for v in sides.values()]
            if len(values) == 4 and all(isinstance(v, (int, float)) for v in values):
                return max(values)
        if category == "complete_incorrect":
            values = r["global"].get("boundary_errors") or []
            if len(values) == 4 and all(isinstance(v, (int, float)) for v in values):
                return max(values)
        return None
    selected = [r for r in records if predicates[category](r)]
    def order(r):
        value = severity(r)
        return (value is None, -value if value is not None else 0, r["sample_id"])
    return sorted(selected, key=order)


class DiagnosticGallery:
    """Display saved decisions alongside selected-sample reconstruction."""
    def __init__(self, run, records, metadata, split, device):
        self.records = {r["sample_id"]: r for r in records}
        self.metadata = metadata
        self.dataset = PhaseDataset(run.dataset_root, split, require_nonempty=True)
        self.indices = {name: i for i, name in enumerate(self.dataset.names)}
        self.device = select_device(device)
        self.model = run.model.to(self.device).eval()
        self.figures = {}

    def show(self, selected, limit=None):
        import json
        from IPython.display import display
        entries = list(selected.items()) if isinstance(selected, dict) else [(r["sample_id"], []) for r in selected]
        print(f"Qualifying samples: {len(entries)}; showing {min(len(entries), limit) if limit is not None else len(entries)}")
        for sample_id, reasons in entries[:limit]:
            record = self.records[sample_id]
            print(f"{sample_id}: {', '.join(reasons)}; crop category: {crop_category(self.metadata[sample_id]) or 'unavailable'}")
            print("Saved evaluation record:", json.dumps(record, indent=2))
            print("Ground truth:", json.dumps(self.metadata[sample_id].get("geometry"), indent=2))
            print("Visualization below reconstructs geometry from repeated inference; saved decisions above remain authoritative.")
            if sample_id not in self.figures:
                self.figures[sample_id] = plot_sample(self.model, self.dataset.load_sample(self.indices[sample_id]), device=self.device)
                plt.close(self.figures[sample_id])
            display(self.figures[sample_id])
