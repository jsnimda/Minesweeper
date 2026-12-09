"""Select and display evaluated phase-grid diagnostic samples."""
import random
import matplotlib.pyplot as plt
from grid_geometry.dataset.loader import PhaseDataset
from grid_geometry.models.factory import load_checkpoint_model
from grid_geometry.evaluation.visualize import (
    overlay_saved_global, overlay_saved_local_boundaries, overlay_saved_local_lattice, plot_sample,
)
from grid_geometry.evaluation.reporting import realized_crop_category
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
    select(first(lambda r, m: not r["positive"] and (r["local_accepted"] or r.get("global", {}).get("accepted", False))), "false acceptance")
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
    """Use the same observed crop classification as grouped reporting."""
    return realized_crop_category(metadata)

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
    for side in ("left", "right", "top", "bottom"):
        add(next((r for r in shuffled if (metadata[r["sample_id"]].get("preprocessing") or {}).get("anchor_side") == side), None), f"{side} anchor")
    add(next((r for r in shuffled if (metadata[r["sample_id"]].get("known_pixel_fraction") is not None
                                    and metadata[r["sample_id"]]["known_pixel_fraction"] < 1)), None), "padding")
    if len(shuffled) < random_examples:
        unavailable.append(f"{random_examples - len(shuffled)} random samples")
    return chosen, unavailable


def bounded_representatives(selected, limit):
    """Prioritize crop diversity before filling remaining representative slots."""
    if type(limit) is not int or limit < 0:
        raise ValueError("representative limit must be a nonnegative integer")
    chosen = {}
    for category in ("complete", "interior", "side", "corner", "negative", "hard_negative"):
        # Side or corner supplies a partial boundary example; a second can fill
        # a remaining slot after the other categories have been considered.
        if category == "corner" and any("side" in reasons for reasons in chosen.values()):
            continue
        entry = next(((name, reasons) for name, reasons in selected.items() if category in reasons), None)
        if entry is not None and (entry[0] in chosen or len(chosen) < limit):
            chosen[entry[0]] = entry[1]
    for name, reasons in selected.items():
        if len(chosen) >= limit:
            break
        chosen.setdefault(name, reasons)
    return chosen


def select_failure_examples(groups, categories, limit):
    """Apply per-category limits, preserving all reasons for duplicate samples."""
    if type(limit) is not int or limit < 0:
        raise ValueError("failure limit must be a nonnegative integer")
    if len(set(categories)) != len(categories) or any(category not in groups for category in categories):
        raise ValueError("failure categories must be distinct known categories")
    chosen = {}
    for category in categories:
        for record in groups[category][:limit]:
            chosen.setdefault(record["sample_id"], []).append(category)
    return chosen


def failure_selection(records, metadata, category):
    """Select known failures; None correctness is never treated as False."""
    predicates = {
        "lattice_rejected": lambda r: r["positive"] and r.get("local_correct") is True and not r["local_accepted"],
        "geometry_rejected": lambda r: r["positive"] and r.get("local_geometry_correct") is True and not r["local_accepted"],
        "complete_rejected": lambda r: r["positive"] and r.get("complete") and r.get("global", {}).get("correct") is True and not r["global"]["accepted"],
        "lattice_missing": lambda r: r["positive"] and "local_correct" in r and r["local_correct"] is None,
        "geometry_missing": lambda r: r["positive"] and "local_geometry_correct" in r and r["local_geometry_correct"] is None,
        "complete_missing": lambda r: r["positive"] and r.get("complete") and "correct" in r.get("global", {}) and r["global"]["correct"] is None,
        "lattice_incorrect_rejected": lambda r: r["positive"] and r.get("local_correct") is False and not r["local_accepted"],
        "geometry_incorrect_rejected": lambda r: r["positive"] and r.get("local_geometry_correct") is False and not r["local_accepted"],
        "complete_incorrect_rejected": lambda r: r["positive"] and r.get("complete") and r.get("global", {}).get("correct") is False and not r["global"]["accepted"],
        "lattice_incorrect": lambda r: r["positive"] and r["local_accepted"] and r.get("local_correct") is False,
        "geometry_incorrect": lambda r: r["positive"] and r["local_accepted"] and r.get("local_geometry_correct") is False,
        "complete_incorrect": lambda r: r["positive"] and r.get("complete") and r.get("global", {}).get("accepted", False) and r["global"].get("correct") is False,
        "negative": lambda r: not r["positive"] and r.get("category") == "negative" and (r["local_accepted"] or r.get("global", {}).get("accepted", False)),
        "hard_negative": lambda r: not r["positive"] and r.get("category") == "hard_negative" and (r["local_accepted"] or r.get("global", {}).get("accepted", False)),
        "partial": lambda r: r["positive"] and not r.get("complete") and r.get("global", {}).get("accepted", False),
    }
    predicates.update({
        "boundary_missing": lambda r: any(s["eligible"] and s["position"] is None for s in r.get("local_boundaries", {}).values()),
        "boundary_incorrect": lambda r: any(s["eligible"] and s["integer_error"] not in (None, 0) for s in r.get("local_boundaries", {}).values()),
        "boundary_unsnapped": lambda r: any(s["eligible"] and s["position"] is not None and s["integer_error"] is None for s in r.get("local_boundaries", {}).values()),
        "boundary_false_detection": lambda r: any(not s["eligible"] and s["position"] is not None for s in r.get("local_boundaries", {}).values()),
    })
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
    def __init__(self, run, records, metadata, split, device, *, visualize=True, detailed=False):
        self.run = run
        self.records = {r["sample_id"]: r for r in records}
        self.metadata = metadata
        self.split = split
        self.device_requested = device
        self.visualize = visualize
        self.detailed = detailed
        self.dataset = None
        self.model = None
        self.figures = {}

    def _prepare(self):
        if self.model is None:
            import torch
            self.dataset = PhaseDataset(self.run.dataset_root, self.split, require_nonempty=True)
            self.indices = {name: i for i, name in enumerate(self.dataset.names)}
            self.device = select_device(self.device_requested)
            model = getattr(self.run, "model", None)
            if model is None:
                state = torch.load(self.run.checkpoint_path, map_location="cpu", weights_only=False)
                model = load_checkpoint_model(state)
            self.model = model.to(self.device).eval()

    def show(self, selected, limit=None):
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("gallery limit must be a nonnegative integer or None")
        entries = list(selected.items()) if isinstance(selected, dict) else [(r["sample_id"], []) for r in selected]
        print(f"Qualifying samples: {len(entries)}; showing {min(len(entries), limit) if limit is not None else len(entries)}")
        for sample_id, reasons in entries[:limit]:
            record = self.records[sample_id]
            item = self.metadata[sample_id]
            selection = f"; selection: {', '.join(reasons)}" if reasons else ""
            print(f"{sample_id}{selection}; sampling objective: {item.get('objective') or 'unavailable'}; "
                  f"realized crop category: {crop_category(item) or 'unavailable'}")
            global_record = record.get("global")
            if global_record is None:
                print(f"Saved: local correct={record.get('local_correct')}, geometry correct={record.get('local_geometry_correct')}, "
                      f"local accepted={record.get('local_accepted')}")
                print("Saved physical sides:", {
                    side: {key: value[key] for key in ("eligible", "position", "expected_index", "predicted_index", "integer_error")}
                    for side, value in record.get("local_boundaries", {}).items()
                })
            else:
                print(f"Saved: local correct={record.get('local_correct')}, geometry correct={record.get('local_geometry_correct')}, "
                      f"local accepted={record.get('local_accepted')}; global correct={global_record.get('correct')}, "
                      f"global accepted={global_record.get('accepted')}")
                joint = global_record.get("joint_boundary")
                if joint is not None:
                    candidate = joint.get("candidate") or {}
                    print("Saved strategy: joint_boundary; candidate dimensions:",
                          (candidate.get("rows"), candidate.get("columns")),
                          "; Saved accepted dimensions:", joint.get("accepted_dimensions"),
                          "; score:", candidate.get("score"), "; ambiguity margin:", joint.get("score_margin"))
                    print("Saved physical sides:", {
                        side: {"confirmed": value.get("confirmed"), "state": value.get("state"),
                               "position": value.get("physical_position")}
                        for side, value in (joint.get("sides") or {}).items()
                    }, "; physical errors:", {
                        side: value.get("error_px")
                        for side, value in (global_record.get("physical_boundaries") or {}).items()
                    }, "; rejection reasons:", global_record.get("reasons"))
                    if self.detailed:
                        print("Saved reconstruction details:", joint)
                else:
                    print("Saved strategy:", global_record.get("strategy", "legacy or unavailable"))
            errors = [f"{kind} {axis}={record[f'{kind}_error_{axis}']:.2f} px"
                      for kind in ("pitch", "alignment") for axis in ("x", "y")
                      if isinstance(record.get(f"{kind}_error_{axis}"), (int, float))]
            if errors:
                print("Saved errors: " + ", ".join(errors))
            if not self.visualize:
                continue
            from IPython.display import display
            print("Reconstructed prediction; saved decisions above remain authoritative.")
            if sample_id not in self.figures:
                self._prepare()
                self.figures[sample_id] = plot_sample(
                    self.model, self.dataset.load_sample(self.indices[sample_id]), device=self.device,
                    **({"compact": True} if record.get("local_policy") else {}),
                )
                if global_record is not None:
                    overlay_saved_global(self.figures[sample_id].axes[0], global_record)
                else:
                    if record.get("local_policy"):
                        overlay_saved_local_lattice(
                            self.figures[sample_id].axes[0], record.get("local_lattice"), item.get("known_box"),
                        )
                    overlay_saved_local_boundaries(self.figures[sample_id].axes[0], record.get("local_boundaries", {}))
                plt.close(self.figures[sample_id])
            display(self.figures[sample_id])
