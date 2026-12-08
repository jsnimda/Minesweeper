"""Presentation of saved geometry dataset metadata and generation statistics."""
from collections import Counter, defaultdict
import math

import matplotlib.pyplot as plt

from grid_geometry.notebook_display import show_table


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def bounded_values(values, tolerance=1e-9):
    """Clamp roundoff at fraction endpoints, retaining material outliers for display."""
    return [0.0 if -tolerance <= value < 0 else 1.0 if 1 < value <= 1 + tolerance else value
            for value in values if _number(value)]


def _histograms(series, bounded=False):
    fig, axes = plt.subplots(1, len(series), figsize=(5 * len(series), 3.5), squeeze=False)
    for axis, (title, values) in zip(axes[0], series):
        values = bounded_values(values) if bounded else [v for v in values if _number(v)]
        axis.set_title(f"{title} (n={len(values)})")
        if values:
            axis.hist(values, bins=15)
            axis.set_ylabel("Observations")
        else:
            axis.text(0.5, 0.5, "Unavailable", ha="center", transform=axis.transAxes)
    fig.tight_layout()
    plt.show()


def _bars(series):
    fig, axes = plt.subplots(1, len(series), figsize=(5 * len(series), 3.5), squeeze=False)
    for axis, (title, values) in zip(axes[0], series):
        counts = Counter(str(v) for v in values if v is not None)
        axis.set_title(f"{title} (n={sum(counts.values())})")
        if counts:
            axis.bar(list(counts), list(counts.values()))
            axis.tick_params(axis="x", rotation=35, labelsize=8)
        else:
            axis.text(0.5, 0.5, "Unavailable", ha="center", transform=axis.transAxes)
    fig.tight_layout()
    plt.show()


def _scatter(title, pairs, xlabel, ylabel):
    pairs = [(x, y) for x, y in pairs if _number(x) and _number(y)]
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.set(title=f"{title} (n={len(pairs)})", xlabel=xlabel, ylabel=ylabel)
    if pairs:
        axis.scatter(*zip(*pairs), alpha=0.4, s=12)
    else:
        axis.text(0.5, 0.5, "Unavailable", ha="center", transform=axis.transAxes)
    fig.tight_layout()
    plt.show()


def observation_composition(statistics, records):
    configured = statistics["configured"]
    attempts = statistics["attempts"]["overall"]
    show_table("Configured objective probabilities (per requested sample)", ("Objective", "Probability"),
               configured["objective_probabilities"].items())
    show_table("Selected objectives (one per sample)", ("Objective", "Selected", "Source attempts", "Retried samples"),
               [(name, values["selected"], values["source_attempts"], values["samples_requiring_retry"])
                for name, values in attempts["objectives"]["by"].get("objective_type", {}).items()])
    show_table("Configured source weights, conditional on objective", ("Objective", "Source weights"),
               configured["source_mode_weights_by_objective"].items())
    rows = attempts.get("conditional_source_mode_by_objective", [])
    show_table("Source attempts conditional on objective (available mode denominator)",
               ("Objective", "Source", "Attempts", "Accepted", "Available attempts", "Attempt fraction"),
               [(r["objective"], r["source_mode"], r["attempted"], r["accepted"],
                 r["available_mode_denominator"], r["fraction_of_available_modes"]) for r in rows])
    _bars([("Accepted objective", [r["objective"] for r in records]),
           ("Accepted source mode", [r["source"]["scene_mode"] for r in records])])
    joint = statistics["accepted"]["overall"]["joint"].get("source_mode_by_objective", [])
    show_table("Accepted source modes, conditional on objective", ("Objective", "Source", "Count", "Denominator", "Fraction"),
               [(r["group"][0], r["group"][1], r["count"], r["conditional_denominator"], r["conditional_fraction"]) for r in joint])


def board_geometry(records):
    positive = [r for r in records if r.get("board_id")]
    native = [r["source"]["native_board"] for r in positive]
    _histograms([("Rows", [n.get("rows") for n in native]), ("Columns", [n.get("columns") for n in native]),
                 ("Aspect ratio (columns / rows)", [n["columns"] / n["rows"] for n in native if n.get("rows") and n.get("columns")])])
    _histograms([("Native cell size", [n.get("resolved_cell_size") for n in native]),
                 ("Native pitch X", [r["source"]["native_geometry"].get("pitch_x") for r in positive]),
                 ("Native pitch Y", [r["source"]["native_geometry"].get("pitch_y") for r in positive])])
    _scatter("Native scene resolution", [tuple(r["source"]["native_size"]) for r in records], "Width", "Height")
    _bars([(key.title(), [n.get(key) for n in native]) for key in ("style", "theme", "status")])


def pitch_resampling(statistics, records):
    show_table("Configured desired pitch (negative observations use reference pitch)", ("Field", "Value"),
               statistics["configured"]["desired_or_reference_pitch_distribution"])
    positive = [r for r in records if r.get("board_id")]
    _scatter("Desired versus realized pitch", [(r["observation_intent"].get("desired_pitch"), r.get("effective_pitch_x")) for r in positive], "Desired pitch", "Effective pitch X")
    _scatter("Native cell size versus effective pitch", [(r["source"]["native_board"].get("resolved_cell_size"), r.get("effective_pitch_x")) for r in positive], "Native cell size", "Effective pitch X")
    _histograms([("Resize factor X", [r["preprocessing"]["actual_scale"][0] for r in records]),
                 ("Crop width", [r["preprocessing"]["source_crop"][2] - r["preprocessing"]["source_crop"][0] for r in records]),
                 ("Crop height", [r["preprocessing"]["source_crop"][3] - r["preprocessing"]["source_crop"][1] for r in records])])
    _bars([("Interpolation", [r["preprocessing"].get("interpolation") for r in records])])


def boundary_evidence(metadata, statistics, records):
    positive = [r for r in records if r.get("board_id")]
    anchored = [r for r in positive if r["preprocessing"].get("anchor_side")]
    show_table("Configured observation limits", ("Field", "Value"),
               [(k, v) for k, v in metadata["sampling"]["observation"].items() if "boundary" in k or "period" in k or "interior" in k])
    _bars([("Anchor side", [r["preprocessing"].get("anchor_side") for r in positive]),
           ("Visible boundary count", [sum(r["preprocessing"]["visible_sides"].values()) for r in positive])])
    _histograms([("Anchor position", [r["preprocessing"].get("anchor_position") for r in anchored]),
                 ("Known exterior periods", [r["preprocessing"].get("anchor_exterior_periods") for r in anchored]),
                 ("Visible periods X", [r["preprocessing"]["visible_periods"][0] for r in positive]),
                 ("Visible periods Y", [r["preprocessing"]["visible_periods"][1] for r in positive])])
    _histograms([("Free-axis grid fraction", [r["preprocessing"]["visible_periods"][1 if r["preprocessing"]["anchor_side"] in ("left", "right") else 0] * r["effective_pitch_y" if r["preprocessing"]["anchor_side"] in ("left", "right") else "effective_pitch_x"] / r["final_size"][1 if r["preprocessing"]["anchor_side"] in ("left", "right") else 0] for r in anchored])], bounded=True)
    joint = statistics["accepted"]["overall"]["joint"].get("boundary_count_by_objective", [])
    show_table("Realized boundary counts by objective", ("Objective", "Count", "Observations", "Objective total", "Fraction"),
               [(r["group"][0], r["group"][1], r["count"], r["conditional_denominator"], r["conditional_fraction"]) for r in joint])


def coverage(records):
    _histograms([("Known pixels", [r.get("known_pixel_fraction") for r in records]),
                 ("Grid occupancy", [r.get("grid_occupancy_fraction") for r in records]),
                 ("Retained board coverage", [r["preprocessing"].get("board_coverage_fraction") for r in records if r.get("board_id")])], bounded=True)
    groups = defaultdict(list)
    for r in records:
        groups[(r["objective"], r["source"]["scene_mode"])].append(r)
    rows = []
    for (objective, mode), group in sorted(groups.items()):
        for label, values in (
            ("Known pixels", [r.get("known_pixel_fraction") for r in group]),
            ("Grid occupancy", [r.get("grid_occupancy_fraction") for r in group]),
            ("Retained board coverage", [r["preprocessing"].get("board_coverage_fraction") for r in group if r.get("board_id")]),
        ):
            available = [value for value in values if _number(value)]
            rows.append((objective, mode, label, len(available), sum(available) / len(available) if available else None))
    show_table("Coverage by objective and source", ("Objective", "Source", "Measure", "Available", "Mean"), rows)



def negative_observations(records):
    negative = [r for r in records if r["objective"] in ("negative", "hard_negative")]
    _bars([("Negative objective", [r["objective"] for r in negative]),
           ("Hard-negative designated application", [(r["source"].get("designated_application") or {}).get("type") for r in negative if r["objective"] == "hard_negative"])])
    _histograms([("Reference pitch (scale parameter)", [r["observation_intent"].get("reference_pitch") for r in negative]),
                 ("Reference cell size (scale parameter)", [r["observation_intent"].get("reference_cell_size") for r in negative])])


def performance_summary(metadata, statistics):
    p = statistics["performance"]
    show_table("Saved generation performance", ("Measure", "Value"),
               [("Workers", metadata.get("workers")), ("Accepted images", p.get("accepted_image_count")),
                ("Overall seconds", p.get("overall_generation_seconds")), ("Images per second", p.get("overall_images_per_second"))])


def processing_breakdown(statistics):
    show_table("Split wall time (phase and worker timings unavailable)", ("Split", "Images", "Seconds", "Images / second"),
               [(s, v.get("samples"), v.get("duration_seconds"), v.get("samples_per_second")) for s, v in statistics["splits"].items()])


def throughput_progress(statistics):
    print("Per-image completion timestamps are not recorded; split throughput is shown above.")


def processing_characteristics(records):
    print("Per-image processing durations and worker-time utilization are not recorded.")


def rejection_diagnostics(statistics):
    attempts = statistics["attempts"]["overall"]
    show_table("Attempt totals", ("Measure", "Value"), [(k, attempts.get(k)) for k in ("attempted", "accepted", "rejected", "acceptance_rate")] + [("Mean attempts per sample", attempts.get("attempts_per_sample", {}).get("mean"))])
    show_table("Rejection reasons (source attempts)", ("Reason", "Count"), attempts.get("rejection_reasons", {}).items())
