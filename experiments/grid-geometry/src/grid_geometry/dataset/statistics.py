"""Configured and accepted observation statistics for geometry generation."""
from collections import Counter, defaultdict
from copy import deepcopy

from synthetic_scenes.attempt_statistics import cell_bucket, fixed_bucket
from synthetic_scenes.dataset_statistics import legibility_categories, AppearanceStatistics, BINS, numeric_summary


def configured_distributions(metadata):
    """Describe configured distributions from the saved effective policies."""
    observation = metadata["sampling"]["observation"]
    positive = metadata["effective_positive_policy"]
    negative = metadata["effective_negative_policy"]
    negative_probability = observation["negative_probability"]
    boundary_probability = observation["boundary_probability"]
    negative_weights = observation["negative_objective_weights"]
    negative_total = sum(negative_weights.values())
    return {
        "denominator": "one selected observation objective per requested sample",
        "objective_probabilities": {
            "boundary": (1 - negative_probability) * boundary_probability,
            "interior": (1 - negative_probability) * (1 - boundary_probability),
            "negative": negative_probability * negative_weights.get("ordinary", 0) / negative_total,
            "hard_negative": negative_probability * negative_weights.get("hard", 0) / negative_total,
        },
        "source_mode_weights_by_objective": {
            "boundary": deepcopy(observation["source_mode_weights"]["boundary"]),
            "interior": deepcopy(observation["source_mode_weights"]["interior"]),
            "negative": deepcopy(observation["source_mode_weights"]["negative"]),
            "hard_negative": deepcopy(observation["source_mode_weights"]["negative"]),
        },
        "desired_or_reference_pitch_distribution": deepcopy(observation["pitch_distribution"]),
        "positive_board": {
            "board_size_weights": deepcopy(positive["board"]["board_size_weights"]),
            "min_board_dimension": positive["board"]["min_board_dimension"],
            "max_board_dimension_by_count": deepcopy(positive["board"]["max_board_dimension_by_count"]),
            "board_dimension_distribution": deepcopy(positive["board"]["board_dimension_distribution"]),
            "aspect_ratio_weights": deepcopy(positive["board"]["aspect_ratio_weights"]),
            "portrait_probability": positive["board"]["portrait_probability"],
            **{key: deepcopy(positive["board"][key]) for key in
               ("resolution", "min_native_size", "min_native_cell_size", "min_target_pitch", "resolution_caps",
                "native_cell_size_distribution", "target_pitch_distribution")
               if key in positive["board"]},
        },
        "interpolation_weights": {
            key: deepcopy(item["capture"][field])
            for name, item in (("positive", positive), ("negative", negative))
            for field, key in (("resampling_weights", name),
                               ("upsampling_weights", name + "_upsampling"),
                               ("downsampling_weights", name + "_downsampling"))
            if field in item["capture"]
        },
    }


def attempt_conditionals(counters):
    """Summarize observed attempt modes conditional on the fixed objective."""
    observations = counters.buckets.get("objective_source_mode", {})
    totals = Counter()
    for label, counts in observations.items():
        objective, _ = label.split("|", 1)
        totals[objective] += counts["attempted"]
    return [
        {
            "objective": label.split("|", 1)[0],
            "source_mode": label.split("|", 1)[1],
            "attempted": counts["attempted"],
            "accepted": counts["accepted"],
            "rejected": counts["rejected"],
            "available_mode_denominator": totals[label.split("|", 1)[0]],
            "total_objective_attempts": counters.buckets["objective_type"][label.split("|", 1)[0]]["attempted"],
            "fraction_of_available_modes": counts["attempted"] / totals[label.split("|", 1)[0]],
            "rejection_rate": counts["rejected"] / counts["attempted"],
        }
        for label, counts in sorted(observations.items())
    ]


class _Summary:
    def __init__(self):
        self.totals = Counter()
        self.categories = defaultdict(Counter)
        self.values = defaultdict(list)
        self.conditionals = defaultdict(lambda: defaultdict(list))
        self.joint = defaultdict(Counter)
        self.appearance = AppearanceStatistics()

    def _value(self, name, value):
        if value is not None:
            self.values[name].append(value)

    def add(self, record):
        self.totals["images"] += 1
        self.totals["positive_images" if record["board_id"] else "negative_images"] += 1
        source = record["source"]
        preprocessing = record["preprocessing"]
        intent = record["observation_intent"]
        objective = record["objective"]
        mode = source["scene_mode"]
        for key, value in (("objective", objective), ("source_mode", mode),
                           ("interpolation", preprocessing["interpolation"])):
            self.categories[key][str(value)] += 1
        self.joint["source_mode_by_objective"][objective, mode] += 1
        for name in ("native_size", "captured_size"):
            for axis, value in zip(("width", "height"), source[name]):
                self._value(f"{name}_{axis}", value)
        crop = preprocessing["source_crop"]
        self._value("crop_width", crop[2] - crop[0])
        self._value("crop_height", crop[3] - crop[1])
        for axis, value in zip(("x", "y"), preprocessing["actual_scale"]):
            self._value(f"resize_factor_{axis}", value)
        known = record["known_pixel_fraction"]
        self._value("known_pixel_fraction", known)
        self.conditionals["known_fraction_by_objective"][objective].append(known)
        self.conditionals["known_fraction_by_objective_and_source_mode"][objective, mode].append(known)
        self.appearance.observe(source["sampling"], phase="sampling", outcome="accepted", unit="source")
        self.appearance.observe(source["capture"], phase="capture", outcome="accepted", unit="source")
        self._value("grid_occupancy_fraction", record["grid_occupancy_fraction"])
        if not record["board_id"]:
            self._value("negative_reference_pitch", intent["reference_pitch"])
            self._value("negative_reference_cell_size", intent["reference_cell_size"])
            self.categories["negative_reference_pitch_band"][str(tuple(intent["pitch_band"]))] += 1
            return
        self._value("desired_effective_pitch", intent["desired_pitch"])
        self.categories["desired_pitch_band"][str(tuple(intent["pitch_band"]))] += 1
        for name in ("grid_coverage_fraction", "phase_supervision_fraction", "effective_pitch_x", "effective_pitch_y"):
            self._value(name, record.get(name))
        native = source["native_board"]
        game = source["game"]
        requested = source["requested_game"]
        sampled_size = requested.get("appearance", {}).get("cell_size")
        self._value("sampled_native_cell_size", sampled_size)
        self._value("resolved_native_cell_size", native.get("resolved_cell_size"))
        self._value("rows", native.get("rows"))
        self._value("columns", native.get("columns"))
        for axis in ("x", "y"):
            self._value(f"native_pitch_{axis}", source["native_geometry"][f"pitch_{axis}"])
            effective = record[f"effective_pitch_{axis}"]
            if sampled_size is not None:
                self.joint[f"native_cell_size_by_effective_pitch_{axis}"][
                    cell_bucket(sampled_size), fixed_bucket(effective, BINS["pitch"])
                ] += 1
        for axis, value in zip(("x", "y"), preprocessing["visible_periods"]):
            self._value(f"visible_periods_{axis}", value)
        self._value("retained_board_coverage", preprocessing["board_coverage_fraction"])
        sides = preprocessing["visible_sides"]
        visible = tuple(side for side in ("left", "right", "top", "bottom") if sides[side])
        self.categories["visible_boundary_count"][str(len(visible))] += 1
        self.categories["visible_boundary_combination"]["+".join(visible) if visible else "none"] += 1
        self.joint["boundary_count_by_objective"][objective, str(len(visible))] += 1
        anchor = preprocessing["anchor_side"]
        if anchor is not None:
            self.categories["anchor_side"][anchor] += 1
            position = preprocessing["anchor_position"]
            self._value("anchor_position", position)
            self._value("anchor_exterior_periods", preprocessing["anchor_exterior_periods"])
            self.conditionals["anchor_position_by_side"][anchor].append(position)
            free_axis = 1 if anchor in ("left", "right") else 0
            pitch = record["effective_pitch_y" if free_axis else "effective_pitch_x"]
            free_fraction = preprocessing["visible_periods"][free_axis] * pitch / record["final_size"][free_axis]
            self._value("visible_free_axis_fraction", free_fraction)
        for key in ("style", "theme", "status"):
            if native.get(key) is not None:
                self.categories[key][str(native[key])] += 1
        self.appearance.observe(game.get("appearance"), phase="requested", outcome="accepted", unit="board")
        self.appearance.observe(native.get("style_parameters"), phase="resolved", outcome="accepted", unit="board")
        games = source["sampling"].get("games", [])
        if games:
            for key, value in legibility_categories(games[0], native.get("style_parameters")).items():
                self.categories[key][value] += 1
            self.appearance.observe(games[0], phase="sampling", outcome="accepted", unit="board")

    def result(self):
        def edges(name):
            if "fraction" in name or "coverage" in name or "position" in name:
                return BINS["fraction"]
            if "pitch" in name or "periods" in name:
                return BINS["pitch"]
            if "factor" in name:
                return BINS["scale"]
            return BINS["dimension"]

        totals = dict(self.totals)
        totals.setdefault("images", 0)
        conditionals = {}
        for name, groups in self.conditionals.items():
            conditionals[name] = [
                {
                    "group": list(key) if isinstance(key, tuple) else [key],
                    "summary": numeric_summary(values, BINS["fraction"]),
                }
                for key, values in sorted(groups.items())
            ]
        joint = {}
        for name, counts in self.joint.items():
            denominators = Counter()
            for (first, _), count in counts.items():
                denominators[first] += count
            joint[name] = [
                {
                    "group": list(key),
                    "count": count,
                    "conditional_denominator": denominators[key[0]],
                    "conditional_fraction": count / denominators[key[0]],
                }
                for key, count in sorted(counts.items())
            ]
        return {
            "totals": totals,
            "categories": {key: dict(value) for key, value in self.categories.items()},
            "numeric": {key: numeric_summary(value, edges(key)) for key, value in self.values.items()},
            "conditional_numeric": conditionals,
            "joint": joint,
            "appearance": self.appearance.result(),
        }


class AcceptedStatistics:
    def __init__(self):
        self.overall = _Summary()
        self.splits = {}

    def add(self, record):
        self.overall.add(record)
        self.splits.setdefault(record["split"], _Summary()).add(record)

    def result(self, splits):
        return {
            "conventions": {
                "unit": "one accepted observation",
                "numeric_count": "available observations for the named measurement",
                "joint_denominator": "accepted observations in the first grouping",
                "coverage": "grid occupancy is a fraction of the model canvas; retained board coverage is relative to physical board area",
                "visible_periods": "known visible board extent divided by effective pitch",
                "negative_reference": "reference pitch and cell size are scale parameters, not negative image geometry",
            },
            "requested_images": dict(splits),
            "overall": self.overall.result(),
            "splits": {split: self.splits.get(split, _Summary()).result() for split in splits},
        }
