"""Sample ordinary gameplay parameters for generate_game."""
from synthetic_scenes.sampling.policies.gameplay import GameplayPolicy
from synthetic_scenes.sampling.utils import choose


def sample_gameplay(rng, *, policy: GameplayPolicy):
    category = choose(rng, policy.progress_category_weights)
    if category == "hidden":
        status, progress, elapsed = "new", 0.0, 0
    else:
        status = choose(rng, policy.finished_status_weights) if category == "finished" else "active"
        if status == "won":
            progress = 1.0
        elif status == "lost":
            progress = rng.uniform(*policy.lost_progress_range)
        else:
            progress = rng.uniform(*policy.progress_ranges[category])
        elapsed = rng.randint(*policy.elapsed_seconds_range)
    result = {"category": category, "status": status, "progress": progress, "elapsed_seconds": elapsed,
              "generation_mode": policy.generation_mode}
    if policy.generation_mode == "normal" and status in ("active", "lost"):
        if rng.random() < policy.question_mark_probability:
            result["question_mark_limit"] = rng.randint(*policy.question_mark_count_range)
    return result
