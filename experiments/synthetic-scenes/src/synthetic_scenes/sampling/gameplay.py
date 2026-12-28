"""Sample ordinary gameplay parameters for generate_game."""
from synthetic_scenes.sampling.policies.gameplay import GameplayPolicy
from synthetic_scenes.sampling.utils import choose


def sample_gameplay(rng, *, policy: GameplayPolicy):
    """Sample progress for a logical game with a minefield and counters."""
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
    return {"category": category, "status": status, "progress": progress, "elapsed_seconds": elapsed,
            "generation_mode": "normal", "gameplay_options": policy.options()}
