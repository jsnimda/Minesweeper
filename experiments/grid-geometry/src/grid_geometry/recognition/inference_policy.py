"""Initial observation policies shared by recognition, evaluation and the UI."""

FULL_TILES = "full_tiles"
SPARSE_TILES = "sparse_tiles"
INFERENCE_POLICIES = {
    FULL_TILES: "Full tiles",
    SPARSE_TILES: "Sparse tiles (5-point)",
}


def supported_inference_policy(value):
    return isinstance(value, str) and value in INFERENCE_POLICIES


def validate_inference_policy(value):
    if not supported_inference_policy(value):
        raise ValueError(f"invalid geometry inference policy: {value!r}")
