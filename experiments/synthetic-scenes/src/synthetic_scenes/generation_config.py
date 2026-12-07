"""Common dataset generation defaults and focused validation."""
from .png_encoding import validate_png_options

DEFAULT_SEED = 42
DEFAULT_WORKERS = 1
DEFAULT_PNG_COMPRESSION = 1
DEFAULT_PNG_ENCODER = 'pillow'
DEFAULT_PROGRESS = True


def default_image_budget():
    """Return an independent standalone image budget."""
    return {'max_dimension': 4096, 'max_pixels': 12_000_000}


def validate_counts_and_seed(train, val, test, seed):
    if any(type(value) is not int or value < 0 for value in (train, val, test, seed)):
        raise ValueError('counts and seed must be nonnegative integers')


def validate_workers_and_attempts(workers, max_attempts):
    if any(type(value) is not int or value < 1 for value in (workers, max_attempts)):
        raise ValueError('workers and max_attempts must be positive integers')


def validate_generation_png(encoder, compression):
    # Compression is recorded even when fpng does not consume it.
    validate_png_options(encoder, compression if encoder == 'pillow' else None)
    validate_png_options('pillow', compression)


def validate_progress(progress):
    if type(progress) is not bool:
        raise ValueError('progress must be a boolean')


def validate_image_budget(budget):
    if (not isinstance(budget, dict) or set(budget) != {'max_dimension', 'max_pixels'}
            or any(type(value) is not int or value < 1 for value in budget.values())):
        raise ValueError('Invalid standalone image budget')
