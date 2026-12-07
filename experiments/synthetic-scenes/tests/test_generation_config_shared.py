import pytest

from synthetic_scenes.generation_config import (
    default_image_budget, validate_counts_and_seed, validate_generation_png,
    validate_image_budget, validate_progress, validate_workers_and_attempts,
)


def test_valid_generation_settings_and_independent_budgets():
    validate_counts_and_seed(0, 1, 2, 42)
    validate_workers_and_attempts(1, 30)
    for encoder in ('pillow', 'fpng'):
        validate_generation_png(encoder, 1)
    validate_progress(True)
    first, second = default_image_budget(), default_image_budget()
    validate_image_budget(first)
    first['max_pixels'] = 1
    assert second['max_pixels'] == 12_000_000


@pytest.mark.parametrize('args', [(True, 0, 0, 0), (-1, 0, 0, 0), (0, 0, 0, 1.0)])
def test_invalid_counts(args):
    with pytest.raises(ValueError):
        validate_counts_and_seed(*args)


@pytest.mark.parametrize('args', [(0, 1), (1, False), (1, 1.0)])
def test_invalid_workers_and_attempts(args):
    with pytest.raises(ValueError):
        validate_workers_and_attempts(*args)


@pytest.mark.parametrize('encoder, compression', [('pillow', 10), ('fpng', -1), ('fpng', True), ('other', 1)])
def test_invalid_png(encoder, compression):
    with pytest.raises(ValueError):
        validate_generation_png(encoder, compression)


@pytest.mark.parametrize('budget', [None, {}, {'max_dimension': 1, 'max_pixels': True},
                                    {'max_dimension': 0, 'max_pixels': 1}])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        validate_image_budget(budget)


def test_invalid_progress():
    with pytest.raises(ValueError):
        validate_progress(1)
