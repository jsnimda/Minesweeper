"""Ordinary flag sampling without contrast searches."""

from random import Random

import pytest

from synthetic_scenes.minesweeper.color_palettes import DARK_COLORS, LIGHT_COLORS
from synthetic_scenes.minesweeper.color_sampling import foreground_colors, limit_foreground_luminance
from synthetic_scenes.minesweeper.flag_color_sampling import (
    FLAG_COLOR_MODE_WEIGHTS, OUTLINE_FLAG_COLOR_MODE_WEIGHTS,
    DARK_CONVENTIONAL_FLAG_PALETTES, LIGHT_CONVENTIONAL_FLAG_PALETTES,
    DARK_CONVENTIONAL_FLAG_INKS, LIGHT_CONVENTIONAL_FLAG_INKS,
    flagged_surface_color, sample_flag_colors,
)
from synthetic_scenes.minesweeper.palette import BoardPalette


class FixedRandom:
    def __init__(self, mode, index=0):
        self.mode, self.index = mode, index
        self.choice_calls = []
        self.sample_calls = []
        self.decisions = 0
    def choices(self, population, weights=None, *, k=1):
        assert dict(zip(population, weights)) in (FLAG_COLOR_MODE_WEIGHTS, OUTLINE_FLAG_COLOR_MODE_WEIGHTS)
        self.decisions += 1
        return [self.mode]
    def choice(self, population):
        self.choice_calls.append(population)
        return population[self.index]
    def sample(self, population, count):
        self.sample_calls.append((population, count))
        return [population[1], population[0]]
    def random(self):
        return 0.9


def test_mode_weights_and_conventional_inventories():
    assert FLAG_COLOR_MODE_WEIGHTS == {'conventional': .4, 'monochrome': .3, 'two_color': .3}
    assert OUTLINE_FLAG_COLOR_MODE_WEIGHTS == {'conventional': .5, 'custom': .5}
    for pairs in (DARK_CONVENTIONAL_FLAG_PALETTES, LIGHT_CONVENTIONAL_FLAG_PALETTES):
        assert len(pairs) == len(set(pairs)) == 7
    assert DARK_CONVENTIONAL_FLAG_INKS == tuple(dict.fromkeys(
        (*(ink for _, ink in DARK_CONVENTIONAL_FLAG_PALETTES), '#333333')
    ))
    assert LIGHT_CONVENTIONAL_FLAG_INKS == tuple(dict.fromkeys(ink for _, ink in LIGHT_CONVENTIONAL_FLAG_PALETTES))


@pytest.mark.parametrize('background,group,pairs', [('#ffffff', 'dark', DARK_CONVENTIONAL_FLAG_PALETTES),
                                                     ('#000000', 'light', LIGHT_CONVENTIONAL_FLAG_PALETTES)])
def test_conventional_selects_one_pair_and_limits_without_perturbation(background, group, pairs):
    for index, pair in enumerate(pairs):
        rng = FixedRandom('conventional', index)
        roles = sample_flag_colors(background, rng)
        assert roles == dict(zip(('flag_fill', 'flag_ink'),
                                 (limit_foreground_luminance(color, group) for color in pair)))
        assert rng.choice_calls == [pairs] and not rng.sample_calls and rng.decisions == 1


@pytest.mark.parametrize('mode', ['conventional', 'two_color'])
def test_filled_pair_uses_shared_perturbation_and_order(monkeypatch, mode):
    from synthetic_scenes.minesweeper import flag_color_sampling as sampling
    calls = []
    def perturb(pair, rng):
        calls.append(tuple(pair))
        return '#ffffff', '#ff0000'
    monkeypatch.setattr(sampling, 'perturb_palette', perturb)
    rng = FixedRandom(mode)
    roles = sample_flag_colors('#ffffff', rng)
    assert roles == {'flag_fill': limit_foreground_luminance('#ffffff', 'dark'),
                     'flag_ink': limit_foreground_luminance('#ff0000', 'dark')}
    assert len(calls) == 1
    if mode == 'two_color':
        assert rng.sample_calls == [(DARK_COLORS, 2)]
        assert calls[0] == (DARK_COLORS[1], DARK_COLORS[0])
    else:
        assert calls[0] == DARK_CONVENTIONAL_FLAG_PALETTES[0]


def test_monochrome_one_color_one_perturbation_and_limit(monkeypatch):
    from synthetic_scenes.minesweeper import flag_color_sampling as sampling
    calls = []
    monkeypatch.setattr(sampling, 'perturb_color', lambda color, rng: calls.append(color) or '#ffffff')
    rng = FixedRandom('monochrome')
    roles = sample_flag_colors('#ffffff', rng)
    assert roles['flag_fill'] == roles['flag_ink'] == limit_foreground_luminance('#ffffff', 'dark')
    assert calls == [DARK_COLORS[0]] and rng.choice_calls == [DARK_COLORS]


@pytest.mark.parametrize('background,mode,inventory,group', [
    ('#ffffff', 'conventional', DARK_CONVENTIONAL_FLAG_INKS, 'dark'),
    ('#000000', 'conventional', LIGHT_CONVENTIONAL_FLAG_INKS, 'light'),
    ('#ffffff', 'custom', DARK_COLORS, 'dark'),
    ('#000000', 'custom', LIGHT_COLORS, 'light'),
])
def test_outline_consumes_only_one_ink(background, mode, inventory, group):
    rng = FixedRandom(mode)
    roles = sample_flag_colors(background, rng, design='outline')
    assert roles == {'flag_ink': limit_foreground_luminance(inventory[0], group)}
    assert rng.choice_calls == [inventory] and not rng.sample_calls and rng.decisions == 1
    palette = BoardPalette(covered=background, revealed='#eeeeee', flag_fill='#123456', mine_body='#654321')
    updated = palette.model_copy(update=roles)
    assert updated.flag_fill == '#123456' and updated.mine_body == '#654321'


def test_foreground_threshold_and_primary_resolution(monkeypatch):
    from synthetic_scenes.minesweeper import color_sampling
    assert flagged_surface_color('classic', '#123456') == '#123456'
    assert flagged_surface_color('microsoft', '#123456', resolved_palette={'flag_center': '#abcdef'}) == '#abcdef'
    for value, inventory in ((.249999, LIGHT_COLORS), (.25, DARK_COLORS), (.250001, DARK_COLORS)):
        monkeypatch.setattr(color_sampling, 'relative_luminance', lambda color: value)
        assert foreground_colors(flagged_surface_color('microsoft', '#000000', resolved_palette={'flag_center': '#abcdef'})) is inventory


def test_microsoft_resolved_flag_surface_including_tint():
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.color_sampling import derive_microsoft_colors
    from synthetic_scenes.minesweeper.styles.microsoft import FLAG_DEFAULT, resolve_palette
    primary = BoardPalette(covered='#303030', revealed='#eeeeee')
    assert flagged_surface_color('microsoft', primary.covered) == FLAG_DEFAULT[0]
    for tint in (0.0, 0.6):
        palette = derive_microsoft_colors(primary, 1.0, 0.3, 0.3, 0.5, tint)
        resolved = resolve_palette(palette)
        result = flagged_surface_color('microsoft', palette.covered, resolved_palette=resolved)
        assert result == palette.flag_surface == resolved['flag_center']
        assert (result == primary.covered) == (tint == 0.0)


def test_seeded_sampling():
    for design in ('classic', 'outline'):
        for background in ('#000000', '#ffffff'):
            first, second = Random(31), Random(31)
            assert [sample_flag_colors(background, first, design=design) for _ in range(20)] == [
                sample_flag_colors(background, second, design=design) for _ in range(20)
            ]


def test_ordinary_sampling_never_calls_legacy_solvers(monkeypatch):
    from synthetic_scenes.minesweeper import flag_color_sampling as sampling
    def fail(*args, **kwargs):
        raise AssertionError('ordinary sampling must not call a compatibility solver')
    monkeypatch.setattr(sampling, 'adapt_flag_colors', fail)
    monkeypatch.setattr(sampling, 'sample_generated_flag_colors', fail)
    for mode in ('conventional', 'monochrome', 'two_color'):
        sample_flag_colors('#eeeeee', FixedRandom(mode))
    for mode in ('conventional', 'custom'):
        sample_flag_colors('#eeeeee', FixedRandom(mode), design='outline')


def test_two_color_does_not_retry_when_final_colors_coincide(monkeypatch):
    from synthetic_scenes.minesweeper import flag_color_sampling as sampling
    monkeypatch.setattr(sampling, 'perturb_palette', lambda pair, rng: ('#ffffff', '#ffffff'))
    rng = FixedRandom('two_color')
    roles = sample_flag_colors('#eeeeee', rng)
    assert roles['flag_fill'] == roles['flag_ink']
    assert rng.sample_calls == [(DARK_COLORS, 2)] and rng.decisions == 1


def test_outline_one_perturbation_followed_by_limit(monkeypatch):
    from synthetic_scenes.minesweeper import flag_color_sampling as sampling
    calls = []
    monkeypatch.setattr(sampling, 'perturb_color', lambda color, rng: calls.append((color, rng)) or '#000000')
    rng = FixedRandom('custom')
    result = sample_flag_colors('#000000', rng, design='outline')
    assert result == {'flag_ink': limit_foreground_luminance('#000000', 'light')}
    assert calls == [(LIGHT_COLORS[0], rng)] and rng.decisions == 1 and not rng.sample_calls
