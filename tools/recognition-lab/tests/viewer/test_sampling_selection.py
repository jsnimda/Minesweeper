import pytest

from recognition_lab.viewer.sampling import SamplingConfig, select_sampling


def test_defaults_and_boundaries():
    config = SamplingConfig()
    assert select_sampling(config, .999999, 1) == 'mipmap'
    assert select_sampling(config, 1, 1) == 'nearest'
    assert select_sampling(config, 1.000001, 1) == 'bilinear'
    assert select_sampling(config, 2, 1) == 'bilinear'
    assert select_sampling(config, 3, 1) == 'bilinear'
    assert select_sampling(config, 3.999, 1) == 'bilinear'
    assert select_sampling(config, 4, 1) == 'nearest'
    assert select_sampling(config, 4.001, 1) == 'nearest'


@pytest.mark.parametrize('mode', ['nearest', 'bilinear', 'mipmap'])
def test_downsampling(mode):
    assert select_sampling(SamplingConfig(downsampling=mode), .5, 1) == mode


@pytest.mark.parametrize('mode', ['nearest', 'bilinear'])
def test_explicit_upsampling(mode):
    config = SamplingConfig(upsampling=mode)
    assert select_sampling(config, 2, 1) == mode
    assert select_sampling(config, 1, 1) == 'nearest'


def test_adaptive_threshold_and_alternative_filters():
    config = SamplingConfig(moderate_filter='nearest', high_filter='bilinear',
                            transition_percent=350.25)
    for magnification in (2.999, 3, 3.001, 3.5024):
        assert select_sampling(config, magnification, 1) == 'nearest'
    for magnification in (3.5025, 3.5026, 4, 4.001):
        assert select_sampling(config, magnification, 1) == 'bilinear'


def test_device_pixel_ratio():
    config = SamplingConfig()
    assert select_sampling(config, .75, 1) == 'mipmap'
    assert select_sampling(config, .5, 2) == 'nearest'
    for zoom in (.999, 1, 1.001):
        assert select_sampling(config, zoom, 2) == 'bilinear'
    assert select_sampling(config, 2, 2) == 'nearest'


@pytest.mark.parametrize('kwargs', [
    {'downsampling': 'smooth'}, {'upsampling': 'antialiased_nearest'}, {'upsampling': 'mipmap'},
    {'moderate_filter': 'adaptive'}, {'high_filter': 'mipmap'},
    {'transition_percent': 100}, {'transition_percent': 100000.01},
    {'transition_percent': 100.001}, {'transition_percent': float('nan')},
    {'transition_percent': float('inf')}, {'transition_percent': True},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        SamplingConfig(**kwargs)


@pytest.mark.parametrize('zoom,dpr', [(0, 1), (1, 0), (-1, 1), (1, float('inf'))])
def test_invalid_physical_scale(zoom, dpr):
    with pytest.raises(ValueError):
        select_sampling(SamplingConfig(), zoom, dpr)
