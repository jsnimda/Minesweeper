from collections import Counter
import json
from random import Random

import numpy as np
from PIL import Image
import pytest

from numeric_recognition.dataset.crops import (extract_crop, input_size, minimum_ctc_width,
                                                preprocess_image)
from numeric_recognition.dataset.generation_config import (
    COMPONENTS, PRESETS, SPLITS, STYLES, GenerationConfig, preset, sample_assignments,
)
from numeric_recognition.dataset.loader import NumericDataset, validate_record
from numeric_recognition.dataset.values import controlled_game, expected_text, repeated_values, sample_controlled_value
from synthetic_scenes.source_rejection import SourceRejected


@pytest.mark.parametrize('name,counts', PRESETS.items())
def test_presets(name, counts):
    config = preset(name)
    assert tuple(getattr(config, split) for split in SPLITS) == counts
    assert config.controlled_probability == .6
    assert config.sampling.game_ui.numeric_mixed_probability == .85
    assert config.sampling.capture.blur_weights == {0.0: 100}
    assert config.sampling.capture.brightness_range == (1.0, 1.0)
    assert config.sampling.capture.contrast_range == (1.0, 1.0)
    assert config.sampling.capture.resize_probability == .5
    assert config.sampling.capture.jpeg_quality_weights == {None: 70, 85: 10, 95: 20}
    assert GenerationConfig.from_dict(json.loads(json.dumps(config.to_dict()))).to_dict() == config.to_dict()


@pytest.mark.parametrize('count', [0, 1, 11, 12, 13, 120, 240, 30000])
def test_balanced_assignments(count):
    assigned = sample_assignments(42, 'train', count)
    assert len(assigned) == count
    assert assigned == sample_assignments(42, 'train', count)
    counts = Counter(assigned)
    values = [counts[s, c] for s in STYLES for c in COMPONENTS]
    assert max(values)-min(values) <= 1


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('component', COMPONENTS)
def test_repeated_value_groups_and_sampler(style, component):
    groups = repeated_values(style, component)
    assert len(groups) == 10
    for digit, values in enumerate(groups):
        assert values
        assert all(str(digit)*2 in expected_text(style, component, value) for value in values)
    rng = Random(12)
    for _ in range(200):
        value, mode = sample_controlled_value(rng, style, component)
        text = expected_text(style, component, value)
        if mode == 'repeated':
            assert any(a == b for a, b in zip(text, text[1:]))


@pytest.mark.parametrize('style,counter,timer', [
    ('classic', '-05', '1250'), ('windows7', '-5', '999'), ('microsoft', '-5', '20:50'),
    ('google', '-5', '999'), ('flat', '-5', '1250'), ('rounded', '-5', '20:50'),
])
def test_formatting(style, counter, timer):
    assert expected_text(style, 'mine_counter', -5) == counter
    assert expected_text(style, 'timer', 1250) == timer


@pytest.mark.parametrize('value', [-999, -125, -5, 0, 7, 99, 1000, 2500])
def test_controlled_counter(value):
    rng = Random(42)
    content = dict(rows=9, columns=9, mine_count=10, elapsed_seconds=0, status='new', progress=0., seed=42)
    game, settings = controlled_game(content, 'mine_counter', value, rng)
    assert int((game['board'] == -1).sum()-game['flags'].sum()) == value
    assert not np.any(game['flags'] & game['revealed'])
    assert settings['mine_count'] == int((game['board'] == -1).sum())
    assert game['status'] == 'active'


@pytest.mark.parametrize('value', [0, 1, 59, 60, 1000, 35999])
def test_controlled_timer(value):
    content = dict(rows=9, columns=9, mine_count=10, elapsed_seconds=0, status='new', progress=0., seed=42)
    game, _ = controlled_game(content, 'timer', value, Random(42))
    assert game['elapsed_seconds'] == value
    assert (game['status'] == 'new') == (value == 0)


def fixture_display(text='111', value=111, x=10, y=10):
    return {'text': text, 'value': value, 'box': (x,y,x+30,y+12), 'characters': [
        {'character': ch, 'index': i, 'slot_box': (x+i*8,y,x+i*8+8,y+12),
         'ink_box': (x+i*8+2,y+2,x+i*8+6,y+10)} for i,ch in enumerate(text)]}


def fixture_scene():
    return Image.new('RGB', (100,60)), {'numeric_displays': {'mine_counter': fixture_display(),
        'timer': fixture_display(x=60)}, 'boxes': {'grid': (0,30,100,60)}}


def test_exact_crop_and_record():
    image, meta = fixture_scene()
    crop, display, bounds = extract_crop(image, meta, 'mine_counter', Random(42), 'exact', min_ink_height=3, min_ink_width=1)
    assert crop.size == (30,12) and bounds == (10,10,40,22)
    assert display['characters'][0]['ink_box'] == (2,2,6,10)
    record = {'id':'000000', 'image':'images/000000.png','split':'train','style':'classic',
              'component':'mine_counter','size':crop.size, **display,
              'source':{'crop':bounds,'captured_size':image.size},'attempts':1,'rejections':{}}
    validate_record(record, 'train', 0)
    for field, invalid in [('text','11'),('image','../a.png'),('size',(31,12))]:
        bad = {**record, field:invalid}
        with pytest.raises(ValueError):
            validate_record(bad, 'train', 0)


@pytest.mark.parametrize('problem,reason', [('clipped','clipped_ink'),('small','small_ink'),('empty','empty_ink'),('neighbor','foreign_content'),('grid','foreign_content')])
def test_crop_rejections(problem, reason):
    image, meta = fixture_scene()
    display = meta['numeric_displays']['mine_counter']
    if problem == 'clipped':
        display['characters'][0]['ink_box'] = (8,12,16,20)
    elif problem == 'small':
        display['characters'][0]['ink_box'] = (12,12,16,13)
    elif problem == 'empty':
        display['characters'][0]['ink_box'] = None
    elif problem == 'neighbor':
        meta['numeric_displays']['timer']['characters'][0]['ink_box'] = (12,12,16,20)
    else:
        meta['boxes']['grid'] = (0,21,100,60)
    with pytest.raises(SourceRejected) as exc:
        extract_crop(image, meta, 'mine_counter', Random(42), 'exact', min_ink_height=3, min_ink_width=1)
    assert exc.value.reason == reason


@pytest.mark.parametrize('size,expected', [((20,6),(27,8)),((25,8),(25,8)),((80,48),(80,48)),((100,72),(67,48))])
def test_input_sizes(size, expected):
    assert input_size(size) == expected
    assert preprocess_image(Image.new('RGB',size)).size == expected


@pytest.mark.parametrize('text,minimum', [('123',3),('111',5),('11:11',7),('0000',7)])
def test_ctc_width(text, minimum):
    assert minimum_ctc_width(text) == minimum


@pytest.mark.parametrize('gap', [0., 1., 2.])
def test_export_reader_roundtrip(tmp_path, monkeypatch, gap):
    from numeric_recognition.dataset import generator
    from synthetic_scenes.generation import sample_attempt_seed
    def fake(task, *, config, faces):
        style, component = task['style'],task['component']
        text = expected_text(style,component,7)
        display = fixture_display(text,7)
        image, meta = fixture_scene()
        meta['numeric_displays'][component] = display
        other = next(c for c in COMPONENTS if c != component)
        meta['numeric_displays'][other] = fixture_display(x=60)
        crop, display, bounds = extract_crop(image,meta,component,Random(42),'exact',min_ink_height=3,min_ink_width=1)
        identity = f"{task['index']:06d}"
        inks = [c['ink_box'] for c in display['characters']]
        gaps = [b[0] - a[2] for a, b in zip(inks, inks[1:])]
        return crop, {'id':identity,'image':f'images/{identity}.png','split':task['split'],
            'style':style,'component':component,'size':crop.size,**display,
            'source':{'crop':bounds,'captured_size':image.size, 'native_size':image.size,
                      **({'numeric_legibility': {'after': {'minimum_met': True, 'gaps': {
                          'native': gaps, 'captured': gaps, 'minimum': gap}}}} if gap else {}),
                      'attempt_seed':sample_attempt_seed(config.seed, task['split'], task['index'], 0, 'source')},
            'attempts':1,'rejections':{}}
    monkeypatch.setattr(generator, 'generate_sample', fake)
    root = tmp_path/'dataset'
    generator.generate_dataset(root,preset('smoke',train=12,val=2,test=0,progress=False,workers=1,render_mode='full_region', min_ink_gap=gap))
    assert not (root/'_INCOMPLETE').exists()
    data = NumericDataset(root,'train')
    assert len(data) == 12
    assert data[0][0].size == (30,12)
    assert len(NumericDataset(root,'test')) == 0
    from numeric_recognition import cli
    from numeric_recognition.dataset.validation import validate_dataset
    from hashlib import sha256
    def hashes():
        return {p: sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    before = hashes()
    datasets, sizes = validate_dataset(root, progress=False)
    assert len(datasets['train']) == 12 and sizes['test'] == 0
    monkeypatch.setattr(cli, 'DATASETS_DIR', tmp_path)
    assert cli.main(['validate', '--dataset-name', 'dataset', '--no-progress']) == 0
    assert hashes() == before
    extra = root / 'train' / 'images' / 'extra.png'
    extra.touch()
    with pytest.raises(ValueError, match='manifest disagree'):
        validate_dataset(root, progress=False)
    extra.unlink()
    with pytest.raises(FileExistsError):
        generator.generate_dataset(root,preset('smoke',train=0,val=0,test=0,progress=False,workers=1))
    (root/'_INCOMPLETE').touch()
    with pytest.raises(ValueError,match='incomplete'):
        NumericDataset(root,'train')


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('component', COMPONENTS)
@pytest.mark.parametrize('render_mode', ['numeric', 'full_region'])
def test_sample_retry_keeps_objective(monkeypatch, style, component, render_mode):
    """Exercise the real shared sampler and game generation with a fake raster backend."""
    import sys
    from types import ModuleType
    from numeric_recognition.dataset import generator
    from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
    faces = {name: (False, True) for categories in FONT_FAMILIES.values()
             for families in categories.values() for name in families}
    module = ModuleType('synthetic_scenes.minesweeper.renderer')
    def scene(game):
        remaining = generator._remaining(game)
        elapsed = generator.displayed_elapsed(style, game['elapsed_seconds'])
        displays = {}
        for name, value, x in [('mine_counter', remaining, 10), ('timer', elapsed, 130)]:
            text = expected_text(style, name, value)
            # Ample space for the fake glyphs and capture perturbations.
            display = fixture_display(text,value,x=x,y=15)
            display['box'] = (x,15,x+max(30,8*len(text)),27)
            displays[name] = display
        return {'numeric_displays':displays, 'boxes':{'grid':(0,50,240,100)}}
    def layout(game):
        return {'size':(240,100), **{name: value['box'] for name, value in scene(game)['numeric_displays'].items()}}
    def render(game, **appearance):
        from synthetic_scenes.coordinates import transform_board
        from synthetic_scenes.minesweeper.geometry import numeric_render_window
        meta = scene(game)
        image = Image.new('RGB',(240,100))
        if render_mode == 'numeric':
            assert appearance['numeric_component'] == component
            window = numeric_render_window(layout(game), component,
                resize_factor=appearance['capture_resize_factor'], blur=appearance['capture_blur'])
            meta = transform_board(meta, dx=-window[0], dy=-window[1])
            meta['render_window'] = window
            image = image.crop(window)
        else:
            assert 'numeric_component' not in appearance
        return image, meta
    module.glyph_diagnostics = lambda *args: {"minimum_met": True}
    module.render_game_region = render
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(generator, '_fit', lambda appearance, game, *a, **kw: layout(game))
    monkeypatch.setattr(generator, '_check_target_glyphs', lambda *a, **kw: None)
    monkeypatch.setattr(generator, '_correct_legibility', lambda appearance, game, component, text, layout, factor, config, **kw: (layout, {'multiplier': 1.}))
    extract = generator.extract_crop
    observations = []
    def reject_once(image, metadata, component, rng, mode, **kwargs):
        observations.append((metadata['numeric_displays'][component]['text'], mode))
        if len(observations) == 1:
            raise SourceRejected('Test retry', reason='test_retry')
        return extract(image,metadata,component,rng,mode,**kwargs)
    monkeypatch.setattr(generator, 'extract_crop', reject_once)
    config = preset('smoke', controlled_probability=1., progress=False, min_ink_height=3., min_ink_width=1.,
                    render_mode=render_mode)
    task = {'split':'train','index':0,'style':style,'component':component}
    crop, record = generator.generate_sample(task,config=config,faces=faces)
    assert record['attempts'] >= 2
    assert record['rejections']['test_retry'] == 1
    assert len(set(observations)) == 1
    validate_record(record, 'train', 0)
    assert crop.size == tuple(record['size'])
    assert record['source']['render_mode'] == render_mode
    if render_mode == 'numeric':
        assert record['source']['native_size'][0] < record['source']['region_size'][0]


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('render_mode', ['numeric', 'full_region'])
def test_actual_renderer_sample_when_assets_available(style, render_mode):
    pytest.importorskip('skia')
    from synthetic_scenes.assets.fonts.google import DESTINATION
    if not (DESTINATION / '.complete').is_file():
        pytest.skip('Prepare local font assets before rendering dataset samples')
    from numeric_recognition.dataset.generator import generate_sample
    config = preset('smoke', controlled_probability=1., progress=False, render_mode=render_mode)
    for component in COMPONENTS:
        task = {'split':'train','index':0,'style':style,'component':component}
        crop, record = generate_sample(task, config=config)
        validate_record(record,'train',0)
        assert crop.mode == 'RGB'
        assert record['source']['numeric_legibility']['after']['minimum_met']


def test_numeric_legibility_defaults_do_not_change_board_policy():
    config = preset('smoke')
    assert (config.min_ink_width,config.min_ink_height,config.min_ink_gap) == (3.,5.,2.)
    assert config.sampling.legibility.min_flag_size == (3, 5)


@pytest.mark.parametrize('scale,expected', [(1.,1.), (.5,2.04)])
def test_correction_keeps_grid_and_remeasures(monkeypatch,scale,expected):
    from numeric_recognition.dataset import generator
    from synthetic_scenes.minesweeper.numeric_legibility import assess_dimensions
    appearance = {'style':'classic','cell_size':16,'zoom':.5}
    layout = {'size':(100,100),'scale':1.}
    def layout_again(appearance, game):
        assert appearance['cell_size'] == 16 and appearance['zoom'] == .5
        return {'size':(100,100),'scale':appearance['numeric_scale']}
    def measure(style, layout, component, text, capture_scale, **kwargs):
        factor = layout['scale']
        kwargs.pop('min_gap')
        return assess_dimensions(text,[((3.*factor,5.*factor),None)],capture_scale,**kwargs)
    monkeypatch.setattr(generator,'_layout',layout_again)
    monkeypatch.setattr(generator,'measure_layout',measure)
    final, record = generator._correct_legibility(appearance,None,'mine_counter','8',layout,scale,preset('smoke', render_mode='full_region'))
    assert record['multiplier'] == pytest.approx(expected)
    assert record['after']['minimum_met']
    assert record['before']['minimum_met'] == (scale == 1.)
    assert final['scale'] == pytest.approx(expected)


def test_correction_rejects_unreachable_minimum(monkeypatch):
    from numeric_recognition.dataset import generator
    monkeypatch.setattr(generator,'_layout',lambda *a: {'size':(100,100)})
    monkeypatch.setattr(generator,'measure_layout',lambda *a,**kw: {'minimum_met':False,'required_multiplier':20.})
    with pytest.raises(SourceRejected) as exc:
        generator._correct_legibility({'style':'classic'},None,'mine_counter','8',{'size':(100,100)},1.,preset('smoke', render_mode='full_region'))
    assert exc.value.reason == 'small_ink'


@pytest.mark.parametrize('char,width,height,accepted',[('1',1.,5.,True),('8',2.,5.,False),('8',3.,5.,True),('-',2.,1.,True),(':',1.5,2.,False)])
def test_final_character_thresholds(char,width,height,accepted):
    from numeric_recognition.dataset.crops import validate_display
    display = fixture_display(char, 1)
    display['characters'][0]['ink_box'] = (12,12,12+width,12+height)
    if accepted:
        validate_display(display,(0,0,100,60),min_ink_height=5.,min_ink_width=3.)
    else:
        with pytest.raises(SourceRejected,match='Insufficient'):
            validate_display(display,(0,0,100,60),min_ink_height=5.,min_ink_width=3.)


def test_legacy_punctuation_thresholds_for_saved_datasets():
    from numeric_recognition.dataset.crops import validate_display
    display = fixture_display(':', 1)
    display['characters'][0]['ink_box'] = (12,12,13,13)
    validate_display(display,(0,0,100,60),min_ink_height=3.,min_ink_width=1.,legacy_thresholds=True)
    with pytest.raises(SourceRejected):
        validate_display(display,(0,0,100,60),min_ink_height=3.,min_ink_width=1.)


def test_numeric_render_window_and_historical_config():
    from synthetic_scenes.minesweeper.geometry import numeric_render_window
    from numeric_recognition.dataset.generator import _source_size
    layout = {'size': (1000, 800), 'mine_counter': (900, 10, 950, 30), 'timer': (10, 0, 30, 10)}
    cfg = preset('smoke')
    assert cfg.render_mode == 'numeric'
    legacy = cfg.to_dict()
    legacy.pop('render_mode')
    assert GenerationConfig.from_dict(legacy).render_mode == 'full_region'
    window = numeric_render_window(layout, 'mine_counter')
    assert window == (884, 0, 966, 40)
    assert _source_size(layout, 'mine_counter', 1., 0., cfg) == (82, 40)
    assert _source_size(layout, 'mine_counter', 1., 0., GenerationConfig.from_dict(legacy)) == (1000, 800)
    assert numeric_render_window(layout, 'timer')[1] == 0
    assert numeric_render_window(layout, 'mine_counter', resize_factor=.5, blur=.6)[0] < window[0]
    with pytest.raises(ValueError, match='render mode'):
        preset('smoke', render_mode='unknown')


@pytest.mark.parametrize('style', STYLES)
def test_numeric_window_renderer_when_assets_available(style, monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.assets.fonts.google import DESTINATION
    if not (DESTINATION / '.complete').is_file():
        pytest.skip('Prepare local font assets before rendering numeric windows')
    from synthetic_scenes.minesweeper.board import generate_game
    from synthetic_scenes.minesweeper import game_region
    from synthetic_scenes.coordinates import transform_numeric_displays
    game = generate_game(rows=16, columns=16, mine_count=40)
    options = dict(style=style, cell_size=24, region_padding_scale=1.2)
    full, full_meta = game_region.render_game_region(game, **options)
    def unexpected_grid(*a, **kw):
        raise AssertionError('Numeric mode must not rasterize the grid')
    monkeypatch.setattr(game_region, 'render_board', unexpected_grid)
    for component in COMPONENTS:
        image, meta = game_region.render_game_region(game, numeric_component=component, **options)
        x0, y0, x1, y1 = meta['render_window']
        assert image.size == (x1-x0, y1-y0)
        assert image.width * image.height < full.width * full.height
        expected = transform_numeric_displays(full_meta['numeric_displays'], dx=-x0, dy=-y0)
        assert meta['numeric_displays'] == expected
        # Compare the native control itself, not the intentionally omitted grid.
        box = tuple(map(int, expected[component]['box']))
        reference = full.crop((box[0]+x0, box[1]+y0, box[2]+x0, box[3]+y0))
        actual = image.crop(box)
        difference = np.abs(np.asarray(reference, dtype=np.int16) - np.asarray(actual, dtype=np.int16))
        # Rasterization can differ slightly at antialiased boundaries after translation.
        assert difference.mean() < 1.0


@pytest.mark.parametrize('invalid', [-1., float('nan'), float('inf'), True, '1'])
def test_invalid_min_ink_gap(invalid):
    with pytest.raises(ValueError, match='min_ink_gap'):
        preset('smoke', min_ink_gap=invalid)


@pytest.mark.parametrize('saved_gap', [None, 0., 1., 2.])
def test_saved_dataset_config_preserves_gap(saved_gap):
    data = preset('development').to_dict()
    if saved_gap is None:
        del data['min_ink_gap']
    else:
        data['min_ink_gap'] = saved_gap
    assert GenerationConfig.from_dict(data).min_ink_gap == (0. if saved_gap is None else saved_gap)


def test_captured_gap_rejects_touching_characters():
    from numeric_recognition.dataset.crops import validate_display
    display = fixture_display('111')
    display['characters'][1]['ink_box'] = (16, 12, 20, 20)
    validate_display(display, (0, 0, 100, 60))  # legacy remains readable
    with pytest.raises(SourceRejected) as exc:
        validate_display(display, (0, 0, 100, 60), min_ink_gap=1.)
    assert exc.value.reason == 'small_gap'


@pytest.mark.parametrize('gap', [1., 2.])
def test_gap_uses_rounded_capture_width(monkeypatch, gap):
    from numeric_recognition.dataset import generator
    appearance = {'style': 'google', 'numeric_min_ink_gap': 2. * gap}
    config = preset('smoke', render_mode='full_region', min_ink_gap=gap)
    # 5 * .5 rounds to 2, so the gap must be 2.5 times the captured minimum.
    layout = {'size': (5, 10)}
    def layout_again(appearance, game):
        assert appearance['numeric_min_ink_gap'] == 2.5 * gap
        return layout
    monkeypatch.setattr(generator, '_layout', layout_again)
    def measure(style, layout, component, text, scale, **kwargs):
        assert appearance['numeric_min_ink_gap'] * scale[0] == pytest.approx(gap)
        assert kwargs['min_gap'] == gap
        return {'minimum_met': True}
    monkeypatch.setattr(generator, 'measure_layout', measure)
    generator._correct_legibility(appearance, None, 'timer', '11', layout, .5, config)


@pytest.mark.parametrize("target,expected", [(1., 10), (100., 24)])
def test_numeric_fit_limits_native_body_after_zoom(monkeypatch, target, expected):
    from numeric_recognition.dataset import generator
    from synthetic_scenes.minesweeper.geometry import effective_cell_size

    appearance = {"cell_size": 16, "zoom": 1.}
    game = {"board": np.zeros((70, 10))}
    monkeypatch.setattr(generator, "_layout", lambda *args: {"size": (100, 100), "timer": (0, 0, 20, 10)})
    from synthetic_scenes.sampling.policies.board import BoardPolicy
    generator._fit(appearance, game, "timer", target, 1., {"max_dimension": 200, "max_pixels": 40000},
                   board_policy=BoardPolicy())
    assert effective_cell_size(appearance["cell_size"], appearance["zoom"]) == expected

def test_original_native_minimum_is_read_only():
    from numeric_recognition.dataset.generation_config import GenerationConfig
    from numeric_recognition.dataset.validation import _read_configuration

    current = GenerationConfig().to_dict()
    data = GenerationConfig().to_dict()
    board = data["sampling"]["board"]
    board["min_native_size"] = board.pop("min_native_cell_size")
    assert _read_configuration(data).to_dict() == current
    assert "min_native_size" in board
    with pytest.raises(ValueError, match="min_native_cell_size"):
        GenerationConfig.from_dict(data)


def test_legacy_numeric_configuration_reader():
    from numeric_recognition.dataset.generation_config import GenerationConfig
    from numeric_recognition.dataset.validation import _read_configuration

    data = GenerationConfig().to_dict()
    sampling = data["sampling"]
    board = sampling["board"]
    for key in ("min_native_cell_size", "min_target_pitch", "native_cell_size_distribution", "target_pitch_distribution", "resolution_caps"):
        del board[key]
    board["resolution"] = {
        "native_minimum": 10, "target_minimum": {"safe": 10, "extended": 8},
        "bands": [[8, 10], [10, 12], [12, 16], [16, 24], [24, 32], [32, 48], [48, 64]],
        "caps": [[19, 48], [39, 32], [69, 24], [100, 16]],
    }
    sampling["legibility"] = {"probability": .5}
    restored = _read_configuration(data).sampling
    assert restored.board.resolution_caps["small"] == 48
    assert restored.legibility.min_glyph_height == 5.
    assert "resolution" in board


def test_read_historical_gameplay_configuration():
    from numeric_recognition.dataset.validation import _read_configuration

    data = preset('smoke').to_dict()
    old = data['sampling']['gameplay']
    for key in ('starting_marker_probability', 'remote_click_probability',
                'remote_flag_probability', 'no_flag_probability', 'flag_rate_range',
                'wrong_flag_probability', 'wrong_flag_ratio_range', 'question_mark_ratio_range'):
        del old[key]
    old.update(generation_mode='normal', question_mark_probability=.1, question_mark_count_range=[1, 3])
    assert _read_configuration(data).sampling.gameplay.question_mark_probability == .1
    assert old['question_mark_count_range'] == [1, 3]


def test_read_historical_activation_policy_without_rewriting_saved_config():
    from numeric_recognition.dataset.validation import _read_configuration

    data = preset('smoke').to_dict()
    old = data['sampling']['legibility']
    old.update(probability=.5, glyph_requires_symbol_activation=True)
    restored = _read_configuration(data)
    assert restored.sampling.legibility.min_glyph_height == 5.
    assert old['probability'] == .5 and old['glyph_requires_symbol_activation'] is True
    with pytest.raises(ValueError):
        GenerationConfig.from_dict(data)
    old['probability'] = -1.
    with pytest.raises(ValueError, match="historical legibility probability"):
        _read_configuration(data)


@pytest.mark.parametrize("method", ["LANCZOS", "BOX", "HAMMING"])
@pytest.mark.parametrize("single", [False, True])
def test_historical_capture_verification_preserves_descriptor(method, single):
    from numeric_recognition.dataset.validation import _read_configuration

    data = preset("smoke").to_dict()
    capture = data["sampling"]["capture"]
    capture["upsampling_weights"] = {method: 1}
    capture["downsampling_weights"] = {"BICUBIC": 1}
    if single:
        capture["resampling_weights"] = capture.pop("upsampling_weights")
        del capture["downsampling_weights"]
    original = json.dumps(data)
    restored = _read_configuration(data)
    assert json.dumps(data) == original
    if method == "LANCZOS":
        assert restored.sampling.capture.upsampling_weights == {"lanczos": 1}
        assert restored.sampling.capture.downsampling_weights == ({"lanczos": 1} if single else {"bicubic": 1})
    with pytest.raises(ValueError):
        GenerationConfig.from_dict(data)
