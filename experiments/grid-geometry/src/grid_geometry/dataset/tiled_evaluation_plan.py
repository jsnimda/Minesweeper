"""Plan independent native-resolution evaluation scenes without rendering.

The scene specifications are inputs to synthetic_scenes.render.render_scene.
Requested cell size is not a ground-truth pitch: style geometry, zoom and
possible desktop fitting determine actual rendered geometry. Crop intentions
are descriptive and must be resolved against renderer annotations later.
"""
from dataclasses import dataclass
import hashlib
import random


CATEGORIES = ('large_complete', 'small_complete', 'partial', 'hard_negative', 'negative')
DEFAULT_COUNTS = {
    'smoke': (4, 2, 2, 1, 1),
    'development': (40, 20, 20, 15, 5),
    'test': (40, 20, 20, 15, 5),
}
REFERENCE_TILE = 384
REFERENCE_OVERLAP = 96


@dataclass(frozen=True)
class PlanConfig:
    split: str
    seed: int = 42
    counts: dict[str, int] | None = None

    def __post_init__(self):
        if self.split not in DEFAULT_COUNTS:
            raise ValueError('split must be smoke, development or test')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if self.counts is not None:
            if not isinstance(self.counts, dict) or set(self.counts) != set(CATEGORIES):
                raise ValueError('counts must specify exactly the five categories')
            if any(type(v) is not int or v < 0 for v in self.counts.values()):
                raise ValueError('category counts must be nonnegative integers')
            if not sum(self.counts.values()):
                raise ValueError('at least one sample is required')
            # Avoid retaining a caller-owned mutable dictionary.
            object.__setattr__(self, 'counts', dict(self.counts))


def plan(config: PlanConfig, *, policy=None):
    """Sample native scene plans with category-local deterministic random streams.

    Shared samplers resolve locally available font faces as needed.
    """
    from synthetic_scenes.sampling.desktop import sample_desktop
    from synthetic_scenes.sampling.legibility import apply_scene_legibility
    from synthetic_scenes.sampling.policy import SamplingPolicy
    from synthetic_scenes.sampling.scene import sample_game_content
    from synthetic_scenes.sampling.utils import choose
    from .source import _designate_application

    if not isinstance(config, PlanConfig):
        raise ValueError('config must be a PlanConfig')
    policy = SamplingPolicy() if policy is None else policy
    if not isinstance(policy, SamplingPolicy):
        raise ValueError('policy must be a SamplingPolicy')
    counts = config.counts if config.counts is not None else dict(zip(CATEGORIES, DEFAULT_COUNTS[config.split]))
    split = {'smoke': 'val', 'development': 'val', 'test': 'test'}[config.split]
    plans = []
    for category in CATEGORIES:
        for index in range(counts[category]):
            identity = f'tiled-eval-v2:{config.split}:{config.seed}:{category}:{index}'
            digest = hashlib.sha256(identity.encode('utf-8')).hexdigest()
            rng = random.Random(int(digest, 16))
            negative = category in ('negative', 'hard_negative')
            mode = ('desktop' if negative else
                    choose(rng, {'desktop': 80, 'game': 20}) if category == 'small_complete' else 'game')
            scene = {'mode': mode, 'seed': rng.getrandbits(64), 'layout_seed': rng.getrandbits(64), 'windows': []}
            sampling = {}
            overrides = None
            if not negative:
                sampled = sample_game_content(rng, policy=policy, board_count=1, split=split)
                game = sampled['content']
                sampling['game'] = sampled['metadata']
                original = {'rows': game['rows'], 'columns': game['columns'], 'mine_count': game['mine_count'],
                            'cell_size': game['appearance']['cell_size'], 'zoom': game['appearance']['zoom']}
                if category in ('large_complete', 'partial'):
                    rows, columns, cell = rng.randint(40, 80), rng.randint(40, 100), rng.randint(16, 22)
                else:
                    rows, columns, cell = rng.randint(5, 14), rng.randint(5, 14), rng.randint(16, 24)
                density = game['mine_count'] / (game['rows'] * game['columns'])
                game.update(rows=rows, columns=columns,
                            mine_count=max(1, min(rows * columns - 1, round(rows * columns * density))))
                game['appearance'].update(cell_size=cell, zoom=1.)
                overrides = {'reason': 'targeted native evaluation', 'sampled': original,
                             'rows': rows, 'columns': columns, 'cell_size': cell, 'zoom': 1.,
                             'mine_count': game['mine_count'], 'mine_density_source': 'shared sampled board'}
                scene['windows'].append({'type': 'minesweeper', 'content': game})
                apply_scene_legibility(scene, {'games': [sampled['metadata']]}, (1., 1.))
            if mode == 'desktop':
                desktop = sample_desktop(rng, policy=policy.desktop)
                for key in ('screen', 'desktop', 'wallpaper', 'cleanliness'):
                    scene[key] = desktop[key]
                scene['windows'].extend(desktop['windows'])
                sampling['desktop'] = desktop['metadata']
            designated = _designate_application(rng, scene, policy) if category == 'hard_negative' else None
            crop = {'margin_pitches': rng.choice((.35, .6, 1., 2.)),
                    'clipping': rng.choice(('one_side', 'adjacent_sides', 'opposite_sides', 'interior'))
                    if category == 'partial' else None}
            plans.append({'sample_id': f'{config.split}-{category}-{index:04d}-{digest[:16]}',
                          'scene_identity': identity, 'planning_seed_sha256': digest,
                          'split': config.split, 'category': category, 'category_index': index,
                          'scene': scene, 'sampling': sampling, 'evaluation_overrides': overrides,
                          'designated_application': designated, 'font_split': split, 'crop_intent': crop,
                          'reference_tile': REFERENCE_TILE, 'reference_overlap': REFERENCE_OVERLAP})
    return plans
