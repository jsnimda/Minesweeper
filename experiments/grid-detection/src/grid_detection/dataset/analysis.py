"""Notebook analysis for saved detection manifests and optional timing observations."""
from collections import Counter, defaultdict
import colorsys
import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .seeding import sample_attempt_seed
from .config_identity import GENERATOR_REVISION
from synthetic_scenes.color.hex import hex_relative_luminance, hex_contrast_ratio, hex_to_rgb, mix_rgb
from synthetic_scenes.color.math import srgb_to_oklab, oklab_to_oklch
from statistics import median
from grid_detection.dataset.yolo import YOLO_CLASSES
from grid_detection.notebook_display import show_table

def color_components(value):
    """Return HSV hue and WCAG relative luminance; gray has no hue."""
    if isinstance(value, str):
        raw = value.lstrip('#')
        if not value.startswith('#') or len(raw) not in (6, 8): return None
        try: rgb = [int(raw[i:i+2], 16) / 255 for i in (0, 2, 4)]
        except ValueError: return None
    elif isinstance(value, (list, tuple)) and len(value) in (3, 4) and all(type(x) in (int, float) and 0 <= x <= 255 for x in value):
        rgb = [x / 255 for x in value[:3]]
    else: return None
    h, saturation, _ = colorsys.rgb_to_hsv(*rgb)
    encoded = '#' + ''.join(f'{round(v*255):02x}' for v in rgb)
    return (None if saturation < .05 else h * 360, hex_relative_luminance(encoded))


def color_observations(records):
    """Return role colors per board from explicitly recorded renderer inputs/results."""
    result = []
    for record in records:
        for index, board in enumerate(record.get('boards', [])):
            resolved = board.get('resolved_appearance') or {}
            surfaces = (resolved.get('effective_palette') or {}).get('surfaces') or {}
            style = board.get('style')
            covered = revealed = None
            if style == 'classic': covered, revealed = surfaces.get('covered_face'), surfaces.get('revealed_face')
            elif style in ('flat', 'rounded'): covered, revealed = surfaces.get('covered'), surfaces.get('revealed')
            elif style == 'microsoft': covered, revealed = surfaces.get('covered_center'), surfaces.get('revealed_center')
            elif style == 'google':
                c, r = surfaces.get('covered'), surfaces.get('revealed')
                covered = c[0] if isinstance(c, (list, tuple)) and c else None
                revealed = r[0] if isinstance(r, (list, tuple)) and r else None
            elif style == 'windows7':
                try:
                    covered = mix_rgb(surfaces['dark'], surfaces['light'], .5)
                    revealed = mix_rgb(surfaces['opened_dark'], surfaces['opened_light'], .5)
                except (KeyError, ValueError, TypeError): pass
            # The game-region background is an explicit renderer input, not a
            # resolved board parameter. Grid-only scenes have no game region.
            # Microsoft turns it into a radial gradient with no recorded primary face.
            background = (board.get('appearance') or {}).get('region_background') if record.get('scene_mode') in ('game', 'desktop') and style != 'microsoft' else None
            values = {'covered': covered, 'revealed': revealed, 'background': background}
            result.append({'identity': (record.get('image'), index, board.get('board_id')),
                           **{key: value.lower() if isinstance(value, str) and color_components(value) else None
                              for key, value in values.items()}})
    return result


def luminance_category(value):
    return 'dark' if value < .15 else 'medium' if value < .45 else 'light'


def select_color_pairs(observations, limit=24):
    if type(limit) is not int or limit < 0: raise ValueError('limit must be a nonnegative integer')
    limit = min(limit, 24)
    pairs = sorted({(r['covered'], r['revealed']) for r in observations if r.get('covered') and r.get('revealed')})
    negative, positive, equal = [], [], []
    for pair in pairs:
        delta = hex_relative_luminance(pair[0]) - hex_relative_luminance(pair[1])
        (negative if delta < 0 else positive if delta > 0 else equal).append(pair)
    rng = random.Random(42)
    for group in (negative, positive, equal): rng.shuffle(group)
    selected = []
    while len(selected) < limit and (negative or positive or equal):
        for group in (negative, positive, equal):
            if group and len(selected) < limit: selected.append(group.pop(0))
    return len(pairs), selected


def plot_color_diversity(records):
    observations = color_observations(records)
    roles = [('covered', 'Covered surface'), ('revealed', 'Revealed surface'), ('background', 'Explicit game-region background')]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    summary = []
    for ax, (role, title) in zip(axes, roles):
        values = [r[role] for r in observations if r[role]]
        chromatic = [(color, color_components(color)) for color in values if color_components(color)[0] is not None]
        if chromatic:
            ax.scatter([c[0] for _, c in chromatic], [c[1] for _, c in chromatic],
                       c=[color for color, _ in chromatic], edgecolors='#777777', linewidths=.4, s=20)
        else: ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center')
        ax.set(title=f'{title} (n={len(chromatic)})', xlabel='Chromatic hue (degrees)', ylabel='Relative luminance', xlim=(0, 360), ylim=(0, 1))
        counts = Counter(luminance_category(color_components(c)[1]) for c in values)
        achromatic = sum(color_components(c)[0] is None for c in values); n = len(values)
        summary.append((title, n, *(100*counts[k]/n if n else None for k in ('dark', 'medium', 'light')), achromatic, 100*achromatic/n if n else None))
    _finish(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (role, title) in zip(axes, roles):
        values = [color_components(r[role])[1] for r in observations if r[role]]
        if values: ax.hist(values, bins=20, range=(0, 1), weights=[100/len(values)]*len(values), edgecolor='white')
        else: ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center')
        for x in (.15, .45): ax.axvline(x, color='gray', linestyle='--', linewidth=.8)
        for x, label in ((.075, 'Dark'), (.30, 'Medium'), (.72, 'Light')): ax.text(x, .96, label, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8)
        ax.set(title=f'{title} (n={len(values)})', xlabel='Relative luminance', ylabel='% of available observations', xlim=(0, 1))
    _finish(fig)
    show_table('Recorded color coverage', ('Role', 'Boards', 'Dark %', 'Medium %', 'Light %', 'Achromatic', 'Achromatic %'), summary)
    pairs = [(color_components(r['covered'])[1], color_components(r['revealed'])[1]) for r in observations if r['covered'] and r['revealed']]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if pairs:
        axes[0].scatter(*zip(*pairs), alpha=.5, s=18)
        delta = [c-r for c, r in pairs]
        axes[1].hist(delta, bins=20, range=(-1, 1), weights=[100/len(delta)]*len(delta), edgecolor='white')
    else:
        for ax in axes: ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center')
    axes[0].plot([0, 1], [0, 1], '--', color='gray'); axes[0].set_aspect('equal', adjustable='box')
    axes[0].set(title=f'Covered versus revealed (n={len(pairs)})', xlabel='Covered relative luminance', ylabel='Revealed relative luminance', xlim=(0, 1), ylim=(0, 1))
    axes[1].axvline(0, linestyle='--', color='gray'); axes[1].set(title=f'Covered − revealed (n={len(pairs)})', xlabel='Covered − revealed luminance', ylabel='% of paired boards', xlim=(-1, 1))
    _finish(fig)
    total, selected = select_color_pairs(observations)
    print(f'Distinct recorded pairs: {total}; displayed: {len(selected)}. Left = covered, right = revealed. The selection is qualitative, not frequency-representative; luminance difference alone is not perceptual contrast.')
    if selected:
        fig, axes = plt.subplots(math.ceil(len(selected)/6), 6, figsize=(15, 2.2*math.ceil(len(selected)/6)), squeeze=False)
        for ax, (covered, revealed) in zip(axes.flat, selected):
            ax.add_patch(Rectangle((0, 0), .5, 1, facecolor=covered)); ax.add_patch(Rectangle((.5, 0), .5, 1, facecolor=revealed))
            ax.set(xlim=(0, 1), ylim=(0, 1), title=f'{covered} / {revealed}'); ax.axis('off')
        for ax in axes.flat[len(selected):]: ax.axis('off')
        _finish(fig)
    print('Only explicitly recorded effective palette surfaces and explicit game-region backgrounds are included. Built-in palettes, default backgrounds and Microsoft radial region gradients lack a recorded representative color.')


def _bars(ax, title, series, *, numeric_order=False, category_order=None):
    series = [(name, {str(k): v for k, v in values.items() if isinstance(v, (int, float)) and v >= 0})
              for name, values in series if isinstance(values, dict) and sum(v for v in values.values() if isinstance(v, (int, float))) > 0]
    ax.set_title(title); ax.set_ylabel('% of available observations')
    if not series:
        ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center'); return
    keys = list(dict.fromkeys([*(str(k) for k in (category_order or ())),
                               *(k for _, values in series for k in values)]))
    if numeric_order: keys.sort(key=float)
    if len(keys) > 12 and category_order is None:
        configured_keys = {k for name, values in series if name == 'Configured' for k in values}
        top = configured_keys | set(sorted((k for k in keys if k not in configured_keys),
                                         key=lambda k: (-sum(values.get(k, 0) for _, values in series), k))[:max(0, 11-len(configured_keys))])
        series = [(name, {**{k: v for k, v in values.items() if k in top},
                          'other': sum(v for k, v in values.items() if k not in top)}) for name, values in series]
        keys = [k for k in keys if k in top] + ['other']
    width = .8 / len(series)
    for i, (name, values) in enumerate(series):
        total = sum(values.values())
        ax.bar([j + (i-(len(series)-1)/2)*width for j in range(len(keys))],
               [100*values.get(k, 0)/total for k in keys], width,
               label='Configured' if name == 'Configured' else f'{name} (n={total:g})')
    ax.set_xticks(range(len(keys)), keys, rotation=40, ha='right', fontsize=8)
    ax.legend(fontsize=7)


def _hist(ax, title, values, xlabel, color=None):
    values = [x for x in values if type(x) in (int, float) and math.isfinite(x)]
    ax.set_title(f'{title} (n={len(values)})'); ax.set_xlabel(xlabel); ax.set_ylabel('Count')
    if values: ax.hist(values, bins=min(20, max(5, int(math.sqrt(len(values))))), edgecolor='white',
                       color=color)
    else: ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center')


def _finish(fig):
    fig.tight_layout(); plt.show()


def desktop_board_counts(metadata, records):
    """Return saved desktop policy and accepted desktop counts, never all-scene attempts."""
    scope = metadata.get('sampling_scope', {})
    policy = scope.get('policy', {}).get('board', {}).get('board_count_weights', scope.get('game_count', {}))
    configured = {str(k): v for k, v in (policy.items() if isinstance(policy, dict) else policy)}
    desktop = [r for r in records if r.get('scene_mode') == 'desktop' and type(r.get('board_count')) is int]
    accepted = dict(Counter(str(r['board_count']) for r in desktop))
    if desktop:
        for key in configured: accepted.setdefault(key, 0)
    return configured, accepted


def plot_scene_composition(metadata, statistics, records):
    scope = metadata.get('sampling_scope', {}); overall = statistics.get('attempts', {}).get('overall', {})
    accepted = statistics.get('accepted', {}).get('overall', {}); cats = accepted.get('categorical', {})
    def cat(key): return cats.get(key, {}).get('counts', {})
    def attempted(key): return {str(k): v['attempted'] for k, v in overall.get('by', {}).get(key, {}).items() if 'attempted' in v}
    totals = accepted.get('totals', {})
    desktop_configured, desktop_accepted = desktop_board_counts(metadata, records)
    positive_negative = {label: totals[key] for label, key in (('positive', 'positive_images'), ('negative', 'negative_images')) if key in totals}
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    charts = [('Scene mode', scope.get('scene_mode', {}), attempted('scene_mode'), cat('scene_mode')),
              ('Positive / negative', {}, attempted('composition'), positive_negative),
              ('Board count', {}, attempted('game_count'), cat('board_count_per_image')),
              ('Board count (desktop only)', desktop_configured, {}, desktop_accepted),
              ('Desktop resolution', {}, {}, cat('source_desktops_resolution')),
              ('Wallpaper category (desktop only)', scope.get('policy', {}).get('desktop', {}).get('wallpaper_type_weights', scope.get('wallpaper_type', {})), {}, Counter((r.get('desktop') or {}).get('wallpaper', {}).get('category') for r in records if (r.get('desktop') or {}).get('wallpaper', {}).get('category')))]
    for ax, (title, configured, attempted_counts, observed) in zip(axes.flat, charts):
        _bars(ax, title, [('Configured', configured), ('Attempted', attempted_counts), ('Accepted', observed)])
    for ax in axes.flat[len(charts):]: ax.axis('off')
    _finish(fig)


def effective_pitch(board):
    rows, cols, box = board.get('rows'), board.get('columns'), board.get('final_grid_box')
    if (type(rows) is not int or type(cols) is not int or rows <= 0 or cols <= 0
            or not isinstance(box, (list, tuple)) or len(box) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
        return None
    width, height = box[2]-box[0], box[3]-box[1]
    return min(width/cols, height/rows) if width > 0 and height > 0 else None


def plot_board_difficulty(records, root):
    boards = [(r, b) for r in records for b in r.get('boards', [])]
    vals = [[], [], [], [], []]; areas = defaultdict(list); sizes = []
    for r, b in boards:
        rows, cols = b.get('rows'), b.get('columns')
        if isinstance(rows, int) and isinstance(cols, int) and rows > 0 and cols > 0:
            vals[0].append(rows); vals[1].append(cols); vals[2].append(cols/rows)
            pitch = effective_pitch(b)
            if pitch is not None: vals[3].append(pitch); sizes.append((rows*cols, pitch))
        vals[4].append(b.get('progress'))
    for r in records:
        path = Path(root) / r['label']
        if not path.is_file(): continue
        for line in path.read_text().splitlines():
            fields = line.split()
            if len(fields) != 5: continue
            try:
                cls, _, _, w, h = map(float, fields)
                if cls.is_integer() and 0 <= int(cls) < len(YOLO_CLASSES): areas[YOLO_CLASSES[int(cls)]].append(w*h)
            except ValueError: continue
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, title, data, xlabel in zip(axes.flat, ('Rows', 'Columns', 'Board aspect ratio', 'Effective exported grid pitch', 'Game progress'), vals,
                                      ('Rows', 'Columns', 'Columns / rows', 'Minimum horizontal / vertical pitch (px)', 'Progress')):
        _hist(ax, title, data, xlabel)
    if sizes: axes.flat[-1].scatter(*zip(*sizes), alpha=.5, s=12)
    else: axes.flat[-1].text(.5, .5, 'Unavailable', transform=axes.flat[-1].transAxes, ha='center')
    axes.flat[-1].set(title='Board size versus effective grid pitch', xlabel='Total cells (rows × columns)', ylabel='Effective exported grid pitch (px)')
    _finish(fig)
    fig, axes = plt.subplots(1, len(YOLO_CLASSES), figsize=(18, 3.5), squeeze=False)
    for ax, name in zip(axes.flat, YOLO_CLASSES): _hist(ax, name, areas[name], 'Box area / image area')
    _finish(fig)


def _appearance_counts(groups, phase, field):
    counts = Counter()
    for group in groups:
        if group.get('phase') == phase: counts.update(group.get('fields', {}).get(field, {}))
    return counts


def categorical_policy_data(metadata, statistics, records):
    """Return compatible sampling-policy series and separate overall resolved series."""
    saved = metadata.get('sampling_scope', {})
    new_scope = saved.get('policy', {}).get('appearance')
    scope = saved.get('appearance', {})
    overrides = scope.get('overrides') or {}
    groups = statistics.get('attempts', {}).get('overall', {}).get('appearance', {}).get('groups', [])
    boards = [b for r in records for b in r.get('boards', [])]
    faces = metadata.get('provenance', {}).get('fonts', {}).get('supported_bold', {})
    result = []
    for field, title, policy in (('style', 'Style', 'board_style_weights'),
                                  ('flag_design', 'Custom flag design', 'flag_design_weights'),
                                  ('mine_design', 'Custom mine design', 'mine_design_weights'),
                                  ('mine_variant', 'Windows 7 mine variant', 'windows7_mine_variant_weights'),
                                  ('bold', 'Font weight (families with both faces)', None)):
        eligible = []
        for board in boards:
            requested = board.get('appearance') or {}
            if field == 'style': valid = 'style' in requested
            elif field == 'mine_variant': valid = board.get('style') == 'windows7' and field in requested and field not in overrides
            elif field == 'bold':
                available = faces.get(requested.get('font_family'), [])
                valid = field in requested and field not in overrides and set(available) == {True, False}
            else: valid = field in requested and requested[field] is not None and field not in overrides
            if valid: eligible.append(board)
        requested = Counter(str((b.get('appearance') or {})[field]).lower() for b in eligible)
        resolved = Counter(str((b.get('resolved_appearance') or {}).get(field)).lower() for b in eligible
                           if (b.get('resolved_appearance') or {}).get(field) is not None)
        if field == 'style': resolved = Counter(str(b['style']) for b in eligible if b.get('style') is not None)
        configured = scope.get(policy, {}) if policy and field not in overrides else {}
        if new_scope is not None:
            component = {'style': 'style', 'flag_design': 'flag', 'mine_design': 'mine', 'mine_variant': 'mine'}.get(field)
            configured = new_scope.get(component, {}).get(policy, {}) if component else {}
        if field == 'bold':
            p = new_scope.get('font', {}).get('font_bold_probability') if new_scope is not None else scope.get('font_bold_probability')
            configured = {'true': p, 'false': 1-p} if type(p) in (int, float) and field not in overrides and faces else {}
        # Variant and bold attempts cannot be conditioned on style/family from aggregates.
        attempted = _appearance_counts(groups, 'sampled', field) if field in ('style', 'flag_design', 'mine_design') and field not in overrides else {}
        overall = Counter(str((b.get('resolved_appearance') or {}).get(field)).lower() for b in boards
                          if (b.get('resolved_appearance') or {}).get(field) is not None
                          and (field != 'mine_variant' or b.get('style') == 'windows7'))
        if field == 'style': overall = Counter(str(b['style']) for b in boards if b.get('style') is not None)
        result.append((title, configured, attempted, requested, resolved, overall))
    return result


def histogram_comparison(exact, bucket_counts=None, support=None):
    """Bin exact values into 15 shared equal-width bins; saved buckets are separate."""
    import bisect
    clean = {key: [v for v in values if type(v) in (int, float) and math.isfinite(v)] for key, values in exact.items()}
    values = [v for group in clean.values() for v in group]
    if (isinstance(support, (tuple, list)) and len(support) == 2
            and all(type(v) in (float, int) and math.isfinite(v) for v in support)):
        values.extend(support)
    if not values: return [], {}
    low, high = min(values), max(values)
    if low == high:
        padding = max(abs(low) * .01, .01)
        low -= padding; high += padding
    edges = [low + (high-low)*i/15 for i in range(16)]
    counts = {}
    for name, group in clean.items():
        if group:
            bins = [0]*15
            for value in group: bins[min(14, max(0, bisect.bisect_right(edges, value)-1))] += 1
            counts[name] = ([100*n/len(group) for n in bins], len(group))
    return edges, counts


def attempted_bucket_rows(field, counts):
    """Preserve valid saved counts and bucket labels, including open ends."""
    valid = [(str(label), count) for label, count in counts.items()
             if type(count) in (int, float) and math.isfinite(count) and count >= 0]
    total = sum(count for _, count in valid)
    def key(item):
        try:
            lower, upper = map(float, item[0].strip('[]()').split(','))
            if math.isnan(lower) or math.isnan(upper): raise ValueError()
            return (0, lower, upper, item[0])
        except (ValueError, AttributeError):
            return (1, 0, 0, item[0])
    return [(field, label, count, 100*count/total if total else None)
            for label, count in sorted(valid, key=key)]


def categorical_order(configured, *observed):
    configured_keys = [str(key) for key in configured]
    extras = sorted({str(key) for values in observed for key in values} - set(configured_keys))
    return list(dict.fromkeys(configured_keys + extras))


RESOLVED_TITLES = ('Resolved board style', 'Resolved flag design', 'Resolved mine design',
                   'Resolved Windows 7 mine variant', 'Resolved font weight')


def sampling_category_data(metadata, statistics, records):
    """Compare saved policy weights with attempted and accepted board samples.

    Board-size weights are conditional on feasible dimensions; color-mode weights
    are conditional on mixed appearance. No legacy category is inferred.
    """
    policy = metadata.get('sampling_scope', {}).get('policy')
    if not isinstance(policy, dict):
        return []
    appearance = policy.get('appearance', {})
    board_policy = policy.get('board', {})
    attempts = statistics.get('attempts', {}).get('overall', {}).get('boards_by_containing_attempt_outcome', {})
    boards = [b.get('sampling', {}) for r in records for b in r.get('boards', [])]
    fields = (
        ('Appearance mode', 'appearance_mode', appearance.get('style', {}).get('appearance_mode_weights', {}), 'appearance'),
        ('Color mode (mixed appearance)', 'color_mode', appearance.get('color', {}).get('color_mode_weights', {}), 'appearance'),
        ('Colorfulness (mixed appearance)', 'colorfulness', {k: v['weight'] for k, v in appearance.get('color', {}).get('surface_colorfulness_distribution', {}).items()}, 'appearance'),
        ('Board branch (subject to dimension limits)', 'board_branch', board_policy.get('board_size_weights', {}), 'board'),
        ('Gameplay category', 'gameplay_category', policy.get('gameplay', {}).get('progress_category_weights', {}), None),
    )
    result = []
    for title, field, configured, section in fields:
        attempt = {str(k): v['attempted'] for k, v in attempts.get(field, {}).items() if 'attempted' in v}
        key = 'branch' if field == 'board_branch' else field
        accepted = Counter(str((item.get(section, {}) if section else item).get(key)) for item in boards
                           if (item.get(section, {}) if section else item).get(key) is not None)
        result.append((title, configured, attempt, accepted))
    return result


def plot_sampling_categories(metadata, statistics, records):
    rows = sampling_category_data(metadata, statistics, records)
    if not rows:
        return
    fig, axes = plt.subplots(math.ceil(len(rows) / 2), 2, figsize=(16, 4 * math.ceil(len(rows) / 2)), squeeze=False)
    for ax, (title, configured, attempted, accepted) in zip(axes.flat, rows):
        _bars(ax, title, [('Configured', configured), ('Attempted', attempted), ('Accepted', accepted)])
    for ax in axes.flat[len(rows):]:
        ax.axis('off')
    _finish(fig)


def plot_visual_appearance(metadata, statistics, records, section="distribution"):
    if section == 'distribution' and isinstance(metadata.get('sampling_scope', {}).get('policy'), dict):
        plot_sampling_categories(metadata, statistics, records)
    saved_scope = metadata.get('sampling_scope', {})
    scope = saved_scope.get('appearance', {})
    components = saved_scope.get('policy', {}).get('appearance', {})
    boards = [(r, b) for r in records for b in r.get('boards', [])]
    if section != "distribution":
        return plot_appearance_geometry(metadata, statistics, records, section)
    policies = categorical_policy_data(metadata, statistics, records)
    orders = [categorical_order(configured, attempted, requested, resolved, overall)
              for _, configured, attempted, requested, resolved, overall in policies]
    fig, axes = plt.subplots(math.ceil(len(policies)/2), 2, figsize=(16, 3.9*math.ceil(len(policies)/2)), squeeze=False)
    for ax, (title, configured, attempted, requested, resolved, _), order in zip(axes.flat, policies, orders):
        _bars(ax, title + ' — eligible sampled boards', [('Configured', configured), ('Attempted', attempted), ('Accepted requested', requested), ('Resolved (same accepted boards)', resolved)], category_order=order)
    for ax in axes.flat[len(policies):]: ax.axis('off')
    _finish(fig)
    print('Attempted variant and font-weight populations cannot be conditioned on style or font support from saved aggregates; they are omitted. Overrides disable the corresponding configured policy comparison.')
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    for ax, title, (_, _, _, _, _, overall), order in zip(axes.flat, RESOLVED_TITLES, policies, orders):
        _bars(ax, title, [('Resolved', overall)], category_order=order)
    families = Counter((b.get('resolved_appearance') or {}).get('font_family') for _, b in boards if (b.get('resolved_appearance') or {}).get('font_family'))
    _bars(axes.flat[-1], 'Resolved font family — top families', [('Resolved', families)])
    _finish(fig)
    individual = min(len(families), 11 if len(families) > 12 else 12)
    show_table('Resolved font family coverage', ('Distinct observed', 'Individually displayed', 'Distinct grouped into other'), [(len(families), individual, len(families)-individual)])
    print('Unobserved families are not evidence that a font is unavailable. Resolved fields are shown only where recorded; built-in designs may be absent.')


def plot_appearance_geometry(metadata, statistics, records, section):
    saved_scope = metadata.get('sampling_scope', {})
    scope = saved_scope.get('appearance', {})
    components = saved_scope.get('policy', {}).get('appearance', {})
    boards = [(r, b) for r in records for b in r.get('boards', [])]
    attempts = statistics.get('attempts', {}).get('overall', {}).get('appearance', {}).get('groups', [])
    attempted_rows = []
    specs = [
        ('Font and symbol geometry', [('font_scale', None), ('font_sx', None), ('font_sy', None), ('flag_scale', None), ('mine_scale', None)]),
        ('Board surface geometry', [('classic_bevel_ratio', 'classic'), ('classic_border_ratio', 'classic'), ('microsoft_gap_ratio', 'microsoft'), ('rounded_gap_ratio', 'rounded'), ('rounded_radius_ratio', 'rounded'), ('boundary_ratio', 'google'), ('flat_border_ratio', 'flat'), ('microsoft_elevation_ratio', 'microsoft_elevated')])]
    for title, fields in specs:
        if section != title: continue
        fig, axes = plt.subplots(math.ceil(len(fields)/3), 3, figsize=(16, 4*math.ceil(len(fields)/3)), squeeze=False)
        for ax, (field, condition) in zip(axes.flat, fields):
            eligible = []
            for record, board in boards:
                style = board.get('style'); requested = board.get('appearance') or {}
                if field not in requested: continue
                if condition == 'region' and record.get('scene_mode') not in ('game', 'desktop'): continue
                if condition == 'microsoft_elevated' and not elevation_eligible(board): continue
                if condition in ('classic', 'microsoft', 'rounded', 'google', 'flat') and style != condition: continue
                eligible.append(board)
            exact = {'Accepted requested': [(b.get('appearance') or {}).get(field) for b in eligible],
                     'Resolved (same boards)': [(b.get('resolved_appearance') or {}).get(field) for b in eligible]}
            bucket_counts = _appearance_counts(attempts, 'sampled', field) if condition is None and field not in (scope.get('overrides') or {}) else {}
            attempted_rows.extend(attempted_bucket_rows(field, bucket_counts))
            range_key = 'google_boundary_ratio_range' if field == 'boundary_ratio' else field + '_range'
            component = ('font' if field.startswith('font_') else 'flag' if field.startswith('flag_')
                         else 'mine' if field.startswith('mine_') else 'padding' if field.startswith('region_')
                         else 'surface')
            support = components.get(component, {}).get(range_key) if components else scope.get(range_key)
            edges, series = histogram_comparison(exact, bucket_counts, support)
            for label, (percent, count) in series.items():
                ax.stairs(percent, edges, label=f'{label} (n={count})')
            if isinstance(support, (list, tuple)) and len(support) == 2:
                ax.axvspan(*support, color='gray', alpha=.12, label='Configured variation range (conditional)')
            ax.set(title=field + (' — ' + condition if condition else ''), xlabel='Ratio / multiplier', ylabel='% of eligible observations per bin')
            if series or support: ax.legend(fontsize=7)
            else: ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center')
        for ax in axes.flat[len(fields):]: ax.axis('off')
        fig.suptitle(title); _finish(fig)
    print('Attempted values are shown separately because only aggregated buckets are saved; their counts cannot be split into the exact-observation bins. Style-, elevation- and region-conditioned attempted populations are unavailable. Ranges describe variation branches, not required bounds.')
    if attempted_rows:
        show_table('Attempted continuous appearance buckets', ('Parameter', 'Saved bucket', 'Count', '% of attempted observations'), attempted_rows)
    else:
        print('Attempted continuous appearance buckets are unavailable.')



def elevation_eligible(board):
    if board.get('style') != 'microsoft':
        return False
    requested = board.get('appearance') or {}
    resolved = board.get('resolved_appearance') or {}
    return requested.get('microsoft_elevation') is not False and resolved.get('microsoft_elevation') is not False


def padding_summary(metadata, records):
    """Count only recorded Mixed boards; unknown historical conventions stay unavailable."""
    scope = metadata.get('sampling_scope', {})
    policy = scope.get('policy', {}).get('appearance', {}).get('padding', {})
    probability = policy.get('padding_variation_probability')
    current = isinstance(policy, dict) and 'padding_variation_probability' in policy
    rows = {style: Counter() for style in ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')}
    scales = []
    for record in records:
        for board in record.get('boards', []):
            style = board.get('style')
            if style not in rows or (board.get('sampling') or {}).get('appearance', {}).get('appearance_mode') != 'mixed':
                continue
            appearance = board.get('appearance')
            value = appearance.get('region_padding_scale') if isinstance(appearance, dict) else None
            if type(value) in (int, float) and math.isfinite(value):
                rows[style]['custom'] += 1
                scales.append(value)
            elif isinstance(appearance, dict) and current and value is None:
                rows[style]['native'] += 1
            else:
                rows[style]['unavailable'] += 1
    return rows, scales, probability if current else None, policy.get('region_padding_scale_range')


def plot_region_padding(metadata, records):
    rows, scales, probability, bounds = padding_summary(metadata, records)
    table = []
    for style, counts in rows.items():
        n = sum(counts.values())
        table.append((style, n, *(f"{counts[k]} ({100*counts[k]/n:.1f}%)" if n else '0 (—)' for k in ('native', 'custom', 'unavailable')),
                      f'{100*probability:.1f}%' if type(probability) in (int, float) else 'Unavailable'))
    show_table('Padding on Mixed boards', ('Style', 'Mixed boards', 'Native', 'Custom', 'Unavailable', 'Saved variation probability'), table)
    unknown_mode = sum(1 for record in records for board in record.get('boards', [])
                       if (board.get('sampling') or {}).get('appearance', {}).get('appearance_mode') not in ('mixed', 'default'))
    print(f'Boards with unavailable appearance mode: {unknown_mode}; their Mixed eligibility cannot be determined.')
    print('Native Google and Flat padding has zero exterior padding under the current policy. An explicit 1.0 is custom; missing historical conventions are unavailable. Probability applies to eligible Mixed boards.')
    fig, ax = plt.subplots(figsize=(7, 4)); _hist(ax, 'Explicit padding overrides', scales, 'Padding scale')
    if isinstance(bounds, (list, tuple)) and len(bounds) == 2: ax.axvspan(*bounds, color='gray', alpha=.12, label='Saved variation range'); ax.legend()
    _finish(fig)


def _primary_hex(value):
    try:
        hex_to_rgb(value)
    except (ValueError, TypeError):
        return None
    return value.lower()


def primary_color_observations(records):
    result = []
    for record in records:
        for index, board in enumerate(record.get('boards', [])):
            appearance = board.get('appearance') or {}
            palette = appearance.get('palette_override') or {}
            if not isinstance(palette, dict): palette = {}
            sampling = (board.get('sampling') or {}).get('appearance') or {}
            roles = {role: _primary_hex(palette.get(role)) for role in ('covered', 'revealed', 'flag_fill', 'flag_ink', 'mine_body', 'question_mark', 'exploded_fill', 'wrong_flag_cross')}
            digits = appearance.get('digit_palette')
            roles['digits'] = [_primary_hex(x) for x in digits] if isinstance(digits, (list, tuple)) else []
            result.append({'identity': (record.get('image'), index, board.get('board_id')), 'mode': sampling.get('color_mode'), 'colorfulness': sampling.get('colorfulness'), 'background': _primary_hex(appearance.get('region_background')), **roles})
    return result


CONTRAST_RELATIONSHIPS = (
    ('Background / covered', 'background', 'covered', 'min_background_surface_contrast'),
    ('Background / revealed', 'background', 'revealed', 'min_background_revealed_contrast'),
    ('Covered / revealed', 'covered', 'revealed', 'min_surface_contrast'),
    ('Digits / revealed', 'digits', 'revealed', 'min_foreground_contrast'),
    ('Flag fill / covered', 'flag_fill', 'covered', 'min_foreground_contrast'),
    ('Flag ink / covered', 'flag_ink', 'covered', 'min_foreground_contrast'),
    ('Mine body / revealed', 'mine_body', 'revealed', 'min_foreground_contrast'),
    ('Question mark / covered', 'question_mark', 'covered', 'min_foreground_contrast'),
    ('Mine body / exploded fill', 'mine_body', 'exploded_fill', 'min_foreground_contrast'),
    ('Wrong-flag cross / revealed', 'wrong_flag_cross', 'revealed', 'min_foreground_contrast'),
    ('Wrong-flag cross / mine body', 'wrong_flag_cross', 'mine_body', 'min_foreground_contrast'),
)


def primary_contrast_data(metadata, records):
    policy = metadata.get('sampling_scope', {}).get('policy', {}).get('appearance', {}).get('color', {})
    observations = primary_color_observations(records)
    result = []
    for title, first, second, key in CONTRAST_RELATIONSHIPS:
        values = []; directional = 0; directional_available = 0
        for row in observations:
            a, b = row[first], row[second]
            if first == 'digits':
                if not a or any(x is None for x in a): continue
                a = a if b else []
            else: a = [a] if a and b else []
            if not a: continue
            values.append(min(hex_contrast_ratio(x, b) for x in a))
            if first == 'covered' and row['mode'] in ('light', 'dark'):
                directional_available += 1
                covered, revealed = hex_relative_luminance(row['covered']), hex_relative_luminance(row['revealed'])
                directional += int(revealed < covered if row['mode'] == 'light' else covered < revealed)
        threshold = policy.get(key)
        if type(threshold) not in (int, float) or not math.isfinite(threshold): threshold = None
        result.append((title, values, threshold, sum(v < threshold for v in values) if threshold is not None else None, directional_available, directional))
    return result


def plot_primary_contrast(metadata, records):
    rows = primary_contrast_data(metadata, records)
    show_table('Sampled primary palette contrast', ('Relationship', 'Available palettes', 'Minimum', 'Median', 'Saved threshold', 'Below threshold', 'Direction checked', 'Wrong direction'),
               [(title, len(values), round(min(values), 3) if values else None, round(median(values), 3) if values else None, threshold, below, checked, wrong) for title, values, threshold, below, checked, wrong in rows])
    fig, axes = plt.subplots(4, 3, figsize=(16, 14))
    for ax, (title, values, threshold, _, _, _) in zip(axes.flat, rows):
        _hist(ax, title, values, 'Contrast ratio')
        if threshold is not None: ax.axvline(threshold, color='red', linestyle='--', label='Saved threshold'); ax.legend(fontsize=7)
    axes.flat[-1].axis('off'); _finish(fig)
    print('Thresholds are production constraints only when recorded in the saved color policy; absent or disabled thresholds are observational. Direction is checked only when the saved color mode is available.')


def plot_primary_diversity(metadata, records):
    observations = primary_color_observations(records)
    policy = metadata.get('sampling_scope', {}).get('policy', {}).get('appearance', {}).get('color', {})
    grouped = defaultdict(list)
    for row in observations:
        for role in ('background', 'covered', 'revealed'):
            color = row[role]
            if color:
                l, c, h = oklab_to_oklch(srgb_to_oklab(hex_to_rgb(color)))
                grouped[(row['mode'] or 'unavailable', row['colorfulness'] or 'unavailable')].append((l, c, h, hex_relative_luminance(color)))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, index, title in zip(axes.flat, range(4), ('OKLCH lightness', 'OKLCH chroma', 'OKLCH hue', 'Relative luminance')):
        for (mode, category), values in sorted(grouped.items()):
            ax.hist([v[index] for v in values], bins=20, histtype='step', label=f'{mode} / {category} (n={len(values)})')
        ax.set(title=title, ylabel='Count')
        if grouped: ax.legend(fontsize=6)
        else: ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center')
    _finish(fig)
    scope_rows = []
    for (mode, category), values in sorted(grouped.items()):
        limits = policy.get('surface_colorfulness_distribution', {}).get(category, {}).get('max_chroma', {})
        scope_rows.append((mode, category, len(values), policy.get('surface_lightness_ranges', {}).get(mode), limits.get(mode), policy.get('hue_range')))
    show_table('Saved primary color scopes', ('Mode', 'Colorfulness', 'Colors', 'Lightness range', 'Maximum chroma', 'Hue range'), scope_rows)
    print('Colorfulness categories set chroma upper limits, not guaranteed saturation. Colors are quantized sRGB recordings; missing scopes remain unavailable.')
    total, selected = select_color_pairs(observations)
    print(f'Distinct sampled covered / revealed pairs: {total}; displaying {len(selected)} qualitative examples.')
    if selected:
        fig, axes = plt.subplots(math.ceil(len(selected)/6), 6, figsize=(15, 2.2*math.ceil(len(selected)/6)), squeeze=False)
        for ax, (covered, revealed) in zip(axes.flat, selected):
            ax.add_patch(Rectangle((0, 0), .5, 1, facecolor=covered)); ax.add_patch(Rectangle((.5, 0), .5, 1, facecolor=revealed)); ax.set(xlim=(0, 1), ylim=(0, 1), title=f'{covered} / {revealed}'); ax.axis('off')
        for ax in axes.flat[len(selected):]: ax.axis('off')
        _finish(fig)

def capture_distributions(metadata, records):
    scope = metadata.get('sampling_scope', {})
    capture = scope.get('policy', {}).get('capture', scope.get('capture', {}))
    augmentation = [r.get('augmentation') or {} for r in records if r.get('augmentation_enabled') is True]
    eligible = metadata.get('augment') is True or bool(augmentation)
    result = {}
    for field, key in (('jpeg_quality', 'jpeg_quality_choices'), ('resampling', 'resampling'), ('blur', 'blur_choices')):
        choices = capture.get(key) if eligible else None
        new_key = {'jpeg_quality': 'jpeg_quality_weights', 'resampling': 'resampling_weights', 'blur': 'blur_weights'}[field]
        weights = capture.get(new_key) if eligible else None
        normalize = (lambda value: str(float(value))) if field == 'blur' else str
        configured = ({normalize(value): weight for value, weight in (weights.items() if isinstance(weights, dict) else weights)}
                      if isinstance(weights, (dict, list)) else
                      Counter(normalize(value) for value in choices) if isinstance(choices, (list, tuple)) else {})
        observed = Counter(normalize(row[field]) for row in augmentation if field in row)
        result[field] = (configured, observed)
    status, applied = Counter(), Counter()
    for row in augmentation:
        scale = row.get('actual_scale')
        if (not isinstance(scale, (list, tuple)) or len(scale) != 2
                or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in scale)):
            status['unavailable'] += 1
        elif scale[0] == 1 and scale[1] == 1:
            status['native'] += 1
        else:
            status['resized'] += 1
            if 'resampling' in row:
                applied[str(row['resampling'])] += 1
    result['resize_status'] = ({}, status)
    result['resampling_applied'] = ({}, applied)
    ranges = {field: capture.get(key) if eligible else None for field, key in
              (('resize_factor', 'resize_range'), ('brightness', 'brightness_range'), ('contrast', 'contrast_range'))}
    ranges['resize_probability'] = capture.get('resize_probability', 1.0) if eligible and capture else None
    return augmentation, result, ranges


def plot_capture_appearance(metadata, statistics, records):
    show_table('Configured capture policy', ('Setting', 'Value'), [(k, str(v)) for k, v in metadata.get('sampling_scope', {}).get('policy', {}).get('capture', metadata.get('sampling_scope', {}).get('capture', {})).items()])
    augmentation, distributions, ranges = capture_distributions(metadata, records)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, field in zip(axes.flat[:3], ('jpeg_quality', 'resampling', 'blur')):
        weights, observed = distributions[field]
        label = 'Sampled' if field == 'resampling' else 'Accepted'
        _bars(ax, field + (' (Gaussian radius, pixels)' if field == 'blur' else '') + ' (accepted augmented scenes)', [('Configured', weights), (label, observed)], numeric_order=field == 'blur')
    for ax, field in zip(axes.flat[3:], ('resize_factor', 'brightness', 'contrast')):
        _hist(ax, field + ' (accepted augmented scenes)', [a.get(field) for a in augmentation], field)
        support = ranges[field]
        if isinstance(support, (list, tuple)) and len(support) == 2:
            ax.axvspan(*support, color='gray', alpha=.12, label='Configured range (conditional on resize)' if field == 'resize_factor' else 'Configured range')
            ax.legend(fontsize=7)
    _finish(fig)
    print(f"Configured resize probability: {ranges['resize_probability']}")
    show_table('Observed capture resizing', ('Status', 'Count'), list(distributions['resize_status'][1].items()))
    show_table('Applied resampling methods (resized captures)', ('Method', 'Count'), list(distributions['resampling_applied'][1].items()))
    print('Applied resampling is unavailable when actual scales are missing; sampled methods are shown separately.')
    print('Capture is sampled after scene acceptance, so rejected-attempt capture distributions are unavailable.')


def completion_series(timing):
    """Order observations by worker completion, independent of result delivery."""
    rows = [row for row in timing if isinstance(row.get('elapsed_seconds'), (int, float))
            and isinstance(row.get('processing_seconds'), (int, float))]
    if all(type(row.get('completed_unix_ns')) is int for row in rows):
        rows.sort(key=lambda row: (row['completed_unix_ns'], row['elapsed_seconds']))
    else:
        rows.sort(key=lambda row: row['elapsed_seconds'])
    return [(row['elapsed_seconds'], row['processing_seconds']) for row in rows]


def linear_fit(pairs):
    """Least-squares slope, intercept and R², or None for insufficient variation."""
    pairs = [(x, y) for x, y in pairs if type(x) in (int, float) and type(y) in (int, float)
             and math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2: return None
    mx = sum(x for x, _ in pairs)/len(pairs); my = sum(y for _, y in pairs)/len(pairs)
    sxx = sum((x-mx)**2 for x, _ in pairs)
    if not sxx: return None
    slope = sum((x-mx)*(y-my) for x, y in pairs)/sxx
    intercept = my - slope*mx
    syy = sum((y-my)**2 for _, y in pairs)
    r2 = 1 - sum((y-(slope*x+intercept))**2 for x, y in pairs)/syy if syy else None
    return slope, intercept, r2, min(x for x, _ in pairs), max(x for x, _ in pairs)


def processing_breakdown(timing):
    total = sum(row['processing_seconds'] for row in timing)
    totals = Counter()
    for row in timing: totals.update(row.get('phases_seconds', {}))
    phases = [(name, totals.get(name, 0)) for name in ('sampling', 'rendering', 'capture', 'export')]
    phases.append(('other overhead', max(0, total-sum(v for _, v in phases))))
    return [(name, value, value/total if total else None) for name, value in phases]


def rejected_seed_examples(metadata, records, limit=10):
    """Reconstruct seeds only when revision and saved accepted seeds confirm the scheme."""
    if type(limit) is not int or limit < 0: raise ValueError('Rejection example limit must be nonnegative')
    seed = metadata.get('seed')
    revision = metadata.get('generator_revision')
    if type(revision) is not int or revision != GENERATOR_REVISION or type(seed) is not int or seed < 0:
        return None, []
    counts = [metadata.get(split) for split in ('train', 'val', 'test')]
    if all(type(count) is int and count >= 0 for count in counts) and sum(counts) != len(records):
        return None, []
    total = 0; examples = []; seen = set()
    for record in records:
        split, index, attempt = record.get('split'), record.get('index'), record.get('attempt')
        if (split not in ('train', 'val', 'test') or type(index) is not int or index < 0
                or type(attempt) is not int or attempt < 0
                or (split, index) in seen
                or record.get('scene_seed') != sample_attempt_seed(seed, split, index, attempt, 'scene')):
            return None, []
        seen.add((split, index))
        total += attempt
        for i in range(min(attempt, max(0, limit-len(examples)))):
            examples.append((split, index, i, sample_attempt_seed(seed, split, index, i, 'scene')))
    return total, examples


def show_rejected_seeds(metadata, records, limit=10):
    total, examples = rejected_seed_examples(metadata, records, limit)
    if total is None:
        print('Rejected scene seeds unavailable: revision or saved sample identity is insufficient or inconsistent.')
        return
    print(f'Reconstructed {total} rejected attempts; displaying {len(examples)} examples. Individual rejection reasons are unavailable.')
    if examples: show_table('Rejected scene seeds', ('Split', 'Sample index', 'Attempt', 'Scene seed'), examples)


def show_generation_performance(metadata, statistics, records, root, *, rejected_seed_limit=10):
    performance = statistics.get('performance', {}); attempts = statistics.get('attempts', {})
    overall = attempts.get('overall', {}); environment = metadata.get('provenance', {}).get('environment', {})
    def fmt(value, spec=''):
        return 'unavailable' if value is None else format(value, spec)
    total, accepted = overall.get('attempted'), overall.get('accepted')
    show_table('Generation performance', ('Measure', 'Value'), [
        ('Generated images', fmt(performance.get('accepted_image_count'), ',')),
        ('Total scene attempts', fmt(total, ',')),
        ('Mean attempts per accepted image', fmt(total/accepted if accepted and total is not None else None, '.2f')),
        ('Wall generation time (s)', fmt(performance.get('overall_generation_seconds'), '.2f')),
        ('Wall throughput (images/s)', fmt(performance.get('overall_images_per_second'), '.2f')),
        ('Workers', fmt(metadata.get('workers'))), ('Available CPUs', fmt(environment.get('available_cpu_count')))])
    rows = [('Overall', overall)] + [(label, attempts.get('splits', {}).get(split, {})) for split, label in (('train', 'Train'), ('val', 'Validation'), ('test', 'Test'))]
    show_table('Complete scene attempts', ('Split', 'Accepted', 'Rejected', 'Acceptance rate'),
               [(name, fmt(x.get('accepted'), ','), fmt(x.get('rejected'), ','),
                 fmt(x['accepted']/x['attempted'] if x.get('attempted') and x.get('accepted') is not None else None, '.2%')) for name, x in rows])
    reasons = overall.get('rejection_reasons')
    if overall.get('rejected') == 0: print('Rejection reasons: no attempts were rejected.')
    elif isinstance(reasons, dict) and reasons: show_table('Rejection reasons', ('Reason', 'Count'), sorted(reasons.items()))
    else: print('Rejection reasons: unavailable.')
    show_rejected_seeds(metadata, records, limit=rejected_seed_limit)
    path = Path(root) / 'timing.jsonl'
    if not path.is_file():
        print('Per-image worker timing is unavailable for this historical dataset.'); return
    timing = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_image = {r['image']: r for r in records}
    rows = [(entry, by_image.get(entry.get('image'), {})) for entry in timing if isinstance(entry.get('processing_seconds'), (int, float))]
    if not rows:
        print('No per-image worker timing observations.'); return
    totals = Counter()
    for timing_row, _ in rows: totals.update(timing_row.get('phases_seconds', {}))
    show_table('Aggregate worker processing time (summed across workers, including retries)', ('Phase', 'Seconds'),
               [(name, totals.get(name, 0)) for name in ('sampling', 'rendering', 'capture', 'export')] +
               [('Total worker processing (includes other overhead)', sum(t['processing_seconds'] for t, _ in rows))])
    breakdown = processing_breakdown([t for t, _ in rows])
    breakdown_fig, breakdown_ax = plt.subplots(figsize=(11, 4))
    breakdown_ax.barh([name for name, _, _ in breakdown], [value for _, value, _ in breakdown])
    for i, (_, value, fraction) in enumerate(breakdown):
        breakdown_ax.annotate(f'{value:.2f} s ({fraction:.1%})' if fraction is not None else f'{value:.2f} s (—)',
                              (value, i), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8)
    max_value = max((value for _, value, _ in breakdown), default=0)
    breakdown_ax.set_xlim(0, max_value * 1.5 if max_value else 1)
    breakdown_ax.set(title='Processing time breakdown', xlabel='Aggregate worker-seconds')
    _finish(breakdown_fig)
    ordered = completion_series(t for t, _ in rows)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    if ordered:
        # Completed images per fixed elapsed-time bin, based on actual worker completion.
        max_time = max(t for t, _ in ordered); bins = max(1, min(30, int(math.sqrt(len(ordered)))))
        if max_time > 0:
            axes[0, 0].hist([t for t, _ in ordered], bins=bins, range=(0, max_time),
                            weights=[bins/max_time]*len(ordered))
        axes[0, 1].plot(range(1, len(ordered)+1), [d for _, d in ordered], linewidth=.8)
    axes[0, 0].set(title='Generation throughput over time', xlabel='Elapsed generation wall time (s)', ylabel='Completed images / s')
    axes[0, 1].set(title='Per-image processing duration', xlabel='Image completion order (1-based)', ylabel='Worker-seconds')
    _hist(axes[0, 2], 'Worker processing duration', [t['processing_seconds'] for t, _ in rows], 'Seconds', color='#54a68b')
    axes[0, 2].set(title='Processing duration distribution', xlabel='Worker processing duration (s)', ylabel='Number of images')
    for field, label, color in (('native_size', 'Native rendered', '#648bc5'), ('final_size', 'Exported', '#d28648')):
        pairs = [(r[field][0]*r[field][1]/1e6, t['processing_seconds']) for t, r in rows
                 if isinstance(r.get(field), (list, tuple)) and len(r[field]) == 2]
        pairs = [(x, y) for x, y in pairs if math.isfinite(x) and math.isfinite(y)]
        if pairs:
            axes[1, 0].scatter(*zip(*pairs), s=8, alpha=.5, label=label, color=color)
            fit = linear_fit(pairs)
            if fit:
                slope, intercept, r2, low, high = fit
                axes[1, 0].plot([low, high], [slope*low+intercept, slope*high+intercept], color=color,
                                label=f'{label} fit (R²={r2:.3f})' if r2 is not None else f'{label} fit (R² unavailable)')
    axes[1, 0].set(title='Resolution versus duration', xlabel='Megapixels', ylabel='Worker seconds')
    if axes[1, 0].get_legend_handles_labels()[0]: axes[1, 0].legend()
    groups = defaultdict(list)
    for t, r in rows:
        groups[(str(r.get('scene_mode', 'unavailable')), str(r.get('board_count', 'unavailable')))].append(t['processing_seconds'])
    labels = sorted(groups)
    def group_label(mode, count):
        if mode == 'desktop': label = f'Desktop ({count} {"board" if count == "1" else "boards"})'
        elif mode in ('game', 'grid'): label = f'Standalone {mode}'
        else: label = f'{mode} ({count} boards)'
        return f'{label}\n(n={len(groups[(mode, count)])})'
    if labels: axes[1, 1].boxplot([groups[k] for k in labels], tick_labels=[group_label(a, b) for a, b in labels], showfliers=False)
    axes[1, 1].set(title='Duration by scene / board count', ylabel='Worker seconds')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 2].axis('off')
    _finish(fig)
    print('Worker phases are summed across processes and may exceed wall time; sampling and rendering include retries. Throughput uses completion timestamps, independent of delivery order.')
