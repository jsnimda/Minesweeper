"""Validate generated tiled evaluation datasets without model inference."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

from PIL import Image

from .targets import PhaseGeometry
from .crop import crop_bounds
from .identity import read_excluded_ids
from .tiled_evaluation_generate import crop_for_board
from .tiled_evaluation_plan import CATEGORIES, DEFAULT_COUNTS, PlanConfig
from ..recognition.tile_layout import tile_starts


def validate(root, *, tile=384, overlap=96, padding=0, identity_sources=()):
    """Return errors, warnings and coverage statistics; do not modify the dataset."""
    tile_starts(1, tile, overlap)
    root = Path(root)
    report = {'errors': [], 'warnings': [], 'samples': [], 'identity_sources': []}
    errors, warnings = report['errors'], report['warnings']
    warnings.append('Historical training identities are not guaranteed to be available.')
    try:
        manifest = json.loads((root/'manifest.json').read_text())
        metadata = json.loads((root/'generation.json').read_text())
        entries = manifest['samples']
        config = PlanConfig(**metadata['planner_config'])
        version = metadata.get('version', 1)
        if version not in (1, 2): raise ValueError('unsupported generation metadata version')
        provenance = metadata['samples']
        if not isinstance(entries, list) or not isinstance(provenance, list): raise ValueError('samples must be lists')
        if metadata['planning_split'] != config.split or metadata['evaluator_split'] != ('test' if config.split == 'test' else 'val'):
            raise ValueError('inconsistent split metadata')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f'dataset metadata: {exc}')
        report['status'] = 'invalid'
        return report
    counts = Counter(e.get('category') for e in entries)
    expected_counts = Counter(config.counts if config.counts is not None else dict(zip(CATEGORIES, DEFAULT_COUNTS[config.split])))
    if counts != expected_counts: errors.append('category counts differ from planner configuration')
    expected_by_id = {}
    for category in CATEGORIES:
        for index in range(expected_counts[category]):
            identity = f'tiled-eval-v2:{config.split}:{config.seed}:{category}:{index}'
            digest = hashlib.sha256(identity.encode('utf-8')).hexdigest()
            sample_id = f'{config.split}-{category}-{index:04d}-{digest[:16]}'
            expected_by_id[sample_id] = (category, index, identity, digest)
    prov_by_id = {p['sample_id']: p for p in provenance}
    if len(prov_by_id) != len(provenance) or set(prov_by_id) != set(expected_by_id):
        errors.append('generation metadata identities differ from plan')
    ids, boards = set(), {}
    margins = {side: [] for side in ('left', 'top', 'right', 'bottom')}
    sizes, dimensions, pitches, tile_counts = [], [], [], []
    for e in entries:
        sample_id = e.get('sample_id', '<missing>')
        try:
            if not isinstance(sample_id, str) or not sample_id or sample_id in ids: raise ValueError('missing or duplicate sample ID')
            ids.add(sample_id)
            expected_category, index, identity, digest = expected_by_id[sample_id]
            prov = prov_by_id[sample_id]
            planned = prov['plan']
            if (prov['board_id'] != e['board_id'] or planned['sample_id'] != sample_id
                    or planned['category'] != e['category'] or e['category'] != expected_category
                    or planned['category_index'] != index or planned['split'] != config.split
                    or planned['scene_identity'] != identity or planned['planning_seed_sha256'] != digest):
                raise ValueError('manifest and generation metadata disagree')
            if e['split'] != metadata['evaluator_split'] or e['category'] not in CATEGORIES:
                raise ValueError('invalid split or category')
            if version == 2:
                intent = planned['crop_intent']
                if (intent['margin_pitches'] not in (.35, .6, 1., 2.)
                        or (intent['clipping'] not in ('one_side', 'adjacent_sides', 'opposite_sides', 'interior')
                            if e['category'] == 'partial' else intent['clipping'] is not None)):
                    raise ValueError('invalid crop intention')
                if planned['font_split'] != metadata['evaluator_split']:
                    raise ValueError('invalid font split')
            image_path = (root/e['image']).resolve()
            if not image_path.is_relative_to(root.resolve()): raise ValueError('image path escapes dataset')
            with Image.open(image_path) as im:
                im.verify()
            with Image.open(image_path) as im:
                size = im.size
            if list(size) != e['image_size'] or min(size) < 2: raise ValueError('incorrect image dimensions')
            if version == 2 and 'known_box' in e: raise ValueError('unexpected known_box in native screenshot')
            crop = crop_bounds(e, size, padding)
            x0,y0,x1,y1 = crop
            xs, ys = tile_starts(x1-x0, tile, overlap), tile_starts(y1-y0, tile, overlap)
            tile_count = len(xs)*len(ys)
            sizes.append(size); tile_counts.append(tile_count)
            item = {'sample_id': sample_id, 'category': e['category'], 'crop': crop, 'tile_count': tile_count}
            negative = e['category'] in ('negative', 'hard_negative')
            if negative:
                if e['geometry'] is not None or e['board_dimensions'] is not None or e['board_id'] is not None or e['complete'] is not None:
                    raise ValueError('invalid negative annotation')
                if version == 2:
                    if any(w['type'] == 'minesweeper' for w in planned['scene']['windows']):
                        raise ValueError('negative plan contains a board')
                    if planned['scene']['mode'] != 'desktop': raise ValueError('negative plan is not desktop')
                    if e['category'] == 'hard_negative':
                        app = prov['designated_application']
                        designated = planned['designated_application']
                        windows = planned['scene']['windows']
                        if (app['type'] not in ('spreadsheet', 'sudoku', 'other_puzzle')
                                or app['window_index'] != len(windows)-1
                                or any(app[k] != designated[k] for k in ('type', 'seed', 'window_index'))
                                or windows[-1]['type'] != app['type'] or windows[-1]['seed'] != app['seed']):
                            raise ValueError('invalid hard-negative application')
                        bounds = app['native_visible_bounds']
                        if not (0 <= bounds[0] < bounds[2] <= size[0] and 0 <= bounds[1] < bounds[3] <= size[1]):
                            raise ValueError('hard-negative application outside image')
            else:
                g = PhaseGeometry(**e['geometry'])
                rows, cols = e['board_dimensions']
                if type(rows) is not int or type(cols) is not int or min(rows, cols) <= 0: raise ValueError('invalid board dimensions')
                if version == 2:
                    override = planned['evaluation_overrides']
                    games = [w['content'] for w in planned['scene']['windows'] if w['type'] == 'minesweeper']
                    if len(games) != 1 or (rows, cols) != (override['rows'], override['columns']):
                        raise ValueError('board dimensions disagree with evaluation plan')
                    game = games[0]
                    if (game['rows'], game['columns'], game['appearance']['cell_size'], game['appearance']['zoom']) != (
                            rows, cols, override['cell_size'], 1.): raise ValueError('invalid evaluation overrides')
                    if e['category'] in ('large_complete', 'partial'):
                        if not (40 <= rows <= 80 and 40 <= cols <= 100 and 16 <= override['cell_size'] <= 22
                                and planned['scene']['mode'] == 'game'): raise ValueError('invalid large-board objective')
                    elif not (5 <= rows <= 14 and 5 <= cols <= 14 and 16 <= override['cell_size'] <= 24):
                        raise ValueError('invalid small-board objective')
                board_id = e['board_id']
                if not isinstance(board_id, str) or not board_id or board_id in boards: raise ValueError('missing or duplicate board identity')
                boards[board_id] = sample_id
                l,t,r,b = g.visible_box
                if not (0 <= l < r <= size[0] and 0 <= t < b <= size[1]): raise ValueError('board outside image')
                gap_x, gap_y = 2*(l-g.origin_x), 2*(t-g.origin_y)
                if (min(gap_x, gap_y) < -1e-5 or not math.isclose(gap_x, gap_y, abs_tol=1e-5)
                        or not math.isclose(r-l, cols*g.pitch_x-gap_x, rel_tol=1e-7, abs_tol=1e-5)
                        or not math.isclose(b-t, rows*g.pitch_y-gap_y, rel_tol=1e-7, abs_tol=1e-5)):
                    raise ValueError('board extent and lattice dimensions disagree')
                if not (x0 < r and l < x1 and y0 < b and t < y1): raise ValueError('crop does not intersect board')
                if version == 2 and e['crop_box'] != crop_for_board(g, size, planned['crop_intent'], partial=e['category'] == 'partial'):
                    raise ValueError('crop differs from saved intention')
                excluded = [side for side, flag in zip(('left','top','right','bottom'), (x0>l, y0>t, x1<r, y1<b)) if flag]
                if type(e['complete']) is not bool or e['complete'] != (not excluded) or e['complete'] != (e['category'] != 'partial'):
                    raise ValueError('incorrect completeness label')
                item['excluded_sides'] = excluded
                dimensions.append((rows, cols)); pitches.append((g.pitch_x, g.pitch_y))
                intersects = sum(x0+x < r and x0+min(x+tile, x1-x0) > l and y0+y < b and y0+min(y+tile, y1-y0) > t for y in ys for x in xs)
                item['board_intersecting_tiles'] = intersects
                if e['category'] == 'large_complete' and (intersects < 2 or (r-l <= tile and b-t <= tile)):
                    raise ValueError('large board does not require multiple tiles')
                if e['complete']:
                    vals = (l-x0, t-y0, x1-r, y1-b)
                    item['exterior_margins'] = {side: {'pixels': v, 'cells': v/p} for side,v,p in zip(margins, vals, (g.pitch_x,g.pitch_y,g.pitch_x,g.pitch_y))}
                    for side, v in item['exterior_margins'].items(): margins[side].append(v)
            report['samples'].append(item)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            errors.append(f'{sample_id}: {exc}')
    if ids != set(expected_by_id): errors.append('manifest identities differ from plan')
    if version == 2:
        if not isinstance(metadata.get('sampling_policy'), dict): errors.append('missing sampling policy')
        excluded = metadata.get('excluded_board_ids')
        if not isinstance(excluded, list) or any(not isinstance(x, str) or not x for x in excluded):
            errors.append('invalid saved board identity exclusions')
        elif set(excluded) & set(boards): errors.append('board identity overlaps saved exclusions')
    for source in identity_sources:
        try:
            found = read_excluded_ids([source])
            overlap_ids = sorted(set(boards) & found)
            report['identity_sources'].append({'path': str(source), 'identities': len(found), 'overlap': len(overlap_ids),
                                               'sample_ids': [boards[x] for x in overlap_ids]})
            if not found: warnings.append(f'identity source has no usable IDs: {source}')
            if overlap_ids: errors.append(f'identity overlap with {source}')
        except (OSError, ValueError, TypeError) as exc:
            warnings.append(f'identity source unavailable: {source}: {exc}')
    def stats(values):
        return {'min': min(values), 'median': statistics.median(values), 'max': max(values)} if values else None
    report.update(status='invalid' if errors else 'valid', category_counts=dict(counts),
                  image_width=stats([x for x,y in sizes]), image_height=stats([y for x,y in sizes]),
                  rows=stats([x for x,y in dimensions]), columns=stats([y for x,y in dimensions]),
                  pitch_x=stats([x for x,y in pitches]), pitch_y=stats([y for x,y in pitches]),
                  tile_counts=stats(tile_counts), single_tile=sum(n == 1 for n in tile_counts),
                  multi_tile=sum(n > 1 for n in tile_counts),
                  tile_distribution_by_category={cat: dict(Counter(str(s['tile_count']) for s in report['samples'] if s['category'] == cat)) for cat in CATEGORIES},
                  exterior_margins={side: {unit: stats([v[unit] for v in values]) for unit in ('pixels', 'cells')} for side,values in margins.items()})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset'); parser.add_argument('--tile', type=int, default=384)
    parser.add_argument('--overlap', type=int, default=96); parser.add_argument('--padding', type=int, default=0)
    parser.add_argument('--identity-source', action='append', default=[]); parser.add_argument('--report')
    args = parser.parse_args()
    report = validate(args.dataset, tile=args.tile, overlap=args.overlap, padding=args.padding, identity_sources=args.identity_source)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        with Path(args.report).open('x', encoding='utf-8') as handle: handle.write(text + '\n')
    print(text)
    raise SystemExit(1 if report['errors'] else 0)


if __name__ == '__main__': main()
