"""Distribution and performance analysis of saved detection datasets."""
from collections import Counter, defaultdict
import colorsys
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
from synthetic_scenes.color.hex import hex_relative_luminance, hex_contrast_ratio, mix_rgb
from .seeding import sample_attempt_seed
from .config_identity import GENERATOR_REVISION
from .yolo import YOLO_CLASSES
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


def _finish(fig):
    fig.tight_layout(); plt.show()



def _valid(value):
    return type(value) in (int, float) and math.isfinite(value)


def capture_scale(record):
    if record.get('augmentation_enabled') is False:
        return (1., 1.)
    scale = (record.get('augmentation') or {}).get('actual_scale')
    if isinstance(scale, (list, tuple)) and len(scale) == 2 and all(_valid(x) and x > 0 for x in scale):
        return tuple(scale)
    return None


def effective_geometry(record, board, x_field, y_field):
    scale = capture_scale(record)
    x, y = board.get(x_field), board.get(y_field)
    if scale and _valid(x) and _valid(y) and x > 0 and y > 0:
        return min(x * scale[0], y * scale[1])
    return None


def fixed_bins(values, width):
    counts = Counter(math.floor(x / width) for x in values if _valid(x))
    return sorted((i * width, (i + 1) * width, count) for i, count in counts.items())


def _categorical(ax, title, values, population):
    values = list(values)
    counts = Counter(str(v) for v in values if v is not None)
    n = sum(counts.values())
    ax.set(title=f'{title} (n={n} {population}; missing={len(values)-n})',
           ylabel='% of available '+population)
    if not n:
        ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center'); return
    keys = sorted(counts)
    ax.bar(keys, [100 * counts[k] / n for k in keys])
    ax.tick_params(axis='x', labelrotation=35, labelsize=8)


def _distribution(ax, title, values, width, population, xlabel, *, endpoint=None):
    values = list(values)
    bins = fixed_bins(values, width)
    n = sum(count for _, _, count in bins)
    ax.set(title=f'{title}\n(n={n} {population}; missing={len(values)-n})',
           xlabel=xlabel, ylabel='% of available '+population)
    if not bins:
        ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center'); return
    # Plot at numerical bin positions so unoccupied intervals keep their width.
    widths = [width/3 if endpoint is not None and low == endpoint else width
              for low, _, _ in bins]
    ax.bar([low for low, _, _ in bins], [100*count/n for _, _, count in bins],
           width=widths, align='edge', edgecolor='white')
    if endpoint is not None:
        lows = list(range(0, endpoint, width))
        ax.set_xticks([low+width/2 for low in lows] + [endpoint+width/6],
                      [f'{low}–<{low+width}' for low in lows] + [f'{endpoint}%'],
                      rotation=40, ha='right', fontsize=8)
        ax.set_xlim(0, endpoint+width/2)
    else:
        step = max(1, math.ceil(len(bins) / 8))
        indices = sorted(set(range(0, len(bins), step)) | {len(bins)-1})
        ax.set_xticks([bins[i][0]+width/2 for i in indices],
                      [f'{bins[i][0]:g}–<{bins[i][1]:g}' for i in indices],
                      rotation=40, ha='right', fontsize=8)
    ax.set_xlabel(xlabel + ' (bin ranges)')


def _summary(title, values):
    values = sorted(x for x in values if _valid(x))
    def q(f):
        if not values: return None
        pos = (len(values)-1)*f; lo = math.floor(pos); hi = math.ceil(pos)
        return values[lo] + (values[hi]-values[lo])*(pos-lo)
    return (title, len(values), q(0), q(.05), q(.5), q(.95), q(1))


def plot_scene_composition(metadata, statistics, records):
    desktop = [r for r in records if r.get('scene_mode') == 'desktop']
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    _categorical(axes[0,0], 'Scene mode', [r.get('scene_mode') for r in records], 'images')
    _categorical(axes[0,1], 'Positive / negative', [('negative' if r['negative'] else 'positive') if type(r.get('negative')) is bool else None for r in records], 'images')
    _categorical(axes[1,0], 'Board count', [r.get('board_count') for r in desktop], 'desktop scenes')
    _categorical(axes[1,1], 'Background application count', [len(r['desktop']['applications']) if isinstance(r.get('desktop'), dict) and isinstance(r['desktop'].get('applications'), list) else None for r in desktop], 'desktop scenes')
    _finish(fig)


def plot_board_geometry(records):
    boards = [(r,b) for r in records for b in r.get('boards', [])]
    dims = [(b['rows'], b['columns']) for _,b in boards if type(b.get('rows')) is int and type(b.get('columns')) is int and b['rows'] > 0 and b['columns'] > 0]
    missing_dims = len(boards) - len(dims)
    cells = [effective_geometry(r,b,'cell_width','cell_height') for r,b in boards]
    pitches = [effective_geometry(r,b,'pitch_x','pitch_y') for r,b in boards]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    _distribution(axes[0,0], 'Rows', [b.get('rows') if type(b.get('rows')) is int and b['rows'] > 0 else None for _,b in boards], 5, 'boards', 'Rows')
    _distribution(axes[0,1], 'Columns', [b.get('columns') if type(b.get('columns')) is int and b['columns'] > 0 else None for _,b in boards], 5, 'boards', 'Columns')
    ratios = [y/x for x,y in dims]
    ax=axes[0,2]; ax.set(title=f'Aspect ratio\n(n={len(ratios)} boards; missing={missing_dims})', xlabel='Columns / rows', ylabel='% of boards', xscale='log')
    if ratios:
        lo=math.floor(math.log2(min(ratios))*4); hi=math.ceil(math.log2(max(ratios))*4); hi=max(hi,lo+1)
        edges=[2**(i/4) for i in range(lo,hi+1)]; ax.hist(ratios,bins=edges,weights=[100/len(ratios)]*len(ratios)); ax.axvline(1,color='gray',linestyle='--')
        low = min(-2, math.floor(math.log2(min(ratios))))
        high = max(2, math.ceil(math.log2(max(ratios))))
        ax.set_xlim(2**low, 2**high)
        ax.set_xticks([2**i for i in range(low, high+1)], [f'{2**i:g}' for i in range(low, high+1)])
    else: ax.text(.5,.5,'Unavailable',transform=ax.transAxes,ha='center')
    _distribution(axes[1,0], 'Effective cell size', cells, 5, 'boards', 'Pixels')
    _distribution(axes[1,1], 'Effective grid pitch', pitches, 5, 'boards', 'Pixels')
    pairs=[(b['rows']*b['columns'], v) for (_,b),v in zip(boards,cells) if v is not None and type(b.get('rows')) is int and type(b.get('columns')) is int and b['rows']>0 and b['columns']>0]
    if pairs: axes[1,2].scatter(*zip(*pairs),s=12,alpha=.5)
    else: axes[1,2].text(.5,.5,'Unavailable',transform=axes[1,2].transAxes,ha='center')
    axes[1,2].set(title=f'Board size vs cell size\n(n={len(pairs)} boards; missing={len(boards)-len(pairs)})',xscale='log',xlabel='Total cells',ylabel='Effective cell size (px)')
    _finish(fig)
    show_table('Geometry summary (aspect ratio; size and pitch in pixels)', ('Measurement','Boards','Minimum','P5','Median','P95','Maximum'), [_summary('Aspect ratio',ratios),_summary('Cell size',cells),_summary('Grid pitch',pitches)])
    fig, axes=plt.subplots(1,2,figsize=(12,4.5))
    pairs=[(x//10,y//10) for x,y in dims]
    if pairs:
        ys=sorted({p[0] for p in pairs}); xs=sorted({p[1] for p in pairs}); counts=Counter(pairs)
        data=[[100*counts[(y,x)]/len(pairs) for x in xs] for y in ys]
        im=axes[0].imshow(data,aspect='auto',origin='lower'); fig.colorbar(im,ax=axes[0],label='% of boards')
        axes[0].set_xticks(range(len(xs)),[f'{x*10}–{x*10+9}' for x in xs],rotation=45,ha='right',fontsize=7)
        axes[0].set_yticks(range(len(ys)),[f'{y*10}–{y*10+9}' for y in ys],fontsize=7)
    else: axes[0].text(.5,.5,'Unavailable',transform=axes[0].transAxes,ha='center')
    axes[0].set(title=f'Rows vs columns\n(n={len(pairs)} boards; missing={len(boards)-len(pairs)})',xlabel='Columns (10-cell groups)',ylabel='Rows (10-cell groups)')
    styles, pitch_bins, rows, totals = style_pitch_data(boards, pitches)
    if pitch_bins:
        im=axes[1].imshow(rows,aspect='auto',origin='lower',vmin=0,vmax=100)
        fig.colorbar(im,ax=axes[1],label='% within style')
        axes[1].set_xticks(range(len(pitch_bins)),[f'{x*5}–<{x*5+5}' for x in pitch_bins],rotation=45,ha='right',fontsize=7)
    else: axes[1].text(.5,.5,'No pitch observations',transform=axes[1].transAxes,ha='center')
    if styles:
        axes[1].set_yticks(range(len(styles)),[f'{style} (n={totals[style]})' if totals[style] else f'{style} (unavailable)' for style in styles],fontsize=8)
    axes[1].set(title=f'Style vs pitch\n(n={sum(totals.values())} boards; missing={len(boards)-sum(totals.values())})',xlabel='Pitch (5 px groups)',ylabel='Style')
    _finish(fig)


def style_pitch_data(boards, pitches):
    """Percentages within each observed style; missing-pitch rows stay unavailable."""
    styles=sorted({str(b['style']) for _,b in boards if b.get('style')})
    pairs=[(str(b['style']), math.floor(pitch/5)) for (_,b),pitch in zip(boards,pitches)
           if b.get('style') and pitch is not None]
    bins=sorted({pitch for _,pitch in pairs}); counts=Counter(pairs)
    totals=Counter(style for style,_ in pairs)
    rows=[[100*counts[(style,pitch)]/totals[style] if totals[style] else float('nan')
           for pitch in bins] for style in styles]
    return styles, bins, rows, totals


def plot_gameplay(records):
    boards=[b for r in records for b in r.get('boards',[])]
    density=[b['mine_count']/(b['rows']*b['columns']) for b in boards if type(b.get('mine_count')) is int and type(b.get('rows')) is int and type(b.get('columns')) is int and b['rows']>0 and b['columns']>0]
    fig, axes=plt.subplots(1,3,figsize=(13,4))
    _categorical(axes[0],'Game status',[b.get('status') for b in boards],'boards')
    _distribution(axes[1],'Sampled progress (%)',[100*b['progress'] if _valid(b.get('progress')) and 0 <= b['progress'] <= 1 else None for b in boards],10,'boards','Progress (%)', endpoint=100)
    _distribution(axes[2],'Mine density (%)',[100*x for x in density] + [None]*(len(boards)-len(density)),5,'boards','Mines / cells (%)')
    _finish(fig)


def font_frequencies(families):
    counts=Counter(family for family in families if isinstance(family, str) and family)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def plot_visual_appearance(records):
    boards=[b for r in records for b in r.get('boards',[])]
    sampled=[(b.get('sampling') or {}).get('appearance') or {} for b in boards]
    families=[(b.get('resolved_appearance') or {}).get('font_family') for b in boards]
    frequencies=font_frequencies(families); valid=sum(count for _,count in frequencies)
    fig,axes=plt.subplots(2,2,figsize=(11,7.5))
    for ax,title,vals in zip(axes.flat[:3],['Rendering style','Appearance mode (sampled)','Color mode (sampled)'],[[b.get('style') for b in boards],[x.get('appearance_mode') for x in sampled],[x.get('color_mode') for x in sampled]]): _categorical(ax,title,vals,'boards')
    ax=axes[1,1]
    ax.set(title=f'Font families: {len(frequencies)} distinct\n(n={valid} assignments; missing={len(families)-valid})',xlabel='Font family rank',ylabel='% of observed assignments')
    if frequencies: ax.plot(range(1,len(frequencies)+1),[100*count/valid for _,count in frequencies],linewidth=1)
    else: ax.text(.5,.5,'Unavailable',transform=ax.transAxes,ha='center')
    _finish(fig)
    print(f'Distinct observed font families: {len(frequencies)}; valid: {valid}; unavailable: {len(families)-valid} boards.')
    colors=color_observations(records)
    ratios=[hex_contrast_ratio(x['covered'],x['revealed']) if x['covered'] and x['revealed'] else None for x in colors]
    fig,ax=plt.subplots(figsize=(6,4)); _distribution(ax,'Covered / revealed contrast',ratios,1,'boards','Contrast ratio'); _finish(fig)


def capture_distributions(records):
    status=Counter(); applied=Counter(); jpeg=Counter(); scales=[]
    for r in records:
        scale=capture_scale(r); aug=r.get('augmentation') or {}
        if scale is None: status[None]+=1
        elif scale == (1.,1.): status['native']+=1; scales.extend(scale)
        else:
            status['resized']+=1; scales.extend(scale)
            if aug.get('resampling') is not None: applied[str(aug['resampling'])]+=1
        if r.get('augmentation_enabled') is False: jpeg['no JPEG']+=1
        elif 'jpeg_quality' in aug: jpeg[str(aug['jpeg_quality']) if aug['jpeg_quality'] is not None else 'no JPEG']+=1
    return status, applied, jpeg, scales


def plot_capture_quality(metadata, records):
    status,applied,jpeg,scales=capture_distributions(records)
    scope=metadata.get('sampling_scope', {})
    capture=scope.get('policy', {}).get('capture', scope.get('capture', {}))
    show_table('Saved capture configuration',('Setting','Value'), [('augment', metadata.get('augment', 'unavailable'))] + list(capture.items()))
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    _distribution(axes[0,0],'Actual per-axis scale',scales + [None]*(2*(len(records)-len(scales)//2)),.1,'axis measurements','Scale')
    for ax,title,counts,pop,total in [(axes[0,1],'Native / resized',status,'images',len(records)), (axes[1,0],'Applied resampling',applied,'resized images',status['resized']), (axes[1,1],'JPEG quality',jpeg,'images',len(records))]:
        values = [k for k,v in counts.items() for _ in range(v)]
        values.extend([None] * (total - len(values)))
        _categorical(ax,title,values,pop)
    _finish(fig)


def collect_box_areas(records, root):
    areas={name: [] for name in YOLO_CLASSES}
    for record in records:
        label=record.get('label')
        if not isinstance(label, str): continue
        path=Path(root)/label
        if not path.is_file(): continue
        for line in path.read_text().splitlines():
            fields=line.split()
            if len(fields)!=5: continue
            try: cls,_,_,w,h=map(float,fields)
            except ValueError: continue
            if math.isfinite(cls) and cls.is_integer() and 0<=int(cls)<len(YOLO_CLASSES) and _valid(w) and _valid(h) and w>0 and h>0:
                areas[YOLO_CLASSES[int(cls)]].append(w*h)
    return areas


def plot_detection_objects(records, root):
    areas=collect_box_areas(records,root)
    missing_labels=sum(not isinstance(r.get('label'), str) or not (Path(root)/r['label']).is_file() for r in records)
    print(f'Label files unavailable: {missing_labels} of {len(records)} images; class counts cover available files.')
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(list(areas),[len(v) for v in areas.values()]); ax.set(title=f'Detection instances (n={sum(map(len, areas.values()))} boxes)',ylabel='Bounding boxes'); ax.tick_params(axis='x',rotation=35); _finish(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7.5))
    all_values=[value for values in areas.values() for value in values]
    if all_values:
        lo=math.floor(math.log10(min(all_values))); hi=max(lo+1,math.ceil(math.log10(max(all_values))))
        edges=[10**(i/4) for i in range(lo*4,hi*4+1)]
        limits=(edges[0], edges[-1])
    for ax,(name,values) in zip(axes.flat,areas.items()):
        ax.set(title=f'{name} (n={len(values)} boxes)',xscale='log',xlabel='Normalized area',ylabel='% of class boxes')
        if all_values:
            ax.set_xlim(*limits)
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
        if values: ax.hist(values,bins=edges,weights=[100/len(values)]*len(values))
        else: ax.text(.5,.5,'No observed boxes',transform=ax.transAxes,ha='center')
    _finish(fig)
    fig,ax=plt.subplots(figsize=(8,4)); observed=[(k,v) for k,v in areas.items() if v]
    if observed:
        ax.boxplot([v for _,v in observed], positions=[list(areas).index(k)+1 for k,_ in observed], vert=False)
        ax.set_yticks(range(1, len(areas)+1), [f'{k} (n={len(v)})' if v else f'{k} (n=0)' for k,v in areas.items()])
        ax.set_xscale('log')
    else: ax.text(.5,.5,'No observed bounding boxes',transform=ax.transAxes,ha='center')
    ax.set(title='Normalized box areas by class',xlabel='Area / image area'); _finish(fig)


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


def load_timing(root):
    """Load saved timing observations, or return an empty list for older datasets."""
    path = Path(root) / 'timing.jsonl'
    if not path.is_file():
        return []
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def duration_values(timing):
    return [row['processing_seconds'] for row in timing
            if _valid(row.get('processing_seconds')) and row['processing_seconds'] >= 0]


def duration_summary(timing):
    values = sorted(duration_values(timing))
    if not values:
        return None
    def quantile(fraction):
        position = (len(values)-1)*fraction
        low, high = math.floor(position), math.ceil(position)
        return values[low] + (values[high]-values[low])*(position-low)
    return {'count': len(values), 'mean': sum(values)/len(values), 'median': quantile(.5),
            'p95': quantile(.95), 'p99': quantile(.99), 'max': values[-1]}


def worker_time_utilization(timing, workers, wall_time):
    durations = duration_values(timing)
    if not durations or type(workers) is not int or workers <= 0 or not _valid(wall_time) or wall_time <= 0:
        return None
    return sum(durations)/(workers*wall_time)


def show_performance_summary(metadata, statistics, timing):
    performance = statistics.get('performance', {})
    wall = performance.get('overall_generation_seconds')
    accepted = performance.get('accepted_image_count')
    if accepted is None:
        accepted = statistics.get('accepted', {}).get('overall', {}).get('totals', {}).get('images')
    throughput = performance.get('overall_images_per_second')
    if throughput is None and _valid(accepted) and _valid(wall) and wall > 0:
        throughput = accepted/wall
    workers = metadata.get('workers')
    summary = duration_summary(timing)
    def fmt(value, spec=''):
        return 'unavailable' if value is None else format(value, spec)
    show_table('Generation performance', ('Measure', 'Value'), [
        ('Accepted images', fmt(accepted, ',')),
        ('Overall wall time (s)', fmt(wall, '.2f')),
        ('Overall throughput (images/s)', fmt(throughput, '.2f')),
        ('Configured workers', fmt(workers)),
        ('Estimated worker-time utilization', fmt(worker_time_utilization(timing, workers, wall), '.1%')),
        ('Recorded processing durations', fmt(summary['count'] if summary else 0, ',')),
        *[(f'Processing duration {label} (s)', fmt(summary[key] if summary else None, '.3f'))
          for key, label in (('mean', 'mean'), ('median', 'median'), ('p95', 'P95'), ('p99', 'P99'), ('max', 'max'))],
    ])
    print('Worker-time utilization = recorded processing seconds / (workers × overall wall seconds); it is not CPU utilization. Missing per-image timings lower the estimate.')


def show_processing_breakdown(timing):
    rows = [r for r in timing if _valid(r.get('processing_seconds')) and r['processing_seconds'] >= 0]
    phased = [r for r in rows if isinstance(r.get('phases_seconds'), dict) and r['phases_seconds']]
    if not phased:
        print('Processing phase timings are unavailable.'); return
    breakdown = processing_breakdown(phased)
    show_table('Aggregate worker processing time', ('Phase', 'Seconds', 'Share'),
               [(name, round(value, 2), f'{fraction:.1%}' if fraction is not None else 'unavailable')
                for name, value, fraction in breakdown])
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.barh([name for name, _, _ in breakdown], [value for _, value, _ in breakdown])
    ax.set(title=f'Processing phases (n={len(phased)} images)', xlabel='Aggregate worker-seconds')
    _finish(fig)
    print(f'Phase timings available for {len(phased)} of {len(rows)} recorded durations. Worker time includes retries and can exceed wall time.')


def completion_progress(timing, records, sample_wall=None):
    """Build fixed wall-time buckets and cumulative observations in elapsed-time order."""
    by_image = {r.get('image'): r for r in records if r.get('image') is not None}
    rows = [(r['elapsed_seconds'], by_image.get(r.get('image'), {}).get('split'))
            for r in timing if _valid(r.get('elapsed_seconds')) and r['elapsed_seconds'] >= 0]
    rows.sort(key=lambda row: row[0])
    if not rows:
        return [], [], [], []
    end = max(rows[-1][0], sample_wall if _valid(sample_wall) and sample_wall > 0 else 0)
    cumulative = [(0., 0)] + [(elapsed, index) for index, (elapsed, _) in enumerate(rows, 1)]
    if end > rows[-1][0]:
        cumulative.append((end, len(rows)))
    if end <= 0:
        return [], cumulative, [], rows
    # Thirty equal wall-time buckets bound visual density and include idle intervals.
    count = 30
    width = end/count
    buckets = [0]*count
    for elapsed, _ in rows:
        buckets[min(count-1, int(elapsed/width))] += 1
    rolling = [((i+.5)*width, n/width) for i, n in enumerate(buckets)]
    splits = [split for _, split in rows]
    boundaries = []
    # A label is meaningful as a boundary only when each split forms one contiguous block.
    runs = [split for i, split in enumerate(splits) if i == 0 or split != splits[i-1]]
    if None not in runs and len(runs) == len(set(runs)):
        boundaries = [(rows[i][0], splits[i]) for i in range(1, len(rows)) if splits[i] != splits[i-1]]
    return rolling, cumulative, boundaries, rows


def show_throughput_progress(statistics, timing, records):
    performance = statistics.get('performance', {})
    sample_wall = performance.get('sample_generation_export_seconds')
    rolling, cumulative, boundaries, rows = completion_progress(timing, records, sample_wall)
    if not rows:
        print('Completion wall-time observations are unavailable.'); return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if rolling:
        axes[0].plot(*zip(*rolling), label='30 wall-time buckets')
    else:
        axes[0].text(.5, .5, 'Throughput unavailable', transform=axes[0].transAxes, ha='center')
    overall_rate = performance.get('overall_images_per_second')
    if _valid(overall_rate) and overall_rate >= 0:
        axes[0].axhline(overall_rate, color='gray', linestyle='--', label='Overall average (includes setup)')
    axes[0].set(title=f'Completion throughput (n={len(rows)} images)', xlabel='Sampling/export wall time (s)', ylabel='Completed images / s')
    if axes[0].get_legend_handles_labels()[0]: axes[0].legend(fontsize=8)
    axes[1].step(*zip(*cumulative), where='post', label='Recorded completions')
    end = cumulative[-1][0]
    if end > 0:
        axes[1].plot([0, end], [0, len(rows)], '--', color='gray', label='Constant recorded average')
    axes[1].set(title='Cumulative completions', xlabel='Sampling/export wall time (s)', ylabel='Completed images')
    axes[1].legend(fontsize=8)
    for elapsed, split in boundaries:
        for ax in axes:
            ax.axvline(elapsed, color='gray', linestyle=':', linewidth=.8)
        axes[1].annotate(str(split), (elapsed, 1), xycoords=('data', 'axes fraction'),
                         xytext=(3, -3), textcoords='offset points', va='top', fontsize=8)
    _finish(fig)
    print(f'Completion times cover {len(rows)} of {len(records)} manifest images. The clock starts at sampling/export; the overall average also includes setup. Split markers indicate the first recorded completion of each subsequent split.')


def resolution_duration_data(timing, records, field):
    by_image = {r.get('image'): r for r in records if r.get('image') is not None}
    pairs = []
    for entry in timing:
        duration = entry.get('processing_seconds')
        size = by_image.get(entry.get('image'), {}).get(field)
        if (_valid(duration) and duration >= 0 and isinstance(size, (list, tuple)) and len(size) == 2
                and all(_valid(x) and x > 0 for x in size)):
            pairs.append((size[0]*size[1]/1e6, duration))
    return pairs


def scene_duration_groups(timing, records):
    by_image = {r.get('image'): r for r in records if r.get('image') is not None}
    groups = defaultdict(list)
    for entry in timing:
        duration = entry.get('processing_seconds')
        if not _valid(duration) or duration < 0:
            continue
        record = by_image.get(entry.get('image'), {})
        mode, count = record.get('scene_mode'), record.get('board_count')
        if mode == 'desktop':
            label = f'Desktop ({count} {"board" if count == 1 else "boards"})' if type(count) is int else 'Desktop (board count unavailable)'
        elif mode in ('game', 'grid'):
            label = f'Standalone {mode}'
        else:
            label = str(mode) if mode is not None else 'Scene unavailable'
        groups[label].append(duration)
    return dict(sorted(groups.items()))


def plot_duration_histogram(ax, timing):
    values = duration_values(timing)
    summary = duration_summary(timing)
    ax.set(title=f'Processing duration (n={len(values)} images)', xlabel='Duration (ms)', ylabel='% of images')
    if not values:
        ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center'); return
    milliseconds = [1000*value for value in values]
    ax.hist(milliseconds, bins=min(50, max(5, int(math.sqrt(len(values))))),
            weights=[100/len(values)]*len(values), edgecolor='white')
    for key, label, color in (('median', 'Median', 'C1'), ('p95', 'P95', 'C2'), ('p99', 'P99', 'C3')):
        ax.axvline(summary[key]*1000, color=color, linestyle='--', label=label)
    ax.legend(fontsize=8)


def show_processing_characteristics(timing, records):
    if not duration_values(timing):
        print('Per-image processing durations are unavailable.'); return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    plot_duration_histogram(axes[0], timing)
    for ax, field, label in zip(axes[1:], ('native_size', 'final_size'), ('Native', 'Exported')):
        pairs = resolution_duration_data(timing, records, field)
        if pairs:
            ax.scatter(*zip(*pairs), s=8, alpha=.35, rasterized=True)
            fit = linear_fit(pairs)
            if fit:
                slope, intercept, r2, low, high = fit
                ax.plot([low, high], [slope*low+intercept, slope*high+intercept], color='C1',
                        label=f'Linear fit (R²={r2:.3f})' if r2 is not None else 'Linear fit (R² unavailable)')
                ax.legend(fontsize=8)
        else: ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center')
        ax.set(title=f'{label} resolution vs duration\n(n={len(pairs)} images)', xlabel=f'{label} megapixels', ylabel='Processing duration (s)')
    _finish(fig)
    print('Resolution relationships are descriptive and do not establish causation.')
    groups = scene_duration_groups(timing, records)
    if not groups:
        print('Scene duration categories are unavailable.'); return
    fig, ax = plt.subplots(figsize=(9, max(3, min(7, .45*len(groups)+1.5))))
    ax.boxplot(list(groups.values()), vert=False, showfliers=True,
               tick_labels=[f'{label} (n={len(values)})' for label, values in groups.items()])
    ax.set(title='Processing duration by scene', xlabel='Processing duration (s)')
    _finish(fig)


def show_rejection_diagnostics(metadata, statistics, records, *, rejected_seed_limit=10):
    attempts = statistics.get('attempts', {})
    overall = attempts.get('overall', {})
    def fmt(value, spec=''):
        return 'unavailable' if value is None else format(value, spec)
    rows = [('Overall', overall)] + [(label, attempts.get('splits', {}).get(split, {}))
                                      for split, label in (('train', 'Train'), ('val', 'Validation'), ('test', 'Test'))]
    show_table('Complete scene attempts', ('Split', 'Accepted', 'Rejected', 'Acceptance rate'),
               [(name, fmt(x.get('accepted'), ','), fmt(x.get('rejected'), ','),
                 fmt(x['accepted']/x['attempted'] if x.get('attempted') and x.get('accepted') is not None else None, '.2%')) for name, x in rows])
    reasons = overall.get('rejection_reasons')
    if overall.get('rejected') == 0: print('Rejection reasons: no attempts were rejected.')
    elif isinstance(reasons, dict) and reasons: show_table('Rejection reasons', ('Reason', 'Count'), sorted(reasons.items()))
    else: print('Rejection reasons: unavailable.')
    show_rejected_seeds(metadata, records, limit=rejected_seed_limit)


def show_generation_performance(metadata, statistics, records, root, *, rejected_seed_limit=10):
    """Show the complete saved-data report for existing callers."""
    timing = load_timing(root)
    show_performance_summary(metadata, statistics, timing)
    show_processing_breakdown(timing)
    show_throughput_progress(statistics, timing, records)
    show_processing_characteristics(timing, records)
    show_rejection_diagnostics(metadata, statistics, records, rejected_seed_limit=rejected_seed_limit)
