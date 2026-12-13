"""Small, read-only adapters for notebook views of saved ProtoNet artifacts."""

from html import escape


def html_table(headers, rows):
    def cell(value):
        if value is None:
            return 'Unavailable'
        if isinstance(value, float):
            return f'{value:.4f}'
        return str(value)
    head = ''.join(f'<th>{escape(str(value))}</th>' for value in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(cell(value))}</td>' for value in row) + '</tr>' for row in rows)
    return f'<div style="overflow:auto"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def prototype_history_rows(history):
    """Return saved epoch diagnostics; missing fields remain unavailable (None)."""
    rows = []
    for row in history:
        train = row.get('train', {})
        p = train.get('prototype')
        if not isinstance(p, dict):
            continue
        losses = p.get('losses', {})
        result = {'epoch': row.get('epoch'), 'phase': p.get('phase'),
                  'supervision_strategy': p.get('supervision_strategy', 'sampled_pairs'),
                  'weighted_objective': p.get('optimization_objective', {}).get('mean'),
                  'classification_loss': train.get('classification_mean_loss'),
                  'validation_loss': row.get('validation', {}).get('mean_loss'),
                  'assisted_boards': p.get('assisted_boards'), 'predicted_boards': p.get('predicted_boards'),
                  'group_removed': p.get('group_removed'), 'singleton': p.get('singleton'),
                  'dropped_count': p.get('dropped_count'), 'incorrect_digit_added': p.get('incorrect_digit_added'),
                  'blank_contaminated': p.get('blank_contaminated'), 'blank_usable_boards': p.get('blank_usable_boards'),
                  'digit_comparison_cells': p.get('digit_comparison_cells'),
                  'blank_comparison_cells': p.get('blank_comparison_cells'),
                  'valid_cells': train.get('supervised_cells'),
                  'all_blank_eligible_boards': p.get('all_blank_eligible_boards'),
                  'all_blank_affected_cells': p.get('all_blank_affected_cells'), 'all_blank_bias': p.get('all_blank_bias')}
        for name in ('content', 'pass1_surface', 'pass2_surface', 'local_surface', 'relation', 'metric', 'cell_relation', 'consistency'):
            result[name] = losses.get(name, {}).get('mean')
        for name in ('relation', 'cell_relation', 'consistency'):
            for field in ('count', 'positive_count', 'negative_count'):
                result[f'{name}_{field}'] = losses.get(name, {}).get(field)
        rows.append(result)
    return rows


def prototype_evaluation_report(result, split):
    """Read an existing report only; return None when diagnostics were not saved."""
    return result.reports.get(split, {}).get('prototype_diagnostics')


def prototype_evaluation_tables(proto):
    """Build display tables from a saved diagnostic report, with no model access."""
    from .labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES

    def percent(value):
        return 'Unavailable' if value is None else f'{value:.2%}'

    tables = []
    stages = proto.get('stages', {})
    tables.append(('Recognition stages', ('Stage', 'Surface accuracy', 'Content accuracy', 'Visible accuracy',
                                          'Exact-board accuracy', 'Invalid mass'), [
        (stage, percent(item.get('surface', {}).get('accuracy')), percent(item.get('content', {}).get('accuracy')),
         percent(item.get('visible', {}).get('accuracy')), percent(item.get('exact_board_accuracy')),
         item.get('mean_invalid_mass')) for stage, item in stages.items()]))
    for stage, item in stages.items():
        for kind, labels in (('surface', SURFACE_CLASSES), ('content', CONTENT_CLASSES), ('visible', VISIBLE_CLASSES)):
            metrics = item.get(kind, {})
            recalls = metrics.get('per_class_recall', {})
            tables.append((f'{stage} · {kind} recall', ('Class', 'Recall'),
                           [(name, percent(recalls.get(name))) for name in labels]))
            matrix = metrics.get('confusion')
            if matrix is not None:
                tables.append((f'{stage} · {kind} confusion (true rows, predicted columns)',
                               ('True / predicted', *labels), [(label, *row) for label, row in zip(labels, matrix)]))
            else:
                tables.append((f'{stage} · {kind} confusion', ('Measure', 'Value'), [('Matrix', None)]))
    for title, key in (('Transitions: corrected, corrupted and high-confidence errors', 'transitions'),
                       ('Reference counts and purity', 'reference'), ('Blank candidate selection', 'blank_candidates'),
                       ('Prototype rejection', 'prototypes'), ('Blank comparison coverage', 'blank_comparison_coverage'),
                       ('All-blank prior', 'all_blank_prior')):
        value = proto.get(key)
        tables.append((title, ('Measure', 'Saved values'), list(value.items()) if value is not None else [('Unavailable', None)]))
    tables.append(('Other coverage', ('Measure', 'Value'), [
        ('Digit comparison coverage', percent(proto.get('digit_comparison_coverage'))),
        ('Unassigned blank cells', proto.get('unassigned_blank_cells'))]))
    for dimension, groups in proto.get('groups', {}).items():
        rows = [(name, item.get('boards'), *(percent(item.get('stages', {}).get(stage, {}).get('visible', {}).get('accuracy'))
                  for stage in ('local', 'pass1', 'final')), item.get('transitions', {}).get('local_to_pass1'),
                 item.get('transitions', {}).get('pass1_to_final'), item.get('blank_comparison_coverage'))
                for name, item in sorted(groups.items())]
        tables.append((f'Grouped by {dimension}', ('Group', 'Boards', 'Local visible', 'Pass 1 visible', 'Final visible',
                                                    'Local → Pass 1', 'Pass 1 → final', 'Blank comparison coverage'), rows))
    return tables
