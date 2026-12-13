"""Persistable diagnostics from one ordinary ProtoNet evaluation forward.

All masks used by the model are captured before diagnostic ground truth is read.
Arrays are packed in the same order as the standard saved predictions.
"""

import numpy as np
import torch

from .decoding import decode_visible
from .labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES
from .models.dual_head import DualHeadOutput


STAGES = ('local', 'pass1', 'final')


class PrototypeCollector:
    def __init__(self):
        self.output = None
        self.boards = {}

    def hook(self, module, args, output):
        self.output = output
        self.threshold = module.reference_threshold

    def __call__(self, batch, details):
        output = self.output
        if output is None:
            raise ValueError('Missing ProtoNet evaluation forward')
        fields = {}
        for stage, logits in zip(STAGES, (output.local_surface_logits, output.pass1_surface_logits, output.surface_logits)):
            decoded = decode_visible(DualHeadOutput(logits, output.content_logits))
            confidence = decoded.conditional_visible_probabilities.max(dim=1).values
            for name, value in (('visible_pred', decoded.visible_predictions), ('surface_pred', logits.argmax(-1)),
                                ('confidence', confidence), ('invalid_mass', decoded.invalid_mass)):
                fields[f'{stage}_{name}'] = value.detach().cpu().numpy()
        for name, value in (('digit_reference', output.reference_mask),
                            ('digit_comparison', output.comparison_available),
                            ('blank_unrevealed_reference', output.blank_reference_mask[:, 0]),
                            ('blank_revealed_reference', output.blank_reference_mask[:, 1]),
                            ('blank_unrevealed_comparison', output.blank_comparison_available[:, 0]),
                            ('blank_revealed_comparison', output.blank_comparison_available[:, 1])):
            fields[name] = value.detach().cpu().numpy()
        valid = batch.extraction_valid.to(output.content_logits.device)
        blank = valid & (output.content_logits.softmax(dim=1)[:, 0] >= self.threshold)
        match = output.matching_logits.sigmoid()
        comparable = blank & output.comparison_available
        for name, value in (
            ('blank_candidate', blank),
            ('blank_candidate_no_digit_comparison', blank & ~output.comparison_available),
            ('blank_candidate_ambiguous', comparable & (match > 1 - self.threshold) & (match < self.threshold)),
            ('blank_unrevealed_candidate', comparable & (match <= 1 - self.threshold)),
            ('blank_revealed_candidate', comparable & (match >= self.threshold)),
        ):
            fields[name] = value.detach().cpu().numpy()
        offsets = batch.board_offsets.tolist()
        for i, metadata in enumerate(batch.metadata):
            start, end = offsets[i:i+2]
            key = str(metadata.sample_id)
            if key in self.boards:
                raise ValueError('Duplicate diagnostic board')
            board = {name: values[start:end].copy() for name, values in fields.items()}
            for group, name in enumerate(('unrevealed', 'revealed')):
                board[f'blank_{name}_available'] = np.full(end-start, bool(output.blank_prototype_available[i, group]), dtype=np.bool_)
                board[f'blank_{name}_rejected'] = np.full(end-start, bool(output.blank_rejected[i, group]), dtype=np.bool_)
            board['prior_active'] = np.full(end-start, bool(output.all_blank_eligible[i]), dtype=np.bool_)
            board['resolution'] = np.full(end-start, int(batch.images.shape[-1]), dtype=np.int16)
            self.boards[key] = board
        self.output = None

    def arrays(self, sample_ids):
        if set(self.boards) != set(sample_ids) or len(self.boards) != len(sample_ids):
            raise ValueError('Diagnostic board identities differ from predictions')
        first = self.boards[sample_ids[0]]
        return {name: np.concatenate([self.boards[sample][name] for sample in sample_ids]) for name in first}


def _ratio(num, den):
    return float(num / den) if den else None


def _classification(true, pred, mask, names):
    matrix = np.zeros((len(names), len(names)), dtype=np.int64)
    np.add.at(matrix, (true[mask], pred[mask]), 1)
    counts = matrix.sum(1)
    return {'accuracy': _ratio(int(matrix.trace()), int(counts.sum())), 'count': int(counts.sum()),
            'confusion': matrix.tolist(),
            'per_class_recall': {name: _ratio(int(matrix[i, i]), int(counts[i])) for i, name in enumerate(names)}}


def summarize_prototype(predictions, arrays, bias, *, high_confidence=0.95):
    """Summarize saved diagnostics.

    Reveal fraction uses all surface-supervised annotations, including cells
    whose extraction failed. Classification and comparison coverage use only
    extraction-valid cells. Candidate rates use predicted-none candidates as
    denominator; cap exclusion rates use confident candidates in each group.
    Reference purity uses extraction-valid, surface-supervised references.
    """
    a = predictions.arrays
    n = len(a['visible_true'])
    required = {f'{stage}_{name}' for stage in STAGES for name in ('visible_pred', 'surface_pred', 'confidence', 'invalid_mass')}
    required |= {'digit_reference', 'digit_comparison', 'blank_unrevealed_reference', 'blank_revealed_reference',
                 'blank_unrevealed_available', 'blank_revealed_available', 'blank_unrevealed_rejected',
                 'blank_revealed_rejected', 'prior_active', 'resolution',
                 'blank_unrevealed_comparison', 'blank_revealed_comparison', 'blank_candidate',
                 'blank_candidate_no_digit_comparison', 'blank_candidate_ambiguous',
                 'blank_unrevealed_candidate', 'blank_revealed_candidate'}
    if set(arrays) != required or any(value.shape != (n,) for value in arrays.values()):
        raise ValueError('Invalid ProtoNet diagnostic arrays')
    for stage in STAGES:
        for name in ('visible_pred', 'surface_pred'):
            value = arrays[f'{stage}_{name}']
            classes = len(VISIBLE_CLASSES) if name == 'visible_pred' else len(SURFACE_CLASSES)
            if value.dtype.kind not in 'iu' or np.any((value < 0) | (value >= classes)):
                raise ValueError('Invalid ProtoNet stage prediction')
        for name in ('confidence', 'invalid_mass'):
            value = arrays[f'{stage}_{name}']
            if not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
                raise ValueError('Invalid ProtoNet stage probability')
    for name in required - {f'{stage}_{name}' for stage in STAGES for name in ('visible_pred', 'surface_pred', 'confidence', 'invalid_mass')} - {'resolution'}:
        if arrays[name].dtype != np.bool_:
            raise ValueError('Invalid ProtoNet diagnostic mask')
    if not np.isfinite(bias) or np.any((arrays['resolution'] < 8) | (arrays['resolution'] > 32)):
        raise ValueError('Invalid ProtoNet bias or extraction resolution')
    valid = a['extraction_valid']
    supervised = valid & a['surface_valid']
    offsets = a['offsets']
    if not np.array_equal(arrays['final_visible_pred'], a['visible_pred']) or not np.array_equal(arrays['final_surface_pred'], a['surface_pred']):
        raise ValueError('Final stage differs from saved predictions')

    def selected_boards(boards):
        mask = np.zeros(n, dtype=np.bool_)
        for i in boards:
            mask[offsets[i]:offsets[i+1]] = True
        return mask

    def summarize(boards):
        board_mask = selected_boards(boards)
        cells = valid & board_mask
        surface_mask = supervised & board_mask
        result = {'boards': len(boards), 'stages': {}, 'transitions': {}}
        u = arrays['blank_unrevealed_comparison'] & cells
        r = arrays['blank_revealed_comparison'] & cells
        count = int(cells.sum())
        result['blank_comparison_coverage'] = {
            'denominator': count,
            'unrevealed_count': int(u.sum()), 'unrevealed_rate': _ratio(int(u.sum()), count),
            'revealed_count': int(r.sum()), 'revealed_rate': _ratio(int(r.sum()), count),
            'either_count': int((u | r).sum()), 'either_rate': _ratio(int((u | r).sum()), count),
        }
        for stage in STAGES:
            visible = arrays[f'{stage}_visible_pred']
            complete = exact = 0
            for i in boards:
                start, end = offsets[i:i+2]
                if valid[start:end].all():
                    complete += 1
                    exact += bool((visible[start:end] == a['visible_true'][start:end]).all())
            result['stages'][stage] = {
                'visible': _classification(a['visible_true'], visible, cells, VISIBLE_CLASSES),
                'surface': _classification(a['surface_true'], arrays[f'{stage}_surface_pred'], surface_mask, SURFACE_CLASSES),
                'content': _classification(a['content_true'], a['content_pred'], cells, CONTENT_CLASSES),
                'exact_board_accuracy': _ratio(exact, complete), 'complete_boards': complete,
                'mean_invalid_mass': float(arrays[f'{stage}_invalid_mass'][cells].mean()) if cells.any() else None,
            }
        for before, after in (('local', 'pass1'), ('pass1', 'final')):
            previous = arrays[f'{before}_visible_pred']
            current = arrays[f'{after}_visible_pred']
            truth = a['visible_true']
            corrected = int((cells & (previous != truth) & (current == truth)).sum())
            corrupted = int((cells & (previous == truth) & (current != truth)).sum())
            result['transitions'][f'{before}_to_{after}'] = {
                'corrected': corrected, 'corrupted': corrupted, 'net_accuracy_improvement': _ratio(corrected-corrupted, int(cells.sum())),
                'high_confidence_errors_before': int((cells & (previous != truth) & (arrays[f'{before}_confidence'] >= high_confidence)).sum()),
                'high_confidence_errors_after': int((cells & (current != truth) & (arrays[f'{after}_confidence'] >= high_confidence)).sum()),
                'unrevealed_as_revealed_empty': int((cells & (truth == 9) & (current == 0)).sum()),
                'revealed_empty_as_unrevealed': int((cells & (truth == 0) & (current == 9)).sum()),
            }
        return result

    boards = list(range(len(offsets)-1))
    groups = {'reveal_fraction': {}, 'board_size': {}, 'extraction_resolution': {}}
    for i in boards:
        start, end = offsets[i:i+2]
        if any(not np.all(arrays[name][start:end] == arrays[name][start]) for name in ('prior_active', 'blank_unrevealed_available', 'blank_revealed_available', 'blank_unrevealed_rejected', 'blank_revealed_rejected', 'resolution')):
            raise ValueError('Inconsistent per-board diagnostic metadata')
        mask = a['surface_valid'][start:end]
        fraction = _ratio(int(((a['surface_true'][start:end] == 1) & mask).sum()), int(mask.sum()))
        reveal = 'unknown' if fraction is None else ('0' if fraction == 0 else '(0, 0.25]' if fraction <= .25 else '(0.25, 0.5]' if fraction <= .5 else '(0.5, 0.75]' if fraction <= .75 else '(0.75, 1]')
        size = int(end-start)
        size_group = '<=81' if size <= 81 else '<=256' if size <= 256 else '>256'
        for key, value in (('reveal_fraction', reveal), ('board_size', size_group), ('extraction_resolution', str(int(arrays['resolution'][start])))):
            groups[key].setdefault(value, []).append(i)
    grouped = {key: {name: summarize(indices) for name, indices in values.items()} for key, values in groups.items()}
    reference = {}
    for name, mask, pure in (
        ('digit', arrays['digit_reference'], (a['content_true'] >= 1) & (a['content_true'] <= 8) & (a['surface_true'] == 1)),
        ('unrevealed_blank', arrays['blank_unrevealed_reference'], (a['content_true'] == 0) & (a['surface_true'] == 0)),
        ('revealed_blank', arrays['blank_revealed_reference'], (a['content_true'] == 0) & (a['surface_true'] == 1))):
        eligible = mask & supervised
        reference[name] = {'count': int(mask.sum()), 'purity_count': int(eligible.sum()),
                           'pure_count': int((eligible & pure).sum()), 'purity': _ratio(int((eligible & pure).sum()), int(eligible.sum()))}
    prototypes = {}
    for group in ('unrevealed', 'revealed'):
        before = [bool(arrays[f'blank_{group}_reference'][offsets[i]:offsets[i+1]].any()) for i in boards]
        after = [bool(arrays[f'blank_{group}_available'][offsets[i]]) for i in boards]
        reject = [bool(arrays[f'blank_{group}_rejected'][offsets[i]]) for i in boards]
        prototypes[group] = {'available_before': sum(before), 'available_after': sum(after), 'rejected': sum(reject),
                             'rejection_rate': _ratio(sum(reject), sum(before))}
    blank = valid & (a['content_true'] == 0)
    candidate_count = int(arrays['blank_candidate'].sum())
    candidates = {'predicted_none_count': candidate_count}
    for key, mask in (('ambiguous', arrays['blank_candidate_ambiguous']),
                      ('no_digit_comparison', arrays['blank_candidate_no_digit_comparison'])):
        count = int(mask.sum())
        candidates[key] = {'count': count, 'denominator': candidate_count, 'rate': _ratio(count, candidate_count)}
    for group in ('unrevealed', 'revealed'):
        candidate = arrays[f'blank_{group}_candidate']
        selected = arrays[f'blank_{group}_reference']
        if (selected & ~candidate).any():
            raise ValueError('Selected blank reference is not a confident candidate')
        count = int(candidate.sum())
        excluded = int((candidate & ~selected).sum())
        candidates[group] = {'confident_candidates': count, 'selected_references': int(selected.sum()),
                             'excluded_by_cap': excluded, 'cap_exclusion_denominator': count,
                             'cap_exclusion_rate': _ratio(excluded, count)}
    result = summarize(boards)
    result.update(groups=grouped, reference=reference, prototypes=prototypes, blank_candidates=candidates,
                  digit_comparison_coverage=_ratio(int((valid & arrays['digit_comparison']).sum()), int(valid.sum())),
                  unassigned_blank_cells=int((blank & ~arrays['blank_unrevealed_reference'] & ~arrays['blank_revealed_reference']).sum()),
                  unassigned_predicted_blank_cells=int((valid & (a['content_pred'] == 0) & ~arrays['blank_unrevealed_reference'] & ~arrays['blank_revealed_reference']).sum()),
                  all_blank_prior={'active_boards': sum(bool(arrays['prior_active'][offsets[i]]) for i in boards),
                                   'affected_cells': int(arrays['prior_active'].sum()), 'bias': float(bias)},
                  high_confidence_threshold=high_confidence)
    return result
