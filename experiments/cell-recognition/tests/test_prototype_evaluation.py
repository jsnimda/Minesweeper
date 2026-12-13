from types import SimpleNamespace

import numpy as np
import pytest

from cell_recognition.prototype_evaluation import summarize_prototype


def data():
    # Two boards: complete four-cell board and incomplete two-cell board.
    base = dict(offsets=np.array([0, 4, 6]), extraction_valid=np.array([1, 1, 1, 1, 1, 0], dtype=bool),
                surface_valid=np.ones(6, dtype=bool), surface_true=np.array([1, 1, 0, 0, 1, 0]),
                content_true=np.array([1, 0, 0, 9, 2, 0]), content_pred=np.array([1, 0, 0, 9, 2, 0]),
                visible_true=np.array([1, 0, 9, 9, 2, 9]), visible_pred=np.array([1, 9, 9, 9, 2, 9]),
                surface_pred=np.array([1, 0, 0, 0, 1, 0]))
    diagnostics = {}
    stages = {'local': [0, 0, 0, 9, 2, 9], 'pass1': [1, 0, 9, 9, 0, 9], 'final': [1, 9, 9, 9, 2, 9]}
    for stage, values in stages.items():
        diagnostics[f'{stage}_visible_pred'] = np.array(values, dtype=np.int8)
        diagnostics[f'{stage}_surface_pred'] = np.array([1, 0, 0, 0, 1, 0], dtype=np.int8)
        diagnostics[f'{stage}_confidence'] = np.full(6, .99)
        diagnostics[f'{stage}_invalid_mass'] = np.full(6, .1)
    for name, values in {
        'digit_reference': [1, 1, 0, 0, 0, 0], 'digit_comparison': [1, 1, 1, 1, 0, 0],
        'blank_unrevealed_reference': [0, 0, 1, 0, 0, 0], 'blank_revealed_reference': [0, 0, 0, 0, 0, 0],
        'blank_unrevealed_available': [0, 0, 0, 0, 0, 0], 'blank_revealed_available': [0, 0, 0, 0, 0, 0],
        'blank_unrevealed_rejected': [1, 1, 1, 1, 0, 0], 'blank_revealed_rejected': [0, 0, 0, 0, 0, 0],
        'prior_active': [0, 0, 0, 0, 0, 0],
        'blank_unrevealed_comparison': [0, 0, 0, 0, 0, 0],
        'blank_revealed_comparison': [0, 0, 0, 0, 0, 0],
        'blank_candidate': [0, 1, 1, 0, 0, 0],
        'blank_candidate_no_digit_comparison': [0, 0, 0, 0, 0, 0],
        'blank_candidate_ambiguous': [0, 1, 0, 0, 0, 0],
        'blank_unrevealed_candidate': [0, 0, 1, 0, 0, 0],
        'blank_revealed_candidate': [0, 0, 0, 0, 0, 0],
    }.items():
        diagnostics[name] = np.array(values, dtype=bool)
    diagnostics['resolution'] = np.array([12]*4 + [20]*2, dtype=np.int16)
    return SimpleNamespace(arrays=base), diagnostics


def test_stage_metrics_purity_rejections_and_transitions():
    predictions, arrays = data()
    report = summarize_prototype(predictions, arrays, .3)
    assert report['reference']['digit'] == {'count': 2, 'purity_count': 2, 'pure_count': 1, 'purity': .5}
    assert report['reference']['unrevealed_blank']['purity'] == 1
    assert report['reference']['revealed_blank']['purity'] is None
    assert report['prototypes']['unrevealed'] == {'available_before': 1, 'available_after': 0, 'rejected': 1, 'rejection_rate': 1}
    assert report['prototypes']['revealed']['rejection_rate'] is None
    assert report['digit_comparison_coverage'] == .8
    assert report['unassigned_blank_cells'] == 1
    assert report['stages']['final']['visible']['accuracy'] == .8
    assert report['stages']['final']['surface']['confusion'] == [[2, 0], [1, 2]]
    assert report['stages']['final']['complete_boards'] == 1
    assert report['stages']['final']['exact_board_accuracy'] == 0
    assert report['transitions']['local_to_pass1']['corrected'] == 2
    assert report['transitions']['local_to_pass1']['corrupted'] == 1
    assert report['transitions']['pass1_to_final']['corrected'] == 1
    assert report['transitions']['pass1_to_final']['corrupted'] == 1
    assert report['transitions']['pass1_to_final']['revealed_empty_as_unrevealed'] == 1
    assert set(report['groups']['extraction_resolution']) == {'12', '20'}
    assert report['groups']['reveal_fraction']['(0.25, 0.5]']['boards'] == 2
    assert report['blank_comparison_coverage']['denominator'] == 5
    assert report['blank_comparison_coverage']['either_count'] == 0
    assert report['blank_candidates']['ambiguous']['count'] == 1
    assert report['all_blank_prior']['bias'] == .3


def test_rejects_misaligned_and_corrupt_diagnostics():
    predictions, arrays = data()
    arrays['final_visible_pred'][0] = 4
    with pytest.raises(ValueError, match='Final stage'):
        summarize_prototype(predictions, arrays, 0.)


def test_capped_candidates_singleton_and_rejected_comparison_coverage():
    import torch
    from cell_recognition.models import AdaptiveSurfaceProtoNet
    from cell_recognition.prototype_evaluation import PrototypeCollector
    from cell_recognition.decoding import decode_visible
    from cell_recognition.models.dual_head import DualHeadOutput

    model = AdaptiveSurfaceProtoNet()
    with torch.no_grad():
        for parameter in model.relation.parameters():
            parameter.zero_()
        model.relation[-1].bias.fill_(8.)
    n = 43
    features = torch.zeros(n, 64)
    features[:, 0] = 1
    logits = torch.full((n, 15), -10.)
    logits[:, 0] = 10
    logits[[0, 41], 0] = -10
    logits[[0, 41], 1] = 10
    offsets = torch.tensor([0, 41, 43])
    valid = torch.ones(n, dtype=torch.bool)
    output = model.classify_features(features, logits, offsets, valid)
    collector = PrototypeCollector()
    collector.hook(model, (), output)
    batch = SimpleNamespace(board_offsets=offsets, extraction_valid=valid, images=torch.zeros(n, 3, 8, 8),
                            metadata=[SimpleNamespace(sample_id='a'), SimpleNamespace(sample_id='b')])
    collector(batch, None)
    arrays = collector.arrays(['a', 'b'])
    assert arrays['blank_revealed_candidate'].sum() == 41
    assert arrays['blank_revealed_reference'].sum() == 33
    assert not arrays['blank_revealed_comparison'][42]  # Singleton excludes itself.
    assert arrays['blank_revealed_comparison'][41]
    decoded = decode_visible(DualHeadOutput(output.surface_logits, output.content_logits))
    predictions = SimpleNamespace(arrays={
        'offsets': offsets.numpy(), 'extraction_valid': valid.numpy(),
        'surface_valid': valid.numpy(), 'surface_true': np.ones(n, dtype=np.int8),
        'content_true': np.zeros(n, dtype=np.int8), 'content_pred': logits.argmax(1).numpy(),
        'visible_true': np.zeros(n, dtype=np.int8), 'visible_pred': decoded.visible_predictions.numpy(),
        'surface_pred': output.surface_logits.argmax(1).numpy(),
    })
    report = summarize_prototype(predictions, arrays, 0.)
    group = report['blank_candidates']['revealed']
    assert (group['confident_candidates'], group['selected_references'], group['excluded_by_cap']) == (41, 33, 8)
    assert group['cap_exclusion_rate'] == pytest.approx(8 / 41)
    assert report['blank_comparison_coverage']['revealed_count'] == 42
    assert report['groups']['extraction_resolution']['8']['blank_comparison_coverage']['revealed_count'] == 42
    # A consistency failure removes per-target availability even for a populated group.
    with torch.no_grad():
        model.relation[-1].bias.zero_()
    rejected = model.classify_features(features, logits, offsets, valid)
    assert not rejected.blank_comparison_available.any()
