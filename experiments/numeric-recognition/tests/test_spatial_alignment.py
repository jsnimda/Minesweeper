"""Character-local supervision, legacy objectives and persistent training reports."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from numeric_recognition.alignment import IGNORE_INDEX, alignment_loss, alignment_targets
from numeric_recognition.checkpoints import read_checkpoint, save_checkpoint
from numeric_recognition.config import TrainingConfig, preset
from numeric_recognition.decoding import collapse_ctc_path
from numeric_recognition.experiment import fit
from numeric_recognition.labels import CTC_BLANK_INDEX, encode_text
from test_training_data import write_dataset


def record(text, intervals, width=30, height=12):
    return {'text': text, 'size': [width, height], 'characters': [
        {'character': ch, 'ink_box': (left, 0, right, 5)}
        for ch, (left, right) in zip(text, intervals, strict=True)]}


@pytest.mark.parametrize('width', [20, 30, 40])
def test_projection_and_repeat_separation(width):
    row = record('-11:8', [(1, 3), (5, 6), (8, 9), (11, 12), (14, 18)])
    targets = alignment_targets(row, width)
    anchors = [i for i, v in enumerate(targets) if v not in (IGNORE_INDEX, CTC_BLANK_INDEX)]
    assert [targets[i] for i in anchors] == list(encode_text(row['text']))
    assert CTC_BLANK_INDEX in targets[anchors[1]+1:anchors[2]]
    assert all(v == CTC_BLANK_INDEX for v in targets[-4:])
    assert collapse_ctc_path([v if v != IGNORE_INDEX else CTC_BLANK_INDEX for v in targets]) == row['text']
    for i, (left, _, right, _) in zip(anchors, (c['ink_box'] for c in row['characters']), strict=True):
        assert left * width / 30 - .5 <= i + .5 <= right * width / 30 + .5


def test_auxiliary_loss_ignores_padding_and_uncertain_frames():
    rows = [record('8', [(2, 8)], width=14), record('11', [(2, 3), (5, 6)], width=10)]
    widths = torch.tensor([14, 10])
    logits = torch.zeros(2, 14, 13, requires_grad=True)
    loss = alignment_loss(logits, rows, widths)
    assert loss.item() == pytest.approx(torch.log(torch.tensor(13.)).item())
    loss.backward()
    for i, (row, width) in enumerate(zip(rows, widths.tolist(), strict=True)):
        targets = alignment_targets(row, width)
        assert torch.count_nonzero(logits.grad[i, width:]) == 0
        for x, target in enumerate(targets):
            if target == IGNORE_INDEX:
                assert torch.count_nonzero(logits.grad[i, x]) == 0
            else:
                assert logits.grad[i, x, target] < 0
    # A perfectly localized solution should score lower than one that only
    # predicts the final character at the image boundary.
    good = torch.zeros_like(logits)
    bad = torch.zeros_like(logits)
    for i, (row, width) in enumerate(zip(rows, widths.tolist(), strict=True)):
        for x, target in enumerate(alignment_targets(row, width)):
            if target != IGNORE_INDEX:
                good[i, x, target] = 8.
        bad[i, :, CTC_BLANK_INDEX] = 8.
        bad[i, width-1, encode_text(row['text'])[-1]] = 16.
    assert alignment_loss(good, rows, widths) < alignment_loss(bad, rows, widths)


def test_dense_crop_without_background():
    row = record('8', [(0, 3)], width=3)
    logits = torch.randn(1, 3, 13, requires_grad=True)
    loss = alignment_loss(logits, [row], torch.tensor([3]))
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_legacy_objective_and_epoch_reporting(tmp_path, capsys):
    cfg = preset('smoke', tmp_path / 'data', tmp_path / 'run', device='cpu',
                 epochs=1, cosine_t_max=1, batch_size=2)
    assert cfg.alignment_weight == 1.
    assert TrainingConfig.from_dict({'dataset_root': cfg.dataset_root, 'run_dir': cfg.run_dir}).alignment_weight == 1.
    old = cfg.to_dict()
    old.pop('alignment_weight')
    assert TrainingConfig.from_dict(old).alignment_weight == 0.
    for invalid in (-1, True, float('nan')):
        with pytest.raises(ValueError, match='alignment_weight'):
            replace(cfg, alignment_weight=invalid)
    write_dataset(Path(cfg.dataset_root))
    fit(cfg, progress=True)
    output = capsys.readouterr().out
    assert output.count('Epoch 1/1 | CTC loss') == 1
    assert 'sequence accuracy' in output and 'align ' in output and 'objective ' in output
    checkpoint = read_checkpoint(Path(cfg.run_dir) / 'last.pt')
    for split in ('train', 'validation'):
        row = checkpoint['history'][0][split]
        assert row['mean_objective'] == pytest.approx(row['mean_loss'] + row['mean_alignment_loss'])
    # Old completed CTC-only checkpoints keep their objective on resume.
    baseline = replace(cfg, alignment_weight=0., run_dir=str(tmp_path / 'baseline'))
    fit(baseline, progress=False)
    for kind in ('last', 'best'):
        path = Path(baseline.run_dir) / f'{kind}.pt'
        saved = read_checkpoint(path)
        saved['config'].pop('alignment_weight')
        save_checkpoint(path, saved)
        assert TrainingConfig.from_dict(read_checkpoint(path)['config']).alignment_weight == 0.
    with pytest.raises(ValueError, match='same training configuration'):
        fit(replace(baseline, alignment_weight=1.), resume=True, progress=False)
    fit(replace(baseline, epochs=2), resume=True, progress=False)
    assert read_checkpoint(Path(baseline.run_dir) / 'last.pt')['config']['alignment_weight'] == 0.
