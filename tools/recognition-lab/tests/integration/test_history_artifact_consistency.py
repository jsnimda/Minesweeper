import pytest
"""Illustrative artifacts must agree without using live recognition or solver state."""
import numpy as np
import skia

from recognition_lab.app.main_window import MainWindow
from recognition_lab.inspection.history_preview import (CAPTURES, CLICKS, META, RECOGNITIONS,
    SOLVERS, VALIDATIONS, artifact_properties, base_image, board_image, board_labels, compose,
    observation_status, patch)


def test_recognition_error_rejection_retry_and_clicks_are_explicit():
    error, corrected = RECOGNITIONS['O-007'], RECOGNITIONS['O-010']
    assert error.input_image == 'O-006' and corrected.input_image == 'O-009'
    assert error.labels[0][2] == '1' and board_labels(1)[0][2] == '0'
    assert corrected.labels[0][2] == '0'
    assert not np.array_equal(board_image(labels=error.labels), board_image(revealed=1))
    assert error.min_confidence < .9 <= corrected.min_confidence
    rejection, acceptance = VALIDATIONS['O-008'], VALIDATIONS['O-011']
    assert (rejection.recognition, rejection.capture, rejection.accepted, rejection.retry) == ('O-007', 'O-006', False, 'O-009')
    assert (acceptance.recognition, acceptance.capture, acceptance.accepted) == ('O-010', 'O-009', True)
    assert META['O-009'].inputs == ('IMG-001', 'O-008')
    assert META['O-010'].inputs == ('O-009',)
    assert CLICKS['O-021'].source_analysis == 'O-020'
    assert CLICKS['O-021'].actions[0][1] in SOLVERS['O-020'].safe
    for click in CLICKS.values():
        labels = board_labels(0 if click.input_image == 'IMG-001' else 1)
        for action, (row, col) in click.actions:
            assert action == 'Reveal' and labels[row][col] == 'C'
    for solver in SOLVERS.values():
        labels = RECOGNITIONS[solver.recognition].labels
        assert VALIDATIONS[solver.validation].accepted
        assert VALIDATIONS[solver.validation].recognition == solver.recognition
        probabilities = dict(solver.probabilities)
        assert all(labels[row][col] in ('C', 'F') for row, col in (*solver.safe, *solver.mines, *solver.unresolved))
        assert all(probabilities[cell] == 0 for cell in solver.safe)
        assert all(probabilities[cell] == 1 for cell in solver.mines)
        assert all(probabilities[cell] is None for cell in solver.unresolved)


def test_accepted_composite_respects_validation_time_and_exact_patch_placement():
    first, retry = CAPTURES['O-006'], CAPTURES['O-009']
    assert observation_status(first.id, 'O-006') == 'pending'
    assert observation_status(first.id, 'O-007') == 'pending'
    assert observation_status(first.id, 'O-008') == 'rejected'
    assert observation_status(retry.id, 'O-008') == 'not acquired'
    assert observation_status(retry.id, 'O-009') == 'pending'
    assert observation_status(retry.id, 'O-011') == 'accepted'
    assert np.array_equal(compose(first, semantics='accepted', as_of='O-006'), base_image())
    assert np.array_equal(compose(retry, semantics='accepted', as_of='O-010'), base_image())
    assert np.array_equal(compose(retry, as_of='O-006'), compose(first, as_of='O-006'))
    accepted = compose(retry, semantics='accepted', as_of='O-011')
    observed = compose(retry, as_of='O-011')
    x, y, width, height = retry.rect
    assert np.array_equal(accepted[y:y+height, x:x+width], patch(retry))
    assert np.array_equal(observed[y:y+height, x:x+width], patch(retry))
    assert not np.array_equal(observed[4, 14], accepted[4, 14])  # rejected blemish
    assert np.array_equal(accepted[4, 14], base_image()[4, 14])
    assert observation_status('O-017', 'O-022') == 'accepted'
    assert observation_status('O-022', 'O-022') == 'pending'
    assert observation_status('O-022', 'O-024') == 'accepted'


@pytest.mark.skip(reason='Retired synthetic History UI; production uses recorded history')
def test_solver_artifact_drives_inspector_dashboard_and_overlay(app, isolate_window_project_root, monkeypatch):
    import recognition_lab.inspection.history_viewer as ui

    window = MainWindow()
    try:
        panel, view = window.history_panel, window.history_viewer
        artifact = SOLVERS['O-012']
        panel.select_record(artifact.id)
        props = window.history_inspector.properties
        fields = {props.topLevelItem(i).text(0): props.topLevelItem(i).text(1)
                  for i in range(props.topLevelItemCount())}
        for key, value in artifact_properties(artifact.id):
            assert fields[key] == value
        dashboard = window.solver_dashboard.fields
        assert dashboard['counts'].text() == f'{len(artifact.safe)} safe · {len(artifact.mines)} mines · {len(artifact.unresolved)} unresolved'
        assert dashboard['method'].text() == artifact.method
        seen = []
        original = ui.probability_color
        monkeypatch.setattr(ui, 'probability_color', lambda p: (seen.append(p), original(p))[1])
        view.mode.setCurrentText('Recognized board')
        canvas = skia.Surface(112, 80).getCanvas()
        window.canvas.visualization(canvas, 1, 1)
        assert seen == [p for _, p in artifact.probabilities if p is not None]
        panel.select_record('O-007')
        view.mode.setCurrentText('Recognized board')
        assert np.array_equal(np.asarray(window.canvas.source_image)[:, :, :3], board_image(labels=RECOGNITIONS['O-007'].labels))
        assert 'unavailable' in window.solver_dashboard.status.text()
        panel.select_record('O-009')
        window.history_boundaries.setChecked(False)
        view.mode.setCurrentText('Accepted composite')
        assert np.array_equal(np.asarray(window.canvas.source_image)[:, :, :3], base_image())
        assert 'accepted' in window.legend_label.text()
        panel.select_record('O-011')
        view.mode.setCurrentText('Accepted composite')
        assert np.array_equal(np.asarray(window.canvas.source_image)[:, :, :3], compose(CAPTURES['O-009'], semantics='accepted', as_of='O-011'))
    finally:
        window.close(); app.processEvents()


def test_fixture_boards_and_solver_match_reference_independently():
    from minesweeper.solver.analysis import analyze_board
    from minesweeper.solver.board import Board

    mines = {(0, 0), (3, 5)}
    for revealed in (0, 1, 2):
        labels = board_labels(revealed)
        for row, cells in enumerate(labels):
            for col, label in enumerate(cells):
                if label in ('C', 'F'):
                    if label == 'F':
                        assert (row, col) in mines
                    continue
                assert (row, col) not in mines
                adjacent = sum((row + dr, col + dc) in mines
                               for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)
                assert int(label) == adjacent, (revealed, row, col)

    for validation in VALIDATIONS.values():
        recognition = RECOGNITIONS[validation.recognition]
        stage = 0 if validation.capture is None else CAPTURES[validation.capture].stage
        assert (recognition.labels == board_labels(stage)) == validation.accepted

    for artifact in SOLVERS.values():
        recognition = RECOGNITIONS[artifact.recognition]
        cells = [[-1 if label in ('C', 'F') else int(label) for label in row]
                 for row in recognition.labels]
        reference = analyze_board(Board(cells), node_budget=10000, mode='probability')
        assert artifact.mode == 'Local probability · total mines unavailable · budget 10,000 nodes'
        assert artifact.safe == reference.safe
        assert artifact.mines == reference.mines
        assert artifact.unresolved == reference.unresolved
        assert artifact.probabilities == reference.probabilities
        assert artifact.method == reference.method.value.replace('_', ' ').title().replace('Probability', 'probability')
        assert artifact.completion.lower() == reference.status.value
        assert artifact.consistency.lower() == reference.consistency.value
        assert (artifact.nodes, artifact.search_calls) == (reference.nodes, reference.search_calls)
        covered = {(r, c) for r, row in enumerate(cells) for c, value in enumerate(row) if value == -1}
        assert set(artifact.safe) | set(artifact.mines) | set(artifact.unresolved) == covered
        assert {cell for cell, _ in artifact.probabilities} == covered

    for click in CLICKS.values():
        stage = 0 if click.input_image == 'IMG-001' else 1
        before, after = board_labels(stage), board_labels(stage + 1)
        for action, (row, col) in click.actions:
            assert action == 'Reveal' and before[row][col] == 'C'
            assert (row, col) not in mines and after[row][col] == '0'
            if click.source_analysis is not None:
                assert (row, col) in SOLVERS[click.source_analysis].safe
