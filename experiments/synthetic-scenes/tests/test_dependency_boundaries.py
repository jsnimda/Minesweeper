"""Structural contracts for deterministic rendering and sampling modules."""
import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / 'src' / 'synthetic_scenes'


def test_board_rendering_does_not_import_sampling():
    paths = [ROOT / 'augmentation.py', ROOT / 'minesweeper' / 'renderer.py',
             ROOT / 'color' / 'math.py', ROOT / 'color' / 'hex.py',
             ROOT / 'minesweeper' / 'drawing.py',
             ROOT / 'minesweeper' / 'mine_colors.py',
             *(ROOT / 'minesweeper' / 'styles').glob('*.py')]
    for path in paths:
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ''
                assert 'sampling' not in module, (path, module)
            elif isinstance(node, ast.Import):
                assert all('sampling' not in alias.name for alias in node.names), path


def test_capture_sampling_is_separate_from_transformations():
    transform = ast.parse((ROOT / 'augmentation.py').read_text(encoding='utf-8'))
    capture = ast.parse((ROOT / 'sampling' / 'capture.py').read_text(encoding='utf-8'))
    policy = ast.parse((ROOT / 'sampling' / 'policies' / 'capture.py').read_text(encoding='utf-8'))
    names = lambda tree: {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    classes = lambda tree: {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    assert {'augment_scene', 'adjust_image'} <= names(transform)
    assert 'sample_capture' in names(capture)
    assert 'CapturePolicy' in classes(policy)
    assert {'resolve_capture_policy', 'sample_capture'}.isdisjoint(names(transform))
    assert 'CapturePolicy' not in classes(transform)
    assert {'augment_scene', 'adjust_image'}.isdisjoint(names(capture) | names(policy))
