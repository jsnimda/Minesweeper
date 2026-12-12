import builtins
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from recognition_lab import devices, paths


def test_project_root_is_independent_of_working_directory(monkeypatch, tmp_path):
    expected = Path(paths.__file__).resolve().parents[2]
    monkeypatch.chdir(tmp_path)
    assert importlib.reload(paths).PROJECT_ROOT == expected


@pytest.mark.parametrize(('cuda', 'mps', 'expected'), [
    (True, True, 'cuda'), (True, False, 'cuda'),
    (False, True, 'mps'), (False, False, 'cpu'),
])
def test_automatic_device_priority(monkeypatch, cuda, mps, expected):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda),
                            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    assert devices.device_for('auto') == expected


@pytest.mark.parametrize(('name', 'available'), [('cuda', True), ('cuda', False), ('mps', True), ('mps', False)])
def test_explicit_accelerator(monkeypatch, name, available):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available),
                            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: available)))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    if available:
        assert devices.device_for(name) == name
    else:
        with pytest.raises(RuntimeError, match=f'{name} is not available'):
            devices.device_for(name)


def test_cpu_and_unknown_device(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    assert devices.device_for('cpu') == 'cpu'
    with pytest.raises(ValueError, match='Unknown device'):
        devices.device_for('other')


def test_torch_import_is_lazy(monkeypatch):
    real_import = builtins.__import__
    calls = []

    def spy(name, *args, **kwargs):
        if name == 'torch':
            calls.append(name)
            return SimpleNamespace()
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', spy)
    importlib.reload(devices)
    assert calls == []
    assert devices.device_for('cpu') == 'cpu'
    assert calls == ['torch']
