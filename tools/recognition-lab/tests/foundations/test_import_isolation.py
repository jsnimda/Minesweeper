import subprocess
import sys

import pytest


@pytest.mark.parametrize('modules', [
    'capture.frame recognition.session recognition.state recognition.results recognition.provenance recognition.trace',
    'devices paths models.identity models.configuration models.preparation recognition.pipeline',
    'recognition.controller inspection.cell_inspection inspection.dense_inspection viewer.viewport diagnostics.performance_tree diagnostics.timeline_layout',
])
def test_lightweight_imports(modules):
    subprocess.run([sys.executable, '-c', """
import importlib
import sys

for module in sys.argv[1:]:
    importlib.import_module('recognition_lab.' + module)
forbidden = {'PySide6', 'skia', 'torch', 'ultralytics', 'recognition_lab.app.main_window'}
assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)
""", *modules.split()], check=True)
