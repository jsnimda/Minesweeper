import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent


def test_callback_exception_reporting(tmp_path):
    project = Path(__file__).resolve().parents[1]
    # Load the actual lab conftest in this isolated pytest run.
    (tmp_path / 'conftest.py').write_text((project / 'tests/conftest.py').read_text())
    (tmp_path / 'test_probe.py').write_text(dedent("""
        import pytest
        from PySide6.QtCore import QObject, QEventLoop, QThread, QTimer, Signal

        class Emitter(QObject):
            trigger = Signal()

        def raise_callback(message):
            raise ValueError(message)

        def emit(message):
            emitter = Emitter()
            emitter.trigger.connect(lambda: raise_callback(message))
            emitter.trigger.emit()

        @pytest.fixture
        def setup_callback():
            emit('setup callback')

        @pytest.fixture
        def teardown_callback():
            yield
            emit('teardown callback')
            raise RuntimeError('original teardown failure')

        def test_clean():
            pass

        def test_signal():
            emit('signal callback')

        def test_timer(app):
            loop = QEventLoop()
            def callback():
                loop.quit()
                raise_callback('timer callback')
            QTimer.singleShot(0, callback)
            loop.exec()

        def test_setup(setup_callback):
            pytest.fail('call must not run after the setup error')

        def test_teardown(teardown_callback):
            pass

        def test_multiple():
            emit('first callback')
            emit('second callback')

        def test_assertion():
            emit('assertion callback')
            assert False, 'original assertion failure'

        def test_handled():
            with pytest.raises(ValueError, match='handled'):
                raise_callback('handled')

        def test_worker():
            class Worker(QThread):
                def run(self):
                    emit('worker callback')
            worker = Worker()
            worker.setObjectName('callback-probe')
            worker.start()
            assert worker.wait(5000)

        def test_interrupt():
            emit('interrupted callback')
            raise KeyboardInterrupt
    """))
    (tmp_path / 'run_probe.py').write_text(dedent("""
        import sys

        import pytest

        previous_reports = []
        sys.excepthook = previous = lambda *args: previous_reports.append(args)

        class Reports:
            def __init__(self):
                self.failed = {}
                self.passed = []

            def pytest_runtest_logreport(self, report):
                name = report.nodeid.split('::')[-1]
                if report.failed:
                    self.failed[name, report.when] = (
                        report.longreprtext,
                        dict(report.sections).get('Unexpected callback exceptions', ''),
                    )
                elif report.passed and report.when == 'call':
                    self.passed.append(name)

        class BetweenPhases:
            def pytest_runtest_logreport(self, report):
                if report.when == 'call':
                    try:
                        raise ValueError('between phases')
                    except ValueError as error:
                        sys.excepthook(type(error), error, error.__traceback__)

        def run(selection, expected_exit, *plugins):
            reports = Reports()
            assert pytest.main(['-q', '-k', selection], plugins=[reports, *plugins]) == expected_exit
            assert sys.excepthook is previous
            assert not previous_reports
            return reports

        reports = run('not worker and not interrupt', pytest.ExitCode.TESTS_FAILED)
        expected = {
            ('test_signal', 'call'): ['signal callback'],
            ('test_timer', 'call'): ['timer callback'],
            ('test_setup', 'setup'): ['setup callback'],
            ('test_teardown', 'teardown'): ['teardown callback'],
            ('test_multiple', 'call'): ['first callback', 'second callback'],
            ('test_assertion', 'call'): ['assertion callback'],
        }
        assert reports.failed.keys() == expected.keys()
        assert reports.passed == ['test_clean', 'test_teardown', 'test_handled']
        for (name, phase), messages in expected.items():
            original, section = reports.failed[name, phase]
            diagnostic = section or original
            assert diagnostic.count('Unexpected callback exception (') == len(messages)
            assert f'{phase} phase of test_probe.py::{name}' in diagnostic
            assert 'in raise_callback' in diagnostic
            for message in messages:
                assert f'ValueError: {message}' in diagnostic
        assert 'original assertion failure' in reports.failed['test_assertion', 'call'][0]
        assert 'original teardown failure' in reports.failed['test_teardown', 'teardown'][0]

        worker = run('worker', pytest.ExitCode.TESTS_FAILED)
        assert worker.passed == ['test_worker']
        assert not worker.failed

        late = run('clean', pytest.ExitCode.TESTS_FAILED, BetweenPhases())
        assert late.passed == ['test_clean']
        assert not late.failed

        interrupted = run('interrupt', pytest.ExitCode.INTERRUPTED)
        assert not interrupted.failed
    """))
    env = dict(os.environ, PYTHONPATH=str(project), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    env.pop('PYTEST_ADDOPTS', None)
    result = subprocess.run(
        [sys.executable, 'run_probe.py'], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'unattributed or late report, observed during call phase of test_probe.py::test_worker' in result.stderr
    assert 'ValueError: worker callback' in result.stderr
    assert 'unattributed or late report, thread MainThread):' in result.stderr
    assert 'ValueError: between phases' in result.stderr
    assert 'ValueError: interrupted callback' in result.stderr
