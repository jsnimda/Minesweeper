"""Turn unhandled Qt callback exceptions into pytest diagnostics."""
import sys
import threading
import traceback
from contextlib import contextmanager

import pytest


class CallbackExceptions:
    def __init__(self, session):
        self.session = session
        self.previous = sys.excepthook
        self.owner = threading.get_ident()
        self.lock = threading.Lock()
        self.active = None
        self.pending = {}
        self.unattributed = []
        self.closed = False
        sys.excepthook = self.collect

    def collect(self, exc_type, value, tb):
        # Formatting may call user-defined exception methods.
        original = ''.join(traceback.format_exception(exc_type, value, tb))
        thread = threading.current_thread()
        with self.lock:
            if not self.closed:
                phase = self.active
                location = 'unattributed or late report'
                destination = self.unattributed
                if phase is not None:
                    nodeid, when = phase
                    if thread.ident == self.owner:
                        location = f'{when} phase of {nodeid}'
                        destination = self.pending.setdefault(phase, [])
                    else:
                        location += f', observed during {when} phase of {nodeid}'
                destination.append(
                    f'Unexpected callback exception ({location}, thread {thread.name}):\n{original}'
                )
                return
        self.previous(exc_type, value, tb)

    @contextmanager
    def phase(self, item, when):
        with self.lock:
            self.active = (item.nodeid, when)
        try:
            yield
        finally:
            with self.lock:
                self.active = None

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_setup(self, item):
        with self.phase(item, 'setup'):
            return (yield)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_call(self, item):
        with self.phase(item, 'call'):
            return (yield)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_teardown(self, item):
        with self.phase(item, 'teardown'):
            return (yield)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_makereport(self, item, call):
        report = yield
        with self.lock:
            reports = self.pending.pop((item.nodeid, report.when), [])
        if reports:
            detail = '\n'.join(reports)
            if report.failed:
                report.sections.append(('Unexpected callback exceptions', detail))
            else:
                report.outcome = 'failed'
                report.longrepr = detail
                if hasattr(report, 'wasxfail'):
                    del report.wasxfail
        return report

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_sessionfinish(self):
        try:
            return (yield)
        finally:
            self.close()

    def close(self):
        # Also registered as config cleanup in case session startup fails.
        with self.lock:
            if self.closed:
                return
            self.closed = True
            sys.excepthook = self.previous
            reports = self.unattributed + [
                report for phase_reports in self.pending.values() for report in phase_reports
            ]
            self.unattributed.clear()
            self.pending.clear()
        if reports:
            if self.session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
                self.session.exitstatus = pytest.ExitCode.TESTS_FAILED
            sys.stderr.write('\n' + '\n'.join(reports))


@pytest.hookimpl(tryfirst=True)
def pytest_sessionstart(session):
    collector = CallbackExceptions(session)
    session.config.add_cleanup(collector.close)
    session.config.pluginmanager.register(collector)
