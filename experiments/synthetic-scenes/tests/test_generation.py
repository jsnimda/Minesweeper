"""Regression coverage for shared dataset execution and completion."""
import json
import os

import pytest

from synthetic_scenes import generation


def test_sample_attempt_seed_preserves_stream_and_attempt_identity():
    assert generation.sample_attempt_seed(42, "val", 7, 2, "scene") == "42:val:7:2:scene"
    assert generation.sample_attempt_seed(42, "train", 0, 0, "selection") == "42:train:0:0:selection"


def configured_operation(task, *, offset):
    if task.get("fail"):
        raise ValueError("worker failure")
    return task["index"] + offset, os.getpid()


def tasks(count):
    return ({"split": "train", "index": index} for index in range(count))


class Future:
    def __init__(self, task):
        self.task = task
        self.cancelled = False

    def result(self):
        if self.task.get("fail"):
            raise ValueError("worker failure")
        return self.task["index"]

    def cancel(self):
        self.cancelled = True


class Executor:
    def __init__(self):
        self.futures = []

    def submit(self, function, task):
        future = Future(task)
        self.futures.append(future)
        return future


def test_ordered_dispatch_is_bounded_and_close_cancels_pending():
    executor = Executor()
    results = generation.ordered_results(None, tasks(10), executor, 2, identity=generation.split_index)
    assert next(results) == 0
    assert len(executor.futures) == 8
    assert next(results) == 1
    assert len(executor.futures) == 9
    results.close()
    assert all(future.cancelled for future in executor.futures[2:])


def test_failed_future_is_annotated_and_cancels_pending():
    executor = Executor()
    items = [{"split": "val", "index": i, "fail": i == 1} for i in range(5)]
    results = generation.ordered_results(None, items, executor, 2, identity=generation.split_index)
    assert next(results) == 0
    with pytest.raises(ValueError, match="worker failure") as error:
        next(results)
    assert error.value.generation_sample_id == "000001"
    assert any("val/000001" in note for note in error.value.__notes__)
    assert all(future.cancelled for future in executor.futures[2:])


@pytest.mark.parametrize("workers", [1, 2])
def test_worker_pool_propagates_configuration_and_preserves_order(workers):
    with generation.worker_pool(workers, configured_operation, offset=7) as collect:
        with collect(tasks(4), split="train", count=4, unit="sample", progress=False) as results:
            values = list(results)
    assert [value for value, _ in values] == [7, 8, 9, 10]
    assert all((pid == os.getpid()) == (workers == 1) for _, pid in values)


def test_caller_exception_closes_pending_results():
    executor = Executor()
    results = generation.ordered_results(None, tasks(5), executor, 2, identity=generation.split_index)
    with pytest.raises(RuntimeError):
        with generation.closing(results):
            next(results)
            raise RuntimeError("consumer failure")
    assert all(future.cancelled for future in executor.futures[1:])


def test_sequential_failure_has_sample_identity():
    item = {"split": "test", "index": 3, "fail": True}
    with generation.worker_pool(1, configured_operation, offset=0) as collect:
        with pytest.raises(ValueError) as error:
            with collect([item], split="test", count=1, unit="sample", progress=False) as results:
                list(results)
    assert error.value.generation_sample_id == "000003"
    assert any("test/000003" in note for note in error.value.__notes__)


def test_submission_failure_cancels_previous_work():
    class FailingExecutor(Executor):
        def submit(self, function, task):
            if task["index"] == 2:
                raise RuntimeError("submit failure")
            return super().submit(function, task)

    executor = FailingExecutor()
    results = generation.ordered_results(None, tasks(5), executor, 2, identity=generation.split_index)
    with pytest.raises(RuntimeError) as error:
        next(results)
    assert error.value.generation_sample_id == "000002"
    assert all(future.cancelled for future in executor.futures)


def test_export_directory_records_failure_and_marks_completion(tmp_path):
    failed = tmp_path / "failed"
    with pytest.raises(ValueError):
        with generation.export_directory(failed) as root:
            (root / "manifest.jsonl").write_text('{}\npartial', encoding="utf-8")
            raise ValueError("failure")
    marker = json.loads((failed / "_INCOMPLETE").read_text())
    assert marker["collected_manifest_records"] == 1
    with pytest.raises(FileExistsError):
        with generation.export_directory(failed):
            pass
    completed = tmp_path / "completed"
    with generation.export_directory(completed) as root:
        (root / "dataset.json").write_text('{}', encoding="utf-8")
    assert not (completed / "_INCOMPLETE").exists()


def test_jsonl_records_reject_nonfinite_values_before_writing():
    import io
    from synthetic_scenes.generation import write_jsonl_record

    stream = io.StringIO()
    write_jsonl_record(stream, {'b': 1, 'a': 2}, sort_keys=True)
    assert stream.getvalue() == '{"a": 2, "b": 1}\n'
    with pytest.raises(ValueError):
        write_jsonl_record(stream, {'bad': float('nan')})
    assert stream.getvalue() == '{"a": 2, "b": 1}\n'


def test_marker_metadata_and_interruption(tmp_path):
    root = tmp_path / 'interrupted'
    initial = {'config_sha256': 'abc', 'generation_config': {'seed': 42}}
    with pytest.raises(KeyboardInterrupt):
        with generation.export_directory(root, marker_metadata=initial, record_manifest_failure=False):
            assert json.loads((root / '_INCOMPLETE').read_text()) == initial
            raise KeyboardInterrupt()
    assert json.loads((root / '_INCOMPLETE').read_text()) == initial


def test_failure_diagnostics_preserve_original_exception(tmp_path, monkeypatch):
    original = ValueError('original error')
    def fail(*args, **kwargs):
        raise RuntimeError('diagnostics failed')
    monkeypatch.setattr(generation, 'write_json', fail)
    with pytest.raises(ValueError) as error:
        with generation.export_directory(tmp_path / 'failure'):
            raise original
    assert error.value is original
    assert any('diagnostics failed' in note for note in original.__notes__)
    assert (tmp_path / 'failure' / '_INCOMPLETE').exists()


def test_empty_existing_destination_and_nonempty_file(tmp_path):
    root = tmp_path / 'empty'
    root.mkdir()
    with generation.export_directory(root):
        assert (root / '_INCOMPLETE').exists()
    assert not (root / '_INCOMPLETE').exists()
    path = tmp_path / 'file'
    path.write_text('keep')
    with pytest.raises(FileExistsError):
        with generation.export_directory(path):
            pass
    assert path.read_text() == 'keep'


def test_exclusion_snapshots_are_unique_and_frozen(tmp_path):
    earlier = {'b', 'a'}
    first = generation.publish_exclusion_snapshot(tmp_path, 'val', earlier)
    earlier.add('c')
    second = generation.publish_exclusion_snapshot(tmp_path, 'val', earlier)
    assert first != second
    assert json.loads(first.read_text()) == ['a', 'b']
    assert generation.excluded_boards(first) == frozenset({'a', 'b'})
    assert generation.excluded_boards(second) == frozenset({'a', 'b', 'c'})
    owners = {'a': 'train'}
    mapping = generation.publish_exclusion_snapshot(tmp_path, 'test', owners)
    owners['b'] = 'val'
    assert generation.excluded_boards(mapping) == {'a': 'train'}


def test_indexed_tasks_are_lazy_and_keep_reserved_fields(tmp_path):
    snapshot = generation.publish_exclusion_snapshot(tmp_path, 'train', set())
    tasks = generation.indexed_tasks('train', 2, snapshot, seed=42)
    assert iter(tasks) is tasks
    assert list(tasks) == [{'split': 'train', 'index': i, 'excluded_path': str(snapshot), 'seed': 42}
                           for i in range(2)]
    assert list(generation.indexed_tasks('test', 0, snapshot)) == []
    with pytest.raises(ValueError, match='reserved'):
        generation.indexed_tasks('train', 1, snapshot, index=2)
    with pytest.raises(ValueError, match='reserved'):
        generation.indexed_tasks('train', 1, snapshot, excluded_path='other')


def test_split_snapshot_allows_same_split_repetition(tmp_path):
    earlier = {'earlier'}
    snapshot = generation.publish_exclusion_snapshot(tmp_path, 'val', earlier)
    current = set()
    for identity in ('same', 'same'):
        generation.verify_split(generation.excluded_boards(snapshot), [identity])
        current.add(identity)
    assert current == {'same'}
    with pytest.raises(RuntimeError):
        generation.verify_split(generation.excluded_boards(snapshot), ['earlier'])
    later = generation.publish_exclusion_snapshot(tmp_path, 'test', earlier | current)
    with pytest.raises(RuntimeError):
        generation.verify_split(generation.excluded_boards(later), ['same'])
