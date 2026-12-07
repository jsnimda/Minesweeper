"""Bounded, ordered dataset execution and streaming export primitives."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, contextmanager
from functools import lru_cache, partial
from itertools import islice
import json
import multiprocessing
from pathlib import Path
from collections.abc import Mapping, Set
from uuid import uuid4


def sample_attempt_seed(seed, split, index, attempt, stream):
    return f"{seed}:{split}:{index}:{attempt}:{stream}"


_worker_operation = None


def _initialize(operation):
    global _worker_operation
    _worker_operation = operation


def _execute(task):
    return _worker_operation(task)


@contextmanager
def worker_pool(workers, operation, **settings):
    """Bind run settings once per spawned process or directly in the caller."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    bound = partial(operation, **settings)
    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_initialize, initargs=(bound,))
    try:
        @contextmanager
        def collect(tasks, *, split, count, unit, progress):
            results = ordered_results(bound if pool is None else _execute, tasks, pool, workers, identity=split_index)
            with closing(results):
                if progress and count:
                    from tqdm import tqdm
                    with tqdm(results, total=count, desc=split, unit=unit) as bar:
                        yield bar
                else:
                    yield results

        yield collect
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


def ordered_results(function, tasks, executor, workers, *, identity):
    """Yield in submission order. Closing the iterator cancels queued work."""
    def annotate(error, task):
        split, index = identity(task)
        error.generation_sample_id = f"{index:06d}"
        error.add_note(f"Worker failed for {split}/{index:06d}")

    if executor is None:
        for task in tasks:
            try:
                result = function(task)
            except Exception as exc:
                annotate(exc, task)
                raise
            yield result
        return

    iterator = iter(tasks)
    pending = deque()

    def submit(task):
        try:
            pending.append((task, executor.submit(function, task)))
        except Exception as exc:
            annotate(exc, task)
            raise

    try:
        for task in islice(iterator, 4 * workers):
            submit(task)
        while pending:
            task, future = pending.popleft()
            try:
                result = future.result()
            except Exception as exc:
                annotate(exc, task)
                raise
            yield result
            for task in islice(iterator, 1):
                submit(task)
    finally:
        for _, future in pending:
            future.cancel()


def split_index(task):
    return task["split"], task["index"]


@lru_cache(maxsize=1)
def excluded_boards(path):
    """Read each immutable, run-unique split snapshot once per process."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else frozenset(data)


def publish_exclusion_snapshot(directory, split, exclusions):
    """Write a unique immutable snapshot of identities from earlier splits."""
    if isinstance(exclusions, Mapping):
        data = dict(exclusions)
    elif isinstance(exclusions, Set):
        data = sorted(exclusions)
    else:
        raise TypeError('exclusions must be a mapping or set')
    path = Path(directory) / f'{split}-{uuid4().hex}.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return path


def indexed_tasks(split, count, exclusion_path, /, **settings):
    """Build task dictionaries lazily with reserved identity fields protected."""
    if {'split', 'index', 'excluded_path'} & settings.keys():
        raise ValueError('task settings contain reserved fields')
    return ({**settings, 'split': split, 'index': index, 'excluded_path': str(exclusion_path)}
            for index in range(count))


def verify_split(earlier, board_ids):
    for identity in board_ids:
        if identity in earlier:
            raise RuntimeError(f"Worker accepted a minefield from an earlier split: {identity}")


def write_json(path, value):
    path = Path(path)
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    pending.replace(path)


def write_jsonl_record(stream, value, *, sort_keys=False):
    """Write one complete JSON-lines record to an already-open manifest."""
    line = json.dumps(value, sort_keys=sort_keys, allow_nan=False)
    stream.write(line + '\n')


@contextmanager
def export_directory(destination, *, marker_metadata=None, record_manifest_failure=True):
    """Claim an empty destination before publishing files. Close metadata first."""
    root = Path(destination)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"Destination is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "_INCOMPLETE"
    with marker.open('x', encoding='utf-8') as stream:
        if marker_metadata is not None:
            json.dump(marker_metadata, stream, allow_nan=False)
            stream.write('\n')
    try:
        yield root
        marker.unlink()
    except BaseException as exc:
        if not record_manifest_failure:
            raise
        try:
            # A worker can have published files beyond the last collected result.
            manifest = root / "manifest.jsonl"
            collected = 0
            if manifest.exists():
                with manifest.open(encoding="utf-8") as stream:
                    collected = sum(1 for line in stream if line.endswith("\n"))
            write_json(marker, {"error": type(exc).__name__, "message": str(exc),
                                "sample_id": getattr(exc, "generation_sample_id", None),
                                "collected_manifest_records": collected,
                                "accounting": "additional worker-published files may exist"})
        except BaseException as secondary:
            exc.add_note(f"Could not record export failure: {secondary}")
        raise
