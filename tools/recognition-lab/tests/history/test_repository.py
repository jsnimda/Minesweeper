import numpy as np
import pytest

from recognition_lab.capture.frame import Frame, FrameMetadata
from recognition_lab.execution import Lifecycle
from recognition_lab.history import HistoryRepository, ImageFormat, ImageStorage
from recognition_lab.history.images import StoredImage
from recognition_lab.recognition.results import Detection, RecognitionResult


def make_repo():
    repo = HistoryRepository()
    context = repo.store.create_input_context(repo.session.id, source_type='image', source_description='image.png')
    return repo, context


@pytest.mark.parametrize('backend', ImageStorage.supported_formats())
def test_exact_image_roundtrip_and_independent_ownership(backend):
    repo, context = make_repo()
    repo.images.select_backend(backend)
    pixels = np.arange(105, dtype=np.uint8).reshape(5, 7, 3).copy()
    expected = pixels.copy()
    frame = Frame(pixels, None, '', metadata=FrameMetadata('image'))
    first = repo.store.create_artifact(context.id, 'image', initial=True)
    second = repo.store.create_artifact(context.id, 'image', initial=True)
    repo.register_image(first.id, frame.image)
    repo.register_image(second.id, frame.image)
    assert first.id != second.id and repo.image_format(first.id) == backend
    frame.image[:] = 0
    repo.images.select_backend(ImageFormat.RAW_RGB)
    restored = repo.payload(first.id)
    assert np.array_equal(restored, expected) and restored.flags.c_contiguous and restored.flags.owndata
    restored[:] = 0
    assert np.array_equal(repo.payload(first.id), expected)
    assert np.array_equal(repo.payload(second.id), expected)


def test_nonimage_payloads_and_live_data_are_independent():
    repo, context = make_repo()
    ref = repo.store.create_artifact(context.id, 'recognition', initial=True)
    result = RecognitionResult(detections=[Detection('grid', .9, (1, 2, 3, 4))], timings={'a': [1]})
    repo.register_payload(ref.id, result)
    result.detections[0].name = 'changed'
    result.timings['a'].append(2)
    saved = repo.payload(ref.id)
    assert saved.detections[0].name == 'grid' and saved.timings == {'a': [1]}
    saved.timings['a'].append(3)
    assert repo.payload(ref.id).timings == {'a': [1]}


def test_clear_running_protection_baseline_and_reuse():
    repo, context = make_repo()
    ref = repo.store.create_artifact(context.id, 'metadata', initial=True)
    live = {'region': [1, 2]}
    repo.register_payload(ref.id, live)
    run = repo.store.create_execution(context.id, 'run')
    repo.store.transition(run.id, Lifecycle.RUNNING)
    with pytest.raises(ValueError, match='running'):
        repo.clear()
    assert repo.payload(ref.id) == live and repo.store.get(context.id) == context
    repo.store.transition(run.id, Lifecycle.COMPLETED)
    repo.store.record_event(run.id, 'finished')
    repo.clear()
    assert repo.store.get(repo.session.id) == repo.session
    assert repo.store.children(repo.session.id) == ()
    with pytest.raises(KeyError):
        repo.payload(ref.id)
    assert live == {'region': [1, 2]}
    fresh = repo.store.create_input_context(repo.session.id, source_type='retained', source_description='live baseline')
    baseline = repo.store.create_artifact(fresh.id, 'metadata', initial=True)
    repo.register_payload(baseline.id, live)
    assert repo.store.artifact_producer(baseline.id) is None
    assert repo.payload(baseline.id) == live
    assert repo.store.create_execution(fresh.id, 'continue').input_context_id == fresh.id


def test_failures_leave_repository_unchanged():
    repo, context = make_repo()
    ref = repo.store.create_artifact(context.id, 'image')
    with pytest.raises(ValueError):
        repo.images.select_backend('jpeg')
    assert repo.images.backend == ImageFormat.RAW_RGB
    with pytest.raises(ValueError):
        repo.register_image(ref.id, np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(KeyError):
        repo.payload(ref.id)
    class BadCopy:
        def __deepcopy__(self, memo):
            raise RuntimeError('failed')
    with pytest.raises(TypeError):
        repo.register_payload(ref.id, BadCopy())
    with pytest.raises(KeyError):
        repo.payload(ref.id)
    repo.register_image(ref.id, np.zeros((2, 2, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        repo.register_payload(ref.id, {})
    with pytest.raises(ValueError, match='decoding'):
        repo.images.decode(StoredImage(ImageFormat.PNG, 2, 2, b'bad'))
    assert repo.payload(ref.id).shape == (2, 2, 3)


@pytest.mark.parametrize('clear_method', ['repository', 'store'])
def test_every_public_clear_releases_payloads_and_keeps_store_usable(clear_method):
    from itertools import count
    import weakref
    from recognition_lab.execution import ExecutionStore

    ticks = [10]
    identities = count()
    store = ExecutionStore(id_factory=lambda: str(next(identities)), monotonic_clock=lambda: ticks[0])
    repo = HistoryRepository(store=store)
    context = store.create_input_context(repo.session.id, source_type='screen', source_description='screen')
    artifact = store.create_artifact(context.id, 'array', initial=True)
    live = np.arange(6)
    repo.register_payload(artifact.id, live)
    retained = weakref.ref(repo._payloads[artifact.id][1])
    work = store.create_execution(context.id, 'run')
    store.transition(work.id, Lifecycle.RUNNING)
    clear = repo.clear if clear_method == 'repository' else store.clear_history
    with pytest.raises(ValueError, match='running'):
        clear()
    assert retained() is not None and np.array_equal(repo.payload(artifact.id), live)
    assert store.get(work.id).status == Lifecycle.RUNNING
    store.transition(work.id, Lifecycle.COMPLETED)
    clear()
    assert retained() is None
    assert repo._payloads == {} and store.children(repo.session.id) == ()
    with pytest.raises(KeyError):
        store.get(artifact.id)
    assert np.array_equal(live, np.arange(6))
    fresh = store.create_input_context(repo.session.id, source_type='retained', source_description='baseline')
    baseline = store.create_artifact(fresh.id, 'array', initial=True)
    repo.register_payload(baseline.id, live)
    assert np.array_equal(repo.payload(baseline.id), live)
    ticks[0] = 9
    with pytest.raises(ValueError, match='backwards'):
        store.create_execution(fresh.id, 'clock regression')
    ticks[0] = 10
    assert store.create_execution(fresh.id, 'continue').input_context_id == fresh.id


def test_store_ownership_is_exclusive_and_standalone_clear_still_works():
    from recognition_lab.execution import ExecutionStore

    store = ExecutionStore()
    repo = HistoryRepository(store=store)
    before = store.get(repo.session.id)
    with pytest.raises(ValueError, match='already belongs'):
        HistoryRepository(store=store)
    assert store.get(repo.session.id) is before
    with pytest.raises(AttributeError):
        repo.store = ExecutionStore()
    standalone = ExecutionStore()
    session = standalone.create_session()
    context = standalone.create_input_context(session.id, source_type='image', source_description='test')
    standalone.clear_history()
    assert standalone.get(session.id) == session
    with pytest.raises(KeyError):
        standalone.get(context.id)


def test_acquisition_duplicate_identity_rejected_without_partial_context():
    from recognition_lab.execution import ExecutionStore

    ids = iter(['session', 'context', 'duplicate', 'duplicate'])
    repo = HistoryRepository(store=ExecutionStore(id_factory=lambda: next(ids)))
    with pytest.raises(ValueError, match='Duplicate'):
        repo.record_acquisition(source_type='image', source_description='image',
                                image=np.zeros((2, 2, 3), dtype=np.uint8), metadata={})
    assert repo.store.children(repo.session.id) == ()
    assert repo._payloads == {}
