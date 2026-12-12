"""Representative, dataset-free model preparation for the loading worker."""
from time import perf_counter

import numpy as np
from PIL import Image

from ..devices import device_for


def synchronize(device):
    import torch
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()


def preparation_request_key(pipeline, key, settings):
    """Identify relevant settings even when device resolution is unavailable."""
    extra = (settings.imgsz, settings.confidence) if key == 'yolo' else (settings.batch_size,) if key == 'phase' else ()
    if key == 'cell':
        extra = (pipeline.cell_batch_policy,)
    return (getattr(pipeline, key + '_id'), id(getattr(pipeline, key)), settings.device, *extra)


def preparation_key(pipeline, key, settings):
    request = preparation_request_key(pipeline, key, settings)
    device = device_for(settings.device)
    if key == 'cell':
        from cell_recognition.encoder_batch import resolve_batch_policy
        return (*request[:2], device, resolve_batch_policy(device, pipeline.cell_batch_policy).active_buckets)
    return (*request[:2], device, *request[3:])


def _warm_cell_buckets(loaded, device, buckets):
    import torch
    from cell_recognition.encoder_batch import encode_batch

    spec = loaded.spec
    if spec.is_adaptive:
        # Variable pitch has no single fixed shape. Prepare one representative resolution.
        config = loaded.metadata['preprocessing']
        encoder = loaded.model.encoder
        height = width = (config.get('min_size', encoder.min_input_size)
                          + config.get('max_size', encoder.max_input_size)) // 2
    else:
        height, width = spec.input_height, spec.input_width
    synchronize(device)
    start = perf_counter()
    for batch in buckets:
        inputs = torch.zeros((batch, spec.input_channels, height, width), dtype=torch.float32, device=device)
        encode_batch(loaded, inputs)
    synchronize(device)
    elapsed = (perf_counter() - start) * 1000
    return f'encoder buckets {buckets} at {height}×{width} ({elapsed:.3f} ms included)'


def warm_model(pipeline, key, settings, progress):
    import torch
    device = device_for(settings.device)
    model = getattr(pipeline, key)
    device_ms = None
    if key == 'phase':
        progress(key, 'Preparing geometry device…')
        start = perf_counter()
        previous_device = next(model.parameters()).device
        try:
            model.to(device).eval()
            synchronize(device)
        except Exception:
            try:
                model.to(previous_device)
                if next(model.parameters()).device != previous_device:
                    raise RuntimeError('geometry device recovery did not restore the original device')
                synchronize(previous_device.type)
            except Exception:
                pipeline.unload_phase()
            raise
        device_ms = (perf_counter() - start) * 1000
    progress(key, f'Warming up {dict(yolo="detection", phase="geometry", cell="cell recognition", numeric="numeric recognition")[key]} model…')
    start = perf_counter()
    with torch.inference_mode():
        if key == 'yolo':
            model.model.eval()
            previous_predictor = getattr(model, 'predictor', None)
            try:
                model.predict(source=Image.new('RGB', (2940, 1912)), imgsz=settings.imgsz,
                              conf=settings.confidence, device=device, verbose=False)
            except Exception:
                if getattr(model, 'predictor', None) is not previous_predictor:
                    model.predictor = previous_predictor
                raise
            shapes = 'RGB 2940×1912'
        elif key == 'phase':
            from grid_geometry.preprocessing import DEFAULT_CANVAS_SIZE
            from grid_geometry.recognition.predictor import ModelPredictor
            width, height = getattr(model, 'input_size', DEFAULT_CANVAS_SIZE)
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            mask = np.ones((height, width), dtype=bool)
            predictor = ModelPredictor(model, device, batch_size=settings.batch_size)
            predictor([canvas], [mask])
            if settings.batch_size > 1:
                predictor([canvas] * settings.batch_size, [mask] * settings.batch_size)
            shapes = f'RGB {width}×{height}; batches 1' + (f', {settings.batch_size}' if settings.batch_size > 1 else '')
        elif key == 'cell':
            from cell_recognition.encoder_batch import resolve_batch_policy
            from cell_recognition.inference import recognize_board
            model.model.eval()
            image = np.zeros((16 * 32, 30 * 32, 3), dtype=np.uint8)
            recognize_board(model, image, np.arange(31) * 32, np.arange(17) * 32)
            shapes = '30×16 board; 480 valid cells, 32 px pitch'
            buckets = resolve_batch_policy(device, pipeline.cell_batch_policy).active_buckets
            if buckets:
                shapes += '; ' + _warm_cell_buckets(model, device, buckets)
        else:
            from numeric_recognition.inference import recognize_numeric
            model.model.eval()
            for size in ((32, 16), (48, 24), (64, 32)):
                recognize_numeric(model, Image.new('RGB', size))
            shapes = 'RGB 32×16, 48×24, 64×32'
        synchronize(device)
        if not still_on_device(pipeline, key, settings):
            raise RuntimeError(f'actual execution device differs from {device}')
    return device, shapes, device_ms, (perf_counter() - start) * 1000


def still_on_device(pipeline, key, settings):
    """Recognition can move a model after its last preparation."""
    device = device_for(settings.device)
    model = getattr(pipeline, key)
    if key == 'yolo':
        predictor = getattr(model, 'predictor', None)
        backend = getattr(predictor, 'model', None)
        actual = getattr(backend, 'device', None)
    elif key == 'phase':
        actual = next(model.parameters()).device
    else:
        actual = next(model.model.parameters()).device
    return actual is not None and str(actual).split(':')[0] == device
