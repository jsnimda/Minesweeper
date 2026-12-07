"""Dependency-free capture and image budget calculations."""


def capture_size(native_size, resize_factor):
    """Return rounded capture dimensions, with a minimum of one pixel per axis."""
    return tuple(max(1, round(axis * resize_factor)) for axis in native_size)


def capture_scale(native_size, captured_size):
    """Return actual horizontal and vertical scales after rounding."""
    return tuple(captured / native for native, captured in zip(native_size, captured_size, strict=True))


def within_image_budget(size, budget):
    """Check positive integer dimensions against both standalone limits."""
    return (len(size) == 2 and all(type(v) is int and 0 < v <= budget['max_dimension'] for v in size)
            and size[0] * size[1] <= budget['max_pixels'])
