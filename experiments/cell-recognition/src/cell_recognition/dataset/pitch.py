"""Resolution policy and pure raster/lattice calculations (no renderer dependency)."""
import math

PITCH_BANDS = ((8, 10, 10), (10, 12, 15), (12, 16, 20), (16, 24, 25),
               (24, 32, 20), (32, 48, 8), (48, 64, 2))


def validate_pitch_policy(native_probability, bands):
    if type(native_probability) not in (int, float) or not 0 <= native_probability <= 1:
        raise ValueError('Invalid native_probability')
    if not isinstance(bands, (tuple, list)) or not bands:
        raise ValueError('Invalid pitch_distribution')
    result = []
    for band in bands:
        if (not isinstance(band, (tuple, list)) or len(band) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in band)):
            raise ValueError('Invalid pitch_distribution band')
        lo, hi, weight = band
        if not 8 <= lo < hi <= 64 or weight < 0 or (result and lo < result[-1][1]):
            raise ValueError('Invalid pitch_distribution band')
        result.append(tuple(band))
    if not math.isfinite(sum(b[2] for b in result)) or sum(b[2] for b in result) <= 0:
        raise ValueError('Invalid pitch_distribution weights')
    return tuple(result)


def sample_pitch(rng, native_probability, bands):
    path = 'native' if rng.random() < native_probability else 'scaled'
    lo, hi, _ = rng.choices(bands, weights=[b[2] for b in bands], k=1)[0]
    return path, rng.uniform(lo, hi)


def padded_size(grid_size, gap):
    pad = (gap + 1) // 2
    return tuple(n + 2 * pad for n in grid_size)


def lattice_edges(count, pitch, gap, scale):
    origin = (gap + 1) // 2 - gap / 2
    return [(origin + i * pitch) * scale for i in range(count + 1)]


def capture_factor(path, requested_pitch, native_pitch, size):
    """One scalar resize, constrained so actual raster pitches stay in [8,32]."""
    if path == 'native':
        return 1.
    factor = min(requested_pitch, 32.) / native_pitch
    # Integer raster sizes must not put either realized axis beyond the limits.
    lower = max((math.ceil(8 * n / native_pitch) - .499999999) / n for n in size)
    upper = min((math.floor(32 * n / native_pitch) + .499999999) / n for n in size)
    return min(upper, max(lower, factor))


def extraction_size(pitch_x, pitch_y):
    """Square tensor size; retain both exact pitches for source sampling."""
    return max(8, min(32, round((pitch_x + pitch_y) / 2)))
