"""Read-only observation presentation in explicitly named coordinate spaces."""
import numpy as np
from PIL import Image

INITIAL_COLOR = 0xff72aaff
RETRY_COLOR = 0xffffb45c


def canvas_bounds(tile):
    """Full input canvas in screenshot pixels, including unknown padding."""
    return tuple(map(float, tile.input_to_screen((0, 0, *tile.image.size))))


def mask_image(tile):
    """White known, black unknown; exactly the retained input mask."""
    return Image.fromarray(np.asarray(tile.known_mask, dtype=np.uint8) * 255).convert('RGB')


def observation_role(search, index):
    return 'Initial' if index in search.initial_indices else 'Retry'
