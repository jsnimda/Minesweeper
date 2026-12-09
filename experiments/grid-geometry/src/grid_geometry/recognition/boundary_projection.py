"""Device-side directional boundary reductions for the boundary-first path."""
import torch

from ..representation import CHANNEL_COUNT


def project_boundary_batch(fields, known_masks):
    """Return X (B, 2, 3, W) and Y (B, 2, 3, H) packed projections.

    Side order is left/right and top/bottom. Rows contain response sum,
    observed count and supporting count at the existing 0.5 probability floor.
    Inputs are finite activated fields. Accumulate in float64 on CPU/CUDA
    to match the dense extractor; MPS does not support float64.
    """
    if (fields.ndim != 4 or fields.shape[1] != CHANNEL_COUNT
            or min(fields.shape) < 1 or not fields.is_floating_point()):
        raise ValueError("expected floating fields of shape (B, 9, H, W)")
    if (known_masks.shape != (fields.shape[0], *fields.shape[2:])
            or known_masks.dtype != torch.bool or known_masks.device != fields.device):
        raise ValueError("expected matching boolean known masks on the fields device")
    dtype = torch.float32 if fields.device.type == "mps" else torch.float64
    outputs = []
    known = known_masks[:, None]
    for first, dimension in ((5, 2), (7, 3)):
        values = fields[:, first:first + 2]
        response = torch.where(known, values, 0).sum(dim=dimension, dtype=dtype)
        observed = known.sum(dim=dimension, dtype=dtype).expand_as(response)
        support = (known & (values >= 0.5)).sum(dim=dimension, dtype=dtype)
        outputs.append(torch.stack((response, observed, support), dim=2))
    return outputs[0], outputs[1]


def boundary_projections_to_cpu(x, y):
    """Transfer packed vectors only, in left/right/top/bottom order."""
    if (x.ndim != 4 or y.ndim != 4 or x.shape[1:3] != (2, 3)
            or y.shape[1:3] != (2, 3) or x.shape[0] != y.shape[0]):
        raise ValueError("expected matching packed boundary projection batches")
    x = x.detach().cpu().numpy()
    y = y.detach().cpu().numpy()
    return tuple((a[0], a[1], b[0], b[1]) for a, b in zip(x, y))
