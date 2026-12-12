"""Resolve requested execution devices."""


def device_for(name):
    import torch
    if name == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available() or name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError(f'{name} is not available')
    if name not in ('cpu', 'cuda', 'mps'):
        raise ValueError('Unknown device')
    return name
