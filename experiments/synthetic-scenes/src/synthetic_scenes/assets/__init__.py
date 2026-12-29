"""Shared asset preparation for dataset exporters."""


def prepare_generation_assets(*, fonts=True, wallpapers=()):
    """Prepare required resources in the parent and return worker wallpaper paths."""
    if fonts:
        from .fonts import google

        google.download()
    if not wallpapers:
        return {}
    from .wallpapers.getters import resolve_wallpapers

    assets = {}
    for category in wallpapers:
        paths = resolve_wallpapers(category)
        if not paths or any(path.stat().st_size == 0 for path in paths):
            raise ValueError(f"Incomplete wallpaper assets for {category}")
        assets[category] = tuple(map(str, paths))
    return assets
