from synthetic_scenes.assets.fonts.google import FONT_FAMILIES


# Font categories and eligible pools by split; families are selected uniformly.

FONT_CATEGORY_WEIGHTS = {
    "sans_serif": 40,
    "serif": 15,
    "monospace": 15,
    "handwriting": 5,
    "pixel": 20,
    "display": 5,
}

FONT_POOL_ELIGIBILITY = {
    "training": ("shared", "training"),
    "validation": ("validation",),
    "test": ("test",),
}

FONT_POOLS = {
    "shared": (
        "Arimo", "Roboto", "Inter", "Open Sans", "Noto Sans", "Nunito", "Source Sans 3", "Carlito",
        "Tinos", "Caladea",
        "Cousine", "JetBrains Mono",
    ),
    "training": (
        "Lato", "Poppins", "Oswald",
        "EB Garamond", "Roboto Slab", "Noto Serif", "Bodoni Moda",
        "Space Mono", "IBM Plex Mono", "Inconsolata",
        "Comic Neue", "Kalam",
        "Press Start 2P", "VT323", "Pixelify Sans", "Silkscreen", "Tiny5",
        "Audiowide",
    ),
    "validation": (
        "Quicksand", "Rubik",
        "Bitter",
        "Ubuntu Mono",
        "Caveat",
        "DotGothic16",
        "Chakra Petch",
    ),
    "test": (
        "Comfortaa", "Ubuntu",
        "Playfair Display",
        "Source Code Pro",
        "Patrick Hand",
        "Jersey 10",
        "Orbitron",
    ),
}

_FAMILY_CATEGORIES = {
    name: category
    for category, subcategories in FONT_FAMILIES.items()
    for families in subcategories.values()
    for name in families
}


def pool_families(pool, category):
    """Filter in production order, independent of research grouping order."""
    return tuple(name for name in FONT_POOLS[pool] if _FAMILY_CATEGORIES[name] == category)


FONT_BOLD_PROBABILITY = 0.50

FONT_SCALE_RANGE = (0.60, 0.80)

FONT_DISTORTION_PROBABILITY = 0.50

FONT_SX_RANGE = (0.85, 1.15)

FONT_SY_RANGE = (0.90, 1.10)

FONT_DISPLACEMENT_PROBABILITY = 0.50

FONT_DX_RANGE = (-0.05, 0.05)

FONT_DY_RANGE = (-0.05, 0.05)
