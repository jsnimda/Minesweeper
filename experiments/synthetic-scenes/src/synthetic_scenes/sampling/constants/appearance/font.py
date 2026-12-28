from synthetic_scenes.assets.fonts.google import FONT_FAMILIES


# Font categories and eligible pools by split; families are selected uniformly.

_SHARED_CATEGORY_WEIGHTS = {
    "sans_serif": 40,
    "serif": 15,
    "monospace": 15,
}

SAFE_FONT_CATEGORY_WEIGHTS = {
    **_SHARED_CATEGORY_WEIGHTS,
    "handwriting": 0,
    "pixel": 0,
    "display": 0,
}
EXTENDED_FONT_CATEGORY_WEIGHTS = {
    **_SHARED_CATEGORY_WEIGHTS,
    "handwriting": 5,
    "pixel": 20,
    "display": 5,
}

FONT_POOL_ELIGIBILITY = {
    "training": ("shared", "training"),
    "validation": ("shared", "validation"),
    "test": ("shared", "test"),
}

FONT_POOLS = {
    "shared": (
        "Arimo", "Roboto", "Inter", "Open Sans", "Noto Sans", "Nunito", "Carlito",
        "Tinos", "Caladea", "Noto Serif",
        "Cousine", "Noto Sans Mono",
        "Pixelify Sans", "VT323",
        "Anton", "Exo 2",
        "Comic Neue", "Kalam",
    ),
    "training": (
        "Libre Franklin", "Public Sans", "Archivo", "Barlow", "Source Sans 3", "Lato",
        "Fira Sans", "Cabin", "Asap", "Poppins", "Montserrat", "Outfit", "Jost", "Urbanist",
        "Varela Round", "Fredoka", "Roboto Condensed", "Barlow Condensed", "Fira Sans Condensed",
        "Archivo Narrow",
        "EB Garamond", "Crimson Text", "Alegreya", "Lora", "Libre Baskerville", "PT Serif",
        "Merriweather", "Roboto Slab", "Zilla Slab",
        "JetBrains Mono", "IBM Plex Mono", "Inconsolata", "Roboto Mono", "Fira Mono",
        "Fira Code", "Anonymous Pro", "Red Hat Mono",
        "Press Start 2P", "Silkscreen", "Tiny5", "Micro 5", "Jersey 10", "Jersey 15",
        "Jersey 20", "Jersey 25",
        "Bebas Neue", "Teko", "Russo One", "Audiowide", "Rajdhani", "Oxanium",
        "Playpen Sans", "Indie Flower", "Shadows Into Light", "Permanent Marker",
    ),
    "validation": (
        "Quicksand", "Rubik", "PT Sans", "Oswald",
        "Bitter", "Playfair Display",
        "Ubuntu Mono", "DM Mono",
        "DotGothic16", "Doto",
        "Chakra Petch", "Bungee",
        "Caveat", "Architects Daughter",
    ),
    "test": (
        "Comfortaa", "Ubuntu", "Manrope", "Dosis",
        "Bodoni Moda", "Arvo",
        "Source Code Pro", "Space Mono",
        "Jacquard 12", "Handjet",
        "Orbitron", "Black Ops One",
        "Patrick Hand", "Patrick Hand SC",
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

SAFE_FONT_DISTORTION_PROBABILITY = 0.0
SAFE_FONT_SX_RANGE = (1.0, 1.0)
SAFE_FONT_SY_RANGE = (1.0, 1.0)
SAFE_FONT_DISPLACEMENT_PROBABILITY = 0.0
SAFE_FONT_DX_RANGE = (0.0, 0.0)
SAFE_FONT_DY_RANGE = (0.0, 0.0)

EXTENDED_FONT_DISTORTION_PROBABILITY = 0.50
EXTENDED_FONT_SX_RANGE = (0.85, 1.15)
EXTENDED_FONT_SY_RANGE = (0.90, 1.10)
EXTENDED_FONT_DISPLACEMENT_PROBABILITY = 0.50
EXTENDED_FONT_DX_RANGE = (-0.05, 0.05)
EXTENDED_FONT_DY_RANGE = (-0.05, 0.05)
