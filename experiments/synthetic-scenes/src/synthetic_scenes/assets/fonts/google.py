import shutil
from pathlib import Path

from tqdm import tqdm

from ..git_download import clone_repository, sparse_checkout
from ..paths import ASSET_DIR


REPO_URL = "https://github.com/google/fonts.git"
SOURCE = ASSET_DIR / "sources" / "google-fonts"
DESTINATION = ASSET_DIR / "fonts"
LICENSE_NAMES = {"OFL.txt", "LICENSE.txt", "LICENCE.txt", "UFL.txt"}
FONT_EXTENSIONS = {".ttf", ".otf"}


FONT_FAMILIES = {
    "training": {
        "sans_serif": {
            "Arimo": "ofl/arimo",
            "Lato": "ofl/lato",
            "Poppins": "ofl/poppins",
            "Nunito": "ofl/nunito",
            "Oswald": "ofl/oswald",
        },
        "serif": {
            "Tinos": "ofl/tinos",
            "EB Garamond": "ofl/ebgaramond",
            "Roboto Slab": "apache/robotoslab",
            "Bodoni Moda": "ofl/bodonimoda",
            "Lora": "ofl/lora",
        },
        "monospace": {
            "Cousine": "ofl/cousine",
            "JetBrains Mono": "ofl/jetbrainsmono",
            "Space Mono": "ofl/spacemono",
            "IBM Plex Mono": "ofl/ibmplexmono",
            "Inconsolata": "ofl/inconsolata",
        },
        "handwriting": {
            "Comic Neue": "ofl/comicneue",
            "Kalam": "ofl/kalam",
            "Caveat": "ofl/caveat",
        },
        "pixel": {
            "Press Start 2P": "ofl/pressstart2p",
            "VT323": "ofl/vt323",
            "Pixelify Sans": "ofl/pixelifysans",
            "Silkscreen": "ofl/silkscreen",
            "Tiny5": "ofl/tiny5",
        },
        "display": {
            "Orbitron": "ofl/orbitron",
            "Anton": "ofl/anton",
            "Allerta Stencil": "ofl/allertastencil",
        },
    },
    "validation": {
        "sans_serif": {
            "Roboto": "ofl/roboto",
            "Quicksand": "ofl/quicksand",
        },
        "serif": {
            "Bitter": "ofl/bitter",
        },
        "monospace": {
            "Ubuntu Mono": "ufl/ubuntumono",
        },
        "pixel": {
            "DotGothic16": "ofl/dotgothic16",
        },
        "display": {
            "Audiowide": "ofl/audiowide",
        },
    },
    "test": {
        "sans_serif": {
            "Inter": "ofl/inter",
            "Comfortaa": "ofl/comfortaa",
        },
        "serif": {
            "Playfair Display": "ofl/playfairdisplay",
        },
        "monospace": {
            "Source Code Pro": "ofl/sourcecodepro",
        },
        "handwriting": {
            "Patrick Hand": "ofl/patrickhand",
        },
        "pixel": {
            "Jersey 10": "ofl/jersey10",
        },
    },
}


def download() -> None:
    marker = DESTINATION / ".complete"

    if marker.is_file():
        return

    paths = [
        path
        for categories in FONT_FAMILIES.values()
        for families in categories.values()
        for path in families.values()
    ]
    clone_repository(REPO_URL, SOURCE)
    sparse_checkout(SOURCE, paths)

    if DESTINATION.exists():
        shutil.rmtree(DESTINATION)

    DESTINATION.mkdir(parents=True, exist_ok=True)

    for family_path in tqdm(paths, desc="Copying Google Fonts", unit="family"):
        source = SOURCE / family_path
        destination = DESTINATION / Path(family_path).name
        fonts = [
            path for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in FONT_EXTENSIONS
        ]
        if not fonts:
            raise FileNotFoundError(f"No font files in {source}")
        empty_fonts = [path for path in fonts if path.stat().st_size == 0]
        if empty_fonts:
            raise ValueError(f"Empty font files: {empty_fonts}")
        licenses = [
            path for path in source.rglob("*")
            if path.is_file() and path.name in LICENSE_NAMES
        ]
        if not licenses:
            print(f"WARNING {destination.name}: no recognized license file")
        for path in fonts + licenses:
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    marker.touch()
