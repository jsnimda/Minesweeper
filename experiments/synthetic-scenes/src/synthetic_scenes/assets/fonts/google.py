import hashlib
import json
import shutil
from pathlib import Path

from tqdm import tqdm

from ..git_download import clone_repository, run_git, sparse_checkout
from ..paths import ASSET_DIR


REPO_URL = "https://github.com/google/fonts.git"
SOURCE = ASSET_DIR / "sources" / "google-fonts"
DESTINATION = ASSET_DIR / "fonts"
LICENSE_NAMES = {"OFL.txt", "LICENSE.txt", "LICENCE.txt", "UFL.txt"}
FONT_EXTENSIONS = {".ttf", ".otf"}


FONT_FAMILIES = {
    "shared": {
        "sans_serif": {
            "Arimo": "ofl/arimo",
            "Roboto": "ofl/roboto",
            "Inter": "ofl/inter",
            "Open Sans": "ofl/opensans",
            "Noto Sans": "ofl/notosans",
            "Nunito": "ofl/nunito",
            "Source Sans 3": "ofl/sourcesans3",
            "Carlito": "ofl/carlito",
        },
        "serif": {
            "Tinos": "ofl/tinos",
            "Caladea": "ofl/caladea",
        },
        "monospace": {
            "Cousine": "ofl/cousine",
            "JetBrains Mono": "ofl/jetbrainsmono",
        },
    },
    "training": {
        "sans_serif": {
            "Lato": "ofl/lato",
            "Poppins": "ofl/poppins",
            "Oswald": "ofl/oswald",
        },
        "serif": {
            "EB Garamond": "ofl/ebgaramond",
            "Roboto Slab": "apache/robotoslab",
            "Noto Serif": "ofl/notoserif",
            "Bodoni Moda": "ofl/bodonimoda",
        },
        "monospace": {
            "Space Mono": "ofl/spacemono",
            "IBM Plex Mono": "ofl/ibmplexmono",
            "Inconsolata": "ofl/inconsolata",
        },
        "handwriting": {
            "Comic Neue": "ofl/comicneue",
            "Kalam": "ofl/kalam",
        },
        "pixel": {
            "Press Start 2P": "ofl/pressstart2p",
            "VT323": "ofl/vt323",
            "Pixelify Sans": "ofl/pixelifysans",
            "Silkscreen": "ofl/silkscreen",
            "Tiny5": "ofl/tiny5",
        },
        "display": {
            "Audiowide": "ofl/audiowide",
        },
    },
    "validation": {
        "sans_serif": {
            "Quicksand": "ofl/quicksand",
            "Rubik": "ofl/rubik",
        },
        "serif": {
            "Bitter": "ofl/bitter",
        },
        "monospace": {
            "Ubuntu Mono": "ufl/ubuntumono",
        },
        "handwriting": {
            "Caveat": "ofl/caveat",
        },
        "pixel": {
            "DotGothic16": "ofl/dotgothic16",
        },
        "display": {
            "Chakra Petch": "ofl/chakrapetch",
        },
    },
    "test": {
        "sans_serif": {
            "Comfortaa": "ofl/comfortaa",
            "Ubuntu": "ufl/ubuntu",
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
        "display": {
            "Orbitron": "ofl/orbitron",
        },
    },
}

def inventory_paths(inventory=None):
    """Return sorted unique upstream directories, independent of pool placement."""
    inventory = FONT_FAMILIES if inventory is None else inventory
    return sorted({path for categories in inventory.values()
                   for families in categories.values() for path in families.values()})


def inventory_fingerprint(inventory=None):
    payload = json.dumps(inventory_paths(inventory), ensure_ascii=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _valid_assets(paths):
    for family_path in paths:
        directory = DESTINATION / Path(family_path).name
        fonts = [path for path in directory.rglob('*')
                 if path.is_file() and path.suffix.lower() in FONT_EXTENSIONS]
        if not fonts or any(path.stat().st_size == 0 for path in fonts):
            return False
    return True


def download() -> None:
    marker = DESTINATION / ".complete"

    paths = inventory_paths()
    fingerprint = inventory_fingerprint()
    if marker.is_file() and marker.read_text() == fingerprint and _valid_assets(paths):
        return

    # An interrupted preparation must not retain a marker for this inventory.
    marker.unlink(missing_ok=True)
    clone_repository(REPO_URL, SOURCE)
    sparse_checkout(SOURCE, paths)
    if any(not (SOURCE / path).is_dir() for path in paths):
        # A previously cloned shallow checkout may predate an inventory entry.
        run_git('-C', str(SOURCE), 'fetch', '--quiet', '--depth', '1', 'origin', 'HEAD')
        run_git('-C', str(SOURCE), 'checkout', '--quiet', 'FETCH_HEAD')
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

    if not _valid_assets(paths):
        raise ValueError("Prepared font assets failed validation")
    marker.write_text(fingerprint)
