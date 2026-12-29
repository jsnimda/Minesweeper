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
    "sans_serif": {
        "neo_grotesque": {
            "Arimo": "ofl/arimo",
            "Roboto": "ofl/roboto",
            "Inter": "ofl/inter",
            "Noto Sans": "ofl/notosans",
            "Libre Franklin": "ofl/librefranklin",
            "Public Sans": "ofl/publicsans",
            "Archivo": "ofl/archivo",
            "Barlow": "ofl/barlow",
        },
        "humanist": {
            "Open Sans": "ofl/opensans",
            "Source Sans 3": "ofl/sourcesans3",
            "Carlito": "ofl/carlito",
            "Lato": "ofl/lato",
            "Ubuntu": "ufl/ubuntu",
            "Fira Sans": "ofl/firasans",
            "PT Sans": "ofl/ptsans",
            "Cabin": "ofl/cabin",
            "Asap": "ofl/asap",
        },
        "geometric": {
            "Poppins": "ofl/poppins",
            "Montserrat": "ofl/montserrat",
            "Outfit": "ofl/outfit",
            "Jost": "ofl/jost",
            "Manrope": "ofl/manrope",
            "Urbanist": "ofl/urbanist",
            "Rubik": "ofl/rubik",
        },
        "rounded": {
            "Nunito": "ofl/nunito",
            "Quicksand": "ofl/quicksand",
            "Comfortaa": "ofl/comfortaa",
            "Varela Round": "ofl/varelaround",
            "Fredoka": "ofl/fredoka",
            "Dosis": "ofl/dosis",
        },
        "condensed": {
            "Oswald": "ofl/oswald",
            "Roboto Condensed": "ofl/robotocondensed",
            "Barlow Condensed": "ofl/barlowcondensed",
            "Fira Sans Condensed": "ofl/firasanscondensed",
            "Archivo Narrow": "ofl/archivonarrow",
        }
    },
    "serif": {
        "old_style": {
            "EB Garamond": "ofl/ebgaramond",
            "Crimson Text": "ofl/crimsontext",
            "Alegreya": "ofl/alegreya",
            "Lora": "ofl/lora",
        },
        "transitional": {
            "Tinos": "ofl/tinos",
            "Caladea": "ofl/caladea",
            "Noto Serif": "ofl/notoserif",
            "Libre Baskerville": "ofl/librebaskerville",
            "PT Serif": "ofl/ptserif",
            "Merriweather": "ofl/merriweather",
        },
        "high_contrast": {
            "Bodoni Moda": "ofl/bodonimoda",
            "Playfair Display": "ofl/playfairdisplay",
        },
        "slab_serif": {
            "Roboto Slab": "apache/robotoslab",
            "Bitter": "ofl/bitter",
            "Arvo": "ofl/arvo",
            "Zilla Slab": "ofl/zillaslab",
        }
    },
    "monospace": {
        "conventional": {
            "Cousine": "ofl/cousine",
            "JetBrains Mono": "ofl/jetbrainsmono",
            "IBM Plex Mono": "ofl/ibmplexmono",
            "Inconsolata": "ofl/inconsolata",
            "Ubuntu Mono": "ufl/ubuntumono",
            "Source Code Pro": "ofl/sourcecodepro",
            "Roboto Mono": "ofl/robotomono",
            "Fira Mono": "ofl/firamono",
            "Fira Code": "ofl/firacode",
            "Noto Sans Mono": "ofl/notosansmono",
        },
        "stylized": {
            "Space Mono": "ofl/spacemono",
            "DM Mono": "ofl/dmmono",
            "Anonymous Pro": "ofl/anonymouspro",
            "Red Hat Mono": "ofl/redhatmono",
        }
    },
    "pixel": {
        "conventional": {
            "Pixelify Sans": "ofl/pixelifysans",
            "VT323": "ofl/vt323",
            "DotGothic16": "ofl/dotgothic16",
        },
        "arcade": {
            "Press Start 2P": "ofl/pressstart2p",
            "Silkscreen": "ofl/silkscreen",
            "Tiny5": "ofl/tiny5",
            "Micro 5": "ofl/micro5",
        },
        "stylized": {
            "Jersey 10": "ofl/jersey10",
            "Jersey 15": "ofl/jersey15",
            "Jersey 20": "ofl/jersey20",
            "Jersey 25": "ofl/jersey25",
            "Jacquard 12": "ofl/jacquard12",
        },
        "dot_matrix": {
            "Doto": "ofl/doto",
            "Handjet": "ofl/handjet",
        }
    },
    "display": {
        "headline": {
            "Anton": "ofl/anton",
            "Bebas Neue": "ofl/bebasneue",
            "Teko": "ofl/teko",
            "Russo One": "ofl/russoone",
        },
        "futuristic": {
            "Audiowide": "ofl/audiowide",
            "Chakra Petch": "ofl/chakrapetch",
            "Orbitron": "ofl/orbitron",
            "Rajdhani": "ofl/rajdhani",
            "Exo 2": "ofl/exo2",
            "Oxanium": "ofl/oxanium",
        },
        "decorative": {
            "Bungee": "ofl/bungee",
            "Black Ops One": "ofl/blackopsone",
        }
    },
    "handwriting": {
        "printed": {
            "Comic Neue": "ofl/comicneue",
            "Patrick Hand": "ofl/patrickhand",
            "Patrick Hand SC": "ofl/patrickhandsc",
            "Architects Daughter": "ofl/architectsdaughter",
            "Playpen Sans": "ofl/playpensans",
        },
        "informal": {
            "Kalam": "ofl/kalam",
            "Caveat": "ofl/caveat",
            "Indie Flower": "ofl/indieflower",
            "Shadows Into Light": "ofl/shadowsintolight",
        },
        "marker": {
            "Permanent Marker": "apache/permanentmarker",
        }
    }
}


def inventory_paths(inventory=None):
    """Return sorted unique upstream directories, independent of classification."""
    inventory = FONT_FAMILIES if inventory is None else inventory
    return sorted({
        path
        for subcategories in inventory.values()
        for families in subcategories.values()
        for path in families.values()
    })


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

    print("Preparing Google Fonts for the current inventory", flush=True)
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
