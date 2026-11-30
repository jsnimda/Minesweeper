from .wallpapers import artwork, photographs
from .minesweeper import windows7 as minesweeper_windows7
from .fonts import google as google_fonts


def prepare() -> None:
    artwork.download()
    photographs.download()
    minesweeper_windows7.download()
    google_fonts.download()


if __name__ == "__main__":
    prepare()
