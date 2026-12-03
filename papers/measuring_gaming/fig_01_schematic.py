"""Copy the static introductory schematic."""
from pathlib import Path
import shutil

from lib.setup_io import arguments


def main():
    args = arguments(__doc__)
    args.output.mkdir(parents=True, exist_ok=True)
    name = 'fig_1_measuring_gaming_compact.pdf'
    shutil.copyfile(Path(__file__).resolve().parent / 'assets' / name, args.output / name)


if __name__ == '__main__':
    main()
