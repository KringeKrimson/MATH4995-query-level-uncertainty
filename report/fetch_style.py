"""Install the exact NeurIPS 2026 style from the official archive."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = (
    "https://media.neurips.cc/Conferences/NeurIPS2026/"
    "Formatting_Instructions_For_NeurIPS_2026.zip"
)
ARCHIVE_SHA256 = "82473931e3ef710fcd3f4a8cd4119b9de32e56825f90f9e5a6d55f2d01b817d9"
STYLE_SHA256 = "c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a"
STYLE = Path(__file__).with_name("neurips_2026.sty")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a local copy of the official ZIP.")
    args = parser.parse_args()
    if args.archive:
        archive = args.archive.read_bytes()
    elif STYLE.is_file() and hashlib.sha256(STYLE.read_bytes()).hexdigest() == STYLE_SHA256:
        print(f"Verified {STYLE.name}")
        return
    else:
        with urlopen(URL, timeout=30) as response:
            archive = response.read()
    if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise SystemExit("The archive does not match the pinned official template.")
    with ZipFile(BytesIO(archive)) as package:
        style = package.read(STYLE.name)
    if hashlib.sha256(style).hexdigest() != STYLE_SHA256:
        raise SystemExit("The style does not match the pinned official template.")
    STYLE.write_bytes(style)
    print(f"Verified and installed {STYLE.name}")


if __name__ == "__main__":
    main()
