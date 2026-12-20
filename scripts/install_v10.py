"""Install only the eight signed-off V10 weight files from a Drive export."""
import argparse
import hashlib
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.mixture import DIGESTS, WEIGHTS, PlacementV10


def install(archive):
    with TemporaryDirectory(dir=WEIGHTS.parent) as temp, zipfile.ZipFile(archive) as z:
        for name, digest in DIGESTS.items():
            raw = z.read(name)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Wrong V10 file: {name}")
            (Path(temp)/name).write_bytes(raw)
        PlacementV10(Path(temp))
        WEIGHTS.mkdir(exist_ok=True)
        for name in DIGESTS:
            (Path(temp)/name).replace(WEIGHTS/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    install(parser.parse_args().archive)
    print("Installed all eight V10 checkpoints")
