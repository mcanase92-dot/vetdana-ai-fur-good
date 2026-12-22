"""Reproducible download of Oxford-IIIT Pet Dataset images archive (VGG Oxford, CC BY-SA 4.0)."""
import sys
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "images.tar.gz"
URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"GET {URL} -> {OUT}", flush=True)
    urllib.request.urlretrieve(URL, OUT)
    print(f"DONE size={OUT.stat().st_size}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
