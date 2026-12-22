"""Dump raw RGB PNGs + Python hashes for the Node parity test (deterministic)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.vision.photo_shield import phash_dhash_rgb  # noqa: E402

OUT = ROOT / "reports" / "parity"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    src = ROOT / "data" / "demo_assets" / "oxford_samples"
    files = sorted(src.glob("*.webp"))
    assert len(files) == 16
    manifest = []
    rng = np.random.default_rng(42)
    # synthetic 300x230 gradient+noise image (edge case: non-square, odd sizes)
    xs = np.linspace(0, 255, 300)
    yy, xx = np.meshgrid(np.arange(230), np.arange(300), indexing="xy")
    grad = (np.sin(xx / 37.0) * 60 + np.cos(yy / 23.0) * 60 + 128)
    syn = np.dstack([grad, (grad * xx / 300.0 * 2), (255 - grad * yy / 230.0)])
    syn = np.clip(syn + rng.normal(0, 8, syn.shape), 0, 255).astype(np.uint8)
    Image.fromarray(syn).save(OUT / "synthetic_rgb.png")
    files = files + [OUT / "synthetic_rgb.png"]
    for p in files:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        png = OUT / (p.stem + ".rgb.png")
        rgb.save(png)
        arr = np.asarray(rgb, dtype=np.uint8)
        h = hashlib.sha256(png.read_bytes()).hexdigest()
        hashes = phash_dhash_rgb(arr, rgb.width, rgb.height)
        manifest.append({"file": png.name, "sha256_rgb_png": h,
                         "width": rgb.width, "height": rgb.height, **hashes})
    (OUT / "python_hashes.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {len(manifest)} hashes to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
