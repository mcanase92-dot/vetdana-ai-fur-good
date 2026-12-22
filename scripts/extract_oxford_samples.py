"""Extract curated 16 Oxford-IIIT samples (11 cats + 5 dogs) from images.tar.gz.

Oxford-IIIT Pet Dataset (Parkhi et al., 2012) — CC BY-SA 4.0, official VGG
source: https://www.robots.ox.ac.uk/~vgg/data/pets/  Selection is deterministic
(manifest below) so the pipeline is reproducible and auditable.
"""
import json
import sys
import tarfile
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parent.parent
TAR = ROOT / "data" / "raw" / "images.tar.gz"
OUT = ROOT / "data" / "demo_assets" / "oxford_samples"

# Deterministic curated manifest: 11 cats + 5 dogs, varied breeds.
# (tar member, species, breed display, center-crop square frac, min short side)
MANIFEST = [
    ("images/Bengal_5.jpg", "cat", "Bengal", 1.0, 200),
    ("images/Sphynx_31.jpg", "cat", "Sphynx", 0.85, 260),
    ("images/Persian_52.jpg", "cat", "Persian", 0.85, 260),
    ("images/Ragdoll_106.jpg", "cat", "Ragdoll", 1.0, 200),
    ("images/Bombay_140.jpg", "cat", "Bombay", 0.9, 240),
    ("images/Abyssinian_24.jpg", "cat", "Abyssinian", 0.9, 240),
    ("images/Siamese_51.jpg", "cat", "Siamese", 0.85, 260),
    ("images/Russian_Blue_140.jpg", "cat", "Russian Blue", 0.9, 240),
    ("images/Birman_14.jpg", "cat", "Birman", 0.9, 240),
    ("images/British_Shorthair_200.jpg", "cat", "British Shorthair", 0.9, 240),
    ("images/Egyptian_Mau_4.jpg", "cat", "Egyptian Mau", 1.0, 200),
    ("images/beagle_109.jpg", "dog", "Beagle", 0.9, 240),
    ("images/pug_20.jpg", "dog", "Pug", 0.85, 260),
    ("images/shiba_inu_140.jpg", "dog", "Shiba Inu", 0.9, 240),
    ("images/saint_bernard_42.jpg", "dog", "Saint Bernard", 1.0, 200),
    ("images/yorkshire_terrier_10.jpg", "dog", "Yorkshire Terrier", 0.85, 260),
]

ANIMALS = {"cat", "dog"}  # Oxford-IIIT has only these two species


def quality_score(arr) -> float:
    """Heuristic sharpness proxy (mean abs Laplacian) + exposure penalty."""
    import numpy as np
    g = np.asarray(arr.convert("L"), dtype=np.float64)
    lap = np.abs(
        g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    ).mean()
    mean = g.mean()
    expo = -abs(mean - 128.0) / 128.0  # prefer mid exposure
    return float(lap) / 4.0 + expo * 60.0


def main() -> int:
    if not TAR.exists():
        print(f"MISSING {TAR}", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    import numpy as np  # noqa: F401  (used by quality_score)

    members = {m.name: m for m in tarfile.open(TAR, "r:gz")}
    results = []
    for name, species, breed, crop_frac, min_short in MANIFEST:
        if name not in members:
            print(f"MISSING member {name}", file=sys.stderr)
            return 3
        with tarfile.open(TAR, "r:gz") as tf:  # streamed member read
            fobj = tf.extractfile(members[name])
            im = Image.open(fobj)
            im.load()
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        side = int(min(w, h) * crop_frac)
        l, t = (w - side) // 2, (h - side) // 2
        im = im.crop((l, t, l + side, t + side))
        # candidate variants; deterministic pick by quality proxy
        variants = [im]
        if crop_frac < 1.0:  # tighter crop option keeps subject priority
            side2 = int(min(w, h) * crop_frac * 0.8)
            l2, t2 = (w - side2) // 2, (h - side2) // 2
            variants.append(im.resize((side, side)) if False else
                            im.crop(((side - side2) // 2, (side - side2) // 2,
                                     (side - side2) // 2 + side2,
                                     (side - side2) // 2 + side2)).resize((side, side)))
        scores = [quality_score(v) for v in variants]
        im = variants[max(range(len(variants)), key=lambda i: scores[i])]
        # clean downscale to max 800 px + light WebP (q80) for instant mobile load
        im.thumbnail((800, 800), Image.LANCZOS)
        im = ImageEnhance.Contrast(im).enhance(1.03)
        out_name = Path(name).stem + ".webp"
        out_path = OUT / out_name
        im.save(out_path, "WEBP", quality=80, method=6)
        results.append({
            "file": out_name, "species": species, "breed": breed,
            "source_member": name, "width": im.width, "height": im.height,
            "bytes": out_path.stat().st_size,
        })
        print(f"{out_name}: {im.width}x{im.height} {im.size and out_path.stat().st_size}B")

    total = sum(r["bytes"] for r in results)
    print(f"TOTAL {len(results)} files, {total/1024:.1f} KB")
    (OUT / "_extract_manifest.json").write_text(
        json.dumps({"files": results, "total_bytes": total}, indent=2),
        encoding="utf-8")
    cats = sum(1 for r in results if r["species"] == "cat")
    assert cats == 11 and len(results) == 16, (cats, len(results))
    assert total < 1_500_000, total
    return 0


if __name__ == "__main__":
    sys.exit(main())
