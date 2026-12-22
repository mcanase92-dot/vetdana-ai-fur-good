"""Generate ATTRIBUTION.json (SHA-256 + license) and delete the giant tar."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "demo_assets" / "oxford_samples"
ATTR = {
    "dataset": "Oxford-IIIT Pet Dataset",
    "citation": "Parkhi, R., Vedaldi, A., Zisserman, A., Jawahar, C.V. (2012). "
                "Cars, Cats and Dogs. CVPR 2012.",
    "attribution": "Parkhi et al., 2012 — Oxford-IIIT Pet Dataset, CC BY-SA 4.0",
    "license": "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)",
    "source": "https://www.robots.ox.ac.uk/~vgg/data/pets/",
}

manifest = json.loads((OUT / "_extract_manifest.json").read_text(encoding="utf-8"))
entries = []
for f in sorted(manifest["files"], key=lambda r: r["file"]):
    p = OUT / f["file"]
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    entries.append({
        "file": f["file"],
        "species": f["species"],
        "breed": f["breed"],
        "source_image": f["source_member"],
        "attribution": ATTR["attribution"],
        "license": ATTR["license"],
        "sha256": sha,
        "bytes": p.stat().st_size,
    })
doc = {**ATTR, "images": entries,
       "note": "16 optimized samples (11 cats + 5 dogs) resized to max 800px WebP. "
               "No PetFinder imagery — Oxford-IIIT only."}
(OUT / "ATTRIBUTION.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
print("ATTRIBUTION.json", len(entries), "entries")

tar = ROOT / "data" / "raw" / "images.tar.gz"
if tar.exists():
    size = tar.stat().st_size
    os.remove(tar)
    print(f"deleted {tar.name} ({size/1e6:.0f} MB)")
