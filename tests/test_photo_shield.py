# Tests — anti-stolen-photo shield (photo_shield) + Oxford CC BY-SA assets.
"""Deterministic pHash/dHash/Hamming unit checks, bit-for-bit parity against
the committed Python hash manifest, and a legal-asset + privacy audit of the
16 Oxford-IIIT CC BY-SA sample photos (no PetFinder imagery)."""
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
import numpy as np

from src.vision.photo_shield import (
    bits_to_hex, hamming_hex, load_rgb, phash_dhash_rgb, phash_file,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "demo_assets" / "oxford_samples"
MANIFEST = ROOT / "reports" / "parity" / "python_hashes.json"


# --- pure helpers -----------------------------------------------------------
def test_bits_to_hex_pads_and_parses():
    assert bits_to_hex([0] * 64) == "0" * 16
    assert bits_to_hex([1] * 64) == "f" * 16
    # MSB-first: leading 1 -> top bit set
    assert int(bits_to_hex([1] + [0] * 63), 16) == (1 << 63)


def test_hamming_hex_identity_and_symmetry():
    assert hamming_hex("deadbeefdeadbeef", "deadbeefdeadbeef") == 0
    assert hamming_hex("0000000000000000", "ffffffffffffffff") == 64
    # exactly one bit differs in each of these pairs (0b11 ^ 0b10 == 0b01)
    assert hamming_hex("0000000000000002", "0000000000000000") == 1
    assert hamming_hex("0000000000000003", "0000000000000002") == 1
    # 0x7 ^ 0x1 = 0b110 -> two bits differ (0b11 ^ 0b01 == 0b10)
    assert hamming_hex("7", "1") == hamming_hex("1", "7") == 2


def test_phash_solid_image_deterministic():
    solid = np.full((40, 40, 3), 123, dtype=np.uint8)
    a = phash_dhash_rgb(solid)
    b = phash_dhash_rgb(solid.copy())
    assert a == b                      # deterministic
    assert len(a["phash"]) == 16 and len(a["dhash"]) == 16


def test_phash_close_after_mild_recompress():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
    h0 = phash_dhash_rgb(arr)["phash"]
    # brighten then rehash: low-frequency structure preserved -> tiny distance
    bright = np.clip(arr.astype(int) + 18, 0, 255).astype(np.uint8)
    h1 = phash_dhash_rgb(bright)["phash"]
    assert hamming_hex(h0, h1) <= 10


def test_phash_random_images_far_apart():
    a = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    b = np.random.default_rng(2).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    ha = phash_dhash_rgb(a)["phash"]
    hb = phash_dhash_rgb(b)["phash"]
    assert hamming_hex(ha, hb) > 6


def test_phash_file_matches_array():
    """phash_file(path) == phash_dhash_rgb on the PIL-loaded array."""
    p = sorted(SAMPLES.glob("*.webp"))[0]
    assert phash_file(p) == phash_file(p)  # deterministic on file
    arr, w, h = load_rgb(p)
    assert phash_dhash_rgb(arr, w, h) == phash_file(p)


# --- bit-for-bit parity vs committed Python manifest ------------------------
@pytest.mark.parametrize("entry", json.loads(MANIFEST.read_text(encoding="utf-8")),
                         ids=lambda e: e["file"])
def test_phash_matches_committed_manifest(entry):
    path = ROOT / "reports" / "parity" / entry["file"]
    if not path.exists():
        pytest.skip(f"missing parity asset {path}")
    got = phash_file(path)
    assert got["phash"] == entry["phash"]
    assert got["dhash"] == entry["dhash"]


def test_manifest_asset_count():
    # 16 oxford samples + 1 synthetic edge-case image
    assert len(json.loads(MANIFEST.read_text(encoding="utf-8"))) == 17


# --- legal / privacy asset audit --------------------------------------------
def test_attribution_files_complete():
    attr = json.loads((SAMPLES / "ATTRIBUTION.json").read_text(encoding="utf-8"))
    assert len(attr["images"]) == 16
    by_file = {r["file"]: r for r in attr["images"]}
    webp = sorted(p.name for p in SAMPLES.glob("*.webp"))
    assert sorted(by_file) == webp
    cats = sum(1 for r in attr["images"] if r["species"] == "cat")
    dogs = sum(1 for r in attr["images"] if r["species"] == "dog")
    assert (cats, dogs) == (11, 5)
    for r in attr["images"]:
        assert r["license"].startswith("CC BY-SA 4.0")
        assert r["attribution"] == \
            "Parkhi et al., 2012 — Oxford-IIIT Pet Dataset, CC BY-SA 4.0"
        # SHA-256 + size must match the file on disk
        digest = hashlib.sha256((SAMPLES / r["file"]).read_bytes()).hexdigest()
        assert digest == r["sha256"]
        assert (SAMPLES / r["file"]).stat().st_size == r["bytes"]


def test_all_photos_800px_max():
    for p in SAMPLES.glob("*.webp"):
        with Image.open(p) as im:
            assert max(im.size) <= 800


def test_no_petfinder_imagery():
    """Every sample must trace to Oxford-IIIT source_image (images/<breed>_),
    never a PetFinder URL."""
    attr = json.loads((SAMPLES / "ATTRIBUTION.json").read_text(encoding="utf-8"))
    for r in attr["images"]:
        assert r["source_image"].startswith("images/")
        assert "petfinder" not in json.dumps(r).lower()
