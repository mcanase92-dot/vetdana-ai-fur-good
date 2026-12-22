# EVAL: REAL (deterministic pHash) + injected synthetic fixtures in tests.
"""Anti-stolen/duplicate-photo shield: 64-bit DCT pHash + dHash + Hamming.

Deterministic pipeline shared BIT-A-BIT with the browser/Node twin
``web_engine/photo_shield.mjs``:

  * full-resolution Rec.601 luma on RGB (0.299/0.587/0.114);
  * pHash: box (area-average) resize of the luma plane to 32x32 (integer
    start/end scanline walk — identical in PIL ``reducing_gap``-free box
    terms and in the JS twin), then 32x32 orthonormal type-II DCT, top-left
    8x8 minus DC (imagehash ordering, same as ``src.data.petfinder_ingest``);
    bit = coefficient > mean of the 63 AC coefficients;
  * dHash complement: box resize of the luma plane to 8x9, threshold vs the
    left neighbour (64 bits).

No external deps beyond Pillow/NumPy; the JS twin uses plain arrays only.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

HASH_INPUT = 32
HASH_BITS = 64
DEFAULT_MAX_DIST = 8  # benchmark-optimal; see reports/photo_shield_benchmark.json

_DCT_MAT: np.ndarray | None = None


def _dct_matrix(n: int = HASH_INPUT) -> np.ndarray:
    # orthonormal type-II DCT matrix: M[k, i] = scale_k * cos(pi*(2i+1)*k/(2n))
    # (output freq k on ROWS, spatial index i on COLS; matches scipy dct
    # norm='ortho' on both axes and the JS twin photo_shield.mjs).
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    mat = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    mat *= np.where(k == 0, np.sqrt(1.0 / n), np.sqrt(2.0 / n))
    return mat


def _mat() -> np.ndarray:
    global _DCT_MAT
    if _DCT_MAT is None:
        _DCT_MAT = _dct_matrix()
    return _DCT_MAT


# --- core numeric kernels (must match photo_shield.mjs exactly) ----------
def luma_rgb(r: float, g: float, b: float) -> float:
    """Rec.601 luma on a single pixel (float)."""
    return 0.299 * r + 0.587 * g + 0.114 * b


def gray32_from_rgb(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Box (area-average) resize of a uint8 RGB (H,W,3) array to 32x32 gray.

    Full-resolution RGB->gray first, then per-cell means over the integer
    [int(i*cw), int((i+1)*cw)) window (guaranteed non-empty since the
    upscale factor is >= 8) — identical windows to the JS twin.
    """
    h, w = height, width
    rgb = rgb.reshape(h, w, 3)
    lum = (0.299 * rgb[:, :, 0].astype(np.float64)
           + 0.587 * rgb[:, :, 1].astype(np.float64)
           + 0.114 * rgb[:, :, 2].astype(np.float64))
    cw, ch = w / HASH_INPUT, h / HASH_INPUT
    out = np.zeros((HASH_INPUT, HASH_INPUT), dtype=np.float64)
    for gy in range(HASH_INPUT):
        y0 = int(gy * ch)
        y1 = int((gy + 1) * ch)
        if y1 <= y0:
            y1 = y0 + 1
        for gx in range(HASH_INPUT):
            x0 = int(gx * cw)
            x1 = int((gx + 1) * cw)
            if x1 <= x0:
                x1 = x0 + 1
            out[gy, gx] = float(lum[y0:y1, x0:x1].mean())
    return out


def phash_bits(gray32: np.ndarray) -> list[int]:
    """64 bits (row-major, MSB-first) from the 8x8 low DCT block minus DC.

    Exact imagehash ordering: 63 AC bits (MSB-first) then a forced 1 for the
    DC corner (imagehash appends int(True)); the DC bit is constant and never
    affects Hamming distances.
    """
    m = _mat()
    coeffs = m @ gray32.astype(np.float64) @ m.T
    low = coeffs[:8, :8].copy()
    flat = [float(low[y, x]) for y in range(8) for x in range(8)]
    ac = flat[1:]  # drop DC (flat[0])
    mean_ac = sum(ac) / len(ac)
    return [1 if v > mean_ac else 0 for v in ac] + [1]


def bits_to_hex(bits: list[int]) -> str:
    assert len(bits) == 64
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return f"{v:016x}"


def dhash_bits(rgb9x32: np.ndarray) -> list[int]:
    """dHash on a 32(h)x9(w) uint8-gray array: row<->left-neighbour compare.

    64 bits: rows 0..7 x cols 0..7 -> bit = gray[r][c] < gray[r][c+1].
    """
    bits = []
    for r in range(8):
        for c in range(8):
            bits.append(1 if float(rgb9x32[r, c]) < float(rgb9x32[r, c + 1]) else 0)
    return bits


def dhash_gray9x32_from_rgb(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Box resize RGB (H,W,3) uint8 -> 8 rows x 9 cols float gray."""
    h, w = height, width
    lum = (0.299 * rgb[:, :, 0].astype(np.float64)
           + 0.587 * rgb[:, :, 1].astype(np.float64)
           + 0.114 * rgb[:, :, 2].astype(np.float64))
    cw, ch = w / 9, h / 8
    out = np.zeros((8, 9), dtype=np.float64)
    for gy in range(8):
        y0, y1 = int(gy * ch), int((gy + 1) * ch)
        if y1 <= y0:
            y1 = y0 + 1
        for gx in range(9):
            x0, x1 = int(gx * cw), int((gx + 1) * cw)
            if x1 <= x0:
                x1 = x0 + 1
            out[gy, gx] = float(lum[y0:y1, x0:x1].mean())
    return out


# --- high-level API -------------------------------------------------------
def phash_dhash_rgb(rgb: np.ndarray, width: int | None = None,
                    height: int | None = None) -> dict:
    """Deterministic {phash_hex, dhash_hex} from a uint8 RGB (H,W,3) array."""
    rgb = np.ascontiguousarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected (H,W,3) uint8 RGB array")
    h, w = rgb.shape[:2] if (width is None or height is None) else (height, width)
    if (h, w) != rgb.shape[:2]:
        raise ValueError("explicit width/height must match array shape")
    g32 = gray32_from_rgb(rgb, w, h)
    p_bits = phash_bits(g32)
    d_src = dhash_gray9x32_from_rgb(rgb, w, h)
    d_bits = dhash_bits(d_src)
    return {"phash": bits_to_hex(p_bits), "dhash": bits_to_hex(d_bits)}


def phash_rgb(rgb: np.ndarray) -> str:
    return phash_dhash_rgb(rgb)["phash"]


def hamming_hex(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def load_rgb(path) -> tuple[np.ndarray, int, int]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8).copy()
    return arr, arr.shape[1], arr.shape[0]


def phash_file(path) -> dict:
    arr, w, h = load_rgb(path)
    return phash_dhash_rgb(arr, w, h)
