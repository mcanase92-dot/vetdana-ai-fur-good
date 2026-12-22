"""Benchmark anti-stolen-photo shield on the 16 Oxford-IIIT samples.

Positive pairs: same source image attacked (JPEG q50 recompress, 50%
downscale re-upscale, 8% center crop upscale, brightness/contrast +/-15%).
Negative pairs: distinct animals. Writes reports/photo_shield_benchmark.json.
"""
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.vision.photo_shield import hamming_hex, phash_dhash_rgb  # noqa: E402

SAMPLES = ROOT / "data" / "demo_assets" / "oxford_samples"
OUT = ROOT / "reports" / "photo_shield_benchmark.json"


def load_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def save_jpeg_bytes(im, quality):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf)


def attacks(im):
    w, h = im.size
    yield "jpeg_q50", save_jpeg_bytes(im, 50).convert("RGB")
    small = im.resize((max(1, w // 2), max(1, h // 2)), Image.LANCZOS)
    yield "resize_50pct", small.resize((w, h), Image.LANCZOS)
    cw, ch = int(w * 0.08), int(h * 0.08)
    x0, y0 = cw // 2, ch // 2
    yield "crop_8pct", im.crop((x0, y0, w - x0, h - y0)).resize((w, h), Image.LANCZOS)
    yield "brightness_p15", ImageEnhance.Brightness(im).enhance(1.15)
    yield "brightness_m15", ImageEnhance.Brightness(im).enhance(0.85)
    yield "contrast_p15", ImageEnhance.Contrast(im).enhance(1.15)
    yield "contrast_m15", ImageEnhance.Contrast(im).enhance(0.85)


def rgb_of(im):
    return np.asarray(im, dtype=np.uint8)


def metrics(scores_pos, scores_neg, thr):
    tp = sum(1 for s in scores_pos if s <= thr)
    fn = len(scores_pos) - tp
    fp = sum(1 for s in scores_neg if s <= thr)
    tn = len(scores_neg) - fp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def auroc_simple(scores_pos, scores_neg):
    # P(negative_distance > positive_distance) + 0.5 P(equal)
    pos = np.array(scores_pos, dtype=float)
    neg = np.array(scores_neg, dtype=float)
    gt = 0.0
    eq = 0.0
    for p in pos:
        gt += (neg > p).sum()
        eq += (neg == p).sum()
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def main() -> int:
    files = sorted(p for p in SAMPLES.glob("*.webp"))
    assert len(files) == 16, len(files)
    base = {}
    for p in files:
        base[p.name] = phash_dhash_rgb(rgb_of(load_rgb(p)))

    pos_dist = []
    pos_detail = []
    for p in files:
        im = load_rgb(p)
        h0 = base[p.name]["phash"]
        for name, att in attacks(im):
            h = phash_dhash_rgb(rgb_of(att))["phash"]
            d = hamming_hex(h0, h)
            pos_dist.append(d)
            pos_detail.append({"file": p.name, "attack": name, "hamming": d})

    neg_dist = []
    names = sorted(base)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = hamming_hex(base[names[i]]["phash"], base[names[j]]["phash"])
            neg_dist.append(d)

    thresholds = [6, 8, 10, 12, 14, 16]
    per_thr = {str(t): metrics(pos_dist, neg_dist, t) for t in thresholds}
    best = max(per_thr.items(), key=lambda kv: (kv[1]["f1"], -int(kv[0])))
    auroc_val = auroc_simple(pos_dist, neg_dist)

    doc = {
        "dataset": "Oxford-IIIT Pet Dataset samples (CC BY-SA 4.0)",
        "n_samples": len(files),
        "n_positive_pairs": len(pos_dist),
        "n_negative_pairs": len(neg_dist),
        "hash": "64-bit DCT pHash (32x32 box luma, imagehash ordering)",
        "auroc": auroc_val,
        "thresholds": per_thr,
        "optimal_threshold_hamming": int(best[0]),
        "optimal_f1": best[1]["f1"],
        "positive_hamming_min": int(np.min(pos_dist)),
        "positive_hamming_max": int(np.max(pos_dist)),
        "positive_hamming_mean": float(np.mean(pos_dist)),
        "negative_hamming_min": int(np.min(neg_dist)),
        "negative_hamming_mean": float(np.mean(neg_dist)),
        "positive_pairs_detail": pos_detail,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"AUROC={auroc_val:.4f} best_thr={best[0]} F1={best[1]['f1']:.4f} "
          f"pos_max={max(pos_dist)} neg_min={min(neg_dist)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
