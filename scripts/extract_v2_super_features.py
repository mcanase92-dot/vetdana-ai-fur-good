"""Extract v2 multimodal super-features on HP NVIDIA GB10 [R]:
1. 12 zero-KB browser-native Canvas-compatible visual quality features (128x128 RGB)
   for ALL Adoption primary photos (14,652) and Pawpularity photos (9,912).
2. GPU Vision embeddings: DINOv2-Base (768d) + SigLIP-Base-Patch16-224 (768d)
   for ALL Adoption primary photos and Pawpularity photos.
3. GPU Multilingual Text embeddings: intfloat/multilingual-e5-small (384d)
   for ALL 14,993 Adoption descriptions (handles EN / BM / ZH).

Runs under a GPU PyTorch + Transformers Python environment with bf16 autocast,
strict sequential VRAM release between models so GB10 unified RAM stays well within budget.
"""
from __future__ import annotations

import csv
import gc
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

ROOT = Path.home() / "petfinder-vetdana"
RAW = ROOT / "data" / "raw" / "extracted"
EMB = ROOT / "data" / "embeddings"
EMB.mkdir(parents=True, exist_ok=True)

ADOPT_CSV = RAW / "petfinder-adoption-prediction" / "train" / "train.csv"
ADOPT_IMG_DIR = RAW / "petfinder-adoption-prediction" / "train_images"
PAW_CSV = RAW / "petfinder-pawpularity-score" / "train.csv"
PAW_IMG_DIR = RAW / "petfinder-pawpularity-score" / "train"

CANVAS12_NAMES = [
    "img_brightness",
    "img_contrast",
    "img_sharpness",
    "img_edge_density",
    "img_center_focus",
    "img_center_luma_diff",
    "img_saturation",
    "img_dark_frac",
    "img_bright_frac",
    "img_warmth",
    "img_aspect_ratio",
    "img_color_entropy",
]


def compute_canvas12_from_pil(img: Image.Image) -> np.ndarray:
    """Exact 12-feature visual signature matching pure-JS HTML5 <canvas> 128x128 spec."""
    orig_w, orig_h = img.size
    aspect = float(np.clip(orig_w / max(orig_h, 1), 0.33, 3.0))
    rgb_img = img.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb_img, dtype=np.float32)  # (128, 128, 3) in [0, 255]
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    brightness = float(luma.mean())
    contrast = float(luma.std())

    # 3x3 discrete Laplacian on interior (126x126): 4*center - up - down - left - right
    lap = (
        4.0 * luma[1:-1, 1:-1]
        - luma[:-2, 1:-1]
        - luma[2:, 1:-1]
        - luma[1:-1, :-2]
        - luma[1:-1, 2:]
    )
    lap_var = float(np.var(lap))
    sharpness = float(math.log1p(1000.0 * max(lap_var, 0.0)))

    # Gradient magnitude (|dx| + |dy|)
    dx = np.abs(luma[:, 1:] - luma[:, :-1])
    dy = np.abs(luma[1:, :] - luma[:-1, :])
    edge_density = float(0.5 * (dx.mean() + dy.mean()))

    # Center 50% (32..96 on 128x128 -> 31..95 on 126x126 lap) vs outer border
    c_mask = np.zeros_like(lap, dtype=bool)
    c_mask[31:95, 31:95] = True
    c_var = float(np.var(lap[c_mask]))
    o_var = float(np.var(lap[~c_mask]))
    center_focus = float(np.clip(c_var / (o_var + 1e-6), 0.0, 10.0))

    c_luma = float(luma[32:96, 32:96].mean())
    l_mask = np.zeros_like(luma, dtype=bool)
    l_mask[32:96, 32:96] = True
    o_luma = float(luma[~l_mask].mean())
    center_luma_diff = float(c_luma - o_luma)

    # HSV saturation: (max - min) / (max + 1e-6)
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = np.where(cmax > 1e-3, (cmax - cmin) / np.maximum(cmax, 1e-3), 0.0)
    saturation = float(sat.mean())

    dark_frac = float((luma < 0.15).mean())
    bright_frac = float((luma > 0.90).mean())
    warmth = float(((r - b) / 255.0).mean())

    # 16-bin luma Shannon entropy (bits in [0, 4])
    bins = np.clip((luma * 16.0).astype(np.int32), 0, 15)
    counts = np.bincount(bins.ravel(), minlength=16).astype(np.float64)
    probs = counts / counts.sum()
    nz = probs[probs > 0]
    entropy = float(-(nz * np.log2(nz)).sum())

    return np.array(
        [
            brightness,
            contrast,
            sharpness,
            edge_density,
            center_focus,
            center_luma_diff,
            saturation,
            dark_frac,
            bright_frac,
            warmth,
            aspect,
            entropy,
        ],
        dtype=np.float32,
    )


def _worker_canvas(path_str: str) -> tuple[bool, np.ndarray]:
    p = Path(path_str)
    if not p.exists():
        return False, np.full(12, np.nan, dtype=np.float32)
    try:
        with Image.open(p) as im:
            return True, compute_canvas12_from_pil(im)
    except Exception:
        return False, np.full(12, np.nan, dtype=np.float32)


def extract_canvas12_set(ids: list[str], paths: list[Path], out_npz: Path, label: str) -> None:
    if out_npz.exists():
        print(f"[SKIP] {out_npz.name} already exists", flush=True)
        return
    t0 = time.time()
    feats = np.full((len(ids), 12), np.nan, dtype=np.float32)
    present = np.zeros(len(ids), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=12) as ex:
        for i, (ok, vec) in enumerate(ex.map(_worker_canvas, [str(p) for p in paths])):
            if ok:
                present[i] = 1
                feats[i] = vec
    np.savez_compressed(
        out_npz,
        ids=np.array(ids),
        features=feats,
        present=present,
        feature_names=np.array(CANVAS12_NAMES),
    )
    print(
        f"[DONE] {label} canvas12: {present.sum()}/{len(ids)} photos in {time.time()-t0:.1f}s -> {out_npz.name}",
        flush=True,
    )


def _load_rgb(path_str: str) -> Image.Image:
    with Image.open(path_str) as im:
        return im.convert("RGB")


def extract_hf_vision(
    model_id: str,
    tag: str,
    ids: list[str],
    paths: list[Path],
    out_npz: Path,
    batch_size: int = 128,
) -> None:
    if out_npz.exists():
        print(f"[SKIP] {out_npz.name} already exists", flush=True)
        return
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LOAD] {model_id} on {device} for {tag}...", flush=True)
    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    valid_idx = [i for i, p in enumerate(paths) if p.exists()]
    dim = None
    embs = None
    present = np.zeros(len(ids), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=8) as ex, torch.inference_mode():
        for start in range(0, len(valid_idx), batch_size):
            batch_i = valid_idx[start : start + batch_size]
            batch_paths = [str(paths[i]) for i in batch_i]
            imgs = list(ex.map(_load_rgb, batch_paths))
            inputs = proc(images=imgs, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device, dtype=torch.bfloat16)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if hasattr(model, "get_image_features"):
                    vec = model.get_image_features(pixel_values=pixel_values)
                    if not isinstance(vec, torch.Tensor):
                        vec = getattr(vec, "pooler_output", vec[0])
                else:
                    out = model(pixel_values=pixel_values)
                    if hasattr(out, "pooler_output") and out.pooler_output is not None:
                        vec = out.pooler_output
                    else:
                        vec = out.last_hidden_state[:, 0]
            vec = torch.nn.functional.normalize(vec.float(), p=2, dim=-1).cpu().numpy().astype(np.float16)
            if embs is None:
                dim = vec.shape[1]
                embs = np.zeros((len(ids), dim), dtype=np.float16)
            for k, idx in enumerate(batch_i):
                embs[idx] = vec[k]
                present[idx] = 1
            if (start // batch_size) % 30 == 0:
                print(
                    f"  [{tag}/{model_id.split('/')[-1]}] {min(start+batch_size, len(valid_idx))}/{len(valid_idx)} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    np.savez_compressed(out_npz, ids=np.array(ids), embeddings=embs, present=present)
    print(
        f"[DONE] {out_npz.name}: shape={embs.shape}, present={present.sum()} in {time.time()-t0:.1f}s",
        flush=True,
    )
    del model, proc
    gc.collect()
    torch.cuda.empty_cache()


def extract_multilingual_text(
    model_id: str,
    ids: list[str],
    texts: list[str],
    out_npz: Path,
    batch_size: int = 256,
) -> None:
    if out_npz.exists():
        print(f"[SKIP] {out_npz.name} already exists", flush=True)
        return
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LOAD] {model_id} on {device} for Adoption text ({len(texts)} rows)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    prefixed = ["passage: " + (t.strip() if isinstance(t, str) and t.strip() else "no description") for t in texts]
    embs = None
    with torch.inference_mode():
        for start in range(0, len(prefixed), batch_size):
            chunk = prefixed[start : start + batch_size]
            enc = tok(chunk, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1).cpu().numpy().astype(np.float16)
            if embs is None:
                embs = np.zeros((len(ids), pooled.shape[1]), dtype=np.float16)
            embs[start : start + len(chunk)] = pooled
            if (start // batch_size) % 20 == 0:
                print(
                    f"  [text/e5] {min(start+batch_size, len(prefixed))}/{len(prefixed)} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    np.savez_compressed(out_npz, ids=np.array(ids), embeddings=embs)
    print(f"[DONE] {out_npz.name}: shape={embs.shape} in {time.time()-t0:.1f}s", flush=True)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    t_all = time.time()
    adopt_ids: list[str] = []
    adopt_descs: list[str] = []
    with open(ADOPT_CSV, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            adopt_ids.append(str(row["PetID"]))
            adopt_descs.append(str(row.get("Description") or ""))
    paw_ids: list[str] = []
    with open(PAW_CSV, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            paw_ids.append(str(row["Id"]))

    adopt_paths = [ADOPT_IMG_DIR / f"{pid}-1.jpg" for pid in adopt_ids]
    paw_paths = [PAW_IMG_DIR / f"{pid}.jpg" for pid in paw_ids]

    # 1. Pure-Canvas 12 visual features (0 KB in browser!)
    extract_canvas12_set(adopt_ids, adopt_paths, EMB / "adopt_canvas12.npz", "adopt")
    extract_canvas12_set(paw_ids, paw_paths, EMB / "paw_canvas12.npz", "paw")

    # 2. DINOv2-Base (self-supervised visual structure)
    extract_hf_vision("facebook/dinov2-base", "adopt", adopt_ids, adopt_paths, EMB / "adopt_dinov2_base.npz", batch_size=128)
    extract_hf_vision("facebook/dinov2-base", "paw", paw_ids, paw_paths, EMB / "paw_dinov2_base.npz", batch_size=128)

    # 3. SigLIP-Base-Patch16-224 (vision-language semantic quality)
    extract_hf_vision("google/siglip-base-patch16-224", "adopt", adopt_ids, adopt_paths, EMB / "adopt_siglip_base.npz", batch_size=128)
    extract_hf_vision("google/siglip-base-patch16-224", "paw", paw_ids, paw_paths, EMB / "paw_siglip_base.npz", batch_size=128)

    # 4. Multilingual E5-Small (EN/BM/ZH rescue descriptions)
    extract_multilingual_text(
        "intfloat/multilingual-e5-small",
        adopt_ids,
        adopt_descs,
        EMB / "adopt_e5_multilingual.npz",
        batch_size=256,
    )

    meta = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_seconds": round(time.time() - t_all, 1),
        "canvas12_names": CANVAS12_NAMES,
        "models": [
            "facebook/dinov2-base",
            "google/siglip-base-patch16-224",
            "intfloat/multilingual-e5-small",
        ],
    }
    (EMB / "embeddings_v2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"ALL V2 SUPER-FEATURES EXTRACTED IN {meta['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
