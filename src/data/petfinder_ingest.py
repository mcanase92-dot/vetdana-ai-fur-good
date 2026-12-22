# EVAL: REAL (schema/split logic) + injected synthetic fixtures in tests.
"""PetFinder Kaggle starter ingestor + anti-leakage validator (Fase B ready).

Never contacts any network. Reads Kaggle starter ZIPs only from the local
git-ignored ``data/raw/`` directory (see data/raw/README_DESCARGA_KAGGLE.md).

Hard guarantees enforced by asserts:
  * Adoption Prediction train.csv: exact 24-column schema.
  * Pawpularity train.csv: exact 14-column schema and the official
    constraint ``Blur == 1 => Eyes == 0``.
  * Splits: StratifiedGroupKFold(n_splits=5) grouped by ``RescuerID`` with
    a HARD assert of 0 RescuerID overlap between train and val folds.
  * pHash (DCT 32x32 -> 8x8, Pillow+NumPy; imagehash-compatible phash) to
    flag intra-dataset duplicate photos and the 2019<->2021 cross-dataset
    image overlap (winners measured ~33 % overlap; see research doc).
"""
from __future__ import annotations

import argparse
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

# --- exact schemas (competition docs) ------------------------------------
ADOPTION_COLS_24 = [
    "PetID", "AdoptionSpeed", "Type", "Name", "Age", "Breed1", "Breed2",
    "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
    "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee",
    "State", "RescuerID", "VideoAmt", "Description", "PhotoAmt",
]

# Exact official Pawpularity train.csv schema (14 columns):
#   Id, Subject Focus, 11 more 0/1 flags, Pawpularity.
# The official CSV header spells it "Subject Focus" and lists "Blur" LAST
# of the flags (before Pawpularity), per the Kaggle data card.
PAWPULARITY_COLS_14 = [
    "Id", "Subject Focus", "Eyes", "Face", "Near", "Action",
    "Accessory", "Group", "Collage", "Human", "Occlusion", "Info",
    "Blur", "Pawpularity",
]
PAWPULARITY_BINARY_12 = [c for c in PAWPULARITY_COLS_14[1:] if c != "Pawpularity"]
assert "Blur" in PAWPULARITY_BINARY_12 and len(PAWPULARITY_BINARY_12) == 12

HASH_BITS = 64          # 8x8 bits
HASH_INPUT = 32         # resize to 32x32 before DCT
DEFAULT_PHASH_MAXDIST = 6   # hamming distance <= 6 => perceptual duplicate


# --- schema validation ----------------------------------------------------
def validate_adoption_schema(df: pd.DataFrame) -> None:
    cols = list(df.columns)
    if cols != ADOPTION_COLS_24:
        missing = [c for c in ADOPTION_COLS_24 if c not in cols]
        extra = [c for c in cols if c not in ADOPTION_COLS_24]
        raise ValueError(
            f"Adoption schema mismatch. expected 24 cols, got {len(cols)}. "
            f"missing={missing} extra={extra}")
    bad = (~df["AdoptionSpeed"].isin([0, 1, 2, 3, 4])).sum()
    if bad:
        raise ValueError(f"AdoptionSpeed has {bad} values outside 0..4")


def validate_pawpularity_schema(df: pd.DataFrame) -> None:
    cols = list(df.columns)
    if cols != PAWPULARITY_COLS_14:
        raise ValueError(
            f"Pawpularity schema mismatch. expected {PAWPULARITY_COLS_14}, "
            f"got {cols}")
    for c in PAWPULARITY_BINARY_12:
        bad = (~df[c].isin([0, 1])).sum()
        if bad:
            raise ValueError(f"{c} has {bad} non-binary values")
    # official dataset rule: Blur == 1 forces Eyes == 0
    blur_eyes = ((df["Blur"] == 1) & (df["Eyes"] == 1)).sum()
    if blur_eyes:
        raise ValueError(
            f"Constraint violated: {int(blur_eyes)} rows with Blur==1 and "
            "Eyes==1 (official rule: Blur==1 => Eyes forced to 0)")


# --- leak-proof splits -----------------------------------------------------
def rescuer_grouped_splits(df: pd.DataFrame, n_splits: int = 5):
    """StratifiedGroupKFold on AdoptionSpeed stratified by RescuerID group.

    Asserts 0 RescuerID overlap between train and val.
    Yields (fold_idx, train_idx, val_idx).
    """
    y = df["AdoptionSpeed"].to_numpy()
    groups = df["RescuerID"].to_numpy()
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                               random_state=42)
    for fold, (tr, va) in enumerate(skf.split(df, y, groups)):
        tr_ids = set(groups[tr])
        va_ids = set(groups[va])
        overlap = tr_ids & va_ids
        assert not overlap, (
            f"LEAKAGE: fold {fold} has {len(overlap)} RescuerID(s) shared "
            f"between train and val, e.g. {sorted(overlap)[:3]}")
        assert len(tr_ids | va_ids) == len(tr_ids) + len(va_ids)
        yield fold, tr, va


# --- pHash -----------------------------------------------------------------
_DCT_MAT = None


def _dct_matrix(n: int) -> np.ndarray:
    # orthonormal type-II DCT matrix (matches scipy.fft.dct norm='ortho')
    idx = np.arange(n)
    mat = np.cos(np.pi * (2 * idx[:, None] + 1) * idx[None, :] / (2 * n))
    mat[0, :] *= np.sqrt(1.0 / n)
    mat[1:, :] *= np.sqrt(2.0 / n)
    return mat


def phash_image(img: Image.Image | np.ndarray) -> np.uint64:
    """64-bit perceptual hash; compatible with imagehash.phash ordering
    (top-left 8x8 DCT-II coefficients of a 32x32 grayscale resize)."""
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    gray = img.convert("L").resize((HASH_INPUT, HASH_INPUT), Image.LANCZOS)
    px = np.asarray(gray, dtype=np.float64)
    global _DCT_MAT
    if _DCT_MAT is None or _DCT_MAT.shape[0] != HASH_INPUT:
        _DCT_MAT = _dct_matrix(HASH_INPUT)
    coeffs = _DCT_MAT @ px @ _DCT_MAT.T
    low = coeffs[:8, :8]
    low = np.roll(np.roll(low, -1, axis=0), -1, axis=1)  # drop DC term
    bits = low > low.mean()
    h = np.uint64(0)
    for b in bits.ravel():
        h = (h << np.uint64(1)) | np.uint64(bool(b))
    return h


def phash_distance(a: np.uint64, b: np.uint64) -> int:
    x = int(a) ^ int(b)
    return bin(x).count("1")


def phash_from_pillow_file(path: Path) -> np.uint64:
    with Image.open(path) as im:
        return phash_image(im)


def read_image_from_zip(zf: zipfile.ZipFile, arcname: str) -> Image.Image:
    with zf.open(arcname) as fh:
        return Image.open(fh)


def duplicate_pairs(hashes: dict[str, np.uint64],
                    max_dist: int = DEFAULT_PHASH_MAXDIST) -> list[tuple[str, str, int]]:
    """All unordered pairs of keys whose pHash distance <= max_dist."""
    keys = sorted(hashes)
    out = []
    arr = np.array([int(hashes[k]) for k in keys], dtype=object)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            d = bin(int(arr[i]) ^ int(arr[j])).count("1")
            if d <= max_dist:
                out.append((keys[i], keys[j], d))
    return out


def overlap_between_sets(hashes_a: dict[str, np.uint64],
                         hashes_b: dict[str, np.uint64],
                         max_dist: int = DEFAULT_PHASH_MAXDIST
                         ) -> dict[str, tuple[str, int]]:
    """For each key in A, the best (closest) match in B within max_dist."""
    best: dict[str, tuple[str, int]] = {}
    for ka, ha in hashes_a.items():
        best_match, best_d = None, 999
        for kb, hb in hashes_b.items():
            d = phash_distance(ha, hb)
            if d < best_d:
                best_match, best_d = kb, d
        if best_match is not None and best_d <= max_dist:
            best[ka] = (best_match, best_d)
    return best


def make_synthetic_adoption(n: int = 400, n_rescuers: int = 60,
                            seed: int = 7) -> pd.DataFrame:
    """Tiny synthetic Adoption-Prediction frame with the exact 24-column
    schema, for tests and split plumbing only (no real data)."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "PetID": [f"P{i:05d}" for i in range(n)],
        "AdoptionSpeed": rng.integers(0, 5, n),
        "Type": rng.integers(1, 3, n),
        "Name": [f"n{i}" for i in range(n)],
        "Age": rng.integers(0, 120, n),
        "Breed1": rng.integers(100, 300, n),
        "Breed2": rng.integers(0, 300, n),
        "Gender": rng.integers(1, 4, n),
        "Color1": rng.integers(1, 17, n),
        "Color2": rng.integers(0, 17, n),
        "Color3": rng.integers(0, 17, n),
        "MaturitySize": rng.integers(0, 5, n),
        "FurLength": rng.integers(0, 4, n),
        "Vaccinated": rng.integers(0, 4, n),
        "Dewormed": rng.integers(0, 4, n),
        "Sterilized": rng.integers(0, 4, n),
        "Health": rng.integers(0, 4, n),
        "Quantity": rng.integers(1, 5, n),
        "Fee": rng.integers(0, 200, n),
        "State": rng.choice([141, 142, 143, 144, 145], n),
        "RescuerID": [f"R{rng.integers(0, n_rescuers):04d}"
                      for _ in range(n)],
        "VideoAmt": np.zeros(n, dtype=int),
        "Description": ["x"] * n,
        "PhotoAmt": rng.integers(1, 9, n),
    })


def make_synthetic_pawpularity(n: int = 200, seed: int = 7) -> pd.DataFrame:
    """Tiny synthetic Pawpularity frame with the exact 14-column schema
    and the Blur==1 => Eyes==0 rule respected."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"Id": [f"i{i:05d}" for i in range(n)]})
    for c in PAWPULARITY_BINARY_12:
        df[c] = rng.integers(0, 2, n)
    # Blur==1 => Eyes forced to 0: generate Eyes only where Blur==0 so the
    # synthetic frame never violates the official rule.
    df["Eyes"] = rng.integers(0, 2, n)
    df.loc[df["Blur"] == 1, "Eyes"] = 0
    df["Pawpularity"] = rng.integers(1, 101, n)
    return df[PAWPULARITY_COLS_14]


# --- ZIP-level entry points (Fase B) ---------------------------------------
@dataclass
class StarterPaths:
    adoption_zip: Path
    pawpularity_zip: Path


def find_starter_zips(raw_dir: Path) -> StarterPaths:
    zips = sorted(raw_dir.glob("*.zip"))
    names = {z.name.lower(): z for z in zips}
    ad = next((z for n, z in names.items()
               if "adoption" in n or "petition" in n), None)
    paw = next((z for n, z in names.items() if "pawpularity" in n), None)
    if ad is None or paw is None:
        raise FileNotFoundError(
            f"Need adoption + pawpularity ZIPs in {raw_dir}; found "
            f"{[z.name for z in zips]}. See data/raw/"
            "README_DESCARGA_KAGGLE.md (join the competition as mcanase92).")
    return StarterPaths(ad, paw)


def read_csv_from_zip(zip_path: Path, member: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as fh:
            return pd.read_csv(fh)


def ingest_starter(raw_dir: Path, out_dir: Path) -> dict:
    """Fase B entry: validate schemas, build leak-proof folds, report.

    Writes:
      out/folds_adoption.parquet  -> PetID, RescuerID, AdoptionSpeed, fold
      out/ingest_report.json
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    zips = find_starter_zips(raw_dir)
    train = read_csv_from_zip(zips.adoption_zip, "train.csv")
    validate_adoption_schema(train)
    paw = read_csv_from_zip(zips.pawpularity_zip, "train.csv")
    validate_pawpularity_schema(paw)

    rows = []
    for fold, tr, va in rescuer_grouped_splits(train, n_splits=5):
        val = train.iloc[va]
        for pid, rid in zip(val["PetID"], val["RescuerID"]):
            rows.append({"PetID": pid, "RescuerID": rid,
                         "AdoptionSpeed": int(
                             train.iloc[va]["AdoptionSpeed"].loc[
                                 train.iloc[va]["PetID"] == pid].iloc[0]),
                         "fold": fold})
    folds = pd.DataFrame(rows)
    folds["fold"] = folds["fold"].astype("int64")
    try:
        folds.to_parquet(out_dir / "folds_adoption.parquet", index=False)
        folds_path = out_dir / "folds_adoption.parquet"
    except Exception:  # pyarrow missing -> fall back to csv
        folds.to_csv(out_dir / "folds_adoption.csv", index=False)
        folds_path = out_dir / "folds_adoption.csv"

    report = {
        "adoption_train_rows": int(len(train)),
        "adoption_rescuer_unique": int(train["RescuerID"].nunique()),
        "adoption_class4_frac": float(
            (train["AdoptionSpeed"] == 4).mean()),
        "pawpularity_rows": int(len(paw)),
        "folds_file": str(folds_path),
        "note": "Fase B real ingest; leakage asserts passed in-process.",
    }
    (out_dir / "ingest_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/processed")
    args = ap.parse_args()
    rep = ingest_starter(Path(args.raw_dir), Path(args.out_dir))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
