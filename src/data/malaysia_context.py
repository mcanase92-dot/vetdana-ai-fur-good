"""Malaysia official context from OpenDOSM (CC BY 4.0) for VetDana. [R]

Downloads the official Department of Statistics Malaysia open datasets
(population by state, gross monthly household income by state), builds a
clean per-state context table, and writes it with a metadata sidecar
(exact source URL, download date, license, SHA-256).

The 15 PetFinder `StateID`s (from the competition's `state_labels.csv`)
are mapped to OpenDOSM state names. Note: in this checkout the mapping is
done by NORMALIZED STATE NAME only. When the real `state_labels.csv`
arrives with the Kaggle ZIP (Fase B), `build_state_id_mapping()` will read
the exact numeric StateID -> StateName pairs from it — nothing is guessed
here.

Data source: Department of Statistics Malaysia (https://open.dosm.gov.my)
License: CC BY 4.0. Analysis is ours; not endorsed by DOSM.

Usage:
    python -m src.data.malaysia_context --raw-dir data/raw --out-dir data/external
"""
from __future__ import annotations

import argparse
import hashlib
import json
import datetime as dt
import re
from pathlib import Path

import pandas as pd
import requests

# --- exact official OpenDOSM URLs (verified 2026-12-22; CC BY 4.0) ------
OPEN_DOSM = {
    "population_state": {
        "csv_url": "https://storage.dosm.gov.my/population/population_state.csv",
        "catalogue": "https://open.dosm.gov.my/data-catalogue/population_state",
        "attribution": "Data source: Department of Statistics Malaysia",
        "license": "CC BY 4.0",
    },
    "hh_income_state": {
        "csv_url": "https://storage.dosm.gov.my/hies/hh_income_state.csv",
        "catalogue": "https://open.dosm.gov.my/data-catalogue/hh_income_state",
        "attribution": "Data source: Department of Statistics Malaysia",
        "license": "CC BY 4.0",
    },
}

# The 15 states/territories listed in PetFinder's state_labels (per the
# competition documentation). The numeric StateID -> name pairing itself is
# only confirmed by opening state_labels.csv inside the Kaggle ZIP (Fase B);
# we therefore key everything by normalized name.
PETPFINDER_STATES_15 = [
    "Johor", "Kedah", "Kelantan", "Kuala Lumpur", "Labuan", "Melaka",
    "Negeri Sembilan", "Pahang", "Perak", "Perlis", "Pulau Pinang",
    "Sabah", "Sarawak", "Selangor", "Terengganu",
]

# OpenDOSM uses "W.P. ..." / "Perak" / "Pulau Pinang" style names; this is a
# pure string-normalizer used to join both sides.
_WP_RE = re.compile(r"^(w\.?p\.?|wilayah persekutuan)\s*", re.IGNORECASE)


def normalize_state_name(name: str) -> str:
    """Normalize Malaysian state names from either source to a join key."""
    s = _WP_RE.sub("", str(name)).strip().lower()
    s = s.replace(".", "")
    s = s.replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    aliases = {
        "wilayah": "",
        "negeri sembilan": "negeri sembilan",
        "penang": "pulau pinang",
        "malacca": "melaka",
        "federal territory": "",
    }
    for alias, canon in aliases.items():
        if s == alias:
            s = canon
    return re.sub(r"\s+", " ", s).strip()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(raw_dir: Path, refresh: bool = False) -> dict[str, Path]:
    """Download the two official CSVs into raw_dir (git-ignored)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, meta in OPEN_DOSM.items():
        dest = raw_dir / (key + ".csv")
        if not (refresh and dest.exists()):
            resp = requests.get(meta["csv_url"], timeout=120)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        out[key] = dest
    return out


def build_context_table(raw_dir: Path) -> pd.DataFrame:
    """Join latest population + latest household income per PetFinder state.

    Returns one row per PetFinder state with:
      state_name, dosm_state_name, population_thousands, population_date,
      income_mean_rm, income_median_rm, income_date
    """
    pop = pd.read_csv(raw_dir / "population_state.csv")
    inc = pd.read_csv(raw_dir / "hh_income_state.csv")

    # latest year, both sexes, overall age, overall ethnicity
    pop_latest = pop[(pop["sex"] == "both") & (pop["age"] == "overall")
                     & (pop["ethnicity"] == "overall")].copy()
    pop_latest["date"] = pd.to_datetime(pop_latest["date"])
    pop_latest = pop_latest.loc[pop_latest.groupby("state")["date"].idxmax()]
    pop_latest["norm"] = pop_latest["state"].map(normalize_state_name)

    inc["date"] = pd.to_datetime(inc["date"])
    inc_latest = inc.loc[inc.groupby("state")["date"].idxmax()].copy()
    inc_latest["norm"] = inc_latest["state"].map(normalize_state_name)

    rows = []
    for pf_state in PETPFINDER_STATES_15:
        norm = normalize_state_name(pf_state)
        prow = pop_latest[pop_latest["norm"] == norm]
        irow = inc_latest[inc_latest["norm"] == norm]
        if prow.empty or irow.empty:
            raise ValueError(
                f"OpenDOSM join failed for PetFinder state {pf_state!r} "
                f"(norm={norm!r}). Refusing to invent values.")
        p = prow.iloc[0]
        i = irow.iloc[0]
        rows.append({
            "state_name": pf_state,
            "dosm_state_name": p["state"],
            "population_thousands": float(p["population"]),
            "population_date": str(p["date"].date()),
            "income_mean_rm": float(i["income_mean"]),
            "income_median_rm": (float(i["income_median"])
                                 if pd.notna(i["income_median"]) else None),
            "income_date": str(i["date"].date()),
        })
    return pd.DataFrame(rows)


def build_state_id_mapping(state_labels_csv: Path | None = None) -> dict:
    """PetFinder StateID -> normalized OpenDOSM key.

    If the real ``state_labels.csv`` (from the Kaggle ZIP, Fase B) is
    provided, parse the exact numeric IDs from it. Otherwise return the
    name-anchored mapping (id=None => to confirm) — never a guess.
    """
    mapping: dict[str, dict] = {}
    if state_labels_csv is not None:
        labels = pd.read_csv(state_labels_csv)
        for _, r in labels.iterrows():
            mapping[str(r["StateID"])] = {
                "petfinder_state_name": str(r["StateName"]),
                "normalized_key": normalize_state_name(r["StateName"]),
                "confirmed_from_file": True,
            }
    for name in PETPFINDER_STATES_15:
        key = "pending:" + normalize_state_name(name)
        mapping[key] = {
            "petfinder_state_name": name,
            "normalized_key": normalize_state_name(name),
            "confirmed_from_file": False,
        }
    return mapping


def refresh(raw_dir: Path, out_dir: Path,
            state_labels_csv: Path | None = None) -> dict:
    """Full pipeline: download -> clean CSV + meta JSON. Returns meta."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    download_raw(raw_dir)
    ctx = build_context_table(raw_dir)
    assert len(ctx) == 15, "expected exactly the 15 PetFinder states"
    assert ctx["population_thousands"].gt(0).all()
    assert ctx["income_mean_rm"].gt(0).all()

    csv_path = out_dir / "malaysia_state_context.csv"
    ctx.to_csv(csv_path, index=False, encoding="utf-8")

    meta = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc)
                              .isoformat(timespec="seconds"),
        "attribution": OPEN_DOSM["population_state"]["attribution"],
        "license": "CC BY 4.0",
        "sources": {
            key: {
                "catalogue": m["catalogue"],
                "csv_url": m["csv_url"],
                "sha256_raw": sha256_of(raw_dir / (key + ".csv")),
            } for key, m in OPEN_DOSM.items()
        },
        "output_sha256": sha256_of(csv_path),
        "rows": int(len(ctx)),
        "petfinder_state_id_mapping": build_state_id_mapping(
            state_labels_csv),
        "mapping_note": (
            "Keys 'pending:*' anchor the mapping by normalized state name. "
            "The exact numeric StateID -> StateName pairing must be read "
            "from state_labels.csv inside the Kaggle starter ZIP in Fase B "
            "(open.dosm.gov.my has no PetFinder StateIDs; values are never "
            "invented)."),
    }
    meta_path = out_dir / "malaysia_state_context_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    return meta


def load_context(external_dir: Path) -> pd.DataFrame:
    return pd.read_csv(external_dir / "malaysia_state_context.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/external")
    ap.add_argument("--state-labels", default=None,
                    help="path to PetFinder state_labels.csv (Fase B)")
    ap.add_argument("--refresh", action="store_true",
                    help="force re-download even if raw CSVs exist")
    args = ap.parse_args()
    meta = refresh(Path(args.raw_dir), Path(args.out_dir),
                   Path(args.state_labels) if args.state_labels else None)
    print(f"wrote {args.out_dir}/malaysia_state_context.csv "
          f"({meta['rows']} rows), sha256={meta['output_sha256'][:16]}…")


if __name__ == "__main__":
    main()
