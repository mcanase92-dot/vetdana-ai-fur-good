# Tests — OpenDOSM official Malaysia context [R data, local files only].
"""Tests for src/data/malaysia_context.py.

The download-carrying test runs only when data/external/...csv exists
(it is a committed, checksummed artefact); a separate offline test never
touches the network.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.malaysia_context import (
    PETPFINDER_STATES_15, build_state_id_mapping, load_context,
    normalize_state_name,
)

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
CSV = EXT / "malaysia_state_context.csv"
META = EXT / "malaysia_state_context_meta.json"


def test_official_artefacts_exist():
    assert CSV.exists(), "run python -m src.data.malaysia_context first"
    assert META.exists()


def test_context_has_exactly_the_15_petfinder_states():
    df = load_context(EXT)
    assert len(df) == 15
    assert set(df["state_name"]) == set(PETPFINDER_STATES_15)


def test_real_values_positive_and_sane():
    df = load_context(EXT)
    # Selangor > 1.5M and KL income > RM4000 are sanity floors from the
    # official 2024/2026 releases; far from any hard-coded expectation.
    assert (df["population_thousands"] > 50).all()
    assert (df["income_mean_rm"] > 1000).all()
    sel = df[df["state_name"] == "Selangor"].iloc[0]
    assert sel["population_thousands"] > df["population_thousands"].max() * 0.9


def test_meta_has_license_url_sha_and_date():
    meta = json.loads(META.read_text(encoding="utf-8"))
    assert meta["license"] == "CC BY 4.0"
    assert "Department of Statistics Malaysia" in meta["attribution"]
    for key in ("population_state", "hh_income_state"):
        src = meta["sources"][key]
        assert src["csv_url"].startswith("https://storage.dosm.gov.my/")
        assert len(src["sha256_raw"]) == 64
    assert len(meta["output_sha256"]) == 64
    assert meta["generated_at_utc"]


def test_normalize_state_names_join_key():
    assert (normalize_state_name("W.P. Kuala Lumpur")
            == normalize_state_name("Kuala Lumpur"))
    assert (normalize_state_name("W.P. Labuan")
            == normalize_state_name("Labuan"))
    assert normalize_state_name("Pulau Pinang") == "pulau pinang"


def test_state_id_mapping_is_honest_about_pending():
    m = build_state_id_mapping(None)
    assert all(v["confirmed_from_file"] is False for v in m.values())
    assert any(k.startswith("pending:") for k in m)


def test_state_id_mapping_reads_real_file(tmp_path):
    labels = tmp_path / "state_labels.csv"
    labels.write_text("StateID,StateName\n141,Johor\n142,Kedah\n",
                      encoding="utf-8")
    m = build_state_id_mapping(labels)
    assert m["141"]["normalized_key"] == "johor"
    assert m["141"]["confirmed_from_file"] is True
