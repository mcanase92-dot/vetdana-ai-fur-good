# EVAL: REAL canonical pipeline contract (scripts/train_v2_nested_strict.py).
"""Canonical v2.2 pipeline contract tests (VetDana v2.3, audit points #1/#9).

Everything runs offline on small synthetic fixtures and validates the OFFICIAL
strictly-nested + locked-holdout pipeline itself (imported read-only, never
modified):
  1. BROWSER_16 / BROWSER_28 browser schemas contain zero RescuerID-derived
     columns (hard anti-leak contract).
  2. impute_canvas_pair computes Canvas-12 medians STRICTLY on tr_mask
     (zero leakage from va_mask).
  3. fit_single_best_calibrator_oof selects exactly ONE calibrator (platt or
     isotonic) with OOF probabilities strictly inside (0, 1) and ECE15 over 15
     bins.
  4. export_gbdt_artifact_full_precision + run_node_scorer_batch round-trip a
     small synthetic GradientBoostingRegressor through the vetdana-gbdt-
     v2.2-treeshap-full-ieee754 schema (7-slot nodes with cover) with Node.js
     <-> sklearn parity < 1e-11.
  5. cluster_paw_duplicates_exhaustive unions ALL valid pairs with Hamming
     <= 6 and NEVER merges images that are missing on disk (no hash=0 fusion).
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")

# Windows .venv intentionally lacks xgboost/catboost (they live in the HP
# scientific runtime). Inject lightweight stub modules ONLY when the real
# packages are absent, purely so the pure sklearn/numpy functions below can be
# imported from the canonical pipeline module without modifying it.
for _pkg, _attrs in (("xgboost", ("XGBClassifier",)), ("catboost", ("CatBoostClassifier",))):
    if importlib.util.find_spec(_pkg) is None and _pkg not in sys.modules:
        _stub = types.ModuleType(_pkg)
        for _a in _attrs:
            setattr(_stub, _a, type(_a, (), {}))
        sys.modules[_pkg] = _stub


def _load_pipeline_module():
    spec = importlib.util.spec_from_file_location(
        "vetdana_train_v2_nested_strict_under_test",
        str(ROOT / "scripts" / "train_v2_nested_strict.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_tp = _load_pipeline_module()


# --- 1. Browser schemas are RescuerID-free ----------------------------------
def test_browser_schemas_have_zero_rescuer_derived_columns():
    assert len(_tp.BROWSER_16) == 16
    assert len(_tp.CANVAS_12) == 12
    assert _tp.BROWSER_28 == _tp.BROWSER_16 + _tp.CANVAS_12
    assert len(set(_tp.BROWSER_28)) == 28
    for col in _tp.BROWSER_28:
        assert "rescuer" not in col.lower(), col
        assert "rescuerid" not in col.lower(), col


# --- 2. Fold-isolated Canvas-12 imputation -----------------------------------
def test_impute_canvas_pair_medians_strictly_from_train_mask():
    rng = np.random.default_rng(7)
    n_tr, n_va, n_cols = 14, 6, 3
    raw = rng.normal(5.0, 1.0, size=(n_tr + n_va, n_cols))
    # Poison validation rows with huge sentinels: ANY fold leakage must move the
    # medians away from the strict train-only np.nanmedian.
    raw[n_tr:, :] += 1000.0
    nan_cells = rng.choice(n_tr + n_va, size=9, replace=False)
    raw[nan_cells] = np.nan
    tr_mask = np.zeros(n_tr + n_va, dtype=bool)
    tr_mask[:n_tr] = True
    va_mask = ~tr_mask

    expected_med = np.nanmedian(raw[tr_mask], axis=0)
    c_tr, c_va, med = _tp.impute_canvas_pair(raw, tr_mask, va_mask)

    assert med.shape == (n_cols,)
    assert np.max(np.abs(med - expected_med)) < 1e-15
    # No sentinel (va-side) value may contaminate medians or the train matrix.
    assert med.max() < 500.0
    assert c_tr.max() < 500.0
    # NaN cells on either side take the TRAIN median exactly.
    assert np.array_equal(c_tr, np.where(np.isnan(raw[tr_mask]), med[None, :], raw[tr_mask]))
    assert np.array_equal(c_va, np.where(np.isnan(raw[va_mask]), med[None, :], raw[va_mask]))


# --- 3. Single-calibrator selection with valid OOF probabilities -------------
def test_fit_single_best_calibrator_oof_single_valid():
    rng = np.random.default_rng(11)
    n = 600
    raw = rng.normal(-0.6, 1.2, size=n)
    p = 1.0 / (1.0 + np.exp(-(0.8 * raw + 0.1)))
    y = (rng.random(n) < p).astype(int)
    folds = np.arange(n) % 5

    probs, cal, brier, ece, rel, chosen = _tp.fit_single_best_calibrator_oof(raw, y, folds)

    assert chosen in ("platt", "isotonic")
    assert cal["kind"] == chosen
    if chosen == "platt":
        assert set(cal.keys()) == {"kind", "a", "b"}
    else:
        assert set(cal.keys()) == {"kind", "x", "y"}
    assert probs.shape == (n,)
    assert np.all(probs > 0.0) and np.all(probs < 1.0)
    assert np.isfinite(brier) and 0.0 <= brier <= 1.0
    assert np.isfinite(ece) and ece >= 0.0
    assert len(rel) == 15
    assert sum(int(b["n"]) for b in rel) == n
    # The single exported calibrator dict must round-trip via apply_calibrator_py.
    reapplied = _tp.apply_calibrator_py(raw, cal)
    assert reapplied.shape == (n,)
    assert np.all(reapplied >= 0.0) and np.all(reapplied <= 1.0)


# --- 4. Full-precision artifact export + real Node.js scorer parity ----------
@pytest.mark.skipif(NODE is None, reason="node not available")
def test_export_and_node_scorer_parity_vs_sklearn(tmp_path):
    from sklearn.ensemble import GradientBoostingRegressor

    from src.parity.tree_walk_ref import raw_tree_logit

    rng = np.random.default_rng(3)
    n_train, n_feat = 300, 4
    X = rng.normal(size=(n_train + 25, n_feat))
    y = (0.9 * X[:, 0] - 0.7 * X[:, 1] + 0.4 * X[:, 0] * X[:, 2]
         + rng.normal(0, 0.15, n_train + 25))
    gbr = GradientBoostingRegressor(n_estimators=15, max_depth=3, learning_rate=0.12, random_state=42)
    gbr.fit(X[:n_train], y[:n_train])
    X_test = np.vstack([X[n_train:], np.zeros((1, n_feat)), np.full((1, n_feat), -2.5)])

    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    art_path = tmp_path / "risk_model_under_test.json"
    art = _tp.export_gbdt_artifact_full_precision(
        gbr,
        feature_names=[f"v{i}" for i in range(n_feat)],
        calibrator={"kind": "platt", "a": 1.0, "b": 0.0},
        nested_cv_metrics={"auc_class4": 0.77, "synthetic_fixture": True},
        holdout_metrics=None,
        reliability=_tp.compute_ece15((y > 0).astype(int), _sigmoid(y))[1],
        out_path=art_path,
        model_note="synthetic GradientBoostingRegressor parity fixture (not deployed)",
    )
    import json as _json
    art_disk = _json.loads(art_path.read_text(encoding="utf-8"))
    assert art_disk["schema_version"] == "vetdana-gbdt-v2.2-treeshap-full-ieee754"
    assert art_disk["calibration"] == {"kind": "platt", "a": 1.0, "b": 0.0}
    assert art_disk["n_trees"] == 15 == len(art["trees"])
    for tree in art_disk["trees"]:
        for rec in tree["nodes"]:
            assert len(rec) == 7, rec  # [feature, threshold, left, right, missing, leaf, cover]
        assert tree["nodes"][0][6] == pytest.approx(float(n_train), rel=1e-12)

    node_out = _tp.run_node_scorer_batch(
        ROOT / "web_engine" / "vetdana_scorer.mjs", art_path, art_disk["feature_names"], X_test
    )
    assert len(node_out["raw_logits"]) == X_test.shape[0]

    sklearn_raw = np.asarray(gbr.predict(X_test), dtype=np.float64)  # constant init + lr*sum(trees)
    max_js_err = float(np.max(np.abs(np.asarray(node_out["raw_logits"]) - sklearn_raw)))
    assert max_js_err < 1e-11, f"Node.js <-> sklearn parity error {max_js_err}"

    base = float(np.asarray(gbr.init_.constant_).ravel()[0])
    max_py_err = max(
        abs(raw_tree_logit(art_disk["trees"], base, x) - float(s))
        for x, s in zip(X_test, sklearn_raw)
    )
    assert max_py_err < 1e-11, f"Python tree-walk <-> sklearn parity error {max_py_err}"

    # Calibrated probabilities must match Platt(a=1, b=0) = sigmoid(raw logit).
    p_js = np.asarray(node_out["probs"], dtype=np.float64)
    assert float(np.max(np.abs(p_js - _sigmoid(sklearn_raw)))) < 1e-12


# --- 5. Exhaustive Hamming<=6 clustering + missing-image guard ----------------
def test_cluster_paw_duplicates_exhaustive_groups_and_missing(tmp_path):
    from PIL import Image

    out_dir = tmp_path / "paw_imgs"
    out_dir.mkdir()
    rng = np.random.default_rng(5)

    def _save(pid: str, arr: np.ndarray) -> None:
        Image.fromarray(arr.astype(np.uint8), mode="L").save(out_dir / f"{pid}.jpg")

    ids = ["p0", "p1", "p2", "p3", "p4", "p5"]
    base = rng.integers(40, 200, size=(24, 24))
    _save("p0", base)
    _save("p1", base)  # pixel-identical duplicate of p0 (Hamming 0)
    _save("p2", rng.integers(0, 255, size=(24, 24)))  # clearly different texture
    _save("p3", np.clip(base + rng.integers(-1, 2, size=(24, 24)), 0, 255))
    # p4 / p5 intentionally MISSING on disk: they must NEVER be merged via a
    # fake hash=0 and must remain independent singleton groups.

    groups, stats = _tp.cluster_paw_duplicates_exhaustive(np.array(ids), out_dir, max_hamming=6)

    assert stats["n_total"] == 6
    assert stats["n_valid_images"] == 4
    assert stats["n_missing_images"] == 2

    h = {pid: _tp.compute_phash64_uint64(out_dir / f"{pid}.jpg") for pid in ids[:4]}

    def _dist(a: int, b: int) -> int:
        return bin(a ^ b).count("1")

    # 1) EVERY valid pair with Hamming <= 6 lands in the same group, and the
    #    counted pair total matches an independent brute-force count.
    expected_pairs = 0
    for i in range(4):
        for j in range(i + 1, 4):
            if _dist(h[ids[i]], h[ids[j]]) <= 6:
                expected_pairs += 1
                assert groups[i] == groups[j], (ids[i], ids[j])
            else:
                assert groups[i] != groups[j] or _dist(h[ids[i]], h[ids[j]]) <= 6
    assert stats["n_pairs_le_threshold"] == expected_pairs
    # The pixel-identical pair must always be grouped (Hamming 0 <= 6).
    assert _dist(h["p0"], h["p1"]) == 0
    assert groups[0] == groups[1]

    # 2) Missing images are INDEPENDENT singleton groups (never hash=0 fused):
    #    no other index shares their groups and they are not merged together.
    for m in (4, 5):
        assert [i for i in range(6) if groups[i] == groups[m]] == [m]

    assert stats["n_unique_groups"] == len(np.unique(groups))
    assert stats["n_duplicate_links_grouped"] == 6 - stats["n_unique_groups"]
