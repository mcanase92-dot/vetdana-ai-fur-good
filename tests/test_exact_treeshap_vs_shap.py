# EVAL: REAL (exact mathematical parity test against official shap.TreeExplainer)
"""Verify that web_engine/vetdana_scorer.mjs implements TRUE Lundberg et al. (2020)
exact Path-Dependent TreeSHAP (not path-difference approximation) AND exact single-calibrator
Platt probability matching Python to machine precision.
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import shap
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
SCORER_MJS = ROOT / "web_engine" / "vetdana_scorer.mjs"


def _export_gbr_with_cover(clf: GradientBoostingRegressor, feature_names: list[str], a: float, b: float) -> dict:
    base_value = float(np.asarray(clf.init_.constant_).ravel()[0])
    lr = float(clf.learning_rate)
    trees = []
    for est_arr in clf.estimators_:
        t = est_arr[0].tree_
        nodes = []
        for i in range(t.node_count):
            left = int(t.children_left[i])
            right = int(t.children_right[i])
            cover = float(t.weighted_n_node_samples[i])
            if left == right:
                nodes.append([-1, 0.0, -1, -1, -1, float(t.value[i, 0, 0] * lr), cover])
            else:
                miss = left if t.weighted_n_node_samples[left] >= t.weighted_n_node_samples[right] else right
                nodes.append([int(t.feature[i]), float(t.threshold[i]), left, right, miss, 0.0, cover])
        trees.append({"nodes": nodes})
    return {
        "schema_version": "vetdana-gbdt-v2.1-treeshap",
        "feature_names": feature_names,
        "base_value": base_value,
        "base_score": base_value,
        "learning_rate": lr,
        "n_trees": len(trees),
        "trees": trees,
        "calibration": {"kind": "platt", "a": a, "b": b},
    }


def _run_node_predict(artifact: dict, rows: list[list[float | None]]) -> list[dict]:
    with tempfile.TemporaryDirectory() as td:
        art_p = Path(td) / "model.json"
        row_p = Path(td) / "rows.json"
        art_p.write_text(json.dumps(artifact), encoding="utf-8")
        row_p.write_text(json.dumps(rows), encoding="utf-8")
        script = (
            f"import fs from 'fs';\n"
            f"import {{ loadArtifact, predict }} from {json.dumps(SCORER_MJS.as_uri())};\n"
            f"const art = JSON.parse(fs.readFileSync({json.dumps(str(art_p))}, 'utf8'));\n"
            f"const rows = JSON.parse(fs.readFileSync({json.dumps(str(row_p))}, 'utf8'));\n"
            f"const m = loadArtifact(art);\n"
            f"const out = rows.map(r => predict(m, r.map(v => v === null ? Number.NaN : v)));\n"
            f"console.log(JSON.stringify(out));\n"
        )
        res = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
        return json.loads(res.stdout)


def test_exact_lundberg_treeshap_matches_shap_library_and_platt():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(400, 6))
    y = 0.8 * X[:, 0] - 0.6 * X[:, 1] + 0.5 * (X[:, 0] * X[:, 2]) + 0.3 * np.sin(X[:, 3]) + rng.normal(0, 0.2, size=400)
    gbr = GradientBoostingRegressor(n_estimators=40, max_depth=4, learning_rate=0.08, random_state=42)
    gbr.fit(X, y)

    a, b = 1.135, -0.42
    fnames = [f"f{i}" for i in range(6)]
    art = _export_gbr_with_cover(gbr, fnames, a, b)

    X_test = np.vstack([X[:15], np.zeros((1, 6)), np.ones((1, 6))])
    explainer = shap.TreeExplainer(gbr)
    shap_vals = explainer.shap_values(X_test)
    shap_ev = float(np.ravel(explainer.expected_value)[0])
    py_logits = gbr.predict(X_test)

    js_outs = _run_node_predict(art, X_test.tolist())
    max_shap_err = 0.0
    max_platt_err = 0.0
    max_local_err = 0.0
    for i, js in enumerate(js_outs):
        # 1. Exact Lundberg TreeSHAP vs official shap.TreeExplainer
        err_phi = float(np.max(np.abs(np.array(js["contribs"]) - shap_vals[i])))
        max_shap_err = max(max_shap_err, err_phi)
        # 2. Expected value parity
        assert abs(js["expected_value"] - shap_ev) < 1e-6
        # 3. Local accuracy: expected_value + sum(contribs) == raw_logit
        local_err = abs(js["expected_value"] + js["contrib_sum"] - js["raw_logit"])
        max_local_err = max(max_local_err, local_err)
        # 4. Exact Platt probability parity (NO isotonic override!)
        py_platt = 1.0 / (1.0 + math.exp(-(a * float(py_logits[i]) + b)))
        max_platt_err = max(max_platt_err, abs(js["prob_calibrated"] - py_platt))

    assert max_shap_err < 1e-6, f"TreeSHAP mismatch vs shap.TreeExplainer: {max_shap_err}"
    assert max_local_err < 1e-10, f"Local accuracy error: {max_local_err}"
    assert max_platt_err < 1e-12, f"Platt calibration mismatch: {max_platt_err}"

    # Also test NaN input row uses exact Platt formula (never isotonic fallback!)
    js_nan = _run_node_predict(art, [[None] * 6])[0]
    expected_nan_platt = 1.0 / (1.0 + math.exp(-(a * js_nan["raw_logit"] + b)))
    assert abs(js_nan["prob_calibrated"] - expected_nan_platt) < 1e-12


def test_deployed_artifact_exact_treeshap_matches_versioned_evidence():
    """Verify the ACTUAL deployed 260-tree 28-feature risk_model_v2_real.json against
    versioned shap.TreeExplainer ground truth on 25 real unseen holdout pets + 5 boundary cases.
    """
    import hashlib

    art_path = ROOT / "web_engine" / "artifacts" / "risk_model_v2_real.json"
    ev_path = ROOT / "reports" / "parity" / "deployed_treeshap_evidence.json"
    assert art_path.exists(), f"Missing deployed artifact: {art_path}"
    assert ev_path.exists(), f"Missing versioned deployed TreeSHAP evidence: {ev_path}"

    art_sha = hashlib.sha256(art_path.read_bytes()).hexdigest()
    art = json.loads(art_path.read_text(encoding="utf-8"))
    ev = json.loads(ev_path.read_text(encoding="utf-8"))

    assert ev["artifact_sha256"] == art_sha, (
        f"Evidence SHA {ev['artifact_sha256']} != deployed artifact SHA {art_sha}"
    )
    fnames = art["feature_names"]
    assert ev["feature_names"] == fnames
    assert len(ev["cases"]) >= 25

    rows = [[float(c["inputs"][fn]) for fn in fnames] for c in ev["cases"]]
    js_outs = _run_node_predict(art, rows)

    max_shap_err = 0.0
    max_ev_err = 0.0
    max_logit_err = 0.0
    max_prob_err = 0.0
    max_local_err = 0.0
    for c, js in zip(ev["cases"], js_outs):
        err_phi = float(np.max(np.abs(np.array(js["contribs"], dtype=np.float64) - np.array(c["py_shap_values"], dtype=np.float64))))
        max_shap_err = max(max_shap_err, err_phi)
        max_ev_err = max(max_ev_err, abs(js["expected_value"] - float(c["py_expected_value"])))
        max_logit_err = max(max_logit_err, abs(js["raw_logit"] - float(c["py_raw_logit"])))
        max_prob_err = max(max_prob_err, abs(js["prob_calibrated"] - float(c["py_platt_prob"])))
        max_local_err = max(max_local_err, abs(js["expected_value"] + js["contrib_sum"] - js["raw_logit"]))

    assert max_shap_err < 1e-10, f"Deployed TreeSHAP mismatch vs shap.TreeExplainer: {max_shap_err}"
    assert max_ev_err < 1e-10, f"Deployed expected_value mismatch: {max_ev_err}"
    assert max_logit_err < 1e-10, f"Deployed raw_logit mismatch: {max_logit_err}"
    assert max_prob_err < 1e-12, f"Deployed Platt prob mismatch: {max_prob_err}"
    assert max_local_err < 1e-10, f"Deployed local accuracy error: {max_local_err}"
