# Tests — Python<->JS parity for BOTH client engines (real `node`).
"""End-to-end cross-language parity by running the real Node.js twin engines:

  * photo_shield   -> web_engine/tests/photo_shield_parity.mjs
  * tabular scorer -> web_engine/tests/vetdana_scorer_parity.mjs

Plus a pure-Python local-accuracy re-check of the tabular gold vectors, so the
parity contract is double-guarded. Skips cleanly when node is absent."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="node not available")


def _run_node(script: str) -> dict:
    proc = subprocess.run(
        [NODE, str(ROOT / "web_engine" / "tests" / script)],
        capture_output=True, text=True, timeout=180, cwd=str(ROOT))
    assert proc.returncode == 0, (
        f"node {script} exit={proc.returncode}\nSTDERR:{proc.stderr[-2000:]}")
    return json.loads(proc.stdout)


# --- photo shield pHash parity ---------------------------------------------
def test_photo_shield_js_parity():
    out = _run_node("photo_shield_parity.mjs")
    assert out["n"] == 17
    assert out["mismatches"] == 0, [r for r in out["results"] if not r["ok"]]


# --- tabular scorer parity --------------------------------------------------
def test_scorer_js_parity():
    out = _run_node("vetdana_scorer_parity.mjs")
    assert out["n"] == 200
    assert out["max_abs_prob_diff"] < 1e-6
    assert out["max_abs_prob_calibrated_diff"] < 1e-6
    assert out["max_expected_value_diff"] < 1e-9
    assert out["max_abs_logit_diff"] < 1e-6
    assert out["max_local_accuracy_err"] < 1e-9
    assert out["mean_latency_ms"] < 2.0


# --- pure-Python local-accuracy re-check of the gold vectors ---------------
def test_gold_vectors_local_accuracy_python():
    gold = json.loads((ROOT / "reports" / "parity"
                       / "scorer_parity_vectors.json").read_text(encoding="utf-8"))
    base = gold["base_value"]
    assert len(gold["profiles"]) == 200
    worst = 0.0
    for g in gold["profiles"]:
        cs = float(np.sum(g["contribs"]))
        worst = max(worst, abs(cs + base - g["raw_logit"]))
    assert worst < 1e-9  # additive path TreeSHAP must be exact in Python too
