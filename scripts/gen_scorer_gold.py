"""Generate the gold parity vectors (200 varied profiles) as JSON for the JS
parity runner to consume.

v2.3: the gold is computed from THE DEPLOYED artifact
``web_engine/artifacts/risk_model_v2_real.json`` (28 features = 16 tabular +
12 Canvas visual, 260 trees with node cover, single platt calibrator), so the
Python-tree-walk == JS-tree-walk contract is verified against the model that
actually ships. Profiles: 16 tabular columns from the deterministic synthetic
marginals in src/parity/tree_walk_ref.py plus 12 Canvas columns sampled
log-uniformly around the artifact's own Canvas-12
medians (they only need to straddle split thresholds and exercise missing
routing), with ~8% NaN cells.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.parity.tree_walk_ref import (  # noqa: E402
    build_gold,
    make_synthetic_tabular_profiles,
)

ARTIFACT_PATH = ROOT / "web_engine" / "artifacts" / "risk_model_v2_real.json"


def _canvas_profiles(n: int, rng: np.random.Generator) -> np.ndarray:
    """28-feature matrix: 16 synthetic tabular + 12 Canvas columns."""
    art = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    canvas_names = art["feature_names"][16:]
    med = art["canvas12_medians"]
    tab = make_synthetic_tabular_profiles(n, seed=99).astype(np.float64)
    canvas = np.empty((n, len(canvas_names)))
    for j, name in enumerate(canvas_names):
        m = float(med[name]) if name in med else 1.0
        if not np.isfinite(m) or m <= 0:
            m = 1.0
        # log-uniform spread over [0.02x, 50x] the deployed median
        lo, hi = np.log(0.02 * m), np.log(50.0 * m)
        canvas[:, j] = np.exp(rng.uniform(lo, hi, size=n))
    X = np.hstack([tab, canvas])
    assert X.shape[1] == len(art["feature_names"]), X.shape
    # sprinkle NaNs in ~8% of cells to exercise missing routing
    mask = rng.random(X.shape) < 0.08
    X[mask] = np.nan
    return X


def python_expected_value(artifact: dict) -> float:
    """E[f(X)] under the training cover, matching the JS expectedValue()."""
    ev = artifact["base_value"]
    for tree in artifact["trees"]:
        nodes = tree["nodes"]
        root_cover = nodes[0][6]
        if not root_cover or root_cover <= 0:
            continue
        acc = sum(rec[5] * rec[6] for rec in nodes if rec[0] == -1)
        ev += acc / root_cover
    return float(ev)


def main() -> int:
    rng = np.random.default_rng(4242)
    out_dir = ROOT / "reports" / "parity"
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    X = _canvas_profiles(200, rng)
    gold = build_gold(artifact, X)
    cal = artifact["calibration"]
    assert cal["kind"] == "platt", cal
    for g in gold:
        z = g["raw_logit"]
        g["prob_calibrated"] = float(1.0 / (1.0 + np.exp(-(cal["a"] * z + cal["b"]))))
    payload = {
        "artifact_file": ARTIFACT_PATH.name,
        "schema_version": artifact["schema_version"],
        "base_value": artifact["base_value"],
        "expected_value": python_expected_value(artifact),
        "calibration": cal,
        "profiles": gold,
    }

    def _fix(o):
        import math
        if isinstance(o, float):
            return o if math.isfinite(o) else None
        if isinstance(o, list):
            return [_fix(v) for v in o]
        if isinstance(o, dict):
            return {k: _fix(v) for k, v in o.items()}
        return o

    (out_dir / "scorer_parity_vectors.json").write_text(
        json.dumps(_fix(payload)), encoding="utf-8")
    print(f"wrote {len(gold)} gold vectors to {out_dir/'scorer_parity_vectors.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
