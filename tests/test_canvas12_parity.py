# Phase J — Canvas12 Python<->JS parity over REAL Oxford-IIIT pet photos.
"""Bit-level contract: computeCanvas12FromRgba128 (web_engine/canvas_vision.mjs,
the exact module the browser ships) must reproduce `compute_canvas12_from_pil`
from scripts/extract_v2_super_features.py [R] within 1e-4 on all 12 features.

Flow per image:
  1. Python loads the real photo (data/demo_assets/oxford_samples — the same
     CC BY-SA 4.0 Oxford-IIIT demo assets the app ships under /img/oxford).
  2. Python computes the reference with the REAL function (AST-extracted from
     the training script, so torch/transformers are NOT imported).
  3. The identical 128x128 PIL-BILINEAR RGBA pixels are handed to Node, which
     runs the browser module.
  4. All 12 features must match within 1e-4.

Also asserts CANVAS12_NAMES agree across Python, JS and the v2 artifact, and
that the v2 model's visual slots are exactly those 12 names.
"""
import ast
import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not available")

OXFORD_DIRS = [
    ROOT / "web_engine" / "assets" / "oxford_pets",  # canonical if created
    ROOT / "data" / "demo_assets" / "oxford_samples",  # real synced demo photos
]
TRAINING_SCRIPT = ROOT / "scripts" / "extract_v2_super_features.py"
V2_ARTIFACT = ROOT / "web_engine" / "artifacts" / "risk_model_v2_real.json"
TOL = 1e-4


def _load_reference_function():
    """AST-extract CANVAS12_NAMES + compute_canvas12_from_pil from the real
    training script WITHOUT importing it (it imports torch/transformers)."""
    src = TRAINING_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src)
    names_src = None
    func_src = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "CANVAS12_NAMES" in targets:
                names_src = "\n".join(src.splitlines()[node.lineno - 1: node.end_lineno])
        elif isinstance(node, ast.FunctionDef) and node.name == "compute_canvas12_from_pil":
            func_src = "\n".join(src.splitlines()[node.lineno - 1: node.end_lineno])
    assert names_src is not None and func_src is not None, "reference symbols not found"
    import math

    ns = {"np": np, "math": math, "Image": Image}
    exec(names_src, ns)  # noqa: S102 — executing code we parsed from our own repo
    exec(func_src, ns)  # noqa: S102
    return ns["CANVAS12_NAMES"], ns["compute_canvas12_from_pil"]


def _oxford_photos(minimum=5):
    for d in OXFORD_DIRS:
        if d.is_dir():
            files = sorted(
                p for p in d.iterdir()
                if p.suffix.lower() in (".webp", ".jpg", ".jpeg", ".png")
            )
            if len(files) >= minimum:
                return files
            pytest.fail(f"only {len(files)} photos under {d}")
    pytest.fail("no oxford photo directory found (tried: "
                + ", ".join(str(d) for d in OXFORD_DIRS) + ")")


def test_canvas12_parity_real_photos(tmp_path):
    py_names, ref_fn = _load_reference_function()
    photos = _oxford_photos(minimum=5)
    assert len(photos) >= 5

    samples = []
    expected = {}
    for p in photos:
        with Image.open(p) as im:
            orig_w, orig_h = im.size
            feats = np.asarray(ref_fn(im), dtype=np.float64)
            rgba = im.convert("RGB").resize(
                (128, 128), Image.Resampling.BILINEAR
            ).convert("RGBA")
        expected[p.name] = feats
        samples.append({
            "id": p.name,
            "orig_w": orig_w,
            "orig_h": orig_h,
            "rgba_b64": base64.b64encode(rgba.tobytes()).decode("ascii"),
        })

    in_file = tmp_path / "canvas12_parity_in.json"
    in_file.write_text(json.dumps(samples), encoding="utf-8")
    runner = ROOT / "web_engine" / "tests" / "canvas12_parity_runner.mjs"
    proc = subprocess.run(
        [NODE, str(runner), str(in_file)],
        capture_output=True, text=True, timeout=180, cwd=str(ROOT),
    )
    assert proc.returncode == 0, (
        f"node runner exit={proc.returncode}\nSTDERR:{proc.stderr[-2000:]}")
    js = json.loads(proc.stdout)

    # 1) Feature names must be identical Python training script vs JS module.
    assert js["names"] == list(py_names), "CANVAS12_NAMES diverged Python vs JS"

    # 2) All 12 features must match within TOL on every real photo.
    assert len(js["out"]) == len(photos)
    worst = 0.0
    for row in js["out"]:
        py = expected[row["id"]]
        jsf = np.asarray(row["features"], dtype=np.float64)
        assert jsf.shape == (12,)
        diff = np.max(np.abs(jsf - py))
        worst = max(worst, float(diff))
        assert diff < TOL, (
            f"{row['id']}: max|Δ|={diff:.3e} ≥ {TOL}\n py={py}\n js={jsf}")
    assert worst < TOL


def test_v2_artifact_visual_slots_are_canvas12():
    """The last 12 feature_names of risk_model_v2_real.json must be exactly
    CANVAS12_NAMES (28 = 16 tabular + 12 visual)."""
    py_names, _ = _load_reference_function()
    art = json.loads(V2_ARTIFACT.read_text(encoding="utf-8"))
    names = art["feature_names"]
    assert len(names) == 28
    assert names[16:] == list(py_names)
    assert len(art["canvas12_medians"]) == 12
