# EVAL: REAL
"""Reproducible Node.js latency benchmark for VetDana deployed risk_model_v2_real.json.

Closes Audit Point #17:
  - Runs 50 warmup + 1,000 timed iterations of BOTH full predict() (score + exact Lundberg TreeSHAP)
    and score-only (rawTreeLogit + calibratedProb) directly on web_engine/artifacts/risk_model_v2_real.json
    via web_engine/vetdana_scorer.mjs in Node.js.
  - Writes exact reproducible machine-profiled stats + artifact SHA-256 to reports/latency_benchmark.json.
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "web_engine" / "artifacts" / "risk_model_v2_real.json"
SCORER = ROOT / "web_engine" / "vetdana_scorer.mjs"
EVIDENCE = ROOT / "reports" / "parity" / "deployed_treeshap_evidence.json"
OUT_PATH = ROOT / "reports" / "latency_benchmark.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true", help="Run live 1,000-iter benchmark and validate committed reports/latency_benchmark.json without modifying it")
    args = ap.parse_args()

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to run latency benchmark"
    assert ARTIFACT.exists(), f"Missing {ARTIFACT}"

    art = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    fnames = art["feature_names"]
    # Use real unseen holdout vectors if deployed_treeshap_evidence.json exists; otherwise realistic row
    if EVIDENCE.exists():
        ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        rows = [[float(c["inputs"][fn]) for fn in fnames] for c in ev["cases"][:25]]
        input_source = "reports/parity/deployed_treeshap_evidence.json (25 real unseen holdout pets)"
    else:
        rows = [[1.0] * len(fnames)]
        input_source = "fallback_unit_vector"

    with tempfile.TemporaryDirectory() as td:
        rows_p = Path(td) / "rows.json"
        out_p = Path(td) / "bench.json"
        scr_p = Path(td) / "bench.mjs"
        rows_p.write_text(json.dumps(rows), encoding="utf-8")
        scr_p.write_text(
            f"import fs from 'fs';\n"
            f"import os from 'os';\n"
            f"import {{ performance }} from 'perf_hooks';\n"
            f"import {{ loadArtifact, predict, rawTreeLogit, calibratedProb }} from {json.dumps(SCORER.resolve().as_uri())};\n"
            f"const art = loadArtifact(JSON.parse(fs.readFileSync({json.dumps(str(ARTIFACT.resolve()))}, 'utf8')));\n"
            f"const rows = JSON.parse(fs.readFileSync({json.dumps(str(rows_p))}, 'utf8'));\n"
            f"const WARMUP = 50;\n"
            f"const ITERS = 1000;\n"
            f"for (let i = 0; i < WARMUP; i++) predict(art, rows[i % rows.length]);\n"
            f"const fullTimes = new Array(ITERS);\n"
            f"for (let i = 0; i < ITERS; i++) {{\n"
            f"  const r = rows[i % rows.length];\n"
            f"  const t0 = performance.now();\n"
            f"  predict(art, r);\n"
            f"  fullTimes[i] = performance.now() - t0;\n"
            f"}}\n"
            f"const scoreTimes = new Array(ITERS);\n"
            f"for (let i = 0; i < ITERS; i++) {{\n"
            f"  const r = rows[i % rows.length];\n"
            f"  const t0 = performance.now();\n"
            f"  const z = rawTreeLogit(art, r);\n"
            f"  calibratedProb(art, z);\n"
            f"  scoreTimes[i] = performance.now() - t0;\n"
            f"}}\n"
            f"function summarize(arr) {{\n"
            f"  const s = [...arr].sort((a, b) => a - b);\n"
            f"  const n = s.length;\n"
            f"  const mean = s.reduce((a, b) => a + b, 0) / n;\n"
            f"  const variance = s.reduce((a, b) => a + (b - mean) ** 2, 0) / n;\n"
            f"  const pct = p => s[Math.min(n - 1, Math.floor((p / 100) * n))];\n"
            f"  return {{\n"
            f"    mean_ms: Number(mean.toFixed(4)),\n"
            f"    median_ms: Number(pct(50).toFixed(4)),\n"
            f"    p95_ms: Number(pct(95).toFixed(4)),\n"
            f"    p99_ms: Number(pct(99).toFixed(4)),\n"
            f"    std_ms: Number(Math.sqrt(variance).toFixed(4)),\n"
            f"    min_ms: Number(s[0].toFixed(4)),\n"
            f"    max_ms: Number(s[n - 1].toFixed(4)),\n"
            f"  }};\n"
            f"}}\n"
            f"const cpus = os.cpus();\n"
            f"fs.writeFileSync({json.dumps(str(out_p))}, JSON.stringify({{\n"
            f"  node_version: process.version,\n"
            f"  cpu_model: cpus && cpus[0] ? cpus[0].model : 'unknown',\n"
            f"  cpu_cores: cpus ? cpus.length : 0,\n"
            f"  warmup_iterations: WARMUP,\n"
            f"  measured_iterations: ITERS,\n"
            f"  full_predict_with_exact_treeshap: summarize(fullTimes),\n"
            f"  score_only_no_shap: summarize(scoreTimes),\n"
            f"}}));\n",
            encoding="utf-8",
        )
        subprocess.run([node_bin, str(scr_p)], check=True)
        raw = json.loads(out_p.read_text(encoding="utf-8"))

    report = {
        "schema_version": "vetdana-latency-benchmark-v2.2",
        "eval_tag": "REAL",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifact_file": "web_engine/artifacts/risk_model_v2_real.json",
        "artifact_sha256": sha256_file(ARTIFACT),
        "artifact_kb": round(ARTIFACT.stat().st_size / 1024.0, 1),
        "n_trees": int(art["n_trees"]),
        "n_features": int(len(fnames)),
        "input_source": input_source,
        "os": platform.platform(),
        **raw,
    }
    if args.verify_only:
        assert OUT_PATH.exists(), f"Missing {OUT_PATH}"
        saved = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        assert saved["artifact_sha256"] == report["artifact_sha256"], "latency_benchmark.json SHA-256 mismatch!"
        assert report["full_predict_with_exact_treeshap"]["median_ms"] < 2.0, "Live median latency >= 2.0 ms!"
        print(json.dumps({
            "verify_only": True,
            "artifact_sha256_match": True,
            "live_full_predict_median_ms": report["full_predict_with_exact_treeshap"]["median_ms"],
            "saved_full_predict_median_ms": saved["full_predict_with_exact_treeshap"]["median_ms"],
        }, indent=2))
        return 0

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "artifact_kb": report["artifact_kb"],
        "full_predict_median_ms": report["full_predict_with_exact_treeshap"]["median_ms"],
        "full_predict_mean_ms": report["full_predict_with_exact_treeshap"]["mean_ms"],
        "full_predict_p95_ms": report["full_predict_with_exact_treeshap"]["p95_ms"],
        "score_only_median_ms": report["score_only_no_shap"]["median_ms"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
