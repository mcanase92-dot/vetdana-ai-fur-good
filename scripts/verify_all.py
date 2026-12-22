"""Cryptographically traceable end-to-end verification runner for VetDana v2.3.

Closes Audit v2.2 Points #1, #3, #4, #8, #10 (hardening on top of the v2.2 checks):
  - Runs REAL commands in exact README clean-checkout order:
      sync-assets -> build -> vitest -> latency benchmark -> pytest (unit + deployed TreeSHAP
      evidence + Canvas-12 parity) -> EXPLICIT Playwright E2E (asserts passed >= 5, skipped == 0!).
  - `zero_legacy_files_and_identifiers_repo_wide`: walks the ENTIRE repo (excluding .git, .venv,
    node_modules, dist, __pycache__, .pytest_cache, and this file + the manifest itself) and fails
    on any banned legacy FILENAME (train_v2_tournament.py, train_hp_real_models.py,
    activate_real_model.py, hp_extract_vision_embeddings.py, train_petfinder_real.py, gbdt_to_js.py,
    vetdana_scorer_parity_generic.mjs, ablation_real.csv, faseA*/faseB*/faseH*/faseI*, *v0_bootstrap*,
    *v1_smoke*, *v1_real*) or banned content token (BOOTSTRAP_SCHEMA_PREVIEW, risk_model_v0_bootstrap,
    risk_model_v1_smoke, risk_model_v1_real, "0.90 ms", train_petfinder_real, gbdt_to_js,
    faseA_verificacion, faseA2_verificacion, faseB_real_audit).
  - `exhaustive_canonical_artifacts_and_reports_allowlist`: web_engine/artifacts/, reports/ (direct
    files) and reports/parity/*.json must EXACTLY match the canonical allowlists (manifest creation
    allowed at end of run), and `artifact_sha256` records SHA-256 for 100% of canonical artifacts
    and reports (except the self-referential manifest) + scripts/train_v2_nested_strict.py.
  - `train_script_sha256_matches_provenance`: SHA-256 of scripts/train_v2_nested_strict.py equals
    v2_tournament_report["provenance"]["script_sha256"].
  - `readme_and_writeup_match_exact_dist_stats`: BOTH README.md and docs/WRITEUP_FINAL.md contain the
    exact web/dist file count and KB.
  - Verifies exact deployed artifact SHA-256 matches web/public/artifacts, web/dist/artifacts,
    reports/parity/deployed_treeshap_evidence.json, reports/latency_benchmark.json, and
    reports/v2_tournament_report.json.
  - Verifies WRITEUP_FINAL.md word counts (whitespace <= 1420 & regex < 1480), zero obsolete
    metrics, zero personal data, and zero petfinder.my HTTP URLs.
  - `--check-hp` additionally asserts the HP scientific runtime (Python + Node) exactly matches
    v2_tournament_report provenance and re-runs the full suite there (web build+tests, latency
    verify-only, pytest unit) inside ~/petfinder-vetdana/repo —
    `hp_training_runtime_exact_match_and_suite_passed`.
  - Records verified_code_commit_sha + verified_code_tree_sha cleanly so a manifest-only commit
    satisfies: git diff <verified_code_commit_sha>..HEAD --name-only == ["reports/verification_manifest.json"].
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
REPORTS = ROOT / "reports"
OUT_PATH = REPORTS / "verification_manifest.json"

# --- v2.3 repo-wide legacy scan config -------------------------------------------
SCAN_SKIP_DIRS = {".git", ".venv", "node_modules", "dist", "__pycache__", ".pytest_cache"}
LEGACY_FILENAME_EXACT = {
    "train_v2_tournament.py",
    "train_hp_real_models.py",
    "activate_real_model.py",
    "hp_extract_vision_embeddings.py",
    "train_petfinder_real.py",
    "gbdt_to_js.py",
    "vetdana_scorer_parity_generic.mjs",
    "ablation_real.csv",
}
LEGACY_FILENAME_PREFIXES = ("faseA", "faseB", "faseH", "faseI")
LEGACY_FILENAME_SUBSTRINGS = ("v0_bootstrap", "v1_smoke", "v1_real")
LEGACY_CONTENT_TOKENS = [
    b"BOOTSTRAP_SCHEMA_PREVIEW",
    b"risk_model_v0_bootstrap",
    b"risk_model_v1_smoke",
    b"risk_model_v1_real",
    b"0.90 ms",
    b"train_petfinder_real",
    b"gbdt_to_js",
    b"faseA_verificacion",
    b"faseA2_verificacion",
    b"faseB_real_audit",
]

# --- v2.3 exhaustive canonical allowlists ----------------------------------------
CANON_ARTIFACTS_DIR_FILES = {"risk_model_v2_real.json", "demo_campaigns.json"}
CANON_REPORTS_FILES = {
    "bot_benchmark.json",
    "fundraising_mc.json",
    "latency_benchmark.json",
    "paw_overlap_ids_le6.json",
    "photo_shield_benchmark.json",
    "unit_economics_table.json",
    "v2_malaysia_discoveries.json",
    "v2_tournament_report.json",
    "verification_manifest.json",
}
CANON_PARITY_JSON_FILES = {
    "deployed_treeshap_evidence.json",
    "python_hashes.json",
    "scorer_parity_vectors.json",
}

MAX_SCAN_FILE_BYTES = 64 * 1024 * 1024


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _redact_local_paths(text: str) -> str:
    home = str(Path.home())
    root = str(ROOT)
    for raw, repl in [
        (root, "<repo>"),
        (root.replace("\\", "/"), "<repo>"),
        (root.replace("\\", "\\\\"), "<repo>"),
        (home, "<home>"),
        (home.replace("\\", "/"), "<home>"),
        (home.replace("\\", "\\\\"), "<home>"),
    ]:
        text = text.replace(raw, repl)
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return text


def run_cmd(cmd: list[str], cwd: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    exe = shutil.which(cmd[0]) or cmd[0]
    res = subprocess.run([exe, *cmd[1:]], cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    full_out = (res.stdout + "\n" + res.stderr).strip()
    tail = "\n".join(full_out.splitlines()[-15:])
    return {
        "cmd": _redact_local_paths(" ".join(cmd)),
        "cwd": str(cwd.relative_to(ROOT)) if cwd != ROOT else ".",
        "exit_code": int(res.returncode),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "output_tail": _redact_local_paths(tail),
        "ok": res.returncode == 0,
    }


def iter_repo_files():
    """Walk the whole repo (files only), excluding skip dirs and self/manifest."""
    self_files = {Path(__file__).resolve(), OUT_PATH.resolve()}
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SCAN_SKIP_DIRS for part in p.relative_to(ROOT).parts):
            continue
        if p.resolve() in self_files:
            continue
        yield p


def scan_legacy_repo_wide() -> tuple[list[str], list[str]]:
    """Return (filename_hits, content_hits) for banned legacy identifiers, repo-wide."""
    name_hits: list[str] = []
    content_hits: list[str] = []
    for p in iter_repo_files():
        name = p.name
        if (
            name in LEGACY_FILENAME_EXACT
            or name.startswith(LEGACY_FILENAME_PREFIXES)
            or any(s in name for s in LEGACY_FILENAME_SUBSTRINGS)
        ):
            name_hits.append(str(p.relative_to(ROOT)))
        try:
            if p.stat().st_size > MAX_SCAN_FILE_BYTES:
                continue
            data = p.read_bytes()
        except OSError:
            continue
        for tok in LEGACY_CONTENT_TOKENS:
            if tok in data:
                content_hits.append(f"{p.relative_to(ROOT)}::{tok.decode('ascii')}")
    return name_hits, content_hits


def check_canonical_allowlists() -> list[str]:
    """Exact set-equality for canonical dirs (manifest creation at end of run allowed)."""
    problems: list[str] = []
    arts_dir = ROOT / "web_engine" / "artifacts"
    arts = {f.name for f in arts_dir.iterdir() if f.is_file()} if arts_dir.is_dir() else set()
    if arts != CANON_ARTIFACTS_DIR_FILES:
        problems.append(f"web_engine/artifacts != canonical: {sorted(arts)}")

    reps = {f.name for f in REPORTS.iterdir() if f.is_file()} if REPORTS.is_dir() else set()
    if not (reps <= CANON_REPORTS_FILES and (CANON_REPORTS_FILES - {"verification_manifest.json"}) <= reps):
        problems.append(f"reports/ direct files != canonical: {sorted(reps)}")

    parity_dir = REPORTS / "parity"
    par = (
        {f.name for f in parity_dir.iterdir() if f.is_file() and f.suffix.lower() == ".json"}
        if parity_dir.is_dir()
        else set()
    )
    if par != CANON_PARITY_JSON_FILES:
        problems.append(f"reports/parity/*.json != canonical: {sorted(par)}")
    return problems


def check_hp_sync(local_sha: str, local_hashes: dict[str, str | None], hp_host: str, provenance: dict[str, Any]) -> dict[str, Any]:
    if not hp_host:
        return {"checked": True, "reachable": False, "error": "Set --hp-host or VETDANA_HP_HOST", "all_match": False}
    remote_script = (
        "[ -s \"$HOME/.nvm/nvm.sh\" ] && . \"$HOME/.nvm/nvm.sh\" >/dev/null 2>&1 || true\n"
        "cd ~/petfinder-vetdana/repo || { echo NOPWD; exit 0; }\n"
        "echo COMMIT=$(git rev-parse HEAD)\n"
        "echo STATUS_LEN=$(git status --porcelain | wc -l)\n"
        "for rel in web_engine/artifacts/risk_model_v2_real.json reports/v2_tournament_report.json "
        "reports/v2_malaysia_discoveries.json reports/parity/deployed_treeshap_evidence.json; do\n"
        "  if [ -f \"$rel\" ]; then echo HASH:$rel=$(sha256sum \"$rel\" | awk '{print $1}'); else echo HASH:$rel=MISSING; fi\n"
        "done\n"
        "STALE=0\n"
        "for p in ~/petfinder-vetdana/reports ~/petfinder-vetdana/train_hp_real_models.py "
        "~/petfinder-vetdana/train_v2_tournament.py ~/petfinder-vetdana/train_v2_nested_strict.py; do\n"
        "  if [ -e \"$p\" ]; then STALE=$((STALE+1)); fi\n"
        "done\n"
        "echo STALE_COUNT=$STALE\n"
        "echo PYV=$(~/petfinder-vetdana/.venv/bin/python -c 'import platform;print(platform.python_version())' 2>/dev/null)\n"
        "echo NODEV=$(node -v 2>/dev/null)\n"
        "( cd web && npm run sync-assets >/dev/null 2>&1 && npm run build >/dev/null 2>&1 && npm test -- --run >/dev/null 2>&1 ); echo STEP_WEB=$?\n"
        "~/petfinder-vetdana/.venv/bin/python scripts/benchmark_scorer_latency.py --verify-only >/dev/null 2>&1; echo STEP_BENCH=$?\n"
        "~/petfinder-vetdana/.venv/bin/python -m pytest -q --ignore=tests/test_e2e_browser.py >/dev/null 2>&1; echo STEP_PYTEST=$?\n"
        "echo STATUS_AFTER_LEN=$(git status --porcelain | wc -l)\n"
    )
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", hp_host, "tr -d '\\r' | bash -s"],
        input=remote_script,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return {"checked": True, "reachable": False, "error": _redact_local_paths(res.stderr.strip()), "all_match": False}

    kv: dict[str, str] = {}
    hp_hashes: dict[str, str] = {}
    steps: dict[str, int] = {}
    for line in res.stdout.splitlines():
        if line.startswith("HASH:"):
            rest = line[len("HASH:"):]
            rel, hval = rest.split("=", 1)
            hp_hashes[rel] = hval
        elif line.startswith("STEP_"):
            k, _, v = line.partition("=")
            steps[k] = int(v) if v.strip().lstrip("-").isdigit() else -1
        elif "=" in line:
            k, v = line.split("=", 1)
            kv[k] = v.strip()

    map_keys = {
        "web_engine/artifacts/risk_model_v2_real.json": "risk_model_v2_real.json",
        "reports/v2_tournament_report.json": "v2_tournament_report.json",
        "reports/v2_malaysia_discoveries.json": "v2_malaysia_discoveries.json",
        "reports/parity/deployed_treeshap_evidence.json": "deployed_treeshap_evidence.json",
    }
    mismatches = []
    for rel, lk in map_keys.items():
        if hp_hashes.get(rel) != local_hashes.get(lk):
            mismatches.append(f"{rel}: hp={hp_hashes.get(rel)} vs pc={local_hashes.get(lk)}")

    hp_commit = kv.get("COMMIT", "")
    hp_status_len = int(kv.get("STATUS_LEN", "999"))
    hp_status_after = int(kv.get("STATUS_AFTER_LEN", "999"))
    stale_count = int(kv.get("STALE_COUNT", "999"))
    all_match = (
        hp_commit == local_sha
        and hp_status_len == 0
        and hp_status_after == 0
        and stale_count == 0
        and len(mismatches) == 0
    )

    # --- v2.3 (#4): same scientific runtime (Python + Node) + full suite on the HP ---
    exp_py = str(provenance.get("python", ""))
    exp_node = str(provenance.get("node", ""))
    hp_py = kv.get("PYV", "")
    hp_node = kv.get("NODEV", "")
    py_ok = bool(exp_py) and hp_py == exp_py
    node_ok = bool(exp_node) and hp_node == exp_node
    suite = {
        "web_build_and_tests_exit": steps.get("STEP_WEB", -1),
        "latency_verify_only_exit": steps.get("STEP_BENCH", -1),
        "pytest_unit_exit": steps.get("STEP_PYTEST", -1),
    }
    suite_ok = all(code == 0 for code in suite.values())
    result: dict[str, Any] = {
        "checked": True,
        "reachable": True,
        "hp_commit_sha": hp_commit,
        "commit_matches_local": hp_commit == local_sha,
        "hp_working_tree_clean": hp_status_len == 0,
        "hp_stale_loose_files": stale_count,
        "hp_artifact_sha256": hp_hashes,
        "mismatches": mismatches,
        "all_match": all_match,
        "hp_python_version": hp_py,
        "hp_node_version": hp_node,
        "expected_python_version": exp_py,
        "expected_node_version": exp_node,
        "same_runtime_suite": {
            "python_exact_match": py_ok,
            "node_exact_match": node_ok,
            **suite,
            "all_passed": bool(py_ok and node_ok and suite_ok),
        },
    }
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-hp", action="store_true", help="Verify PC <-> HP Git commit, canonical artifact SHA-256 sync, scientific runtime parity, and full HP suite")
    ap.add_argument("--hp-host", default=os.environ.get("VETDANA_HP_HOST", ""), help="SSH user@host for HP scientific server (or set VETDANA_HP_HOST)")
    args = ap.parse_args()

    # 1. Clean build, latency benchmark, Vitest, Python unit/parity tests, and MANDATORY non-skipped Playwright E2E
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    c_sync = run_cmd([npm_cmd, "run", "sync-assets"], WEB)
    c_build = run_cmd([npm_cmd, "run", "build"], WEB)
    c_vitest = run_cmd([npm_cmd, "test", "--", "--run"], WEB)
    c_bench = run_cmd([sys.executable, "scripts/benchmark_scorer_latency.py", "--verify-only"], ROOT)
    c_pytest_unit = run_cmd([sys.executable, "-m", "pytest", "-q", "--ignore=tests/test_e2e_browser.py"], ROOT)
    c_pytest_e2e = run_cmd([sys.executable, "-m", "pytest", "-v", "tests/test_e2e_browser.py"], ROOT)

    # Parse E2E counts explicitly: NEVER allow silent skip! (#13)
    e2e_tail = c_pytest_e2e["output_tail"]
    m_pass = re.search(r"(\d+)\s+passed", e2e_tail)
    m_skip = re.search(r"(\d+)\s+skipped", e2e_tail)
    e2e_passed = int(m_pass.group(1)) if m_pass else 0
    e2e_skipped = int(m_skip.group(1)) if m_skip else 0
    e2e_strict_ok = c_pytest_e2e["ok"] and e2e_passed >= 5 and e2e_skipped == 0

    # 2. Check WRITEUP_FINAL.md word limits & obsolete token ban across docs/README/notebook
    writeup_p = ROOT / "docs" / "WRITEUP_FINAL.md"
    readme_p = ROOT / "README.md"
    w_txt = writeup_p.read_text(encoding="utf-8")
    r_txt = readme_p.read_text(encoding="utf-8")
    ws_words = len(w_txt.split())
    regex_words = len(re.findall(r"\b\w+\b", w_txt))

    obsolete_always_banned = [
        "115.4 KB",
        "0.7312",
        "1080p60",
        "18.191",
        "201.3 KB",
        "0.068 ms",
        "7% platform fee",
        "100% of bot",
        "2m50",
        "train_v2_tournament.py",
        "--smoke-synthetic",
    ]
    checked_docs = [
        ROOT / "docs" / "WRITEUP_FINAL.md",
        ROOT / "docs" / "VIDEO_SCRIPT_FINAL.md",
        ROOT / "docs" / "VIDEO_PRODUCTION_CHECKLIST.md",
        ROOT / "README.md",
        ROOT / "notebooks" / "vetdana_kaggle_notebook.ipynb",
    ]
    obsolete_hits: list[str] = []
    for dp in checked_docs:
        txt = dp.read_text(encoding="utf-8")
        for tok in obsolete_always_banned:
            if tok in txt:
                obsolete_hits.append(f"{dp.relative_to(ROOT)}::{tok}")

    # 3. v2.3 (#1, #3, #8, #10): repo-wide scan for ANY banned legacy file or identifier.
    legacy_name_hits, legacy_content_hits = scan_legacy_repo_wide()

    # 3b. v2.3: exhaustive canonical allowlists (web_engine/artifacts, reports/, reports/parity).
    allowlist_problems = check_canonical_allowlists()

    # 4. Compile-check every code cell of the Kaggle notebook with warnings-as-errors
    nb_p = ROOT / "notebooks" / "vetdana_kaggle_notebook.ipynb"
    nb = json.loads(nb_p.read_text(encoding="utf-8"))
    nb_ok = True
    nb_err = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for idx, cell in enumerate(nb["cells"]):
                if cell["cell_type"] == "code":
                    src = "".join(cell["source"])
                    assert "# EVAL:" in src.splitlines()[0], f"cell {idx} missing # EVAL: tag"
                    compile(src, f"cell_{idx}", "exec")
    except Exception as exc:
        nb_ok = False
        nb_err = repr(exc)

    # 5. Repo-wide privacy & anti-scraping scan
    local_user = Path.home().name
    priv_pat = re.compile(
        re.escape(local_user) + r"|C:\\Users\\|/home/[a-z0-9_.-]+/petfinder|@gmail\.com|KGAT_|mcanase92@",
        re.I,
    )
    scrape_pat = re.compile(r"https?://(?:www\.)?petfinder\.my|requests\.(?:get|post)\([^)]*petfinder\.my", re.I)
    priv_hits: list[str] = []
    scrape_hits: list[str] = []
    for p in iter_repo_files():
        if p.suffix.lower() not in {".md", ".py", ".ts", ".tsx", ".js", ".mjs", ".json", ".html", ".css", ".ipynb", ".csv"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if priv_pat.search(txt):
            priv_hits.append(str(p.relative_to(ROOT)))
        if scrape_pat.search(txt):
            scrape_hits.append(str(p.relative_to(ROOT)))

    # 6. Collect cryptographic hashes & Git provenance (#6, #10, #14, #17)
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    git_tree_sha = subprocess.run(["git", "rev-parse", "HEAD^{tree}"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    git_dirty_files = [
        line.strip()
        for line in subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines()
        if line.strip() and "reports/verification_manifest.json" not in line
    ]
    node_v = subprocess.run([shutil.which("node") or "node", "-v"], capture_output=True, text=True).stdout.strip()

    dist_files = [f for f in (WEB / "dist").rglob("*") if f.is_file()] if (WEB / "dist").exists() else []
    dist_bytes = sum(f.stat().st_size for f in dist_files)
    dist_kb = round(dist_bytes / 1024.0, 1)
    dist_max = max((f.stat().st_size for f in dist_files), default=0)

    # v2.3 (#10): BOTH README.md and docs/WRITEUP_FINAL.md must contain exact dist count & KB.
    dist_kb_str = f"{dist_kb:,.1f} KB"
    dist_count_str = f"{len(dist_files)} files"
    readme_dist_match = (dist_kb_str in r_txt) and (dist_count_str in r_txt)
    writeup_dist_match = (dist_kb_str in w_txt) and (dist_count_str in w_txt)

    video_path = ROOT.parent / "VetDana_FurGood_Demo_v2.mp4"
    artifact_targets = {
        # v2.3: 100% SHA-256 coverage of every allowlisted canonical artifact/report + train script
        "train_v2_nested_strict.py": ROOT / "scripts/train_v2_nested_strict.py",
        "risk_model_v2_real.json": ROOT / "web_engine/artifacts/risk_model_v2_real.json",
        "public_risk_model_v2_real.json": WEB / "public/artifacts/risk_model_v2_real.json",
        "dist_risk_model_v2_real.json": WEB / "dist/artifacts/risk_model_v2_real.json",
        "demo_campaigns.json": ROOT / "web_engine/artifacts/demo_campaigns.json",
        "v2_tournament_report.json": REPORTS / "v2_tournament_report.json",
        "v2_malaysia_discoveries.json": REPORTS / "v2_malaysia_discoveries.json",
        "bot_benchmark.json": REPORTS / "bot_benchmark.json",
        "fundraising_mc.json": REPORTS / "fundraising_mc.json",
        "latency_benchmark.json": REPORTS / "latency_benchmark.json",
        "paw_overlap_ids_le6.json": REPORTS / "paw_overlap_ids_le6.json",
        "photo_shield_benchmark.json": REPORTS / "photo_shield_benchmark.json",
        "unit_economics_table.json": REPORTS / "unit_economics_table.json",
        "deployed_treeshap_evidence.json": REPORTS / "parity/deployed_treeshap_evidence.json",
        "python_hashes.json": REPORTS / "parity/python_hashes.json",
        "scorer_parity_vectors.json": REPORTS / "parity/scorer_parity_vectors.json",
        "WRITEUP_FINAL.md": writeup_p,
        "VIDEO_SCRIPT_FINAL.md": ROOT / "docs/VIDEO_SCRIPT_FINAL.md",
        "VIDEO_PRODUCTION_CHECKLIST.md": ROOT / "docs/VIDEO_PRODUCTION_CHECKLIST.md",
        "README.md": readme_p,
        "vetdana_kaggle_notebook.ipynb": nb_p,
        "web_dist_index.html": WEB / "dist/index.html",
        "demo_video_mp4": video_path,
    }
    hashes = {k: sha256_file(v) for k, v in artifact_targets.items()}

    # Cross-check deployed artifact SHA-256 across all reports & copies
    model_sha = hashes["risk_model_v2_real.json"]
    ev_sha_ok = False
    if (REPORTS / "parity/deployed_treeshap_evidence.json").exists():
        ev_sha_ok = json.loads((REPORTS / "parity/deployed_treeshap_evidence.json").read_text(encoding="utf-8")).get("artifact_sha256") == model_sha
    bench_sha_ok = False
    if (REPORTS / "latency_benchmark.json").exists():
        bench_sha_ok = json.loads((REPORTS / "latency_benchmark.json").read_text(encoding="utf-8")).get("artifact_sha256") == model_sha
    rep_sha_ok = False
    tournament: dict[str, Any] = {}
    if (REPORTS / "v2_tournament_report.json").exists():
        tournament = json.loads((REPORTS / "v2_tournament_report.json").read_text(encoding="utf-8"))
        rep_sha_ok = tournament.get("winning_browser_student", {}).get("artifact_sha256") == model_sha
    provenance = tournament.get("provenance", {}) if isinstance(tournament, dict) else {}

    # v2.3 (#2 lock): training script SHA-256 must match signed provenance.
    train_sha = hashes["train_v2_nested_strict.py"]
    train_sha_prov_ok = train_sha is not None and train_sha == provenance.get("script_sha256")

    hp_sync = check_hp_sync(git_sha, hashes, args.hp_host, provenance) if args.check_hp else {"checked": False}

    checks = {
        "web_sync_assets": c_sync["ok"],
        "web_build": c_build["ok"],
        "web_vitest": c_vitest["ok"],
        "latency_benchmark_ran": c_bench["ok"],
        "python_pytest_unit_and_deployed_treeshap": c_pytest_unit["ok"],
        "playwright_e2e_mandatory_zero_skipped": e2e_strict_ok,
        "zero_legacy_files_and_identifiers_repo_wide": len(legacy_name_hits) == 0 and len(legacy_content_hits) == 0,
        "exhaustive_canonical_artifacts_and_reports_allowlist": len(allowlist_problems) == 0,
        "train_script_sha256_matches_provenance": train_sha_prov_ok,
        "writeup_words_within_limits": (ws_words <= 1420) and (regex_words < 1480),
        "zero_obsolete_metrics_in_docs": len(obsolete_hits) == 0,
        "notebook_compiles_zero_warnings": nb_ok,
        "privacy_zero_personal_data": len(priv_hits) == 0,
        "zero_petfinder_scraping_urls": len(scrape_hits) == 0,
        "canonical_model_sha256_matches_public_dist_evidence_bench_report": (
            model_sha is not None
            and hashes["public_risk_model_v2_real.json"] == model_sha
            and hashes["dist_risk_model_v2_real.json"] == model_sha
            and ev_sha_ok
            and bench_sha_ok
            and rep_sha_ok
        ),
        "readme_and_writeup_match_exact_dist_stats": readme_dist_match and writeup_dist_match,
        "dist_under_25mb_per_file": dist_max < 25 * 1024 * 1024 and dist_bytes > 0,
        "demo_video_exists": video_path.exists(),
        "git_code_tree_clean_before_manifest": len(git_dirty_files) == 0,
    }
    if args.check_hp:
        checks["hp_repo_and_artifacts_synced_exact_sha256"] = bool(hp_sync.get("all_match"))
        checks["hp_training_runtime_exact_match_and_suite_passed"] = bool(
            hp_sync.get("reachable")
            and hp_sync.get("same_runtime_suite", {}).get("all_passed")
        )

    all_ok = all(checks.values())

    manifest = {
        "schema_version": "vetdana-verification-manifest-v2.3",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verified_code_commit_sha": git_sha,
        "verified_code_tree_sha": git_tree_sha,
        "manifest_commit_rule": "Commit reports/verification_manifest.json alone right after this run so `git diff <verified_code_commit_sha>..HEAD --name-only` == ['reports/verification_manifest.json'].",
        "environment": {
            "python": platform.python_version(),
            "node": node_v,
            "os": platform.platform(),
        },
        "writeup_word_counts": {
            "whitespace_words": ws_words,
            "regex_words": regex_words,
            "limits": {"whitespace_max": 1420, "regex_max_exclusive": 1480},
        },
        "web_dist_stats": {
            "file_count": len(dist_files),
            "total_bytes": dist_bytes,
            "total_kb": dist_kb,
            "largest_file_kb": round(dist_max / 1024.0, 1),
            "readme_exact_stats_match": readme_dist_match,
            "writeup_exact_stats_match": writeup_dist_match,
        },
        "e2e_browser_summary": {
            "passed": e2e_passed,
            "skipped": e2e_skipped,
            "mandatory_zero_skipped": e2e_strict_ok,
        },
        "train_script_provenance": {
            "script_sha256_file": train_sha,
            "script_sha256_provenance": provenance.get("script_sha256"),
            "match": train_sha_prov_ok,
        },
        "artifact_sha256_note": "100% SHA-256 coverage of all allowlisted canonical artifacts/reports + train script; reports/verification_manifest.json itself excluded (self-referential).",
        "artifact_sha256": hashes,
        "hp_sync": hp_sync,
        "commands_executed": [c_sync, c_build, c_vitest, c_bench, c_pytest_unit, c_pytest_e2e],
        "notebook_compile_error": nb_err,
        "legacy_name_hits": legacy_name_hits,
        "legacy_content_hits": legacy_content_hits,
        "allowlist_problems": allowlist_problems,
        "obsolete_hits": obsolete_hits,
        "privacy_hits": priv_hits,
        "scrape_hits": scrape_hits,
        "git_dirty_files_excluding_manifest": git_dirty_files,
        "checks": checks,
        "all_ok": all_ok,
    }
    OUT_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "all_ok": all_ok,
        "verified_code_commit_sha": git_sha,
        "checks": checks,
        "ws_words": ws_words,
        "regex_words": regex_words,
        "dist_files": len(dist_files),
        "dist_kb": dist_kb,
        "e2e_passed": e2e_passed,
        "e2e_skipped": e2e_skipped,
        "legacy_name_hits": legacy_name_hits,
        "legacy_content_hits": legacy_content_hits,
        "allowlist_problems": allowlist_problems,
        "obsolete_hits": obsolete_hits,
        "git_dirty_files": git_dirty_files,
    }, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
