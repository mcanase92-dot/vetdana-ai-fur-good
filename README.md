# VetDana v2 — Transparent Vet-Bill Fundraising for Malaysian Rescues, at `$0/MAU`

**Author:** `mcanase92` (`mcanase92-dot`) · **Code:** Apache-2.0 · **Docs:** CC BY 4.0 · **Kaggle:** *"PetFinder.my — AI Fur Good"*

**Live Web App (`$0/MAU`):** https://vetdana.pages.dev/ · **1-Line Plugin Demo:** https://vetdana.pages.dev/widget-demo · **Demo Video (1080p30, 2:43):** https://youtu.be/jQQtN7QvDg0 · **GitHub:** https://github.com/mcanase92-dot/vetdana-ai-fur-good

> **SIMULATED DEMO:** All donation flows, clinics (`Demo Clinic (Fictional)`), invoices, and payment checkouts in the live web app are simulated for demonstration. No real money moves and no personal donor data is processed. Demo fields (including the optional receipt email) are handled locally in your browser — never transmitted, stored, or sent to any external server. Zero requests are ever made to `petfinder.my`.

---

## What VetDana solves

Malaysian animal rescues pay clinic bills out of pocket and fundraise with raw photos and bank numbers—while high-profile Telegram/QR impersonation scams erode donor trust and ~28% of listed pets remain unadopted past 100 days.

VetDana turns **real, leak-proof long-stay risk prediction** into **line-item veterinary invoice crowdfunding routed directly to clinic invoices (simulated clinic escrow in this demo)**:
- **0% platform fee** (sustained via optional voluntary tips), comparing real Malaysian payment rails side by side under a dated, sourced 2026 schedule shown at checkout: **DuitNow QR** (`RM 0.00` bank-exempt, `0.35–0.50%` RHB/TnG), **FPX** (`RM 0.39` flat), vs **Stripe MY** (`3% + RM 1.00`, which eats `7–13%` of small RM 10–25 gifts).
- **$0/MAU AI inference:** heavy multi-family GPU models train offline; a **302.1 KB** full IEEE-754 distilled student runs 100% inside the donor/rescuer browser at **0.50 ms median / 0.58 ms mean (p95 1.04 ms)** measured across 1,000 iterations on Node v24.13.1 (AMD Ryzen AI 9 365, Windows 11; `reports/latency_benchmark.json`; latency varies by browser/device — it is not a universal constant) with **exact Lundberg TreeSHAP** (verified on the deployed artifact across 30 real+boundary cases in `reports/parity/deployed_treeshap_evidence.json`: max `|JS − shap.TreeExplainer| = 2.22e-16`) and **12 zero-KB `<canvas>` photo quality features**.
- **Anti-fraud & verification built in:** on-device 64-bit DCT **Catalog Duplicate-Photo Check** comparing against the local demo catalog only (`AUROC 1.00`, `F1 1.00 @ Hamming ≤ 10` on the `[R-Oxford]` benchmark, bit-exact Python↔JS parity — never claimed as an open-web scan) + **Malaysian Vet-Invoice Tariff & local canonical SHA-256 content fingerprint** (computed in-browser; no clinic-identity or timestamp claim without a clinic signature server).
- **Trilingual by design:** instant switching across **English, Bahasa Malaysia, and 中文** (`1,062.8 KB` total static bundle across `30 files`, largest `302.9 KB`, well below Cloudflare Pages' 25 MiB cap; `web/dist/` is generated locally via `npm run build` and git-ignored by design).
- **v2.4 fake-proof distribution (new):** (1) **1-line drop-in plugin** — the zero-dependency Web Component `<vetdana-invoice-card>` (`web/public/vetdana-widget.js`, open Shadow DOM, EN/BM/中文) embeds the full invoice card with its own in-browser copy of the exact scorer + Lundberg TreeSHAP into any rescue listing (live host demo: `web/public/widget-demo.html`); Vitest locks numeric parity with `src/engine/scorer.ts`. (2) **Anti-scam WhatsApp/Telegram share card** (`web/src/components/ShareInvoiceCard.tsx`) — a 100% `<canvas>`-drawn card (simulated DuitNow QR marked `DEMO ONLY`, photo pHash + 64-hex canonical invoice SHA-256 seal) that exposes stolen-photo QR scams. (3) **Invoice-tranche sponsorships** (`web/src/lib/share.ts::computeTranchePlan`) — monthly tranches with an exact final top-up cap and `AUTO_STOP_AT_100_PCT_INVOICE`: you sponsor one concrete clinic bill until it is settled, not an endless food-bowl subscription.

---

## Verified Data Science Results (`[R]`, v2.2 strictly nested + locked holdout)

All adoption models use **100% strict nesting** — 5 outer × 4 inner `StratifiedGroupKFold` folds grouped by `RescuerID` (**0 rescuer overlap** asserted across 14,993 pets / 5,595 rescuers), fold-isolated Canvas-12 median imputation, zero `RescuerID` aggregates, and a single selected **Platt** calibrator (`reports/v2_tournament_report.json`).

In addition, to guarantee **zero gap between evaluated and deployed models**, v2.2 reserves an explicit **20% Locked External Holdout** (`3,005` unseen pets, `1,123` completely unseen rescuers; `0` overlap). Strictly inside the 80% Dev split (`11,988` pets), inner CV selects `S5`, fits its Platt calibrator out-of-fold, and exports full IEEE-754 `risk_model_v2_real.json` (`302.1 KB`). That **exact exported JSON** is then reloaded directly into Node.js `web_engine/vetdana_scorer.mjs` to score all 3,005 locked holdout pets!

| Stage / Model | Evaluation Scope | AUC (Class 4 >100d) | PR-AUC | Brier | ECE (15 bins) | Runtime Cost |
|---|---|---:|---:|---:|---:|---:|
| Direct browser student `S0` (16f, 140 trees) | 5-Fold Nested CV (14,993 pets) | 0.7174 | 0.4741 | 0.1783 | 0.0151 | `$0/MAU` |
| **4-Family GPU Super-Teacher** (LGBM + XGB + CatBoost + MLP; ConvNeXt + Swin + DINOv2 + SigLIP + E5) | 5-Fold Nested CV (14,993 pets) | **0.7884** `[0.7806, 0.7964]` (QWK `0.4385`) | **0.5770** | **0.1587** | **0.0083** | Training only |
| **Deployed Winner `S5`** (`302.1 KB`, 28f, 260t) | 5-Fold Nested CV (14,993 pets, single-seed) | **0.7230** `[0.7140, 0.7313]` | **0.4875** | **0.1766** | **0.0088** | **`$0/MAU`** |
| **Exact Deployed `risk_model_v2_real.json` reloaded in Node.js** | **20% Locked Holdout (`3,005` unseen pets, `1,123` unseen rescuers)** | **0.7465** `[0.7276, 0.7660]` | **0.5165** | **0.1712** | **0.0235** | **`0.50 ms` median, `$0/MAU`** |

- **Exact Deployed-JSON Parity (`reports/v2_tournament_report.json` & `reports/parity/deployed_treeshap_evidence.json`):** Across all 3,005 locked holdout pets, Node.js `vetdana_scorer.mjs` vs Python `sklearn` max raw logit diff = `0.0` and max calibrated probability diff = `1.11e-16`; across 30 versioned real+boundary cases, max exact TreeSHAP diff vs `shap.TreeExplainer` = `2.22e-16`.
- **Honest distillation & Canvas-12 deltas (RescuerID-clustered bootstrap, 5,595 clusters):** observed `+0.0057 AUC` delta over direct `S0` (`p = 0.070`, not statistically significant at `p < 0.05`; retaining **91.7%** of the 4-family GPU Super-Teacher, `+0.0133 PR-AUC`, `-42% ECE15`: `0.0088` vs `0.0151`); observed `+0.0031 AUC` delta from Canvas-12 (`p = 0.096`, not statistically significant at `p < 0.05`). Both sit near the noise threshold and are reported candidly.
- **Pawpularity 2021 (`9,912 / 9,912` valid photos, `0` missing; 100% exhaustive all-pairs Hamming ≤ 6 clustering grouping `11,609` pairs / `1,854` duplicate links into `8,058` groups; split by `1,672` cross-competition overlap):** DINOv2 reaches **17.59 / 17.38 RMSE unseen** (`ρ = 0.499`), 4-backbone stack **17.63 / 17.38 unseen** (`ρ = 0.493`), vs honest browser Canvas-12 GBDT `20.55 / 20.54` against `20.59` mean baseline.
- **5 Malaysia Rescue Discoveries (`reports/v2_malaysia_discoveries.json`):** Photo saturation (`62.5% → 18.5%` >100d from 0 to 6+ photos; cats `67.4% → 16.0%`), Klang Valley concentration (`83.8%` listings in Selangor+KL with `26.6%` >100d vs `35.1%` outside), Kampung dog penalty (`31.9%` vs `15.4%` named breeds), black cat gap (`28.0%` vs `24.0%`), RM 51–150 adoption fee cliff (`41.7%` dogs), and the **Age–Sterilization Simpson's Paradox** (`41.5%` vs `26.5%` driven by age confounding).
- **Subgroup Fairness Audit (`[R]`):** Cat `0.7318`, Dog `0.7137`, Klang Valley `0.7238`, Outside KV `0.7003`.

---

## Honest Evaluation Protocol

Every artifact, notebook cell, and UI card is explicitly labelled:
- **`[R]` / `# EVAL: REAL`:** Measured on official PetFinder.my Kaggle starter datasets + OpenDOSM CC BY 4.0 + Oxford-IIIT CC BY-SA 4.0.
- **`[S]` / `# EVAL: SINTETICO`:** Calibrated simulations (10,000-path Monte Carlo fundraising, cross-family 5-bot-archetype benchmark `AUROC 0.9561`, and illustrative `[S/REF]` Malaysian clinic tariff bands).

---

## Quick Start & Reproducibility

```bash
# Python tests (data leakage, economics, simulations, pHash & Canvas-12 parity,
# exact deployed TreeSHAP vs versioned shap.TreeExplainer evidence, JS parity, Playwright browser e2e)
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/pytest -q

# Web app — clean-checkout order (web/dist/ is built locally and git-ignored)
cd web
npm install
npm run sync-assets
npm run build
npm test -- --run

# Full cryptographically-traceable verification (runs sync-assets, build, vitest,
# 1,000-iter Node latency benchmark, pytest, mandatory zero-skip Playwright E2E,
# legacy-script ban, exact dist count/KB check, and optional --check-hp PC<->HP sync)
cd ..
.venv/Scripts/python scripts/verify_all.py
```

## Key Deliverables in This Repository

- **Kaggle Writeup (<1,500 words):** `docs/WRITEUP_FINAL.md`
- **Reproducible Kaggle Notebook:** `notebooks/vetdana_kaggle_notebook.ipynb`
- **Walkthrough Video Script (~2:47 nine-scene v2.4 storyboard, 1080p30):** `docs/VIDEO_SCRIPT_FINAL.md` (`VetDana_FurGood_Demo_v2.mp4`). Canonical video note: the script and `scripts/produce_demo_video.py` now carry the nine-scene v2.4 storyboard (anti-scam hook inside the first 25 s; target `162–172 s`, strictly `< 180 s`); the final MP4 must be re-recorded from the v2.4 build before Kaggle delivery — the previously uploaded v2.3 MP4 (`161.80 s` = `2:41.8`, 1080p30, on YouTube) is the older cut.
- **Static Browser App (`$0/MAU`):** `web/` (build `web/dist/` locally via `npm run build` for Cloudflare Pages)
- **Zero-Dependency JS Engines:** `web_engine/vetdana_scorer.mjs`, `web_engine/photo_shield.mjs`, `web_engine/canvas_vision.mjs`
- **Verified Canonical Reports & Evidence:** `reports/v2_tournament_report.json`, `reports/v2_malaysia_discoveries.json`, `reports/parity/deployed_treeshap_evidence.json`, `reports/latency_benchmark.json`, `reports/unit_economics_table.json`, `reports/verification_manifest.json`

## Privacy & Licensing

Published exclusively under `mcanase92` / `mcanase92-dot`. Contains zero personal data, zero credentials, and zero requests to `petfinder.my`. See `THIRD_PARTY_NOTICES.md` for full dataset attributions (OpenDOSM CC BY 4.0, Oxford-IIIT CC BY-SA 4.0, Kaggle competition terms).
