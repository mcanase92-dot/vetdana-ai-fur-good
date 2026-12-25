# VetDana v2 — Transparent Vet-Bill Fundraising for Malaysian Rescues, at $0/MAU

**mcanase92 · Apache-2.0 · [R] = real, [S] = simulation · App: https://vetdana.pages.dev/ · Plugin: https://vetdana.pages.dev/widget-demo · Video: https://youtu.be/jQQtN7QvDg0 · Repo: https://github.com/mcanase92-dot/vetdana-ai-fur-good**

## 1 · The Problem & Money Flow (Impact)

Malaysian rescues pay vets out of pocket, then fundraise with raw photos and
bank numbers — eroding donor trust. PAWS, Second Chance and HOPE Johor (2024)
warned of fake Telegram "tasks" using bogus Touch 'n Go and DuitNow QR codes;
in June 2026 an impersonator collected street cash for SPCA Melaka. Need is
chronic (Second Chance: RM 40,000/month, 500+ animals); medical crowdfunding
rarely succeeds (<12% reach goal; JNCCN 2025: 11.5%).
Cats form 62% of our calibrated mix; VetDana is cat-first and trilingual:
English, Bahasa Malaysia, 中文.

VetDana restructures the money flow, Watsi-style: every gift settles against
an itemized clinic invoice — no intermediary wallet, 0% platform fee, optional
voluntary tips. Checkout displays a dated 2026 schedule (verified Q1–Q4 2026):
DuitNow QR bank-exempt RM 0.00 (RHB 0.35%, TnG 0.50%), FPX RM 0.39 flat
(≤ RM 2,000), vs Stripe MY 3% + RM 1.00 = RM 1.75 (eating 7–13% of RM 10–25
gifts; illustrative). Growth loops: a 30-day second-gift reminder (retention
18.9% → 51.9%, FEP 2025); 1:1 sponsored matching (RM 300/day cap; Karlan &
List, AER 2007: +22% giving, +19% revenue). Payments, clinics
("Demo Clinic (Fictional)") and sponsors are fictional SIMULATED DEMO data.

## 2 · Architecture — v2.2: heavy GPU trains, exact verified JSON serves

Four teacher families (LightGBM, XGBoost, CatBoost, MLP; tabular, text, 4 GPU
backbones, fold-isolated Canvas-12) train on 14,993 rescuer-grouped pets under
strict 5 outer × 4 inner StratifiedGroupKFold nesting by RescuerID (0 overlap);
distillation targets never touch outer rows. The stacked
Super-Teacher reaches nested AUC 0.7884 [0.7806, 0.7964], QWK 0.4385.

v2.2 locks an explicit 20%
RescuerID-grouped External Holdout (3,005 unseen pets, 1,123 unseen rescuers).
Strictly inside 80% Dev (11,988 pets), inner CV selects student S5 (28
browser features = 16 tabular + 12 Canvas, 260 trees), fits one Platt
calibrator out-of-fold, and exports full IEEE-754 `risk_model_v2_real.json`
(302.1 KB). Reloading that EXACT JSON in Node.js `vetdana_scorer.mjs` on all
3,005 locked holdout pets yields AUC 0.7465 [0.7276, 0.7660], PR-AUC 0.5165,
Brier 0.1712, ECE15 0.0235 (max |JS − sklearn| prob diff 1.11e-16). On full
5-fold nested CV (14,993 pets, single-seed parity), S5 scores AUC 0.7230
[0.7140, 0.7313], PR-AUC 0.4875, Brier 0.1766, ECE15 0.0088 — 91.7% teacher
retention at $0/MAU. Observed RescuerID-clustered deltas vs direct S0 (+0.0057
AUC, p = 0.070) and Canvas-12 (+0.0031 AUC, p = 0.096): both positive, not
statistically significant at p < 0.05.

Attributions use exact Lundberg TreeSHAP (Algorithm 2, per-node cover),
verified on the deployed 302.1 KB JSON across 30 versioned real+boundary cases
(`reports/parity/deployed_treeshap_evidence.json`) to max 2.22e-16 vs
`shap.TreeExplainer`, with exact local accuracy (base + ΣSHAP = logit).
Benchmarking (1,000 runs, Node v24.13.1, AMD Ryzen AI 9 365,
Windows 11; `reports/latency_benchmark.json`): 0.50 ms median (0.58 ms mean,
1.04 ms p95) including TreeSHAP; latency is device/browser dependent, not
universal. Static bundle `web/dist/`: 1,062.8 KB
across 30 files (largest 302.9 KB) at $0/MAU.

## 3 · Data Science `[R]` — honest nesting & exhaustive duplicate protection

Strict nesting closed an earlier distillation leak: distillation beats direct
browser training by +0.0133 PR-AUC (0.4875 vs 0.4741), cutting ECE15 42%
(0.0088 vs 0.0151). Data: Adoption Prediction 2019
(14,993 pets, 5,595 rescuers) and Pawpularity 2021 (9,912 valid photos, 0
missing), Kaggle starters only, plus OpenDOSM (CC BY 4.0). Controls: 5×4
nested StratifiedGroupKFold by RescuerID, RescuerID aggregates banned,
fold-isolated Canvas-12 imputation. On Pawpularity, exhaustive all-pairs
Hamming ≤ 6 over all 9,912 valid pHashes groups 11,609 near-duplicate pairs
into 8,058 groups (1,854 links protected; 0 split); the 1,672 cross-competition
pairs (16.87%) are audited separately, never co-trained. Five Malaysia
findings `[R]`:

1. Photo saturation: >100d risk falls 62.5% → 18.5% from 0 to 6+ photos; cats
   67.4% → 16.0%.
2. Fee cliff: dogs at RM 51–150 wait longest — 41.7% >100d (cats 32.7%).
3. Breed & coat bias: kampung dogs 31.9% vs 15.4% named breeds; black cats
   28.0% vs 24.0%.
4. Equity: Selangor + KL hold 83.8% of listings; outside Klang Valley 35.1%
   wait >100d vs 26.6% inside.
5. Age–sterilization Simpson's paradox: fully medically-ready pets wait longer
   (41.5% vs 26.5%) due to age confounding; UI explains context, never fake
   causality.

Subgroup Fairness `[R]`: AUC 0.7318 (Cat), 0.7137 (Dog), 0.7238 (Klang
Valley), 0.7003 (outside).

Honest photo-appeal contrast `[R]`: under nested CV with 1,854 exhaustive
Hamming ≤ 6 links grouped, DINOv2 ridge hits 17.59 all / 17.38 unseen RMSE
(8,240 photos, rho 0.499); 4-backbone stack hits 17.63/17.38 (rho 0.493);
browser Canvas-12 GBDT scores an honest 20.55/20.54 vs 20.59 mean baseline —
pixel heuristics help adoption risk slightly; photo aesthetics need vision
transformers.

## 4 · Product Features Nobody Can Copy

Live What-If Planner toggles ("add 4+ photos", "waive fee → RM 0") recompute
risk on-device in ~0.50 ms median (device dependent), Before → After. Canvas-12 Photo Diagnostics
(0 KB) grades brightness, focus and centering in-page. Vet-Invoice Verifier
computes a local canonical SHA-256 fingerprint (no clinic-identity or
timestamp claim without a clinic signature server), paired with an on-device
Catalog Duplicate-Photo Check (local demo catalog only, Hamming ≤ 10, never
open-web). Receipt emails stay browser-only — never transmitted or
stored.

v2.4 fake-proof distribution: the 1-line `<vetdana-invoice-card>` plugin
(`vetdana-widget.js`, zero-dep Shadow DOM, EN/BM/中文) embeds the bill, MY
bands, semaphore, TreeSHAP and SHA-256 seal in any listing — exact logit/SHAP
parity (<1e-12 across 8/8 campaigns). The `<canvas>` WhatsApp/Telegram card
stamps a simulated DuitNow QR + pHash/SHA-256 seals; monthly invoice-tranche
sponsorship auto-stops at 100%.

## 5 · Fundraising & Anti-Bot Simulations `[S]`

Monte Carlo (10,000 paths, seed 42, calibrated public benchmarks — not measured
performance): 8%-conversion mobile campaign nets P10/P50/P90 of RM 19,440 /
20,929 / 22,423 in 30 days vs RM 11,392 / 12,599 / 13,808 for a 5% welfare
control; top tornado driver: mobile conversion (RM 8,308) above retention (RM
4,474). Anti-bot `[S]`: across 12,229/15,990 synthetic events from five unseen
bot families, cross-family GBDT hits AUROC 0.9561 (PR-AUC 0.9570, TPR 62.3% @
1% FPR) vs wallet 0.496 and Isolation Forest 0.405. The pHash
duplicate benchmark `[R-Oxford]` (16 Oxford-IIIT photos, 112 positive / 120
negative pairs) scores AUROC 1.00, F1 1.00 @ Hamming ≤ 10, 0 JS↔Python bit
mismatches.

## 6 · Operating Cost & Break-Even

Hosted API (7.5 analyses/MAU/month) vs in-browser (Cloudflare
Pages free tier), USD/month at 1k→100k MAU: Flash-Lite Batch $0.40 → $39.75;
Flash-Lite Std $0.80 → $79.50; Haiku 4.5 $8.85 → $885.00; Sonnet 5.6 $17.70 →
$1,770.00; VetDana $0.00 at every scale. Against a $5/mo edge floor, paid APIs
win only below: Batch 12,500 MAU, Std 6,250, Haiku 562, Sonnet 282. Fees per
RM 25 gift: DuitNow QR RM 0.00 (0.35%/0.5% RHB/TnG), FPX RM 0.39, Stripe MY
RM 1.75.

## 7 · UX, Live Demo & Honest Limitations

Audited on desktop and 375×812 (zero overflow); 2:43 1080p30 video
(`VetDana_FurGood_Demo_v2.mp4`). Dated 2026 rail fees
show at checkout and Cost
& Rails. Scores are dual-layer: Vista Humana (semaphore, "±N of 100 similar
animals wait >100 days", actionable advice) and Technical Inspector (calibrated
prob, raw logit, exact TreeSHAP waterfall, measured latency, 302.1 KB,
`REAL_PETFINDER_TRAINED [R]`). Limitations: adoption data ends Feb 2019
(temporal drift); 16.87% cross-competition overlap limits Pawpularity claims;
RescuerID-grouped metrics are conservative; 2026 rail fees may change;
duplicate checks cover local catalog only; Simpson's paradox is descriptive;
scoring is not veterinary diagnosis; `[S]` numbers use calibrated public
benchmarks. Licenses: Apache-2.0, Kaggle terms, Oxford-IIIT CC BY-SA 4.0,
OpenDOSM CC BY 4.0. Zero requests to petfinder.my; zero personal data; public
identity mcanase92 only.

**A rescue's invoice should be as legible as a price-tag — VetDana makes it
so, at a price indistinguishable from free.**
