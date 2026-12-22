# VetDana v2 — Guion Operativo Final del Vídeo (~2:41, ≤ 3:00 min)

**Vídeo:** `VetDana_FurGood_Demo_v2.mp4` · 1080p30 · navegador 110 % · cursor
amarillo · subtítulos EN quemados. URL local de grabación: `npx serve dist -l
4173` → `http://127.0.0.1:4173/` (web rediseñada v2.2 construida en
`web/dist`, 28 ficheros / 1,003.5 KB). Idioma del vídeo: INGLÉS (narración y
ratón en EN; el selector BM/中文 solo se muestra unos segundos). La web
SIEMPRE con el banner "SIMULATED DEMO" visible y etiquetas "Demo Clinic (Fictional)".

**Regla de oro:** cada clic se pausa 0,5 s antes y 1 s después. Cero scroll
hacia arriba. Si aparece un "NaN"/error, se descarta la toma entera.

## Guion segundo a segundo (EN = texto narrado en off)

| Tiempo | Qué se pulsa / se ve en pantalla | Narración EN (literal) |
|---|---|---|
| 0:00–0:10 | Título VetDana → Hero cálido v2: logo SVG VetDana + claim "Transparent vet-bill fundraising for Malaysian rescues". Corte a la pestaña **Campaigns**. | "Malaysia's animal rescues pay veterinary bills out of pocket, while Telegram QR scams erode donor trust. Meet VetDana: transparent vet-bill crowdfunding powered by zero-dollar in-browser AI." |
| 0:10–0:24 | Banner "SIMULATED DEMO", etiquetas "Demo Clinic (Fictional)" y selector **EN → BM → 中文 → EN** (3 cambios rápidos del hero). | "Every gift settles directly against an itemized clinic invoice — with zero platform fee — across English, Bahasa Malaysia, and Chinese. Everything shown here is an honest simulated demo." |
| 0:24–0:40 | Pestaña **Live Intake & Catalog Check**. Clic en **"Try an unseen animal"** → **"Analyze in my browser ($0)"** → **Vista Humana**. | "When a rescue cat arrives, the rescuer runs our risk model right inside the browser. No server ever receives a request. The Human View gives clear, actionable steps instead of raw jargon." |
| 0:40–0:56 | **Live What-If Rescue Triage Planner (live)**: toggles "Add 4+ photos" y "Waive adoption fee → RM 0" → recálculo ~0.50 ms mediano (medido en Node v24.13.1; varía por navegador/dispositivo) + **Live Photo Quality Diagnostics (Canvas-12, 0 KB)**. | "With the live What-If Planner, toggling four-plus photos or waiving an upfront adoption fee recomputes long-stay risk in half a millisecond — paired with a zero-kilobyte photo quality check." |
| 0:56–1:16 | Expande **"Technical inspector (for judges)"**: `Calibrated probability`, waterfall TreeSHAP exacto (Lundberg), latencia medida, `302.1 KB`, `REAL_PETFINDER_TRAINED [R]`. | "For the judges, the Technical Inspector runs exact Lundberg TreeSHAP — verified on this exact 302-kilobyte artifact to 2.22e-16 against Python's shap library. Reloaded in Node.js on 3,005 locked unseen pets it scores 0.7465 AUC, and 0.7230 across five-fold nested CV — 91.7 percent of our 0.7884 four-family GPU teacher, at zero dollars per user." |
| 1:16–1:32 | Clic en **"Simulate catalog duplicate photo"** → alerta local del catálogo (Hamming ≤ 10) → volver a **"Try an unseen animal"** → **Malaysian vet-invoice tariff & local SHA-256 content fingerprint**. | "Campaign photos are hashed on-device to catch duplicates against the local demo catalog. Below, our Malaysian vet-invoice checker flags outlier clinic prices and computes a local SHA-256 content fingerprint." |
| 1:32–1:54 | Pestaña **Campaigns** → **"View bill & sponsor"** → **"Sponsor bill"** → checkout RM50 → **DuitNow QR 0% vs FPX RM 0.39 vs Stripe MY 3% + RM 1.00** (nota fechada 2026 visible) → email demo local → recibo `#VD-…`. | "At checkout, donors see dated 2026 Malaysian rail fees side by side: zero-percent DuitNow QR and 39-sen FPX versus Stripe's three percent plus one ringgit. Demo receipt fields stay local in your browser and never touch a server." |
| 1:54–2:12 | Pestaña **Impact & Judges** → **"Data Science & Distillation [R]"**: ParetoChart SVG (`0.7884` teacher, `S5 0.7230` en `302.1 KB`) + tabla Pawpularity con 1,854 enlaces duplicados protegidos (`17.38` unseen RMSE). | "On Impact and Judges, every number comes from strictly nested RescuerID-grouped validation on real PetFinder data: our 0.7884 four-family GPU teacher, distillation Pareto frontier, and exhaustive duplicate-grouped Pawpularity reaching 17.38 unseen RMSE." |
| 2:12–2:30 | Sub-pestañas **"Malaysia Discoveries [R]"** (62.5% → 18.5%, 83.8% Selangor+KL, Simpson 41.5% vs 26.5%) + **"Cost & Rails"** (slider 100k MAU → `$0.00`). | "Five Malaysia discoveries guide the product: adding six photos drops long-stay cat risk from sixty-seven to sixteen percent, while eighty-four percent of listings cluster in Klang Valley. Even at one hundred thousand users, VetDana hosting stays zero dollars." |
| 2:30–2:41 | Tarjeta de cierre: logo + métricas v2.2 + Apache-2.0 + cuaderno Kaggle público + mcanase92. | "Built mobile-first, open-sourced under Apache 2.0, and verified end-to-end with automated browser tests and a reproducible public Kaggle notebook. VetDana: an invoice as legible as a price-tag, at a price indistinguishable from free." |

## Números verificados citados (v2.2, `reports/v2_tournament_report.json` + `reports/latency_benchmark.json`)

- Super-Teacher 4 familias: **0.7884** (QWK **0.4385**) · Ganador desplegado `S5`: **302.1 KB** (IEEE-754 completo, 28f / 260t, calibrador único `platt`).
- **Locked Holdout 20 % (JSON exacto recargado en Node.js sobre 3,005 mascotas / 1,123 rescatistas no vistos):** AUC **0.7465** `[0.7276, 0.7660]`, PR-AUC **0.5165**, Brier **0.1712**, ECE15 **0.0235**, diferencia máxima JS vs Python **1.11e-16**.
- **5-Fold Nested CV (14,993 mascotas, 5,595 rescatistas, 1 semilla):** AUC **0.7230** `[0.7140, 0.7313]`, PR-AUC **0.4875**, Brier **0.1766**, ECE15 **0.0088**, retención **91.7 %**; delta RescuerID-clustered vs S0 **+0.0057** (`p=0.070`), Canvas-12 **+0.0031** (`p=0.096`).
- **Latencia medida (`reports/latency_benchmark.json`, 1,000 iteraciones en Node v24.13.1, AMD Ryzen AI 9 365, Windows 11):** **0.50 ms mediana** (0.58 ms media, 1.04 ms p95) con TreeSHAP exacto; varía según navegador/dispositivo, no es una constante universal; paridad desplegada **2.22e-16** en 30 casos versionados (`reports/parity/deployed_treeshap_evidence.json`).
- **Pawpularity [R] (Hamming ≤ 6 exhaustivo todos-contra-todos, 9,912/9,912 válidas, 1,854 enlaces duplicados protegidos):** DINOv2 **17.59 all / 17.38 unseen** (`ρ=0.499`), 4-backbone **17.63 / 17.38 unseen** (`ρ=0.493`), Canvas-12 **20.55 / 20.54** vs baseline **20.59**.
- `web/dist`: **28 ficheros · 1,003.5 KB total · mayor 302.1 KB**.
