# VetDana — Guion de Producción y Checklist del Vídeo (~2:41, ≤ 3:00 min)

Objetivo: vídeo de demostración + pitch para el jurado de Fur Good (`VetDana_FurGood_Demo_v2.mp4`).
Servidor local: `cd web && npm run sync-assets && npm run build && npx serve dist -l 4173`
→ `http://127.0.0.1:4173/` (o la URL pública de Cloudflare Pages).
Grabación: **1920×1080 @ 30 fps**, full-bleed sin bordes, cursor amarillo visible, subtítulos EN quemados.

## Checklist previa (T-10 min)
- [ ] `npm run sync-assets && npm run build && npm test -- --run` en verde (`web/dist`: 28 ficheros / 1,003.5 KB).
- [ ] `.venv/Scripts/python scripts/verify_all.py` en verde (`all_ok: true`, con 5/5 pruebas Playwright E2E sin saltos y evidencia TreeSHAP desplegada verificada).
- [ ] Notebook público de Kaggle en estado `COMPLETE` con celdas `# EVAL: REAL` / `# EVAL: SINTETICO`.
- [ ] Banner `SIMULATED DEMO` y etiquetas `Demo Clinic (Fictional)` visibles en pantalla; cero datos personales reales.

## Guion de producción (alineado con `scripts/produce_demo_video.py`)

| Tiempo | Qué se ve / qué se pulsa | Narración / verificación en pantalla |
|---|---|---|
| 0:00–0:10 | Tarjeta inicial VetDana → Hero cálido v2 + pestaña **Campaigns**. | Problema real en Malasia (gastos veterinarios + estafas Telegram QR) + `$0/MAU`. |
| 0:10–0:24 | Banner `SIMULATED DEMO`, etiquetas `Demo Clinic (Fictional)` y cambio **EN → BM → 中文 → EN**. | 3 idiomas al instante, 0 % comisión de plataforma, demo simulada declarada. |
| 0:24–0:40 | Pestaña **Live Intake & Catalog Check** → **"Try an unseen animal"** → **"Analyze in my browser ($0)"** → Vista Humana. | Inferencia 100 % local en navegador; consejos claros y accionables. |
| 0:40–0:56 | **What-If Rescue Triage Planner** (`Add 4+ photos`, `Waive adoption fee → RM 0`) + **Canvas-12 Photo Quality Diagnostics**. | Recálculo en ~0.50 ms mediana (medido en Node v24.13.1; varía por navegador/dispositivo; `reports/latency_benchmark.json`) + 12 métricas visuales 0 KB. |
| 0:56–1:16 | **Technical Inspector (for judges)**: probabilidad calibrada Platt, TreeSHAP exacto Lundberg, tamaño `302.1 KB`, `REAL_PETFINDER_TRAINED [R]`. | Paridad exacta `2.22e-16` en 30 casos versionados del artefacto real + `0.7465` holdout / `0.7230` 5-fold CV. |
| 1:16–1:32 | **"Simulate catalog duplicate photo"** (chequeo local del catálogo, Hamming ≤ 10) + **Malaysian Vet-Invoice Verifier** (tarifas MY + huella SHA-256 local). | Alcance honesto: solo catálogo demo local y huella de contenido local en navegador. |
| 1:32–1:54 | Pestaña **Campaigns** → factura clínica → checkout RM50 → **DuitNow QR 0 % vs FPX RM 0.39 vs Stripe MY 3 % + RM 1.00** (nota fechada 2026) → recibo `#VD-…`. | Comisiones MY 2026 visibles + nota de privacidad local del correo demo. |
| 1:54–2:12 | Pestaña **Impact & Judges** → **Data Science & Distillation [R]**: Pareto SVG (`0.7884` teacher / `S5 0.7230` / `302.1 KB`) + tabla Pawpularity (`17.38` unseen RMSE, 1,854 enlaces duplicados protegidos). | Reproducibilidad real auditada vía `scripts/verify_all.py` y el cuaderno público de Kaggle. |
| 2:12–2:30 | **Malaysia Discoveries [R]** (curva fotos 62.5 % → 18.5 %, 83.8 % Selangor+KL, Simpson) + **Cost & Rails** (slider 100k MAU → `$0.00`). | Ciencia de datos aplicada a Malasia + coste `$0/MAU` a cualquier escala. |
| 2:30–2:41 | Tarjeta final: logo + métricas v2.2 + Apache-2.0 + cuaderno Kaggle público + `mcanase92`. | Cierre limpio y comprobación visual de 6 fotogramas extraídos. |

## Números de referencia verificados (v2.2)
- **Vídeo canónico (entrega):** `VetDana_FurGood_Demo_v2.mp4` (`161,80 s` = `2:41,8`, 1080p30), subido a YouTube. La entrega de Kaggle recibe una URL de vídeo, no un nombre de archivo local; el nombre preliminar que insinuaba la duración se retiró deliberadamente para no contradecir la duración real `2:41,8`.
- Modelo desplegado `S5`: **302.1 KB** (IEEE-754 completo, 28f/260t, calibrador único `platt`) · `web/dist`: **28 ficheros / 1,003.5 KB** · latencia medida en Node.js: **0.50 ms mediana** (0.58 ms media, p95 1.04 ms) en `reports/latency_benchmark.json` (Node v24.13.1, AMD Ryzen AI 9 365, Windows 11, 1.000 ejecuciones; varía según navegador/dispositivo) · paridad TreeSHAP desplegada: **2.22e-16** en `reports/parity/deployed_treeshap_evidence.json`.
- Métricas reales (`reports/v2_tournament_report.json`): Super-Teacher **0.7884** (QWK **0.4385**) · `S5` 5-fold nested CV **0.7230** `[0.7140, 0.7313]` (PR-AUC **0.4875**, Brier **0.1766**, ECE15 **0.0088**, retención **91.7 %**) · `S5` exacto recargado en Node.js sobre locked holdout 20 % (3,005 mascotas / 1,123 rescatistas no vistos): **0.7465** (PR-AUC **0.5165**, Brier **0.1712**, diff JS vs Python **1.11e-16**).
- Pawpularity `[R]`: búsqueda exhaustiva Hamming ≤ 6 (9,912/9,912 fotos válidas, 0 faltantes, 1,854 enlaces duplicados protegidos) → DINOv2 **17.38** unseen (`ρ 0.499`), 4-backbone **17.38** unseen (`ρ 0.493`), Canvas-12 **20.54** vs baseline **20.59**.
- Chequeo duplicados `[R-Oxford]`: **AUROC 1.00 / F1 1.00** (16 fotos CC BY-SA); en UI solo compara contra el catálogo local de la demo.
