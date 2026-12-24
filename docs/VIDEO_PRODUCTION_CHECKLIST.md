# VetDana v2.4 — Guion de Producción y Checklist del Vídeo (nueve escenas, ~2:42–2:52, < 3:00)

Objetivo: vídeo de demostración + pitch para el jurado de Fur Good (`VetDana_FurGood_Demo_v2.mp4`), guion v2.4 de nueve escenas (gancho antifraude en los primeros ~25–35 s).
Servidor local: `cd web && npm run sync-assets && npm run build && npx serve dist -l 4173`
→ `http://127.0.0.1:4173/` (o la URL pública de Cloudflare Pages).
Grabación: **1920×1080 @ 30 fps**, full-bleed sin bordes, cursor amarillo visible, subtítulos EN quemados.

## Checklist previa (T-10 min)
- [ ] `npm run sync-assets && npm run build && npm test -- --run` en verde (`web/dist`: 30 ficheros / 1,062.4 KB).
- [ ] `.venv/Scripts/python scripts/verify_all.py` en verde (`all_ok: true`, con 7/7 pruebas Playwright E2E sin saltos y evidencia TreeSHAP desplegada verificada).
- [ ] Notebook público de Kaggle en estado `COMPLETE` con celdas `# EVAL: REAL` / `# EVAL: SINTETICO`.
- [ ] Banner `SIMULATED DEMO` y etiquetas `Demo Clinic (Fictional)` visibles en pantalla; cero datos personales reales.

## Guion de producción (alineado con `SCENES` de `scripts/produce_demo_video.py`; tiempos estimados, los fija `ffprobe`)

| Tiempo est. | Qué se ve / qué se pulsa | Narración / verificación en pantalla |
|---|---|---|
| 0:00–0:12 | Tarjeta inicial v2.4 "Fake-Proof Vet Bills + a 1-Line Listing Plugin" (pills `SHA-256 Invoice Seals` · `<vetdana-invoice-card>` · `Anti-Scam Share Cards` · `$0/MAU · EN · BM · 中文`). | Apertura: facturas a prueba de fraude + plugin de 1 línea con IA verificada de 302.1 KB. |
| 0:12–0:35 | **Live Intake & Catalog Check** → **"Simulate catalog duplicate photo"** (escudo `pHash` Hamming ≤ 10 en vivo) → **"Try an unseen animal"** → verificador de facturas MY con **RM 2500** → alerta `Outlier` + SHA-256 64 hex. | Gancho antifraude en los primeros 25–35 s: duplicados de catálogo + factura fuera de baremo con sello SHA-256. |
| 0:35–0:55 | `/widget-demo.html`: idioma en vivo **EN → BM → 中文 → EN**, cambio de animal (`#demo-campaign-select`), `<details>` **Exact Lundberg TreeSHAP** (`widget-treeshap`) en el plugin de 1 línea. | Demo del plugin `<vetdana-invoice-card>` incrustado en una ficha de adopción ficticia, con snippet de 1 línea copiable. |
| 0:55–1:24 | `?campaign=DEMO-CAMP-001` con cambio trilingüe → **Tarjeta Antifraude** `<canvas>` (`share-card-canvas`, QR DuitNow simulado `DEMO ONLY`, `share-card-sha256` 64 hex) → `monthly-tranche-toggle` → `tranche-plan-box` (auto-stop 100 %) → **Continue to payment** → email demo → **Pay … (simulated)**: **DuitNow QR RM 0.00 / FPX RM 0.39 / Stripe MY RM 1.75** (nota fechada 2026) → recibo `#VD-2026-…`. | Tarjeta antifraude WhatsApp/Telegram + padrino por tramos con cierre automático + rails MY 2026 comparados. |
| 1:24–1:43 | **Live Intake** → **"Analyze in my browser ($0)"** (~0.50 ms mediana) → Vista Humana + **What-If Planner** (`Add 4+ photos`, `Waive adoption fee → RM 0`) + **Canvas-12 Photo Quality Diagnostics**. | Inferencia 100 % local + planner en vivo + 12 métricas visuales 0 KB. |
| 1:43–1:59 | **Technical Inspector (for judges)**: probabilidad calibrada Platt, TreeSHAP exacto Lundberg, `302.1 KB`, `REAL_PETFINDER_TRAINED [R]`. | Paridad exacta `2.22e-16` en 30 casos versionados + `0.7465` holdout / `0.7230` 5-fold CV. |
| 1:59–2:12 | **Impact & Judges** → **Data Science & Distillation [R]**: Pareto SVG (`0.7884` teacher / `S5 0.7230` / `302.1 KB`) + Pawpularity (`17.38` unseen RMSE, 1,854 enlaces protegidos, 1,672 solapamientos auditados). | Reproducibilidad real auditada vía `scripts/verify_all.py` y el cuaderno público de Kaggle. |
| 2:12–2:28 | **Malaysia Discoveries [R]** (curva 62.5 % → 18.5 %, 83.8 % Selangor+KL, Simpson) + **Cost & Rails** (slider 100k MAU → `$0.00`). | Ciencia de datos aplicada a Malasia + coste `$0/MAU` a cualquier escala. |
| 2:28–2:42+ | Tarjeta final: métricas v2.4 (sellos fake-proof, plugin 1 línea, tarjetas antifraude, `0.7465`/`0.7230`) + Apache-2.0 + cuaderno Kaggle + `mcanase92`. | Cierre limpio y comprobación visual de 6 fotogramas extraídos. |

## Números de referencia verificados (v2.2→v2.4)
- **Entrega del MP4:** el vídeo publicado corresponde al corte anterior (diez escenas v2.3, `161.80 s` = `2:41.8`, 1080p30); se regraba con el guion v2.4 de nueve escenas antes de la entrega (ver `docs/VIDEO_SCRIPT_FINAL.md`, nota de regrabación). La entrega de Kaggle recibe una URL de vídeo, no un nombre de archivo local.
- Modelo desplegado `S5`: **302.1 KB** (IEEE-754 completo, 28f/260t, calibrador único `platt`) · `web/dist`: **30 ficheros / 1,062.4 KB** · mayor fichero `302.6 KB` · latencia medida en Node.js: **0.50 ms mediana** (0.58 ms media, p95 1.04 ms) en `reports/latency_benchmark.json` (Node v24.13.1, AMD Ryzen AI 9 365, Windows 11, 1.000 ejecuciones; varía según navegador/dispositivo) · paridad TreeSHAP desplegada: **2.22e-16** en `reports/parity/deployed_treeshap_evidence.json`.
- Métricas reales (`reports/v2_tournament_report.json`): Super-Teacher **0.7884** (QWK **0.4385**) · `S5` 5-fold nested CV **0.7230** `[0.7140, 0.7313]` (PR-AUC **0.4875**, Brier **0.1766**, ECE15 **0.0088**, retención **91.7 %**) · `S5` exacto recargado en Node.js sobre locked holdout 20 % (3,005 mascotas / 1,123 rescatistas no vistos): **0.7465** (PR-AUC **0.5165**, Brier **0.1712**, diff JS vs Python **1.11e-16**).
- Pawpularity `[R]`: búsqueda exhaustiva Hamming ≤ 6 (9,912/9,912 fotos válidas, 0 faltantes, 1,854 enlaces duplicados protegidos) → DINOv2 **17.38** unseen (`ρ 0.499`), 4-backbone **17.38** unseen (`ρ 0.493`), Canvas-12 **20.54** vs baseline **20.59**.
- Chequeo duplicados `[R-Oxford]`: **AUROC 1.00 / F1 1.00** (16 fotos CC BY-SA); en UI solo compara contra el catálogo local de la demo.
