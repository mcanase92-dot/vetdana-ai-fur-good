# VetDana v2.4 — Guion Operativo Final del Vídeo (nueve escenas, ~2:42–2:52, estrictamente < 3:00)

**Vídeo:** `VetDana_FurGood_Demo_v2.mp4` · 1080p30 · navegador a tamaño 1:1
(grabación 1280×720 full-bleed reescalada a 1920×1080) · cursor amarillo ·
subtítulos EN quemados. URL local de grabación: `npx serve dist -l
4173` → `http://127.0.0.1:4173/` (app v2.4 construida en `web/dist`,
30 ficheros / 1,062.4 KB). Idioma del vídeo: INGLÉS (narración y
ratón en EN; los selectores BM/中文 y el plugin trilingüe se muestran en
pantalla). La web SIEMPRE con el banner "SIMULATED DEMO" visible y etiquetas
"Demo Clinic (Fictional)".

**Regla de oro:** cada clic se pausa 0,5 s antes y 1 s después. Cero scroll
hacia arriba. Si aparece un "NaN"/error, se descarta la toma entera.

**Anti-saturación v2.4:** el gancho antifraude queda en vivo en los primeros
~25–35 s (escena `01_antiscam_hook` justo tras la tarjeta de intro). El arsenal
técnico (What-If, TreeSHAP, Impact, costes) se reparte por la mitad final para
que los primeros 20 segundos no concentren todo. Duración: la fija `ffprobe`
sobre la narración TTS (`en-US-AriaNeural`, +3 %) escena a escena; si el bruto
pasa de 166 s entra el normalizador `atempo` (≤ 1.18). Objetivo 162–172 s,
límite duro `< 180 s` (estimación por conteo de palabras ≈ 163 s).

## Guion escena a escena (narración EN literal en `SCENES` de `scripts/produce_demo_video.py`)

| Escena | Tiempo est. | Qué se pulsa / se ve en pantalla | Narración EN (temática; texto literal en `SCENES`) |
|---|---|---|---|
| `00_intro` | 0:00–0:12 | Tarjeta de apertura rompedora: "Fake-Proof Vet Bills + a 1-Line Listing Plugin" con pills `SHA-256 Invoice Seals`, `1-Line <vetdana-invoice-card> Plugin`, `Anti-Scam Share Cards`, `$0/MAU · EN · BM · 中文`. | Fake-proof vet bills + plugin de 1 línea, con IA verificada de 302.1 KB en navegador a `$0/MAU`. |
| `01_antiscam_hook` | 0:12–0:35 | Directo a **Live Intake & Catalog Check**: **"Simulate catalog duplicate photo"** (escudo `pHash` Hamming ≤ 10 cazando al instante la foto repetida de catálogo) → **"Try an unseen animal"** → verificador de facturas malayas con **RM 2500** → alerta `Outlier` fuera de baremo MY + huella **SHA-256** de 64 hex. | El gancho antifraude en vivo: duplicados con Hamming ≤ 10 y factura RM 2,500 marcada `Outlier` con sello SHA-256 inmutable. |
| `02_widget_plugin` | 0:35–0:55 | Abre `/widget-demo.html` (ficha de adopción de un portal de rescate ficticio): cambio de idioma en vivo **EN → BM → 中文 → EN**, cambio de animal en el desplegable `#demo-campaign-select`, y despliegue del panel **Exact Lundberg TreeSHAP** (`widget-treeshap`) dentro del plugin de 1 línea `<vetdana-invoice-card>`. | Una línea de código incrusta la tarjeta verificada —con TreeSHAP exacto— en cualquier ficha de adopción. |
| `03_whatsapp_tranche_checkout` | 0:55–1:24 | Campaña de gato `?campaign=DEMO-CAMP-001` con cambio trilingüe EN/BM/中文 en el selector de idioma → **Tarjeta Antifraude** `<canvas>` (`share-card-canvas`: QR DuitNow simulado `DEMO ONLY` + sellos pHash y SHA-256 de 64 hex en `share-card-sha256`) → checkbox `monthly-tranche-toggle` desplegando el plan de tramos con **auto-stop al 100 %** → **Continue to payment** → email demo local → **Pay … (simulated)** comparando **DuitNow QR RM 0.00 / FPX RM 0.39 / Stripe MY RM 1.75** → recibo `#VD-2026-…`. | Tarjeta antifraude para WhatsApp/Telegram + padrino por tramos de factura con cierre automático al 100 % + checkout con rails MY fechados 2026. |
| `04_intake_whatif` | 1:24–1:43 | **Live Intake**: animal inédito → **"Analyze in my browser ($0)"** (~0.50 ms mediana) → Vista Humana + **What-If Planner** (`Add 4+ photos`, `Waive adoption fee → RM 0`) + **Canvas-12 Photo Quality Diagnostics** (0 KB). | Puntuación 100 % local en ~0.5 ms con planner What-If en vivo y diagnóstico visual Canvas-12. |
| `05_treeshap_parity` | 1:43–1:59 | Expande **"Technical inspector (for judges)"**: `Calibrated probability`, waterfall TreeSHAP exacto (Lundberg), latencia medida, `302.1 KB`, `REAL_PETFINDER_TRAINED [R]`. | Paridad exacta `2.22e-16` vs `shap.TreeExplainer`; artefacto exacto recargado: `0.7465` holdout bloqueado / `0.7230` nested CV. |
| `06_impact_ds` | 1:59–2:12 | Pestaña **Impact & Judges** → **"Data Science & Distillation [R]"**: ParetoChart SVG (Super-Teacher GPU 4 familias **0.7884**, frontera `S0..S6`) + tabla Pawpularity **17.38** unseen RMSE con 1,854 enlaces protegidos. | Validación anidada estricta por RescuerID y protección exhaustiva de duplicados. |
| `07_malaysia_cost` | 2:12–2:28 | Sub-pestañas **"Malaysia Discoveries [R]"** (curva 62.5 % → 18.5 %, 83.8 % Selangor+KL, Simpson 41.5 % vs 26.5 %) + **"Cost & Rails"** (slider 100k MAU → **`$0.00`**). | Hallazgos reales de Malasia y coste `$0/MAU` a cualquier escala. |
| `08_outro` | 2:28–2:42+ | Tarjeta final: `0.7884` teacher · `302.1 KB` (`0.7465`/`0.7230`) · sellos fake-proof, plugin 1 línea y tarjetas antifraude · Apache-2.0 · cuaderno Kaggle reproducible · `mcanase92`. | Cierre: factura legible como una etiqueta de precio, a precio indistinguible de gratis. |

## Números verificados citados (v2.2→v2.4, `reports/v2_tournament_report.json` + `reports/latency_benchmark.json`)

- Super-Teacher 4 familias: **0.7884** (QWK **0.4385**) · Ganador desplegado `S5`: **302.1 KB** (IEEE-754 completo, 28f / 260t, calibrador único `platt`).
- **Locked Holdout 20 % (JSON exacto recargado en Node.js sobre 3,005 mascotas / 1,123 rescatistas no vistos):** AUC **0.7465** `[0.7276, 0.7660]`, PR-AUC **0.5165**, Brier **0.1712**, ECE15 **0.0235**, diferencia máxima JS vs Python **1.11e-16**.
- **5-Fold Nested CV (14,993 mascotas, 5,595 rescatistas, 1 semilla):** AUC **0.7230** `[0.7140, 0.7313]`, PR-AUC **0.4875**, Brier **0.1766**, ECE15 **0.0088**, retención **91.7 %**; delta RescuerID-clustered vs S0 **+0.0057** (`p=0.070`), Canvas-12 **+0.0031** (`p=0.096`).
- **Latencia medida (`reports/latency_benchmark.json`, 1,000 iteraciones en Node v24.13.1, AMD Ryzen AI 9 365, Windows 11):** **0.50 ms mediana** (0.58 ms media, 1.04 ms p95) con TreeSHAP exacto; varía según navegador/dispositivo, no es una constante universal; paridad desplegada **2.22e-16** en 30 casos versionados (`reports/parity/deployed_treeshap_evidence.json`).
- **Pawpularity [R] (Hamming ≤ 6 exhaustivo todos-contra-todos, 9,912/9,912 válidas, 1,854 enlaces duplicados protegidos, 1,672 enlaces de solapamiento 2019↔2021 auditados aparte):** DINOv2 **17.59 all / 17.38 unseen** (`ρ=0.499`), 4-backbone **17.63 / 17.38 unseen** (`ρ=0.493`), Canvas-12 **20.55 / 20.54** vs baseline **20.59**.
- **Novedades v2.4 mostradas en pantalla:** plugin `<vetdana-invoice-card>` de 1 línea con paridad TreeSHAP verificada por Vitest en las 8 campañas demo; tarjeta antifraude `<canvas>` con QR DuitNow simulado + sello pHash/SHA-256; tramos mensuales con `AUTO_STOP_AT_100_PCT_INVOICE`.
- Pruebas en verde requeridas antes de grabar: Vitest 29/29 · pytest 83 + Playwright E2E **7/7** (0 skipped) · `scripts/verify_all.py` 21/21.
- `web/dist`: **30 ficheros · 1,062.4 KB total · mayor 302.6 KB**.

## Nota de regrabación (pendiente para la entrega Kaggle)

El MP4 publicado (`161.80 s` = `2:41.8`, 1080p30) corresponde al corte anterior
de diez escenas v2.3. Antes de la entrega se regraba con el guion v2.4 de nueve
escenas contra el build actual:

```bash
cd web && npm run sync-assets && npm run build
npx serve dist -l 4173 &
.venv/Scripts/python scripts/produce_demo_video.py   # re-graba las 9 escenas y extrae 6 fotogramas de verificación
```
