// VetDana v2 — Pure-JS HTML5 <canvas> photo-quality vision (0 KB neural net).
//
// BIT-PARITY twin of `compute_canvas12_from_pil` in
// vetdana/scripts/extract_v2_super_features.py [R]. The 12 features feed the
// 12 visual slots of web_engine/artifacts/risk_model_v2_real.json
// (S5_Distilled_28f_Canvas_260t, OOF AUC 0.7406 on 14,993 real PetFinder
// pets; Canvas-12 ablation vs tabular-16: +0.0044 AUC, p=0.008,
// RescuerID-clustered bootstrap [R]).
//
// Zero dependencies, zero network, works in any browser and in Node >= 20.
// Float64 accumulation in JS vs float32 in the NumPy reference is far inside
// the 1e-4 parity tolerance asserted by tests/test_canvas12_parity.py.

export const CANVAS12_NAMES = Object.freeze([
  "img_brightness",
  "img_contrast",
  "img_sharpness",
  "img_edge_density",
  "img_center_focus",
  "img_center_luma_diff",
  "img_saturation",
  "img_dark_frac",
  "img_bright_frac",
  "img_warmth",
  "img_aspect_ratio",
  "img_color_entropy",
]);

// Dataset medians [R] (artifact.canvas12_medians, 14,993 PetFinder MY photos)
// used only as neutral reference points for diagnosePhotoQuality wording —
// never as a "cuteness" score.
export const CANVAS12_MEDIAN_PF_MY = Object.freeze({
  img_brightness: 0.471739,
  img_contrast: 0.218171,
  img_sharpness: 2.345105,
  img_edge_density: 0.029279,
  img_center_focus: 1.119515,
  img_center_luma_diff: -0.027013,
  img_saturation: 0.220778,
  img_dark_frac: 0.081268,
  img_bright_frac: 0.014465,
  img_warmth: 0.055447,
  img_aspect_ratio: 1.0,
  img_color_entropy: 3.52544,
});

const S = 128; // spec size: features are defined on a 128x128 RGB canvas

/**
 * Compute the exact 12 Canvas visual features from a pre-resized RGBA pixel
 * buffer of size 128*128*4 (row-major, R,G,B,A per pixel).
 *
 * @param {Uint8Array|Uint8ClampedArray} rgba128  buffer of length 128*128*4
 * @param {number} origW original (pre-resize) image width  — for aspect ratio
 * @param {number} origH original (pre-resize) image height — for aspect ratio
 * @returns {number[]} 12 features in CANVAS12_NAMES order (float64)
 */
export function computeCanvas12FromRgba128(rgba128, origW, origH) {
  const need = S * S * 4;
  if (!rgba128 || rgba128.length < need) {
    throw new Error(
      `computeCanvas12FromRgba128: expected ${need} bytes (128x128 RGBA), got ${rgba128 ? rgba128.length : 0}`
    );
  }
  // Aspect from ORIGINAL size (matches reference; clipped to [0.33, 3.0]).
  const aspect = Math.min(Math.max(origW / Math.max(origH, 1), 0.33), 3.0);

  const N = S * S;
  const r = new Float64Array(N);
  const g = new Float64Array(N);
  const b = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    r[i] = rgba128[i * 4];
    g[i] = rgba128[i * 4 + 1];
    b[i] = rgba128[i * 4 + 2];
  }

  // BT.601 luma in [0,1]
  const luma = new Float64Array(N);
  let lumaSum = 0;
  for (let i = 0; i < N; i++) {
    const v = (0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i]) / 255.0;
    luma[i] = v;
    lumaSum += v;
  }
  const brightness = lumaSum / N;

  let contrastSS = 0;
  for (let i = 0; i < N; i++) {
    const d = luma[i] - brightness;
    contrastSS += d * d;
  }
  const contrast = Math.sqrt(contrastSS / N);

  const at = (y, x) => luma[y * S + x];

  // 3x3 discrete Laplacian on the interior (126x126):
  // 4*center - up - down - left - right
  const LW = S - 2;
  const LN = LW * LW;
  const lap = new Float64Array(LN);
  let k = 0;
  for (let y = 0; y < LW; y++) {
    for (let x = 0; x < LW; x++, k++) {
      const yy = y + 1, xx = x + 1;
      lap[k] =
        4.0 * at(yy, xx) - at(yy - 1, xx) - at(yy + 1, xx) - at(yy, xx - 1) - at(yy, xx + 1);
    }
  }
  let lapMean = 0;
  for (let i = 0; i < LN; i++) lapMean += lap[i];
  lapMean /= LN;
  let lapSS = 0;
  for (let i = 0; i < LN; i++) {
    const d = lap[i] - lapMean;
    lapSS += d * d;
  }
  const lapVar = lapSS / LN;
  const sharpness = Math.log1p(1000.0 * Math.max(lapVar, 0.0));

  // Gradient magnitude (|dx| + |dy|), mean over both axis pairs.
  let dxSum = 0;
  for (let y = 0; y < S; y++) {
    const row = y * S;
    for (let x = 0; x < S - 1; x++) dxSum += Math.abs(luma[row + x + 1] - luma[row + x]);
  }
  const dxMean = dxSum / (S * (S - 1));
  let dySum = 0;
  for (let y = 0; y < S - 1; y++) {
    const row = y * S;
    const rowNext = (y + 1) * S;
    for (let x = 0; x < S; x++) dySum += Math.abs(luma[rowNext + x] - luma[row + x]);
  }
  const dyMean = dySum / ((S - 1) * S);
  const edgeDensity = 0.5 * (dxMean + dyMean);

  // Center 50% of the Laplacian (rows/cols 31..95 of the 126x126 interior)
  // vs the outer border.
  let cN = 0;
  const cMask = new Uint8Array(LN);
  for (let y = 0; y < LW; y++) {
    for (let x = 0; x < LW; x++) {
      if (y >= 31 && y < 95 && x >= 31 && x < 95) {
        cMask[y * LW + x] = 1;
        cN++;
      }
    }
  }
  const oN = LN - cN;
  let cSum = 0;
  for (let i = 0; i < LN; i++) if (cMask[i]) cSum += lap[i];
  const cMean = cSum / cN;
  const oSum = lapMean * LN - cSum;
  const oMean = oSum / oN;
  let cVarSS = 0;
  let oVarSS = 0;
  for (let i = 0; i < LN; i++) {
    if (cMask[i]) {
      const d = lap[i] - cMean;
      cVarSS += d * d;
    } else {
      const d = lap[i] - oMean;
      oVarSS += d * d;
    }
  }
  const cVar = cVarSS / cN;
  const oVar = oVarSS / oN;
  const centerFocus = Math.min(Math.max(cVar / (oVar + 1e-6), 0.0), 10.0);

  // Center luma (32..96 of 128) vs outer luma.
  let inN = 0;
  const lMask = new Uint8Array(N);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      if (y >= 32 && y < 96 && x >= 32 && x < 96) {
        lMask[y * S + x] = 1;
        inN++;
      }
    }
  }
  let inSum = 0;
  for (let i = 0; i < N; i++) if (lMask[i]) inSum += luma[i];
  const cLuma = inSum / inN;
  const oLuma = (lumaSum - inSum) / (N - inN);
  const centerLumaDiff = cLuma - oLuma;

  // HSV saturation proxy: (max-min)/max for max > 1e-3, else 0.
  let satSum = 0;
  let darkN = 0;
  let brightN = 0;
  let warmSum = 0;
  const bins = new Float64Array(16);
  for (let i = 0; i < N; i++) {
    const ri = r[i], gi = g[i], bi = b[i];
    const cmax = Math.max(Math.max(ri, gi), bi);
    const cmin = Math.min(Math.min(ri, gi), bi);
    if (cmax > 1e-3) satSum += (cmax - cmin) / Math.max(cmax, 1e-3);
    const l = luma[i];
    if (l < 0.15) darkN++;
    if (l > 0.9) brightN++;
    warmSum += (ri - bi) / 255.0;
    let bin = Math.trunc(l * 16.0);
    if (bin < 0) bin = 0;
    else if (bin > 15) bin = 15;
    bins[bin] += 1;
  }
  const saturation = satSum / N;
  const darkFrac = darkN / N;
  const brightFrac = brightN / N;
  const warmth = warmSum / N;

  // Shannon entropy of the 16-bin luma histogram, in bits.
  let entropy = 0;
  for (let i = 0; i < 16; i++) {
    if (bins[i] > 0) {
      const p = bins[i] / N;
      entropy -= p * Math.log2(p);
    }
  }

  return [
    brightness,
    contrast,
    sharpness,
    edgeDensity,
    centerFocus,
    centerLumaDiff,
    saturation,
    darkFrac,
    brightFrac,
    warmth,
    aspect,
    entropy,
  ];
}

/**
 * Browser helper: draw any HTMLImageElement (or canvas/video frame) onto a
 * 128x128 <canvas> and compute the 12 features. Uses the browser's native
 * bilinear resampling — honest parity (to 1e-4) is asserted against the
 * Python reference through the raw-buffer path (computeCanvas12FromRgba128),
 * since browser and PIL resampling kernels differ slightly for the final
 * drawImage step.
 */
export function extractCanvas12FromImageElement(imgEl) {
  if (typeof document === "undefined") {
    throw new Error("extractCanvas12FromImageElement requires a browser document");
  }
  const w = imgEl.naturalWidth || imgEl.width;
  const h = imgEl.naturalHeight || imgEl.height;
  if (!w || !h) throw new Error("extractCanvas12FromImageElement: image has no size");
  const c = document.createElement("canvas");
  c.width = S;
  c.height = S;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(imgEl, 0, 0, w, h, 0, 0, S, S);
  const rgba = ctx.getImageData(0, 0, S, S).data;
  return computeCanvas12FromRgba128(rgba, w, h);
}

// ---------------------------------------------------------------------------
// Honest photo-quality diagnosis (EN / BM / ZH). No fake "cuteness" scores —
// only lighting / sharpness / contrast / framing guidance referenced to the
// real PetFinder MY dataset medians.
// ---------------------------------------------------------------------------

const DIAG_COPY = {
  en: {
    title: "Live photo quality diagnostics",
    note:
      "Photo-quality features add a small but real +0.0044 AUC (p=0.008, RescuerID-clustered) to long-stay risk prediction on 14,993 real pets [R]. Predicting photo “appeal” (Pawpularity) needs GPU vision transformers (RMSE 17.24 vs 20.53 for these 12 features [R]) — this panel gives quality tips, never a cuteness score.",
    ok: "Everything looks good.",
    topics: {
      light: {
        dark: "Photo is dark — shoot near a window or in soft daylight; the subject should be clearly visible.",
        blown: "Overexposed — bright areas lose detail; lower exposure or move the subject away from direct light.",
        dim: "Lighting is dim — open a window or add a lamp; faces and eyes should be clearly visible.",
        good: "Lighting looks balanced.",
      },
      sharp: {
        soft: "Photo is soft or blurry — steady your hand or lean on something; sharp photos of the face sell adoptions.",
        good: "Sharpness is fine.",
      },
      contrastFlat: {
        flat: "Very low contrast — the photo looks washed out; try plain backgrounds and directional light.",
        high: "Very high contrast — deep shadows and burnt highlights; softer light helps show the coat.",
      },
      framing: {
        subject:
          "The subject doesn't stand out in the center — frame so the animal's face is in the middle and takes up more space.",
        good: "Framing keeps the subject as the focus.",
      },
      shadow: {
        dark: "A lot of the photo is near-black — night photos without flash; daytime indoor shots work better.",
        good: "Shadow levels look normal.",
      },
    },
  },
  bm: {
    title: "Diagnostik kualiti foto langsung",
    note:
      "Ciri kualiti foto menambah +0.0044 AUC kecil tetapi nyata (p=0.008, berklastar RescuerID) pada ramalan risiko jangka panjang bagi 14,993 haiwan sebenar [R]. Meramal “daya tarikan” foto (Pawpularity) memerlukan transformer visual GPU (RMSE 17.24 vs 20.53 untuk 12 ciri ini [R]) — panel ini memberi tips kualiti, bukan skor comel.",
    ok: "Semua kelihatan baik.",
    topics: {
      light: {
        dark: "Foto gelap — gambar di dekat jendela atau cahaya siang lembut; subjek harus kelihatan jelas.",
        blown: "Terdedah lebih (overexposed) — kawasan terang hilang butiran; kurangkan pendedahan atau jauhkan subjek daripada cahaya terus.",
        dim: "Pencahayaan suram — buka jendela atau tambah lampu; muka dan mata harus jelas.",
        good: "Pencahayaan nampak seimbang.",
      },
      sharp: {
        soft: "Foto kabur atau kurang tajam — tahan kamera atau bersandar; foto tajam pada wajah membantu adopsi.",
        good: "Ketajaman baik.",
      },
      contrastFlat: {
        flat: "Kontras sangat rendah — foto nampak pudar; cuba latar belakang polos dan cahaya berarah.",
        high: "Kontras sangat tinggi — bayang gelap dan tinggi; cahaya lembut lebih baik untuk bulu.",
      },
      framing: {
        subject:
          "Subjek tidak menyerlah di tengah — bingkaikan supaya wajah haiwan di tengah dan memenuhi ruang.",
        good: "Bingkai mengekalkan subjek sebagai tumpuan.",
      },
      shadow: {
        dark: "Banyak bahagian foto hampir hitam — foto malam tanpa flash; gambar dalam rumah waktu siang lebih baik.",
        good: "Tahap bayang normal.",
      },
    },
  },
  zh: {
    title: "实时照片质量诊断",
    note:
      "在 14,993 条真实宠物数据 [R] 上，照片质量特征为长期滞留风险预测带来小幅但真实的 +0.0044 AUC（p=0.008，按 RescuerID 聚类）。预测照片“吸引力”（Pawpularity）需要 GPU 视觉 Transformer（RMSE 17.24 对比这 12 个特征的 20.53 [R]）——本面板只提供质量建议，绝不提供可爱评分。",
    ok: "一切看起来都不错。",
    topics: {
      light: {
        dark: "照片太暗 — 请在窗边或柔和日光下拍摄；主体应清晰可见。",
        blown: "曝光过度 — 高光区域失去细节；请降低曝光或让主体远离直射光。",
        dim: "光线偏暗 — 请开窗或加灯；面部和眼睛应清晰可见。",
        good: "曝光看起来均衡。",
      },
      sharp: {
        soft: "照片发虚或模糊 — 请稳定手部或依靠支撑物；清晰的面部照片有助于领养。",
        good: "清晰度良好。",
      },
      contrastFlat: {
        flat: "对比度极低 — 照片发灰；请尝试纯色背景和定向光。",
        high: "对比度极高 — 暗部死黑且高光溢出；柔和光线更能展现毛发。",
      },
      framing: {
        subject: "主体在画面中央不突出 — 请让动物脸部居中并占据更多画面。",
        good: "构图保持主体为焦点。",
      },
      shadow: {
        dark: "照片大面积接近纯黑 — 夜间无闪光灯效果差；白天室内拍摄更佳。",
        good: "阴影水平正常。",
      },
    },
  },
};

/**
 * Honest photo-quality advice. Compares the 12 features against neutral
 * PetFinder MY medians; severity = ok|warn|bad. NEVER a "cuteness" score.
 *
 * @param {number[]} features 12 features from computeCanvas12FromRgba128
 * @param {string} lang "en" | "bm" | "zh" (falls back to "en")
 * @param {Record<string, number>} medians optional reference medians
 * @returns {{lang: string, ok: boolean, okText: string, title: string, note: string, tips: {topic: string, severity: string, text: string}[]}}
 */
export function diagnosePhotoQuality(features, lang = "en", medians = CANVAS12_MEDIAN_PF_MY) {
  const L = DIAG_COPY[lang] ? lang : "en";
  const copy = DIAG_COPY[L];
  const [f0, f1, f2, , f4, , , f7, f8] = features;
  const m = Object.assign({}, CANVAS12_MEDIAN_PF_MY, medians || {});
  const tips = [];
  const push = (topic, severity, text) => tips.push({ topic, severity, text });

  if (f0 < m.img_brightness * 0.6) push("light", "bad", copy.topics.light.dark);
  else if (f0 > m.img_brightness * 1.8 || f8 > 0.25) push("light", "bad", copy.topics.light.blown);
  else if (f0 < m.img_brightness * 0.8) push("light", "warn", copy.topics.light.dim);
  else push("light", "ok", copy.topics.light.good);

  if (f2 < m.img_sharpness * 0.6) push("sharp", "warn", copy.topics.sharp.soft);
  else push("sharp", "ok", copy.topics.sharp.good);

  const contrastRatio = f1 / m.img_contrast;
  if (contrastRatio < 0.5) push("contrastFlat", "warn", copy.topics.contrastFlat.flat);
  else if (contrastRatio > 2.2) push("contrastFlat", "warn", copy.topics.contrastFlat.high);

  if (f4 < Math.min(m.img_center_focus, 1.0) * 0.6) push("framing", "warn", copy.topics.framing.subject);
  else push("framing", "ok", copy.topics.framing.good);

  if (f7 > 0.3) push("shadow", "warn", copy.topics.shadow.dark);
  else push("shadow", "ok", copy.topics.shadow.good);

  const anyBad = tips.some((t) => t.severity !== "ok");
  return { lang: L, ok: anyBad ? false : true, okText: copy.ok, tips, note: copy.note, title: copy.title };
}
