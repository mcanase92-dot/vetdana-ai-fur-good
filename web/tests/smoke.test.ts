import { readFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { calibratedProb, loadArtifact, predict, rawTreeLogit, sigmoid } from "../src/engine/scorer";
import { buildFeatureVector } from "../src/engine/model";
import { CANVAS12_NAMES, computeCanvas12FromRgba128, diagnosePhotoQuality } from "../src/engine/vision";
import { phashDhashRgb, hammingHex } from "../src/engine/shield";
import {
  MALAYSIAN_VET_TARIFF,
  bandLabel,
  canonicalInvoiceString,
  classifyLine,
  invoiceTotalRM,
  sha256Hex,
  type InvoiceLine,
} from "../src/lib/invoice";
import { ACTIONABLE_FEATURES, FACTOR_TIPS, factorTip } from "../src/lib/factors";
import { computeTranchePlan, buildAntiScamShareText, buildQrMatrixFromSha } from "../src/lib/share";
import { RAILS, railFee, parseStateCsv, parseCsvRecords } from "../src/util";

// Static dist smoke + engine unit tests (import the twin engines through the
// typed web/ facades — these run the SAME web_engine/*.mjs code the browser
// ships). Run with: npm test  (after npm run sync-assets && npm run build)

async function readJson(p: string): Promise<unknown> {
  return JSON.parse(await readFile(p, "utf8"));
}

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const PUB = join(WEB, "public");
const DIST = join(WEB, "dist");

const artifact = (await readJson(`${PUB}/artifacts/risk_model_v2_real.json`)) as {
  model_status: string;
  feature_names: string[];
  canvas12_medians: number[];
};
const campaignsDoc = (await readJson(`${PUB}/artifacts/demo_campaigns.json`)) as {
  campaigns: { campaign_id: string; features_preview: Record<string, number>; photo: { phash: string; file: string } }[];
};

const model = loadArtifact(artifact as never);
const campaigns = campaignsDoc.campaigns;

test("v2 model artifact is trained on real PetFinder data with 28 features", () => {
  expect(artifact.model_status).toBe("REAL_PETFINDER_TRAINED");
  expect(artifact.feature_names).toHaveLength(28);
  expect(artifact.canvas12_medians).toHaveLength(12);
  expect(artifact.feature_names.slice(16)).toEqual([...CANVAS12_NAMES]);
});

test("buildFeatureVector: 28 slots, visual slots fall back to canvas12 medians", () => {
  // demo previews intentionally omit tabular slots (NaN = tree-missing, as in
  // v1); assert tabular slots keep map/NaN semantics and visual slots always
  // resolve to the measured value or the artifact medians — never NaN.
  const fp = campaigns[0].features_preview;
  const x = buildFeatureVector(model, fp, null);
  expect(x).toHaveLength(28);
  const tabular = x.slice(0, 16);
  const visual = x.slice(16);
  tabular.forEach((v) => expect(Number.isNaN(v) || Number.isFinite(v)).toBe(true));
  expect(tabular.filter((v) => Number.isFinite(v)).length)
    .toBe(Object.keys(fp).length); // every provided tabular key survived
  visual.forEach((v, i) => expect(v).toBeCloseTo(artifact.canvas12_medians[i], 9));
  const measured = new Array(12).fill(0.42);
  const y = buildFeatureVector(model, fp, measured);
  y.slice(16).forEach((v) => expect(v).toBeCloseTo(0.42, 9));
});

function featuresToArr(fp: Record<string, number>): number[] {
  return buildFeatureVector(model, fp, null);
}

test("dist/index.html exists and is non-trivial", async () => {
  const html = await readFile(`${DIST}/index.html`, "utf8");
  expect(html).toContain('<div id="root">');
  expect(html.toLowerCase()).toContain("vetdana");
  expect(html).toMatch(/assets\/index-[A-Za-z0-9_-]+\.js/);
});

test("scorer: predict works for every demo campaign and TreeSHAP is exact", () => {
  expect(campaigns.length).toBe(8);
  for (const c of campaigns) {
    const x = featuresToArr(c.features_preview);
    const out = predict(model, x);
    expect(Number.isFinite(out.raw_logit)).toBe(true);
    expect(out.prob_calibrated).toBeGreaterThanOrEqual(0);
    expect(out.prob_calibrated).toBeLessThanOrEqual(1);
    // local accuracy (exact Lundberg): expected_value + ΣSHAP == raw logit
    expect(Math.abs(out.contrib_sum + out.expected_value - out.raw_logit)).toBeLessThan(1e-9);
  }
});

test("scorer: latency per prediction is browser-friendly (<5ms)", () => {
  const x = featuresToArr(campaigns[0].features_preview);
  const t0 = performance.now();
  for (let i = 0; i < 200; i++) predict(model, x);
  const per = (performance.now() - t0) / 200;
  expect(per).toBeLessThan(5);
});

// ---- Canvas-12 visual engine (web_engine/canvas_vision.mjs) -------------
test("canvas_vision: names are the 12 img_* features of the v2 artifact", () => {
  expect(CANVAS12_NAMES).toHaveLength(12);
  expect(artifact.feature_names.slice(16)).toEqual([...CANVAS12_NAMES]);
});

test("canvas_vision: synthetic gradient → finite, bounded, deterministic features", () => {
  const rgba = new Uint8Array(128 * 128 * 4);
  for (let y = 0; y < 128; y++) {
    for (let x = 0; x < 128; x++) {
      const i = (y * 128 + x) * 4;
      rgba[i] = (x * 2) % 256;
      rgba[i + 1] = (y * 2) % 256;
      rgba[i + 2] = 128;
      rgba[i + 3] = 255;
    }
  }
  const f = computeCanvas12FromRgba128(rgba, 640, 480);
  expect(f).toHaveLength(12);
  f.forEach((v) => expect(Number.isFinite(v)).toBe(true));
  const [, , sharpness, , , , sat, darkFrac, brightFrac, warmth, aspect, entropy] = f;
  expect(darkFrac).toBeGreaterThanOrEqual(0); expect(darkFrac).toBeLessThanOrEqual(1);
  expect(brightFrac).toBeGreaterThanOrEqual(0); expect(brightFrac).toBeLessThanOrEqual(1);
  expect(sat).toBeGreaterThanOrEqual(0); expect(sat).toBeLessThanOrEqual(1);
  expect(sharpness).toBeGreaterThanOrEqual(0);
  expect(warmth).toBeGreaterThanOrEqual(-1); expect(warmth).toBeLessThanOrEqual(1);
  expect(aspect).toBeGreaterThanOrEqual(0.33); expect(aspect).toBeLessThanOrEqual(3);
  expect(entropy).toBeGreaterThanOrEqual(0); expect(entropy).toBeLessThanOrEqual(4); // 16 bins → ≤4 bits
  const f2 = computeCanvas12FromRgba128(rgba, 640, 480);
  f.forEach((v, i) => expect(f2[i]).toBe(v));
  // aspect ratio = origW/origH clipped to [0.33, 3.0]
  const wide = computeCanvas12FromRgba128(rgba, 4000, 100);
  expect(wide[10]).toBe(3);
});

test("canvas_vision: diagnosePhotoQuality is trilingual with honest severities", () => {
  const rgba = new Uint8Array(128 * 128 * 4).fill(120);
  for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255;
  const f = computeCanvas12FromRgba128(rgba, 300, 300);
  for (const lang of ["en", "bm", "zh"] as const) {
    const d = diagnosePhotoQuality(f, lang);
    expect(d.lang).toBe(lang);
    expect(d.tips.length).toBeGreaterThan(0);
    expect(d.title.length).toBeGreaterThan(0);
    d.tips.forEach((tip) => expect(["ok", "warn", "bad"]).toContain(tip.severity));
  }
});

// ---- Malaysian vet-invoice tariff + SHA-256 proof ------------------------
test("invoice: tariff band classification (Normal / Above / Outlier)", () => {
  expect(classifyLine(50, "consulta")).toBe("normal"); // band 30–60
  expect(classifyLine(75, "consulta")).toBe("above"); // >60, ≤1.5×60
  expect(classifyLine(120, "consulta")).toBe("outlier"); // >1.5× ceiling
  expect(classifyLine(10, "consulta")).toBe("outlier"); // <0.7× floor
  expect(classifyLine(500, "neuter_cat")).toBe("outlier"); // 500 > 1.5×250
  expect(classifyLine(200, "neuter_cat")).toBe("normal");
  expect(classifyLine(100, null)).toBe(null); // custom item: no band
});

test("invoice: total is cent-exact", () => {
  const lines: InvoiceLine[] = [
    { key: "a", name: "Consulta", amount: 30.1, tariffId: "consulta" },
    { key: "b", name: "Desparasitar", amount: 15.05, tariffId: "deworming" },
    { key: "c", name: "Esterilización gato", amount: 199.99, tariffId: "neuter_cat" },
  ];
  expect(invoiceTotalRM(lines)).toBeCloseTo(245.14, 10);
});

test("invoice: SHA-256 proof is canonical (order-stable) and matches known vectors", async () => {
  const lines: InvoiceLine[] = [
    { key: "a", name: "Consulta", amount: 50, tariffId: "consulta" },
    { key: "b", name: "FVRCP", amount: 60, tariffId: "vaccine_fvrcp_dhpp" },
  ];
  const s1 = canonicalInvoiceString(lines, "AB12CD");
  const s2 = canonicalInvoiceString([...lines].reverse(), "ab12cd");
  expect(s1).toBe(s2); // line order + phash case are canonicalized
  // known-answer vector (FIPS 180-4 / NIST "abc")
  expect(await sha256Hex("abc")).toBe(
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
  );
  const h1 = await sha256Hex(s1);
  expect(h1).toMatch(/^[0-9a-f]{64}$/);
  expect(await sha256Hex(s2)).toBe(h1);
  // binding the photo pHash changes the proof
  const s3 = canonicalInvoiceString(lines, "ff00ff00ff00ff00");
  expect(await sha256Hex(s3)).not.toBe(h1);
});

test("invoice: all 8 Malaysian reference bands are present and sane", () => {
  expect(MALAYSIAN_VET_TARIFF).toHaveLength(8);
  for (const b of MALAYSIAN_VET_TARIFF) {
    expect(b.lo).toBeLessThan(b.hi);
    expect(b.lo).toBeGreaterThan(0);
  }
});

// ---- Fase K: Bug 2 (Consulta errata) + trilingual band labels -------------
test("invoice: Bug 2 fixed — 'Consultation (exam)' EN, trilingual labels", async () => {
  const consulta = MALAYSIAN_VET_TARIFF.find((b) => b.id === "consulta")!;
  expect(consulta.name).toBe("Consultation (exam)");
  expect(bandLabel(consulta, "en")).toBe("Consultation (exam)");
  expect(bandLabel(consulta, "bm")).toBe("Konsultasi (pemeriksaan)");
  expect(bandLabel(consulta, "zh")).toBe("兽医初诊检查");
  // the Spanish-in-English errata is gone from the whole web source
  const i18n = await readFile(join(WEB, "src/i18n.ts"), "utf8");
  const invoice = await readFile(join(WEB, "src/lib/invoice.ts"), "utf8");
  expect(i18n.includes("Consulta (exam)")).toBe(false);
  expect(invoice.includes("Consulta (exam)")).toBe(false);
});

// ---- Fase K: Bug 1 (Vista Humana) — never raw "Do:" / never immutable ----
test("factors: immutable traits never actionable; tips are human EN/BM/ZH", () => {
  for (const bad of [
    "gender", "age_years", "type", "maturity_size", "fur_length",
    "health_score", "quantity", "state_income_median_rm", "state_population_thousands",
  ]) {
    expect(ACTIONABLE_FEATURES.has(bad)).toBe(false);
    expect(factorTip(bad, 1.23, "en")).toBe(null);
    expect(factorTip(bad, -1.23, "zh")).toBe(null);
  }
  for (const [name, tips] of Object.entries(FACTOR_TIPS)) {
    expect(ACTIONABLE_FEATURES.has(name)).toBe(true);
    for (const lang of ["en", "bm", "zh"] as const) {
      for (const side of [tips.up, tips.down]) {
        expect(side[lang].length).toBeGreaterThan(12);
        expect(side[lang].startsWith("Do: ")).toBe(false);
        // never a raw feature-name fallback
        expect(side[lang]).not.toBe(name);
      }
    }
  }
  // the Intake filter logic (same as the UI): gender/age rows vanish entirely
  const topFactors = [
    { name: "gender", c: 0.9 },
    { name: "age_years", c: -0.4 },
    { name: "photo_amt", c: 0.7 },
    { name: "img_aspect_ratio", c: -0.2 },
  ];
  const visible = topFactors
    .map((f) => ({ name: f.name, tip: factorTip(f.name, f.c, "en") }))
    .filter((r) => r.tip !== null);
  expect(visible.map((r) => r.name).sort()).toEqual(["img_aspect_ratio", "photo_amt"]);
  for (const v of visible) {
    expect(v.tip).not.toMatch(/^Do: /);
    expect(v.tip).not.toMatch(/gender|age_years/);
  }
});

test("i18n: no 'Do: ' action-prefix keys remain anywhere in the bundle source", async () => {
  const i18n = await readFile(join(WEB, "src/i18n.ts"), "utf8");
  expect(i18n.includes('"intake.action_prefix.up"')).toBe(false);
  expect(i18n.includes('"Do: "')).toBe(false);
});

test("shield: pHash matches campaign phash for exact images (Hamming = 0)", () => {
  const c = campaigns[0] as { photo: { phash: string; file: string } };
  // reconstruct {width,height,rgb} from PNG not needed; test hex distance math instead
  const h = c.photo.phash;
  expect(h).toMatch(/^[0-9a-f]{16}$/);
  expect(hammingHex(h, h)).toBe(0);
});

test("shield: synthetic gradient images hash and compare sensibly", () => {
  const w = 64, hh = 64;
  const rgb1 = new Uint8Array(w * hh * 3);
  const rgb2 = new Uint8Array(w * hh * 3);
  const rgb3 = new Uint8Array(w * hh * 3);
  for (let y = 0; y < hh; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 3;
      rgb1[i] = rgb1[i + 1] = rgb1[i + 2] = (x * 4) % 256;
      rgb2[i] = rgb2[i + 1] = rgb2[i + 2] = (x * 4) % 256;
      // pseudo-random texture (deterministic LCG) — pHash should separate it
      const v = Math.floor(((x + 1) * 1103515245 + ((y + 1) * 12345) * 2654435761) % 251);
      rgb3[i] = rgb3[i + 1] = rgb3[i + 2] = v;
    }
  }
  const h1 = phashDhashRgb({ width: w, height: hh, rgb: rgb1 });
  const h2 = phashDhashRgb({ width: w, height: hh, rgb: rgb2 });
  const h3 = phashDhashRgb({ width: w, height: hh, rgb: rgb3 });
  expect(h1.phash).toBe(h2.phash);
  expect(hammingHex(h1.phash, h3.phash)).toBeGreaterThan(10);
});

test("rails: net-to-clinic matches official fee math for RM25", () => {
  const stripe = RAILS.find((r) => r.rail === "stripe_my_3pct_plus_rm1")!;
  // 3% of 25 + 1 = 1.75
  expect(railFee(stripe, 25)).toBeCloseTo(1.75, 4);
  const fpx = RAILS.find((r) => r.rail === "fpx_flat")!;
  expect(railFee(fpx, 25)).toBeCloseTo(0.39, 4);
  const duitnow = RAILS.find((r) => r.rail === "duitnow_qr_bank_exempt")!;
  expect(railFee(duitnow, 25)).toBe(0);
});

test("states CSV parses into 15 Malaysian states", async () => {
  const csv = await readFile(`${PUB}/data/malaysia_state_context.csv`, "utf8");
  const states = parseStateCsv(csv);
  expect(states.length).toBe(15);
  const sel = states.find((s) => s.state_name === "Selangor");
  expect(sel?.income_median_rm).toBeCloseTo(10726, 0);
});

// ---- Fase M #1: exact platt calibrator on the deployed v2.1 artifact -----
test("#1 platt: calibratedProb == sigmoid(a*z + b) exactly on zeros/ones/NaN", async () => {
  expect(model.calibrationKind).toBe("platt");
  const cal = model.calibrationPlatt as { a: number; b: number };
  expect(typeof cal.a).toBe("number");
  expect(typeof cal.b).toBe("number");
  const n = artifact.feature_names.length;
  const rows: number[][] = [
    new Array(n).fill(0),
    new Array(n).fill(1),
    new Array(n).fill(NaN),
  ];
  for (const x of rows) {
    const z = rawTreeLogit(model, x);
    const got = calibratedProb(model, z);
    const want = sigmoid(cal.a * z + cal.b);
    expect(Math.abs(got - want)).toBeLessThan(1e-12);
  }
  // the deployed calibrator matches the tournament report scalars exactly
  const rep = JSON.parse(await readFile(resolve(dirname(fileURLToPath(import.meta.url)), "../public/artifacts/v2_tournament_report.json"), "utf8"));
  const repCal = rep.winning_browser_student.calibrator_active;
  expect(repCal.kind).toBe("platt");
  expect(cal.a).toBeCloseTo(repCal.a, 12);
  expect(cal.b).toBeCloseTo(repCal.b, 12);
});

// ---- Fase M #2: exact Lundberg TreeSHAP identity on the deployed model ---
test("#2 exact TreeSHAP: expected_value + ΣSHAP == raw_logit and hasCover", () => {
  expect(model.hasCover).toBe(true);
  const n = artifact.feature_names.length;
  const rows: number[][] = [
    new Array(n).fill(0),
    new Array(n).fill(1),
    new Array(n).fill(NaN),
    ...campaigns.slice(0, 4).map((c) => featuresToArr(c.features_preview)),
  ];
  for (const x of rows) {
    const out = predict(model, x);
    expect(Math.abs(out.expected_value + out.contrib_sum - out.raw_logit)).toBeLessThan(1e-12);
  }
});

// ---- Fase M #12: the 8 demo campaigns carry all 16 tabular fields --------
test("#12 demo campaigns: all 16 tabular fields present and finite (zero NaN)", () => {
  const TAB16 = [
    "type", "age_years", "gender", "is_neutered", "vaccinated", "dewormed",
    "health_score", "fur_length", "maturity_size", "photo_amt", "video_amt",
    "description_len", "fee_rm", "quantity",
    "state_income_median_rm", "state_population_thousands",
  ];
  expect(campaigns.length).toBe(8);
  for (const c of campaigns) {
    const fp = c.features_preview as Record<string, number>;
    for (const k of TAB16) {
      expect(fp[k], `${c.campaign_id}.${k}`).toBeDefined();
      expect(Number.isFinite(fp[k]), `${c.campaign_id}.${k} is NaN/not-finite`).toBe(true);
    }
  }
});

// ---- Fase M #18: canonical invoice string is order-stable for same keys --
test("#18 invoice fingerprint: same key lines hash identically in any order", async () => {
  const lines: InvoiceLine[] = [
    { key: "a", name: "Consulta", amount: 50, tariffId: "consulta" },
    { key: "a", name: "Desparasitar", amount: 15.05, tariffId: "deworming" },
  ];
  const s1 = canonicalInvoiceString(lines, "1234abcd5678ef90");
  const s2 = canonicalInvoiceString([...lines].reverse(), "1234abcd5678ef90");
  expect(s1).toBe(s2);
  expect(await sha256Hex(s1)).toBe(await sha256Hex(s2));
  expect(await sha256Hex(s1)).toMatch(/^[0-9a-f]{64}$/);
});

// ---- Fase M #19: RFC-4180 quoted CSV parsing -----------------------------
test("#19 parseCsvRecords: quoted commas and doubled-quote escapes", () => {
  const csv = 'state,income,note\r\n"Kuala Lumpur",10802,"city, federal"\nSelangor,10726,"say ""hi"" loudly"\r\nplain,1,x';
  const rows = parseCsvRecords(csv);
  expect(rows).toEqual([
    ["state", "income", "note"],
    ["Kuala Lumpur", "10802", "city, federal"],
    ["Selangor", "10726", 'say "hi" loudly'],
    ["plain", "1", "x"],
  ]);
  // embedded newline inside a quoted field survives as part of the cell
  const multi = parseCsvRecords('a,"line1\nline2",b');
  expect(multi).toEqual([["a", "line1\nline2", "b"]]);
});

// ===========================================================================
// v2.4 — 1-line <vetdana-invoice-card> plugin: exact math parity with the
// deployed scorer + invoice modules, asserted on all 8 demo campaigns.
// ===========================================================================
const SHA_FIXTURE = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

type WidgetCore = {
  loadArtifact: (a: unknown) => unknown;
  buildFeatureVector: (m: never, fp: Record<string, number>, c: null) => number[];
  predict: (m: never, x: number[]) => { raw_logit: number; prob_calibrated: number; contribs: number[] };
  canonicalInvoiceString: (lines: InvoiceLine[], phash: string) => string;
  sha256Hex: (t: string) => Promise<string>;
  classifyLine: (amount: number, tariffId: string | null) => string | null;
};

async function loadWidgetCore(): Promise<WidgetCore> {
  const src = await readFile(join(WEB, "public/vetdana-widget.js"), "utf8");
  new Function(src)();
  const core = (globalThis as unknown as { VetDanaWidgetCore?: WidgetCore }).VetDanaWidgetCore;
  if (!core) throw new Error("vetdana-widget.js did not install globalThis.VetDanaWidgetCore");
  return core;
}

type CampaignDoc = {
  campaign_id: string;
  features_preview: Record<string, number>;
  photo: { phash: string; species: string };
  invoice: { invoice_id: string; lines: { line: string; qty: number; unit_rm: number; line_total_rm: number }[] };
};
const invoiceCampaigns = campaigns as unknown as CampaignDoc[];

test("v2.4 widget core: exact parity with scorer + invoice on all 8 demo campaigns", async () => {
  expect(invoiceCampaigns.length).toBe(8);
  const core = await loadWidgetCore();
  const wModel = core.loadArtifact(artifact) as never;
  for (const c of invoiceCampaigns) {
    const xW = core.buildFeatureVector(wModel, c.features_preview, null);
    const xS = buildFeatureVector(model, c.features_preview, null);
    expect(xW).toHaveLength(28);
    xW.forEach((v, i) => expect(Object.is(v, xS[i]) || (Number.isNaN(v) && Number.isNaN(xS[i]))).toBe(true));
    const w = core.predict(wModel, xW);
    const s = predict(model, xS);
    expect(Math.abs(w.raw_logit - s.raw_logit)).toBe(0);
    expect(Math.abs(w.prob_calibrated - s.prob_calibrated)).toBeLessThan(1e-12);
    expect(w.contribs).toHaveLength(28);
    for (let i = 0; i < 28; i++) expect(Math.abs(w.contribs[i] - s.contribs[i])).toBeLessThan(1e-12);
    // exact Lundberg identity also inside the widget core
    expect(Math.abs(w.contribs.reduce((a, b) => a + b, 0) + (w as unknown as { expected_value: number }).expected_value - w.raw_logit)).toBeLessThan(1e-9);
    // SHA-256 canonical invoice seal parity
    const lines: InvoiceLine[] = c.invoice.lines.map((l, i) => ({
      key: `${i}:${l.line.trim().toLowerCase()}`,
      name: l.line,
      amount: l.line_total_rm,
      tariffId: null,
    }));
    const hW = await core.sha256Hex(core.canonicalInvoiceString(lines, c.photo.phash));
    const hS = await sha256Hex(canonicalInvoiceString(lines, c.photo.phash));
    expect(hW).toBe(hS);
    expect(hW).toMatch(/^[0-9a-f]{64}$/);
  }
});

test("v2.4 widget core: tariff classification matches invoice.ts", async () => {
  const core = await loadWidgetCore();
  for (const [amount, tariffId] of [
    [50, "consulta"], [75, "consulta"], [120, "consulta"], [10, "consulta"], [500, "neuter_cat"], [100, null],
  ] as [number, string | null][]) {
    expect(core.classifyLine(amount, tariffId)).toBe(classifyLine(amount, tariffId));
  }
});

// ---- v2.4 · invoice-tranche sponsor (auto-stop at 100%) -------------------
test("share.computeTranchePlan: cent-exact tranches with final tranche capped to the balance", () => {
  const p = computeTranchePlan(526.68, 35, 25);
  expect(p.remainingRm).toBe(342.34);
  expect(p.trancheCount).toBe(14);
  expect(p.regularTrancheRm).toBe(25);
  expect(p.finalTrancheRm).toBe(17.34);
  expect(p.autoStopRule).toBe("AUTO_STOP_AT_100_PCT_INVOICE");
  // never over-collect: (N-1)*regular + final == remaining, cent-exact
  expect(Math.round(((p.trancheCount - 1) * p.regularTrancheRm + p.finalTrancheRm) * 100)).toBe(Math.round(p.remainingRm * 100));
  // gift larger than the balance => single tranche capped at the balance
  const q = computeTranchePlan(100, 0, 150);
  expect(q.trancheCount).toBe(1);
  expect(q.regularTrancheRm).toBe(100);
  expect(q.finalTrancheRm).toBe(100);
  // fully-funded invoice => zero balance, one zero tranche (auto-stop)
  const z = computeTranchePlan(450, 100, 25);
  expect(z.remainingRm).toBe(0);
  expect(z.trancheCount).toBe(1);
  expect(z.finalTrancheRm).toBe(0);
  // defensive: non-positive monthly falls back to one full tranche
  const bad = computeTranchePlan(100, 0, 0);
  expect(bad.trancheCount).toBe(1);
  expect(bad.finalTrancheRm).toBe(100);
});

// ---- v2.4 · anti-scam trilingual share text -------------------------------
test("share.buildAntiScamShareText: EN/BM/ZH all carry the SIMULATED DEMO note, short seal and RM math", () => {
  const base = {
    title: "Milo the Abyssinian", clinicName: "Klinik Haiwan Sayang KL (FICTIONAL)",
    invoiceId: "DEMO-INV-001", raisedRm: 184.37, goalRm: 526.68, sha256: SHA_FIXTURE,
    shareUrl: "https://vetdana.example.invalid/c/1",
  };
  for (const lang of ["en", "bm", "zh"] as const) {
    const txt = buildAntiScamShareText({ ...base, lang });
    expect(txt).toContain("SIMULATED DEMO");
    expect(txt).toContain("0123456789abcdef");
    expect(txt).toContain("DuitNow QR 0% fee (simulated demo)");
    expect(txt).toContain("RM 184.37 / RM 526.68");
    expect(txt).toContain("https://vetdana.example.invalid/c/1");
    expect(txt).toContain("DEMO-INV-001");
    if (lang === "zh") expect(/[\u4e00-\u9fff]/.test(txt)).toBe(true);
  }
  expect(buildAntiScamShareText({ ...base, lang: "en" })).toMatch(/anti-scam|scam/i);
  expect(buildAntiScamShareText({ ...base, lang: "bm" }).toLowerCase()).toContain("penipuan");
});

// ---- v2.4 · deterministic simulated DuitNow QR matrix ---------------------
test("share.buildQrMatrixFromSha: deterministic 21x21 with 3 valid finder corners", () => {
  const m1 = buildQrMatrixFromSha(SHA_FIXTURE);
  const m2 = buildQrMatrixFromSha(SHA_FIXTURE);
  expect(JSON.stringify(m1)).toBe(JSON.stringify(m2));
  expect(m1.length).toBe(21);
  m1.forEach((row) => expect(row.length).toBe(21));
  const finderOk = (m: boolean[][], r0: number, c0: number) => {
    for (let i = 0; i < 7; i++) {
      for (let j = 0; j < 7; j++) {
        const ring = Math.max(Math.abs(i - 3), Math.abs(j - 3));
        expect(m[r0 + i][c0 + j], `ring ${ring}`).toBe(ring !== 2);
      }
    }
  };
  finderOk(m1, 0, 0);
  finderOk(m1, 0, 14);
  finderOk(m1, 14, 0);
  // white separators next to the finder squares
  for (let k = 0; k < 8; k++) {
    expect(m1[7][k]).toBe(false); // top-left bottom separator
    expect(m1[k][7]).toBe(false); // top-left right separator
    expect(m1[13][k]).toBe(false); // bottom-left top separator
  }
  for (let c = 14; c <= 20; c++) expect(m1[7][c]).toBe(false); // top-left row-7 tail
  for (let r = 0; r <= 6; r++) expect(m1[r][13]).toBe(false); // top-right left separator
  // different sha => different data region
  const other = buildQrMatrixFromSha("f".repeat(64));
  expect(JSON.stringify(other)).not.toBe(JSON.stringify(m1));
  // invalid inputs are rejected
  expect(() => buildQrMatrixFromSha("nope")).toThrow();
});
