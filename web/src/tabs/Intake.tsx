import { useEffect, useMemo, useRef, useState } from "react";
import type { Campaign, StateContext, Lang } from "../types";
import type { TFunc } from "../i18n";
import { FEATURE_LABEL_KEYS } from "../i18n";
import { factorTip } from "../lib/factors";
import { getModel } from "../App";
import { buildFeatureVector } from "../engine/model";
import { predict } from "../engine/scorer";
import { diagnosePhotoQuality, extractCanvas12FromImageElement } from "../engine/vision";
import type { PredictOut, VetModel } from "../engine_types";
import { TechChart } from "../components/TechChart";
import InvoiceVerifier from "../components/InvoiceVerifier";
import {
  hammingHex,
  phashDhashRgb,
  imageDataToRgb,
} from "../engine/shield";

const OXFORD_ALL = [
  "Abyssinian_24.webp", "Bengal_5.webp", "Persian_52.webp", "Siamese_51.webp",
  "Egyptian_Mau_4.webp", "Ragdoll_106.webp", "beagle_109.webp", "shiba_inu_140.webp",
  "Birman_14.webp", "Bombay_140.webp", "British_Shorthair_200.webp", "pug_20.webp",
  "Russian_Blue_140.webp", "saint_bernard_42.webp", "Sphynx_31.webp", "yorkshire_terrier_10.webp",
];

interface Props {
  t: TFunc;
  lang: Lang;
  campaigns: Campaign[];
  states: StateContext[];
  onLaunch: (
    features: Record<string, number>,
    prob: number,
    photoFile: string,
    species: "cat" | "dog",
    breed: string,
    state: string
  ) => void;
}

interface ShieldResult {
  phash: string;
  minDist: number;
  matchId?: string;
  matchName?: string;
  matchPhoto?: string;
  yourDataUrl: string;
  elapsedMs: number;
}

export default function IntakeTab({ t, lang, campaigns, states, onLaunch }: Props) {
  const [model, setModel] = useState<VetModel | null>(null);
  const [imgSrc, setImgSrc] = useState<string | null>(null);
  const [imgMeta, setImgMeta] = useState<{ file: string; species: "cat" | "dog"; breed: string } | null>(null);
  const [shield, setShield] = useState<ShieldResult | null>(null);
  const [out, setOut] = useState<PredictOut | null>(null);
  const [busy, setBusy] = useState(false);
  const setBusySafe = setBusy; void setBusySafe;
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [launched, setLaunched] = useState(false);
  const [canvas12, setCanvas12] = useState<number[] | null>(null);
  const canvas12Ref = useRef<number[] | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    getModel().then(setModel).catch(() => setModel(null));
  }, []);

  const used = new Set(campaigns.map((c) => c.photo.file));
  const unusedFiles = OXFORD_ALL.filter((f) => !used.has(f));

  // ---- form state -------------------------------------------------------
  const [species, setSpecies] = useState<"cat" | "dog">("cat");
  const [ageMonths, setAgeMonths] = useState(12);
  const [stateName, setStateName] = useState("Selangor");
  const [photoAmt, setPhotoAmt] = useState(1);
  const [videoAmt, setVideoAmt] = useState(0);
  const [vaccinated, setVaccinated] = useState(0);
  const [dewormed, setDewormed] = useState(1);
  const [neutered, setNeutered] = useState(0);
  const [health, setHealth] = useState(2);
  const [fee, setFee] = useState(0);
  const [descText, setDescText] = useState(
    "Rescued street animal; friendly around people, good with other cats. Foster-based rescue in Malaysia."
  );

  const stateCtx = states.find((s) => s.state_name === stateName) ?? states[0];

  function buildFeatures(): Record<string, number> {
    return {
      type: species === "cat" ? 1 : 2,
      age_years: ageMonths / 12,
      gender: 3,
      is_neutered: neutered,
      vaccinated,
      dewormed,
      health_score: health,
      fur_length: 2,
      maturity_size: species === "cat" ? 2 : 3,
      photo_amt: photoAmt,
      video_amt: videoAmt,
      description_len: descText.length,
      fee_rm: fee,
      quantity: 1,
      state_income_median_rm: stateCtx?.income_median_rm ?? 7000,
      state_population_thousands: stateCtx?.population_thousands ?? 1000,
    };
  }

  // ---- photo / shield ---------------------------------------------------
  async function analyzeImage(img: HTMLImageElement, fileHint: string) {
    const canvas = canvasRef.current!;
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
    ctx.drawImage(img, 0, 0);
    const rgb = imageDataToRgb(ctx.getImageData(0, 0, canvas.width, canvas.height));
    const t0 = performance.now();
    const { phash } = phashDhashRgb(rgb);
    const shieldMs = performance.now() - t0;
    const dataUrl = canvas.toDataURL("image/jpeg", 0.9);

    // Canvas-12 visual features [R] — pure JS <canvas> twin of the Python
    // extractor (parity: tests/test_canvas12_parity.py). 0 KB network.
    try {
      const c12 = extractCanvas12FromImageElement(img);
      canvas12Ref.current = c12;
      setCanvas12(c12);
    } catch {
      canvas12Ref.current = null;
      setCanvas12(null);
    }

    let minDist = 65;
    let match: Campaign | undefined;
    for (const c of campaigns) {
      if (!c.photo.phash) continue;
      const d = hammingHex(phash, c.photo.phash);
      if (d < minDist) {
        minDist = d;
        match = c;
      }
    }
    setShield({
      phash,
      minDist,
      matchId: match && minDist <= 10 ? match.campaign_id : undefined,
      matchName: match && minDist <= 10 ? match.copy.title_en : undefined,
      matchPhoto: match && minDist <= 10 ? match.photo.file : undefined,
      yourDataUrl: dataUrl,
      elapsedMs: shieldMs,
    });
    void fileHint;
    runModel();
  }

  function runModel() {
    if (!model) {
      getModel().then((m) => {
        setModel(m);
        scoreWithModel(m);
      });
      return;
    }
    scoreWithModel(model);
  }

  function scoreWithModel(m: VetModel) {
    const x = buildFeatureVector(m, buildFeatures(), canvas12Ref.current);
    const t0 = performance.now();
    const res = predict(m, x);
    const total = performance.now() - t0;
    setOut(res);
    setLatencyMs(total + (shield?.elapsedMs ?? 0));
  }

  function loadFromUrl(url: string, meta: { file: string; species: "cat" | "dog"; breed: string }) {
    setImgSrc(url);
    setImgMeta(meta);
    setShield(null);
    setOut(null);
    setLaunched(false);
    canvas12Ref.current = null;
    setCanvas12(null);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => { void analyzeImage(img, meta.file); };
    img.src = url;
  }

  function pickUnseen() {
    const pool = unusedFiles.length ? unusedFiles : OXFORD_ALL;
    const file = pool[Math.floor(Math.random() * pool.length)];
    const [breed] = file.split("_");
    const isDog = ["beagle", "shiba", "pug", "saint", "yorkshire"].some((k) =>
      file.toLowerCase().includes(k)
    );
    const meta = {
      file,
      species: (isDog ? "dog" : "cat") as "cat" | "dog",
      breed,
    };
    setSpecies(meta.species);
    setPhotoAmt(2);
    loadFromUrl(`/img/oxford/${file}`, meta);
  }

  async function simulateStolen() {
    // Take an existing campaign photo, apply a real canvas re-encode/crop so
    // the shield sees a near-duplicate of a catalogued image.
    const victim = campaigns[Math.floor(Math.random() * campaigns.length)];
    const url = `/img/oxford/${victim.photo.file}`;
    setImgSrc(url);
    setImgMeta({ file: `stolen_${victim.photo.file}`, species: victim.photo.species as "cat" | "dog", breed: victim.photo.breed });
    setShield(null);
    setOut(null);
    setLaunched(false);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const canvas = document.createElement("canvas");
      const w = Math.max(64, Math.floor(img.naturalWidth * 0.92));
      const h = Math.max(64, Math.floor(img.naturalHeight * 0.92));
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext("2d")!;
      ctx.drawImage(img, 0, 0, img.naturalWidth, img.naturalHeight, 0, 0, img.naturalWidth, img.naturalHeight);
      const ctx2 = canvas.getContext("2d", { willReadFrequently: true })!;
      void w; void h; void ctx2;
      // re-encode through JPEG to force a real recompression, keep hash near-dup
      canvas.toBlob((blob) => {
        if (!blob) return;
        const reader = new FileReader();
        reader.onload = () => {
          const img2 = new Image();
          img2.onload = () => void analyzeImage(img2, "stolen");
          img2.src = String(reader.result);
        };
        reader.readAsDataURL(blob);
      }, "image/jpeg", 0.85);
    };
    setSpecies(victim.photo.species as "cat" | "dog");
    setPhotoAmt(1);
    img.src = url;
  }

  function onFile(e: React.ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {
      const url = String(reader.result);
      setImgSrc(url);
      setImgMeta({ file: f.name, species: "cat", breed: "Mixed" });
      setShield(null);
      setOut(null);
      setLaunched(false);
      const img = new Image();
      img.onload = () => void analyzeImage(img, f.name);
      img.src = url;
    };
    reader.readAsDataURL(f);
  }

  // live re-score when form changes and model is present
  useEffect(() => {
    if (model && imgSrc) scoreWithModel(model);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [species, ageMonths, stateName, photoAmt, videoAmt, vaccinated, dewormed, neutered, health, fee, descText, model]);

  const sem = out ? out.human.semaphore : null;
  const semClass = sem === "red" ? "high" : sem === "amber" ? "medium" : "low";

  return (
    <div>
      <h2>{t("intake.title")}</h2>
      <p className="meta-line">{t("intake.subtitle")}</p>
      <div className="intake">
        <div className="intake__left">
        <div className="intake__photo-zone">
          <strong>{t("intake.source")}</strong>
          <div className="intake__buttons">
            <button className="btn btn--ghost" onClick={() => fileRef.current?.click()}>
              ⬆ {t("intake.upload")}
            </button>
            <button className="btn btn--ghost" onClick={pickUnseen}>✨ {t("intake.fresh")}</button>
            <button className="btn btn--danger" onClick={() => void simulateStolen()}>
              🚨 {t("intake.stolen")}
            </button>
          </div>
          <input ref={fileRef} type="file" accept="image/*" style={{ display: "none" }} onChange={onFile} />
          {imgSrc && <img className="intake__preview" src={imgSrc} alt="animal preview" />}
          <canvas ref={canvasRef} style={{ display: "none" }} />
        </div>

        <div className="intake__form panel">
          <h3>{t("intake.form")}</h3>
          <div className="formgrid">
            <label className="field">
              {t("intake.species")}
              <select value={species} onChange={(e) => setSpecies(e.target.value as "cat" | "dog")}>
                <option value="cat">{t("intake.cat")}</option>
                <option value="dog">{t("intake.dog")}</option>
              </select>
            </label>
            <label className="field">
              {t("intake.age_months")}
              <input type="number" min={0} max={240} value={ageMonths} onChange={(e) => setAgeMonths(Number(e.target.value))} />
            </label>
            <label className="field">
              {t("intake.state")}
              <select value={stateName} onChange={(e) => setStateName(e.target.value)}>
                {states.map((s) => (
                  <option key={s.state_name} value={s.state_name}>{s.state_name}</option>
                ))}
              </select>
            </label>
            <div className="field">
              {t("intake.median_income")}
              <div className="num" style={{ fontWeight: 800 }}>
                RM {stateCtx?.income_median_rm != null ? stateCtx.income_median_rm.toLocaleString("en-MY") : "—"}
              </div>
            </div>
            <label className="field">
              {t("intake.photos_n")}
              <input type="number" min={0} max={20} value={photoAmt} onChange={(e) => setPhotoAmt(Number(e.target.value))} />
            </label>
            <label className="field">
              {t("intake.videos_n")}
              <input type="number" min={0} max={10} value={videoAmt} onChange={(e) => setVideoAmt(Number(e.target.value))} />
            </label>
            <label className="field">
              {t("intake.vaccinated")} (0-3)
              <input type="number" min={0} max={3} value={vaccinated} onChange={(e) => setVaccinated(Number(e.target.value))} />
            </label>
            <label className="field">
              {t("intake.dewormed")} (0-3)
              <input type="number" min={0} max={3} value={dewormed} onChange={(e) => setDewormed(Number(e.target.value))} />
            </label>
            <label className="field">
              {t("intake.neutered")}
              <select value={neutered} onChange={(e) => setNeutered(Number(e.target.value))}>
                <option value={0}>✗</option>
                <option value={1}>✓</option>
              </select>
            </label>
            <label className="field">
              {t("intake.health")}
              <select value={health} onChange={(e) => setHealth(Number(e.target.value))}>
                {[0, 1, 2, 3].map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </label>
            <label className="field">
              {t("intake.fee")}
              <input type="number" min={0} value={fee} onChange={(e) => setFee(Number(e.target.value))} />
            </label>
            <label className="field is-wide">
              {t("intake.desc")} · {t("intake.desc_len")}: {descText.length}
              <textarea rows={3} value={descText} onChange={(e) => setDescText(e.target.value)} />
            </label>
          </div>
          <button
            className="btn btn--go btn--block"
            style={{ marginTop: 12 }}
            disabled={busy || !imgSrc}
            onClick={() => runModel()}
          >
            {busy ? t("intake.analyzing") : t("intake.analyze")}
          </button>
        </div>
        </div>

        {(shield || out) && (
          <div className="intake__results" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            {shield && (
              <div className={`shield-result ${shield.matchId ? "shield-result--alert" : "shield-result--ok"}`}>
                <h3>🛡 {t("intake.shield.title")}</h3>
                <div className="kv"><span>{t("intake.shield.phash")}</span><code>{shield.phash}</code></div>
                <div className="kv">
                  <span>{t("intake.shield.min_dist")}</span>
                  <strong>{shield.minDist > 64 ? "—" : shield.minDist}</strong>
                </div>
                {shield.matchId ? (
                  <>
                    <p className="callout callout--red" style={{ marginTop: 10 }}>
                      🚨 {t("intake.shield.alert", { name: shield.matchName ?? shield.matchId, d: shield.minDist })}
                    </p>
                    <div className="compare">
                      <figure>
                        <img src={shield.yourDataUrl} alt="your photo" />
                        <figcaption>{t("intake.shield.yours")}</figcaption>
                      </figure>
                      <figure>
                        <img src={`/img/oxford/${shield.matchPhoto}`} alt="campaign photo" />
                        <figcaption>{t("intake.shield.campaign")}: {shield.matchName}</figcaption>
                      </figure>
                    </div>
                    <p className="meta-line" style={{ marginTop: 8 }}>{t("intake.shield.side")}</p>
                  </>
                ) : (
                  <p className="callout callout--green" style={{ marginTop: 10 }}>
                    ✓ {t("intake.shield.ok", { d: shield.minDist })}
                  </p>
                )}
                <p className="meta-line" style={{ marginTop: 6 }}>{t("intake.shield.local_note")}</p>
                <p className="meta-line" style={{ marginTop: 8 }}>{t("intake.shield.explain")}</p>
              </div>
            )}

            {out && sem && (
              <div className="panel human-layer">
                <h3>🧭 {t("intake.human.title")}</h3>
                <div className={`semaphore semaphore--${semClass}`}>
                  <span>{sem === "red" ? "🔴" : sem === "amber" ? "🟡" : "🟢"}</span>
                  {semClass === "high" ? t("intake.human.high") : semClass === "medium" ? t("intake.human.medium") : t("intake.human.low")}
                </div>
                <FreqBar prob={out.prob_calibrated} />
                <p>{t("intake.human.freq", { per100: Math.round(out.prob_calibrated * 100) })}</p>
                <div>
                  <strong>{t("intake.human.top")}</strong>
                  {(() => {
                    // Never surface non-actionable traits (gender, age, ...):
                    // filter to what a rescuer CAN change + human tip EN/BM/ZH.
                    const rows = out.human.top_factors
                      .map((f) => ({ f, tip: factorTip(f.name, f.c, lang) }))
                      .filter((r) => r.tip !== null)
                      .slice(0, 3);
                    if (rows.length === 0) {
                      return <p className="meta-line">{t("intake.factors_none")}</p>;
                    }
                    return rows.map(({ f, tip }) => (
                      <div className="factor" key={f.name}>
                        <span className="factor__name">
                          {t(FEATURE_LABEL_KEYS[f.name] ?? f.name)}
                        </span>
                        <span>
                          <span className={f.c > 0 ? "factor__dir is-up" : "factor__dir is-down"} aria-hidden="true">
                            {f.c > 0 ? "↑" : "↓"}
                          </span>{" "}
                          {tip}
                        </span>
                      </div>
                    ));
                  })()}
                </div>
                <p className="meta-line">{semClass === "high" ? t("intake.human.action.high") : semClass === "medium" ? t("intake.human.action.medium") : t("intake.human.action.low")}</p>
                <div className="callout callout--amber">{t("intake.human.note")}</div>

                <details className="tech-layer">
                  <summary>🔬 {t("intake.tech.title")}</summary>
                  <div className="kv"><span>{t("intake.tech.prob")}</span><code>{out.prob_calibrated.toFixed(6)}</code></div>
                  <div className="kv"><span>{t("intake.tech.logit")}</span><code>{out.raw_logit.toFixed(6)}</code></div>
                  <TechChart t={t} out={out} base={out.expected_value ?? (model ? model.baseValue : 0)} />
                  <div className="kv">
                    <span>{t("intake.latency")}</span>
                    <code>{latencyMs !== null ? `${latencyMs.toFixed(2)} ms` : "—"}</code>
                  </div>
                  <div className="kv"><span>{t("intake.model_size")}</span><code>302.1 KB</code></div>
                  <div className="kv" style={{ display: "block" }}>
                    <span>{t("intake.model_status")}</span>
                    <p className="meta-line">{t("intake.model_status_val")}</p>
                  </div>
                  <p className="meta-line">{t("intake.tech.attr")}</p>
                </details>

                <button
                  className="btn btn--primary btn--block"
                  disabled={launched || !imgMeta}
                  onClick={() => {
                    if (!imgMeta) return;
                    onLaunch(
                      buildFeatures(),
                      out.prob_calibrated,
                      imgMeta.file,
                      species,
                      imgMeta.breed,
                      stateName
                    );
                    setLaunched(true);
                  }}
                >
                  {launched ? `✓ ${t("intake.launched")}` : t("intake.launch")}
                </button>
              </div>
            )}

            {out && model && (
              <WhatIfPanel t={t} model={model} fp={buildFeatures()} canvas12={canvas12} />
            )}

            <div className="panel">
              <h3>📷 {t("intake.photo.title")}</h3>
              {canvas12 ? (
                <PhotoCoach t={t} canvas12={canvas12} lang={lang} />
              ) : (
                <p className="meta-line">{t("intake.photo.none")}</p>
              )}
            </div>
          </div>
        )}
      </div>

      <InvoiceVerifier t={t} lang={lang} phash={shield?.phash ?? null} />
    </div>
  );
}

// ---- Differentiator #1: live What-If Rescue Triage Planner --------------
// Same on-device 302.1 KB v2.2 model [R] re-scored on counterfactual feature
// vectors; each toggle recomputes in 0.50 ms median / 0.58 ms mean on Node
// v24.13.1 (AMD Ryzen AI 9 365, Windows 11, 1,000 iters;
// reports/latency_benchmark.json; device/browser dependent) [R].
const WHATIF_TOGGLES = [
  { key: "photos", labelKey: "intake.whatif.add_photos" },
  { key: "fee0", labelKey: "intake.whatif.fee0" },
  { key: "story", labelKey: "intake.whatif.story" },
  { key: "video", labelKey: "intake.whatif.video" },
] as const;

function WhatIfPanel({ t, model, fp, canvas12 }: {
  t: TFunc;
  model: VetModel;
  fp: Record<string, number>;
  canvas12: number[] | null;
}) {
  const [on, setOn] = useState<Record<string, boolean>>({
    photos: false, fee0: false, story: false, video: false,
  });

  const { before, after } = useMemo(() => {
    const afterFp: Record<string, number> = { ...fp };
    if (on.photos) afterFp.photo_amt = Math.max(fp.photo_amt ?? 0, 5);
    if (on.fee0) afterFp.fee_rm = 0;
    if (on.story) afterFp.description_len = Math.max(fp.description_len ?? 0, 450);
    if (on.video) afterFp.video_amt = (fp.video_amt ?? 0) + 1;
    const b = predict(model, buildFeatureVector(model, fp, canvas12)).prob_calibrated;
    const a = predict(model, buildFeatureVector(model, afterFp, canvas12)).prob_calibrated;
    return { before: b, after: a };
  }, [model, fp, canvas12, on]);

  const pct = (p: number) => `${(p * 100).toFixed(1)}%`;
  const dropPp = (after - before) * 100;

  return (
    <div className="panel human-layer">
      <h3>🧮 {t("intake.whatif.title")}</h3>
      <p className="meta-line">{t("intake.whatif.hint")}</p>
      <div className="intake__buttons" style={{ flexWrap: "wrap" }}>
        {WHATIF_TOGGLES.map((tg) => (
          <button
            key={tg.key}
            className={on[tg.key] ? "btn btn--primary" : "btn btn--ghost"}
            aria-pressed={on[tg.key]}
            onClick={() => setOn((s) => ({ ...s, [tg.key]: !s[tg.key] }))}
          >
            {on[tg.key] ? "✓ " : "＋ "}{t(tg.labelKey)}
          </button>
        ))}
      </div>
      <div className="statgrid" style={{ marginTop: 12 }}>
        <div className="stat">
          <div className="stat__label">{t("intake.whatif.before")}</div>
          <div className="stat__value">{pct(before)}</div>
        </div>
        <div className="stat">
          <div className="stat__label">{t("intake.whatif.after")}</div>
          <div className="stat__value" style={{ color: after <= before ? "var(--green)" : "var(--red, #b91c1c)" }}>
            {pct(after)}
          </div>
        </div>
        <div className="stat">
          <div className="stat__label">{t("intake.whatif.drop_label")}</div>
          <div className="stat__value">
            {dropPp <= 0 ? "−" : "+"}{Math.abs(dropPp).toFixed(1)} pp
          </div>
        </div>
      </div>
      {on.fee0 && <p className="meta-line">{t("intake.whatif.fee0_note")}</p>}
      <p className="callout callout--amber" style={{ marginTop: 8 }}>{t("intake.whatif.simpson")}</p>
      <p className="meta-line">{t("intake.whatif.counterfactual_note")}</p>
    </div>
  );
}

// ---- Live photo-quality diagnostics (Canvas-12, 0 KB neural net) --------
function PhotoCoach({ t, canvas12, lang }: { t: TFunc; canvas12: number[]; lang: Lang }) {
  const diag = diagnosePhotoQuality(canvas12, lang);
  return (
    <>
      <strong>{diag.title}</strong>
      <ul style={{ margin: "6px 0", paddingLeft: 18 }}>
        {diag.tips.map((tip) => (
          <li key={tip.topic} className="meta-line">
            {tip.severity === "ok" ? "🟢" : tip.severity === "warn" ? "🟡" : "🔴"} {tip.text}
          </li>
        ))}
      </ul>
      <p className="callout callout--amber">{t("intake.photo.note")}</p>
    </>
  );
}

function FreqBar({ prob }: { prob: number }) {
  const on = Math.round(prob * 10);
  return (
    <div className="freq-bar" aria-hidden="true" style={{ maxWidth: 320 }}>
      {Array.from({ length: 10 }, (_, i) => (
        <span key={i} className={i < on ? "on" : ""} />
      ))}
    </div>
  );
}
