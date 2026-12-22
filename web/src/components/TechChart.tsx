// TreeSHAP additive bar chart for the Technical Inspector (Capa B).
// base + ΣSHAP = logit is verified on-screen from the SAME output object
// that drives the human layer (anti-desalineamiento rule from 07B).
import { useEffect, useState } from "react";
import type { PredictOut } from "../engine_types";
import type { TFunc } from "../i18n";
import { FEATURE_LABEL_KEYS } from "../i18n";
import { getModelV2 } from "../engine/model";

let namesPromise: Promise<string[]> | null = null;
function getFeatureNames(): Promise<string[]> {
  if (!namesPromise) {
    namesPromise = getModelV2().then((m) => m.featureNames);
  }
  return namesPromise;
}

export function TechChart({ t, out, base }: { t: TFunc; out: PredictOut; base: number }) {
  const [names, setNames] = useState<string[]>([]);
  useEffect(() => {
    getFeatureNames().then(setNames).catch(() => setNames([]));
  }, []);

  const pairs = out.contribs
    .map((c, i) => ({ name: names[i] ?? `#${i}`, c }))
    .filter((p) => p.c !== 0)
    .sort((a, b) => Math.abs(b.c) - Math.abs(a.c))
    .slice(0, 10);
  const maxAbs = Math.max(1e-9, ...pairs.map((p) => Math.abs(p.c)));
  const sumPlusBase = base + out.contrib_sum;
  const err = Math.abs(sumPlusBase - out.raw_logit);

  return (
    <div style={{ marginTop: 10 }}>
      <h4 style={{ margin: "8px 0" }}>{t("intake.tech.chart")}</h4>
      {pairs.map((p) => (
        <div className="shap-row" key={p.name}>
          <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
            {t(FEATURE_LABEL_KEYS[p.name] ?? p.name)}
          </span>
          <div className="shap-bar-track">
            <div
              className={`shap-bar ${p.c >= 0 ? "pos" : "neg"}`}
              style={{ width: `${(Math.abs(p.c) / maxAbs) * 50}%` }}
            />
          </div>
          <span style={{ textAlign: "right", fontFamily: "ui-monospace, Consolas, monospace" }}>
            {p.c >= 0 ? "+" : ""}{p.c.toFixed(3)}
          </span>
        </div>
      ))}
      <div className="kv" style={{ marginTop: 8 }}>
        <span>{t("intake.tech.base")}</span>
        <code>{base.toFixed(6)} + {out.contrib_sum.toFixed(6)} = {sumPlusBase.toFixed(6)}</code>
      </div>
      <p className="meta-line">
        {t("intake.tech.check")}: |base+ΣSHAP − logit| = {err.toExponential(2)} {err < 1e-9 ? "✓" : "✗"}
      </p>
    </div>
  );
}
