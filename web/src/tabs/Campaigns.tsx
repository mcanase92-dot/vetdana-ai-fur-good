import { useEffect, useMemo, useState } from "react";
import type { Campaign, StateContext } from "../types";
import type { Lang } from "../types";
import type { TFunc } from "../i18n";
import { FEATURE_LABEL_KEYS, FEATURE_ACTIONS } from "../i18n";
import { getModel } from "../App";
import { predict } from "../engine/scorer";
import CampaignCard from "../components/CampaignCard";
import CampaignDetail from "./CampaignDetail";

interface Props {
  t: TFunc;
  lang: Lang;
  campaigns: Campaign[];
  states: StateContext[];
  resetKey?: number;
  onGoIntake?: () => void;
}

type SpeciesFilter = "all" | "cat" | "dog";

interface VetModelLike {
  featureNames: string[];
}

// Feature vector aligned to the artifact's feature order (bootstrap twin).
export function featuresFromMap(model: unknown, fp: Record<string, number>): number[] {
  const names: string[] = (model as VetModelLike | null)?.featureNames ?? [];
  return names.map((k) => {
    const v = fp[k];
    return v === undefined || v === null ? NaN : Number(v);
  });
}

export function riskProbFor(model: unknown, c: Campaign): number | undefined {
  if (c.risk_prob !== undefined) return c.risk_prob;
  if (!model || !c.features_preview) return undefined;
  try {
    const x = featuresFromMap(model, c.features_preview);
    return predict(model, x).prob_calibrated;
  } catch {
    return undefined;
  }
}

export default function CampaignsTab({ t, lang, campaigns, states, resetKey, onGoIntake }: Props) {
  const [model, setModel] = useState<unknown>(null);
  const [species, setSpecies] = useState<SpeciesFilter>("all");
  const [selected, setSelected] = useState<Campaign | null>(null);

  useEffect(() => {
    setSelected(null);
  }, [resetKey]);

  useEffect(() => {
    getModel().then(setModel).catch(() => setModel(null));
  }, []);

  const risks = useMemo(() => {
    const map = new Map<string, number>();
    if (model) {
      for (const c of campaigns) {
        const p = riskProbFor(model, c);
        if (p !== undefined) map.set(c.campaign_id, p);
      }
    }
    return map;
  }, [model, campaigns]);

  if (selected) {
    return (
      <CampaignDetail t={t} lang={lang} campaign={selected} states={states} onBack={() => setSelected(null)} />
    );
  }

  const hero =
    campaigns.find((c) => c.photo.file === "Siamese_51.webp") ??
    campaigns.find((c) => c.photo.species === "cat") ??
    campaigns[0];

  const visible = campaigns
    .filter((c) => species === "all" || c.photo.species === species)
    .slice()
    .sort((a, b) => (risks.get(b.campaign_id) ?? -1) - (risks.get(a.campaign_id) ?? -1));

  return (
    <div className="campaigns">
      <section className="hero card">
        <div className="hero__text">
          <h1>{t("hero.title")}</h1>
          <p className="hero__value">{t("hero.value")}</p>
          <div className="hero__ctas">
            <button
              className="btn btn--primary"
              onClick={() => document.getElementById("campaign-grid")?.scrollIntoView({ behavior: "smooth" })}
            >
              {t("hero.cta.explore")}
            </button>
            {onGoIntake && (
              <button className="btn btn--ghost" onClick={onGoIntake}>
                {t("hero.cta.evaluate")}
              </button>
            )}
          </div>
          <div className="hero__pills">
            <span className="hero__pill">{t("hero.trust.fee")}</span>
            <span className="hero__pill">{t("hero.trust.ai")}</span>
            <span className="hero__pill">{t("hero.trust.escrow")}</span>
          </div>
        </div>
        <div className="hero__photo">
          {hero && (
            <img src={`/img/oxford/${hero.photo.file}`} alt={`${hero.photo.breed} — Oxford-IIIT (CC BY-SA 4.0)`} />
          )}
          <span className="stamp-demo">{t("card.demo")}</span>
        </div>
      </section>

      <div className="filterbar" id="campaign-grid">
        <div className="chipset" role="group" aria-label="species">
          {(["all", "cat", "dog"] as SpeciesFilter[]).map((s) => (
            <button key={s} className={species === s ? "chip is-active" : "chip"} onClick={() => setSpecies(s)}>
              {s === "all" ? t("filter.all") : s === "cat" ? t("filter.cats") : t("filter.dogs")}
            </button>
          ))}
        </div>
        <div className="chipset">
          <span className="chip is-active" style={{ pointerEvents: "none" }}>{t("sort.risk")}</span>
        </div>
      </div>

      <div className="grid">
        {visible.map((c) => (
          <CampaignCard
            key={c.campaign_id}
            t={t}
            lang={lang}
            campaign={c}
            risk={risks.get(c.campaign_id)}
            onOpen={() => setSelected(c)}
          />
        ))}
      </div>
      <p className="fineprint">{t("footer.note")}</p>
    </div>
  );
}

export { FEATURE_LABEL_KEYS, FEATURE_ACTIONS };
