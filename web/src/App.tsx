import { useEffect, useMemo, useState } from "react";
import type { Campaign, StateContext } from "./types";
import type { Lang } from "./types";
import { makeT } from "./i18n";
import { fetchJson, parseStateCsv } from "./util";
import { getModelV2 } from "./engine/model";
import type { VetModel } from "./engine_types";
import { publishLang } from "./langBus";
import CampaignsTab from "./tabs/Campaigns";
import IntakeTab from "./tabs/Intake";
import ImpactTab from "./tabs/Impact";

export interface SharedData {
  campaigns: Campaign[];
  states: StateContext[];
}

export type TabKey = "campaigns" | "intake" | "impact";

// Shared model loader (v2 distilled student: 28 features = 16 tabular + 12
// Canvas visual; synced to public/artifacts/risk_model_v2_real.json).
export function getModel(): Promise<VetModel> {
  return getModelV2();
}

export function makeSessionCampaign(
  features: Record<string, number>,
  prob: number,
  photoFile: string,
  species: "cat" | "dog",
  breed: string,
  stateName: string,
  _lang: Lang
): Campaign {
  const titles: Record<Lang, string> = {
    en: `Rescue ${species === "cat" ? "cat" : "dog"} (${breed}) — added live in the evaluator`,
    bm: `${species === "cat" ? "Kucing" : "Anjing"} rescue (${breed}) — ditambah secara langsung`,
    zh: `救援${species === "cat" ? "猫" : "狗"}（${breed}）— 评估器现场添加`,
  };
  const stories: Record<Lang, string> = {
    en: "Animal added live in the browser evaluator (simulated campaign). Vet bill will be quoted from the clinic price book.",
    bm: "Haiwan ditambah secara langsung dalam penilai pelayar (kempen simulasi). Invois veterinar dikutip daripada buku harga klinik.",
    zh: "在浏览器评估器中现场添加的动物（模拟筹款项目）。兽医账单将按诊所价目表报出。",
  };
  return {
    campaign_id: `LIVE-${Date.now()}`,
    label: "SIMULATED DEMO",
    photo: {
      file: photoFile,
      species,
      breed,
      attribution: "SIMULATED DEMO — synthetic campaign photo (Oxford-IIIT demo asset)",
      license: "CC BY-SA 4.0 (demo asset)",
      phash: "",
      dhash: "",
    },
    clinic: {
      name: "Klinik Demo Runcit MY (FICTIONAL)",
      state: stateName,
      registration: "DEMO-VET-MY-LIVE",
      address: "Demo address, Malaysia",
    },
    copy: {
      title_en: titles.en, title_bm: titles.bm, title_zh: titles.zh,
      story_en: stories.en, story_bm: stories.bm, story_zh: stories.zh,
    },
    invoice: { invoice_id: "DEMO-INV-LIVE", currency: "MYR", lines: [], total_rm: 0 },
    escrow_states: ["created", "clinic_paid", "released"],
    goal_rm: 450,
    features_preview: features,
    live: true,
    risk_prob: prob,
  };
}

interface AppProps {
  shared: SharedData;
  sessionCampaigns: Campaign[];
  addSessionCampaign: (c: Campaign) => void;
  initialTab?: TabKey;
}

// Deep-link params: /?campaign=<id>&lang=<en|bm|zh> (used by the 1-line
// <vetdana-invoice-card> plugin CTA). Without params behaviour is identical.
const URL_PARAMS =
  typeof window !== "undefined" ? new URLSearchParams(window.location.search) : new URLSearchParams();
const URL_CAMPAIGN_ID = URL_PARAMS.get("campaign") || null;
const URL_LANG_RAW = (URL_PARAMS.get("lang") || "").toLowerCase();
export function urlCampaignId(): string | null {
  return URL_CAMPAIGN_ID;
}

export default function App({ shared, sessionCampaigns, addSessionCampaign, initialTab }: AppProps) {
  const [tab, setTab] = useState<TabKey>(initialTab ?? "campaigns");
  const [campaignsResetKey, setCampaignsResetKey] = useState(0);
  const [lang, setLang] = useState<Lang>(() => {
    if (URL_LANG_RAW === "bm" || URL_LANG_RAW === "zh" || URL_LANG_RAW === "en") return URL_LANG_RAW;
    const saved = localStorage.getItem("vetdana.lang");
    return saved === "bm" || saved === "zh" ? saved : "en";
  });
  useEffect(() => {
    localStorage.setItem("vetdana.lang", lang);
    document.documentElement.lang = lang === "zh" ? "zh-CN" : lang;
    publishLang(lang);
  }, [lang]);
  const t = useMemo(() => makeT(lang), [lang]);
  const allCampaigns = useMemo(
    () => [...sessionCampaigns.slice().reverse(), ...shared.campaigns],
    [sessionCampaigns, shared.campaigns]
  );

  return (
    <div className="shell">
      <div className="demo-banner" role="status">
        <span className="demo-banner__dot" aria-hidden="true" /> {t("banner.demo")}
      </div>
      <header className="topbar">
        <button className="brand" onClick={() => { setTab("campaigns"); setCampaignsResetKey((k) => k + 1); }}>
          <span className="brand__mark" aria-hidden="true">
            {/* Geometric shield + paw: trust navy, verified emerald — no emoji */}
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
              <path
                d="M12 1.8 20.4 5v6.1c0 5.3-3.5 9.6-8.4 11.1C7.1 20.7 3.6 16.4 3.6 11.1V5L12 1.8Z"
                fill="#0D3B66"
              />
              <path d="M12 4.1 18.2 6.6v4.5c0 4.2-2.6 7.6-6.2 8.8V4.1Z" fill="#12497E" />
              <circle cx="9.4" cy="9.1" r="1.15" fill="#0F766E" />
              <circle cx="14.6" cy="9.1" r="1.15" fill="#14B8A6" />
              <circle cx="7.6" cy="12.3" r="1.05" fill="#14B8A6" />
              <circle cx="16.4" cy="12.3" r="1.05" fill="#0F766E" />
              <path
                d="M12 11.9c1.9 0 3.6 1.5 3.6 3.2 0 1.4-1.2 2.2-2.4 2.2-.5 0-.9-.2-1.2-.4-.3.2-.7.4-1.2.4-1.2 0-2.4-.8-2.4-2.2 0-1.7 1.7-3.2 3.6-3.2Z"
                fill="#5EEAD4"
              />
            </svg>
          </span>
          <span className="brand__name">VetDana</span>
        </button>
        <nav className="tabs" aria-label="main">
          <button
            className={tab === "campaigns" ? "tab is-active" : "tab"}
            onClick={() => { setTab("campaigns"); setCampaignsResetKey((k) => k + 1); }}
          >
            {t("nav.campaigns")}
          </button>
          <button className={tab === "intake" ? "tab is-active" : "tab"} onClick={() => setTab("intake")}>
            {t("nav.intake")}
          </button>
          <button className={tab === "impact" ? "tab is-active" : "tab"} onClick={() => setTab("impact")}>
            {t("nav.impact")}
          </button>
        </nav>
        <div className="lang-switch" role="group" aria-label="language">
          {(["en", "bm", "zh"] as Lang[]).map((l) => (
            <button key={l} className={lang === l ? "lang is-active" : "lang"} onClick={() => setLang(l)}>
              {l === "en" ? "EN" : l === "bm" ? "BM" : "中文"}
            </button>
          ))}
        </div>
      </header>

      <main className="content">
        {tab === "campaigns" && (
          <CampaignsTab
            t={t}
            lang={lang}
            campaigns={allCampaigns}
            states={shared.states}
            resetKey={campaignsResetKey}
            initialCampaignId={URL_CAMPAIGN_ID}
            onGoIntake={() => setTab("intake")}
          />
        )}
        {tab === "intake" && (
          <IntakeTab
            t={t}
            lang={lang}
            campaigns={shared.campaigns}
            states={shared.states}
            onLaunch={(feat, prob, photo, species, breed, state) => {
              addSessionCampaign(makeSessionCampaign(feat, prob, photo, species, breed, state, lang));
              setTab("campaigns");
            }}
          />
        )}
        {tab === "impact" && <ImpactTab t={t} />}
      </main>

      <footer className="footer">{t("footer.note")}</footer>
    </div>
  );
}

// Boot helper used by main.tsx: fetches same-origin static assets only.
export async function loadShared(): Promise<SharedData> {
  const [campaignDoc, stateCsv] = await Promise.all([
    fetchJson<{ campaigns: Campaign[] }>("/artifacts/demo_campaigns.json"),
    fetch("/data/malaysia_state_context.csv").then(async (r) => {
      if (!r.ok) throw new Error("state csv missing — run npm run sync-assets");
      return r.text();
    }),
  ]);
  return { campaigns: campaignDoc.campaigns, states: parseStateCsv(stateCsv) };
}
