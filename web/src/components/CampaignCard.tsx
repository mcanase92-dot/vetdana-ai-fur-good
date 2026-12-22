import type { Campaign } from "../types";
import type { Lang } from "../types";
import type { TFunc } from "../i18n";
import { fmtRM } from "../util";

interface Props {
  t: TFunc;
  lang: Lang;
  campaign: Campaign;
  risk?: number;
  onOpen: () => void;
}

export default function CampaignCard({ t, lang, campaign, risk, onOpen }: Props) {
  const title =
    lang === "bm" ? campaign.copy.title_bm : lang === "zh" ? campaign.copy.title_zh : campaign.copy.title_en;
  const story =
    lang === "bm" ? campaign.copy.story_bm : lang === "zh" ? campaign.copy.story_zh : campaign.copy.story_en;
  const level = risk === undefined ? "medium" : risk <= 0.33 ? "low" : risk <= 0.66 ? "medium" : "high";
  // deterministic simulated progress (demo): 35–85% band by invoice id hash
  const pct = demoProgress(campaign.campaign_id);
  return (
    <article className="ccard card">
      <div className="ccard__photo">
        <img src={`/img/oxford/${campaign.photo.file}`} alt={`${campaign.photo.breed} — Oxford-IIIT CC BY-SA 4.0`} loading="lazy" />
        <span className="stamp-demo">{t("card.demo")}</span>
      </div>
      <div className="ccard__body">
        <div className="ccard__title">{title}</div>
        <div className="badgerow">
          <span className="badge badge--verified">✓ {t("card.verified")}</span>
          {campaign.live && <span className="badge badge--live">{t("common.live")}</span>}
          <span className={`semlight semlight--${level}`}>
            {level === "high" ? t("card.risk.high") : level === "medium" ? t("card.risk.medium") : t("card.risk.low")}
          </span>
        </div>
        <div className="meta-line">
          {campaign.photo.species === "cat" ? t("card.cat") : t("card.dog")} · {campaign.photo.breed} ·{" "}
          {campaign.clinic.state}
        </div>
        <div>
          <div className="progress-label">
            <span>{fmtRM(pctToRaised(pct, campaign.goal_rm))} {t("card.raised")}</span>
            <span className="num" style={{ fontWeight: 800, color: "var(--emerald-deep)" }}>{pct}%</span>
            <span>{fmtRM(campaign.goal_rm, 0)}</span>
          </div>
          <div className="progress">
            <div className="progress__fill" style={{ width: `${pct}%` }} />
          </div>
        </div>
        <p className="meta-line" style={{ display: "-webkit-box", WebkitLineClamp: 2, overflow: "hidden", WebkitBoxOrient: "vertical" }}>
          {story}
        </p>
        <button className="btn btn--primary" onClick={onOpen}>
          {t("card.sponsor")} · {campaign.invoice.total_rm > 0 ? fmtRM(campaign.invoice.total_rm, 0) : "RM —"}
        </button>
      </div>
    </article>
  );
}

export function demoProgress(id: string): number {
  let h = 0;
  for (let i = 0; i < id.length; i++) h = (h * 31 + id.charCodeAt(i)) >>> 0;
  return 35 + (h % 51);
}

export function pctToRaised(pct: number, goal: number): number {
  return (pct / 100) * goal;
}
