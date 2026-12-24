import { useEffect, useState } from "react";
import type { Campaign, Lang, StateContext } from "../types";
import type { TFunc } from "../i18n";
import { fmtRM, railFee, RAILS } from "../util";
import { getModel } from "../App";
import { riskProbFor } from "./Campaigns";
import { demoProgress } from "../components/CampaignCard";
import ShareInvoiceCard from "../components/ShareInvoiceCard";
import { computeTranchePlan } from "../lib/share";

const ANCHORS = [
  { rm: 10, equivKey: "detail.equiv10" },
  { rm: 25, equivKey: "detail.equiv25", popular: true },
  { rm: 50, equivKey: "detail.equiv50" },
  { rm: 100, equivKey: "detail.equiv100" },
];

interface Props {
  t: TFunc;
  lang: Lang;
  campaign: Campaign;
  states: StateContext[];
  onBack: () => void;
}

export default function CampaignDetail({ t, lang, campaign, onBack }: Props) {
  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [amount, setAmount] = useState(25);
  const [custom, setCustom] = useState("");
  const [monthly, setMonthly] = useState(false);
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [emailErr, setEmailErr] = useState(false);
  const [railKey, setRailKey] = useState(RAILS[0].rail);
  const [receiptDone, setReceiptDone] = useState(false);
  const [model, setModel] = useState<unknown>(null);
  useEffect(() => {
    getModel().then(setModel).catch(() => setModel(null));
  }, []);
  const risk = riskProbFor(model, campaign);

  const title = pick(campaign, lang, "title");
  const story = pick(campaign, lang, "story");
  const finalAmount = custom ? Math.max(1, Math.round(Number(custom) || 0)) : amount;
  const rail = RAILS.find((r) => r.rail === railKey) ?? RAILS[0];
  const fee = railFee(rail, finalAmount);
  const net = finalAmount - fee;
  const pct = demoProgress(campaign.campaign_id);
  const tranchePlan = computeTranchePlan(campaign.goal_rm, pct, finalAmount || 25);
  const trancheReceiptLine = monthly
    ? t("detail.tranche.receipt_line", {
        count: tranchePlan.trancheCount,
        regular: fmtRM(tranchePlan.regularTrancheRm),
        final: fmtRM(tranchePlan.finalTrancheRm),
      })
    : null;
  // guest checkout: the name field is optional and never used downstream
  const nameUnusedOk = name; void nameUnusedOk;

  return (
    <div>
      <button className="btn btn--ghost" style={{ marginBottom: 14 }} onClick={onBack}>
        ← {t("detail.back")}
      </button>
      <div className="detail">
        <div>
          <div className="detail__photo card">
            <img src={`/img/oxford/${campaign.photo.file}`} alt={`${campaign.photo.breed} — Oxford-IIIT CC BY-SA 4.0`} />
            <span className="stamp-demo">{t("card.demo")}</span>
          </div>

          {/* Step 3+ (and receipt): anti-scam share card stays reachable */}
          {step === 3 && (
            <div style={{ marginTop: 12 }}>
              <ShareInvoiceCard t={t} lang={lang} campaign={campaign} raisedPct={pct} />
            </div>
          )}

          {/* Step 1 anchors: bill + escrow above/below fold */}
          {step === 1 && (
            <>
              <div className="panel" style={{ marginTop: 16 }}>
                <h4>{t("detail.bill")}</h4>
                <BillTable t={t} campaign={campaign} />
              </div>
              <div className="panel" style={{ marginTop: 12 }}>
                <h4>{t("detail.escrow")}</h4>
                <EscrowTimeline t={t} completedStep={receiptDone ? 1 : 0} />
              </div>
              <div style={{ marginTop: 12 }}>
                <ShareInvoiceCard t={t} lang={lang} campaign={campaign} raisedPct={pct} />
              </div>
            </>
          )}
          {step === 2 && (
            <div className="panel" style={{ marginTop: 16 }}>
              <h4>{t("detail.clinic")}</h4>
              <p style={{ marginBottom: 4 }}><strong>{campaign.clinic.name}</strong></p>
              <p className="meta-line">{t("detail.registration")}: {campaign.clinic.registration}</p>
              <p className="meta-line">{campaign.clinic.state}, Malaysia</p>
            </div>
          )}
        </div>

        <div className="detail__side card">
          <StepsPip t={t} step={step} />
          <h2>{title}</h2>
          <p className="meta-line">{story}</p>
          <div className="badgerow">
            <span className="badge badge--verified">✓ {t("card.verified")}</span>
            <span className="badge badge--demo">{t("card.demo")}</span>
          </div>
          <div>
            <div className="progress-label">
              <span>{fmtRM((pct / 100) * campaign.goal_rm)} {t("card.raised")}&nbsp;</span>
              <span>{fmtRM(campaign.goal_rm, 0)}</span>
            </div>
            <div className="progress"><div className="progress__fill" style={{ width: `${pct}%` }} /></div>
          </div>

          {step === 1 && (
            <>
              <h3>{t("detail.pick")}</h3>
              <div className="amounts">
                {ANCHORS.map((a) => (
                  <button
                    key={a.rm}
                    className={`amount ${!custom && amount === a.rm ? "is-selected" : ""}`}
                    onClick={() => { setAmount(a.rm); setCustom(""); }}
                  >
                    {"popular" in a && a.popular && <span className="amount__pop">{t("detail.popular")}</span>}
                    <div className="amount__value">RM {a.rm}</div>
                    <div className="amount__equiv">{t(a.equivKey)}</div>
                  </button>
                ))}
              </div>
              <label className="field">
                {t("detail.custom")}
                <input
                  type="number" min={1} inputMode="numeric"
                  value={custom}
                  placeholder="RM"
                  onChange={(e) => setCustom(e.target.value)}
                />
              </label>
              <label className="checkbox">
                <input
                  type="checkbox"
                  data-testid="monthly-tranche-toggle"
                  checked={monthly}
                  onChange={(e) => setMonthly(e.target.checked)}
                />
                {t("detail.monthly")}
              </label>
              {monthly && (
                <div className="callout callout--green" data-testid="tranche-plan-box" style={{ marginTop: 0 }}>
                  <strong>{t("detail.tranche.title")}</strong>
                  <br />
                  {t("detail.tranche.remaining", { remaining: fmtRM(tranchePlan.remainingRm) })}
                  <br />
                  {t("detail.tranche.count", {
                    count: tranchePlan.trancheCount,
                    regular: fmtRM(tranchePlan.regularTrancheRm),
                    final: fmtRM(tranchePlan.finalTrancheRm),
                  })}
                  <br />
                  <em>{t("detail.tranche.autostop")}</em>
                </div>
              )}
              {risk !== undefined && (
                <div className="callout callout--blue">
                  {t("intake.human.freq", { per100: Math.round(risk * 100) })}
                </div>
              )}
              <button className="btn btn--go btn--block" onClick={() => setStep(2)}>
                {t("detail.next")} →
              </button>
              <a
                className="btn btn--ghost btn--block"
                data-testid="detail-widget-demo-link"
                style={{ marginTop: 8 }}
                href={`/widget-demo.html?campaign=${encodeURIComponent(campaign.campaign_id)}&lang=${lang}`}
              >
                {t("detail.plugin.cta")}
              </a>
            </>
          )}

          {step === 2 && (
            <>
              <h3>{t("detail.you")}</h3>
              <label className="field">
                {t("detail.name_opt")}
                <input value={name} onChange={(e) => setName(e.target.value)} autoComplete="name" />
              </label>
              <label className="field">
                {t("detail.email")}
                <input
                  type="email" value={email} autoComplete="email"
                  placeholder={t("detail.email_ph")}
                  onChange={(e) => { setEmail(e.target.value); setEmailErr(false); }}
                />
              </label>
              {emailErr && <div className="callout callout--red">{t("common.required")}</div>}
              <p className="meta-line">{t("detail.privacy_local")}</p>
              <div className="callout callout--green">{t("detail.demo_stamp")}</div>
              <div style={{ display: "flex", gap: 10 }}>
                <button className="btn btn--ghost" onClick={() => setStep(1)}>← {t("detail.back2")}</button>
                <button
                  className="btn btn--go" style={{ flex: 1 }}
                  onClick={() => {
                    // Email is OPTIONAL (demo): empty → simulated local placeholder.
                    if (email.trim() !== "" && !email.includes("@")) { setEmailErr(true); return; }
                    setStep(3);
                  }}
                >
                  {t("detail.next")} →
                </button>
              </div>
            </>
          )}

          {step === 3 && !receiptDone && (
            <>
              <h3>{t("detail.pay")}</h3>
              <div className="rail-list">
                {RAILS.map((r) => {
                  const f = railFee(r, finalAmount);
                  const n = finalAmount - f;
                  const lost = finalAmount > 0 ? (f / finalAmount) * 100 : 0;
                  return (
                    <button
                      key={r.rail}
                      className={`rail ${railKey === r.rail ? "is-selected" : ""}`}
                      onClick={() => setRailKey(r.rail)}
                    >
                      <div className="rail__name">
                        <span>{t(`rail.${r.rail}`)}</span>
                        <span className="rail__net">{t("detail.net_to_clinic")}: {fmtRM(n)}</span>
                      </div>
                      <div className="rail__fee">
                        {t("detail.fee")}: {fmtRM(f)} {r.kind !== "exempt" && lost > 0 && `(${lost.toFixed(1)}% ${t("detail.lost_pct")})`}
                      </div>
                    </button>
                  );
                })}
              </div>
              {railKey === "stripe_my_3pct_plus_rm1" && (
                <div className="callout callout--red">⚠ {t("detail.stripe_alert")}</div>
              )}
              <p className="meta-line" style={{ marginTop: 8 }}>{t("rails.fee_note_2026")}</p>
              <div className="callout callout--green">
                {t("detail.net_to_clinic")}: <strong>{fmtRM(net)}</strong>
                {monthly && <>&nbsp;·&nbsp;{t("detail.monthly")} ✓</>}
              </div>
              <div style={{ display: "flex", gap: 10 }}>
                <button className="btn btn--ghost" onClick={() => setStep(2)}>← {t("detail.back2")}</button>
                <button className="btn btn--go" style={{ flex: 1 }} onClick={() => setReceiptDone(true)}>
                  {t("detail.pay_now", { amount: fmtRM(finalAmount) })}
                </button>
              </div>
            </>
          )}

          {step === 3 && receiptDone && (
            <>
              <ReceiptCard
                t={t}
                amount={finalAmount}
                rail={railKey}
                net={net}
                campaign={campaign}
                receiptEmail={email.trim() || "simulated-receipt@example.com"}
                trancheLine={trancheReceiptLine}
                onBack={onBack}
                onReset={() => { setReceiptDone(false); setStep(1); }}
              />
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function ReceiptCard({ t, amount, rail, net, campaign, receiptEmail, trancheLine, onBack, onReset }: {
  t: TFunc; amount: number; rail: string; net: number; campaign: Campaign;
  receiptEmail: string;
  trancheLine?: string | null;
  onBack: () => void; onReset: () => void;
}) {
  const serial = `VD-2026-${String(
    Array.from(campaign.campaign_id + rail).reduce((a, ch) => (a * 33 + ch.charCodeAt(0)) % 9000, 7) + 1000
  ).padStart(4, "0")}`;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="receipt" style={{ width: "100%" }}>
        <div className="receipt__stamp">{t("card.demo")}</div>
        <p style={{ paddingRight: 110 }}><strong>{t("detail.receipt.thanks")}</strong> 🎉</p>
        <p className="receipt__no">{t("detail.receipt.no")} #{serial}</p>
        <p className="meta-line" data-testid="receipt-email">{receiptEmail}</p>
        <p className="meta-line">{fmtRM(amount)} · {t(`rail.${rail}`)} · {t("detail.net_to_clinic")}: {fmtRM(net)}</p>
        {trancheLine && (
          <p className="meta-line" data-testid="receipt-tranche-line" style={{ color: "#0F766E", fontWeight: 600 }}>
            {trancheLine}
          </p>
        )}
        <p className="meta-line">{t("detail.receipt.note")}</p>
        <p className="meta-line">{t("detail.privacy_local")}</p>
        <div className="callout callout--blue" style={{ margin: "10px 0" }}>
          <strong>{t("detail.match.title")}</strong>
          <br />
          {t("detail.match.body", { amount, doubled: amount * 2 })}
        </div>
        <div className="callout callout--amber">
          <strong>{t("detail.reminder.title")}</strong>
          <br />
          {t("detail.reminder.body")}
        </div>
      </div>
      <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
        <button className="btn btn--primary" style={{ flex: 1 }} onClick={onBack}>
          ← {t("detail.back")}
        </button>
        <button className="btn btn--ghost" onClick={onReset}>
          {t("detail.receipt.again")}
        </button>
      </div>
    </div>
  );
}

function StepsPip({ t, step }: { t: TFunc; step: number }) {
  return (
    <div>
      <div className="steps" aria-hidden="true">
        {[1, 2, 3].map((s) => (
          <div key={s} className={s <= step ? "step-pip is-on" : "step-pip"} />
        ))}
      </div>
      <div className="meta-line">{t("detail.step")} {step} {t("detail.of")} 3</div>
    </div>
  );
}

function BillTable({ t, campaign }: { t: TFunc; campaign: Campaign }) {
  if (!campaign.invoice.lines.length) {
    return <p className="meta-line">{campaign.invoice.invoice_id} · {fmtRM(campaign.invoice.total_rm)}</p>;
  }
  return (
    <table className="bill-table">
      <tbody>
        {campaign.invoice.lines.map((l, i) => (
          <tr key={i}>
            <td>{l.line}<span className="meta-line"> × {l.qty} @ {fmtRM(l.unit_rm)}</span></td>
            <td>{fmtRM(l.line_total_rm)}</td>
          </tr>
        ))}
        <tr className="is-total">
          <td>{t("detail.bill_total")}</td>
          <td>{fmtRM(campaign.invoice.total_rm)}</td>
        </tr>
      </tbody>
    </table>
  );
}

function EscrowTimeline({ t, completedStep = 0 }: { t: TFunc; completedStep?: number }) {
  return (
    <div className="escrow">
      {[t("detail.escrow.s1"), t("detail.escrow.s2"), t("detail.escrow.s3")].map((label, i) => {
        const isPending = i > completedStep;
        return (
          <div className={`escrow__step ${isPending ? "is-pending" : ""}`} key={label}>
            <div className={`escrow__dot ${isPending ? "is-pending" : ""}`}>{i + 1}</div>
            <div className="escrow__label">{label}</div>
          </div>
        );
      })}
    </div>
  );
}

function pick(c: Campaign, lang: Lang, kind: "title" | "story"): string {
  const key = `${kind}_${lang === "zh" ? "zh" : lang === "bm" ? "bm" : "en"}` as const;
  return c.copy[key as "title_en" | "title_bm" | "title_zh" | "story_en" | "story_bm" | "story_zh"];
}
