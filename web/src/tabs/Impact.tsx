import { useEffect, useMemo, useState } from "react";
import type { VetModel } from "../engine_types";
import type { TFunc } from "../i18n";
import { getModelV2 } from "../engine/model";
import { fetchJson, fmtRM, RAILS, railFee } from "../util";
import { ParetoChart, SaturationChart, StateEquityChart } from "../components/ImpactCharts";

function getArtModel(): Promise<VetModel> {
  return getModelV2();
}

interface Props {
  t: TFunc;
}

interface CostReport {
  usage_hypothesis: { analyses_per_mau_per_month: number };
  edge_fixed_costs_usd_per_month: { free_tier: number; workers_paid_floor: number };
  scenario_a_models: Record<string, { usd_per_1k_analyses: number; usd_per_month_by_mau: Record<string, number> }>;
  break_even_mau_vs_edge_5usd: Record<string, number>;
}

interface McReport {
  disclaimer: string;
  mobile_campaign_8pct: { net_rm_p10_pessimist: number; net_rm_p50_base: number; net_rm_p90_optimist: number };
  welfare_control_5pct: { net_rm_p10_pessimist: number; net_rm_p50_base: number; net_rm_p90_optimist: number };
  tornado_mobile: { param: string; low_p50_rm?: number; high_p50_rm?: number; swing_rm: number }[];
}

interface BotReport {
  disclaimer: string;
  n_train_events: number;
  n_test_events: number;
  train_bot_frac: number;
  test_bot_frac: number;
  baseline_wallet_count: { auroc: number; pr_auc: number; tpr_at_fpr_1pct: number; tpr_at_fpr_5pct: number };
  isolation_forest: { auroc: number; pr_auc: number; tpr_at_fpr_1pct: number; tpr_at_fpr_5pct: number };
  gbdt_cross_family: { auroc: number; pr_auc: number; tpr_at_fpr_1pct: number; tpr_at_fpr_5pct: number };
}

interface ShieldReport {
  auroc: number;
  optimal_threshold_hamming: number;
  optimal_f1: number;
  n_positive_pairs: number;
  n_negative_pairs: number;
  positive_hamming_max: number;
  negative_hamming_min: number;
}

// ---- V2 tournament + Malaysia discoveries [R] (dynamic JSON) --------------
interface TourneyRow {
  variant: string;
  auc_class4: number;
  auc_95ci: [number, number];
  pr_auc_class4: number;
  brier_calibrated: number;
  ece15_calibrated: number;
  qwk_5class_train_hist?: number;
}
interface ParetoRow {
  variant: string;
  auc_class4: number;
  ece15_calibrated: number;
  n_features: number;
  n_trees: number;
  distilled: boolean;
  est_artifact_kb?: number | null;
  actual_artifact_kb?: number | null;
}
interface Paw2Model {
  rmse_all: number;
  rmse_no_overlap_2019: number;
  rmse_overlap_2019?: number | null;
  spearman_unseen?: number;
  gain_vs_baseline: number;
}
interface V2TournamentReport {
  eval_tag: string;
  teacher_tournament: TourneyRow[];
  distillation_pareto_frontier: ParetoRow[];
  winning_browser_student: {
    name: string;
    artifact_kb: number;
    metrics?: { auc_class4: number; ece15_calibrated: number };
    nested_5fold_cv_metrics?: { auc_class4: number; ece15_calibrated: number };
    deployed_holdout_metrics_from_reloaded_json?: {
      auc_class4: number;
      pr_auc_class4: number;
      brier_calibrated: number;
      ece15_calibrated: number;
      n_holdout_test: number;
      n_holdout_unseen_rescuers: number;
    };
    significance_vs_direct_16f_rescuer_clustered: { mean_delta_auc: number; p_value_one_sided: number };
    ablation_canvas12_vs_16f_rescuer_clustered: { mean_delta_auc: number; p_value_one_sided: number };
  };
  pawpularity_v2_benchmark: {
    n_total: number;
    baseline_mean_rmse: number;
    models: Record<string, Paw2Model>;
  };
}
interface CurveCell { n: number; rate_over_100d: number | null }
interface CurveRow {
  bucket?: string;
  label?: string;
  procedures_done?: number;
  all: CurveCell;
  cats: CurveCell;
  dogs: CurveCell;
}
interface V2Malaysia {
  n_total: number;
  photo_saturation_curve: CurveRow[];
  medical_readiness_curve: CurveRow[];
  fee_cliff_curve: CurveRow[];
  coat_and_breed_bias: Record<string, { all: CurveCell; cats: CurveCell; dogs: CurveCell }>;
  malaysia_state_equity: {
    state_name: string;
    listings: number;
    pct_of_listings: number;
    rate_over_100d: number | null;
    pct_cats: number | null;
    income_median_rm: number | null;
  }[];
  subgroup_fairness_audit: {
    subgroup: string;
    n: number;
    base_rate_over_100d: number;
    auc: number;
    brier: number;
    ece15: number;
  }[];
}

const TOURNEY2_LABELS: Record<string, string> = {
  T1_LightGBM_Multimodal_v2: "LightGBM Multimodal v2",
  T2_XGBoost_Multimodal_v2: "XGBoost Multimodal v2",
  T3_CatBoost_Multimodal_v2: "CatBoost Multimodal v2",
  T4_NeuralMLP_Multimodal_v2: "Neural MLP Multimodal v2",
  T5_SuperTeacher_4Family_Ensemble: "Super-Teacher 4-Family Ensemble",
};

const PAW2_LABELS: Record<string, string> = {
  metadata_12_only_ridge: "12 binary photo flags only (Ridge)",
  browser_canvas12_only_gbdt: "Browser Canvas-12 only (GBDT)",
  student_mobilenet_v3_small_ridge: "MobileNetV3-Small frozen (GPU)",
  teacher_convnext_s_ridge: "ConvNeXt-Small frozen (GPU)",
  teacher_swin_s_ridge: "Swin-Small frozen (GPU)",
  teacher_dinov2_base_ridge: "DINOv2-Base frozen (GPU)",
  teacher_siglip_base_ridge: "SigLIP-Base frozen (GPU)",
  teacher_4backbone_super_ensemble: "4-Backbone super-ensemble (GPU)",
  teacher_4backbone_stacked_ridge: "4-Backbone stacked ridge — nested CV [R]",
  distilled_canvas12_photo_coach: "Distilled Canvas-12 photo coach (browser)",
};

const COAT_LABELS: Record<string, string> = {
  black_coat_primary: "Black coat (primary)",
  non_black_primary: "Non-black coat",
  mixed_kampung_breed: "Mixed / kampung breed",
  named_single_breed: "Named single breed",
};

const MODEL_LABELS: Record<string, string> = {
  gemini_2_5_flash_lite_batch: "Gemini 2.5 Flash-Lite (batch)",
  gemini_2_5_flash_lite_std: "Gemini 2.5 Flash-Lite (std)",
  gemini_3_1_flash_lite: "Gemini 3.1 Flash-Lite",
  gemini_3_5_flash_lite: "Gemini 3.5 Flash-Lite",
  gemini_2_5_flash_std: "Gemini 2.5 Flash (std)",
  claude_haiku_5_5: "Claude Haiku 5.5",
  claude_haiku_4_5: "Claude Haiku 4.5",
  claude_sonnet_5_6: "Claude Sonnet 5.6",
};

const STATE_LABELS: Record<string, string> = {
  "Species: Cat": "Cat", "Species: Dog": "Dog",
  "Age: Kitten/Puppy (<6m)": "Kitten / puppy (<6 m)",
  "Age: Young (6m-2y)": "Young (6 m – 2 y)",
  "Age: Adult/Senior (2y+)": "Adult / senior (2 y+)",
  "Fee: Free (RM 0)": "Free adoption (RM 0)",
  "Fee: Paid (>RM 0)": "Paid adoption (> RM 0)",
  "Geo: Klang Valley (Selangor/KL)": "Klang Valley (Selangor + KL)",
  "Geo: Outside Klang Valley": "Outside Klang Valley",
};

type SubTab = "ds" | "my" | "cost" | "sim";
const SUB_TABS: { key: SubTab; labelKey: string }[] = [
  { key: "ds", labelKey: "impact.tab.ds" },
  { key: "my", labelKey: "impact.tab.my" },
  { key: "cost", labelKey: "impact.tab.cost" },
  { key: "sim", labelKey: "impact.tab.sim" },
];

export default function ImpactTab({ t }: Props) {
  const [cost, setCost] = useState<CostReport | null>(null);
  const [mc, setMc] = useState<McReport | null>(null);
  const [bot, setBot] = useState<BotReport | null>(null);
  const [shield, setShield] = useState<ShieldReport | null>(null);
  const [v2t, setV2t] = useState<V2TournamentReport | null>(null);
  const [v2m, setV2m] = useState<V2Malaysia | null>(null);
  const [sub, setSub] = useState<SubTab>("ds");

  useEffect(() => {
    Promise.all([
      fetchJson<CostReport>("/reports/unit_economics_table.json"),
      fetchJson<McReport>("/reports/fundraising_mc.json"),
      fetchJson<BotReport>("/reports/bot_benchmark.json"),
      fetchJson<ShieldReport>("/reports/photo_shield_benchmark.json"),
      fetchJson<V2TournamentReport>("/artifacts/v2_tournament_report.json"),
      fetchJson<V2Malaysia>("/artifacts/v2_malaysia_discoveries.json"),
    ])
      .then(([c, m, b, s, t2, m2]) => {
        setCost(c); setMc(m); setBot(b); setShield(s); setV2t(t2); setV2m(m2);
      })
      .catch(() => { /* reports missing -> sections stay empty */ });
  }, []);

  // Top KPI strip (values straight from the v2 [R] artifacts).
  const kpis = useMemo(() => {
    if (!v2t) return null;
    const w = v2t.winning_browser_student;
    const m = w.nested_5fold_cv_metrics ?? w.metrics;
    const paw = v2t.pawpularity_v2_benchmark.models["teacher_4backbone_stacked_ridge"];
    return [
      { label: t("impact.kpi.auc"), value: m ? m.auc_class4.toFixed(4) : "—" },
      { label: t("impact.kpi.kb"), value: `${w.artifact_kb.toFixed(1)} KB` },
      { label: t("impact.kpi.ece"), value: m ? m.ece15_calibrated.toFixed(4) : "—" },
      { label: t("impact.kpi.paw"), value: paw ? paw.rmse_no_overlap_2019.toFixed(2) : "—" },
    ];
  }, [v2t, t]);

  const teacherAuc = v2t
    ? Math.max(...v2t.teacher_tournament.map((r) => r.auc_class4))
    : 0.78816;

  return (
    <div className="impact">
      <div className="impact-kpi statgrid">
        {(kpis ?? Array.from({ length: 4 }, () => null)).map((k, i) =>
          k ? (
            <div className="stat card" key={k.label}>
              <div className="stat__label">{k.label}</div>
              <div className="stat__value num">{k.value}</div>
            </div>
          ) : (
            <div className="stat card" key={i} aria-hidden="true" />
          )
        )}
      </div>

      <div className="subtabs" role="tablist" aria-label="impact sections">
        {SUB_TABS.map((st) => (
          <button
            key={st.key}
            role="tab"
            aria-selected={sub === st.key}
            className={sub === st.key ? "subtab is-active" : "subtab"}
            onClick={() => setSub(st.key)}
          >
            {t(st.labelKey)}
          </button>
        ))}
      </div>

      {sub === "ds" && (
        <section className="card">
          <h2>🧪 {t("impact.tab.ds")}</h2>
          <p className="meta-line">{t("impact.v2.tag")}</p>

          {v2t && (
            <>
              <h3 style={{ marginTop: 14 }}>{t("impact.chart.pareto")}</h3>
              <ParetoChart
                t={t}
                rows={v2t.distillation_pareto_frontier}
                winnerName={v2t.winning_browser_student.name}
                teacherAuc={teacherAuc}
              />

              <h3 style={{ marginTop: 18 }}>{t("impact.v2.tourney")}</h3>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>{t("impact.v2.variant")}</th>
                      <th>{t("impact.real.auc")}</th>
                      <th>{t("impact.real.prauc")}</th>
                      <th>{t("impact.real.brier")}</th>
                      <th>{t("impact.real.ece")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {v2t.teacher_tournament.map((r) => (
                      <tr key={r.variant} className={r.variant.startsWith("T5") ? "is-highlight" : undefined}>
                        <td>
                          {TOURNEY2_LABELS[r.variant] ?? r.variant}
                          {r.qwk_5class_train_hist !== undefined && (
                            <span className="meta-line"> · QWK {r.qwk_5class_train_hist.toFixed(4)}</span>
                          )}
                        </td>
                        <td className="num nowrap">{r.auc_class4.toFixed(4)}</td>
                        <td className="num nowrap">{r.pr_auc_class4.toFixed(4)}</td>
                        <td className="num nowrap">{r.brier_calibrated.toFixed(4)}</td>
                        <td className="num nowrap">{r.ece15_calibrated.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <h3 style={{ marginTop: 18 }}>{t("impact.v2.paw")}</h3>
              <p className="meta-line">{t("impact.v2.paw_note")}</p>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>{t("impact.v2.variant")}</th>
                      <th>{t("impact.v2.rmse_all")}</th>
                      <th>{t("impact.v2.rmse_unseen")}</th>
                      <th>{t("impact.v2.spearman")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(v2t.pawpularity_v2_benchmark.models)
                      .sort((a, b) => a[1].rmse_no_overlap_2019 - b[1].rmse_no_overlap_2019)
                      .map(([k, v]) => (
                        <tr key={k} className={k === "teacher_4backbone_stacked_ridge" ? "is-highlight" : undefined}>
                          <td>{PAW2_LABELS[k] ?? k.replaceAll("_", " ")}</td>
                          <td className="num nowrap">{v.rmse_all.toFixed(2)}</td>
                          <td className="num nowrap">{v.rmse_no_overlap_2019.toFixed(2)}</td>
                          <td className="num nowrap">{v.spearman_unseen !== undefined ? v.spearman_unseen.toFixed(3) : "—"}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>

              {v2m && (
                <>
                  <h3 style={{ marginTop: 18 }}>{t("impact.v2.fairness")}</h3>
                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>{t("impact.v2.variant")}</th>
                          <th>{t("impact.v2.n")}</th>
                          <th>{t("impact.v2.base_rate")}</th>
                          <th>{t("impact.real.auc")}</th>
                          <th>{t("impact.real.brier")}</th>
                          <th>{t("impact.v2.ece")}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {v2m.subgroup_fairness_audit.map((s) => (
                          <tr key={s.subgroup}>
                            <td>{STATE_LABELS[s.subgroup] ?? s.subgroup}</td>
                            <td className="num nowrap">{s.n.toLocaleString("en-MY")}</td>
                            <td className="num nowrap">{pc(s.base_rate_over_100d)}</td>
                            <td className="num nowrap">{s.auc.toFixed(4)}</td>
                            <td className="num nowrap">{s.brier.toFixed(4)}</td>
                            <td className="num nowrap">{s.ece15.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <p className="callout callout--amber" style={{ marginTop: 8 }}>{t("impact.v2.pareto_note")}</p>
                </>
              )}
            </>
          )}
        </section>
      )}

      {sub === "my" && (
        <section className="card">
          <h2>{t("impact.tab.my")}</h2>
          {v2m ? <MalaysiaExplorer t={t} m={v2m} /> : <p className="meta-line">—</p>}
        </section>
      )}

      {sub === "cost" && (
        <section className="card">
          <h2>💸 {t("impact.tab.cost")}</h2>
          <p className="meta-line">{t("rails.fee_note_2026")}</p>
          {cost && <CostComparator t={t} cost={cost} />}
          <RailsComparator t={t} />
        </section>
      )}

      {sub === "sim" && (
        <>
          <section className="card">
            <h2>🎲 {t("impact.mc.title")}</h2>
            <span className="tag">[S]</span>
            <p className="meta-line">{t("impact.mc.tag")}</p>
            {mc && (
              <>
                <h3>{t("impact.mc.mobile")}</h3>
                <MCRow t={t} p10={mc.mobile_campaign_8pct.net_rm_p10_pessimist} p50={mc.mobile_campaign_8pct.net_rm_p50_base} p90={mc.mobile_campaign_8pct.net_rm_p90_optimist} />
                <h3 style={{ marginTop: 16 }}>{t("impact.mc.welfare")}</h3>
                <MCRow t={t} p10={mc.welfare_control_5pct.net_rm_p10_pessimist} p50={mc.welfare_control_5pct.net_rm_p50_base} p90={mc.welfare_control_5pct.net_rm_p90_optimist} />
                <h3 style={{ marginTop: 20 }}>{t("impact.mc.tornado")}</h3>
                <Tornado t={t} rows={mc.tornado_mobile.filter((r) => r.param !== "__base_p50_rm__")} />
              </>
            )}
          </section>

          <section className="card">
            <h2>🤖 {t("impact.bot.title")}</h2>
            <span className="tag">[S]</span>
            <p className="meta-line">{t("impact.bot.tag")}</p>
            {bot && (
              <>
                <p className="meta-line">
                  {t("impact.bot.n", { n_train: bot.n_train_events.toLocaleString("en-MY"), n_test: bot.n_test_events.toLocaleString("en-MY"), frac: `${(bot.test_bot_frac * 100).toFixed(1)}%` })}
                </p>
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>{t("impact.bot.model")}</th><th>{t("impact.bot.auroc")}</th><th>{t("impact.bot.pr_auc")}</th>
                        <th>{t("impact.bot.tpr1")}</th><th>{t("impact.bot.tpr5")}</th>
                      </tr>
                    </thead>
                    <tbody>
                      <BotRow name={t("impact.bot.baseline")} m={bot.baseline_wallet_count} />
                      <BotRow name={t("impact.bot.iforest")} m={bot.isolation_forest} />
                      <BotRow name={t("impact.bot.gbdt")} m={bot.gbdt_cross_family} highlight />
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </section>

          <section className="card">
            <h2>🖼 {t("impact.shield.title")}</h2>
            <span className="tag">[R-Oxford]</span>
            <p className="meta-line">{t("impact.shield.tag")}</p>
            {shield && (
              <>
                <div className="statgrid">
                  <div className="stat"><div className="stat__label">{t("impact.shield.auroc")}</div><div className="stat__value num">{shield.auroc.toFixed(2)}</div></div>
                  <div className="stat"><div className="stat__label">{t("impact.shield.f1")}</div><div className="stat__value num">{shield.optimal_f1.toFixed(2)}</div></div>
                  <div className="stat"><div className="stat__label">{t("impact.shield.pairs")}</div><div className="stat__value num">{shield.n_positive_pairs.toLocaleString("en-MY")}</div></div>
                  <div className="stat"><div className="stat__label">{t("impact.shield.npairs")}</div><div className="stat__value num">{shield.n_negative_pairs.toLocaleString("en-MY")}</div></div>
                </div>
                <p className="meta-line" style={{ marginTop: 10 }}>
                  {t("impact.shield.detail", { max: shield.positive_hamming_max, min: shield.negative_hamming_min })}
                </p>
              </>
            )}
          </section>
        </>
      )}

      <section className="card">
        <h2>📜 {t("impact.privacy.title")}</h2>
        <p style={{ maxWidth: "80ch" }}>{t("impact.privacy.body")}</p>
        <p className="meta-line">{t("impact.privacy.identity")} · Apache-2.0 · OpenDOSM CC BY 4.0 · Oxford-IIIT CC BY-SA 4.0 (Parkhi et al. 2012)</p>
      </section>
    </div>
  );
}

const MAU_STEPS = [1000, 5000, 10000, 25000, 50000, 100000];

function CostComparator({ t, cost }: { t: TFunc; cost: CostReport }) {
  const [mauIdx, setMauIdx] = useState(2); // 10,000 MAU default
  const [modelKey, setModelKey] = useState("claude_haiku_4_5");
  const mau = MAU_STEPS[mauIdx] ?? 10000;
  const model = cost.scenario_a_models[modelKey];
  const perThousand = model?.usd_per_1k_analyses ?? 0;
  const analyses = mau * cost.usage_hypothesis.analyses_per_mau_per_month;
  const aMonth = (perThousand * analyses) / 1000;
  const aYear = aMonth * 12;
  const breakEven = cost.break_even_mau_vs_edge_5usd[modelKey];
  const fmtMau = `${(mau / 1000).toLocaleString("en-MY")}k`;
  return (
    <div>
      <div className="slider-row">
        <label className="field">
          {t("impact.cost.mau")}: <strong>{fmtMau}</strong> ({mau.toLocaleString("en-MY")})
          <input
            type="range"
            min={0}
            max={MAU_STEPS.length - 1}
            step={1}
            value={mauIdx}
            onChange={(e) => setMauIdx(Number(e.target.value))}
          />
        </label>
        <div className="progress-label" aria-hidden="true">
          {MAU_STEPS.map((m) => (
            <span key={m}>{m / 1000}k</span>
          ))}
        </div>
      </div>
      <div className="field" style={{ maxWidth: 340 }}>
        {t("impact.cost.model")}
        <select value={modelKey} onChange={(e) => setModelKey(e.target.value)}>
          {Object.keys(cost.scenario_a_models).map((k) => (
            <option key={k} value={k}>{MODEL_LABELS[k] ?? k}</option>
          ))}
        </select>
      </div>
      <div className="statgrid" style={{ marginTop: 14 }}>
        <div className="stat"><div className="stat__label">{t("impact.cost.a_month")}</div><div className="stat__value num">${aMonth.toLocaleString("en-MY", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</div></div>
        <div className="stat"><div className="stat__label">{t("impact.cost.b_month")}</div><div className="stat__value num" style={{ color: "var(--green)" }}>$0.00</div></div>
        <div className="stat"><div className="stat__label">{t("impact.cost.a_year")}</div><div className="stat__value num">${Math.round(aYear).toLocaleString("en-MY")}</div></div>
        <div className="stat"><div className="stat__label">{t("impact.cost.saving_year")}</div><div className="stat__value num" style={{ color: "var(--green)" }}>${Math.round(aYear).toLocaleString("en-MY")}</div></div>
        <div className="stat"><div className="stat__label">{t("impact.cost.breakeven")}</div><div className="stat__value num">{breakEven ? Math.round(breakEven).toLocaleString("en-MY") : "—"} MAU</div></div>
      </div>
      <p className="meta-line" style={{ marginTop: 10 }}>{t("impact.cost.breakeven_note")}</p>
      <p className="meta-line">{t("impact.cost.free_tier")}</p>
    </div>
  );
}

// Malaysian payment rails: what each RM 25 gift loses to fees, visual bars.
function RailsComparator({ t }: { t: TFunc }) {
  const amount = 25;
  const rows = RAILS.map((r) => {
    const f = railFee(r, amount);
    return { rail: r.rail, fee: f, pct: (f / amount) * 100 };
  }).sort((a, b) => a.fee - b.fee);
  const maxFee = Math.max(...rows.map((r) => r.fee), 1e-9);
  return (
    <div style={{ marginTop: 22 }}>
      <h3>🛤 {t("impact.rails.title")}</h3>
      {rows.map((r) => (
        <div className="hbar-row" key={r.rail}>
          <span style={{ overflow: "hidden", textOverflow: "ellipsis" }} title={t(`rail.${r.rail}`)}>
            {t(`rail.${r.rail}`)}
          </span>
          <div className="hbar-track">
            <div
              className="hbar-fill"
              style={{
                width: `${Math.max((r.fee / maxFee) * 98, 1.5)}%`,
                background:
                  r.fee === 0
                    ? "linear-gradient(90deg, var(--emerald), var(--green))"
                    : "linear-gradient(90deg, #f59e0b, #d97706)",
              }}
            />
          </div>
          <span className="num" style={{ textAlign: "right" }}>
            {r.fee === 0 ? t("impact.rails.free") : `${fmtRM(r.fee)} · ${r.pct.toFixed(1)}%`}
          </span>
        </div>
      ))}
    </div>
  );
}

function MCRow({ t, p10, p50, p90 }: { t: TFunc; p10: number; p50: number; p90: number }) {
  return (
    <div className="statgrid">
      <div className="stat"><div className="stat__label">{t("impact.mc.p10")}</div><div className="stat__value num">RM {Math.round(p10).toLocaleString("en-MY")}</div></div>
      <div className="stat"><div className="stat__label">{t("impact.mc.p50")}</div><div className="stat__value num" style={{ color: "var(--green)" }}>RM {Math.round(p50).toLocaleString("en-MY")}</div></div>
      <div className="stat"><div className="stat__label">{t("impact.mc.p90")}</div><div className="stat__value num">RM {Math.round(p90).toLocaleString("en-MY")}</div></div>
    </div>
  );
}

function Tornado({ t, rows }: { t: TFunc; rows: { param: string; low_p50_rm?: number; high_p50_rm?: number; swing_rm: number }[] }) {
  const sorted = rows.slice().sort((a, b) => b.swing_rm - a.swing_rm);
  const maxSwing = Math.max(...sorted.map((r) => r.swing_rm), 1);
  return (
    <div>
      {sorted.map((r) => {
        const key = `impact.tornado.${r.param}`;
        const label = t(key) === key ? r.param.replaceAll("_", " ") : t(key);
        return (
          <div className="hbar-row" key={r.param}>
            <span style={{ overflow: "hidden", textOverflow: "ellipsis" }} title={label}>{label}</span>
            <div className="hbar-track">
              <div className="hbar-fill" style={{ width: `${(r.swing_rm / maxSwing) * 98}%` }} />
            </div>
            <span className="num" style={{ textAlign: "right" }}>RM {Math.round(r.swing_rm).toLocaleString("en-MY")}</span>
          </div>
        );
      })}
    </div>
  );
}

function BotRow({ name, m, highlight }: {
  name: string;
  m: { auroc: number; pr_auc: number; tpr_at_fpr_1pct: number; tpr_at_fpr_5pct: number };
  highlight?: boolean;
}) {
  return (
    <tr className={highlight ? "is-highlight" : undefined}>
      <td>{name}</td>
      <td className="num nowrap">{m.auroc.toFixed(3)}</td>
      <td className="num nowrap">{m.pr_auc.toFixed(3)}</td>
      <td className="num nowrap">{(m.tpr_at_fpr_1pct * 100).toFixed(1)}%</td>
      <td className="num nowrap">{(m.tpr_at_fpr_5pct * 100).toFixed(1)}%</td>
    </tr>
  );
}

const pc = (x: number | null | undefined): string =>
  x === null || x === undefined ? "—" : `${(x * 100).toFixed(1)}%`;

function MalaysiaExplorer({ t, m }: { t: TFunc; m: V2Malaysia }) {
  const kvShare = m.malaysia_state_equity
    .filter((s) => s.state_name === "Selangor" || s.state_name === "Kuala Lumpur")
    .reduce((acc, s) => acc + (s.pct_of_listings ?? 0), 0);
  const kvFair = m.subgroup_fairness_audit.find((s) => s.subgroup === "Geo: Klang Valley (Selangor/KL)");
  const outFair = m.subgroup_fairness_audit.find((s) => s.subgroup === "Geo: Outside Klang Valley");

  // 4 highlighted findings — values always read from the [R] artifact.
  const kampung = m.coat_and_breed_bias["mixed_kampung_breed"]?.dogs.rate_over_100d;
  const named = m.coat_and_breed_bias["named_single_breed"]?.dogs.rate_over_100d;
  const blackCat = m.coat_and_breed_bias["black_coat_primary"]?.cats.rate_over_100d;
  const nonBlackCat = m.coat_and_breed_bias["non_black_primary"]?.cats.rate_over_100d;
  const feeCliff = m.fee_cliff_curve.find((r) => r.bucket === "RM 51-150")?.dogs.rate_over_100d;
  const medFull = m.medical_readiness_curve.find((r) => r.procedures_done === 3)?.all.rate_over_100d;
  const medPartial = m.medical_readiness_curve.find((r) => r.procedures_done === 1)?.all.rate_over_100d;

  const findings = [
    {
      title: t("impact.find.kampung"),
      body: t("impact.find.kampung_body", { a: pc(kampung), b: pc(named) }),
      color: "var(--accent)",
    },
    {
      title: t("impact.find.black"),
      body: t("impact.find.black_body", { a: pc(blackCat), b: pc(nonBlackCat) }),
      color: "var(--ink)",
    },
    {
      title: t("impact.find.feecliff"),
      body: t("impact.find.feecliff_body", { a: pc(feeCliff) }),
      color: "var(--red)",
    },
    {
      title: t("impact.find.simpson"),
      body: t("impact.find.simpson_body", { a: pc(medFull), b: pc(medPartial) }),
      color: "var(--navy)",
    },
  ];

  return (
    <>
      <span className="tag">[R] {m.n_total.toLocaleString("en-MY")} {t("impact.v2.listings")}</span>
      <div className="statgrid" style={{ margin: "10px 0" }}>
        <div className="stat">
          <div className="stat__label">Selangor + KL · {kvShare.toFixed(1)}% ({t("impact.v2.listings")})</div>
          <div className="stat__value num">{kvFair ? pc(kvFair.base_rate_over_100d) : "—"} vs {outFair ? pc(outFair.base_rate_over_100d) : "—"}</div>
        </div>
        <div className="stat">
          <div className="stat__label">{t("impact.v2.n")}</div>
          <div className="stat__value num">{m.n_total.toLocaleString("en-MY")}</div>
        </div>
      </div>

      <h4 style={{ marginTop: 12 }}>{t("impact.chart.sat")}</h4>
      <SaturationChart t={t} rows={m.photo_saturation_curve} />

      <h4 style={{ marginTop: 18 }}>{t("impact.chart.states")}</h4>
      <StateEquityChart states={m.malaysia_state_equity} />

      <div className="findings-grid">
        {findings.map((f) => (
          <div className="finding-card" key={f.title} style={{ borderTopColor: f.color }}>
            <div className="finding-card__title">{f.title}</div>
            <p className="meta-line" style={{ margin: 0 }}>{f.body}</p>
          </div>
        ))}
      </div>

      <h4 style={{ marginTop: 18 }}>{t("impact.v2.medical")}</h4>
      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>{t("impact.v2.variant")}</th>
              <th>{t("impact.v2.n")}</th>
              <th>{t("impact.v2.pct_100d")}</th>
              <th>🐱</th>
              <th>🐶</th>
            </tr>
          </thead>
          <tbody>
            {m.medical_readiness_curve.map((r) => (
              <tr key={r.label}>
                <td>{r.label}</td>
                <td className="num nowrap">{r.all.n.toLocaleString("en-MY")}</td>
                <td className="num nowrap">{pc(r.all.rate_over_100d)}</td>
                <td className="num nowrap">{pc(r.cats.rate_over_100d)}</td>
                <td className="num nowrap">{pc(r.dogs.rate_over_100d)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="meta-line">{t("impact.v2.medical_note")}</p>

      <h4 style={{ marginTop: 14 }}>{t("impact.v2.fee")}</h4>
      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>{t("impact.v2.variant")}</th>
              <th>{t("impact.v2.n")}</th>
              <th>{t("impact.v2.pct_100d")}</th>
              <th>🐱</th>
              <th>🐶</th>
            </tr>
          </thead>
          <tbody>
            {m.fee_cliff_curve.map((r) => (
              <tr key={r.bucket} className={r.bucket === "RM 51-150" ? "is-highlight" : undefined}>
                <td>{r.bucket}</td>
                <td className="num nowrap">{r.all.n.toLocaleString("en-MY")}</td>
                <td className="num nowrap">{pc(r.all.rate_over_100d)}</td>
                <td className="num nowrap">{pc(r.cats.rate_over_100d)}</td>
                <td className="num nowrap">{pc(r.dogs.rate_over_100d)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h4 style={{ marginTop: 14 }}>{t("impact.v2.equity")}</h4>
      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>{t("impact.v2.variant")}</th>
              <th>{t("impact.v2.n")}</th>
              <th>{t("impact.v2.pct_100d")}</th>
              <th>🐱</th>
              <th>🐶</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(m.coat_and_breed_bias).map(([k, v]) => (
              <tr key={k}>
                <td>{COAT_LABELS[k] ?? k.replaceAll("_", " ")}</td>
                <td className="num nowrap">{v.all.n.toLocaleString("en-MY")}</td>
                <td className="num nowrap">{pc(v.all.rate_over_100d)}</td>
                <td className="num nowrap">{pc(v.cats.rate_over_100d)}</td>
                <td className="num nowrap">{pc(v.dogs.rate_over_100d)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export async function modelForTests(): Promise<VetModel> {
  return getArtModel();
}
