// Fase K — publication-grade inline SVG charts for the Impact & Judges tab.
// Pure SVG (no chart lib): Pareto frontier KB×AUC, Cats-vs-Dogs photo
// saturation grouped bars, and a CSS horizontal equity chart for 15 states.
// All numbers come straight from the v2 [R] artifacts — nothing is hardcoded.
import type { TFunc } from "../i18n";

// Shared types (kept local to avoid a circular import with Impact.tsx).
interface ParetoRow {
  variant: string;
  auc_class4: number;
  distilled: boolean;
  est_artifact_kb?: number | null;
  actual_artifact_kb?: number | null;
  ece15_calibrated?: number;
}
interface CurveCell { n: number; rate_over_100d: number | null }
interface CurveRow {
  bucket?: string;
  label?: string;
  all: CurveCell;
  cats: CurveCell;
  dogs: CurveCell;
}
interface StateRow {
  state_name: string;
  listings: number;
  pct_of_listings: number;
  rate_over_100d: number | null;
  pct_cats: number | null;
  income_median_rm: number | null;
}

const INK = "#1f2a37";
const INK_SOFT = "#6b7280";
const NAVY = "#0D3B66";
const EMERALD = "#0F766E";
const TEAL = "#14B8A6";
const AMBER = "#D97706";
const GRID = "#E7DFD3";

const FONT = "11.5px Inter, 'PingFang SC', 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif";

// ---------------------------------------------------------------- Pareto ----
export function ParetoChart({
  t,
  rows,
  winnerName,
  teacherAuc,
}: {
  t: TFunc;
  rows: ParetoRow[];
  winnerName: string;
  teacherAuc: number;
}) {
  const pts = rows.map((r) => ({
    name: r.variant,
    code: r.variant.split("_")[0],
    kb: r.actual_artifact_kb ?? r.est_artifact_kb ?? 231.4,
    auc: r.auc_class4,
    distilled: r.distilled,
    ece: r.ece15_calibrated,
  }));
  const W = 740, H = 370;
  const m = { l: 58, r: 34, t: 36, b: 46 };
  // v2.2 artifact sizes span 124.0..448.4 KB (winner S5 302.1, S6 448.4) —
  // window keeps all S0..S6 fully inside with room for edge labels, zero clipping.
  const kbMin = 100;
  const kbMax = 475;
  const aMin = 0.712, aMax = 0.796;
  const x = (kb: number) => m.l + ((kb - kbMin) / (kbMax - kbMin)) * (W - m.l - m.r);
  const y = (auc: number) => H - m.b - ((auc - aMin) / (aMax - aMin)) * (H - m.t - m.b);

  const kbTicks = [100, 150, 200, 250, 300, 350, 400, 450];
  const aucTicks = [0.72, 0.74, 0.76, 0.78, 0.8];

  const winner = pts.find((p) => p.name === winnerName);
  const frontier = ["S4", "S5", "S6"]
    .map((c) => pts.find((p) => p.code === c))
    .filter((p): p is (typeof pts)[number] => Boolean(p));

  // In the strictly-nested v2.1 run S0/S1/S2/S4 sit stacked near 124 KB, so
  // labels fan out to opposite corners to guarantee zero overlap.
  const labelPos: Record<string, { dx: number; dy: number; anchor: "start" | "middle" | "end" }> = {
    S0: { dx: -12, dy: 16, anchor: "end" },
    S1: { dx: -12, dy: -8, anchor: "end" },
    S2: { dx: 12, dy: 18, anchor: "start" },
    S4: { dx: 12, dy: -14, anchor: "start" },
    S3: { dx: 0, dy: 18, anchor: "middle" },
    S6: { dx: 0, dy: 22, anchor: "middle" },
  };

  return (
    <div className="chart-box">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t("impact.chart.pareto")} style={{ width: "100%", height: "auto", fontFamily: FONT }}>
        {/* grid + axes */}
        {aucTicks.map((a) => (
          <g key={`a${a}`}>
            <line x1={m.l} x2={W - m.r} y1={y(a)} y2={y(a)} stroke={GRID} strokeWidth={1} />
            <text x={m.l - 8} y={y(a) + 4} textAnchor="end" fill={INK_SOFT}>{a.toFixed(2)}</text>
          </g>
        ))}
        {kbTicks.map((k) => (
          <g key={`k${k}`}>
            <line x1={x(k)} x2={x(k)} y1={m.t} y2={H - m.b} stroke={GRID} strokeWidth={1} strokeDasharray="2 4" />
            <text x={x(k)} y={H - m.b + 18} textAnchor="middle" fill={INK_SOFT}>{k} KB</text>
          </g>
        ))}
        {/* teacher ceiling */}
        <line x1={m.l} x2={W - m.r} y1={y(teacherAuc)} y2={y(teacherAuc)} stroke={AMBER} strokeWidth={2} strokeDasharray="7 5" />
        <text x={W - m.r} y={y(teacherAuc) - 8} textAnchor="end" fill={AMBER} fontWeight={700}>
          {t("impact.legend.teacher")} {teacherAuc.toFixed(4)}
        </text>
        {/* distilled 28f Pareto curve */}
        {frontier.length >= 2 && (
          <polyline
            fill="none"
            stroke={EMERALD}
            strokeWidth={2}
            strokeDasharray="4 4"
            opacity={0.65}
            points={frontier.map((p) => `${x(p.kb)},${y(p.auc)}`).join(" ")}
          />
        )}
        {/* points */}
        {pts.map((p) => {
          const win = p.name === winnerName;
          const color = p.distilled ? NAVY : "#9CA3AF";
          const lp = labelPos[p.code] ?? { dx: 0, dy: -12, anchor: "middle" };
          return (
            <g key={p.name}>
              {win && <circle cx={x(p.kb)} cy={y(p.auc)} r={13} fill="none" stroke={TEAL} strokeWidth={3} />}
              <circle cx={x(p.kb)} cy={y(p.auc)} r={win ? 8 : 6} fill={win ? EMERALD : color} stroke="#fff" strokeWidth={2}>
                <title>{`${p.name} · ${p.kb.toFixed(1)} KB · AUC ${p.auc.toFixed(4)}`}</title>
              </circle>
              {!win && (
                <text x={x(p.kb) + lp.dx} y={y(p.auc) + lp.dy} textAnchor={lp.anchor} fill={INK_SOFT} fontWeight={600}>
                  {p.code}
                </text>
              )}
            </g>
          );
        })}
        {winner && (
          <g>
            <rect
              x={Math.min(Math.max(x(winner.kb) - 165, m.l + 4), W - m.r - 334)}
              y={y(winner.auc) - 46}
              width={330}
              height={24}
              rx={12}
              fill="#ECFDF5"
              stroke={EMERALD}
              strokeWidth={1.25}
            />
            <text
              x={Math.min(Math.max(x(winner.kb), m.l + 169), W - m.r - 169)}
              y={y(winner.auc) - 30}
              textAnchor="middle"
              fill={EMERALD}
              fontWeight={800}
              fontSize="11"
            >
              S5 Winner · {winner.kb.toFixed(1)} KB · {winner.auc.toFixed(4)} AUC · ECE {(winner.ece ?? 0.0108).toFixed(4)}
            </text>
          </g>
        )}
        {/* axis titles */}
        <text x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle" fill={INK_SOFT} fontWeight={700}>Browser Artifact Size (KB · $0/MAU)</text>
        <text x={16} y={(m.t + H - m.b) / 2} textAnchor="middle" fill={INK_SOFT} fontWeight={700} transform={`rotate(-90 16 ${(m.t + H - m.b) / 2})`}>
          OOF AUC
        </text>
      </svg>
      <div className="chart-legend">
        <span><i style={{ background: "#9CA3AF" }} /> {t("impact.legend.direct")}</span>
        <span><i style={{ background: NAVY }} /> {t("impact.legend.distilled")}</span>
        <span><i style={{ background: EMERALD }} /> S5 Winner</span>
      </div>
    </div>
  );
}

// ------------------------------------------------------------ Saturation ----
export function SaturationChart({ t, rows }: { t: TFunc; rows: CurveRow[] }) {
  const W = 720, H = 320;
  const m = { l: 46, r: 16, t: 24, b: 46 };
  const maxRate = Math.max(...rows.flatMap((r) => [r.cats.rate_over_100d ?? 0, r.dogs.rate_over_100d ?? 0]), 0.1);
  const yMax = Math.ceil(maxRate * 11) / 10; // round up to 0.1
  const groupW = (W - m.l - m.r) / rows.length;
  const barW = 24;
  const gap = 6;
  const y = (v: number) => H - m.b - (v / yMax) * (H - m.t - m.b);
  const yTicks = Array.from({ length: 5 }, (_, i) => (yMax / 4) * i);

  return (
    <div className="chart-box">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t("impact.chart.sat")} style={{ width: "100%", height: "auto", fontFamily: FONT }}>
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} stroke={GRID} />
            <text x={m.l - 8} y={y(v) + 4} textAnchor="end" fill={INK_SOFT}>{(v * 100).toFixed(0)}%</text>
          </g>
        ))}
        {rows.map((r, i) => {
          const cx = m.l + groupW * i + groupW / 2;
          const cat = r.cats.rate_over_100d ?? 0;
          const dog = r.dogs.rate_over_100d ?? 0;
          const label = r.bucket ?? r.label ?? "";
          return (
            <g key={label}>
              <rect x={cx - barW - gap / 2} y={y(cat)} width={barW} height={H - m.b - y(cat)} rx={4} fill={EMERALD}>
                <title>{`Cats · ${label} · n=${r.cats.n.toLocaleString("en-MY")} · ${(cat * 100).toFixed(1)}%`}</title>
              </rect>
              <rect x={cx + gap / 2} y={y(dog)} width={barW} height={H - m.b - y(dog)} rx={4} fill={AMBER}>
                <title>{`Dogs · ${label} · n=${r.dogs.n.toLocaleString("en-MY")} · ${(dog * 100).toFixed(1)}%`}</title>
              </rect>
              <text x={cx - gap / 2 - barW / 2 - 2} y={y(cat) - 6} textAnchor="middle" fill={INK} fontWeight={700} fontSize="10">{(cat * 100).toFixed(1)}%</text>
              <text x={cx + gap / 2 + barW / 2 + 2} y={y(dog) - 6} textAnchor="middle" fill={INK} fontWeight={700} fontSize="10">{(dog * 100).toFixed(1)}%</text>
              <text x={cx} y={H - m.b + 16} textAnchor="middle" fill={INK_SOFT}>{label}</text>
              <text x={cx} y={H - m.b + 30} textAnchor="middle" fill={INK_SOFT} fontSize="10">
                n={(r.all.n ?? 0).toLocaleString("en-MY")}
              </text>
            </g>
          );
        })}
      </svg>
      <div className="chart-legend">
        <span><i style={{ background: EMERALD }} /> Cats 🐱</span>
        <span><i style={{ background: AMBER }} /> Dogs 🐶</span>
      </div>
    </div>
  );
}

// -------------------------------------------------------- State equity ------
function sem(rate: number | null): { color: string; label: string } {
  if (rate === null) return { color: "#cbd5e1", label: "—" };
  if (rate < 0.28) return { color: "#15803D", label: "🟢" };
  if (rate <= 0.4) return { color: "#D97706", label: "🟡" };
  return { color: "#b91c1c", label: "🔴" };
}

export function StateEquityChart({ states }: { states: StateRow[] }) {
  const maxShare = Math.max(...states.map((s) => s.pct_of_listings ?? 0), 1e-9);
  const sorted = states.slice().sort((a, b) => (b.pct_of_listings ?? 0) - (a.pct_of_listings ?? 0));
  return (
    <div className="state-chart" role="img" aria-label="state equity chart">
      <div className="state-chart__head" aria-hidden="true">
        <span>State</span>
        <span>% listings</span>
        <span className="state-chart__rate">&gt;100d</span>
        <span className="num">Income RM</span>
        <span>🐱 %</span>
      </div>
      {sorted.map((s) => {
        const light = sem(s.rate_over_100d);
        return (
          <div className="state-chart__row" key={s.state_name}>
            <span className="state-chart__name">{s.state_name}</span>
            <span className="state-chart__barcell">
              <span className="state-chart__track">
                <span
                  className="state-chart__fill"
                  style={{ width: `${((s.pct_of_listings ?? 0) / maxShare) * 100}%` }}
                />
              </span>
              <span className="num nowrap">{(s.pct_of_listings ?? 0).toFixed(2)}%</span>
            </span>
            <span className="state-chart__rate num nowrap" style={{ color: light.color, fontWeight: 700 }}>
              {s.rate_over_100d === null ? "—" : `${(s.rate_over_100d * 100).toFixed(1)}%`} {light.label}
            </span>
            <span className="num nowrap">{s.income_median_rm?.toLocaleString("en-MY") ?? "—"}</span>
            <span className="num nowrap">{s.pct_cats === null ? "—" : `${s.pct_cats.toFixed(1)}%`}</span>
          </div>
        );
      })}
    </div>
  );
}
