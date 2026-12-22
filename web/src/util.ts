// Small shared helpers for VetDana web. No external dependencies.
import type { StateContext } from "./types";

export function fmtRM(v: number, decimals = 2): string {
  return `RM ${v.toFixed(decimals).replace(/\B(?=(\d{3})+(?!\d))/g, ",")}`;
}

export function fmtUSD(v: number, decimals = 2): string {
  return `$${v.toFixed(decimals)}`;
}

export function fmtPct(v: number, decimals = 1): string {
  return `${v.toFixed(decimals)}%`;
}

export function riskSemiphore(prob: number | undefined): "high" | "medium" | "low" {
  if (prob === undefined) return "medium";
  if (prob <= 0.33) return "low";
  if (prob <= 0.66) return "medium";
  return "high";
}

export async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`fetch ${url}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

// RFC-4180 compliant CSV parser (handles quoted fields, embedded commas,
// escaped quotes "", and CRLF/LF newlines inside or between cells).
export function parseCsvRecords(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(field);
      field = "";
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = [];
    } else {
      field += ch;
    }
  }
  if (field !== "" || row.length > 0) {
    row.push(field);
    if (row.length > 1 || row[0] !== "") rows.push(row);
  }
  return rows;
}

// Parse the OpenDOSM CSV (15 states, CC BY 4.0).
export function parseStateCsv(text: string): StateContext[] {
  const records = parseCsvRecords(text);
  const out: StateContext[] = [];
  for (let i = 1; i < records.length; i++) {
    const cols = records[i];
    if (cols.length < 7) continue;
    out.push({
      state_name: cols[0].trim(),
      dosm_state_name: cols[1].trim(),
      population_thousands: parseFloat(cols[2]),
      income_median_rm: parseFloat(cols[5]),
    });
  }
  out.sort((a, b) => a.state_name.localeCompare(b.state_name));
  return out;
}

// Fee of a Malaysian rail for an amount, computed with the same rules as
// reports/unit_economics_table.json (which pins official price sheets).
export interface RailDef {
  rail: string;
  kind: "exempt" | "flat" | "pct";
  pct?: number;
  flat?: number;
}

export const RAILS: RailDef[] = [
  { rail: "duitnow_qr_bank_exempt", kind: "exempt" },
  { rail: "duitnow_qr_tng_0_50pct", kind: "pct", pct: 0.005 },
  { rail: "duitnow_qr_rhb_0_35pct", kind: "pct", pct: 0.0035 },
  { rail: "fpx_flat", kind: "flat", flat: 0.39 },
  { rail: "stripe_my_3pct_plus_rm1", kind: "pct", pct: 0.03, flat: 1.0 },
];

export function railFee(rail: RailDef, amount: number): number {
  if (rail.kind === "exempt") return 0;
  const pct = (rail.pct ?? 0) * amount;
  const flat = rail.flat ?? 0;
  return Math.round((pct + flat) * 10000) / 10000;
}

export function loadScriptFontGuardian() {
  // Reserved: the app ships with a system font stack only (no CDN fonts).
}
