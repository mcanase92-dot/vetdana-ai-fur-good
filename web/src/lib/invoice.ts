// Malaysian vet-invoice tariff bands + SHA-256 transparency proof logic.
// Pure module (no DOM) so vitest can cover it directly.
//
// HONESTY [S/REF]: the bands below are REFERENCE price ranges compiled from
// published Malaysian clinic price books — a sanity-check range for donors
// and rescuers, NOT a quote and NOT measured platform invoices.

export interface TariffItem {
  id: string;
  name: string;
  /** BM label (Bug 2 fix: trilingual select) */
  name_bm?: string;
  /** ZH label */
  name_zh?: string;
  lo: number;
  hi: number;
}

// Reference bands [S/REF] (RM)
export const MALAYSIAN_VET_TARIFF: TariffItem[] = [
  { id: "consulta", name: "Consultation (exam)", name_bm: "Konsultasi (pemeriksaan)", name_zh: "兽医初诊检查", lo: 30, hi: 60 },
  { id: "vaccine_fvrcp_dhpp", name: "Vaccine FVRCP / DHPP", lo: 45, hi: 80 },
  { id: "deworming", name: "Deworming", lo: 15, hi: 35 },
  { id: "neuter_cat", name: "Cat spay / neuter", lo: 120, hi: 250 },
  { id: "neuter_dog", name: "Dog spay / neuter", lo: 200, hi: 450 },
  { id: "cbc_panel", name: "CBC lab panel", lo: 90, hi: 180 },
  { id: "trauma_surgery", name: "Trauma surgery", lo: 450, hi: 1800 },
  { id: "hospital_day", name: "Hospitalization / day", lo: 60, hi: 150 },
];

/** Localized display label for a tariff band (falls back to the EN name). */
export function bandLabel(
  band: TariffItem,
  lang: "en" | "bm" | "zh"
): string {
  if (lang === "bm") return band.name_bm ?? band.name;
  if (lang === "zh") return band.name_zh ?? band.name;
  return band.name;
}

export interface InvoiceLine {
  key: string; // React key + stable id
  name: string;
  amount: number;
  tariffId: string | null; // null = custom item (no reference band)
}

export type LineStatus = "normal" | "above" | "outlier";

// Sanity heuristic [S/REF]: >1.5× band ceiling or <0.7× floor = outlier.
export function classifyLine(amount: number, tariffId: string | null): LineStatus | null {
  const band = tariffId ? MALAYSIAN_VET_TARIFF.find((t) => t.id === tariffId) : undefined;
  if (!band) return null; // custom item: honest "no reference band" state
  if (!Number.isFinite(amount) || amount < 0) return "outlier";
  if (amount > band.hi * 1.5 || amount < band.lo * 0.7) return "outlier";
  if (amount > band.hi) return "above";
  return "normal";
}

export function invoiceTotalRM(lines: InvoiceLine[]): number {
  const cents = lines.reduce((acc, l) => {
    const v = Number.isFinite(l.amount) ? Math.round(l.amount * 100) : 0;
    return acc + v;
  }, 0);
  return cents / 100;
}

/** Canonical, order-stable serialization binding invoice lines + pHash. */
export function canonicalInvoiceString(lines: InvoiceLine[], phash: string): string {
  const rows = [...lines]
    .sort((a, b) => {
      if (a.key !== b.key) return a.key < b.key ? -1 : 1;
      const an = a.name.trim().toLowerCase();
      const bn = b.name.trim().toLowerCase();
      if (an !== bn) return an < bn ? -1 : 1;
      const ac = Number.isFinite(a.amount) ? Math.round(a.amount * 100) : 0;
      const bc = Number.isFinite(b.amount) ? Math.round(b.amount * 100) : 0;
      return ac - bc;
    })
    .map((l) => {
      const cents = Number.isFinite(l.amount) ? Math.round(l.amount * 100) : 0;
      return `${l.name.trim().toLowerCase()}|${(cents / 100).toFixed(2)}`;
    });
  return `vetdana-invoice-v1\n${rows.join("\n")}\nphash:${(phash || "none").trim().toLowerCase()}`;
}

export async function sha256Hex(text: string): Promise<string> {
  const data = new TextEncoder().encode(text);
  const digest = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}
