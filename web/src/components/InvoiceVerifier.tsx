// Differentiator #2 — Malaysian Vet-Invoice Tariff & SHA-256 Transparency
// Verifier. Lets a rescuer (or a donor auditing a campaign) add real Malaysian
// clinic line items, marks each one against a HONEST [S/REF] reference band
// (Normal / Above band / Outlier), and binds the whole invoice plus the
// animal's photo pHash into a live SHA-256 "transparency proof" computed with
// crypto.subtle in the visitor's browser (0 KB network, nothing leaves the
// device). Pure logic + hash live in ../lib/invoice (vitest-covered).
import { useEffect, useMemo, useRef, useState } from "react";
import type { Lang } from "../types";
import type { TFunc } from "../i18n";
import {
  MALAYSIAN_VET_TARIFF,
  bandLabel,
  canonicalInvoiceString,
  classifyLine,
  invoiceTotalRM,
  sha256Hex,
  type InvoiceLine,
} from "../lib/invoice";

interface Props {
  t: TFunc;
  /** Active UI language — localizes the tariff select labels (Bug 2). */
  lang: Lang;
  /** pHash of the analyzed animal photo, if the intake has one yet. */
  phash?: string | null;
}

interface Row {
  key: number;
  tariffId: string; // "" = custom
  name: string;
  amount: string; // raw input string
}

let ROW_KEY = 1;

function mkRow(tariffId = "consulta"): Row {
  const band = MALAYSIAN_VET_TARIFF.find((b) => b.id === tariffId);
  return { key: ROW_KEY++, tariffId, name: band?.name ?? "", amount: "" };
}

const STATUS_CLASS: Record<string, string> = {
  normal: "callout--green",
  above: "callout--amber",
  outlier: "callout--red",
};

export default function InvoiceVerifier({ t, lang, phash }: Props) {
  const [rows, setRows] = useState<Row[]>([mkRow("consulta")]);
  const [proof, setProof] = useState<string>("");
  const seq = useRef(0);

  const lines: InvoiceLine[] = useMemo(
    () =>
      rows
        .filter((r) => r.name.trim() !== "" && r.amount.trim() !== "")
        .map((r) => ({
          key: String(r.key),
          name: r.name.trim(),
          amount: Number(r.amount),
          tariffId: r.tariffId || null,
        })),
    [rows]
  );

  const total = invoiceTotalRM(lines);
  const phashNorm = (phash || "").trim().toLowerCase() || "none";

  // Live SHA-256 proof — recomputed on every edit, in-browser only.
  useEffect(() => {
    const my = ++seq.current;
    if (lines.length === 0) {
      setProof("");
      return;
    }
    void sha256Hex(canonicalInvoiceString(lines, phashNorm)).then((h) => {
      if (seq.current === my) setProof(h);
    });
  }, [lines, phashNorm]);

  const setRow = (key: number, patch: Partial<Row>) =>
    setRows((rs) => rs.map((r) => (r.key === key ? { ...r, ...patch } : r)));

  return (
    <div className="panel" style={{ marginTop: 16 }}>
      <h3>🧾 {t("intake.invoice.title")}</h3>
      <p className="meta-line">{t("intake.invoice.tag")}</p>
      <table className="data-table" style={{ marginTop: 8 }}>
        <thead>
          <tr>
            <th>{t("intake.invoice.item")}</th>
            <th>{t("intake.invoice.amount")}</th>
            <th>{t("intake.invoice.band")}</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const band = MALAYSIAN_VET_TARIFF.find((b) => b.id === r.tariffId);
            const status =
              r.amount.trim() === "" ? null : classifyLine(Number(r.amount), r.tariffId || null);
            return (
              <tr key={r.key}>
                <td style={{ minWidth: 200 }}>
                  <select
                    value={r.tariffId}
                    onChange={(e) => {
                      const b = MALAYSIAN_VET_TARIFF.find((x) => x.id === e.target.value);
                      setRow(r.key, { tariffId: e.target.value, name: b?.name ?? "" });
                    }}
                  >
                    {MALAYSIAN_VET_TARIFF.map((b) => (
                      <option key={b.id} value={b.id}>
                        {bandLabel(b, lang)}
                      </option>
                    ))}
                    <option value="">{t("intake.invoice.custom")}</option>
                  </select>
                  {(!band || r.tariffId === "") && (
                    <input
                      style={{ marginTop: 4, width: "100%" }}
                      placeholder={t("intake.invoice.item")}
                      value={r.name}
                      onChange={(e) => setRow(r.key, { name: e.target.value })}
                    />
                  )}
                </td>
                <td>
                  <input
                    type="number"
                    min={0}
                    step="0.01"
                    style={{ width: 110 }}
                    value={r.amount}
                    onChange={(e) => setRow(r.key, { amount: e.target.value })}
                  />
                </td>
                <td>
                  {band ? (
                    <div>
                      <code>{`RM ${band.lo}–${band.hi}`}</code>
                      {status && (
                        <div className={`callout ${STATUS_CLASS[status]}`} style={{ marginTop: 4, padding: "2px 8px" }}>
                          {t(`intake.invoice.status.${status}`)}
                        </div>
                      )}
                    </div>
                  ) : (
                    <span className="meta-line">—</span>
                  )}
                </td>
                <td>
                  <button
                    className="btn btn--ghost"
                    onClick={() => setRows((rs) => rs.filter((x) => x.key !== r.key))}
                  >
                    ✕ {t("intake.invoice.remove")}
                  </button>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div style={{ display: "flex", gap: 10, alignItems: "center", marginTop: 8, flexWrap: "wrap" }}>
        <button
          className="btn btn--ghost"
          onClick={() => setRows((rs) => [...rs, mkRow(MALAYSIAN_VET_TARIFF[0].id)])}
        >
          + {t("intake.invoice.add")}
        </button>
        <strong>
          {t("intake.invoice.total")}: RM{" "}
          {total.toLocaleString("en-MY", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
        </strong>
      </div>
      <div className="callout callout--amber" style={{ marginTop: 12 }}>
        <strong>{t("intake.invoice.proof")}</strong>
        <p className="meta-line" style={{ margin: "4px 0" }}>{t("intake.invoice.proof_hint")}</p>
        <p className="meta-line" style={{ margin: "4px 0" }}>{t("intake.invoice.proof_scope")}</p>
        <div className="kv">
          <span>{t("intake.invoice.phash")}</span>
          <code>{phash ? phash : t("intake.invoice.phash_none")}</code>
        </div>
        <div className="kv" style={{ display: "block" }}>
          <code style={{ wordBreak: "break-all", fontSize: 12 }}>{proof || "—"}</code>
        </div>
      </div>
    </div>
  );
}
