// VetDana v2.4 — Anti-scam share card for WhatsApp / Telegram groups.
// 0 external libraries: the card is a single 720x900 <canvas> (photo, itemized
// bill, simulated DuitNow QR drawn from the invoice SHA-256, anti-theft pHash
// + SHA-256 seals) + pure text helpers from src/lib/share.ts.
import { useEffect, useMemo, useRef, useState } from "react";
import type { Campaign, Lang } from "../types";
import type { TFunc } from "../i18n";
import { canonicalInvoiceString, sha256Hex, type InvoiceLine } from "../lib/invoice";
import { buildAntiScamShareText, buildQrMatrixFromSha } from "../lib/share";

// Canonical mapping from a demo campaign invoice to hashed invoice lines.
// (The widget + tests use the exact same mapping, so the 64-hex seal matches.)
export function campaignInvoiceLines(campaign: Campaign): InvoiceLine[] {
  return campaign.invoice.lines.map((l, i) => ({
    key: `${i}:${l.line.trim().toLowerCase()}`,
    name: l.line,
    amount: l.line_total_rm,
    tariffId: null,
  }));
}

interface Props {
  t: TFunc;
  lang: Lang;
  campaign: Campaign;
  raisedPct: number;
}

export default function ShareInvoiceCard({ t, lang, campaign, raisedPct }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [sha, setSha] = useState("…");
  const [copied, setCopied] = useState(false);

  const title = lang === "bm" ? campaign.copy.title_bm : lang === "zh" ? campaign.copy.title_zh : campaign.copy.title_en;
  const raisedRm = (Math.min(Math.max(raisedPct, 0), 100) / 100) * campaign.goal_rm;

  useEffect(() => {
    let alive = true;
    const lines = campaignInvoiceLines(campaign);
    sha256Hex(canonicalInvoiceString(lines, campaign.photo.phash || ""))
      .then((h) => {
        if (alive) setSha(h);
      })
      .catch(() => {
        if (alive) setSha("");
      });
    return () => {
      alive = false;
    };
  }, [campaign]);

  const shareText = useMemo(
    () =>
      buildAntiScamShareText({
        lang,
        title,
        clinicName: campaign.clinic.name,
        invoiceId: campaign.invoice.invoice_id,
        raisedRm,
        goalRm: campaign.goal_rm,
        sha256: sha,
        shareUrl: typeof window !== "undefined" ? window.location.href : "",
      }),
    [lang, title, campaign, raisedRm, sha]
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    let cancelled = false;
    const paint = (photo: HTMLImageElement | null) => {
      if (!cancelled) drawCard(ctx, { campaign, title, raisedRm, sha, lang, photo });
    };
    paint(null);
    const img = new Image();
    img.onload = () => paint(img);
    img.src = `/img/oxford/${campaign.photo.file}`;
    return () => {
      cancelled = true;
    };
  }, [campaign, title, raisedRm, sha, lang]);

  const download = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `vetdana-${campaign.campaign_id.toLowerCase()}-anti-scam-card.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    }, "image/png");
  };

  const copy = () => {
    const done = () => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    };
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(shareText).then(done, fallbackCopy);
      } else {
        fallbackCopy();
      }
    } catch {
      fallbackCopy();
    }
    function fallbackCopy() {
      try {
        const ta = document.createElement("textarea");
        ta.value = shareText;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      } catch {
        /* simulated demo: clipboard is best-effort */
      }
      done();
    }
  };

  const wa = `https://wa.me/?text=${encodeURIComponent(shareText)}`;
  const tg = `https://t.me/share/url?url=${encodeURIComponent(
    typeof window !== "undefined" ? window.location.href : ""
  )}&text=${encodeURIComponent(shareText)}`;

  return (
    <div className="panel share-card" data-testid="share-card-panel">
      <h4>{t("share.title")}</h4>
      <p className="meta-line" style={{ margin: "2px 0 10px" }}>{t("share.body")}</p>
      <div className="share-card__grid">
        <canvas
          ref={canvasRef}
          data-testid="share-card-canvas"
          width={720}
          height={960}
          role="img"
          aria-label={`${t("share.title")} — ${title}`}
        />
        <div className="share-card__side">
          <p className="share-card__sha-label">
            SHA-256 · {campaign.invoice.invoice_id}
          </p>
          <code
            data-testid="share-card-sha256"
            data-full-sha256={sha}
            style={{ fontFamily: "ui-monospace, Consolas, monospace", fontSize: 11.5, lineHeight: 1.55, wordBreak: "break-all", color: "#0F766E" }}
          >
            {sha || "…"}
          </code>
          <div className="share-card__actions">
            <button type="button" className="btn btn--primary btn--block" data-testid="share-download-png" onClick={download}>
              ⬇ {t("share.download")}
            </button>
            <a
              className="btn btn--block"
              style={{ background: "#0F766E", color: "#ffffff", textDecoration: "none", fontWeight: 700 }}
              data-testid="share-whatsapp-link"
              href={wa}
              target="_blank"
              rel="noopener noreferrer"
            >
              {t("share.whatsapp")}
            </a>
            <a
              className="btn btn--ghost btn--block"
              style={{ textDecoration: "none" }}
              data-testid="share-telegram-link"
              href={tg}
              target="_blank"
              rel="noopener noreferrer"
            >
              {t("share.telegram")}
            </a>
            <button type="button" className="btn btn--ghost btn--block" data-testid="share-copy-btn" onClick={copy}>
              {copied ? t("share.copied") : t("share.copy")}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Canvas painting (720x900): navy header, Oxford-IIIT demo photo, itemized
// bill + progress, simulated DuitNow QR (SHA-256 modules) and crypto seals.
// ---------------------------------------------------------------------------
interface CardSpec {
  campaign: Campaign;
  title: string;
  raisedRm: number;
  sha: string;
  lang: Lang;
  photo: HTMLImageElement | null;
}

const T: Record<Lang, Record<string, string>> = {
  en: { verified: "VetDana · Verified Vet-Bill Card", bill: "Itemized vet bill (RM)", qr: "SIMULATED DUITNOW QR (DEMO ONLY) · RM 0.00 Bank Fee", raised: "raised", goalNote: "bill + recovery goal", photo: "Photo pHash", invoice: "Invoice SHA-256", anti: "Anti photo-swap scam: this seal re-hashes the exact invoice lines + photo — a fake posting in a WhatsApp / Telegram group cannot copy it." },
  bm: { verified: "VetDana · Kad Invois Veterinar Disahkan", bill: "Invois veterinar terperinci (RM)", qr: "QR DUITNOW SIMULASI (DEMO SAHAJA) · Yuran Bank RM 0.00", raised: "terkumpul", goalNote: "sasaran invois + pemulihan", photo: "pHash foto", invoice: "Invois SHA-256", anti: "Anti penipuan tukar foto: meterai ini menjana semula invois + foto secara tepat — siaran palsu dalam kumpulan WhatsApp / Telegram tidak boleh menyalinnya." },
  zh: { verified: "VetDana · 已验证兽医账单卡片", bill: "兽医账单明细 (RM)", qr: "模拟 DUITNOW 二维码（仅演示）· 银行手续费 RM 0.00", raised: "已筹", goalNote: "账单与护理目标", photo: "照片 pHash", invoice: "账单 SHA-256", anti: "防盗图诈骗：此印章对账单明细与照片重新哈希 — WhatsApp / Telegram 群组中的假帖无法复制。" },
};

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") ctx.roundRect(x, y, w, h, r);
  else ctx.rect(x, y, w, h);
}

function drawCard(ctx: CanvasRenderingContext2D, s: CardSpec) {
  const { campaign } = s;
  const tr = T[s.lang] || T.en;
  const W = 720;
  const H = 960;
  ctx.clearRect(0, 0, W, H);

  // background
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  // header
  const head = ctx.createLinearGradient(0, 0, W, 96);
  head.addColorStop(0, "#0D3B66");
  head.addColorStop(1, "#12497E");
  ctx.fillStyle = head;
  ctx.fillRect(0, 0, W, 96);
  ctx.fillStyle = "#ffffff";
  ctx.font = "700 24px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(tr.verified, 24, 40);
  ctx.font = "600 13px 'Segoe UI', system-ui, sans-serif";
  ctx.fillStyle = "#c7d9ea";
  ctx.fillText(`${campaign.clinic.name} · ${campaign.clinic.registration}`, 24, 65);
  ctx.fillText(`${campaign.clinic.state}, Malaysia`, 24, 83);
  // SIMULATED DEMO stamp
  ctx.fillStyle = "rgba(255,255,255,.15)";
  roundRect(ctx, W - 194, 14, 170, 30, 15);
  ctx.fill();
  ctx.strokeStyle = "rgba(94,234,212,.8)";
  ctx.lineWidth = 1.5;
  roundRect(ctx, W - 194, 14, 170, 30, 15);
  ctx.stroke();
  ctx.fillStyle = "#99f6e4";
  ctx.font = "700 13px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText("SIMULATED DEMO", W - 176, 34);

  // photo (top-biased portrait framing so animal eyes/ears stay fully visible)
  const py = 102;
  const ph = 296;
  if (s.photo && s.photo.width > 0) {
    const scale = Math.max(W / s.photo.width, ph / s.photo.height);
    const cw = W / scale;
    const ch = ph / scale;
    const sx = Math.max(0, (s.photo.width - cw) / 2);
    const sy = Math.max(0, (s.photo.height - ch) * 0.16);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, py, W, ph);
    ctx.clip();
    ctx.drawImage(s.photo, sx, sy, cw, ch, 0, py, W, ph);
    ctx.restore();
  } else {
    const g = ctx.createLinearGradient(0, py, W, py + ph);
    g.addColorStop(0, "#dbe7f3");
    g.addColorStop(1, "#f1f6fb");
    ctx.fillStyle = g;
    ctx.fillRect(0, py, W, ph);
    ctx.fillStyle = "#5a7184";
    ctx.font = "600 16px 'Segoe UI', system-ui, sans-serif";
    ctx.fillText(campaign.photo.breed, 28, py + 34);
  }
  ctx.fillStyle = "rgba(7,30,54,.78)";
  ctx.fillRect(0, py + ph - 28, W, 28);
  ctx.fillStyle = "#dbe7f3";
  ctx.font = "500 12px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(`${campaign.photo.breed} · ${campaign.photo.species} — Oxford-IIIT demo asset (CC BY-SA 4.0) · SIMULATED`, 12, py + ph - 10);

  // itemized bill
  let y = py + ph + 28;
  ctx.fillStyle = "#0D3B66";
  ctx.font = "700 18px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(s.title.length > 48 ? `${s.title.slice(0, 47)}…` : s.title, 24, y);
  y += 26;
  ctx.font = "700 13.5px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(tr.bill, 24, y);
  y += 7;
  ctx.font = "500 13px 'Segoe UI', system-ui, sans-serif";
  const lines = campaign.invoice.lines.slice(0, 4);
  const rest = campaign.invoice.lines.length - lines.length;
  for (const l of lines) {
    const label = `${l.line} ×${l.qty}`;
    ctx.fillStyle = "#16324a";
    const maxChars = 52;
    ctx.fillText(label.length > maxChars ? `${label.slice(0, maxChars - 1)}…` : label, 24, y + 14);
    ctx.textAlign = "right";
    ctx.fillText(l.line_total_rm.toFixed(2), W - 24, y + 14);
    ctx.textAlign = "left";
    y += 22;
  }
  if (rest > 0) {
    ctx.fillStyle = "#55708c";
    ctx.fillText(`+ ${rest} more line${rest > 1 ? "s" : ""} (full hash below)`, 24, y + 14);
    y += 22;
  }
  y += 5;
  ctx.strokeStyle = "#0D3B66";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(24, y);
  ctx.lineTo(W - 24, y);
  ctx.stroke();
  ctx.fillStyle = "#0D3B66";
  ctx.font = "700 14.5px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(campaign.invoice.invoice_id, 24, y + 20);
  ctx.textAlign = "right";
  ctx.fillText(`RM ${campaign.invoice.total_rm.toFixed(2)}`, W - 24, y + 20);
  ctx.textAlign = "left";

  // progress
  y += 34;
  const pct = Math.min(Math.max((s.raisedRm / Math.max(campaign.goal_rm, 0.01)) * 100, 0), 100);
  ctx.fillStyle = "#e8eef6";
  roundRect(ctx, 24, y, W - 48, 12, 6);
  ctx.fill();
  const bar = ctx.createLinearGradient(24, 0, 24 + (W - 48) * (pct / 100), 0);
  bar.addColorStop(0, "#0F766E");
  bar.addColorStop(1, "#14B8A6");
  ctx.fillStyle = bar;
  roundRect(ctx, 24, y, Math.max(((W - 48) * pct) / 100, 8), 12, 6);
  ctx.fill();
  ctx.fillStyle = "#55708c";
  ctx.font = "600 12.5px 'Segoe UI', system-ui, sans-serif";
  ctx.fillText(`${tr.raised}: RM ${s.raisedRm.toFixed(2)} / RM ${campaign.goal_rm.toFixed(2)} (${tr.goalNote})`, 24, y + 28);

  // simulated DuitNow QR
  const qrTop = y + 40;
  const qrBoxH = 180;
  ctx.strokeStyle = "#0F766E";
  ctx.lineWidth = 2;
  roundRect(ctx, 16, qrTop, W - 32, qrBoxH, 12);
  ctx.stroke();
  if (/^[0-9a-f]{64}$/i.test(s.sha)) {
    const matrix = buildQrMatrixFromSha(s.sha, 21);
    const mod = 7;
    const sizePx = mod * 21;
    const qx = 34;
    const qy = qrTop + (qrBoxH - sizePx) / 2;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(qx - 6, qy - 6, sizePx + 12, sizePx + 12);
    ctx.fillStyle = "#0D3B66";
    for (let r = 0; r < 21; r++) {
      for (let c = 0; c < 21; c++) {
        if (matrix[r][c]) ctx.fillRect(qx + c * mod, qy + r * mod, mod, mod);
      }
    }
    ctx.fillStyle = "#16324a";
    ctx.font = "700 14.5px 'Segoe UI', system-ui, sans-serif";
    const tx = qx + sizePx + 24;
    wrapText(ctx, tr.qr, tx, qrTop + 38, W - tx - 26, 21);
    ctx.fillStyle = "#55708c";
    ctx.font = "500 12.5px 'Segoe UI', system-ui, sans-serif";
    wrapText(ctx, tr.anti, tx, qrTop + 96, W - tx - 26, 18);
  } else {
    ctx.fillStyle = "#55708c";
    ctx.font = "600 14px 'Segoe UI', system-ui, sans-serif";
    ctx.fillText("SIMULATED DUITNOW QR (DEMO ONLY)", 40, qrTop + qrBoxH / 2);
  }

  // crypto footer (always fits inside H=960 with >= 14px bottom margin)
  const fy = qrTop + qrBoxH + 14;
  const fh = Math.max(76, H - fy - 14);
  ctx.fillStyle = "#f6f9fc";
  roundRect(ctx, 16, fy, W - 32, fh, 12);
  ctx.fill();
  ctx.strokeStyle = "#dde7f0";
  ctx.lineWidth = 1.5;
  roundRect(ctx, 16, fy, W - 32, fh, 12);
  ctx.stroke();
  ctx.font = "700 12px 'Segoe UI', system-ui, sans-serif";
  ctx.fillStyle = "#0D3B66";
  ctx.fillText(tr.photo, 30, fy + 24);
  ctx.fillStyle = "#0F766E";
  ctx.font = "600 13px ui-monospace, Consolas, monospace";
  ctx.fillText(campaign.photo.phash || "n/a", 156, fy + 24);
  ctx.font = "700 12px 'Segoe UI', system-ui, sans-serif";
  ctx.fillStyle = "#0D3B66";
  ctx.fillText(tr.invoice, 30, fy + 48);
  ctx.fillStyle = "#0F766E";
  ctx.font = "600 12.5px ui-monospace, Consolas, monospace";
  if (s.sha && s.sha.length === 64) {
    ctx.fillText(s.sha.slice(0, 32), 156, fy + 48);
    ctx.fillText(s.sha.slice(32), 156, fy + 66);
  } else {
    ctx.fillText("…hashing…", 156, fy + 48);
  }
}

function wrapText(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, maxW: number, lineH: number) {
  const words = text.split(/\s+/);
  let line = "";
  let yy = y;
  for (const w of words) {
    const test = line ? `${line} ${w}` : w;
    if (ctx.measureText(test).width > maxW && line) {
      ctx.fillText(line, x, yy);
      line = w;
      yy += lineH;
    } else {
      line = test;
    }
  }
  if (line) ctx.fillText(line, x, yy);
}
