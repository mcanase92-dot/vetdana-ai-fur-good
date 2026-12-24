// VetDana v2.4 anti-scam share card + invoice-tranche sponsor helpers.
// Pure module (no DOM, no libraries) so vitest can cover it directly.

export type ShareLang = "en" | "bm" | "zh";

export interface TranchePlan {
  remainingRm: number;
  trancheCount: number;
  regularTrancheRm: number;
  finalTrancheRm: number;
  autoStopRule: string;
}

/**
 * Invoice-tranche sponsor plan: a monthly gift is split into exact monthly
 * tranches of the outstanding vet-bill balance; the FINAL tranche is capped at
 * the remaining sen so we never over-collect once the invoice hits 100%
 * (auto-stop), unlike infinite "food bowl" subscriptions.
 */
export function computeTranchePlan(goalRm: number, raisedPct: number, monthlyGiftRm: number): TranchePlan {
  const goal = Number.isFinite(goalRm) && goalRm > 0 ? goalRm : 0;
  const pct = Math.min(Math.max(Number.isFinite(raisedPct) ? raisedPct : 0, 0), 100);
  const monthly = Number.isFinite(monthlyGiftRm) && monthlyGiftRm > 0 ? monthlyGiftRm : 0;

  const goalCents = Math.round(goal * 100);
  const remainingCents = Math.round((goalCents * (100 - pct)) / 100); // cent-exact balance
  const remainingRm = remainingCents / 100;

  if (remainingCents <= 0) {
    return { remainingRm: 0, trancheCount: 1, regularTrancheRm: 0, finalTrancheRm: 0, autoStopRule: "AUTO_STOP_AT_100_PCT_INVOICE" };
  }
  const monthlyCents = monthly > 0 ? Math.round(monthly * 100) : remainingCents; // no gift size => one full tranche
  const trancheCount = Math.max(1, Math.ceil(remainingCents / monthlyCents));
  const regularTrancheRm = trancheCount > 1 ? monthlyCents / 100 : remainingRm;
  const finalTrancheRm = trancheCount > 1 ? (remainingCents - (trancheCount - 1) * monthlyCents) / 100 : remainingRm;
  return { remainingRm, trancheCount, regularTrancheRm, finalTrancheRm, autoStopRule: "AUTO_STOP_AT_100_PCT_INVOICE" };
}

export interface AntiScamShareInput {
  lang: ShareLang;
  title: string;
  clinicName: string;
  invoiceId: string;
  raisedRm: number;
  goalRm: number;
  sha256: string;
  shareUrl: string;
}

function fmtRm(v: number): string {
  return `RM ${(Number.isFinite(v) ? v : 0).toFixed(2)}`;
}

/**
 * Human, trilingual (EN / BM / 中文) anti-scam message for WhatsApp / Telegram:
 * the invoice summary in RM, the DuitNow 0% note, and the short SHA-256 seal
 * (first 16 hex) that re-issued photos or edited bills cannot reproduce.
 */
export function buildAntiScamShareText(i: AntiScamShareInput): string {
  const short = /^[0-9a-f]{64}$/i.test(i.sha256) ? i.sha256.slice(0, 16) : String(i.sha256 || "");
  const money = `${fmtRm(i.raisedRm)} / ${fmtRm(i.goalRm)}`;
  const blocks: Record<ShareLang, string[]> = {
    en: [
      `🐾 ${i.title} — help settle a REAL vet bill`,
      `Clinic: ${i.clinicName} · Invoice ${i.invoiceId}`,
      `Collected ${money} — every ringgit maps to an itemized invoice line.`,
      `🛡 Anti-scam check (EN): before paying any link or QR, verify the SHA-256 invoice seal ${short}… — computed live from the full itemized invoice + photo hash. Fake photo or edited bill breaks the seal.`,
      `DuitNow QR 0% fee (simulated demo).`,
    ],
    bm: [
      `🐾 ${i.title} — bantu jelaskan invois veterinar sebenar`,
      `Klinik: ${i.clinicName} · Invois ${i.invoiceId}`,
      `Terumpul ${money} — setiap ringgit dipadankan dengan baris invois terperinci.`,
      `🛡 Semakan anti-penipuan (BM): sebelum bayar mana-mana pautan atau QR, sahkan meterai invois SHA-256 ${short}… — dikira terus daripada invois terperinci penuh + hash foto. Foto palsu atau invois yang diubah akan memecahkan meterai.`,
      `Yuran QR DuitNow 0% (demo simulasi) · DuitNow QR 0% fee (simulated demo).`,
    ],
    zh: [
      `🐾 ${i.title} — 帮忙结清真实的兽医账单`,
      `诊所：${i.clinicName} · 账单 ${i.invoiceId}`,
      `已筹 ${money} — 每一令吉都对应账单上的一条明细。`,
      `🛡 防诈骗提醒（中文）：付款前请核对 SHA-256 账单印章 ${short}… — 由完整账单明细 + 照片哈希实时计算；假照片或改过的账单都会让印章失效。`,
      `DuitNow 二维码 0% 手续费（模拟演示） · DuitNow QR 0% fee (simulated demo).`,
    ],
  };
  const tail = ["SIMULATED DEMO · VetDana — verified vet-bill crowdfunding", i.shareUrl].filter(Boolean);
  return [...(blocks[i.lang] || blocks.en), ...tail].join("\n");
}

/**
 * Deterministic 21x21 QR-LOOK module grid derived from the invoice SHA-256.
 * NOTE [demo]: this is NOT a spec-valid QR encoder — it draws the three
 * standard finder patterns (7x7 + white separators), QR-like alternating
 * timing lines, and fills the data region with SHA-256 bits so the pattern is
 * stable and shareable. Always label it "SIMULATED DUITNOW QR · DEMO ONLY".
 */
export function buildQrMatrixFromSha(sha256HexStr: string, size = 21): boolean[][] {
  const hex = (sha256HexStr || "").trim().toLowerCase();
  if (!/^[0-9a-f]{64}$/.test(hex)) {
    throw new Error("buildQrMatrixFromSha: expected a 64-char hex SHA-256");
  }
  const n = Math.max(21, Math.floor(size));
  const bits: number[] = [];
  for (const ch of hex) {
    const v = parseInt(ch, 16);
    for (let b = 3; b >= 0; b--) bits.push((v >> b) & 1);
  }
  const m: boolean[][] = Array.from({ length: n }, () => new Array<boolean>(n).fill(false));

  const putFinder = (r0: number, c0: number) => {
    for (let r = -1; r <= 7; r++) {
      for (let c = -1; c <= 7; c++) {
        const rr = r0 + r;
        const cc = c0 + c;
        if (rr < 0 || cc < 0 || rr >= n || cc >= n) continue;
        if (r >= 0 && r < 7 && c >= 0 && c < 7) {
          const ring = Math.max(Math.abs(r - 3), Math.abs(c - 3));
          m[rr][cc] = ring !== 2; // dark border, light ring, 3x3 dark core
        } else {
          m[rr][cc] = false; // white separator
        }
      }
    }
  };
  putFinder(0, 0);
  putFinder(0, n - 7);
  putFinder(n - 7, 0);

  const inFinderZone = (r: number, c: number): boolean =>
    (r < 8 && c < 8) || (r < 8 && c >= n - 8) || (r >= n - 8 && c < 8);

  // QR-like alternating timing lines (module row/col 6) outside finder zones.
  for (let i = 0; i < n; i++) {
    if (!inFinderZone(6, i)) m[6][i] = i % 2 === 0;
    if (!inFinderZone(i, 6)) m[i][6] = i % 2 === 0;
  }

  let bitIdx = 0;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      if (inFinderZone(r, c) || r === 6 || c === 6) continue;
      m[r][c] = bits[bitIdx % bits.length] === 1;
      bitIdx += 1;
    }
  }
  return m;
}
