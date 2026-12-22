// VetDana web asset sync — copies pinned artifacts, reports and legal demo
// photos from the repo into web/public/ so `vite build` yields a fully
// self-contained dist/. Run: npm run sync-assets
import { cpSync, mkdirSync, readdirSync, copyFileSync, statSync, rmSync } from "node:fs";
import { dirname, join, basename } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const WEB = join(HERE, "..");
const ROOT = join(WEB, "..");
const PUB = join(WEB, "public");

const targets = [
  { from: join(ROOT, "web_engine", "artifacts", "risk_model_v2_real.json"), to: join(PUB, "artifacts"), file: false },
  { from: join(ROOT, "web_engine", "artifacts", "demo_campaigns.json"), to: join(PUB, "artifacts"), file: false },
  { from: join(ROOT, "reports", "v2_tournament_report.json"), to: join(PUB, "artifacts"), file: false },
  { from: join(ROOT, "reports", "v2_malaysia_discoveries.json"), to: join(PUB, "artifacts"), file: false },
  { from: join(ROOT, "reports", "unit_economics_table.json"), to: join(PUB, "reports"), file: false },
  { from: join(ROOT, "reports", "fundraising_mc.json"), to: join(PUB, "reports"), file: false },
  { from: join(ROOT, "reports", "bot_benchmark.json"), to: join(PUB, "reports"), file: false },
  { from: join(ROOT, "reports", "photo_shield_benchmark.json"), to: join(PUB, "reports"), file: false },
];

for (const t of targets) {
  mkdirSync(t.to, { recursive: true });
  const dest = join(t.to, basename(t.from));
  copyFileSync(t.from, dest);
  console.log("copied", basename(t.from), statSync(dest).size, "bytes");
}

const IMG_SRC = join(ROOT, "data", "demo_assets", "oxford_samples");
const IMG_DST = join(PUB, "img", "oxford");
mkdirSync(IMG_DST, { recursive: true });
let n = 0;
for (const f of readdirSync(IMG_SRC)) {
  if (f.toLowerCase().endsWith(".webp")) {
    copyFileSync(join(IMG_SRC, f), join(IMG_DST, f));
    n += 1;
  }
}
console.log(`copied ${n} oxford webp photos`);

const DATA_SRC = join(ROOT, "data", "external", "malaysia_state_context.csv");
const DATA_DST = join(PUB, "data");
mkdirSync(DATA_DST, { recursive: true });
copyFileSync(DATA_SRC, join(DATA_DST, "malaysia_state_context.csv"));
console.log("copied malaysia_state_context.csv");
console.log("sync-assets OK");
