// Node parity runner: reads reports/parity/python_hashes.json and re-hashes
// every *.rgb.png (PNG decoded with zlib — the encoder is irrelevant since we
// decode) using web_engine/photo_shield.mjs. Prints JSON results; exits 1 on
// any mismatch.
import { readFileSync, readdirSync } from "node:fs";
import { inflateSync } from "node:zlib";
import { createHash } from "node:crypto";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { phashDhashRgb } from "../photo_shield.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));

function decodePng(buf) {
  // minimal PNG decoder (8-bit RGB/RGBA/gray, no interlace)
  let pos = 8;
  let width = 0, height = 0, colorType = 0, bitDepth = 0;
  const idat = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.toString("ascii", pos + 4, pos + 8);
    const data = buf.subarray(pos + 8, pos + 8 + len);
    if (type === "IHDR") {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
      if (data[12] !== 0 || bitDepth !== 8) throw new Error("unsupported PNG");
    } else if (type === "IDAT") idat.push(data);
    pos += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const channels = colorType === 6 ? 4 : colorType === 2 ? 3 : 1;
  const stride = width * channels;
  const out = Buffer.alloc(height * stride);
  let p = 0;
  for (let y = 0; y < height; y++) {
    const filter = raw[p++];
    for (let x = 0; x < stride; x++) {
      let val = raw[p++];
      const a = x >= channels ? out[y * stride + x - channels] : 0;
      const b = y > 0 ? out[(y - 1) * stride + x] : 0;
      const c = (x >= channels && y > 0) ? out[(y - 1) * stride + x - channels] : 0;
      if (filter === 1) val = (val + a) & 255;
      else if (filter === 2) val = (val + b) & 255;
      else if (filter === 3) val = (val + ((a + b) >> 1)) & 255;
      else if (filter === 4) {
        const pp = a + b - c, pa = Math.abs(pp - a), pb = Math.abs(pp - b), pc = Math.abs(pp - c);
        val = (val + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c)) & 255;
      }
      out[y * stride + x] = val;
    }
  }
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    rgb[i * 3] = out[i * channels];
    rgb[i * 3 + 1] = out[i * channels + (channels >= 3 ? 1 : 0)];
    rgb[i * 3 + 2] = out[i * channels + (channels >= 3 ? 2 : 0)];
  }
  return { width, height, rgb };
}

const parityDir = join(HERE, "..", "..", "reports", "parity");
const manifest = JSON.parse(readFileSync(join(parityDir, "python_hashes.json"), "utf8"));
const results = [];
let bad = 0;
for (const m of manifest) {
  const path = join(parityDir, m.file);
  const buf = readFileSync(path);
  const img = decodePng(buf);
  const t0 = process.hrtime.bigint();
  const h = phashDhashRgb(img);
  const t1 = process.hrtime.bigint();
  const sha = createHash("sha256").update(buf).digest("hex");
  const ok = h.phash === m.phash && h.dhash === m.dhash && sha === m.sha256_rgb_png;
  if (!ok) bad += 1;
  results.push({ file: m.file, js_phash: h.phash, js_dhash: h.dhash, ok,
                 us_per_hash: Number(t1 - t0) / 1000 });
}
console.log(JSON.stringify({ n: results.length, mismatches: bad, results }, null, 2));
process.exit(bad === 0 ? 0 : 1);
