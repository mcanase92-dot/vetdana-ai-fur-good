// Node runner for tests/test_canvas12_parity.py — reads a JSON file of
// samples [{id, orig_w, orig_h, rgba_b64}] (argv[2]), computes the 12 Canvas
// features with the SAME web_engine/canvas_vision.mjs the browser ships, and
// writes [{id, features}] to stdout as JSON.
import { readFileSync } from "node:fs";
import { computeCanvas12FromRgba128, CANVAS12_NAMES } from "../canvas_vision.mjs";

const [, , inPath] = process.argv;
if (!inPath) {
  console.error("usage: node canvas12_parity_runner.mjs <input.json>");
  process.exit(2);
}
const samples = JSON.parse(readFileSync(inPath, "utf8"));
const out = samples.map((s) => {
  const rgba = new Uint8Array(Buffer.from(s.rgba_b64, "base64"));
  return { id: s.id, features: computeCanvas12FromRgba128(rgba, s.orig_w, s.orig_h) };
});
process.stdout.write(JSON.stringify({ names: [...CANVAS12_NAMES], out }));
