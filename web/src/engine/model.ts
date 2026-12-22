// Shared v2 model loader — single place that knows the artifact URL and the
// 28-slot feature-vector contract of risk_model_v2_real.json [R]:
//   slots 0..15  tabular (16 features incl. OpenDOSM state context)
//   slots 16..27 visual Canvas-12 features (web_engine/canvas_vision.mjs)
// When no photo is loaded (or the photo is not yet analyzed), the visual
// slots fall back automatically to the artifact's canvas12_medians [R]
// (dataset medians over 14,993 real PetFinder MY photos), so every tab keeps
// a neutral, honest visual prior instead of NaN trees.
import { loadArtifact } from "./scorer";
import { CANVAS12_NAMES } from "./vision";
import type { VetModel } from "../engine_types";

export const MODEL_V2_URL = "./artifacts/risk_model_v2_real.json";

let modelPromise: Promise<VetModel> | null = null;

export function getModelV2(): Promise<VetModel> {
  if (!modelPromise) {
    modelPromise = fetch(MODEL_V2_URL)
      .then((r) => {
        if (!r.ok) throw new Error(`${MODEL_V2_URL} -> HTTP ${r.status}`);
        return r.json();
      })
      .then((a) => loadArtifact(a as never) as VetModel);
  }
  return modelPromise;
}

/** Index of the 12 visual img_* slots inside model.featureNames (-1 if absent). */
export function visualSlotIndices(names: string[]): number[] {
  return (CANVAS12_NAMES as readonly string[]).map((n) => names.indexOf(n));
}

/**
 * Build the model feature vector from a tabular feature map.
 * @param canvas12 12 measured photo features (browser <canvas>) or null to
 *                 fall back to the artifact's dataset medians.
 */
export function buildFeatureVector(
  m: VetModel,
  fp: Record<string, number>,
  canvas12?: number[] | null
): number[] {
  const names: string[] = m?.featureNames ?? [];
  const medians = m?.canvas12Medians ?? null;
  const visual = visualSlotIndices(names);
  return names.map((k, i) => {
    const v = fp[k];
    if (v !== undefined && v !== null && Number.isFinite(Number(v))) return Number(v);
    const slotIdx = visual.indexOf(i);
    if (slotIdx >= 0) {
      const measured = canvas12 ? canvas12[slotIdx] : undefined;
      const med = medians ? medians[slotIdx] : undefined;
      if (measured !== undefined && measured !== null && Number.isFinite(measured)) {
        return Number(measured);
      }
      if (med !== undefined && med !== null) return Number(med);
    }
    return NaN;
  });
}
