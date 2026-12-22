// Ambient typed declarations for the untyped JS engine twins living outside
// web/ (vetdana/web_engine/*.mjs, bridged into the bundle via
// web/engine_scoped/*.mjs). See web/src/engine_types.d.ts for the real
// signatures these mirror.
declare module "*/web_engine/vetdana_scorer.mjs" {
  export * from "../src/engine_types";
}
declare module "*/web_engine/photo_shield.mjs" {
  export * from "../src/engine_types";
}
declare module "*/web_engine/canvas_vision.mjs" {
  export const CANVAS12_NAMES: readonly string[];
  export const CANVAS12_MEDIAN_PF_MY: Record<string, number>;
  export function computeCanvas12FromRgba128(
    rgba128: Uint8Array | Uint8ClampedArray,
    origW: number,
    origH: number
  ): number[];
  export function extractCanvas12FromImageElement(imgEl: HTMLImageElement): number[];
  export interface CanvasPhotoTip {
    topic: string;
    severity: "ok" | "warn" | "bad";
    text: string;
  }
  export interface CanvasPhotoDiagnosis {
    lang: string;
    ok: boolean;
    okText: string;
    title: string;
    note: string;
    tips: CanvasPhotoTip[];
  }
  export function diagnosePhotoQuality(
    features: number[],
    lang?: string,
    medians?: Record<string, number> | null
  ): CanvasPhotoDiagnosis;
}
