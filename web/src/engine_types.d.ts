// Ambient typed declarations for the untyped JS engines in vetdana/web_engine.
// These mirror the real JSDoc/runtime exports of vetdana_scorer.mjs and
// photo_shield.mjs; the runtime modules live in web/engine_scoped/*.mjs
// (re-export bridges into web_engine/) and are typed via vite-env module
// declarations at build time.
export interface VetModel {
  trees: unknown[];
  baseValue: number;
  baseScore: number;
  temperature: number;
  calibrationIsotonic: { x: number[]; y: number[] } | null;
  featureNames: string[];
  canvas12Medians: number[] | null;
  humanView: Record<string, unknown>;
}

export interface ShieldImage {
  width: number;
  height: number;
  rgb: Uint8Array | Uint8ClampedArray;
}

export declare function loadArtifact(artifact: unknown): VetModel;
export declare function rawTreeLogit(model: VetModel, x: number[]): number;
export declare function pathTreeShap(model: VetModel, x: number[]): number[];
export declare function sigmoid(z: number): number;
export declare function rawProb(rawLogit: number): number;
export declare function calibratedProb(model: VetModel, rawLogit: number): number;
export interface HumanViewOut {
  semaphore: string; // "green" | "amber" | "red" from the Python twin
  frequency_phrase: string;
  top_factors: { name: string; c: number }[];
  disclaimer: string;
}
export declare function humanView(model: VetModel, prob: number, contribs: number[]): HumanViewOut;
export interface PredictOut {
  raw_logit: number;
  expected_value?: number;
  prob_raw: number;
  prob_calibrated: number;
  contribs: number[];
  contrib_sum: number;
  human: HumanViewOut;
}
export declare function predict(model: VetModel, x: number[]): PredictOut;

export declare const HASH_INPUT: number;
export declare function phashBits(gray32: Float64Array): number[];
export declare function dhashBits(gray8x9: Float64Array): number[];
export declare function phashDhashRgb(img: ShieldImage): { phash: string; dhash: string };
export declare function phashRgb(img: ShieldImage): string;
export declare function hammingHex(a: string, b: string): number;
export declare function hammingBits(a: number[], b: number[]): number;
export declare function imageDataToRgb(imageData: ImageData): ShieldImage;
export declare function loadImageDataCanvas(src: unknown): Promise<ShieldImage>;
export declare function phashDhashCanvas(src: unknown): Promise<{ phash: string; dhash: string }>;
