// Shared domain types for VetDana web (demo data shapes).

export type Lang = "en" | "bm" | "zh";

export interface Campaign {
  campaign_id: string;
  label: string;
  photo: {
    file: string;
    species: string;
    breed: string;
    attribution: string;
    license: string;
    phash: string;
    dhash: string;
  };
  clinic: {
    name: string;
    state: string;
    registration: string;
    address: string;
  };
  copy: {
    title_en: string;
    title_bm: string;
    title_zh: string;
    story_en: string;
    story_bm: string;
    story_zh: string;
  };
  invoice: {
    invoice_id: string;
    currency: string;
    lines: { line: string; qty: number; unit_rm: number; line_total_rm: number }[];
    total_rm: number;
  };
  escrow_states: string[];
  goal_rm: number;
  features_preview: Record<string, number>;
  // session-added (live from intake tab)
  live?: boolean;
  risk_prob?: number;
}

export interface StateContext {
  state_name: string;
  dosm_state_name: string;
  population_thousands: number;
  income_median_rm: number;
}

export const FEATURE_NAMES = [
  "type", "age_years", "gender", "is_neutered", "vaccinated", "dewormed",
  "health_score", "fur_length", "maturity_size", "photo_amt", "video_amt",
  "description_len", "fee_rm", "quantity", "state_income_median_rm",
  "state_population_thousands",
] as const;

export function featuresToArray(fp: Record<string, number>): number[] {
  return FEATURE_NAMES.map((k) => (fp[k] ?? 0));
}
