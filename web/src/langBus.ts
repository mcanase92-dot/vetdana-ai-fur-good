import type { Lang } from "./types";

// Tiny language bus: App publishes the active language; non-hook modules
// (e.g. the intake tab's action-label lookup) can read it without prop
// drilling into every helper.

const KEY = "__VD_LANG";

export function publishLang(lang: Lang) {
  (globalThis as unknown as Record<string, string>)[KEY] = lang;
}

export function getLang(): Lang {
  const v = (globalThis as unknown as Record<string, string>)[KEY];
  return v === "bm" || v === "zh" ? v : "en";
}
