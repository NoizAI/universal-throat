/**
 * Shared Latin-script language between Speak and Sing, kept out of `singing.ts` so Speak does not
 * have to import Sing's song/syllable machinery on startup.
 */
import { create } from "zustand";
import { inPlugin } from "../audio/pluginBridge.ts";
import type { Lang } from "../wasm/types.ts";

const KEPT = "chimera-sing";

function initialLang(): Lang {
  if (inPlugin) return "en";
  try {
    const k = JSON.parse(localStorage.getItem(KEPT) ?? "null") as Record<string, unknown> | null;
    if (k && (k.lang === "tr" || k.lang === "fi")) return k.lang;
  } catch {
    // ignore storage errors
  }
  return "en";
}

interface LatinLangState {
  lang: Lang;
  setLang: (lang: Lang) => void;
}

export const useLatinLang = create<LatinLangState>((set) => ({
  lang: initialLang(),
  setLang: (lang) => set({ lang }),
}));
