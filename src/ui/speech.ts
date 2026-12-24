/**
 * Main-thread speech planning: text/IPA → phrases → gestural plan → worklet. In the plugin Rust plans
 * and plays, and this follows what it says (docs/plugin.md, "Speak").
 */
import { create } from "zustand";
import { inPlugin } from "../audio/pluginBridge.ts";
import type { BodyMix, Intonation, SpeechTuning, VoiceProfile } from "../wasm/types.ts";
import { EnglishG2P, MandarinLexicon, applyEmotion, finnishPhrases, hasHan, hasKana, jaSeg, japanesePhrases, mandarinPhrases, planEnglishWithG384, planJapaneseNeural, planJapaneseWithProsodyJa, planMandarinNeural, planMandarinWithProsodyZh, planPhrases, prosodyUrlForPrecision, refineEnglishPhrases, tokenizeIpa, turkishPhrases, type Emotion, type Lang, type ModelPrecision, type Phrase, type Plan, type Segment } from "../wasm/engine.ts";
import { engine } from "../audio/AudioEngine.ts";
import type { Gesture } from "../wasm/types.ts";
import { ipaPhraseTexts } from "./skipped.ts";
import { wordSpans, type WordSpan } from "./words.ts";
import { profilePlanExtras, voicePresetById } from "./voicePresets.ts";
import { getSpeakerPackSync, loadSpeakerPack } from "./voiceCloneStore.ts";

/** English reading rate from the CLI (`READING_RATE`). The Speak slider starts here; a later move is kept. */
export const READING_RATE = 1.06;

export const g2p = new EnglishG2P();
/** the Mandarin front end's lexicon, loaded when lyrics first have Han characters */
export const zh = new MandarinLexicon();

/** Speak's language. `zh` is Han/toned pinyin, `ja` is kana; Sing keeps en/tr/fi for Latin script. */
export type SpeakLang = Lang | "zh" | "ja";

/** Spoken-English baseline tuning for a body (mirrors Rust `HumanVoice::set_spoken_english(true)`). */
export function spokenDefaultsFor(body: BodyMix): SpeechTuning {
  const f = Number.isFinite(body.female) ? Math.min(1, Math.max(0, body.female)) : 0;
  const c = Number.isFinite(body.child) ? Math.min(1, Math.max(0, body.child)) : 0;
  // Mirrors Rust `male_anatomy(open_phase < 0.065)` where male has open_phase=0 and female/child 0.13.
  const male = (1 - c) * (1 - f) > 0.5;
  return {
    chinkScale: 0.0,
    oqOffset: male ? -0.10 : -0.12,
    f0PerCm: 0.525,
    effortSharp: 0.4,
    sheenScale: male ? 0.40 : 0.18,
    phraseRough: male ? 0.15 : 0.05,
    articZeta: 1.10,
    lipRad: 1.35,
    wallDamping: 1.0,
    turbScale: 1.0,
    nasalOpen: 1,
  };
}

/** Legacy constructor voice baseline for A/B comparison against the Spoken-English stack. */
export const LEGACY_TUNING: SpeechTuning = {
  chinkScale: 1.0,
  oqOffset: 0.0,
  f0PerCm: 0.0,
  effortSharp: 0.0,
  sheenScale: 0.0,
  phraseRough: 0.0,
  articZeta: 1.0,
  lipRad: 1.0,
  wallDamping: 1.0,
  turbScale: 1.0,
  nasalOpen: 1,
};

export const DEFAULT_PLANNER_TUNING = {
  accent: 0.26,
  overlap: 0.75,
  phraseTaper: 0.025,
};

/**
 * Extract only the user-modified SpeechTuning fields (plus nasalOpen, which always applies on top of
 * any VoiceProfile). Applying this patch *after* `setVoiceProfile` preserves calibrated preset values
 * while ensuring every Airway Physics slider actually takes effect on Speak.
 */
export function userTuningOverrides(
  tuning: SpeechTuning,
  modified: Partial<Record<keyof SpeechTuning, true>>,
): Partial<SpeechTuning> {
  const out: Partial<SpeechTuning> = { nasalOpen: tuning.nasalOpen };
  for (const k of Object.keys(modified) as (keyof SpeechTuning)[]) {
    if (modified[k]) out[k] = tuning[k];
  }
  return out;
}

const MODEL_PRECISION_KEY = "chimera:model-precision:v1";

function readInitialModelPrecision(): ModelPrecision {
  try {
    if (typeof localStorage !== "undefined") {
      const saved = localStorage.getItem(MODEL_PRECISION_KEY);
      if (saved === "f16" || saved === "q8") return saved;
    }
  } catch {
    // ignore storage errors
  }
  return "q8";
}

function saveModelPrecision(p: ModelPrecision): void {
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(MODEL_PRECISION_KEY, p);
    }
  } catch {
    // ignore storage errors
  }
}

interface SpeechState {
  text: string;
  /** the text is IPA */
  ipa: boolean;
  /** which front end reads the box. Han/kana are still detected automatically. */
  lang: SpeakLang;
  rate: number;
  /** Spoken-English profile (Exps 200–239+); false compares against legacy constructor voice */
  spokenProfile: boolean;
  /** Optional cloned physical speaker preset id ("default" = baseline stock voice) */
  voicePresetId: string;
  /** Pure-physical English spoken emotion overlay */
  emotion: Emotion;
  /** Continuous spoken emotion intensity (0.0 = neutral, 1.0 = nominal, up to 1.5) */
  emotionIntensity: number;
  /** live engine tuning variables */
  tuning: SpeechTuning;
  /** keys explicitly modified by the user via setTuning (override active VoiceProfile on speak) */
  modifiedTuning: Partial<Record<keyof SpeechTuning, true>>;
  /** whether the user manually customized oqOffset (otherwise tracks Male -0.10 / Female -0.12) */
  customOq: boolean;
  /** planner prosody variables: pitch excursion, gesture overlap, phrase-final taper (cm²) */
  accent: number;
  overlap: number;
  phraseTaper: number;
  /** Spoken acoustic cavity weight precision (`"q8"` default 44.5 MB, `"f16"` full 80 MB) */
  modelPrecision: ModelPrecision;
  /** Whether a model precision hot-swap is currently downloading/loading */
  modelSwitching: boolean;
  /** in the plugin: the lines a note says, and the next one */
  lines: string[];
  cursor: number;
  edit: (e: { text?: string; ipa?: boolean; lang?: SpeakLang; rate?: number }) => void;
  setSpokenProfile: (on: boolean, body?: BodyMix) => void;
  setVoicePreset: (id: string) => void;
  setEmotion: (e: Emotion) => void;
  setEmotionIntensity: (v: number) => void;
  setModelPrecision: (p: ModelPrecision) => Promise<void>;
  setTuning: (v: Partial<SpeechTuning>) => void;
  setPlanner: (v: { accent?: number; overlap?: number; phraseTaper?: number }) => void;
  syncBodyOq: (body: BodyMix) => void;
  resetTuning: (body: BodyMix) => void;
  setCursor: (i: number) => void;
}

export const useSpeech = create<SpeechState>((set, get) => ({
  text: "Hello. Can you hear me?",
  ipa: false,
  lang: "en",
  rate: READING_RATE,
  spokenProfile: true,
  voicePresetId: "default",
  emotion: "neutral",
  emotionIntensity: 1.0,
  tuning: spokenDefaultsFor({ female: 0, child: 0 }),
  modifiedTuning: {},
  customOq: false,
  accent: DEFAULT_PLANNER_TUNING.accent,
  overlap: DEFAULT_PLANNER_TUNING.overlap,
  phraseTaper: DEFAULT_PLANNER_TUNING.phraseTaper,
  modelPrecision: readInitialModelPrecision(),
  modelSwitching: false,
  lines: [],
  cursor: 0,
  setModelPrecision: async (next: ModelPrecision) => {
    if (next === get().modelPrecision && g2p.prosodyLoaded && g2p.prosodyPrecision === next) return;
    const prev = get().modelPrecision;
    set({ modelPrecision: next, modelSwitching: true });
    saveModelPrecision(next);
    if (speakingNow()) stopSpeaking();
    try {
      await g2p.loadProsodyFor(next);
      if (g2p.cavityBytes) engine.setCavityWeights?.(g2p.cavityBytes);
    } catch {
      const restored = g2p.prosodyPrecision ?? prev;
      if (get().modelPrecision === next) {
        set({ modelPrecision: restored });
        saveModelPrecision(restored);
      }
    } finally {
      if (get().modelPrecision === next || !get().modelSwitching) {
        set({ modelSwitching: false });
      }
    }
  },
  edit: (e) => {
    set(e);
    if (inPlugin) engine.pluginSpeech(e);
  },
  setSpokenProfile: (on, body = { female: 0, child: 0 }) => {
    const next = on ? spokenDefaultsFor(body) : { ...LEGACY_TUNING };
    const pid = get().voicePresetId;
    const preset = pid !== "default" ? voicePresetById(pid) : undefined;
    set({
      spokenProfile: on,
      emotion: "neutral",
      emotionIntensity: 1.0,
      tuning: next,
      modifiedTuning: {},
      customOq: false,
      accent: on ? DEFAULT_PLANNER_TUNING.accent : 0.14,
      overlap: on ? DEFAULT_PLANNER_TUNING.overlap : 1.0,
      phraseTaper: on ? DEFAULT_PLANNER_TUNING.phraseTaper : 0.0,
    });
    engine.clearVoiceProfile?.();
    engine.setSpokenEnglish(on);
    if (preset) {
      engine.setVoiceProfile?.(preset.profile);
      engine.setSpeechTuning?.({ nasalOpen: next.nasalOpen });
    } else {
      engine.setSpeechTuning?.(next);
    }
  },
  setVoicePreset: (id) => {
    set({ voicePresetId: id });
    const st = get();
    if (id === "default") {
      engine.clearVoiceProfile?.();
      engine.setSpeechTuning?.(st.tuning);
    } else {
      const preset = voicePresetById(id);
      if (preset) {
        engine.clearVoiceProfile?.();
        engine.setVoiceProfile?.(preset.profile);
        const overrides = userTuningOverrides(st.tuning, st.modifiedTuning);
        if (overrides) engine.setSpeechTuning?.(overrides);
      }
    }
  },
  setEmotion: (emotion) => set({ emotion }),
  setEmotionIntensity: (v) => set({ emotionIntensity: Math.max(0, Math.min(1.5, Number.isFinite(v) ? v : 1.0)) }),
  setTuning: (v) => {
    const next = { ...get().tuning, ...v };
    const mod = { ...get().modifiedTuning };
    for (const k of Object.keys(v) as (keyof SpeechTuning)[]) {
      if (v[k] !== undefined) mod[k] = true;
    }
    set({ tuning: next, modifiedTuning: mod, customOq: get().customOq || v.oqOffset !== undefined });
    engine.setSpeechTuning?.(v);
  },
  setPlanner: (v) => set(v),
  syncBodyOq: (body) => {
    const st = get();
    if (!st.spokenProfile) return;
    const defs = spokenDefaultsFor(body);
    const patch: Partial<SpeechTuning> = {};
    if (!st.customOq && !st.modifiedTuning.oqOffset && st.tuning.oqOffset !== defs.oqOffset) {
      patch.oqOffset = defs.oqOffset;
    }
    if (!st.modifiedTuning.sheenScale && st.tuning.sheenScale !== defs.sheenScale) {
      patch.sheenScale = defs.sheenScale;
    }
    if (!st.modifiedTuning.phraseRough && st.tuning.phraseRough !== defs.phraseRough) {
      patch.phraseRough = defs.phraseRough;
    }
    if (Object.keys(patch).length > 0) {
      set((s) => ({ tuning: { ...s.tuning, ...patch } }));
    }
  },
  resetTuning: (body) => {
    const on = get().spokenProfile;
    const next = on ? spokenDefaultsFor(body) : { ...LEGACY_TUNING };
    const pid = get().voicePresetId;
    const preset = pid !== "default" ? voicePresetById(pid) : undefined;
    set({
      emotion: "neutral",
      emotionIntensity: 1.0,
      tuning: next,
      modifiedTuning: {},
      customOq: false,
      accent: on ? (preset?.accent ?? DEFAULT_PLANNER_TUNING.accent) : 0.14,
      overlap: on ? DEFAULT_PLANNER_TUNING.overlap : 1.0,
      phraseTaper: on ? DEFAULT_PLANNER_TUNING.phraseTaper : 0.0,
    });
    engine.clearVoiceProfile?.();
    engine.setSpokenEnglish(on);
    if (preset) {
      engine.setVoiceProfile?.(preset.profile);
      engine.setSpeechTuning?.({ nasalOpen: next.nasalOpen });
    } else {
      engine.setSpeechTuning?.(next);
    }
  },
  setCursor: (i) => {
    set({ cursor: i });
    engine.pluginSpeechCursor(i);
  },
}));

/** Warm CMUdict in idle time after Speak mounts so the first Speak click does not stall. */
export function preloadEnglishDict(): void {
  if (inPlugin || g2p.loaded) return;
  const run = () => {
    if (!g2p.loaded) {
      const prosodyUrl = prosodyUrlForPrecision(useSpeech.getState().modelPrecision);
      void g2p
        .load(undefined, prosodyUrl)
        .then(() => {
          if (g2p.cavityBytes) engine.setCavityWeights?.(g2p.cavityBytes);
        })
        .catch(() => {});
    }
  };
  if (typeof requestIdleCallback === "function") requestIdleCallback(run, { timeout: 1500 });
  else setTimeout(run, 300);
}

export interface SpokenPlan {
  plan: Plan;
  /** worklet-clock offset of the plan's time 0 (set when the worklet confirms) */
  offset: number | null;
  id: number;
  transcription: string;
  /** detected phrase intonations (statement, question, continuation, exclamation, alternative, flat) */
  intonations: Intonation[];
  /** whether explicit *focus* prominence was marked in any segment */
  hasFocus: boolean;
  /** each word's span in the plan */
  words: WordSpan[];
}

let current: SpokenPlan | null = null;
/** the plan a stop cut short: its words are no longer being said */
let cutId = -1;
const listeners = new Set<(p: SpokenPlan | null) => void>();
engine.onPlanned((m) => {
  if (current && m.id === current.id) {
    current = { ...current, offset: m.t0 };
    for (const l of listeners) l(current);
  }
});

export function onPlan(l: (p: SpokenPlan | null) => void): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function currentPlan(): SpokenPlan | null {
  return current;
}

export function ipaToPhrases(text: string): Phrase[] {
  return ipaPhraseTexts(text).map((p) => ({ segments: tokenizeIpa(p), intonation: "statement" as const, pause: 0.3, words: [] }));
}

export function transcribe(phrases: { segments: Segment[]; intonation?: string }[]): string {
  return phrases.map((p) => p.segments.map((s) => (s.stress === 1 ? "ˈ" : s.stress === 2 ? "ˌ" : "") + s.ipa + (s.wordEnd ? " " : "")).join("").trim() + (p.intonation === "question" || p.intonation === "alternative" ? "?" : "")).join(" | ");
}

const EMO_IDS: Record<Emotion, number> = { neutral: 0, happy: 1, angry: 2, sad: 3, surprise: 4 };

let activeBodyOverride: BodyMix | null = null;

export function speakPhrases(
  phrases: { segments: Segment[]; intonation?: Intonation; pause?: number; words?: string[] }[],
  o: {
    body: BodyMix;
    rate: number;
    f0: number;
    englishSpeech?: boolean;
    spokenVoice?: boolean;
    cavityLang?: number;
    ipaInput?: boolean;
    accent?: number;
    overlap?: number;
    phraseTaper?: number;
    tuning?: SpeechTuning;
    preplanned?: Plan;
    profilePatch?: Partial<VoiceProfile>;
    bodyOverride?: BodyMix;
    emotion?: Emotion;
    emotionIntensity?: number;
  },
): SpokenPlan {
  const st = useSpeech.getState();
  const useSpoken = o.englishSpeech === true && st.spokenProfile;
  const useSpokenVoice = o.spokenVoice !== undefined ? (o.spokenVoice && st.spokenProfile) : useSpoken;
  const applyWordTuning = useSpoken && !o.ipaInput;
  const wantBodyOverride = st.voicePresetId === "default" && o.bodyOverride && o.body.child === 0 ? o.bodyOverride : null;
  if (wantBodyOverride) {
    if (!activeBodyOverride || activeBodyOverride.female !== wantBodyOverride.female || activeBodyOverride.child !== wantBodyOverride.child) {
      engine.setBody(wantBodyOverride);
      activeBodyOverride = wantBodyOverride;
    }
  } else if (activeBodyOverride) {
    engine.setBody(o.body);
    activeBodyOverride = null;
  }
  const cjkLang = o.cavityLang ?? 0;
  const useNativeZhCavity = cjkLang === 1 && useSpokenVoice && g2p.cavityBytes !== null && g2p.zhCavityBytes !== null;
  const useNativeJaCavity = cjkLang === 2 && useSpokenVoice && g2p.cavityBytes !== null && g2p.jaCavityBytes !== null;
  const useNativeCjkCavity = useNativeZhCavity || useNativeJaCavity;
  const useCjkCavity = useNativeCjkCavity || (cjkLang > 0 && useSpokenVoice && g2p.cavityBytes !== null && g2p.cjkLoraBytes !== null);
  engine.setCavityLang?.(useCjkCavity ? cjkLang : 0);
  if (g2p.cavityBytes) engine.setCavityWeights?.(g2p.cavityBytes);
  if (g2p.cjkLoraBytes) engine.setCavityCjkLora?.(g2p.cjkLoraBytes);
  if (g2p.zhCavityBytes) engine.setCavityZh?.(g2p.zhCavityBytes);
  if (g2p.jaCavityBytes) engine.setCavityJa?.(g2p.jaCavityBytes);
  engine.setSpokenEnglish(useSpokenVoice);
  const emoInt = o.emotionIntensity ?? st.emotionIntensity;
  const emoActive = applyWordTuning && !!o.emotion && o.emotion !== "neutral" && emoInt > 1e-4;
  engine.setCavityEnabled?.((applyWordTuning && g2p.cavityBytes !== null) || useCjkCavity);
  engine.setCavityEmotion?.(emoActive && o.emotion ? EMO_IDS[o.emotion] : 0, emoActive ? emoInt : 0.0);
  let baseProfile: Partial<VoiceProfile> | undefined;
  const preset = st.voicePresetId !== "default" ? voicePresetById(st.voicePresetId) : undefined;
  if (preset) baseProfile = o.profilePatch ? { ...o.profilePatch, ...preset.profile } : preset.profile;
  else if (o.profilePatch) baseProfile = o.profilePatch;
  const female = (o.body.female ?? 0) >= 0.5 || o.f0 > 145;
  const activeProfile =
    emoActive && o.emotion
      ? applyEmotion(baseProfile ? ({ ...baseProfile, f0Hz: o.f0 } as VoiceProfile) : undefined, o.emotion, female, emoInt)
      : baseProfile;
  if (activeProfile) {
    if (o.profilePatch || emoActive) engine.clearVoiceProfile?.();
    engine.setVoiceProfile?.(activeProfile);
    if (o.tuning) {
      engine.setSpeechTuning?.(o.tuning);
    } else {
      const overrides = userTuningOverrides(st.tuning, st.modifiedTuning);
      if (overrides) engine.setSpeechTuning?.(overrides);
    }
  } else {
    engine.clearVoiceProfile?.();
    engine.setSpeechTuning?.(o.tuning ?? st.tuning);
  }
  const readingDefaults = applyWordTuning
    ? { f0Decl: 0.20932, vowelDurScale: 0.99, breathDyn: 0.05598, breathSpan: 1.09243 }
    : {};
  const profileExtras = applyWordTuning && activeProfile ? profilePlanExtras(activeProfile) : {};
  const effRate = emoActive && activeProfile?.rate !== undefined
    ? o.rate * activeProfile.rate
    : o.rate;
  const effF0 = emoActive && activeProfile?.f0Hz !== undefined
    ? activeProfile.f0Hz
    : o.f0;
  const effAccent = o.accent ?? (
    emoActive && activeProfile?.accent !== undefined
      ? activeProfile.accent
      : (applyWordTuning ? st.accent : undefined)
  );
  const plan = o.preplanned ?? planPhrases(phrases, {
    ...o,
    rate: effRate,
    f0: effF0,
    englishSpeech: o.ipaInput ? o.englishSpeech : useSpoken,
    accent: effAccent,
    overlap: o.overlap ?? (applyWordTuning ? st.overlap : undefined),
    phraseTaper: o.phraseTaper ?? (applyWordTuning ? st.phraseTaper : undefined),
    ...readingDefaults,
    ...profileExtras,
    ...(emoActive && o.emotion ? { emotion: o.emotion, emotionIntensity: emoInt } : {}),
    t0: 0,
  });
  const voiceClonePack =
    applyWordTuning && preset?.custom && preset.chcvVoiceId
      ? getSpeakerPackSync(preset.chcvVoiceId) ?? undefined
      : undefined;
  const voiceCloneModelUrl =
    voiceClonePack && typeof window !== "undefined"
      ? `${window.location.origin}/data/voice-clone.chvc.gz`
      : undefined;
  const payload = {
    gestures: plan.gestures.map((g: Gesture) => ({ ...g, targets: { ...g.targets } })),
    segments: plan.segments,
    end: plan.end,
    srcSpans: plan.srcSpans,
    cavitySpans: (useCjkCavity && !useNativeCjkCavity) ? [] : plan.cavitySpans,
    ...(voiceClonePack ? { voiceClonePack, voiceCloneModelUrl } : {}),
  };
  const id = engine.scheduleSpeech ? engine.scheduleSpeech(payload) : engine.schedule(payload);
  const intonations = phrases.map((p) => p.intonation ?? "statement");
  const hasFocus = phrases.some((p) => p.segments.some((s) => s.pitchRole === 1));
  current = { plan, offset: null, id, transcription: transcribe(phrases), intonations, hasFocus, words: wordSpans(phrases, plan) };
  for (const l of listeners) l(current);
  return current;
}

/** Say text: IPA, Chinese (Han or the ZH chip), Japanese (kana or JA chip), or words read as `lang`. */
export async function speakText(text: string, o: { ipa: boolean; lang?: SpeakLang; body: BodyMix; rate: number; f0: number; emotion?: Emotion; emotionIntensity?: number }): Promise<SpokenPlan | null> {
  if (!text.trim()) return null;
  // Preload custom cloned voice speaker pack from local IndexedDB into memory before synchronous speakPhrases()
  const activeSt = useSpeech.getState();
  if (activeSt.voicePresetId !== "default") {
    const activePreset = voicePresetById(activeSt.voicePresetId);
    if (activePreset?.custom && activePreset.chcvVoiceId) {
      await loadSpeakerPack(activePreset.chcvVoiceId);
    }
  }
  let phrases: Phrase[];
  const japanese = !o.ipa && (o.lang === "ja" || (hasKana(text) && !/[A-Za-z]/.test(text)));
  const chinese = !o.ipa && !japanese && (o.lang === "zh" || hasHan(text));
  if (o.ipa) phrases = ipaToPhrases(text);
  else if (japanese) {
    const st = useSpeech.getState();
    if (st.spokenProfile) {
      await Promise.all([
        g2p.loadProsodyFor(st.modelPrecision).catch(() => {}),
        g2p.loadJaCavity().catch(() => null),
        g2p.loadCjkCavityLora().catch(() => null),
        jaSeg.loadLexicon().catch(() => {}),
        jaSeg.loadProsody().catch(() => {}),
      ]);
      const jaRate = Math.max(0.65, Math.min(1.5, o.rate / READING_RATE));
      // Primary path: 100% pure-Rust/WASM JLEX0001 + CHCJ0001 (zero Python server required).
      if (jaSeg.prosodyLoaded) {
        const rustJa = planJapaneseNeural(text, { ...o, englishSpeech: false, rate: jaRate, t0: 0 });
        if (rustJa) {
          return speakPhrases(rustJa.phrases, { ...o, ipaInput: false, englishSpeech: false, spokenVoice: true, cavityLang: 2, preplanned: rustJa.plan });
        }
      }
      // Optional legacy fallback when pure-Rust CHCJ weights are absent: local /api/prosody-ja.
      const pja = await planJapaneseWithProsodyJa(text, { ...o, englishSpeech: false, rate: jaRate, t0: 0 });
      if (pja) {
        return speakPhrases(pja.phrases, { ...o, ipaInput: false, englishSpeech: false, spokenVoice: true, cavityLang: 2, preplanned: pja.plan });
      }
    }
    try {
      await jaSeg.load();
    } catch {
      // no segmenter: the line is still one heiban phrase
    }
    phrases = japanesePhrases(text, o.f0);
  } else if (chinese) {
    try {
      await zh.load();
    } catch {
      return null;
    }
    try {
      await zh.loadSegmenter();
    } catch {
      // the lexicon still reads; sandhi stays on the whole run
    }
    if (o.lang !== "zh") {
      try {
        await g2p.load();
      } catch {
        // an English word in the line still falls through to letter-to-sound
      }
    }
    const st = useSpeech.getState();
    if (st.spokenProfile) {
      await Promise.all([
        g2p.loadProsodyFor(st.modelPrecision).catch(() => {}),
        g2p.loadZhCavity().catch(() => null),
        g2p.loadCjkCavityLora().catch(() => null),
        zh.loadProsody().catch(() => {}),
      ]);
      const zhRate = Math.max(0.65, Math.min(1.5, o.rate / READING_RATE));
      // Primary path: 100% pure-Rust/WASM MandarinLexicon + CHCZ0001 (zero Python server required).
      if (zh.prosodyLoaded) {
        const rustZh = planMandarinNeural(text, { ...o, englishSpeech: false, rate: zhRate, t0: 0 }, st.voicePresetId === "default");
        if (rustZh) {
          return speakPhrases(rustZh.phrases, { ...o, ipaInput: false, englishSpeech: false, spokenVoice: true, cavityLang: 1, preplanned: rustZh.plan, profilePatch: rustZh.profilePatch, bodyOverride: rustZh.bodyMix });
        }
      }
      // Optional legacy fallback when pure-Rust CHCZ weights are absent: local /api/prosody-zh.
      const pzh = await planMandarinWithProsodyZh(text, { ...o, englishSpeech: false, rate: zhRate, t0: 0 }, "/api/prosody-zh", st.voicePresetId === "default");
      if (pzh) {
        return speakPhrases(pzh.phrases, { ...o, ipaInput: false, englishSpeech: false, spokenVoice: true, cavityLang: 1, preplanned: pzh.plan, profilePatch: pzh.profilePatch, bodyOverride: pzh.bodyMix });
      }
    }
    phrases = mandarinPhrases(text, o.f0);
  } else if (o.lang === "tr") phrases = turkishPhrases(text);
  else if (o.lang === "fi") phrases = finnishPhrases(text);
  else {
    try {
      await g2p.load();
    } catch {
      // dictionary unavailable: the letter-to-sound rules still work
    }
    const st = useSpeech.getState();
    if (st.spokenProfile) {
      const rawPhrases = g2p.toPhrasesRaw(text);
      if (rawPhrases.length) {
        const preset = st.voicePresetId !== "default" ? voicePresetById(st.voicePresetId) : undefined;
        const female = (o.body.female ?? 0) >= 0.5 || o.f0 > 145;
        // Primary path: Pure-Rust CHCF0002 + syntactic-safe neural phrasing (merges non-obstruent short Flat cuts
        // while keeping stop/affricate + obstruent/h boundaries and heavy-subject Continuation pauses).
        if (g2p.prosodyLoaded) {
          const synPhrases = g2p.toPhrases(text);
          const rustNeural = synPhrases.length ? refineEnglishPhrases(synPhrases) : null;
          if (rustNeural && rustNeural.length) {
            return speakPhrases(rustNeural, { ...o, ipaInput: false, englishSpeech: true });
          }
        }
        // Fallback when local CHCF weights are unavailable: local GPU G384 server (/api/prosody-g384)
        const emoInt = o.emotionIntensity ?? st.emotionIntensity;
        const emoActive = !!o.emotion && o.emotion !== "neutral" && emoInt > 1e-4;
        const activeProfile =
          emoActive && o.emotion
            ? applyEmotion(preset?.profile ? { ...preset.profile, f0Hz: o.f0 } : undefined, o.emotion, female, emoInt)
            : preset?.profile;
        const profileExtras = activeProfile ? profilePlanExtras(activeProfile) : {};
        const effRate = emoActive && activeProfile?.rate !== undefined ? o.rate * activeProfile.rate : o.rate;
        const effF0 = emoActive && activeProfile?.f0Hz !== undefined ? activeProfile.f0Hz : o.f0;
        const g384 = await planEnglishWithG384(text, rawPhrases, {
          ...o,
          rate: effRate,
          f0: effF0,
          englishSpeech: true,
          accent: emoActive && activeProfile?.accent !== undefined ? activeProfile.accent : st.accent,
          overlap: st.overlap,
          phraseTaper: st.phraseTaper,
          f0Decl: 0.20932,
          vowelDurScale: 0.99,
          breathDyn: 0.05598,
          breathSpan: 1.09243,
          ...profileExtras,
          ...(emoActive && o.emotion ? { emotion: o.emotion, emotionIntensity: emoInt } : {}),
          t0: 0,
        });
        if (g384) {
          return speakPhrases(g384.phrases, { ...o, ipaInput: false, englishSpeech: true, preplanned: g384.plan });
        }
      }
    }
    phrases = g2p.toPhrases(text);
  }
  if (!phrases.length) return null;
  return speakPhrases(phrases, {
    ...o,
    ipaInput: o.ipa,
    englishSpeech: !chinese && !japanese && (o.ipa || (o.lang ?? "en") === "en"),
    ...(chinese ? { spokenVoice: true, cavityLang: 1 } : japanese ? { spokenVoice: true, cavityLang: 2 } : {}),
  });
}

export function stopSpeaking(): void {
  engine.setSpokenEnglish(false);
  engine.stopSpeech();
  if (current) cutId = current.id;
}

/** Whether an utterance is sounding: scheduled (or waiting for the worklet) and not over or stopped. */
export function speakingNow(): boolean {
  const p = current;
  if (!p || p.id === cutId || p.id < -999) return false;
  const t = engine.voiceClock();
  if (p.offset === null || t === null) return true;
  return t - p.offset < p.plan.end;
}

/** The word being spoken now (null between words and once the speech is over or stopped). */
export function spokenWordNow(): { key: string; text: string } | null {
  const p = current;
  const t = engine.voiceClock();
  if (!p || p.offset === null || t === null || p.id === cutId) return null;
  const pt = t - p.offset;
  const i = p.words.findIndex((w) => pt >= w.t0 && pt < w.t1 + 0.05);
  return i < 0 ? null : { key: `${p.id}:${i}`, text: p.words[i].text };
}

// ---- in the plugin: what Rust is saying

/** `spokenLine` values: bridge's NOT_SPEAKING and SAYING_PAD. */
const NOT_SPEAKING = -1, SAYING_PAD = -2;
let spokenSerial = -1;

/** Rust's spoken serial changed: fetch that plan, unless it has been replaced since it started. */
export async function followSpoken(serial: number, line: number, generation: number, t0: number): Promise<void> {
  if (serial === spokenSerial) return;
  spokenSerial = serial;
  // what was sounding has stopped, whether or not the reply below is usable
  if (current) cutId = current.id;
  if (line === NOT_SPEAKING) return;
  const r = await fetch(line === SAYING_PAD ? "/speech/pad" : `/speech/${line}`, { cache: "no-store" });
  if (!r.ok) return;
  const got = (await r.json()) as { generation: number; phrases: Phrase[]; plan: Plan };
  // a plan from another generation isn't what's sounding, and another line may have started by now
  if (got.generation !== generation || serial !== spokenSerial) return;
  const intonations = got.phrases.map((p) => p.intonation ?? "statement");
  const hasFocus = got.phrases.some((p) => p.segments.some((s) => s.pitchRole === 1));
  current = { plan: got.plan, offset: t0, id: serial, transcription: transcribe(got.phrases), intonations, hasFocus, words: wordSpans(got.phrases, got.plan) };
  for (const l of listeners) l(current);
}
