/**
 * UNIVERSAL THROAT // VOCAL PHYSICS STUDIO
 * Consumer-friendly modern dark speech studio:
 * - Left: Full-bleed clean 3D vocal anatomy with a floating "View" popover for optional overlays
 * - Right: Focused speech composer (language, text, examples, speak, rate, emotion) + visual voice cards + voice cloning
 * - Slide-over "Advanced / Lab" drawer (closed by default) housing the 12 physics sliders & airway diagnostics
 */
import { lazy, Suspense, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import "./speakStudio.css";
import { useStore } from "./store.ts";
import { engine } from "../audio/AudioEngine.ts";
import { canRecord, formatFileSize, formatRecordDuration, recordingFileBase, StageRecorder } from "../song/record.ts";
import { speakingF0 } from "./body.ts";
import {
  CLONED_VOICE_PRESETS,
  DEFAULT_ENGLISH_PRESET_ID,
  JAPANESE_VOICE_PRESETS,
  MANDARIN_VOICE_PRESETS,
  addCustomVoicePreset,
  cloneVoiceFromClips,
  defaultEnglishPresetId,
  defaultJapanesePresetId,
  defaultMandarinPresetId,
  deleteChcv8Voice,
  formatCloneDiagnostics,
  getCustomVoicePresets,
  isEnglishClonePreset,
  isJapaneseVoicePreset,
  isMandarinVoicePreset,
  morphedPresetF0,
  presetBodyMix,
  removeCustomVoicePreset,
  subscribeCustomVoices,
  voicePresetById,
  type VoicePresetItem,
} from "./voicePresets.ts";
import { AnatomyView } from "./components/AnatomyView.tsx";
import { ScoreView } from "./components/ScoreView.tsx";
import { TubeView } from "./components/TubeView.tsx";
import { Stroboscope } from "./components/Stroboscope.tsx";
import { speechInfo, speechSlots, speechWords } from "./components/SpeakPanel.tsx";
import type { InfoFn, SlotsFn } from "./components/AnatomyView.tsx";
import { V } from "./colors.ts";
import {
  currentPlan,
  DEFAULT_PLANNER_TUNING,
  onPlan,
  preloadEnglishDict,
  READING_RATE,
  speakingNow,
  speakPhrases,
  speakText,
  spokenDefaultsFor,
  stopSpeaking,
  useSpeech,
} from "./speech.ts";
import { skippedLines } from "./skipped.ts";
import { BEAT_PRESETS, BEAT_SOUNDS, CREATURES, creatureById, getAssetDownloadState, subscribeAssetDownload, tokenizeIpa, type CreatureDef, type Emotion } from "../wasm/engine.ts";
import { orderedCreatures } from "./creatureVisuals.ts";
import { useLiveCreature } from "./creatureLive.ts";
import { setUiLang, uiText, useUiLang, type UiLang } from "./i18n.ts";
import { ChristmasGarland, ChristmasSnowCanvas, SantaHatIcon, SnowflakeIcon } from "./components/ChristmasDecor.tsx";
import { VoiceAccessoryIcon } from "./components/VoiceAccessoryIcon.tsx";

const AnatomyView3D = lazy(() => import("./components/AnatomyView3D.tsx").then((m) => ({ default: m.AnatomyView3D })));
const CreatureView3D = lazy(() => import("./components/CreatureView3D.tsx").then((m) => ({ default: m.CreatureView3D })));
const CreatureView = lazy(() => import("./components/CreatureView.tsx").then((m) => ({ default: m.CreatureView })));

/** Cute animal-face toggle icon shared between the human composer and creature header. */
function CreatureSwitchIcon() {
  return (
    <svg className="st-creature-icon" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
      <path
        d="M5.2 9.4 4.3 4.6c-.1-.5.5-.9 1-.6l4 2.4a8.2 8.2 0 0 1 5.4 0l4-2.4c.5-.3 1.1.1 1 .6l-.9 4.8c.8 1.2 1.2 2.5 1.2 4 0 4-3.6 6.8-8 6.8s-8-2.8-8-6.8c0-1.5.4-2.8 1.2-4Z"
        fill="currentColor"
        fillOpacity="0.16"
        stroke="currentColor"
        strokeWidth="1.65"
        strokeLinejoin="round"
      />
      <circle cx="9.1" cy="12.7" r="1.25" fill="currentColor" />
      <circle cx="14.9" cy="12.7" r="1.25" fill="currentColor" />
      <circle cx="6.8" cy="14.7" r="1.15" fill="#ff7b93" fillOpacity="0.65" />
      <circle cx="17.2" cy="14.7" r="1.15" fill="#ff7b93" fillOpacity="0.65" />
      <path
        d="M10.9 14.3h2.2l-1.1 1.1-1.1-1.1Zm-1.2 2c.6.8 1.7.8 2.3 0 .6.8 1.7.8 2.3 0"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.35"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function useLiveBeatStep(active: boolean): number {
  const [step, setStep] = useState(-1);
  useEffect(() => {
    if (!active) {
      setStep(-1);
      return;
    }
    let raf = 0;
    const loop = () => {
      const s = engine.latest?.beatStep ?? -1;
      setStep((prev) => (prev === s ? prev : s));
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [active]);
  return step;
}

const studioBeatSlots: SlotsFn = (_m, a, f) => [
  { label: "Jaw", value: a.jaw.toFixed(1), unit: "cm", color: V.red },
  { label: "Lips", value: a.lipAp < 0.05 ? "Sealed" : a.lipWidth < 0.55 ? "Round" : "Open", color: V.pink },
  { label: "Larynx", value: `${a.larynx >= 0 ? "+" : ""}${a.larynx.toFixed(1)}`, unit: "cm", color: V.green },
  { label: "Soft palate", value: f.velumPort > 0.02 ? "Open" : "Shut", color: V.white },
];
const studioBeatInfo: InfoFn = () => [];

function formatCreatureParam(v: number, p: CreatureDef["params"][number]): string {
  const digits = p.digits ?? (p.max - p.min <= 2 ? 2 : v < 100 && p.log ? 1 : 0);
  const unit = p.unit ? ` ${p.unit}` : "";
  return `${v.toFixed(digits)}${unit}`;
}

type StudioLang = "en" | "zh" | "ja";

const EXAMPLES: Record<StudioLang, string[]> = {
  en: [
    "Hello. Can you hear me?",
    "She *really* meant it, didn't she?",
    "The bright, clear river runs over there!",
    "Every sound here is air moving through a throat.",
  ],
  zh: ["你好，听得见吗？", "今天天气真不错。", "她在海边卖贝壳。"],
  ja: ["こんにちは、聞こえますか？", "今日はいい天気ですね。", "海辺で貝殻を売っています。"],
};

const QUICK_CONSONANTS = ["p", "b", "t", "d", "k", "g", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "tʃ", "dʒ", "m", "n", "ŋ", "l", "ɹ", "w", "j", "h"];

interface VoiceCardMeta {
  name: string;
  desc: string;
  code?: string;
  pitch: string;
}

/** Parse a VoicePresetItem into a clean user-friendly title, timbre subtitle, and pitch tag. */
function parseVoiceCard(preset: VoicePresetItem, uiLang: UiLang): VoiceCardMeta {
  const raw =
    uiLang === "zh"
      ? preset.label
      : uiLang === "ja"
        ? (preset.labelJa ?? preset.labelEn ?? preset.label)
        : (preset.labelEn ?? preset.label);
  const cleaned = raw.replace(/\s*~\s*\d+\s*Hz/i, "").trim();
  const parts = cleaned.split(/\s*·\s*/);
  const pitch = `${Math.round(preset.f0Hz)} Hz`;

  // English presets have a 2-letter studio code like "FA · Bright Female" -> lead with the descriptive name
  if (parts.length >= 2 && /^[A-Z]{2}$/.test(parts[0])) {
    return { name: parts.slice(1).join(" · "), desc: parts[0], code: parts[0], pitch };
  }
  if (parts.length >= 2) {
    return { name: parts[0], desc: parts.slice(1).join(" · "), pitch };
  }
  return { name: cleaned || preset.id, desc: "", pitch };
}

interface VarSliderProps {
  label: string;
  title: string;
  value: number;
  defaultVal: number;
  min: number;
  max: number;
  step: number;
  display: string;
  resetHint: string;
  onChange: (v: number) => void;
}

function VarSlider({ label, title, value, defaultVal, min, max, step, display, resetHint, onChange }: VarSliderProps) {
  const pct = Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100));
  const defPct = Math.max(0, Math.min(100, ((defaultVal - min) / (max - min)) * 100));
  const modified = Math.abs(value - defaultVal) > step * 1.5;
  return (
    <label
      className={`st-var${modified ? " modified" : ""}`}
      title={`${title} (${resetHint})`}
      onDoubleClick={() => onChange(defaultVal)}
    >
      <span className="st-var-name">{label}</span>
      <span className="st-var-track">
        <span className="st-var-notch" style={{ left: `${defPct}%` }} />
        <input
          className="st-slider"
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          style={{ "--pct": `${pct}%` } as React.CSSProperties}
          onChange={(e) => onChange(Number(e.target.value))}
        />
      </span>
      <span className="st-var-val">{display}</span>
    </label>
  );
}

interface VoiceCardButtonProps {
  preset: VoicePresetItem;
  active: boolean;
  uiLang: UiLang;
  genderLabel: string;
  onSelect: () => void;
  onDelete?: () => void;
  deleteTitle?: string;
  onDownload?: () => void;
  downloadTitle?: string;
}

function VoiceCardButton({ preset, active, uiLang, genderLabel, onSelect, onDelete, deleteTitle, onDownload, downloadTitle }: VoiceCardButtonProps) {
  const meta = parseVoiceCard(preset, uiLang);
  return (
    <div className={`st-voice-card${active ? " active" : ""}${preset.custom ? " custom" : ""}`}>
      <button type="button" className="st-voice-card-btn" onClick={onSelect} aria-pressed={active}>
        <div className="st-voice-card-top">
          <span className="st-voice-name-wrap">
            {!preset.custom && <VoiceAccessoryIcon presetId={preset.id} lang={uiLang} />}
            <span className="st-voice-name">{meta.name}</span>
          </span>
          <span className={`st-voice-dot${active ? " on" : ""}`} aria-hidden="true" />
        </div>
        <div className="st-voice-card-meta">
          <span className="st-voice-desc">{preset.custom ? "WebGPU · ~700B" : meta.desc || genderLabel}</span>
          <span className="st-voice-tag">
            {genderLabel} · {meta.pitch}
          </span>
        </div>
      </button>
      {onDownload && (
        <button
          type="button"
          className="st-voice-dl"
          onClick={(e) => {
            e.stopPropagation();
            onDownload();
          }}
          title={downloadTitle}
          aria-label={downloadTitle}
        >
          JSON
        </button>
      )}
      {onDelete && (
        <button
          type="button"
          className="st-voice-del"
          onClick={(e) => {
            e.stopPropagation();
            onDelete();
          }}
          title={deleteTitle}
          aria-label={deleteTitle}
        >
          ×
        </button>
      )}
    </div>
  );
}

export function SpeakStudio() {
  const started = useStore((s) => s.started);
  const startError = useStore((s) => s.startError);
  const overloaded = useStore((s) => s.overloaded);
  const volume = useStore((s) => s.volume);
  const setVolume = useStore((s) => s.setVolume);
  const body = useStore((s) => s.body);
  const previewBody = useStore((s) => s.previewBody);
  const setBody = useStore((s) => s.setBody);
  const f0 = useStore((s) => s.source.f0);
  const setSource = useStore((s) => s.setSource);
  const view = useStore((s) => s.view);
  const setView = useStore((s) => s.setView);
  const mode = useStore((s) => s.mode);
  const setMode = useStore((s) => s.setMode);
  const creature = useStore((s) => s.creature);
  const cparams = useStore((s) => s.cparams);
  const hold = useStore((s) => s.hold);
  const setCreature = useStore((s) => s.setCreature);
  const setCParam = useStore((s) => s.setCParam);
  const playCall = useStore((s) => s.playCall);
  const toggleBreath = useStore((s) => s.toggleBreath);
  const beat = useStore((s) => s.beat);
  const mic = useStore((s) => s.mic);
  const setBeatPlaying = useStore((s) => s.setBeatPlaying);
  const loadBeatPreset = useStore((s) => s.loadBeatPreset);
  const beatHit = useStore((s) => s.beatHit);
  const toggleBeatStep = useStore((s) => s.toggleBeatStep);
  const setBeatTempo = useStore((s) => s.setBeatTempo);
  const setMic = useStore((s) => s.setMic);
  const isBestiary = mode === "bestiary";
  const isBeatbox = mode === "beatbox";
  const activeCreature = creatureById(creature);
  const liveCreature = useLiveCreature(isBestiary ? creature : "");
  const creatureSounding = isBestiary && Boolean(liveCreature?.call || (liveCreature && liveCreature.gate > 0.05));
  const beatStepNow = useLiveBeatStep(isBeatbox);
  const [litPad, setLitPad] = useState<string | null>(null);
  const litPadTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const start = useStore((s) => s.start);
  const uiLang = useUiLang();
  const t = uiText(uiLang);
  const dl = useSyncExternalStore(subscribeAssetDownload, getAssetDownloadState, getAssetDownloadState);
  const dlPct = dl.totalBytes > 0 ? Math.min(100, Math.round((dl.loadedBytes / dl.totalBytes) * 100)) : null;

  const {
    text,
    ipa,
    lang,
    rate,
    voicePresetId,
    emotion,
    emotionIntensity,
    modelPrecision,
    modelSwitching,
    tuning,
    accent,
    phraseTaper,
    edit,
    setVoicePreset,
    setEmotion,
    setEmotionIntensity,
    setModelPrecision,
    setTuning,
    setPlanner,
    resetTuning,
  } = useSpeech();

  const [busy, setBusy] = useState(false);
  const [live, setLive] = useState({ speaking: false, error: null as string | null });
  const speakSeqRef = useRef(0);
  const [customPresets, setCustomPresets] = useState<readonly VoicePresetItem[]>(() => getCustomVoicePresets());
  const [cloneOpen, setCloneOpen] = useState(false);
  const [cloneFiles, setCloneFiles] = useState<File[]>([]);
  const [cloneName, setCloneName] = useState("");
  const [cloneBusy, setCloneBusy] = useState(false);
  const [cloneDragOver, setCloneDragOver] = useState(false);
  const [cloneStatus, setCloneStatus] = useState<string | null>(null);
  const [cloneError, setCloneError] = useState<string | null>(null);
  const cloneInputRef = useRef<HTMLInputElement>(null);
  const [micRecState, setMicRecState] = useState<"idle" | "recording">("idle");
  const [micSecLeft, setMicSecLeft] = useState(5);
  const micRecorderRef = useRef<MediaRecorder | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micChunksRef = useRef<Blob[]>([]);
  const micTickRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const micAutoStopRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const [viewMenuOpen, setViewMenuOpen] = useState(false);
  const [viewPinned, setViewPinned] = useState(false);
  const viewPinnedRef = useRef(false);
  viewPinnedRef.current = viewPinned;
  const viewHoverRef = useRef(false);
  const viewCloseTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const viewMenuRef = useRef<HTMLDivElement>(null);
  const stageViewportRef = useRef<HTMLDivElement>(null);
  const recSupported = useMemo(() => canRecord(), []);
  const [recState, setRecState] = useState<"idle" | "starting" | "recording" | "saving">("idle");
  const [recMs, setRecMs] = useState(0);
  const [recClip, setRecClip] = useState<{ file: File; url: string; durationMs: number; ext: "mp4" | "webm" } | null>(null);
  const [recPreviewOpen, setRecPreviewOpen] = useState(false);
  const [recError, setRecError] = useState<string | null>(null);
  const recorderRef = useRef<StageRecorder | null>(null);
  const recStartAtRef = useRef(0);

  const cancelViewClose = () => {
    if (viewCloseTimerRef.current !== null) {
      clearTimeout(viewCloseTimerRef.current);
      viewCloseTimerRef.current = null;
    }
  };

  const openViewHover = (e: React.PointerEvent) => {
    if (e.pointerType === "touch") return;
    cancelViewClose();
    viewHoverRef.current = true;
    setViewMenuOpen(true);
  };

  const scheduleViewClose = (e?: React.PointerEvent) => {
    if (e && e.pointerType === "touch") return;
    viewHoverRef.current = false;
    if (viewPinnedRef.current) return;
    cancelViewClose();
    viewCloseTimerRef.current = setTimeout(() => {
      viewCloseTimerRef.current = null;
      if (!viewHoverRef.current && !viewPinnedRef.current) {
        setViewMenuOpen(false);
      }
    }, 220);
  };

  const closeView = () => {
    cancelViewClose();
    viewHoverRef.current = false;
    setViewPinned(false);
    setViewMenuOpen(false);
  };

  const toggleViewPin = () => {
    cancelViewClose();
    if (viewPinned) {
      closeView();
    } else {
      setViewPinned(true);
      setViewMenuOpen(true);
    }
  };

  const ageDraggingRef = useRef(false);
  const pendingAgeChildRef = useRef<number | null>(null);
  const [labOpen, setLabOpen] = useState(false);
  const [labPinned, setLabPinned] = useState(false);
  const labPinnedRef = useRef(false);
  labPinnedRef.current = labPinned;
  const labHoverRef = useRef(false);
  const labDraggingRef = useRef(false);
  const labCloseTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const labTriggerRef = useRef<HTMLButtonElement>(null);
  const labDrawerRef = useRef<HTMLElement>(null);
  const [labTab, setLabTab] = useState<"physics" | "monitor">("physics");
  const [monitorTab, setMonitorTab] = useState<"score" | "airway" | "ipa">("score");
  const [moreVoicesOpen, setMoreVoicesOpen] = useState(false);
  const christmas = true;

  const cancelLabClose = () => {
    if (labCloseTimerRef.current !== null) {
      clearTimeout(labCloseTimerRef.current);
      labCloseTimerRef.current = null;
    }
  };

  const openLabHover = (e: React.PointerEvent) => {
    if (e.pointerType === "touch") return;
    cancelLabClose();
    labHoverRef.current = true;
    setLabOpen(true);
  };

  const scheduleLabClose = (e?: React.PointerEvent) => {
    if (e && e.pointerType === "touch") return;
    labHoverRef.current = false;
    if (labPinnedRef.current || labDraggingRef.current) return;
    cancelLabClose();
    labCloseTimerRef.current = setTimeout(() => {
      labCloseTimerRef.current = null;
      if (!labHoverRef.current && !labPinnedRef.current && !labDraggingRef.current) {
        setLabOpen(false);
      }
    }, 260);
  };

  const closeLab = () => {
    cancelLabClose();
    labHoverRef.current = false;
    labDraggingRef.current = false;
    setLabPinned(false);
    setLabOpen(false);
  };

  const toggleLabPin = () => {
    cancelLabClose();
    if (labPinned) {
      closeLab();
    } else {
      setLabPinned(true);
      setLabOpen(true);
    }
  };

  const clearMicTimers = () => {
    if (micTickRef.current !== null) {
      clearInterval(micTickRef.current);
      micTickRef.current = null;
    }
    if (micAutoStopRef.current !== null) {
      clearTimeout(micAutoStopRef.current);
      micAutoStopRef.current = null;
    }
  };

  const cleanupMicStream = () => {
    clearMicTimers();
    micStreamRef.current?.getTracks().forEach((tr) => tr.stop());
    micStreamRef.current = null;
    micRecorderRef.current = null;
  };

  useEffect(() => () => {
    cancelLabClose();
    cancelViewClose();
    cleanupMicStream();
    if (litPadTimerRef.current !== null) clearTimeout(litPadTimerRef.current);
  }, []);

  const triggerBeatPad = (id: string) => {
    beatHit(id);
    setLitPad(id);
    if (litPadTimerRef.current !== null) clearTimeout(litPadTimerRef.current);
    litPadTimerRef.current = setTimeout(() => setLitPad(null), 160);
  };
  const triggerBeatPadRef = useRef(triggerBeatPad);
  triggerBeatPadRef.current = triggerBeatPad;

  useEffect(() => {
    if (!isBeatbox) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT")) return;
      const idx = "1234567890".indexOf(e.key);
      if (idx >= 0 && idx < BEAT_SOUNDS.length) {
        triggerBeatPadRef.current(BEAT_SOUNDS[idx].id);
        e.preventDefault();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isBeatbox]);

  const getStageCanvases = (): HTMLCanvasElement[] => {
    const vp = stageViewportRef.current;
    if (!vp) return [];
    const list: HTMLCanvasElement[] = [];
    const primary = vp.querySelector<HTMLCanvasElement>(".anatomy canvas");
    if (primary) list.push(primary);
    const snow = vp.querySelector<HTMLCanvasElement>("canvas.st-xmas-snow");
    if (snow) list.push(snow);
    return list;
  };

  const stopRecording = async (notice?: string) => {
    const rec = recorderRef.current;
    if (!rec) return;
    recorderRef.current = null;
    setRecState("saving");
    const durationMs = Math.max(0, performance.now() - recStartAtRef.current);
    try {
      const file = await rec.stop(recordingFileBase());
      const url = URL.createObjectURL(file);
      setRecClip({ file, url, durationMs, ext: rec.ext });
      setRecPreviewOpen(false);
      setRecError(notice ?? null);
    } catch (err) {
      setRecError(uiText().recError(err instanceof Error ? err.message : String(err)));
    } finally {
      setRecState("idle");
    }
  };

  const startRecording = async () => {
    if (recState !== "idle") return;
    setRecError(null);
    setRecPreviewOpen(false);
    setRecClip(null);
    setRecState("starting");
    try {
      await start();
      await engine.start();
      if (!useStore.getState().started) {
        setRecError(uiText().recNoAudio);
        setRecState("idle");
        return;
      }
      const audio = engine.recordStream();
      if (!audio) {
        setRecError(uiText().recNoAudio);
        setRecState("idle");
        return;
      }
      if (!getStageCanvases().length) {
        setRecError(uiText().recNoCanvas);
        setRecState("idle");
        return;
      }
      const rec = new StageRecorder(getStageCanvases, audio, {
        onUnexpectedStop: () => {
          if (recorderRef.current === rec) {
            recorderRef.current = null;
            setRecState("idle");
            setRecError(uiText().recError("recorder stopped"));
          }
        },
      });
      recorderRef.current = rec;
      recStartAtRef.current = performance.now();
      setRecMs(0);
      setRecState("recording");
    } catch (err) {
      setRecError(uiText().recError(err instanceof Error ? err.message : String(err)));
      setRecState("idle");
    }
  };

  useEffect(() => {
    if (recState !== "recording") return;
    const id = setInterval(() => {
      setRecMs(Math.max(0, performance.now() - recStartAtRef.current));
    }, 200);
    return () => clearInterval(id);
  }, [recState]);

  useEffect(
    () =>
      engine.onRebuilt(() => {
        if (recorderRef.current) void stopRecording(uiText().recRebuiltNotice);
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  useEffect(() => () => void (recClip && URL.revokeObjectURL(recClip.url)), [recClip]);

  useEffect(
    () => () => {
      recorderRef.current?.cancel();
      recorderRef.current = null;
    },
    [],
  );

  useEffect(() => {
    if (!recPreviewOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setRecPreviewOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [recPreviewOpen]);

  const [trans, setTrans] = useState(currentPlan()?.transcription ?? "");
  const [tags, setTags] = useState<string[]>([]);
  const [padVowel, setPadVowel] = useState("ɑ");

  useEffect(() => subscribeCustomVoices(() => setCustomPresets(getCustomVoicePresets())), []);

  useEffect(() => {
    preloadEnglishDict();
    const initLang: StudioLang = uiLang === "zh" || uiLang === "ja" ? uiLang : "en";
    edit({ text: EXAMPLES[initLang][0], ipa: false, lang: initLang, rate: READING_RATE });
    if (voicePresetId === "default" || !voicePresetById(voicePresetId)) {
      pickVoicePreset(
        initLang === "zh"
          ? defaultMandarinPresetId(body)
          : initLang === "ja"
            ? defaultJapanesePresetId(body)
            : DEFAULT_ENGLISH_PRESET_ID,
      );
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Lightweight polling for active speaking state & engine errors
  useEffect(() => {
    const id = setInterval(() => {
      const spk = speakingNow();
      const err = engine.error;
      setLive((prev) => (prev.speaking === spk && prev.error === err ? prev : { speaking: spk, error: err }));
    }, 80);
    return () => clearInterval(id);
  }, []);

  useEffect(
    () =>
      onPlan((p) => {
        setTrans(p?.transcription ?? "");
        if (!p) {
          setTags([]);
          return;
        }
        const next = Array.from(new Set(p.intonations.map((x) => x.toUpperCase())));
        if (p.hasFocus) next.unshift("FOCUS");
        setTags(next.slice(0, 4));
      }),
    [],
  );

  // Close floating View popover on outside click; Escape closes popover or Lab panel; release slider drag safely
  useEffect(() => {
    if (!viewMenuOpen && !labOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node;
      if (viewMenuOpen && viewMenuRef.current && !viewMenuRef.current.contains(target)) {
        closeView();
      }
      if (
        labOpen &&
        labPinnedRef.current &&
        labDrawerRef.current &&
        !labDrawerRef.current.contains(target) &&
        labTriggerRef.current &&
        !labTriggerRef.current.contains(target)
      ) {
        closeLab();
      }
    };
    const onPointerUp = () => {
      if (!labDraggingRef.current) return;
      labDraggingRef.current = false;
      if (!labHoverRef.current && !labPinnedRef.current) {
        scheduleLabClose();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (viewMenuOpen) closeView();
        else if (labOpen) closeLab();
      }
    };
    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", onPointerUp);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
      window.removeEventListener("keydown", onKeyDown);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [viewMenuOpen, labOpen]);

  const skipped = useMemo(() => (ipa ? skippedLines(text) : []), [ipa, text]);
  const realistic = view.style === "realistic";
  const baseTuning = useMemo(() => spokenDefaultsFor(body), [body]);
  const baseTaper = DEFAULT_PLANNER_TUNING.phraseTaper;

  const pickVoicePreset = (id: string) => {
    const preset = voicePresetById(id);
    if (!preset) return;
    setVoicePreset(preset.id);
    setBody(presetBodyMix(preset));
    setSource({ f0: preset.f0Hz });
    setPlanner({ accent: preset.accent });
    if (typeof preset.rate === "number" && Number.isFinite(preset.rate)) {
      edit({ rate: preset.rate });
    }
    if (started) engine.setVoiceProfile(preset.profile);
  };

  const activePresetId = voicePresetById(voicePresetId)
    ? voicePresetId
    : lang === "zh"
      ? defaultMandarinPresetId(body)
      : lang === "ja"
        ? defaultJapanesePresetId(body)
        : DEFAULT_ENGLISH_PRESET_ID;

  const activePresetItem = useMemo(
    () => (activePresetId !== "default" ? voicePresetById(activePresetId) : undefined),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [activePresetId, customPresets],
  );
  const defaultF0Val = Math.round(activePresetItem ? morphedPresetF0(activePresetItem, body) : speakingF0(body));
  const baseAccent = activePresetItem ? activePresetItem.accent : DEFAULT_PLANNER_TUNING.accent;

  const hasPhysicsEdits = useMemo(() => {
    return (
      Math.abs(tuning.chinkScale - baseTuning.chinkScale) > 0.02 ||
      Math.abs(tuning.oqOffset - baseTuning.oqOffset) > 0.015 ||
      Math.abs(tuning.f0PerCm - baseTuning.f0PerCm) > 0.02 ||
      Math.abs(tuning.sheenScale - baseTuning.sheenScale) > 0.03 ||
      Math.abs(tuning.articZeta - baseTuning.articZeta) > 0.02 ||
      Math.abs(tuning.lipRad - baseTuning.lipRad) > 0.03 ||
      Math.abs(tuning.wallDamping - baseTuning.wallDamping) > 0.03 ||
      Math.abs(tuning.turbScale - baseTuning.turbScale) > 0.03 ||
      Math.abs(tuning.phraseRough - baseTuning.phraseRough) > 0.02 ||
      Math.abs(f0 - defaultF0Val) > 2 ||
      Math.abs(accent - baseAccent) > 0.015 ||
      Math.abs(phraseTaper - baseTaper) > 0.002 ||
      tuning.nasalOpen < 0.5
    );
  }, [tuning, baseTuning, f0, defaultF0Val, accent, baseAccent, phraseTaper, baseTaper]);

  const runCloneClips = async (clips: { blob: Blob; filename: string }[], autoSpeak = false) => {
    if (!clips.length || cloneBusy) return;
    setCloneBusy(true);
    setCloneError(null);
    setCloneStatus(null);
    try {
      const res = await cloneVoiceFromClips(clips, {
        mode: "fast",
        sex: "auto",
        name: cloneName.trim(),
      });
      const saved = addCustomVoicePreset(res.preset);
      pickVoicePreset(saved.id);
      if (lang !== "en" || ipa) edit({ lang: "en", ipa: false });
      setCloneFiles([]);
      setCloneName("");
      if (cloneInputRef.current) cloneInputRef.current.value = "";
      setCloneStatus(formatCloneDiagnostics(saved, { durationSec: res.durationSec, elapsedSec: res.elapsedSec }));
      if (autoSpeak) {
        const sampleText =
          lang === "zh" || lang === "ja"
            ? EXAMPLES.en[2]
            : useSpeech.getState().text.trim() || EXAMPLES.en[2];
        edit({ text: sampleText, lang: "en", ipa: false });
        void speakTextNow(sampleText, "en");
      }
    } catch (err) {
      setCloneError(err instanceof Error ? err.message : String(err));
    } finally {
      setCloneBusy(false);
    }
  };

  const handleCloneSubmit = async () => {
    if (!cloneFiles.length || cloneBusy) return;
    const clips = cloneFiles.slice(0, 6).map((f) => ({ blob: f, filename: f.name }));
    await runCloneClips(clips, true);
  };

  const stopMicClone = () => {
    clearMicTimers();
    const rec = micRecorderRef.current;
    if (rec && rec.state !== "inactive") {
      try {
        rec.stop();
      } catch {
        cleanupMicStream();
        setMicRecState("idle");
      }
    } else {
      cleanupMicStream();
      setMicRecState("idle");
    }
  };

  const startMicClone = async () => {
    if (cloneBusy) return;
    if (micRecState === "recording") {
      stopMicClone();
      return;
    }
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setCloneError(t.cloneMicUnsupported);
      return;
    }
    setCloneError(null);
    setCloneStatus(null);
    stopSpeaking();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      micStreamRef.current = stream;
      micChunksRef.current = [];
      const preferred = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"].find(
        (m) => typeof MediaRecorder.isTypeSupported === "function" && MediaRecorder.isTypeSupported(m),
      );
      const rec = preferred ? new MediaRecorder(stream, { mimeType: preferred }) : new MediaRecorder(stream);
      micRecorderRef.current = rec;
      rec.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) micChunksRef.current.push(ev.data);
      };
      rec.onstop = () => {
        const chunks = micChunksRef.current.slice();
        const mime = rec.mimeType || "audio/webm";
        cleanupMicStream();
        setMicRecState("idle");
        if (!chunks.length) return;
        const ext = mime.includes("mp4") ? "m4a" : "webm";
        const blob = new Blob(chunks, { type: mime });
        void runCloneClips([{ blob, filename: `mic-clone.${ext}` }], true);
      };
      rec.start();
      setMicRecState("recording");
      const startedAt = Date.now();
      const DURATION_MS = 5200;
      setMicSecLeft(5);
      micTickRef.current = setInterval(() => {
        const left = Math.max(1, Math.ceil((DURATION_MS - (Date.now() - startedAt)) / 1000));
        setMicSecLeft(left);
      }, 200);
      micAutoStopRef.current = setTimeout(() => stopMicClone(), DURATION_MS);
    } catch (err) {
      cleanupMicStream();
      setMicRecState("idle");
      setCloneError(err instanceof Error ? err.message : t.cloneMicUnsupported);
    }
  };

  const downloadVoiceProfile = (preset: VoicePresetItem) => {
    const payload = JSON.stringify(
      {
        name: preset.labelEn ?? preset.label,
        body: preset.body,
        f0Hz: preset.f0Hz,
        accent: preset.accent,
        profile: preset.profile,
      },
      null,
      2,
    );
    const blob = new Blob([payload], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const slug = (preset.labelEn ?? preset.id).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "voice";
    a.href = url;
    a.download = `${slug}.voice.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleDeleteClone = (target: VoicePresetItem) => {
    if (!target.custom) return;
    stopSpeaking();
    removeCustomVoicePreset(target.id);
    if (target.chcvVoiceId) void deleteChcv8Voice(target.chcvVoiceId);
    if (activePresetId === target.id) {
      pickVoicePreset(
        lang === "zh"
          ? defaultMandarinPresetId(body)
          : lang === "ja"
            ? defaultJapanesePresetId(body)
            : DEFAULT_ENGLISH_PRESET_ID,
      );
    }
    setCloneStatus(null);
    setCloneError(null);
  };

  const speakTextNow = async (overrideText?: string, overrideLang?: StudioLang) => {
    const seq = ++speakSeqRef.current;
    setBusy(true);
    try {
      await start();
      if (seq !== speakSeqRef.current || !useStore.getState().started) return;
      const st = useStore.getState();
      const sp = useSpeech.getState();
      await speakText(overrideText ?? sp.text, {
        ipa: overrideText !== undefined ? false : sp.ipa,
        lang: overrideLang ?? sp.lang,
        body: st.body,
        rate: sp.rate,
        f0: st.source.f0,
        emotion: sp.emotion,
        emotionIntensity: sp.emotionIntensity,
      });
      if (seq !== speakSeqRef.current) stopSpeaking();
    } finally {
      if (seq === speakSeqRef.current) setBusy(false);
    }
  };

  const speak = () => speakTextNow();

  const isSpeaking = live.speaking;

  const toggleSpeak = () => {
    if (busy || isSpeaking) {
      speakSeqRef.current++;
      setBusy(false);
      stopSpeaking();
    } else {
      void speak();
    }
  };

  const studioLang: StudioLang = lang === "zh" || lang === "ja" ? lang : "en";

  const pickLang = (l: StudioLang) => {
    if (l === studioLang && !ipa) return;
    const prevHoliday = uiText(studioLang).christmasExample;
    if (l !== studioLang && text === prevHoliday) {
      edit({ text: uiText(l).christmasExample, lang: l, ipa: false });
    } else if (l !== studioLang && (EXAMPLES[studioLang].includes(text) || !text.trim())) {
      edit({ text: EXAMPLES[l][0], lang: l, ipa: false });
    } else {
      edit({ lang: l, ipa: false });
    }
    if (l === "zh") {
      if (voicePresetId === "default" || isEnglishClonePreset(voicePresetId) || isJapaneseVoicePreset(voicePresetId)) {
        pickVoicePreset(defaultMandarinPresetId(body));
      }
    } else if (l === "ja") {
      if (voicePresetId === "default" || isEnglishClonePreset(voicePresetId) || isMandarinVoicePreset(voicePresetId)) {
        pickVoicePreset(defaultJapanesePresetId(body));
      }
    } else if (voicePresetId === "default" || isMandarinVoicePreset(voicePresetId) || isJapaneseVoicePreset(voicePresetId)) {
      pickVoicePreset(defaultEnglishPresetId(body));
    }
  };

  const switchUiLang = (code: UiLang) => {
    setUiLang(code);
    pickLang(code);
  };

  const sayPad = async (c: string) => {
    await start();
    if (!useStore.getState().started) return;
    speakPhrases([{ segments: tokenizeIpa(`ˈ${padVowel}${c}${padVowel}`), intonation: "flat" }], { body, rate, f0, ipaInput: true });
  };

  // Group voice cards with the active language front-and-center, and other languages tucked cleanly below
  const primaryVoices =
    studioLang === "zh" ? MANDARIN_VOICE_PRESETS : studioLang === "ja" ? JAPANESE_VOICE_PRESETS : CLONED_VOICE_PRESETS;
  const primaryGroupLabel =
    studioLang === "zh" ? t.mandarinVoicesGroup : studioLang === "ja" ? t.japaneseVoicesGroup : t.builtinClonesGroup;

  const secondaryGroups: { label: string; items: readonly VoicePresetItem[] }[] = [];
  if (studioLang !== "en") {
    secondaryGroups.push({ label: t.builtinClonesGroup, items: CLONED_VOICE_PRESETS });
  }
  if (studioLang !== "zh") {
    secondaryGroups.push({ label: t.mandarinVoicesGroup, items: MANDARIN_VOICE_PRESETS });
  }
  if (studioLang !== "ja") {
    secondaryGroups.push({ label: t.japaneseVoicesGroup, items: JAPANESE_VOICE_PRESETS });
  }

  const extraOverlayCount = (view.partsMap ? 1 : 0) + (view.calipers ? 1 : 0) + (view.handles ? 1 : 0);
  const Face = view.threeD ? AnatomyView3D : AnatomyView;
  const ratePct = ((rate - 0.5) / (1.8 - 0.5)) * 100;
  const emoIntPct = (emotionIntensity / 1.5) * 100;

  // Map CHIMERA's physical child vocal-tract scale (1.0 = ~6 yrs .. 0.0 = ~30 yrs) to an intuitive Age slider
  const AGE_MIN = 6;
  const AGE_MAX = 30;
  const ageYears = Math.round(AGE_MIN + (1 - Math.max(0, Math.min(1, body.child))) * (AGE_MAX - AGE_MIN));
  const nativeAgeChild = activePresetItem ? presetBodyMix(activePresetItem).child : 0;
  const nativeAgeYears = Math.round(AGE_MIN + (1 - Math.max(0, Math.min(1, nativeAgeChild))) * (AGE_MAX - AGE_MIN));
  const agePct = ((ageYears - AGE_MIN) / (AGE_MAX - AGE_MIN)) * 100;
  const ageDefPct = ((nativeAgeYears - AGE_MIN) / (AGE_MAX - AGE_MIN)) * 100;

  const commitAgeChild = () => {
    if (!ageDraggingRef.current) return;
    ageDraggingRef.current = false;
    const pending = pendingAgeChildRef.current;
    pendingAgeChildRef.current = null;
    if (pending !== null) {
      setBody({ female: useStore.getState().body.female, child: pending });
    }
  };

  const onAgeInput = (nextAge: number) => {
    const clampedAge = Math.max(AGE_MIN, Math.min(AGE_MAX, nextAge));
    const nextChild = Math.round(((AGE_MAX - clampedAge) / (AGE_MAX - AGE_MIN)) * 100) / 100;
    const nextBody = { female: body.female, child: nextChild };
    if (ageDraggingRef.current) {
      pendingAgeChildRef.current = nextChild;
      previewBody(nextBody);
    } else {
      setBody(nextBody);
    }
  };

  const onQuickTryAgeMorph = () => {
    const nextAge = ageYears <= 12 ? 30 : 7;
    const nextChild = Math.round(((AGE_MAX - nextAge) / (AGE_MAX - AGE_MIN)) * 100) / 100;
    setBody({ female: body.female, child: nextChild });
    void speakTextNow();
  };

  const onQuickTryXray = () => {
    const turnOn = !(view.partsMap && view.calipers);
    setView({ style: "realistic", threeD: true, partsMap: turnOn, calipers: turnOn });
    if (turnOn && !isSpeaking && !busy) {
      void speakTextNow();
    }
  };

  const onQuickTryBeatbox = () => {
    setMode("beatbox");
    setBeatPlaying(true);
  };

  const onQuickTryMicClone = () => {
    setCloneOpen(true);
    void startMicClone();
  };

  return (
    <div className={`studio${realistic ? " style-realistic" : " is-vector"}${christmas ? " is-christmas" : ""}`}>
      {/* ---- Clean Minimal Top Bar ---- */}
      <header className="st-bar">
        <div className="st-brand">
          <span className="st-title">
            {christmas && (
              <span className="st-xmas-hat-wrap" aria-hidden="true" data-layout="overlay">
                <SantaHatIcon className="st-xmas-hat" />
              </span>
            )}
            <span>UNIVERSAL</span>
            <span className="st-title-accent">THROAT</span>
          </span>
          <span className="st-brand-sub">{t.brandLead}</span>
        </div>

        <nav className="st-mode-tabs" role="tablist" aria-label="Studio Mode">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "speak"}
            className={`st-mode-tab${mode === "speak" ? " on" : ""}`}
            onClick={() => setMode("speak")}
          >
            {t.modeSpeakShort}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={isBeatbox}
            className={`st-mode-tab${isBeatbox ? " on" : ""}`}
            onClick={() => setMode("beatbox")}
          >
            {t.modeBeatboxShort}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={isBestiary}
            className={`st-mode-tab${isBestiary ? " on" : ""}`}
            onClick={() => setMode("bestiary")}
          >
            {t.modeSpeciesShort}
          </button>
        </nav>

        <div className="st-right-bar">
          <label className="st-vol" title={t.volumeFull}>
            <svg className="st-icon" viewBox="0 0 16 16" width="15" height="15" aria-hidden="true">
              <path
                fill="currentColor"
                d="M7.5 3.2L4.3 5.8H2v4.4h2.3l3.2 2.6V3.2zm2.6 2.1a3.7 3.7 0 010 5.4l-.9-.9a2.4 2.4 0 000-3.6l.9-.9zm2-2a6.4 6.4 0 010 9.4l-.9-.9a5.1 5.1 0 000-7.6l.9-.9z"
              />
            </svg>
            <input
              className="st-slider"
              type="range"
              aria-label={t.volumeFull}
              min={0}
              max={1}
              step={0.01}
              value={volume}
              style={{ "--pct": `${volume * 100}%` } as React.CSSProperties}
              onChange={(e) => setVolume(Number(e.target.value))}
            />
          </label>

          <button
            ref={labTriggerRef}
            type="button"
            className={`st-ghost-btn${labOpen ? " on" : ""}${labPinned ? " pinned" : ""}`}
            onPointerEnter={openLabHover}
            onPointerLeave={scheduleLabClose}
            onClick={toggleLabPin}
            aria-expanded={labOpen}
          >
            <svg className="st-icon" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
              <path
                fill="currentColor"
                d="M2 4h6.2a2 2 0 013.6 0H14v1.4h-2.2a2 2 0 01-3.6 0H2V4zm0 6.6h2.2a2 2 0 013.6 0H14V12H7.8a2 2 0 01-3.6 0H2v-1.4z"
              />
            </svg>
            <span>{t.labBtn}</span>
            {hasPhysicsEdits && <span className="st-badge-dot" aria-hidden="true" />}
          </button>

          <div className="st-lang-switch" role="group" aria-label={t.langToggleTitle} title={t.langToggleTitle}>
            {(["zh", "en", "ja"] as UiLang[]).map((code) => (
              <button
                key={code}
                type="button"
                className={`st-lang-btn${uiLang === code ? " on" : ""}`}
                onClick={() => switchUiLang(code)}
              >
                {code === "zh" ? "中文" : code === "en" ? "EN" : "日本語"}
              </button>
            ))}
          </div>
        </div>
        {christmas && <ChristmasGarland />}
      </header>

      {/* ---- Main 2-Column Layout: Clean 3D Vocal Stage + User-Friendly Studio ---- */}
      <main className="st-main">
        {/* Left: Full-bleed Clean 3D Vocal Anatomy Hero */}
        <section className="st-stage" aria-label="Live 3D vocal anatomy">
          <div className="st-stage-viewport" ref={stageViewportRef}>
            <Suspense fallback={null}>
              {isBestiary ? (
                view.threeD ? <CreatureView3D /> : <CreatureView />
              ) : isBeatbox ? (
                <Face slots={studioBeatSlots} info={studioBeatInfo} showFormants={false} />
              ) : (
                <Face slots={speechSlots} info={speechInfo} overlay={speechWords} />
              )}
            </Suspense>
            {christmas && <ChristmasSnowCanvas speaking={isBestiary ? creatureSounding : isBeatbox ? beat.playing : isSpeaking} />}

            {/* Minimal live indicator — only visible while speaking / beating / calling */}
            {(isBestiary ? creatureSounding : isBeatbox ? beat.playing : isSpeaking) && (
              <div className="st-stage-live" aria-live="polite">
                <span className="st-live-dot" />
                <span>{t.live}</span>
              </div>
            )}

            {/* Floating corner Record + View Settings controls */}
            <div className="st-stage-tools" data-layout="overlay">
              {recSupported && (
                <button
                  type="button"
                  className={`st-rec-btn${recState === "recording" ? " recording" : ""}`}
                  onClick={() => (recState === "recording" ? void stopRecording() : void startRecording())}
                  disabled={recState === "starting" || recState === "saving"}
                  title={recState === "recording" ? t.recStopTitle : t.recStartTitle}
                  aria-pressed={recState === "recording"}
                >
                  <span className="st-rec-dot" aria-hidden="true" />
                  {recState === "starting" ? (
                    <span>{t.recStarting}</span>
                  ) : recState === "saving" ? (
                    <span>{t.recSaving}</span>
                  ) : recState === "recording" ? (
                    <>
                      <span className="st-rec-timer">{formatRecordDuration(recMs)}</span>
                      <span>{t.recStop}</span>
                    </>
                  ) : (
                    <span>{t.recStart}</span>
                  )}
                </button>
              )}

              <div
                className="st-view-corner"
                ref={viewMenuRef}
                onPointerEnter={openViewHover}
                onPointerLeave={scheduleViewClose}
              >
              <button
                type="button"
                className={`st-view-trigger${viewMenuOpen ? " on" : ""}${viewPinned ? " pinned" : ""}`}
                onClick={toggleViewPin}
                aria-expanded={viewMenuOpen}
                aria-haspopup="dialog"
              >
                <svg className="st-icon" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
                  <path
                    fill="currentColor"
                    d="M8 3.2C4.5 3.2 1.7 5.5.8 8c.9 2.5 3.7 4.8 7.2 4.8s6.3-2.3 7.2-4.8C14.3 5.5 11.5 3.2 8 3.2zm0 7.8a3 3 0 110-6 3 3 0 010 6zm0-4.7a1.7 1.7 0 100 3.4 1.7 1.7 0 000-3.4z"
                  />
                </svg>
                <span>{t.viewBtn}</span>
                {extraOverlayCount > 0 && <span className="st-view-count">{extraOverlayCount}</span>}
              </button>

              {viewMenuOpen && (
                <div className="st-view-popover" role="dialog" aria-label={t.viewBtn}>
                  <div className="st-pop-section">
                    <span className="st-pop-label">{t.viewSectionStyle}</span>
                    <div className="st-pop-row">
                      <button
                        type="button"
                        className={`st-chip${realistic ? " on" : ""}`}
                        onClick={() => setView({ style: "realistic", threeD: true })}
                        title={t.realisticTitle}
                      >
                        {t.realistic}
                      </button>
                      <button
                        type="button"
                        className={`st-chip${!realistic ? " on" : ""}`}
                        onClick={() => setView({ style: "vector" })}
                      >
                        {t.vector}
                      </button>
                      <button
                        type="button"
                        className={`st-chip${view.threeD ? " on" : ""}`}
                        onClick={() => setView({ threeD: !view.threeD })}
                      >
                        3D
                      </button>
                    </div>
                  </div>

                  <div className="st-pop-section">
                    <span className="st-pop-label">{t.viewSectionPhysics}</span>
                    <div className="st-pop-row">
                      {realistic && view.threeD && (
                        <button
                          type="button"
                          className={`st-chip${view.throat ? " on" : ""}`}
                          onClick={() => setView({ throat: !view.throat })}
                          title={t.throatTitle}
                        >
                          {t.throat}
                        </button>
                      )}
                      <button
                        type="button"
                        className={`st-chip${view.particles ? " on" : ""}`}
                        onClick={() => setView({ particles: !view.particles })}
                      >
                        {t.flow}
                      </button>
                      <button
                        type="button"
                        className={`st-chip${view.pressure ? " on" : ""}`}
                        onClick={() => setView({ pressure: !view.pressure })}
                      >
                        {t.pressure}
                      </button>
                    </div>
                  </div>

                  <div className="st-pop-section">
                    <span className="st-pop-label">{t.viewSectionOverlays}</span>
                    <div className="st-pop-row">
                      {view.threeD && (
                        <button
                          type="button"
                          className={`st-chip emerald${view.partsMap ? " on" : ""}`}
                          onClick={() => setView({ partsMap: !view.partsMap })}
                          title={t.partsTitle}
                        >
                          {t.parts}
                        </button>
                      )}
                      <button
                        type="button"
                        className={`st-chip${view.calipers ? " on" : ""}`}
                        onClick={() => setView({ calipers: !view.calipers })}
                        title={t.hudTitle}
                      >
                        {t.hud}
                      </button>
                      <button
                        type="button"
                        className={`st-chip violet${view.handles ? " on" : ""}`}
                        onClick={() => setView({ handles: !view.handles })}
                        title={t.handlesTitle}
                      >
                        {t.handles}
                      </button>
                    </div>
                  </div>
                </div>
              )}
              </div>
            </div>

            {/* Recorded clip tray (preview, save, share) */}
            {recClip && (
              <div className="st-rec-tray" data-layout="overlay" aria-live="polite">
                {recPreviewOpen && (
                  <div className="st-rec-preview-box">
                    <video className="st-rec-video" src={recClip.url} controls playsInline autoPlay />
                  </div>
                )}
                <div className="st-rec-bar">
                  <span className="st-rec-meta">
                    {recClip.ext.toUpperCase()} · {formatRecordDuration(recClip.durationMs)} · {formatFileSize(recClip.file.size)}
                  </span>
                  <div className="st-rec-actions">
                    <button
                      type="button"
                      className={`st-chip${recPreviewOpen ? " on" : ""}`}
                      onClick={() => setRecPreviewOpen((v) => !v)}
                    >
                      {recPreviewOpen ? t.recHidePreview : t.recPreview}
                    </button>
                    <a className="st-rec-save" href={recClip.url} download={recClip.file.name}>
                      {t.recSave}
                    </a>
                    {typeof navigator.canShare === "function" && navigator.canShare({ files: [recClip.file] }) && (
                      <button
                        type="button"
                        className="st-chip"
                        onClick={() => void navigator.share({ files: [recClip.file] }).catch(() => {})}
                      >
                        {t.recShare}
                      </button>
                    )}
                    <button
                      type="button"
                      className="st-icon-close"
                      onClick={() => {
                        setRecPreviewOpen(false);
                        setRecClip(null);
                      }}
                      aria-label={t.recDismiss}
                      title={t.recDismiss}
                    >
                      ×
                    </button>
                  </div>
                </div>
              </div>
            )}

            {recError && !recClip && (
              <div className="st-rec-error" data-layout="overlay" role="alert">
                <span>{recError}</span>
                <button
                  type="button"
                  className="st-icon-close"
                  onClick={() => setRecError(null)}
                  aria-label={t.recDismiss}
                >
                  ×
                </button>
              </div>
            )}

            {/* Subtle interaction hint when overlays are clean */}
            {realistic && view.threeD && !view.partsMap && !view.calipers && !recClip && !recError && (
              <span className="st-stage-hint">{t.stageHint}</span>
            )}
          </div>
        </section>

        {/* Right: Focused Consumer-Grade Speech Studio / In-Place Creature Controls */}
        <aside className="st-workspace">
          {isBestiary && activeCreature ? (
            <>
              <section className="st-card st-composer st-creature-composer" aria-label={activeCreature.name}>
                <div className="st-creature-head">
                  <div className="st-creature-title-group">
                    <h2 className="st-creature-name">{activeCreature.name}</h2>
                    <span className="st-creature-latin">{activeCreature.latin}</span>
                  </div>
                  <button
                    type="button"
                    className="st-creature-fab st-creature-fab-inline on"
                    onClick={() => setMode("speak")}
                    title={t.backToHuman}
                    aria-label={t.backToHuman}
                    aria-pressed={true}
                  >
                    <CreatureSwitchIcon />
                  </button>
                </div>
                {activeCreature.blurb && <p className="st-creature-blurb">{activeCreature.blurb}</p>}
                <div className="st-creature-calls">
                  {activeCreature.calls.map((c) => {
                    const playing = liveCreature?.call === c.id;
                    return (
                      <button
                        key={c.id}
                        type="button"
                        className={`st-call-btn${playing ? " playing" : ""}`}
                        title={c.hint}
                        onClick={() => {
                          if (playing) engine.stopCall();
                          else playCall(c.id);
                        }}
                      >
                        {playing ? t.stop : c.name}
                      </button>
                    );
                  })}
                  <button
                    type="button"
                    className={`st-chip${hold ? " on" : ""}`}
                    onClick={() => void toggleBreath()}
                    title={t.creatureBreatheTitle}
                    aria-pressed={hold}
                  >
                    {t.creatureBreathe}
                  </button>
                </div>
              </section>

              <section className="st-card st-voices" aria-label={t.creatureSpeciesTitle}>
                <div className="st-section-head">
                  <div className="st-section-title-group">
                    <h2 className="st-section-title">{t.creatureSpeciesTitle}</h2>
                  </div>
                </div>
                <div className="st-creature-grid">
                  {orderedCreatures(CREATURES).map((c) => {
                    const active = c.id === creature;
                    return (
                      <button
                        key={c.id}
                        type="button"
                        className={`st-creature-card${active ? " active" : ""}`}
                        onClick={() => {
                          setCreature(c.id);
                          const firstCall = c.calls[0];
                          if (firstCall) playCall(firstCall.id);
                        }}
                        aria-pressed={active}
                        title={c.blurb}
                      >
                        <span className="st-creature-emoji" aria-hidden="true">{c.visual.emoji}</span>
                        <span className="st-creature-card-name">{c.name}</span>
                        <span className="st-creature-card-latin">{c.latin}</span>
                      </button>
                    );
                  })}
                </div>
              </section>

              <section className="st-card st-creature-params-card" aria-label={t.creatureControlsTitle}>
                <div className="st-section-head">
                  <div className="st-section-title-group">
                    <h2 className="st-section-title">{t.creatureControlsTitle}</h2>
                  </div>
                </div>
                {activeCreature.role && <p className="st-creature-role">{activeCreature.role}</p>}
                <div className="st-creature-param-list">
                  {activeCreature.params.map((p) => {
                    const calling = Boolean(liveCreature?.call);
                    const mine = cparams[activeCreature.id]?.[p.key] ?? p.default;
                    const cur = calling ? (liveCreature?.params[p.key] ?? mine) : mine;
                    const useLog = Boolean(p.log && p.min > 0 && p.max > p.min);
                    const norm = useLog
                      ? (Math.log(Math.max(p.min, cur)) - Math.log(p.min)) / (Math.log(p.max) - Math.log(p.min))
                      : (cur - p.min) / Math.max(1e-9, p.max - p.min);
                    const pct = Math.max(0, Math.min(100, norm * 100));
                    return (
                      <label key={p.key} className="st-creature-param-row">
                        <div className="st-creature-param-head">
                          <span>{p.label}</span>
                          <span className="st-rate-val">{formatCreatureParam(cur, p)}</span>
                        </div>
                        <input
                          className="st-slider"
                          type="range"
                          min={0}
                          max={1000}
                          step={1}
                          value={Math.round(Math.max(0, Math.min(1, norm)) * 1000)}
                          style={{ "--pct": `${pct}%` } as React.CSSProperties}
                          onChange={(e) => {
                            const tNorm = Number(e.target.value) / 1000;
                            const nextVal = useLog
                              ? p.min * Math.pow(p.max / p.min, tNorm)
                              : p.min + (p.max - p.min) * tNorm;
                            setCParam(p.key, nextVal);
                          }}
                        />
                      </label>
                    );
                  })}
                </div>
              </section>
            </>
          ) : isBeatbox ? (
            <>
              <section className="st-card st-beat-hero" aria-label={t.beatboxTitle}>
                <div className="st-section-head">
                  <div className="st-section-title-group">
                    <h2 className="st-section-title">{t.beatboxTitle}</h2>
                    <span className="st-section-sub">96–192 kHz FDTD</span>
                  </div>
                  <button
                    type="button"
                    className={`st-chip${mic ? " on" : ""}`}
                    onClick={() => setMic(!mic)}
                    title={t.beatboxMicFxTitle}
                    aria-pressed={mic}
                  >
                    {t.beatboxMicFx}
                  </button>
                </div>
                <p className="st-creature-blurb">{t.beatboxBlurb}</p>
                <div className="st-beat-actions">
                  <button
                    type="button"
                    className={`st-speak-btn${beat.playing ? " playing" : ""}`}
                    onClick={() => setBeatPlaying(!beat.playing)}
                  >
                    {beat.playing ? t.beatboxStop : t.beatboxPlay}
                  </button>
                  <div className="st-beat-sliders">
                    <label className="st-rate">
                      <span>{t.beatboxTempo}</span>
                      <input
                        className="st-slider"
                        type="range"
                        min={60}
                        max={200}
                        step={1}
                        value={Math.round(beat.bpm)}
                        style={{ "--pct": `${((beat.bpm - 60) / 140) * 100}%` } as React.CSSProperties}
                        onChange={(e) => setBeatTempo({ bpm: Number(e.target.value) })}
                      />
                      <span className="st-rate-val">{Math.round(beat.bpm)}</span>
                    </label>
                    <label className="st-rate">
                      <span>{t.beatboxSwing}</span>
                      <input
                        className="st-slider"
                        type="range"
                        min={0}
                        max={60}
                        step={1}
                        value={Math.round(beat.swing * 100)}
                        style={{ "--pct": `${(beat.swing / 0.6) * 100}%` } as React.CSSProperties}
                        onChange={(e) => setBeatTempo({ swing: Number(e.target.value) / 100 })}
                      />
                      <span className="st-rate-val">{Math.round(beat.swing * 100)}%</span>
                    </label>
                  </div>
                </div>
              </section>

              <section className="st-card st-beat-presets-card" aria-label={t.beatboxPresetsTitle}>
                <div className="st-section-head">
                  <h2 className="st-section-title">{t.beatboxPresetsTitle}</h2>
                </div>
                <div className="st-beat-presets">
                  {BEAT_PRESETS.map((p) => {
                    const active = beat.preset === p.name;
                    return (
                      <button
                        key={p.name}
                        type="button"
                        className={`st-example-chip${active ? " on" : ""}`}
                        onClick={() => {
                          loadBeatPreset(p.name);
                          setBeatPlaying(true);
                        }}
                      >
                        <span className="st-play-tri" aria-hidden="true">▶</span>
                        <span>{p.name}</span>
                      </button>
                    );
                  })}
                </div>
              </section>

              <section className="st-card st-beat-pads-card" aria-label={t.beatboxPadsTitle}>
                <div className="st-section-head">
                  <div className="st-section-title-group">
                    <h2 className="st-section-title">{t.beatboxPadsTitle}</h2>
                    <span className="st-section-sub">{t.beatboxPadsHint}</span>
                  </div>
                </div>
                <div className="st-beat-pads">
                  {BEAT_SOUNDS.map((s, i) => (
                    <button
                      key={s.id}
                      type="button"
                      className={`st-beat-pad${litPad === s.id ? " lit" : ""}`}
                      onPointerDown={() => triggerBeatPad(s.id)}
                      title={s.hint}
                    >
                      <span className="st-beat-pad-top">
                        <span className="st-beat-pad-sym">{s.id}</span>
                        <span className="st-beat-pad-key">{(i + 1) % 10}</span>
                      </span>
                      <span className="st-beat-pad-name">{s.name}</span>
                    </button>
                  ))}
                </div>
              </section>

              <section className="st-card st-beat-seq-card" aria-label={t.beatboxSeqTitle}>
                <div className="st-section-head">
                  <h2 className="st-section-title">{t.beatboxSeqTitle}</h2>
                </div>
                <div className="st-beat-seq" role="grid" aria-label={t.beatboxSeqTitle}>
                  {BEAT_SOUNDS.slice(0, 7).map((s) => (
                    <div key={s.id} className="st-beat-seq-row" role="row">
                      <span className="st-beat-seq-lbl" title={s.name}>{s.id}</span>
                      <div className="st-beat-seq-cells" style={{ gridTemplateColumns: `repeat(${beat.steps.length}, minmax(0, 1fr))` }}>
                        {beat.steps.map((st, idx) => {
                          const on = st?.id === s.id;
                          return (
                            <button
                              key={idx}
                              type="button"
                              role="gridcell"
                              className={`st-beat-cell${on ? " on" : ""}${idx === beatStepNow ? " now" : ""}${idx % 4 === 0 ? " downbeat" : ""}`}
                              onClick={() => toggleBeatStep(idx, s.id)}
                              aria-pressed={on}
                              aria-label={`${s.name} step ${idx + 1}`}
                            />
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            </>
          ) : (
            <>
          {/* 0. Instant 1-Click Discovery Strip */}
          <section className="st-quicktry" aria-label={t.quickTryLabel}>
            <span className="st-quicktry-label">{t.quickTryLabel}</span>
            <div className="st-quicktry-row">
              <button
                type="button"
                className={`st-quicktry-btn accent${micRecState === "recording" ? " on" : ""}`}
                onClick={onQuickTryMicClone}
              >
                <span aria-hidden="true">🎙</span>
                <span>{t.quickTryMicClone}</span>
              </button>
              <button
                type="button"
                className="st-quicktry-btn"
                onClick={onQuickTryAgeMorph}
              >
                <span aria-hidden="true">⏳</span>
                <span>{t.quickTryAgeMorph}</span>
              </button>
              <button
                type="button"
                className={`st-quicktry-btn${view.partsMap && view.calipers ? " on" : ""}`}
                onClick={onQuickTryXray}
              >
                <span aria-hidden="true">🔬</span>
                <span>{t.quickTryXray}</span>
              </button>
              <button
                type="button"
                className="st-quicktry-btn"
                onClick={onQuickTryBeatbox}
              >
                <span aria-hidden="true">🥁</span>
                <span>{t.quickTryBeatbox}</span>
              </button>
            </div>
          </section>

          {/* 1. Core Speech Composer */}
          <section className="st-card st-composer" aria-label={t.synthTitle}>
            <div className="st-input-wrap">
              <textarea
                className="st-textarea"
                value={text}
                onChange={(e) => edit({ text: e.target.value })}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) void speak();
                  e.stopPropagation();
                }}
                rows={3}
                spellCheck={!ipa}
                lang={ipa ? undefined : studioLang === "zh" ? "zh-CN" : studioLang === "ja" ? "ja" : studioLang}
                placeholder={ipa ? t.placeholderIpa : t.placeholderText}
              />
              <button
                type="button"
                className="st-creature-fab"
                onClick={() => setMode("bestiary")}
                title={t.modes.bestiary}
                aria-label={t.modes.bestiary}
                data-layout="overlay"
              >
                <CreatureSwitchIcon />
              </button>
            </div>

            {/* Quick clickable example prompts (click = instant speak!) */}
            <div className="st-examples" role="group" aria-label={t.examplesPlaceholder}>
              {christmas && (
                <button
                  type="button"
                  className={`st-example-chip festive${!ipa && text === t.christmasExample ? " on" : ""}`}
                  onClick={() => {
                    edit({ text: t.christmasExample, ipa: false });
                    void speakTextNow(t.christmasExample, studioLang);
                  }}
                >
                  <SnowflakeIcon className="st-example-icon" />
                  <span>{t.christmasExample}</span>
                </button>
              )}
              {EXAMPLES[studioLang].map((ex) => (
                <button
                  key={ex}
                  type="button"
                  className={`st-example-chip${!ipa && text === ex ? " on" : ""}`}
                  onClick={() => {
                    edit({ text: ex, ipa: false });
                    void speakTextNow(ex, studioLang);
                  }}
                >
                  <span className="st-play-tri" aria-hidden="true">▶</span>
                  <span>{ex}</span>
                </button>
              ))}
            </div>

            {/* Primary Speak button + Speed + optional IPA toggle */}
            <div className="st-action-row">
              <button
                type="button"
                className={`st-speak-btn${isSpeaking ? " playing" : ""}`}
                onClick={toggleSpeak}
              >
                {busy && dl.active && dl.phase === "downloading"
                  ? `${t.downloadingShort}${dlPct !== null ? ` ${dlPct}%` : "…"}`
                  : busy
                    ? t.preparing
                    : isSpeaking
                      ? t.stop
                      : t.speak}
              </button>

              <div className="st-action-right">
                <label className="st-rate" title={`${t.rate} (${t.doubleClickReset})`} onDoubleClick={() => edit({ rate: READING_RATE })}>
                  <span>{t.rate}</span>
                  <input
                    className="st-slider"
                    type="range"
                    min={0.5}
                    max={1.8}
                    step={0.01}
                    value={rate}
                    style={{ "--pct": `${ratePct}%` } as React.CSSProperties}
                    onChange={(e) => edit({ rate: Number(e.target.value) })}
                  />
                  <span className="st-rate-val">{rate.toFixed(2)}×</span>
                </label>
                <button
                  type="button"
                  className={`st-chip violet${ipa ? " on" : ""}`}
                  onClick={() => edit({ ipa: !ipa })}
                  title={t.placeholderIpa}
                >
                  {t.ipaInputToggle}
                </button>
              </div>
            </div>

            {dl.active && (
              <div className="st-dl-notice" role="status" aria-live="polite">
                <div className="st-dl-head">
                  <span className="st-dl-title">
                    <span className="st-dl-dot" aria-hidden="true" />
                    {dl.phase === "initializing" ? t.firstDownloadInit : t.firstDownloadTitle}
                  </span>
                  {dl.phase === "downloading" && dl.loadedBytes > 0 && (
                    <span className="st-dl-stat">
                      {dl.totalBytes > 0
                        ? `${(dl.loadedBytes / 1048576).toFixed(1)} / ${(dl.totalBytes / 1048576).toFixed(1)} MB · ${dlPct}%`
                        : `${(dl.loadedBytes / 1048576).toFixed(1)} MB`}
                    </span>
                  )}
                </div>
                <div className="st-dl-track" aria-hidden="true">
                  <div
                    className={`st-dl-fill${dl.phase === "initializing" || dlPct === null ? " indeterminate" : ""}`}
                    style={dl.phase === "downloading" && dlPct !== null ? { width: `${dlPct}%` } : undefined}
                  />
                </div>
                <div className="st-dl-hint">{t.firstDownloadHint}</div>
              </div>
            )}

            {/* Offline acoustic cavity model precision toggle (INT8 default vs Full FP16) */}
            <div className="st-model-row">
              <span className="st-model-label">{t.modelQualityLabel}</span>
              <div className="st-model-seg" role="group" aria-label={t.modelQualityLabel}>
                <button
                  type="button"
                  className={`st-model-opt${modelPrecision === "q8" ? " on" : ""}`}
                  aria-pressed={modelPrecision === "q8"}
                  disabled={modelSwitching && modelPrecision !== "q8"}
                  title={t.modelQ8Title}
                  onClick={() => void setModelPrecision("q8")}
                >
                  {t.modelQ8Label}
                </button>
                <button
                  type="button"
                  className={`st-model-opt${modelPrecision === "f16" ? " on" : ""}`}
                  aria-pressed={modelPrecision === "f16"}
                  disabled={modelSwitching && modelPrecision !== "f16"}
                  title={t.modelF16Title}
                  onClick={() => void setModelPrecision("f16")}
                >
                  {t.modelF16Label}
                </button>
              </div>
            </div>

            {/* Quiet Emotion selector (English reading) */}
            {!ipa && studioLang === "en" && (
              <div className="st-emotion-bar subtle">
                <div className="st-emotion-pills" role="group" aria-label={t.emotionLabel}>
                  {(["neutral", "happy", "angry", "sad", "surprise"] as const).map((emo) => (
                    <button
                      key={emo}
                      type="button"
                      className={`st-chip${emotion === emo ? " on" : ""}`}
                      onClick={() => setEmotion(emo as Emotion)}
                    >
                      {t.emotionShort[emo]}
                    </button>
                  ))}
                </div>
                {emotion !== "neutral" && (
                  <label className="st-emo-int">
                    <span>{t.emotionIntensity}</span>
                    <input
                      className="st-slider"
                      type="range"
                      min={0}
                      max={1.5}
                      step={0.05}
                      value={emotionIntensity}
                      style={{ "--pct": `${emoIntPct}%` } as React.CSSProperties}
                      onChange={(e) => setEmotionIntensity(Number(e.target.value))}
                    />
                    <span className="st-rate-val">{Math.round(emotionIntensity * 100)}%</span>
                  </label>
                )}
              </div>
            )}

            {(startError || live.error || overloaded) && (
              <p className="st-audio-alert" role="alert">
                {startError ? t.audioStartError(startError) : live.error ? live.error : t.audioOverloaded}
              </p>
            )}
            {skipped.map((l) => (
              <p key={l.what} className="st-skipped">
                {l.what}: {l.symbols.join(" ")}
              </p>
            ))}
          </section>

          {/* 2. Visual Voice Selection & Voice Cloning */}
          <section className="st-card st-voices" aria-label={t.voicesTitle}>
            <div className="st-section-head">
              <div className="st-section-title-group">
                <h2 className="st-section-title">{t.voicesTitle}</h2>
                <span className="st-section-sub">{primaryGroupLabel}</span>
              </div>
              <button
                type="button"
                className={`st-clone-trigger${cloneOpen ? " on" : ""}`}
                onClick={() => setCloneOpen((v) => !v)}
                title={t.cloneTitle}
              >
                + {t.cloneBtn}
              </button>
            </div>

            {/* Clean inline Voice Clone Panel */}
            {cloneOpen && (
              <div className="st-clone-drawer" aria-label={t.cloneTitle}>
                <div className="st-clone-head">
                  <span className="st-clone-title">{t.cloneTitle}</span>
                  <button type="button" className="st-text-btn" onClick={() => setCloneOpen(false)}>
                    {t.cloneClose}
                  </button>
                </div>

                <div className="st-clone-mic-box">
                  <button
                    type="button"
                    className={`st-clone-mic-btn${micRecState === "recording" ? " recording" : ""}`}
                    disabled={cloneBusy}
                    onClick={() => void startMicClone()}
                  >
                    <span className="st-clone-mic-dot" aria-hidden="true" />
                    <span>{micRecState === "recording" ? t.cloneMicRecording(micSecLeft) : t.cloneMicBtn}</span>
                  </button>
                  <span className="st-clone-mic-hint">{t.cloneMicPrompt}</span>
                </div>

                <input
                  ref={cloneInputRef}
                  type="file"
                  accept="audio/*"
                  multiple
                  className="st-clone-file-hidden"
                  onChange={(e) => {
                    const list = e.target.files ? Array.from(e.target.files).slice(0, 6) : [];
                    setCloneFiles(list);
                    setCloneError(null);
                  }}
                />
                <button
                  type="button"
                  className={`st-dropzone${cloneDragOver ? " drag" : ""}${cloneFiles.length > 0 ? " has-files" : ""}`}
                  onClick={() => cloneInputRef.current?.click()}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setCloneDragOver(true);
                  }}
                  onDragLeave={() => setCloneDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setCloneDragOver(false);
                    const list = Array.from(e.dataTransfer.files)
                      .filter((f) => f.type.startsWith("audio/") || /\.(wav|mp3|m4a|flac|ogg|webm)$/i.test(f.name))
                      .slice(0, 6);
                    if (list.length) {
                      setCloneFiles(list);
                      setCloneError(null);
                    }
                  }}
                >
                  <span className="st-dropzone-main">
                    {cloneFiles.length > 0
                      ? `${cloneFiles[0].name}${cloneFiles.length > 1 ? ` (+${cloneFiles.length - 1})` : ""}`
                      : t.cloneUploadLabel}
                  </span>
                  <span className="st-dropzone-hint">{t.cloneDropHint}</span>
                </button>

                <div className="st-clone-row">
                  <input
                    type="text"
                    className="st-clone-input"
                    value={cloneName}
                    placeholder={t.cloneNamePlaceholder}
                    onChange={(e) => setCloneName(e.target.value)}
                    onKeyDown={(e) => e.stopPropagation()}
                  />
                </div>

                <div className="st-clone-actions">
                  <button
                    type="button"
                    className="st-clone-submit"
                    disabled={cloneBusy || cloneFiles.length === 0}
                    onClick={() => void handleCloneSubmit()}
                  >
                    {cloneBusy ? t.cloneBusy : t.cloneStart}
                  </button>
                </div>

                {activePresetItem?.custom && activePresetItem.diag?.chcvRefining && (
                  <p className="st-clone-meta">{t.cloneRefiningHint}</p>
                )}
                {(cloneStatus || (activePresetItem?.custom && activePresetItem.diag)) && (
                  <p className="st-clone-meta">
                    {activePresetItem?.custom ? formatCloneDiagnostics(activePresetItem) : cloneStatus}
                  </p>
                )}
                {cloneError && (
                  <p className="st-audio-alert" role="alert">
                    {cloneError}
                  </p>
                )}
              </div>
            )}

            {/* Custom Cloned Voices (shown at top when present) */}
            {customPresets.length > 0 && (
              <div className="st-voice-block">
                <span className="st-voice-group-label violet">{t.customClonesGroup}</span>
                <div className="st-voice-grid">
                  {customPresets.map((p) => (
                    <VoiceCardButton
                      key={p.id}
                      preset={p}
                      active={activePresetId === p.id}
                      uiLang={uiLang}
                      genderLabel={t.voiceGender[p.body]}
                      onSelect={() => pickVoicePreset(p.id)}
                      onDownload={() => downloadVoiceProfile(p)}
                      downloadTitle={t.cloneDownloadJson}
                      onDelete={() => handleDeleteClone(p)}
                      deleteTitle={t.cloneDelete}
                    />
                  ))}
                </div>
              </div>
            )}

            {/* Primary Language Voices Grid */}
            <div className="st-voice-grid">
              {primaryVoices.map((p) => (
                <VoiceCardButton
                  key={p.id}
                  preset={p}
                  active={activePresetId === p.id}
                  uiLang={uiLang}
                  genderLabel={t.voiceGender[p.body]}
                  onSelect={() => pickVoicePreset(p.id)}
                />
              ))}
            </div>

            {/* Intuitive Vocal Age Slider (scales physical vocal-tract length & F0 via body.child) */}
            <label
              className={`st-age-row${Math.abs(ageYears - nativeAgeYears) >= 1 ? " modified" : ""}`}
              title={`${t.ageLabel} (${t.doubleClickReset})`}
              onDoubleClick={() => setBody({ female: body.female, child: nativeAgeChild })}
            >
              <span className="st-age-label">{t.ageLabel}</span>
              <span className="st-age-slider-wrap">
                <span className="st-age-end">{t.ageYoung}</span>
                <span className="st-var-track">
                  <span className="st-var-notch" style={{ left: `${ageDefPct}%` }} />
                  <input
                    className="st-slider"
                    type="range"
                    aria-label={t.ageLabel}
                    min={AGE_MIN}
                    max={AGE_MAX}
                    step={1}
                    value={ageYears}
                    style={{ "--pct": `${agePct}%` } as React.CSSProperties}
                    onPointerDown={() => {
                      ageDraggingRef.current = true;
                      pendingAgeChildRef.current = null;
                    }}
                    onPointerUp={commitAgeChild}
                    onPointerCancel={commitAgeChild}
                    onBlur={commitAgeChild}
                    onChange={(e) => onAgeInput(Number(e.target.value))}
                  />
                </span>
                <span className="st-age-end">{t.ageAdult}</span>
              </span>
              <span className="st-age-val">{t.ageUnit(ageYears)}</span>
            </label>

            {/* Collapsible Cross-Language Voices */}
            <div className="st-more-voices">
              <button
                type="button"
                className="st-more-toggle"
                onClick={() => setMoreVoicesOpen((v) => !v)}
                aria-expanded={moreVoicesOpen}
              >
                <span>{moreVoicesOpen ? t.hideMoreVoices : t.moreVoices}</span>
                <span className={`st-chevron${moreVoicesOpen ? " open" : ""}`} aria-hidden="true">
                  ▾
                </span>
              </button>

              {moreVoicesOpen && (
                <div className="st-secondary-voices">
                  {secondaryGroups.map((group) => (
                    <div key={group.label} className="st-voice-block">
                      <span className="st-voice-group-label">{group.label}</span>
                      <div className="st-voice-grid">
                        {group.items.map((p) => (
                          <VoiceCardButton
                            key={p.id}
                            preset={p}
                            active={activePresetId === p.id}
                            uiLang={uiLang}
                            genderLabel={t.voiceGender[p.body]}
                            onSelect={() => pickVoicePreset(p.id)}
                          />
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>
            </>
          )}
        </aside>
      </main>

      {/* ---- Hover-triggered floating Advanced / Lab Panel (closed by default) ---- */}
      {labOpen && (
        <section
          ref={labDrawerRef}
          className="st-lab-drawer"
          role="dialog"
          aria-label={t.labTitle}
          onPointerEnter={openLabHover}
          onPointerLeave={scheduleLabClose}
          onPointerDown={() => {
            labDraggingRef.current = true;
            cancelLabClose();
          }}
        >
          <div className="st-lab-head">
            <h2 className="st-lab-title">{t.labTitle}</h2>
            <button type="button" className="st-icon-close" onClick={closeLab} aria-label={t.labClose}>
              ×
            </button>
          </div>

            <div className="st-lab-tabs" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={labTab === "physics"}
                className={`st-lab-tab${labTab === "physics" ? " on" : ""}`}
                onClick={() => setLabTab("physics")}
              >
                {t.labTabPhysics}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={labTab === "monitor"}
                className={`st-lab-tab${labTab === "monitor" ? " on" : ""}`}
                onClick={() => setLabTab("monitor")}
              >
                {t.labTabMonitor}
              </button>
            </div>

            <div className="st-lab-body">
              {labTab === "physics" && (
                <div className="st-lab-physics">
                  <div className="st-lab-toolbar">
                    <button
                      type="button"
                      className={`st-chip${tuning.nasalOpen >= 0.5 ? " on" : ""}`}
                      onClick={() => setTuning({ nasalOpen: tuning.nasalOpen >= 0.5 ? 0 : 1 })}
                      title={t.nasalTitle}
                    >
                      {tuning.nasalOpen >= 0.5 ? t.nasalOn : t.nasalOff}
                    </button>
                    <button
                      type="button"
                      className="st-chip"
                      onClick={() => {
                        resetTuning(body);
                        setSource({ f0: defaultF0Val });
                      }}
                    >
                      {t.reset}
                    </button>
                  </div>

                  <div className="st-var-groups">
                    <div className="st-var-group">
                      <div className="st-var-group-label">{t.groupGlottis}</div>
                      <div className="st-var-list">
                        <VarSlider
                          label={t.vars.chink[0]}
                          title={t.vars.chink[1]}
                          resetHint={t.doubleClickReset}
                          value={tuning.chinkScale}
                          defaultVal={baseTuning.chinkScale}
                          min={0}
                          max={1.5}
                          step={0.01}
                          display={`${tuning.chinkScale.toFixed(2)}×`}
                          onChange={(v) => setTuning({ chinkScale: v })}
                        />
                        <VarSlider
                          label={t.vars.oq[0]}
                          title={t.vars.oq[1]}
                          resetHint={t.doubleClickReset}
                          value={tuning.oqOffset}
                          defaultVal={baseTuning.oqOffset}
                          min={-0.15}
                          max={0.2}
                          step={0.01}
                          display={`${tuning.oqOffset >= 0 ? "+" : ""}${tuning.oqOffset.toFixed(2)}`}
                          onChange={(v) => setTuning({ oqOffset: v })}
                        />
                        <VarSlider
                          label={t.vars.pToF0[0]}
                          title={t.vars.pToF0[1]}
                          resetHint={t.doubleClickReset}
                          value={tuning.f0PerCm}
                          defaultVal={baseTuning.f0PerCm}
                          min={0}
                          max={1.2}
                          step={0.01}
                          display={`${tuning.f0PerCm.toFixed(2)} st`}
                          onChange={(v) => setTuning({ f0PerCm: v })}
                        />
                        <VarSlider
                          label={t.vars.sheen[0]}
                          title={t.vars.sheen[1]}
                          resetHint={t.doubleClickReset}
                          value={tuning.sheenScale}
                          defaultVal={baseTuning.sheenScale}
                          min={0}
                          max={2.0}
                          step={0.02}
                          display={`${tuning.sheenScale.toFixed(2)}×`}
                          onChange={(v) => setTuning({ sheenScale: v })}
                        />
                      </div>
                    </div>

                    <div className="st-var-group">
                      <div className="st-var-group-label">{t.groupTract}</div>
                      <div className="st-var-list">
                        <VarSlider
                          label={t.vars.zeta[0]}
                          title={t.vars.zeta[1]}
                          resetHint={t.doubleClickReset}
                          value={tuning.articZeta}
                          defaultVal={baseTuning.articZeta}
                          min={0.8}
                          max={1.5}
                          step={0.01}
                          display={`${tuning.articZeta.toFixed(2)} ζ`}
                          onChange={(v) => setTuning({ articZeta: v })}
                        />
                        <VarSlider
                          label={t.vars.lipRad[0]}
                          title={t.vars.lipRad[1]}
                          resetHint={t.doubleClickReset}
                          value={tuning.lipRad}
                          defaultVal={baseTuning.lipRad}
                          min={0.8}
                          max={2.2}
                          step={0.02}
                          display={`${tuning.lipRad.toFixed(2)}×`}
                          onChange={(v) => setTuning({ lipRad: v })}
                        />
                        <VarSlider
                          label={t.vars.wallDamp[0]}
                          title={t.vars.wallDamp[1]}
                          resetHint={t.doubleClickReset}
                          value={tuning.wallDamping}
                          defaultVal={baseTuning.wallDamping}
                          min={0.4}
                          max={2.0}
                          step={0.02}
                          display={`${tuning.wallDamping.toFixed(2)}×`}
                          onChange={(v) => setTuning({ wallDamping: v })}
                        />
                        <VarSlider
                          label={t.vars.turb[0]}
                          title={t.vars.turb[1]}
                          resetHint={t.doubleClickReset}
                          value={tuning.turbScale}
                          defaultVal={baseTuning.turbScale}
                          min={0.3}
                          max={2.0}
                          step={0.02}
                          display={`${tuning.turbScale.toFixed(2)}×`}
                          onChange={(v) => setTuning({ turbScale: v })}
                        />
                      </div>
                    </div>

                    <div className="st-var-group">
                      <div className="st-var-group-label">{t.groupProsody}</div>
                      <div className="st-var-list">
                        <VarSlider
                          label={t.vars.f0[0]}
                          title={t.vars.f0[1]}
                          resetHint={t.doubleClickReset}
                          value={f0}
                          defaultVal={defaultF0Val}
                          min={55}
                          max={340}
                          step={1}
                          display={`${Math.round(f0)} Hz`}
                          onChange={(v) => setSource({ f0: v })}
                        />
                        <VarSlider
                          label={t.vars.accent[0]}
                          title={t.vars.accent[1]}
                          resetHint={t.doubleClickReset}
                          value={accent}
                          defaultVal={baseAccent}
                          min={0}
                          max={0.45}
                          step={0.01}
                          display={`${Math.round(accent * 100)}%`}
                          onChange={(v) => setPlanner({ accent: v })}
                        />
                        <VarSlider
                          label={t.vars.endTaper[0]}
                          title={t.vars.endTaper[1]}
                          resetHint={t.doubleClickReset}
                          value={phraseTaper}
                          defaultVal={baseTaper}
                          min={0}
                          max={0.06}
                          step={0.001}
                          display={`${Math.round(phraseTaper * 1000)} mm²`}
                          onChange={(v) => setPlanner({ phraseTaper: v })}
                        />
                        <VarSlider
                          label={t.vars.endRough[0]}
                          title={t.vars.endRough[1]}
                          resetHint={t.doubleClickReset}
                          value={tuning.phraseRough}
                          defaultVal={baseTuning.phraseRough}
                          min={0}
                          max={0.45}
                          step={0.01}
                          display={`${Math.round(tuning.phraseRough * 100)}%`}
                          onChange={(v) => setTuning({ phraseRough: v })}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {labTab === "monitor" && (
                <div className="st-lab-monitor">
                  <div className="st-trans-box">
                    <span className="st-trans-label">{t.transcriptionLabel}</span>
                    <p className="st-trans" aria-live="polite" title={trans ? `/${trans}/` : ""}>
                      {trans ? `/${trans}/` : t.readyHint}
                    </p>
                    {tags.length > 0 && (
                      <div className="st-tags">
                        {tags.map((tag) => (
                          <span key={tag} className="st-tag">
                            {tag}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="st-monitor-tabs">
                    <button
                      type="button"
                      className={`st-chip${monitorTab === "score" ? " on" : ""}`}
                      onClick={() => setMonitorTab("score")}
                    >
                      {t.tabScore}
                    </button>
                    <button
                      type="button"
                      className={`st-chip${monitorTab === "airway" ? " on" : ""}`}
                      onClick={() => setMonitorTab("airway")}
                    >
                      {t.tabAirway}
                    </button>
                    <button
                      type="button"
                      className={`st-chip${monitorTab === "ipa" ? " on" : ""}`}
                      onClick={() => setMonitorTab("ipa")}
                    >
                      {t.tabIpa}
                    </button>
                  </div>

                  {monitorTab === "score" && (
                    <div className="st-monitor-canvas">
                      <ScoreView />
                    </div>
                  )}

                  {monitorTab === "airway" && (
                    <div className="st-airway-split">
                      <div className="st-mini-pane">
                        <span className="st-mini-label">{t.areaTube}</span>
                        <div className="st-monitor-canvas">
                          <TubeView />
                        </div>
                      </div>
                      <div className="st-mini-pane">
                        <span className="st-mini-label">{t.vocalFolds}</span>
                        <div className="st-monitor-canvas">
                          <Stroboscope />
                        </div>
                      </div>
                    </div>
                  )}

                  {monitorTab === "ipa" && (
                    <div className="st-ipa-section">
                      <div className="st-pop-row">
                        {["ɑ", "i", "u", "ə"].map((v) => (
                          <button
                            key={v}
                            type="button"
                            className={`st-chip violet${padVowel === v ? " on" : ""}`}
                            onClick={() => setPadVowel(v)}
                          >
                            {v}C{v}
                          </button>
                        ))}
                      </div>
                      <div className="st-ipa-pad">
                        {QUICK_CONSONANTS.map((c) => (
                          <button
                            key={c}
                            type="button"
                            className="st-ipa-btn"
                            onClick={() => void sayPad(c)}
                            title={`Say ${padVowel}${c}${padVowel}`}
                          >
                            {c}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>
      )}
    </div>
  );
}
