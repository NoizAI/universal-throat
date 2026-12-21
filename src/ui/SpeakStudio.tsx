/**
 * UNIVERSAL THROAT // VOCAL PHYSICS ENGINE
 * Precision bio-acoustic speech studio fusing @crzytooth dark-room CT anatomy with
 * live oscilloscope, 14-segment acoustic VU meter, custom hairline glowing-ring controls,
 * and a syntax-highlighted live `throat.ts` Vocal Physics terminal.
 */
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import "./speakStudio.css";
import { useStore } from "./store.ts";
import { engine } from "../audio/AudioEngine.ts";
import { presetOf, PRESETS, speakingF0 } from "./body.ts";
import type { BodyName } from "../worklet/protocol.ts";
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
  pollChcv8CloneStatus,
  presetBodyMix,
  removeCustomVoicePreset,
  subscribeCustomVoices,
  updateCustomVoicePreset,
  voicePresetById,
  type VoicePresetItem,
} from "./voicePresets.ts";
import { BodyPad } from "./components/BodyPad.tsx";
import { AnatomyView } from "./components/AnatomyView.tsx";
import { ScoreView } from "./components/ScoreView.tsx";
import { TubeView } from "./components/TubeView.tsx";
import { Stroboscope } from "./components/Stroboscope.tsx";
import { speechInfo, speechSlots, speechWords } from "./components/SpeakPanel.tsx";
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
  type SpeakLang,
} from "./speech.ts";
import { skippedLines } from "./skipped.ts";
import { tokenizeIpa, type Emotion } from "../wasm/engine.ts";
import { setUiLang, uiText, useUiLang } from "./i18n.ts";

const AnatomyView3D = lazy(() => import("./components/AnatomyView3D.tsx").then((m) => ({ default: m.AnatomyView3D })));

const EXAMPLES: Record<SpeakLang, string[]> = {
  en: [
    "Hello. Can you hear me?",
    "She *really* meant it, didn't she?",
    "The bright, clear river runs over there!",
    "She sells sea shells by the sea shore.",
    "Every sound here is air moving through a throat.",
  ],
  zh: ["你好，听得见吗？", "今天天气真不错。", "她在海边卖贝壳。", "nǐhǎo, xièxie."],
  ja: ["こんにちは、聞こえますか？", "今日はいい天気ですね。", "海辺で貝殻を売っています。"],
  tr: ["Merhaba, nasılsın?", "Bugün hava çok güzel."],
  fi: ["Hei, kuuletko minua?", "Yöllä Suomi soi hiljaa."],
};

const QUICK_CONSONANTS = ["p", "b", "t", "d", "k", "g", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "tʃ", "dʒ", "m", "n", "ŋ", "l", "ɹ", "w", "j", "h"];
const LED_COUNT = 14;

/** Live glowing coral waveform oscilloscope reading real-time audio from `engine.analyserScope`. */
function LiveWaveCanvas({ color, gridColor }: { color: string; gridColor: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d")!;
    const buf = new Float32Array(1024);
    let raf = 0;
    let phase = 0;
    const draw = (now: number) => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cw = Math.max(1, Math.round(rect.width * dpr));
      const ch = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }
      const w = rect.width, h = rect.height;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      // Faint zero-crossing gridline
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();

      const analyser = engine.analyserScope;
      let rms = 0;
      if (analyser) {
        analyser.getFloatTimeDomainData(buf);
        for (let i = 0; i < 512; i++) rms += buf[i] * buf[i];
        rms = Math.sqrt(rms / 512);
      }

      ctx.strokeStyle = color;
      ctx.shadowColor = color;
      ctx.shadowBlur = rms > 0.004 ? 8 : 3;
      ctx.lineWidth = 1.6;
      ctx.beginPath();

      if (analyser && rms > 0.003) {
        // Trigger on rising zero-crossing for a rock-steady oscilloscope lock
        let start = 0;
        for (let i = 1; i < 512; i++) {
          if (buf[i - 1] <= 0 && buf[i] > 0) {
            start = i;
            break;
          }
        }
        const span = 320;
        const gain = Math.min(2.6, 0.44 / Math.max(0.08, rms));
        for (let i = 0; i < span; i++) {
          const x = (i / (span - 1)) * w;
          const y = h * 0.5 - Math.max(-0.92, Math.min(0.92, buf[start + i] * gain)) * (h * 0.44);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
      } else {
        // Gentle resting biological carrier pulse when idle
        phase = now * 0.0022;
        const steps = 90;
        for (let i = 0; i <= steps; i++) {
          const u = i / steps;
          const env = Math.sin(u * Math.PI);
          const y = h * 0.5 + Math.sin(u * Math.PI * 10 - phase) * env * 2.2;
          if (i === 0) ctx.moveTo(u * w, y);
          else ctx.lineTo(u * w, y);
        }
      }
      ctx.stroke();

      // Glowing leading dot at the right edge (echoing @crzytooth waveform trace!)
      ctx.shadowBlur = 10;
      ctx.fillStyle = "#fff";
      ctx.beginPath();
      ctx.arc(w - 2, h * 0.5, 2.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [color, gridColor]);

  return <canvas ref={ref} className="st-wave-canvas" aria-label="Live audio waveform oscilloscope" />;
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
  onChange: (v: number) => void;
}

function VarSlider({ label, title, value, defaultVal, min, max, step, display, resetHint, onChange }: VarSliderProps & { resetHint: string }) {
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

export function SpeakStudio() {
  const started = useStore((s) => s.started);
  const startError = useStore((s) => s.startError);
  const lightAudio = useStore((s) => s.lightAudio);
  const overloaded = useStore((s) => s.overloaded);
  const volume = useStore((s) => s.volume);
  const setVolume = useStore((s) => s.setVolume);
  const body = useStore((s) => s.body);
  const setBody = useStore((s) => s.setBody);
  const f0 = useStore((s) => s.source.f0);
  const setSource = useStore((s) => s.setSource);
  const view = useStore((s) => s.view);
  const setView = useStore((s) => s.setView);
  const start = useStore((s) => s.start);
  const uiLang = useUiLang();
  const t = uiText(uiLang);

  const { text, ipa, lang, rate, voicePresetId, emotion, emotionIntensity, tuning, accent, phraseTaper, edit, setVoicePreset, setEmotion, setEmotionIntensity, setTuning, setPlanner, resetTuning } = useSpeech();

  const [busy, setBusy] = useState(false);
  const [live, setLive] = useState({ speaking: false, rms: 0, f0: 0, voicing: 0, clock: 0, load: 0, sampleRate: 48000, error: null as string | null });
  const speakSeqRef = useRef(0);
  const [customPresets, setCustomPresets] = useState<readonly VoicePresetItem[]>(() => getCustomVoicePresets());
  const [cloneOpen, setCloneOpen] = useState(false);
  const [cloneFiles, setCloneFiles] = useState<File[]>([]);
  const [cloneName, setCloneName] = useState("");
  const [cloneMode, setCloneMode] = useState<"fast" | "refine">("fast");
  const [cloneBusy, setCloneBusy] = useState(false);
  const [cloneStatus, setCloneStatus] = useState<string | null>(null);
  const [cloneError, setCloneError] = useState<string | null>(null);
  const cloneInputRef = useRef<HTMLInputElement>(null);
  const [trans, setTrans] = useState(currentPlan()?.transcription ?? "");
  const [tags, setTags] = useState<string[]>([]);
  // Default to `code` so the live vocal physics spec sits right beside the 3D wet CT anatomy!
  const [monitor, setMonitor] = useState<"code" | "score" | "airway" | "ipa">("code");
  const [padVowel, setPadVowel] = useState("ɑ");
  const [copied, setCopied] = useState(false);

  useEffect(() => subscribeCustomVoices(() => setCustomPresets(getCustomVoicePresets())), []);

  useEffect(() => {
    preloadEnglishDict();
    edit({ text: EXAMPLES.en[0], ipa: false, lang: "en", rate: READING_RATE });
    if (voicePresetId === "default" || !voicePresetById(voicePresetId)) {
      pickVoicePreset(DEFAULT_ENGLISH_PRESET_ID);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Poll live telemetry at 20 Hz for smooth VU LED bar, F0 readout & voice clock
  useEffect(() => {
    const id = setInterval(() => {
      const t = engine.latest?.t;
      setLive({
        speaking: speakingNow(),
        rms: t ? t.outRms : 0,
        f0: t ? t.f0 : 0,
        voicing: t ? t.voicing : 0,
        clock: t ? t.clock : 0,
        load: engine.load,
        sampleRate: engine.sampleRate,
        error: engine.error,
      });
    }, 50);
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
        const t = Array.from(new Set(p.intonations.map((x) => x.toUpperCase())));
        if (p.hasFocus) t.unshift("FOCUS");
        setTags(t.slice(0, 4));
      }),
    [],
  );

  const skipped = useMemo(() => (ipa ? skippedLines(text) : []), [ipa, text]);
  const realistic = view.style === "realistic";
  const bodyKey = presetOf(body);
  const bodyCode = bodyKey ? `"${bodyKey}"` : `{ female: ${body.female.toFixed(2)}, child: ${body.child.toFixed(2)} }`;
  const baseTuning = useMemo(() => spokenDefaultsFor(body), [body]);
  const baseTaper = DEFAULT_PLANNER_TUNING.phraseTaper;
  const profileTag = voicePresetId === "default" ? "spoken_en" : `spoken_en:${voicePresetId}`;

  const plainCode = useMemo(() => {
    return [
      `// UNIVERSAL THROAT · Vocal Physics Engine`,
      `const voice = airway({ body: ${bodyCode}, profile: "${profileTag}", f0: ${Math.round(f0)}, rate: ${rate.toFixed(2)} });`,
      `voice.glottis({ chink: ${tuning.chinkScale.toFixed(2)}, oqOffset: ${tuning.oqOffset >= 0 ? "+" : ""}${tuning.oqOffset.toFixed(2)}, pToF0: ${tuning.f0PerCm.toFixed(2)}, sheen: ${tuning.sheenScale.toFixed(2)} });`,
      `voice.tract({ zeta: ${tuning.articZeta.toFixed(2)}, lipRad: ${tuning.lipRad.toFixed(2)}, wallDamp: ${tuning.wallDamping.toFixed(2)}, turb: ${tuning.turbScale.toFixed(2)} });`,
      `voice.prosody({ accent: ${accent.toFixed(2)}, endTaper: ${phraseTaper.toFixed(3)}, endRough: ${tuning.phraseRough.toFixed(2)} });`,
      `voice.speak(${JSON.stringify(text)}, { lang: "${ipa ? "ipa" : lang}" });`,
    ].join("\n");
  }, [bodyCode, profileTag, f0, rate, tuning, accent, phraseTaper, text, ipa, lang]);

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

  const activePresetItem = useMemo(
    () => (voicePresetId !== "default" ? voicePresetById(voicePresetId) : undefined),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [voicePresetId, customPresets],
  );
  const defaultF0Val = Math.round(activePresetItem ? morphedPresetF0(activePresetItem, body) : speakingF0(body));
  const baseAccent = activePresetItem ? activePresetItem.accent : DEFAULT_PLANNER_TUNING.accent;

  // Poll background Dual-SV TTA refinement status for custom CHCV8 voices
  useEffect(() => {
    const chcvId = activePresetItem?.custom ? activePresetItem.chcvVoiceId : undefined;
    if (!chcvId || !activePresetItem?.diag?.chcvRefining) return;
    let alive = true;
    const presetId = activePresetItem.id;
    const tick = async () => {
      try {
        const res = await pollChcv8CloneStatus(chcvId);
        if (!alive || !res.ok) return;
        if (!res.refining) {
          const cur = voicePresetById(presetId);
          if (cur) {
            updateCustomVoicePreset(presetId, {
              diag: { ...(cur.diag ?? {}), ...(res.diag ?? {}), chcvRefining: false },
            });
          }
          if (res.error) setCloneError(res.error);
          else setCloneStatus(null);
        }
      } catch {
        // keep polling quietly
      }
    };
    const timer = setInterval(() => void tick(), 2500);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [activePresetItem?.id, activePresetItem?.custom, activePresetItem?.chcvVoiceId, activePresetItem?.diag?.chcvRefining]);

  const handleCloneSubmit = async () => {
    if (!cloneFiles.length || cloneBusy) return;
    setCloneBusy(true);
    setCloneError(null);
    setCloneStatus(null);
    try {
      const clips = cloneFiles.slice(0, 6).map((f) => ({ blob: f, filename: f.name }));
      const res = await cloneVoiceFromClips(clips, {
        mode: cloneMode,
        sex: "auto",
        name: cloneName.trim(),
        asyncRefine: cloneMode === "refine",
      });
      const saved = addCustomVoicePreset(res.preset);
      pickVoicePreset(saved.id);
      if (lang !== "en" || ipa) edit({ lang: "en", ipa: false });
      setCloneFiles([]);
      setCloneName("");
      if (cloneInputRef.current) cloneInputRef.current.value = "";
      setCloneStatus(formatCloneDiagnostics(saved, { durationSec: res.durationSec, elapsedSec: res.elapsedSec }));
    } catch (err) {
      setCloneError(err instanceof Error ? err.message : String(err));
    } finally {
      setCloneBusy(false);
    }
  };

  const handleDeleteClone = () => {
    if (!activePresetItem?.custom) return;
    const delId = activePresetItem.id;
    const chcvId = activePresetItem.chcvVoiceId;
    stopSpeaking();
    removeCustomVoicePreset(delId);
    if (chcvId) void deleteChcv8Voice(chcvId);
    pickVoicePreset(DEFAULT_ENGLISH_PRESET_ID);
    setCloneStatus(null);
    setCloneError(null);
  };

  const speak = async () => {
    const seq = ++speakSeqRef.current;
    setBusy(true);
    try {
      await start();
      if (seq !== speakSeqRef.current || !useStore.getState().started) return;
      const st = useStore.getState();
      const sp = useSpeech.getState();
      await speakText(sp.text, { ipa: sp.ipa, lang: sp.lang, body: st.body, rate: sp.rate, f0: st.source.f0, emotion: sp.emotion, emotionIntensity: sp.emotionIntensity });
      if (seq !== speakSeqRef.current) stopSpeaking();
    } finally {
      if (seq === speakSeqRef.current) setBusy(false);
    }
  };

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

  const pickLang = (l: SpeakLang) => {
    if (l === lang && !ipa) return;
    if (l !== lang && EXAMPLES[lang].includes(text)) edit({ text: EXAMPLES[l][0], lang: l, ipa: false });
    else edit({ lang: l, ipa: false });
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

  const pickBody = (b: BodyName) => {
    setBody(PRESETS[b]);
  };

  const sayPad = async (c: string) => {
    await start();
    if (!useStore.getState().started) return;
    speakPhrases([{ segments: tokenizeIpa(`ˈ${padVowel}${c}${padVowel}`), intonation: "flat" }], { body, rate, f0, ipaInput: true });
  };

  const Face = view.threeD ? AnatomyView3D : AnatomyView;
  const activeF0 = live.voicing > 0.25 && live.f0 > 30 ? live.f0 : f0;
  const litLeds = Math.min(LED_COUNT, Math.round(Math.pow(Math.min(1, live.rms * 4.2), 0.65) * LED_COUNT));
  const ratePct = ((rate - 0.5) / (1.8 - 0.5)) * 100;
  const emoIntPct = (emotionIntensity / 1.5) * 100;

  return (
    <div className={`studio${realistic ? " style-realistic" : " is-vector"}`}>
      {/* ---- Editorial Bio-Telemetry Top Header */}
      <header className="st-bar">
        <div className="st-brand">
          <div className="st-brand-top">
            <span className="st-title">
              UNIVERSAL <span className="st-title-accent">THROAT</span>
            </span>
          </div>
          <div className="st-brand-sub">
            <strong>{t.brandLead}</strong>
            <span>·</span>
            <span>{t.brandSub}</span>
          </div>
        </div>

        {/* Center: Live F0 readout + 14-segment glowing LED meter + Voice Body */}
        <div className="st-meter-strip">
          <div className="st-readout-block">
            <span className="st-readout-cap">{t.pitchCap}</span>
            <span className="st-readout-num">{String(Math.round(activeF0)).padStart(3, "0")} Hz</span>
          </div>
          <div className="st-led-bar" aria-label="Live acoustic output meter">
            {Array.from({ length: LED_COUNT }, (_, i) => (
              <span key={i} className={`st-led${i < litLeds ? " lit" : ""}${i >= LED_COUNT - 3 ? " peak" : ""}`} />
            ))}
          </div>
          <div className="st-body-group" role="group" aria-label="Voice body">
            {(["male", "female", "child"] as BodyName[]).map((b) => (
              <button key={b} className={`st-pill${bodyKey === b ? " on" : ""}`} onClick={() => pickBody(b)}>
                {t.body[b]}
              </button>
            ))}
            <BodyPad />
          </div>
        </div>

        {/* Right: LIVE status + Voice Clock + Volume + UI Language Switch */}
        <div className="st-right-bar">
          <div className="st-live-meta">
            <span className={`st-live-row${isSpeaking ? " on" : ""}`}>
              <span className="st-dot" />
              {isSpeaking ? t.live : started ? `${t.ready} · ${Math.round(live.load * 100)}%` : t.idle}
            </span>
            <span className="st-clock">
              {live.clock.toFixed(2)} s · {Math.round((started ? live.sampleRate : 48000) / 1000)} kHz{lightAudio ? " (light)" : ""}
            </span>
          </div>
          <label className="st-vol">
            <span>{t.vol}</span>
            <input
              className="st-slider"
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={volume}
              style={{ "--pct": `${volume * 100}%` } as React.CSSProperties}
              onChange={(e) => setVolume(Number(e.target.value))}
            />
          </label>
          <div className="st-lang-switch" role="group" aria-label={t.langToggleTitle} title={t.langToggleTitle}>
            <button
              type="button"
              className={`st-lang-btn${uiLang === "zh" ? " on" : ""}`}
              onClick={() => setUiLang("zh")}
            >
              中
            </button>
            <button
              type="button"
              className={`st-lang-btn${uiLang === "en" ? " on" : ""}`}
              onClick={() => setUiLang("en")}
            >
              EN
            </button>
            <button
              type="button"
              className={`st-lang-btn${uiLang === "ja" ? " on" : ""}`}
              onClick={() => setUiLang("ja")}
            >
              日
            </button>
          </div>
        </div>
      </header>

      {/* ---- Main 2-Column Cinema Stage & Bio-Code Instrument Rack */}
      <main className="st-main">
        {/* Left: Full-bleed 3D Real CT Anatomy + Translucent Throat & Clean Stage Toolbar */}
        <section className="st-stage" aria-label="Live 3D vocal anatomy">
          <div className="st-stage-toolbar">
            <span className="st-stage-meta">{t.stageMeta}</span>
            <div className="st-pills" role="group" aria-label="Anatomy view options">
              <button
                className={`st-pill${realistic ? " on" : ""}`}
                onClick={() => setView(realistic ? { style: "vector" } : { style: "realistic", threeD: true })}
                title={t.realisticTitle}
              >
                {realistic ? t.realistic : t.vector}
              </button>
              <button className={`st-pill${view.threeD ? " on" : ""}`} onClick={() => setView({ threeD: !view.threeD })}>
                3D
              </button>
              {realistic && view.threeD && (
                <button className={`st-pill${view.throat ? " on" : ""}`} onClick={() => setView({ throat: !view.throat })} title={t.throatTitle}>
                  {t.throat}
                </button>
              )}
              {view.threeD && (
                <button
                  className={`st-pill emerald${view.partsMap ? " on" : ""}`}
                  onClick={() => setView({ partsMap: !view.partsMap })}
                  title={t.partsTitle}
                >
                  {t.parts}
                </button>
              )}
              <button className={`st-pill violet${view.handles ? " on" : ""}`} onClick={() => setView({ handles: !view.handles })} title={t.handlesTitle}>
                {t.handles}
              </button>
              <button className={`st-pill${view.particles ? " on" : ""}`} onClick={() => setView({ particles: !view.particles })}>
                {t.flow}
              </button>
              <button className={`st-pill${view.pressure ? " on" : ""}`} onClick={() => setView({ pressure: !view.pressure })}>
                {t.pressure}
              </button>
              <button className={`st-pill${view.calipers ? " on" : ""}`} onClick={() => setView({ calipers: !view.calipers })} title={t.hudTitle}>
                {t.hud}
              </button>
            </div>
          </div>

          <div className="st-stage-viewport">
            <Suspense fallback={null}>
              <Face slots={speechSlots} info={speechInfo} overlay={speechWords} />
            </Suspense>
            {realistic && view.threeD && !view.partsMap && (
              <span className={`st-stage-credit${view.calipers ? "" : " no-hud"}`}>{t.stageCredit}</span>
            )}
          </div>
        </section>

        {/* Right: Precision Bio-Code Instrument Rack */}
        <aside className="st-console">
          {/* 1. Live Oscilloscope + Utterance Deck */}
          <section className="st-card st-frame" aria-label="Speak utterance">
            <div className="st-card-head">
              <span className="st-card-title">{t.synthTitle}</span>
              <div className="st-pills">
                {(["en", "zh", "ja", "tr", "fi"] as SpeakLang[]).map((l) => (
                  <button key={l} className={`st-pill${!ipa && lang === l ? " on" : ""}`} onClick={() => pickLang(l)}>
                    {l.toUpperCase()}
                  </button>
                ))}
                <button className={`st-pill violet${ipa ? " on" : ""}`} onClick={() => edit({ ipa: !ipa })}>
                  IPA
                </button>
              </div>
            </div>
            <div className="st-card-body">
              {/* Live glowing waveform strip */}
              <div className="st-wave-strip">
                <div className="st-wave-stats">
                  <span className="st-wave-hz">{activeF0.toFixed(1)} Hz</span>
                  <span className="st-wave-sub">{(1000 / Math.max(40, activeF0)).toFixed(1)} {t.msPerCycle}</span>
                </div>
                <LiveWaveCanvas
                  color={realistic ? "#ff6b81" : "#4fb6f2"}
                  gridColor={realistic ? "rgba(255, 107, 129, 0.14)" : "rgba(79, 182, 242, 0.16)"}
                />
              </div>

              <textarea
                className="st-textarea"
                value={text}
                onChange={(e) => edit({ text: e.target.value })}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) void speak();
                  e.stopPropagation();
                }}
                rows={2}
                spellCheck={!ipa}
                lang={ipa ? undefined : lang === "zh" ? "zh-CN" : lang === "ja" ? "ja" : lang}
                placeholder={ipa ? t.placeholderIpa : t.placeholderText}
              />

              <div className="st-speak-controls">
                <button className={`st-speak-btn${isSpeaking ? " playing" : ""}`} onClick={toggleSpeak}>
                  {busy ? t.preparing : isSpeaking ? t.stop : t.speak}
                </button>
                <select
                  className="st-select"
                  aria-label="Voice preset"
                  value={
                    voicePresetById(voicePresetId)
                      ? voicePresetId
                      : lang === "zh"
                        ? defaultMandarinPresetId(body)
                        : lang === "ja"
                          ? defaultJapanesePresetId(body)
                          : DEFAULT_ENGLISH_PRESET_ID
                  }
                  onChange={(e) => pickVoicePreset(e.target.value)}
                >
                  {customPresets.length > 0 && (
                    <optgroup label={t.customClonesGroup}>
                      {customPresets.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.label}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  {lang === "zh" && (
                    <optgroup label={t.mandarinVoicesGroup}>
                      {MANDARIN_VOICE_PRESETS.map((p) => (
                        <option key={p.id} value={p.id}>
                          {uiLang === "zh" ? p.label : uiLang === "ja" ? (p.labelJa ?? p.labelEn ?? p.label) : (p.labelEn ?? p.label)}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  {lang === "ja" && (
                    <optgroup label={t.japaneseVoicesGroup}>
                      {JAPANESE_VOICE_PRESETS.map((p) => (
                        <option key={p.id} value={p.id}>
                          {uiLang === "zh" ? p.label : uiLang === "ja" ? (p.labelJa ?? p.labelEn ?? p.label) : (p.labelEn ?? p.label)}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  <optgroup label={t.builtinClonesGroup}>
                    {CLONED_VOICE_PRESETS.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </optgroup>
                  {lang !== "zh" && (
                    <optgroup label={t.mandarinVoicesGroup}>
                      {MANDARIN_VOICE_PRESETS.map((p) => (
                        <option key={p.id} value={p.id}>
                          {uiLang === "zh" ? p.label : uiLang === "ja" ? (p.labelJa ?? p.labelEn ?? p.label) : (p.labelEn ?? p.label)}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  {lang !== "ja" && (
                    <optgroup label={t.japaneseVoicesGroup}>
                      {JAPANESE_VOICE_PRESETS.map((p) => (
                        <option key={p.id} value={p.id}>
                          {uiLang === "zh" ? p.label : uiLang === "ja" ? (p.labelJa ?? p.labelEn ?? p.label) : (p.labelEn ?? p.label)}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
                <button
                  type="button"
                  className={`st-pill violet${cloneOpen ? " on" : ""}`}
                  onClick={() => setCloneOpen((v) => !v)}
                  title={t.cloneTitle}
                >
                  {t.cloneBtn}
                </button>
                {!ipa && lang === "en" && (
                  <select
                    className="st-select"
                    aria-label={t.emotionLabel}
                    value={emotion}
                    onChange={(e) => setEmotion(e.target.value as Emotion)}
                  >
                    {(["neutral", "happy", "angry", "sad", "surprise"] as const).map((emo) => (
                      <option key={emo} value={emo}>
                        {t.emotions[emo]}
                      </option>
                    ))}
                  </select>
                )}
                {!ipa && lang === "en" && emotion !== "neutral" && (
                  <label className="st-rate">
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
                <select
                  className="st-select"
                  aria-label="Examples"
                  value=""
                  onChange={(e) => {
                    if (e.target.value) edit({ text: e.target.value, ipa: false });
                  }}
                >
                  <option value="" disabled>
                    {t.examplesPlaceholder}
                  </option>
                  {EXAMPLES[lang].map((ex) => (
                    <option key={ex} value={ex}>
                      {ex}
                    </option>
                  ))}
                </select>
                <label className="st-rate">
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
              </div>

              {cloneOpen && (
                <div className="st-clone-drawer" aria-label={t.cloneTitle}>
                  <div className="st-clone-row">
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
                      className="st-pill"
                      onClick={() => cloneInputRef.current?.click()}
                    >
                      {cloneFiles.length > 0
                        ? `${cloneFiles[0].name}${cloneFiles.length > 1 ? ` +${cloneFiles.length - 1}` : ""}`
                        : t.cloneUploadLabel}
                    </button>
                    <input
                      type="text"
                      className="st-clone-input"
                      value={cloneName}
                      placeholder={t.cloneNamePlaceholder}
                      onChange={(e) => setCloneName(e.target.value)}
                      onKeyDown={(e) => e.stopPropagation()}
                    />
                  </div>
                  <div className="st-clone-row">
                    <select
                      className="st-select"
                      aria-label={t.cloneTitle}
                      value={cloneMode}
                      onChange={(e) => setCloneMode(e.target.value === "refine" ? "refine" : "fast")}
                    >
                      <option value="fast">{t.cloneModeFast}</option>
                      <option value="refine">{t.cloneModeRefine}</option>
                    </select>
                    <button
                      type="button"
                      className="st-pill violet on"
                      disabled={cloneBusy || cloneFiles.length === 0}
                      onClick={() => void handleCloneSubmit()}
                    >
                      {cloneBusy ? t.cloneBusy : t.cloneStart}
                    </button>
                    {activePresetItem?.custom && (
                      <button type="button" className="st-pill" onClick={handleDeleteClone}>
                        {t.cloneDelete}
                      </button>
                    )}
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

              <div className="st-trans-row">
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
            </div>
          </section>

          {/* 2. Physical Airway & Speech Engine Variables */}
          <section className="st-card st-frame" aria-label="Speech engine variables">
            <div className="st-card-head">
              <span className="st-card-title">{t.physicsTitle}</span>
              <div className="st-pills">
                <button
                  className={`st-pill${tuning.nasalOpen >= 0.5 ? " on" : ""}`}
                  onClick={() => setTuning({ nasalOpen: tuning.nasalOpen >= 0.5 ? 0 : 1 })}
                  title={t.nasalTitle}
                >
                  {tuning.nasalOpen >= 0.5 ? t.nasalOn : t.nasalOff}
                </button>
                <button
                  className="st-pill"
                  onClick={() => {
                    resetTuning(body);
                    setSource({ f0: defaultF0Val });
                  }}
                >
                  {t.reset}
                </button>
              </div>
            </div>
            <div className="st-card-body">
              <div className="st-var-groups">
                <div className="st-var-group">
                  <div className="st-var-group-label">{t.groupGlottis}</div>
                  <div className="st-var-grid">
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
                  <div className="st-var-grid">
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
                  <div className="st-var-grid">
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
          </section>

          {/* 3. Live `throat.ts` Vocal Physics Spec Terminal & Diagnostics Deck */}
          <section className="st-card st-frame st-monitor" aria-label="Live vocal physics spec and diagnostics">
            <div className="st-card-head">
              <span className="st-card-title violet">{t.codeTitle}</span>
              <div className="st-pills">
                <button className={`st-pill violet${monitor === "code" ? " on" : ""}`} onClick={() => setMonitor("code")}>
                  throat.ts
                </button>
                <button className={`st-pill${monitor === "score" ? " on" : ""}`} onClick={() => setMonitor("score")}>
                  {t.tabScore}
                </button>
                <button className={`st-pill${monitor === "airway" ? " on" : ""}`} onClick={() => setMonitor("airway")}>
                  {t.tabAirway}
                </button>
                <button className={`st-pill${monitor === "ipa" ? " on" : ""}`} onClick={() => setMonitor("ipa")}>
                  {t.tabIpa}
                </button>
              </div>
            </div>
            <div className="st-card-body">
              {monitor === "code" && (
                <div className="st-code-wrap">
                  <div className="st-code-bar">
                    <span>{t.codeSubtitle}</span>
                    <button
                      className="st-pill violet"
                      onClick={() => {
                        void navigator.clipboard?.writeText(plainCode);
                        setCopied(true);
                        setTimeout(() => setCopied(false), 1200);
                      }}
                    >
                      {copied ? t.copied : t.copy}
                    </button>
                  </div>
                  <div className="st-code-lines" role="region" aria-label="Live Universal Throat vocal physics spec">
                    <div className="st-code-line">
                      <span className="st-ln">01</span>
                      <span className="tok-cm">{"// UNIVERSAL THROAT · Vocal Physics Engine"}</span>
                    </div>
                    <div className="st-code-line">
                      <span className="st-ln">02</span>
                      <span>
                        <span className="tok-kw">const</span> voice <span className="tok-punc">=</span> <span className="tok-fn">airway</span>
                        <span className="tok-punc">({"{"}</span> <span className="tok-key">body</span>:{" "}
                        {bodyKey ? (
                          <span className="tok-str">{`"${bodyKey}"`}</span>
                        ) : (
                          <>
                            <span className="tok-punc">{"{"}</span> <span className="tok-key">female</span>:{" "}
                            <span className="tok-num">{body.female.toFixed(2)}</span>, <span className="tok-key">child</span>:{" "}
                            <span className="tok-num">{body.child.toFixed(2)}</span> <span className="tok-punc">{"}"}</span>
                          </>
                        )},{" "}
                        <span className="tok-key">profile</span>: <span className="tok-str">"{profileTag}"</span>,{" "}
                        <span className="tok-key">f0</span>: <span className="tok-num">{Math.round(f0)}</span>, <span className="tok-key">rate</span>:{" "}
                        <span className="tok-num">{rate.toFixed(2)}</span> <span className="tok-punc">{"});"}</span>
                      </span>
                    </div>
                    <div className="st-code-line">
                      <span className="st-ln">03</span>
                      <span>
                        voice.<span className="tok-fn">glottis</span>
                        <span className="tok-punc">({"{"}</span> <span className="tok-key">chink</span>: <span className="tok-num">{tuning.chinkScale.toFixed(2)}</span>,{" "}
                        <span className="tok-key">oq</span>: <span className="tok-num">{`${tuning.oqOffset >= 0 ? "+" : ""}${tuning.oqOffset.toFixed(2)}`}</span>,{" "}
                        <span className="tok-key">pToF0</span>: <span className="tok-num">{tuning.f0PerCm.toFixed(2)}</span>,{" "}
                        <span className="tok-key">sheen</span>: <span className="tok-num">{tuning.sheenScale.toFixed(2)}</span> <span className="tok-punc">{"});"}</span>
                      </span>
                    </div>
                    <div className="st-code-line">
                      <span className="st-ln">04</span>
                      <span>
                        voice.<span className="tok-fn">tract</span>
                        <span className="tok-punc">({"{"}</span> <span className="tok-key">zeta</span>: <span className="tok-num">{tuning.articZeta.toFixed(2)}</span>,{" "}
                        <span className="tok-key">lipRad</span>: <span className="tok-num">{tuning.lipRad.toFixed(2)}</span>,{" "}
                        <span className="tok-key">wallDamp</span>: <span className="tok-num">{tuning.wallDamping.toFixed(2)}</span>,{" "}
                        <span className="tok-key">turb</span>: <span className="tok-num">{tuning.turbScale.toFixed(2)}</span> <span className="tok-punc">{"});"}</span>
                      </span>
                    </div>
                    <div className="st-code-line">
                      <span className="st-ln">05</span>
                      <span>
                        voice.<span className="tok-fn">prosody</span>
                        <span className="tok-punc">({"{"}</span> <span className="tok-key">accent</span>: <span className="tok-num">{accent.toFixed(2)}</span>,{" "}
                        <span className="tok-key">endTaper</span>: <span className="tok-num">{phraseTaper.toFixed(3)}</span>,{" "}
                        <span className="tok-key">endRough</span>: <span className="tok-num">{tuning.phraseRough.toFixed(2)}</span> <span className="tok-punc">{"});"}</span>
                      </span>
                    </div>
                    <div className="st-code-line">
                      <span className="st-ln">06</span>
                      <span>
                        voice.<span className="tok-fn">speak</span>
                        <span className="tok-punc">(</span>
                        <span className="tok-str">{JSON.stringify(text)}</span>, <span className="tok-punc">{"{"}</span> <span className="tok-key">lang</span>:{" "}
                        <span className="tok-str">"{ipa ? "ipa" : lang}"</span> <span className="tok-punc">{"});"}</span>
                      </span>
                    </div>
                  </div>
                </div>
              )}
              {monitor === "score" && (
                <div className="st-monitor-canvas">
                  <ScoreView />
                </div>
              )}
              {monitor === "airway" && (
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
              {monitor === "ipa" && (
                <>
                  <div className="st-pills">
                    {["ɑ", "i", "u", "ə"].map((v) => (
                      <button key={v} className={`st-pill violet${padVowel === v ? " on" : ""}`} onClick={() => setPadVowel(v)}>
                        {v}C{v}
                      </button>
                    ))}
                  </div>
                  <div className="st-ipa-pad">
                    {QUICK_CONSONANTS.map((c) => (
                      <button key={c} className="st-ipa-btn" onClick={() => void sayPad(c)} title={`Say ${padVowel}${c}${padVowel}`}>
                        {c}
                      </button>
                    ))}
                  </div>
                </>
              )}
            </div>
          </section>
        </aside>
      </main>
    </div>
  );
}
