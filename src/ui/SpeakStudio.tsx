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
  DEFAULT_VOICE_TWEAKS,
  MANDARIN_VOICE_PRESETS,
  addCustomVoicePreset,
  applyVoiceTweaks,
  cloneVoiceFromClips,
  defaultMandarinPresetId,
  formatCloneDiagnostics,
  getCustomVoicePresets,
  isEnglishClonePreset,
  isMandarinVoicePreset,
  parseVoiceProfileJson,
  presetBodyMix,
  removeCustomVoicePreset,
  setBuiltinVoiceTweaks,
  subscribeCustomVoices,
  updateCustomVoicePreset,
  voicePresetById,
  type CloneAudioClip,
  type VoicePresetItem,
  type VoiceTweaks,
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
  LEGACY_TUNING,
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
function LiveWaveCanvas({ color }: { color: string }) {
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
      ctx.strokeStyle = "rgba(255, 107, 129, 0.14)";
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
  }, [color]);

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

  const { text, ipa, lang, rate, spokenProfile, voicePresetId, emotion, tuning, accent, phraseTaper, edit, setSpokenProfile, setVoicePreset, setEmotion, setTuning, setPlanner, resetTuning } = useSpeech();

  const [busy, setBusy] = useState(false);
  const [live, setLive] = useState({ speaking: false, rms: 0, f0: 0, voicing: 0, clock: 0, load: 0 });
  const [trans, setTrans] = useState(currentPlan()?.transcription ?? "");
  const [tags, setTags] = useState<string[]>([]);
  const [customVoices, setCustomVoices] = useState<readonly VoicePresetItem[]>(() => getCustomVoicePresets());
  const [cloneOpen, setCloneOpen] = useState(false);
  const [cloneBusy, setCloneBusy] = useState(false);
  const [cloneSex, setCloneSex] = useState<"auto" | "female" | "male">("auto");
  const [cloneStatus, setCloneStatus] = useState<string>("");
  const [cloneMeta, setCloneMeta] = useState<{ id: string; durationSec: number; elapsedSec: number } | null>(null);
  const [cloneErr, setCloneErr] = useState<string>("");
  const [cloneDrag, setCloneDrag] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recSec, setRecSec] = useState(0);
  const [refAudio, setRefAudio] = useState<{ url: string; name: string } | null>(null);
  const [refPlaying, setRefPlaying] = useState(false);
  const [tweaks, setTweaks] = useState<VoiceTweaks>({ ...DEFAULT_VOICE_TWEAKS });
  const fileInputRef = useRef<HTMLInputElement>(null);
  const refAudioElRef = useRef<HTMLAudioElement | null>(null);
  const recRef = useRef<{ recorder: MediaRecorder; stream: MediaStream; chunks: Blob[]; timer: number; t0: number } | null>(null);

  useEffect(() => subscribeCustomVoices(() => setCustomVoices(getCustomVoicePresets())), []);
  useEffect(() => () => {
    const r = recRef.current;
    if (r) {
      window.clearInterval(r.timer);
      r.stream.getTracks().forEach((t) => t.stop());
      recRef.current = null;
    }
    if (refAudioElRef.current) {
      refAudioElRef.current.pause();
      refAudioElRef.current = null;
    }
  }, []);
  useEffect(() => () => {
    if (refAudio?.url) URL.revokeObjectURL(refAudio.url);
  }, [refAudio]);
  // Default to `code` so the live vocal physics spec sits right beside the 3D wet CT anatomy!
  const [monitor, setMonitor] = useState<"code" | "score" | "airway" | "ipa">("code");
  const [padVowel, setPadVowel] = useState("ɑ");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    preloadEnglishDict();
    edit({ text: EXAMPLES.en[0], ipa: false, lang: "en", rate: READING_RATE });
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
  const baseTuning = useMemo(() => (spokenProfile ? spokenDefaultsFor(body) : LEGACY_TUNING), [spokenProfile, body]);
  const baseAccent = spokenProfile ? DEFAULT_PLANNER_TUNING.accent : 0.14;
  const baseTaper = spokenProfile ? DEFAULT_PLANNER_TUNING.phraseTaper : 0.0;

  const profileTag =
    voicePresetId === "default" ? (spokenProfile ? "spoken_en" : "legacy") : `spoken_en:${voicePresetId}`;

  const plainCode = useMemo(() => {
    return [
      `// UNIVERSAL THROAT · Vocal Physics Engine`,
      `const voice = airway({ body: "${bodyKey}", profile: "${profileTag}", f0: ${Math.round(f0)}, rate: ${rate.toFixed(2)} });`,
      `voice.glottis({ chink: ${tuning.chinkScale.toFixed(2)}, oqOffset: ${tuning.oqOffset >= 0 ? "+" : ""}${tuning.oqOffset.toFixed(2)}, pToF0: ${tuning.f0PerCm.toFixed(2)}, sheen: ${tuning.sheenScale.toFixed(2)} });`,
      `voice.tract({ zeta: ${tuning.articZeta.toFixed(2)}, lipRad: ${tuning.lipRad.toFixed(2)}, wallDamp: ${tuning.wallDamping.toFixed(2)}, turb: ${tuning.turbScale.toFixed(2)} });`,
      `voice.prosody({ accent: ${accent.toFixed(2)}, endTaper: ${phraseTaper.toFixed(3)}, endRough: ${tuning.phraseRough.toFixed(2)} });`,
      `voice.speak(${JSON.stringify(text)}, { lang: "${ipa ? "ipa" : lang}" });`,
    ].join("\n");
  }, [bodyKey, profileTag, f0, rate, tuning, accent, phraseTaper, text, ipa, lang]);

  const pickVoicePreset = (id: string) => {
    if (id === "default") {
      setVoicePreset("default");
      setSource({ f0: speakingF0(body) });
      setPlanner({ accent: baseAccent });
      edit({ rate: READING_RATE });
      setTweaks({ ...DEFAULT_VOICE_TWEAKS });
      return;
    }
    const preset = voicePresetById(id);
    if (!preset) return;
    setBody(presetBodyMix(preset));
    setVoicePreset(preset.id);
    setSource({ f0: preset.f0Hz });
    setPlanner({ accent: preset.accent });
    if (typeof preset.rate === "number" && Number.isFinite(preset.rate)) {
      edit({ rate: preset.rate });
    }
    setTweaks(preset.tweaks ? { ...preset.tweaks } : { ...DEFAULT_VOICE_TWEAKS });
    if (started) engine.setVoiceProfile(preset.profile);
  };

  const activeCustomPreset = useMemo(
    () => customVoices.find((p) => p.id === voicePresetId),
    [customVoices, voicePresetId],
  );
  const activePresetItem = useMemo(
    () => (voicePresetId !== "default" ? voicePresetById(voicePresetId) : undefined),
    [voicePresetId, customVoices],
  );
  const activeCloneDiag = useMemo(() => {
    if (!activePresetItem) return "";
    const meta = cloneMeta && cloneMeta.id === activePresetItem.id ? cloneMeta : undefined;
    return formatCloneDiagnostics(activePresetItem, meta);
  }, [activePresetItem, cloneMeta]);

  const applyLiveTweaks = (next: VoiceTweaks) => {
    setTweaks(next);
    if (!activePresetItem) return;
    const base = activePresetItem.baseProfile ?? activePresetItem.profile;
    const prof = applyVoiceTweaks(base, next);
    if (activeCustomPreset) {
      updateCustomVoicePreset(activeCustomPreset.id, { profile: prof, tweaks: next });
    } else {
      setBuiltinVoiceTweaks(activePresetItem.id, next);
    }
    if (started) engine.setVoiceProfile(prof);
  };

  const toggleRefPlayback = () => {
    if (!refAudio) return;
    if (refPlaying && refAudioElRef.current) {
      refAudioElRef.current.pause();
      refAudioElRef.current.currentTime = 0;
      setRefPlaying(false);
      return;
    }
    if (live.speaking) stopSpeaking();
    if (!refAudioElRef.current) {
      refAudioElRef.current = new Audio();
      refAudioElRef.current.onended = () => setRefPlaying(false);
      refAudioElRef.current.onerror = () => setRefPlaying(false);
    }
    refAudioElRef.current.src = refAudio.url;
    refAudioElRef.current.currentTime = 0;
    setRefPlaying(true);
    void refAudioElRef.current.play().catch(() => setRefPlaying(false));
  };

  const handleCloneClips = async (clips: readonly CloneAudioClip[]) => {
    if (!clips.length) return;
    setCloneErr("");
    if (clips.length === 1 && clips[0].filename.toLowerCase().endsWith(".json")) {
      try {
        const textJson = await clips[0].blob.text();
        const preset = addCustomVoicePreset(parseVoiceProfileJson(textJson, clips[0].filename));
        pickVoicePreset(preset.id);
        setCloneStatus(t.importedProfile(preset.label));
      } catch (e) {
        setCloneErr(e instanceof Error ? e.message : t.invalidProfileJson);
      }
      return;
    }
    const audioClips = clips.filter((c) => !c.filename.toLowerCase().endsWith(".json")).slice(0, 6);
    if (!audioClips.length) return;
    const previewUrl = URL.createObjectURL(audioClips[0].blob);
    setRefPlaying(false);
    if (refAudioElRef.current) refAudioElRef.current.pause();
    setRefAudio({ url: previewUrl, name: audioClips[0].filename });

    setCloneBusy(true);
    setCloneStatus(t.cloningFile(audioClips[0].filename, true, audioClips.length));
    try {
      const res = await cloneVoiceFromClips(audioClips, { filename: audioClips[0].filename, mode: "refine", sex: cloneSex });
      const saved = addCustomVoicePreset(res.preset);
      pickVoicePreset(saved.id);
      setCloneMeta({ id: saved.id, durationSec: res.durationSec, elapsedSec: res.elapsedSec });
      setCloneStatus(t.clonedSummary(saved.label, res.durationSec.toFixed(1), res.elapsedSec.toFixed(1), res.clipCount));
    } catch (e) {
      setCloneStatus("");
      setCloneErr(e instanceof Error ? e.message : t.cloneFailed);
    } finally {
      setCloneBusy(false);
    }
  };

  const handleCloneBlob = (blob: Blob, filename: string) => handleCloneClips([{ blob, filename }]);

  const toggleMicRecord = async () => {
    if (recording && recRef.current) {
      recRef.current.recorder.stop();
      return;
    }
    setCloneErr("");
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setCloneErr(t.micUnsupported);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : MediaRecorder.isTypeSupported("audio/webm")
          ? "audio/webm"
          : "";
      const recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
      const chunks: Blob[] = [];
      const t0 = performance.now();
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onstop = () => {
        const cur = recRef.current;
        if (cur) {
          window.clearInterval(cur.timer);
          cur.stream.getTracks().forEach((t) => t.stop());
          recRef.current = null;
        }
        setRecording(false);
        setRecSec(0);
        const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        const ext = (recorder.mimeType || "").includes("ogg") ? "ogg" : "webm";
        if (blob.size > 0) void handleCloneBlob(blob, `mic_${Math.round(Date.now() / 1000) % 10000}.${ext}`);
      };
      const timer = window.setInterval(() => setRecSec((performance.now() - t0) / 1000), 100);
      recRef.current = { recorder, stream, chunks, timer, t0 };
      setRecording(true);
      setRecSec(0);
      setCloneStatus(t.micRecording);
      recorder.start();
    } catch (e) {
      setCloneErr(e instanceof Error ? e.message : t.micDenied);
    }
  };

  const exportActiveCustom = () => {
    if (!activeCustomPreset) return;
    const blob = new Blob([JSON.stringify(activeCustomPreset.profile, null, 2) + "\n"], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${activeCustomPreset.id}.voice.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const deleteActiveCustom = () => {
    if (!activeCustomPreset) return;
    removeCustomVoicePreset(activeCustomPreset.id);
    pickVoicePreset("default");
    setCloneStatus(t.removedCustom);
  };

  const speak = async () => {
    if (refPlaying && refAudioElRef.current) {
      refAudioElRef.current.pause();
      setRefPlaying(false);
    }
    setBusy(true);
    try {
      await start();
      if (!useStore.getState().started) return;
      await speakText(text, { ipa, lang, body, rate, f0, emotion });
    } finally {
      setBusy(false);
    }
  };

  const toggleSpeak = () => (live.speaking ? stopSpeaking() : void speak());

  const pickLang = (l: SpeakLang) => {
    if (l === lang && !ipa) return;
    if (l !== lang && EXAMPLES[lang].includes(text)) edit({ text: EXAMPLES[l][0], lang: l, ipa: false });
    else edit({ lang: l, ipa: false });
    if (l === "zh") {
      if (voicePresetId === "default" || isEnglishClonePreset(voicePresetId)) {
        pickVoicePreset(defaultMandarinPresetId(body));
      }
    } else if (isMandarinVoicePreset(voicePresetId)) {
      pickVoicePreset("default");
    }
  };

  const pickBody = (b: BodyName) => {
    if (lang === "zh" && (b === "male" || b === "female") && (voicePresetId === "default" || isMandarinVoicePreset(voicePresetId))) {
      pickVoicePreset(b === "female" ? "zh_qinghe" : "zh_chenye");
      return;
    }
    if (b === "child" && isMandarinVoicePreset(voicePresetId)) {
      setVoicePreset("default");
    }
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
            <span className={`st-live-row${live.speaking ? " on" : ""}`}>
              <span className="st-dot" />
              {live.speaking ? t.live : started ? `${t.ready} · ${Math.round(live.load * 100)}%` : t.idle}
            </span>
            <span className="st-clock">{live.clock.toFixed(2)} s · 48 kHz</span>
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
            {realistic && view.threeD && (
              <span className="st-stage-credit">{t.stageCredit}</span>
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
                <LiveWaveCanvas color={realistic ? "#ff6b81" : "#4fb6f2"} />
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
                <button className={`st-speak-btn${live.speaking ? " playing" : ""}`} onClick={toggleSpeak}>
                  {busy ? t.preparing : live.speaking ? t.stop : t.speak}
                </button>
                <select
                  className="st-select"
                  aria-label="Voice preset"
                  value={voicePresetId}
                  onChange={(e) => pickVoicePreset(e.target.value)}
                >
                  <option value="default">{t.voiceDefault}</option>
                  {customVoices.length > 0 && (
                    <optgroup label={t.customClonedGroup}>
                      {customVoices.map((p) => (
                        <option key={p.id} value={p.id}>
                          ★ {p.label}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  {lang === "zh" && (
                    <optgroup label={t.mandarinVoicesGroup}>
                      {MANDARIN_VOICE_PRESETS.map((p) => (
                        <option key={p.id} value={p.id}>
                          {uiLang === "zh" ? p.label : (p.labelEn ?? p.label)}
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
                          {uiLang === "zh" ? p.label : (p.labelEn ?? p.label)}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
                <button
                  type="button"
                  className={`st-clone-toggle${cloneOpen ? " active" : ""}`}
                  onClick={() => setCloneOpen((v) => !v)}
                  title={t.cloneBtnTitle}
                >
                  {cloneBusy ? t.cloningBtn : t.cloneBtn}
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
                <div
                  className={`st-clone-bar${cloneDrag ? " drag" : ""}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setCloneDrag(true);
                  }}
                  onDragLeave={() => setCloneDrag(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setCloneDrag(false);
                    const fl = e.dataTransfer.files;
                    if (fl && fl.length > 0 && !cloneBusy) {
                      const list = Array.from(fl).map((f) => ({ blob: f, filename: f.name }));
                      void handleCloneClips(list);
                    }
                  }}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg,.webm,.json"
                    style={{ display: "none" }}
                    onChange={(e) => {
                      const fl = e.target.files;
                      const list = fl ? Array.from(fl).map((f) => ({ blob: f, filename: f.name })) : [];
                      e.target.value = "";
                      if (list.length > 0) void handleCloneClips(list);
                    }}
                  />
                  <div className="st-clone-row">
                    <button
                      type="button"
                      className="st-clone-btn primary"
                      disabled={cloneBusy || recording}
                      onClick={() => fileInputRef.current?.click()}
                    >
                      {t.uploadAudio}
                    </button>
                    <button
                      type="button"
                      className={`st-clone-btn${recording ? " rec" : ""}`}
                      disabled={cloneBusy}
                      onClick={() => void toggleMicRecord()}
                    >
                      {recording ? t.micStop(recSec.toFixed(1)) : t.micStart}
                    </button>
                    <select
                      className="st-select st-clone-sel"
                      aria-label="Speaker sex hint"
                      value={cloneSex}
                      disabled={cloneBusy}
                      onChange={(e) => setCloneSex(e.target.value as "auto" | "female" | "male")}
                    >
                      <option value="auto">{t.sexAuto}</option>
                      <option value="female">{t.sexFemale}</option>
                      <option value="male">{t.sexMale}</option>
                    </select>
                    {activeCustomPreset && (
                      <>
                        <button type="button" className="st-clone-btn" onClick={exportActiveCustom} title="Download .voice.json">
                          {t.exportJson}
                        </button>
                        <button type="button" className="st-clone-btn danger" onClick={deleteActiveCustom} title={t.deleteCustomTitle}>
                          ×
                        </button>
                      </>
                    )}
                  </div>
                  <div className={`st-clone-msg${cloneErr ? " err" : ""}`} aria-live="polite">
                    {cloneErr || cloneStatus || t.cloneHint}
                  </div>
                  {activeCloneDiag && !cloneErr && (
                    <div className="st-clone-diag" aria-live="polite">
                      {activeCloneDiag}
                    </div>
                  )}
                  {(refAudio || activePresetItem) && !cloneErr && (
                    <div className="st-clone-ab-row">
                      {refAudio && (
                        <button
                          type="button"
                          className={`st-clone-btn${refPlaying ? " rec" : ""}`}
                          onClick={toggleRefPlayback}
                          title={refAudio.name}
                        >
                          {refPlaying ? t.abStopOriginal : t.abOriginal}
                        </button>
                      )}
                      {activePresetItem && (
                        <button
                          type="button"
                          className={`st-clone-btn primary${live.speaking ? " rec" : ""}`}
                          disabled={busy}
                          onClick={toggleSpeak}
                        >
                          {live.speaking ? t.stop : t.abCloned}
                        </button>
                      )}
                    </div>
                  )}
                  {activePresetItem && !cloneErr && (
                    <div className="st-clone-tweaks">
                      <div className="st-clone-tweaks-head">
                        <span>{t.tweakTitle}</span>
                        <button
                          type="button"
                          className="st-clone-tweak-reset"
                          onClick={() => {
                            applyLiveTweaks({ ...DEFAULT_VOICE_TWEAKS });
                            edit({ rate: activePresetItem.rate ?? READING_RATE });
                          }}
                        >
                          {t.tweakReset}
                        </button>
                      </div>
                      <div className="st-clone-tweaks-grid">
                        <label className="st-clone-tweak" onDoubleClick={() => applyLiveTweaks({ ...tweaks, vtl: 0 })}>
                          <span>{t.tweakVtl}</span>
                          <input
                            className="st-slider"
                            type="range"
                            min={-0.15}
                            max={0.15}
                            step={0.005}
                            value={tweaks.vtl}
                            style={{ "--pct": `${((tweaks.vtl + 0.15) / 0.3) * 100}%` } as React.CSSProperties}
                            onChange={(e) => applyLiveTweaks({ ...tweaks, vtl: Number(e.target.value) })}
                          />
                          <span className="st-clone-tweak-val">{tweaks.vtl >= 0 ? "+" : ""}{Math.round(tweaks.vtl * 100)}%</span>
                        </label>
                        <label className="st-clone-tweak" onDoubleClick={() => applyLiveTweaks({ ...tweaks, brightness: 0 })}>
                          <span>{t.tweakBright}</span>
                          <input
                            className="st-slider"
                            type="range"
                            min={-0.25}
                            max={0.25}
                            step={0.01}
                            value={tweaks.brightness}
                            style={{ "--pct": `${((tweaks.brightness + 0.25) / 0.5) * 100}%` } as React.CSSProperties}
                            onChange={(e) => applyLiveTweaks({ ...tweaks, brightness: Number(e.target.value) })}
                          />
                          <span className="st-clone-tweak-val">{tweaks.brightness >= 0 ? "+" : ""}{Math.round(tweaks.brightness * 100)}</span>
                        </label>
                        <label className="st-clone-tweak" onDoubleClick={() => applyLiveTweaks({ ...tweaks, breathiness: 0 })}>
                          <span>{t.tweakBreath}</span>
                          <input
                            className="st-slider"
                            type="range"
                            min={-0.25}
                            max={0.25}
                            step={0.01}
                            value={tweaks.breathiness}
                            style={{ "--pct": `${((tweaks.breathiness + 0.25) / 0.5) * 100}%` } as React.CSSProperties}
                            onChange={(e) => applyLiveTweaks({ ...tweaks, breathiness: Number(e.target.value) })}
                          />
                          <span className="st-clone-tweak-val">{tweaks.breathiness >= 0 ? "+" : ""}{Math.round(tweaks.breathiness * 100)}</span>
                        </label>
                        <label className="st-clone-tweak" onDoubleClick={() => edit({ rate: activePresetItem.rate ?? READING_RATE })}>
                          <span>{t.tweakRate}</span>
                          <input
                            className="st-slider"
                            type="range"
                            min={0.65}
                            max={1.35}
                            step={0.01}
                            value={Math.min(1.35, Math.max(0.65, rate))}
                            style={{ "--pct": `${((Math.min(1.35, Math.max(0.65, rate)) - 0.65) / 0.7) * 100}%` } as React.CSSProperties}
                            onChange={(e) => edit({ rate: Number(e.target.value) })}
                          />
                          <span className="st-clone-tweak-val">{rate.toFixed(2)}×</span>
                        </label>
                      </div>
                    </div>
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
                  className={`st-pill${spokenProfile ? " on" : ""}`}
                  onClick={() => setSpokenProfile(!spokenProfile, body)}
                  title={t.profileTitle}
                >
                  {spokenProfile ? t.profileOn : t.profileOff}
                </button>
                <button className="st-pill" onClick={() => resetTuning(body)}>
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
                      defaultVal={bodyKey === "female" ? 168 : bodyKey === "child" ? 235 : 85}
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
                        <span className="tok-punc">({"{"}</span> <span className="tok-key">body</span>: <span className="tok-str">"{bodyKey}"</span>,{" "}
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
