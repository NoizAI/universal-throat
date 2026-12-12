/**
 * Lightweight Chinese / English UI localization store & string catalog for Universal Throat.
 * Persists preference in localStorage and supports both React hooks (`useUiLang`)
 * and zero-overhead reads from the 60fps canvas animation loop (`getUiLang`).
 */
import { useSyncExternalStore } from "react";

export type UiLang = "zh" | "en";

const STORAGE_KEY = "chimera:ui-lang:v1";

function detectInitialLang(): UiLang {
  try {
    if (typeof localStorage !== "undefined") {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved === "zh" || saved === "en") return saved;
    }
    if (typeof navigator !== "undefined" && typeof navigator.language === "string") {
      return navigator.language.toLowerCase().startsWith("zh") ? "zh" : "en";
    }
  } catch {
    // headless / restricted storage
  }
  return "zh";
}

let currentLang: UiLang = detectInitialLang();
const listeners = new Set<() => void>();

export function getUiLang(): UiLang {
  return currentLang;
}

export function setUiLang(lang: UiLang): void {
  if (lang !== "zh" && lang !== "en") return;
  if (currentLang === lang) return;
  currentLang = lang;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(STORAGE_KEY, lang);
    }
  } catch {
    // ignore storage quota / private mode errors
  }
  for (const fn of listeners) fn();
}

export function toggleUiLang(): void {
  setUiLang(currentLang === "zh" ? "en" : "zh");
}

export function subscribeUiLang(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function useUiLang(): UiLang {
  return useSyncExternalStore(subscribeUiLang, getUiLang, getUiLang);
}

export interface StudioStrings {
  brandLead: string;
  brandSub: string;
  pitchCap: string;
  body: Record<"male" | "female" | "child", string>;
  live: string;
  ready: string;
  idle: string;
  vol: string;
  langToggleTitle: string;
  stageMeta: string;
  realistic: string;
  vector: string;
  realisticTitle: string;
  throat: string;
  throatTitle: string;
  parts: string;
  partsTitle: string;
  handles: string;
  handlesTitle: string;
  flow: string;
  pressure: string;
  hud: string;
  hudTitle: string;
  stageCredit: string;
  synthTitle: string;
  msPerCycle: string;
  placeholderIpa: string;
  placeholderText: string;
  preparing: string;
  stop: string;
  speak: string;
  voiceDefault: string;
  customClonedGroup: string;
  mandarinVoicesGroup: string;
  builtinClonesGroup: string;
  cloneBtn: string;
  cloningBtn: string;
  cloneBtnTitle: string;
  examplesPlaceholder: string;
  emotionLabel: string;
  emotions: Record<"neutral" | "happy" | "angry" | "sad" | "surprise", string>;
  rate: string;
  uploadAudio: string;
  micStart: string;
  micStop: (sec: string) => string;
  modeFast: string;
  modeRefine: string;
  sexAuto: string;
  sexFemale: string;
  sexMale: string;
  exportJson: string;
  deleteCustomTitle: string;
  cloneHint: string;
  readyHint: string;
  physicsTitle: string;
  nasalOn: string;
  nasalOff: string;
  nasalTitle: string;
  profileOn: string;
  profileOff: string;
  profileTitle: string;
  reset: string;
  groupGlottis: string;
  groupTract: string;
  groupProsody: string;
  vars: {
    chink: [string, string];
    oq: [string, string];
    pToF0: [string, string];
    sheen: [string, string];
    zeta: [string, string];
    lipRad: [string, string];
    wallDamp: [string, string];
    turb: [string, string];
    f0: [string, string];
    accent: [string, string];
    endTaper: [string, string];
    endRough: [string, string];
  };
  doubleClickReset: string;
  codeTitle: string;
  tabScore: string;
  tabAirway: string;
  tabIpa: string;
  codeSubtitle: string;
  copy: string;
  copied: string;
  areaTube: string;
  vocalFolds: string;
  // Clone status / errors / A-B & live tweaks
  importedProfile: (label: string) => string;
  invalidProfileJson: string;
  cloningFile: (filename: string, refine: boolean, count?: number) => string;
  clonedSummary: (label: string, dur: string, elapsed: string, count?: number) => string;
  cloneFailed: string;
  micUnsupported: string;
  micRecording: string;
  micDenied: string;
  removedCustom: string;
  abOriginal: string;
  abStopOriginal: string;
  abCloned: string;
  tweakTitle: string;
  tweakReset: string;
  tweakVtl: string;
  tweakBright: string;
  tweakBreath: string;
  tweakRate: string;
  // TopBar (Wall / Plugin)
  tagline: string;
  modes: Record<"speak" | "play" | "sing" | "beatbox" | "bestiary", string>;
  volumeFull: string;
  engineLoad: string;
  pluginLink: string;
  viewToggles: {
    realistic: string;
    throat: string;
    parts: string;
    pressure: string;
    airflow: string;
    labels: string;
    measurements: string;
    grid: string;
  };
  // 3D HUD
  hudMuscle: string;
  hudEmg: string;
  hudNerves: string;
  hudLive: string;
  hudPhone: string;
  hudF0: string;
  hudFormants: string;
  hudLungs: string;
  hudJaw: string;
  hudVelum: string;
  hudOpen: string;
  hudShut: string;
}

const STRINGS: Record<UiLang, StudioStrings> = {
  zh: {
    brandLead: "声道物理引擎",
    brandSub: "第一性原理仿生声道合成",
    pitchCap: "基频 F0",
    body: { male: "男声", female: "女声", child: "童声" },
    live: "发声中",
    ready: "就绪",
    idle: "待机",
    vol: "音量",
    langToggleTitle: "切换界面语言（中文 / English）",
    stageMeta: "动态解剖 · CT 实模 + 透明声道",
    realistic: "写实",
    vector: "线框",
    realisticTitle: "切换 BodyParts3D CT 写实解剖视图或经典线框视图",
    throat: "喉道",
    throatTitle: "透明喉道、咽腔、腭部、牙齿与嘴唇外壳",
    parts: "部位标注",
    partsTitle: "在 3D 模型上高亮并标注 13 个物理声道解剖部位",
    handles: "手柄",
    handlesTitle: "显示可拖拽的 3D 构音器官控制手柄",
    flow: "气流",
    pressure: "声压",
    hud: "遥测",
    hudTitle: "显示肌肉负荷、颅神经与声学遥测面板",
    stageCredit: "拖动手柄 · 旋转视角 · BodyParts3D CC BY-SA",
    synthTitle: "语音合成器",
    msPerCycle: "ms / 周期",
    placeholderIpa: "输入国际音标，例如 ˈhɛloʊ",
    placeholderText: "输入要朗读的文本（用 *词* 标注重音，Ctrl+Enter 立即朗读）",
    preparing: "准备中…",
    stop: "■ 停止",
    speak: "▶ 朗读",
    voiceDefault: "音色：默认",
    customClonedGroup: "自定义克隆音色",
    mandarinVoicesGroup: "中文精选音色",
    builtinClonesGroup: "内置克隆音色",
    cloneBtn: "+ 克隆音色",
    cloningBtn: "克隆中…",
    cloneBtnTitle: "从参考音频文件或麦克风录音反演纯物理声道音色",
    examplesPlaceholder: "示例句子…",
    emotionLabel: "情绪",
    emotions: {
      neutral: "情绪：自然",
      happy: "情绪：开心",
      angry: "情绪：愤怒",
      sad: "情绪：悲伤",
      surprise: "情绪：惊讶",
    },
    rate: "语速",
    uploadAudio: "上传音频",
    micStart: "● 录音",
    micStop: (sec) => `■ 停止 (${sec}s)`,
    modeFast: "快速 (~2s)",
    modeRefine: "精修 (~20s)",
    sexAuto: "性别：自动",
    sexFemale: "女声",
    sexMale: "男声",
    exportJson: "↓ 导出 JSON",
    deleteCustomTitle: "删除当前自定义音色",
    cloneHint: "上传 / 拖入 1–6 条干声音频（共 3–30 秒，多条联合入库更稳）或 .voice.json — 100% 纯物理参数反演。",
    readyHint: "就绪 — 点击朗读或按 Ctrl+Enter",
    physicsTitle: "声道物理 · 参数调节",
    nasalOn: "鼻腔 开",
    nasalOff: "鼻腔 关",
    nasalTitle: "开启或关闭腭咽鼻腔耦合",
    profileOn: "物理精修",
    profileOff: "基础声道",
    profileTitle: "切换完整物理口语声学模型与基础声道模式",
    reset: "重置",
    groupGlottis: "01 · 声门与声源",
    groupTract: "02 · 声道、管壁与湍流",
    groupProsody: "03 · 韵律与短语动态",
    vars: {
      chink: ["声门缝隙", "声门后隙比例（0.00 为完全闭合）"],
      oq: ["开商偏移", "Holmberg 模态开商偏移（男声 -0.10 / 女声 -0.08）"],
      pToF0: ["肺压→基频", "Titze 被动声门下压对基频的耦合系数 (st/cmH₂O)"],
      sheen: ["高频光泽", "闭合相 1.5–4.5 kHz 声门高频光泽增益"],
      zeta: ["构音阻尼 ζ", "构音器官二阶阻尼比 ζ"],
      lipRad: ["唇部辐射", "Flanagan 唇口辐射孔径比例"],
      wallDamp: ["管壁阻尼", "咽壁与颊壁软组织阻尼比例"],
      turb: ["湍流增益", "擦音与声门喷流湍流噪声增益"],
      f0: ["基准基频", "朗读基准音高 (Hz)"],
      accent: ["重音幅度", "重读音节音高起伏比例"],
      endTaper: ["句尾气声", "短语末尾声门渐开气声面积 (mm²)"],
      endRough: ["句尾粗糙度", "短语末尾气声/嘎裂粗糙度比例"],
    },
    doubleClickReset: "双击重置",
    codeTitle: "声道物理引擎 · 实时监测",
    tabScore: "语调谱",
    tabAirway: "声管与声带",
    tabIpa: "音标键盘",
    codeSubtitle: "throat.ts · 实时编译声道物理参数",
    copy: "复制",
    copied: "已复制",
    areaTube: "声道面积管",
    vocalFolds: "声带频闪 (100×)",
    importedProfile: (label) => `已导入物理音色配置：${label}`,
    invalidProfileJson: "无效的 .voice.json 配置文件",
    cloningFile: (filename, _refine, count = 1) =>
      `正在纯物理反演 ${count > 1 ? `${count} 条音频 (${filename} 等)` : filename}（114D 在线闭环 ~40s）…`,
    clonedSummary: (label, dur, elapsed, count = 1) =>
      `已克隆 ${label} · ${count > 1 ? `${count} 条共 ` : ""}${dur}s 音频，耗时 ${elapsed}s`,
    cloneFailed: "音色克隆失败",
    micUnsupported: "当前浏览器不支持麦克风录音，请改用上传音频文件。",
    micRecording: "正在录音… 请朗读 5–15 秒后点击停止",
    micDenied: "麦克风权限被拒绝",
    removedCustom: "已删除自定义音色",
    abOriginal: "▶ 原声 (A)",
    abStopOriginal: "■ 停原声",
    abCloned: "▶ 克隆朗读 (B)",
    tweakTitle: "实时物理微调",
    tweakReset: "归零",
    tweakVtl: "声道长度",
    tweakBright: "音色明暗",
    tweakBreath: "气声厚薄",
    tweakRate: "语速",
    tagline: "第一性原理声道物理引擎",
    modes: { speak: "朗读", play: "演奏", sing: "歌唱", beatbox: "口技", bestiary: "生物声道" },
    volumeFull: "音量",
    engineLoad: "引擎负载",
    pluginLink: "插件",
    viewToggles: {
      realistic: "写实",
      throat: "喉道",
      parts: "部位标注",
      pressure: "声压",
      airflow: "气流",
      labels: "标注",
      measurements: "测量",
      grid: "网格",
    },
    hudMuscle: "肌肉负荷",
    hudEmg: "实时肌电",
    hudNerves: "颅神经",
    hudLive: "发声中",
    hudPhone: "音素",
    hudF0: "基频",
    hudFormants: "共振峰",
    hudLungs: "肺压",
    hudJaw: "下颌",
    hudVelum: "软腭",
    hudOpen: "开",
    hudShut: "闭",
  },
  en: {
    brandLead: "VOCAL PHYSICS ENGINE",
    brandSub: "first-principles FDTD airway",
    pitchCap: "PITCH F0",
    body: { male: "male", female: "female", child: "child" },
    live: "LIVE",
    ready: "READY",
    idle: "IDLE",
    vol: "Vol",
    langToggleTitle: "Switch interface language (中文 / English)",
    stageMeta: "ANATOMY IN MOTION · CT MESH + TRANSLUCENT TRACT",
    realistic: "Realistic",
    vector: "Vector",
    realisticTitle: "Toggle Realistic BodyParts3D CT style vs classic Vector wireframe",
    throat: "Throat",
    throatTitle: "Translucent throat, pharynx, palate, teeth & lips",
    parts: "Parts",
    partsTitle: "Annotate 13 physical vocal-tract anatomical parts on the 3D model",
    handles: "Handles",
    handlesTitle: "Interactive draggable organ handles",
    flow: "Flow",
    pressure: "Pressure",
    hud: "HUD",
    hudTitle: "Muscle load, cranial nerves & telemetry HUD",
    stageCredit: "Drag handles · Orbit space · BodyParts3D CC BY-SA",
    synthTitle: "Speech Synthesizer",
    msPerCycle: "ms / cycle",
    placeholderIpa: "Type IPA, e.g. ˈhɛloʊ",
    placeholderText: "Type text to speak (use *word* for focus, Ctrl+Enter to speak)",
    preparing: "Preparing…",
    stop: "■ Stop",
    speak: "▶ Speak",
    voiceDefault: "Voice: Default",
    customClonedGroup: "Custom Cloned",
    mandarinVoicesGroup: "Mandarin Voices",
    builtinClonesGroup: "Built-in Clones",
    cloneBtn: "+ Clone",
    cloningBtn: "Cloning…",
    cloneBtnTitle: "Clone a speaker timbre from a reference audio file or microphone",
    examplesPlaceholder: "Examples…",
    emotionLabel: "Emotion",
    emotions: {
      neutral: "Emotion: Neutral",
      happy: "Emotion: Happy",
      angry: "Emotion: Angry",
      sad: "Emotion: Sad",
      surprise: "Emotion: Surprise",
    },
    rate: "Rate",
    uploadAudio: "Upload Audio",
    micStart: "● Mic",
    micStop: (sec) => `■ Stop (${sec}s)`,
    modeFast: "Fast (~2s)",
    modeRefine: "Refine (~20s)",
    sexAuto: "Sex: Auto",
    sexFemale: "Female",
    sexMale: "Male",
    exportJson: "↓ JSON",
    deleteCustomTitle: "Remove custom voice",
    cloneHint: "Upload / drop 1–6 speech clips (3–30 s total; multi-clip pooling boosts similarity) or .voice.json — 100% pure-physical inversion.",
    readyHint: "Ready — press Speak or Ctrl+Enter",
    physicsTitle: "Airway Physics · Variables",
    nasalOn: "Nasal ON",
    nasalOff: "Nasal OFF",
    nasalTitle: "Open or close velopharyngeal nasal-cavity coupling",
    profileOn: "Spoken EN",
    profileOff: "Base Tract",
    profileTitle: "Toggle full spoken physical acoustics vs base vocal tract",
    reset: "Reset",
    groupGlottis: "01 · Glottis & Source",
    groupTract: "02 · Tract, Walls & Turbulence",
    groupProsody: "03 · Prosody & Phrase Dynamics",
    vars: {
      chink: ["Chink", "Posterior glottal chink scale (0.00 sealed)"],
      oq: ["OQ offset", "Holmberg modal open-quotient offset (-0.10 male / -0.08 female)"],
      pToF0: ["P→F0", "Titze passive subglottal-pressure → F0 coupling (st/cmH₂O)"],
      sheen: ["Sheen", "Closed-phase 1.5–4.5 kHz glottal sheen multiplier"],
      zeta: ["Damping ζ", "Articulator damping ratio ζ"],
      lipRad: ["Lip rad", "Flanagan lip radiation aperture scale"],
      wallDamp: ["Wall damp", "Pharyngeal & cheek soft-tissue wall resistance scale"],
      turb: ["Turbulence", "Frication & glottal jet turbulence gain scale"],
      f0: ["Pitch F0", "Speaking register baseline pitch (Hz)"],
      accent: ["Accent", "Stressed-syllable pitch excursion"],
      endTaper: ["End taper", "Phrase-final breathy taper glottal abduction (mm²)"],
      endRough: ["End rough", "Phrase-final roughness ramp over last quarter (%)"],
    },
    doubleClickReset: "double-click to reset",
    codeTitle: "Vocal Physics · Live Monitor",
    tabScore: "Score",
    tabAirway: "Tube & Folds",
    tabIpa: "IPA Pad",
    codeSubtitle: "throat.ts · live compiled vocal physics spec",
    copy: "Copy",
    copied: "Copied",
    areaTube: "Area Tube",
    vocalFolds: "Vocal Folds (100×)",
    importedProfile: (label) => `Imported physical profile: ${label}`,
    invalidProfileJson: "Invalid .voice.json file",
    cloningFile: (filename, _refine, count = 1) =>
      `Inverting ${count > 1 ? `${count} clips (${filename}…)` : filename} (114D pure-physical, ~40s)…`,
    clonedSummary: (label, dur, elapsed, count = 1) =>
      `Cloned ${label} · ${count > 1 ? `${count} clips, ` : ""}${dur}s audio in ${elapsed}s`,
    cloneFailed: "Voice cloning failed",
    micUnsupported: "Microphone recording is not supported in this browser; upload an audio file instead.",
    micRecording: "Recording… speak 5–15 s then press Stop",
    micDenied: "Microphone permission denied",
    removedCustom: "Removed custom voice",
    abOriginal: "▶ Original (A)",
    abStopOriginal: "■ Stop Ref",
    abCloned: "▶ Cloned (B)",
    tweakTitle: "Live Timbre Tweak",
    tweakReset: "Reset",
    tweakVtl: "Tract VTL",
    tweakBright: "Bright",
    tweakBreath: "Breathy",
    tweakRate: "Rate",
    tagline: "First-principles vocal physics engine",
    modes: { speak: "Speak", play: "Play", sing: "Sing", beatbox: "Beatbox", bestiary: "Bestiary" },
    volumeFull: "Volume",
    engineLoad: "Engine load",
    pluginLink: "Plugin",
    viewToggles: {
      realistic: "Realistic",
      throat: "Throat",
      parts: "Parts",
      pressure: "Sound pressure",
      airflow: "Airflow",
      labels: "Labels",
      measurements: "Measurements",
      grid: "Grid",
    },
    hudMuscle: "MUSCLE LOAD",
    hudEmg: "LIVE EMG",
    hudNerves: "NERVES",
    hudLive: "LIVE",
    hudPhone: "PHONE",
    hudF0: "F0",
    hudFormants: "F1/F2",
    hudLungs: "LUNGS",
    hudJaw: "JAW",
    hudVelum: "VELUM",
    hudOpen: "OPEN",
    hudShut: "SHUT",
  },
};

export function uiText(lang: UiLang = currentLang): StudioStrings {
  return STRINGS[lang];
}
