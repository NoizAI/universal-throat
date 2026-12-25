/**
 * Lightweight Chinese / English / Japanese UI localization store & string catalog for Universal Throat.
 * Auto-detects the browser/system language on first visit, persists manual overrides in localStorage,
 * and supports both React hooks (`useUiLang`) and zero-overhead reads from the 60fps canvas loop (`getUiLang`).
 */
import { useSyncExternalStore } from "react";

export type UiLang = "zh" | "en" | "ja";

const STORAGE_KEY = "chimera:ui-lang:v1";

function matchSupportedLang(tag: string | null | undefined): UiLang | null {
  if (typeof tag !== "string") return null;
  const norm = tag.trim().toLowerCase();
  if (!norm) return null;
  if (norm === "ja" || norm.startsWith("ja-") || norm.startsWith("ja_")) return "ja";
  if (norm === "zh" || norm.startsWith("zh-") || norm.startsWith("zh_")) return "zh";
  if (norm === "en" || norm.startsWith("en-") || norm.startsWith("en_")) return "en";
  return null;
}

/** Resolve the best supported UI language from browser/system locale tags. */
export function resolveBrowserLang(
  languages?: readonly string[] | null,
  fallbackLanguage?: string | null,
  systemLocale?: string | null,
): UiLang {
  if (languages && languages.length > 0) {
    for (const tag of languages) {
      const m = matchSupportedLang(tag);
      if (m) return m;
    }
  }
  const fromFallback = matchSupportedLang(fallbackLanguage);
  if (fromFallback) return fromFallback;
  const fromSystem = matchSupportedLang(systemLocale);
  if (fromSystem) return fromSystem;
  return "en";
}

function syncDocumentLang(lang: UiLang): void {
  try {
    if (typeof document !== "undefined" && document.documentElement) {
      document.documentElement.lang = lang === "zh" ? "zh-CN" : lang;
    }
  } catch {
    // non-DOM environment
  }
}

export function detectInitialLang(): UiLang {
  try {
    if (typeof localStorage !== "undefined") {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved === "zh" || saved === "en" || saved === "ja") return saved;
    }
    const navLangs = typeof navigator !== "undefined" && Array.isArray(navigator.languages) ? navigator.languages : null;
    const navLang = typeof navigator !== "undefined" && typeof navigator.language === "string" ? navigator.language : null;
    let sysLocale: string | null = null;
    try {
      sysLocale = Intl.DateTimeFormat().resolvedOptions().locale ?? null;
    } catch {
      sysLocale = null;
    }
    return resolveBrowserLang(navLangs, navLang, sysLocale);
  } catch {
    // headless / restricted storage
  }
  return "en";
}

let currentLang: UiLang = detectInitialLang();
syncDocumentLang(currentLang);
const listeners = new Set<() => void>();

export function getUiLang(): UiLang {
  return currentLang;
}

export function setUiLang(lang: UiLang): void {
  if (lang !== "zh" && lang !== "en" && lang !== "ja") return;
  if (currentLang === lang) return;
  currentLang = lang;
  syncDocumentLang(lang);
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
  setUiLang(currentLang === "zh" ? "en" : currentLang === "en" ? "ja" : "zh");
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
  mandarinVoicesGroup: string;
  japaneseVoicesGroup: string;
  builtinClonesGroup: string;
  customClonesGroup: string;
  cloneBtn: string;
  cloneTitle: string;
  cloneUploadLabel: string;
  cloneNoFile: string;
  cloneNamePlaceholder: string;
  cloneModeFast: string;
  cloneModeRefine: string;
  cloneStart: string;
  cloneBusy: string;
  cloneDelete: string;
  cloneRefiningHint: string;
  examplesPlaceholder: string;
  emotionLabel: string;
  emotionIntensity: string;
  emotions: Record<"neutral" | "happy" | "angry" | "sad" | "surprise", string>;
  rate: string;
  readyHint: string;
  physicsTitle: string;
  nasalOn: string;
  nasalOff: string;
  nasalTitle: string;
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
  audioStartError: (msg: string) => string;
  audioOverloaded: string;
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
  // Redesigned SpeakStudio UI
  viewBtn: string;
  viewSectionStyle: string;
  viewSectionPhysics: string;
  viewSectionOverlays: string;
  labBtn: string;
  labTitle: string;
  labTabPhysics: string;
  labTabMonitor: string;
  labClose: string;
  voicesTitle: string;
  bodyLabel: string;
  ageLabel: string;
  ageUnit: (age: number) => string;
  ageYoung: string;
  ageAdult: string;
  moreVoices: string;
  hideMoreVoices: string;
  cloneDropHint: string;
  cloneClose: string;
  stageHint: string;
  ipaInputToggle: string;
  transcriptionLabel: string;
  voiceGender: Record<"male" | "female" | "child", string>;
  emotionShort: Record<"neutral" | "happy" | "angry" | "sad" | "surprise", string>;
  christmasBtn: string;
  christmasToggleTitle: string;
  christmasExample: string;
  firstDownloadTitle: string;
  firstDownloadHint: string;
  firstDownloadInit: string;
  downloadingShort: string;
  modelQualityLabel: string;
  modelQ8Label: string;
  modelQ8Title: string;
  modelF16Label: string;
  modelF16Title: string;
  backToHuman: string;
  creatureBreathe: string;
  creatureBreatheTitle: string;
  creatureSpeciesTitle: string;
  creatureControlsTitle: string;
  recStart: string;
  recStop: string;
  recStarting: string;
  recSaving: string;
  recStartTitle: string;
  recStopTitle: string;
  recPreview: string;
  recHidePreview: string;
  recSave: string;
  recShare: string;
  recDismiss: string;
  recError: (msg: string) => string;
  recNoAudio: string;
  recNoCanvas: string;
  recRebuiltNotice: string;
  // Guided onboarding, in-place FDTD Beatbox & 5s Mic Voice Cloning
  modeSpeakShort: string;
  modeBeatboxShort: string;
  modeSpeciesShort: string;
  quickTryLabel: string;
  quickTryMicClone: string;
  quickTryAgeMorph: string;
  quickTryXray: string;
  quickTryBeatbox: string;
  cloneMicBtn: string;
  cloneMicRecording: (secLeft: number) => string;
  cloneMicStopNow: string;
  cloneMicPrompt: string;
  cloneMicUnsupported: string;
  cloneDownloadJson: string;
  beatboxTitle: string;
  beatboxBlurb: string;
  beatboxPlay: string;
  beatboxStop: string;
  beatboxMicFx: string;
  beatboxMicFxTitle: string;
  beatboxPresetsTitle: string;
  beatboxPadsTitle: string;
  beatboxPadsHint: string;
  beatboxSeqTitle: string;
  beatboxTempo: string;
  beatboxSwing: string;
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
    langToggleTitle: "切换界面语言（中文 / English / 日本語）",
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
    mandarinVoicesGroup: "中文精选音色",
    japaneseVoicesGroup: "日文精选音色",
    builtinClonesGroup: "英文音色",
    customClonesGroup: "已克隆音色 (CHCV8)",
    cloneBtn: "克隆音色",
    cloneTitle: "CHCV8 音色克隆（3–15 秒人声）",
    cloneUploadLabel: "选择音频 (1–6 段)",
    cloneNoFile: "未选择音频",
    cloneNamePlaceholder: "音色名称（可选）",
    cloneModeFast: "极速零样本 (~1.5s)",
    cloneModeRefine: "精修 TTA (~21s 后台)",
    cloneStart: "开始克隆",
    cloneBusy: "克隆中…",
    cloneDelete: "删除当前克隆",
    cloneRefiningHint: "后台 Dual-SV TTA 精修中，当前已可先用零样本试听…",
    examplesPlaceholder: "示例句子…",
    emotionLabel: "情绪",
    emotionIntensity: "强度",
    emotions: {
      neutral: "情绪：自然",
      happy: "情绪：开心",
      angry: "情绪：愤怒",
      sad: "情绪：悲伤",
      surprise: "情绪：惊讶",
    },
    rate: "语速",
    readyHint: "就绪 — 点击朗读或按 Ctrl+Enter",
    physicsTitle: "声道物理 · 参数调节",
    nasalOn: "鼻腔 开",
    nasalOff: "鼻腔 关",
    nasalTitle: "开启或关闭腭咽鼻腔耦合",
    reset: "重置",
    groupGlottis: "01 · 声门与声源",
    groupTract: "02 · 声道、管壁与湍流",
    groupProsody: "03 · 韵律与短语动态",
    vars: {
      chink: ["声门缝隙", "声门后隙比例（0.00 为完全闭合）"],
      oq: ["开商偏移", "Holmberg 模态开商偏移（男声 -0.10 / 女声 -0.12）"],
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
    audioStartError: (msg) => `音频引擎未能启动：${msg}`,
    audioOverloaded: "当前设备实时负载过高，声音可能卡顿或中断。",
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
    viewBtn: "视图",
    viewSectionStyle: "渲染风格",
    viewSectionPhysics: "声道物理可视化",
    viewSectionOverlays: "解剖与工程叠加",
    labBtn: "高级调节",
    labTitle: "实验室 · 高级调节",
    labTabPhysics: "声道物理",
    labTabMonitor: "诊断与音标",
    labClose: "关闭",
    voicesTitle: "音色",
    bodyLabel: "体型",
    ageLabel: "声道年龄",
    ageUnit: (age) => `${age} 岁`,
    ageYoung: "童声",
    ageAdult: "成年",
    moreVoices: "更多其他语言音色",
    hideMoreVoices: "收起其他语言",
    cloneDropHint: "拖入或点击选择 3–15 秒清晰人声（支持 1–6 段）",
    cloneClose: "取消",
    stageHint: "拖动旋转视角 · 滚轮缩放 · 双击重置",
    ipaInputToggle: "IPA 音标",
    transcriptionLabel: "实时音标",
    voiceGender: { male: "男声", female: "女声", child: "童声" },
    emotionShort: {
      neutral: "自然",
      happy: "开心",
      angry: "愤怒",
      sad: "悲伤",
      surprise: "惊讶",
    },
    christmasBtn: "圣诞",
    christmasToggleTitle: "切换圣诞主题装饰",
    christmasExample: "圣诞快乐！愿冬日温暖常伴左右。",
    firstDownloadTitle: "首次加载离线韵律模型",
    firstDownloadHint: "用于控制物理声道的韵律模型，仅首次下载，完成后本地缓存下次秒开",
    firstDownloadInit: "正在解压并初始化韵律控制模型…",
    downloadingShort: "加载韵律中",
    modelQualityLabel: "韵律模型",
    modelQ8Label: "INT8 轻量 (44MB)",
    modelQ8Title: "默认 INT8 量化韵律控制模型（44.5 MB）：驱动物理声道，下载更快、近乎无损",
    modelF16Label: "FP16 满血 (80MB)",
    modelF16Title: "满血 FP16 韵律控制模型（80 MB）：最高精度驱动物理声道，首次需额外下载",
    backToHuman: "返回人声声道",
    creatureBreathe: "持续发声",
    creatureBreatheTitle: "保持气流持续发声，拖动下方物理参数实时塑形",
    creatureSpeciesTitle: "生物声道 (8 物种)",
    creatureControlsTitle: "物理参数",
    recStart: "录制",
    recStop: "停止",
    recStarting: "启动中…",
    recSaving: "生成中…",
    recStartTitle: "录制左侧声道画面与合成语音（MP4/WebM）",
    recStopTitle: "停止录制并保存视频",
    recPreview: "预览",
    recHidePreview: "收起",
    recSave: "保存视频",
    recShare: "分享",
    recDismiss: "关闭录制结果",
    recError: (msg) => `录制失败：${msg}`,
    recNoAudio: "音频引擎未就绪，无法采集声音",
    recNoCanvas: "未找到可录制的舞台画布",
    recRebuiltNotice: "音频采样率已自动调整，当前录制已保存。",
    modeSpeakShort: "说话",
    modeBeatboxShort: "口技",
    modeSpeciesShort: "8 种生灵",
    quickTryLabel: "10 秒上手玩法",
    quickTryMicClone: "5 秒克隆我的声音",
    quickTryAgeMorph: "6↔30 岁声道变声",
    quickTryXray: "透视 13 层器官",
    quickTryBeatbox: "听纯物理口技",
    cloneMicBtn: "麦克风录 5 秒（自动克隆）",
    cloneMicRecording: (secLeft) => `录音中 · 剩余 ${secLeft}s（点击提前结束）`,
    cloneMicStopNow: "停止并开始克隆",
    cloneMicPrompt: "自然朗读即可，例如：“The bright, clear river runs over there.”",
    cloneMicUnsupported: "当前浏览器不支持麦克风录制，请改为上传音频文件。",
    cloneDownloadJson: "下载 700B .voice.json 声道配方",
    beatboxTitle: "纯物理 FDTD 口技",
    beatboxBlurb: "无采样鼓机——底鼓、军鼓、内吸擦音与唇贝斯全部由实时 FDTD 声道闭塞与气流爆破算出。",
    beatboxPlay: "▶ 播放节奏",
    beatboxStop: "■ 停止节奏",
    beatboxMicFx: "贴麦增强",
    beatboxMicFxTitle: "模拟嘴唇贴近动圈麦克风时的近讲低频与动态压缩",
    beatboxPresetsTitle: "一键节奏预设",
    beatboxPadsTitle: "实时敲击垫",
    beatboxPadsHint: "点击或按数字键 1–0 即时发声",
    beatboxSeqTitle: "步进音序器",
    beatboxTempo: "速度",
    beatboxSwing: "摇摆",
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
    langToggleTitle: "Switch interface language (中文 / English / 日本語)",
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
    mandarinVoicesGroup: "Mandarin Voices",
    japaneseVoicesGroup: "Japanese Voices",
    builtinClonesGroup: "English Voices",
    customClonesGroup: "Cloned Voices (CHCV8)",
    cloneBtn: "Clone Voice",
    cloneTitle: "CHCV8 Voice Cloning (3–15s reference)",
    cloneUploadLabel: "Choose Audio (1–6 clips)",
    cloneNoFile: "No audio selected",
    cloneNamePlaceholder: "Voice name (optional)",
    cloneModeFast: "Fast Zero-Shot (~1.5s)",
    cloneModeRefine: "Refine TTA (~21s async)",
    cloneStart: "Clone",
    cloneBusy: "Cloning…",
    cloneDelete: "Delete Clone",
    cloneRefiningHint: "Refining Dual-SV TTA in background; playable in zero-shot now…",
    examplesPlaceholder: "Examples…",
    emotionLabel: "Emotion",
    emotionIntensity: "Intensity",
    emotions: {
      neutral: "Emotion: Neutral",
      happy: "Emotion: Happy",
      angry: "Emotion: Angry",
      sad: "Emotion: Sad",
      surprise: "Emotion: Surprise",
    },
    rate: "Rate",
    readyHint: "Ready — press Speak or Ctrl+Enter",
    physicsTitle: "Airway Physics · Variables",
    nasalOn: "Nasal ON",
    nasalOff: "Nasal OFF",
    nasalTitle: "Open or close velopharyngeal nasal-cavity coupling",
    reset: "Reset",
    groupGlottis: "01 · Glottis & Source",
    groupTract: "02 · Tract, Walls & Turbulence",
    groupProsody: "03 · Prosody & Phrase Dynamics",
    vars: {
      chink: ["Chink", "Posterior glottal chink scale (0.00 sealed)"],
      oq: ["OQ offset", "Holmberg modal open-quotient offset (-0.10 male / -0.12 female)"],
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
    audioStartError: (msg) => `Audio could not start: ${msg}`,
    audioOverloaded: "This device can't keep up in real time — audio may break up.",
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
    viewBtn: "View",
    viewSectionStyle: "Rendering",
    viewSectionPhysics: "Airway Visuals",
    viewSectionOverlays: "Overlays & Tools",
    labBtn: "Advanced",
    labTitle: "Lab · Advanced Controls",
    labTabPhysics: "Airway Physics",
    labTabMonitor: "Diagnostics & IPA",
    labClose: "Close",
    voicesTitle: "Voices",
    bodyLabel: "Body",
    ageLabel: "Vocal Age",
    ageUnit: (age) => `${age} yrs`,
    ageYoung: "Child",
    ageAdult: "Adult",
    moreVoices: "More language voices",
    hideMoreVoices: "Hide other languages",
    cloneDropHint: "Drop or choose 3–15 s clean speech audio (1–6 clips)",
    cloneClose: "Cancel",
    stageHint: "Drag to orbit · Scroll to zoom · Double-click to reset",
    ipaInputToggle: "IPA",
    transcriptionLabel: "Transcription",
    voiceGender: { male: "Male", female: "Female", child: "Child" },
    emotionShort: {
      neutral: "Neutral",
      happy: "Happy",
      angry: "Angry",
      sad: "Sad",
      surprise: "Surprise",
    },
    christmasBtn: "Holiday",
    christmasToggleTitle: "Toggle Christmas holiday theme",
    christmasExample: "Merry Christmas! Wishing you warmth and joy!",
    firstDownloadTitle: "First-time offline prosody model download",
    firstDownloadHint: "Prosody control model that drives the physical vocal tract · cached locally after first download",
    firstDownloadInit: "Unpacking & initializing prosody control model…",
    downloadingShort: "Loading prosody",
    modelQualityLabel: "Prosody Model",
    modelQ8Label: "INT8 Lite (44MB)",
    modelQ8Title: "Default INT8 prosody control model (44.5 MB): drives the physical tract, faster download",
    modelF16Label: "FP16 Full (80MB)",
    modelF16Title: "Full-precision FP16 prosody control model (80 MB): maximum fidelity (extra one-time download)",
    backToHuman: "Back to human voice",
    creatureBreathe: "Breathe",
    creatureBreatheTitle: "Keep breath on and shape the sound live with sliders",
    creatureSpeciesTitle: "Species (8 Physical Models)",
    creatureControlsTitle: "Physical Controls",
    recStart: "Record",
    recStop: "Stop",
    recStarting: "Starting…",
    recSaving: "Saving…",
    recStartTitle: "Record stage video & synthesized audio (MP4/WebM)",
    recStopTitle: "Stop recording and save video",
    recPreview: "Preview",
    recHidePreview: "Hide",
    recSave: "Save",
    recShare: "Share",
    recDismiss: "Dismiss recording",
    recError: (msg) => `Recording failed: ${msg}`,
    recNoAudio: "Audio engine is not ready for capture",
    recNoCanvas: "Stage canvas not found",
    recRebuiltNotice: "Audio rate changed; recording saved.",
    modeSpeakShort: "Speak",
    modeBeatboxShort: "Beatbox",
    modeSpeciesShort: "8 Species",
    quickTryLabel: "Try in 1 Click",
    quickTryMicClone: "Clone My Voice (5s)",
    quickTryAgeMorph: "Age 6↔30 Morph",
    quickTryXray: "13-Part X-Ray",
    quickTryBeatbox: "FDTD Beatbox",
    cloneMicBtn: "Record 5s from Mic (Auto-Clone)",
    cloneMicRecording: (secLeft) => `Recording · ${secLeft}s left (click to finish)`,
    cloneMicStopNow: "Stop & Clone",
    cloneMicPrompt: 'Speak naturally, e.g. "The bright, clear river runs over there."',
    cloneMicUnsupported: "Microphone recording is unavailable here — upload an audio clip instead.",
    cloneDownloadJson: "Download ~700B .voice.json anatomy",
    beatboxTitle: "Pure-FDTD Beatbox",
    beatboxBlurb: "Zero drum samples — kicks, snares, inward hits & nasal bass computed live from airway closures and airflow bursts.",
    beatboxPlay: "▶ Play Beat",
    beatboxStop: "■ Stop Beat",
    beatboxMicFx: "Close-Mic FX",
    beatboxMicFxTitle: "Proximity bass & lip-mic compression effect",
    beatboxPresetsTitle: "Instant Grooves",
    beatboxPadsTitle: "Live Articulation Pads",
    beatboxPadsHint: "Tap or press keys 1–0",
    beatboxSeqTitle: "Step Sequencer",
    beatboxTempo: "Tempo",
    beatboxSwing: "Swing",
  },
  ja: {
    brandLead: "声道物理エンジン",
    brandSub: "第一原理 FDTD 声道合成",
    pitchCap: "基本周波数 F0",
    body: { male: "男性", female: "女性", child: "子ども" },
    live: "発声中",
    ready: "待機完了",
    idle: "待機",
    vol: "音量",
    langToggleTitle: "表示言語を切替（中文 / English / 日本語）",
    stageMeta: "動的解剖モデル · CT メッシュ + 透過声道",
    realistic: "リアル",
    vector: "線画",
    realisticTitle: "BodyParts3D CT リアル解剖表示とクラシック線画表示を切替",
    throat: "声道",
    throatTitle: "咽頭・口蓋・歯列・唇の透過声道シェルを表示",
    parts: "部位ラベル",
    partsTitle: "3D モデル上で 13 の声道物理解剖部位をハイライト表示",
    handles: "操作点",
    handlesTitle: "ドラッグ可能な 3D 調音器官コントロールハンドルを表示",
    flow: "気流",
    pressure: "音圧",
    hud: "計測 HUD",
    hudTitle: "筋負荷・脳神経・音響テレメトリ HUD を表示",
    stageCredit: "ハンドル操作 · 視点回転 · BodyParts3D CC BY-SA",
    synthTitle: "音声シンセサイザー",
    msPerCycle: "ms / 周期",
    placeholderIpa: "IPA を入力（例: ˈhɛloʊ）",
    placeholderText: "読み上げるテキストを入力（*語* で強調、Ctrl+Enter で再生）",
    preparing: "準備中…",
    stop: "■ 停止",
    speak: "▶ 再生",
    mandarinVoicesGroup: "中国語プリセット音声",
    japaneseVoicesGroup: "日本語プリセット音声",
    builtinClonesGroup: "英語プリセット音声",
    customClonesGroup: "クローン音声 (CHCV8)",
    cloneBtn: "音声クローン",
    cloneTitle: "CHCV8 音声クローン（3–15 秒の参照音声）",
    cloneUploadLabel: "音声を選択 (1–6 件)",
    cloneNoFile: "未選択",
    cloneNamePlaceholder: "音声名（任意）",
    cloneModeFast: "高速ゼロショット (~1.5s)",
    cloneModeRefine: "精密 TTA (~21s 非同期)",
    cloneStart: "クローン開始",
    cloneBusy: "処理中…",
    cloneDelete: "このクローンを削除",
    cloneRefiningHint: "バックグラウンドで Dual-SV TTA 最適化中（ゼロショットで試聴可能）…",
    examplesPlaceholder: "例文を選択…",
    emotionLabel: "感情",
    emotionIntensity: "強さ",
    emotions: {
      neutral: "感情：自然",
      happy: "感情：喜び",
      angry: "感情：怒り",
      sad: "感情：悲しみ",
      surprise: "感情：驚き",
    },
    rate: "話速",
    readyHint: "準備完了 — 再生ボタンまたは Ctrl+Enter で発声",
    physicsTitle: "声道物理 · パラメータ調整",
    nasalOn: "鼻腔 ON",
    nasalOff: "鼻腔 OFF",
    nasalTitle: "口蓋帆咽頭・鼻腔カップリングの開閉を切替",
    reset: "リセット",
    groupGlottis: "01 · 声門と音源",
    groupTract: "02 · 声道・管壁と乱流",
    groupProsody: "03 · 韻律とフレーズ動態",
    vars: {
      chink: ["声門後隙", "声門後隙スケール（0.00 で完全閉鎖）"],
      oq: ["開大率オフセット", "Holmberg モーダル開大率オフセット（男性 -0.10 / 女性 -0.12）"],
      pToF0: ["肺圧→F0", "Titze 受動的声門下圧→F0 結合係数 (st/cmH₂O)"],
      sheen: ["高域光沢", "閉鎖相 1.5–4.5 kHz 声門高域光沢ゲイン"],
      zeta: ["調音減衰 ζ", "調音器官の二次減衰比 ζ"],
      lipRad: ["口唇放射", "Flanagan 口唇放射開口スケール"],
      wallDamp: ["管壁減衰", "咽頭壁・頬壁軟組織の抵抗スケール"],
      turb: ["乱流ゲイン", "摩擦音・声門ジェット乱流雑音ゲイン"],
      f0: ["基準 F0", "発話レジスタの基準基本周波数 (Hz)"],
      accent: ["アクセント幅", "強勢音節のピッチ抑揚幅"],
      endTaper: ["文末気息", "フレーズ末尾の声門漸開気息面積 (mm²)"],
      endRough: ["文末粗さ", "フレーズ末尾の気息・嗄声ランプ (%)"],
    },
    doubleClickReset: "ダブルクリックでリセット",
    codeTitle: "声道物理 · リアルタイム監視",
    tabScore: "抑揚譜",
    tabAirway: "声道管と声帯",
    tabIpa: "IPA パッド",
    codeSubtitle: "throat.ts · リアルタイム声道物理パラメータ",
    copy: "コピー",
    copied: "コピー済",
    areaTube: "声道断面積管",
    vocalFolds: "声帯ストロボ (100×)",
    audioStartError: (msg) => `オーディオエンジンを起動できませんでした：${msg}`,
    audioOverloaded: "この端末ではリアルタイム処理負荷が高く、音声が途切れる場合があります。",
    tagline: "第一原理 声道物理エンジン",
    modes: { speak: "読み上げ", play: "演奏", sing: "歌唱", beatbox: "ビートボックス", bestiary: "生物声道" },
    volumeFull: "音量",
    engineLoad: "負荷",
    pluginLink: "プラグイン",
    viewToggles: {
      realistic: "リアル",
      throat: "声道",
      parts: "部位ラベル",
      pressure: "音圧",
      airflow: "気流",
      labels: "ラベル",
      measurements: "計測",
      grid: "グリッド",
    },
    hudMuscle: "筋負荷",
    hudEmg: "リアルタイム EMG",
    hudNerves: "脳神経",
    hudLive: "発声中",
    hudPhone: "音素",
    hudF0: "F0",
    hudFormants: "フォルマント",
    hudLungs: "肺圧",
    hudJaw: "下顎",
    hudVelum: "口蓋帆",
    hudOpen: "開",
    hudShut: "閉",
    viewBtn: "表示",
    viewSectionStyle: "表示スタイル",
    viewSectionPhysics: "声道ビジュアライズ",
    viewSectionOverlays: "解剖・工程オーバーレイ",
    labBtn: "詳細設定",
    labTitle: "ラボ · 詳細設定",
    labTabPhysics: "声道物理",
    labTabMonitor: "診断・IPA",
    labClose: "閉じる",
    voicesTitle: "ボイス",
    bodyLabel: "声質",
    ageLabel: "声の年齢",
    ageUnit: (age) => `${age} 歳`,
    ageYoung: "子ども",
    ageAdult: "大人",
    moreVoices: "他言語のボイスを表示",
    hideMoreVoices: "他言語を閉じる",
    cloneDropHint: "3〜15 秒の参照音声をドロップまたは選択（最大 6 件）",
    cloneClose: "キャンセル",
    stageHint: "ドラッグで回転 · スクロールで拡大 · ダブルクリックで戻す",
    ipaInputToggle: "IPA",
    transcriptionLabel: "音素表記",
    voiceGender: { male: "男性", female: "女性", child: "子ども" },
    emotionShort: {
      neutral: "自然",
      happy: "喜び",
      angry: "怒り",
      sad: "悲しみ",
      surprise: "驚き",
    },
    christmasBtn: "クリスマス",
    christmasToggleTitle: "クリスマス限定テーマを切替",
    christmasExample: "メリークリスマス！素敵な聖夜をお過ごしください。",
    firstDownloadTitle: "初回オフライン韻律モデルをダウンロード中",
    firstDownloadHint: "物理声道を制御する韻律モデル（初回のみ・完了後はローカルキャッシュで即起動）",
    firstDownloadInit: "韻律制御モデルを展開・初期化中…",
    downloadingShort: "韻律読込中",
    modelQualityLabel: "韻律モデル",
    modelQ8Label: "INT8 軽量 (44MB)",
    modelQ8Title: "デフォルト INT8 韻律制御モデル（44.5 MB）：物理声道を駆動・高速ダウンロード",
    modelF16Label: "FP16 フル (80MB)",
    modelF16Title: "フル精度 FP16 韻律制御モデル（80 MB）：最高精度（初回のみ追加ダウンロード）",
    backToHuman: "人声声道に戻る",
    creatureBreathe: "持続発声",
    creatureBreatheTitle: "気流を保ったまま下の物理パラメータでリアルタイム調整",
    creatureSpeciesTitle: "生物声道 (8種)",
    creatureControlsTitle: "物理パラメータ",
    recStart: "録画",
    recStop: "停止",
    recStarting: "開始中…",
    recSaving: "保存中…",
    recStartTitle: "声道映像と合成音声を録画（MP4/WebM）",
    recStopTitle: "録画を停止して動画を生成",
    recPreview: "プレビュー",
    recHidePreview: "閉じる",
    recSave: "保存",
    recShare: "共有",
    recDismiss: "録画結果を閉じる",
    recError: (msg) => `録画に失敗しました：${msg}`,
    recNoAudio: "音声エンジンの準備ができていません",
    recNoCanvas: "録画対象のステージが見つかりません",
    recRebuiltNotice: "サンプルレート変更のため録画を保存しました。",
    modeSpeakShort: "発話",
    modeBeatboxShort: "口技",
    modeSpeciesShort: "8 種の生物",
    quickTryLabel: "ワンクリック体験",
    quickTryMicClone: "5 秒で自分の声をクローン",
    quickTryAgeMorph: "6↔30 歳 声道変形",
    quickTryXray: "13 部位 X 線表示",
    quickTryBeatbox: "純物理ビートボックス",
    cloneMicBtn: "マイクで 5 秒録音（自動クローン）",
    cloneMicRecording: (secLeft) => `録音中 · 残り ${secLeft}秒（クリックで完了）`,
    cloneMicStopNow: "停止してクローン",
    cloneMicPrompt: "自然に話してください（例：「The bright, clear river runs over there.」）",
    cloneMicUnsupported: "このブラウザではマイク録音を利用できません。音声ファイルをアップロードしてください。",
    cloneDownloadJson: "700B .voice.json 声道データを保存",
    beatboxTitle: "純物理 FDTD ビートボックス",
    beatboxBlurb: "ドラムサンプルゼロ——キック、スネア、インワード、リップベースをリアルタイム FDTD 気流閉鎖で生成。",
    beatboxPlay: "▶ ビート再生",
    beatboxStop: "■ 停止",
    beatboxMicFx: "近接マイク",
    beatboxMicFxTitle: "口元に近づけたマイクの低域強調・コンプ効果",
    beatboxPresetsTitle: "ワンクリック・ビート",
    beatboxPadsTitle: "ライブ調音パッド",
    beatboxPadsHint: "クリックまたは数字キー 1–0",
    beatboxSeqTitle: "ステップシーケンサー",
    beatboxTempo: "テンポ",
    beatboxSwing: "スウィング",
  },
};

export function uiText(lang: UiLang = currentLang): StudioStrings {
  return STRINGS[lang];
}
