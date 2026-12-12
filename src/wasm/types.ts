/** Engine types as the UI sees them (the JSON shapes of the Rust engine's serde types). */
export type ArticKey = "jaw" | "tbX" | "tbY" | "ttX" | "ttY" | "ttCurl" | "root" | "lipAp" | "lipProt" | "lipWidth" | "labiodental" | "velum" | "larynx" | "epilarynx" | "ventricular" | "lateral" | "dorsum";
export type SourceKey = "abduction" | "closure" | "breath" | "f0" | "vibrato";
export type ControlKey = ArticKey | SourceKey;

export interface Gesture {
  t0: number;
  t1: number;
  rampIn: number;
  rampOut: number;
  strength: number;
  targets: Partial<Record<ControlKey, number>>;
  /** articulator speed multiplier while active and during `releaseHold` seconds after t1 */
  speed?: number;
  releaseHold?: number;
  /** label for visualisation (phoneme / gesture name) */
  label?: string;
  /** open-ended gestures (a sung note held until its key is released) end via release(tag) */
  tag?: number;
}

export interface Vec {
  x: number;
  y: number;
}

export interface HumanArtic {
  jaw: number;
  tbX: number;
  tbY: number;
  ttX: number;
  ttY: number;
  ttCurl: number;
  root: number;
  lipAp: number;
  lipProt: number;
  lipWidth: number;
  labiodental: number;
  velum: number;
  larynx: number;
  epilarynx: number;
  ventricular: number;
  lateral: number;
  dorsum: number;
}

/**
 * A body between the three calibrated ones (mirrors the engine's BodyMix): `female` from the adult
 * male (0) to the adult female (1), `child` from adult (0) to child (1).
 */
export interface BodyMix {
  female: number;
  child: number;
}

export interface HumanBody {
  name: string;
  /** overall size scale (1 = adult male) */
  scale: number;
  /** extra pharynx length scale (female/child have proportionally shorter pharynx) */
  pharynx: number;
  /** tongue body radius (cm, before scale) */
  tongueRadius: number;
  /** max lip width (cm, before scale) */
  lipWidth: number;
  /** length of the membranous vocal fold, the part that vibrates (1 = adult male) */
  foldLength: number;
  /** how much more of the cycle the folds spend apart than an adult man's (0.13 = 13 points of open quotient) */
  openPhase: number;
}

export interface ArticSpec {
  min: number;
  max: number;
  /** natural frequency (Hz) of the critically damped tracking dynamics */
  hz: number;
}

export interface GridSample {
  inner: Vec;
  outer: Vec;
  mid: Vec;
  d: number;
  area: number;
  s: number;
  region: 0 | 1 | 2 | 3;
  ray: number;
}

export interface HumanFrame {
  outer: Vec[];
  inner: Vec[];
  tongue: Vec[];
  velum: Vec[];
  upperLip: Vec[];
  lowerLip: Vec[];
  upperTeeth: Vec[];
  lowerTeeth: Vec[];
  jawBone: Vec[];
  epiglottis: Vec[];
  nasalCavity: Vec[];
  glottis: Vec;
  grid: GridSample[];
  length: number;
  pharynxLength: number;
  teethS: number;
  lipS: number;
  velumPort: number;
  lipArea: number;
  tongueCenter: Vec;
  tongueRadius: number;
  tip: Vec;
  splitIndex: number;
}

export interface VoiceSource {
  f0: number;
  glide: number;
  pressure: number;
  breathiness: number;
  tension: number;
  fry: number;
  roughness: number;
  vibratoDepth: number;
  vibratoRate: number;
  drift: number;
  voiced: boolean;
  /** 0 dark … 1 bright (default 0.25: as tension sets it) */
  brightness: number;
}

/** Live spoken-English voice stack tuning variables (Exps 200–239+). */
export interface SpeechTuning {
  /** Posterior glottal chink scale (0 = sealed spoken English, 1 = constructor chink) */
  chinkScale: number;
  /** Modal open-quotient offset (0 male / +0.08 female in spoken English) */
  oqOffset: number;
  /** Passive subglottal-pressure → F0 coupling (st/cmH₂O; 0.45 spoken English) */
  f0PerCm: number;
  /** Symmetric effort → closure sharpness slope (0.40 spoken English) */
  effortSharp: number;
  /** Closed-phase 1.5–4.5 kHz sheen scale (1.0 = spoken baseline, 0 = off) */
  sheenScale: number;
  /** Phrase-final roughness ramp over last quarter (0.15 spoken English) */
  phraseRough: number;
  /** Articulator damping ratio ζ (1.15 overdamped in spoken English, 1.0 critical) */
  articZeta: number;
  /** Flanagan lip radiation aperture scale (1.5× spoken English, 1.0 geometric) */
  lipRad: number;
  /** Pharynx/oral wall resistance scale (1.0 = Ishizaka neck 2320 / tensed cheek 1060) */
  wallDamping: number;
  /** Spoken-English turbulence boost scale (1.0 = 2.10×/1.55×/1.40× spoken baseline) */
  turbScale: number;
  /** Velopharyngeal nasal-cavity coupling switch (1 = open, 0 = closed) */
  nasalOpen: number;
}

/** Pure-physical speaker identity profile (`crates/chimera/src/voice/profile.rs`). */
export interface VoiceProfile {
  name?: string;
  base?: BodyMix | "male" | "female" | "child";
  f0Hz?: number;
  accent?: number;
  rate?: number;
  pharynxScale?: number;
  oralScale?: number;
  tracheaScale?: number;
  nasalScale?: number;
  valleculaScale?: number;
  sphenoidScale?: number;
  nasalCoupling?: number;
  pharynxWallR?: number;
  oralWallR?: number;
  wallMassScale?: number;
  thermalLossScale?: number;
  lipRadiation?: number;
  tracheaRad?: number;
  larynxOffset?: number;
  epilarynx?: number;
  rootOffset?: number;
  velumBias?: number;
  jawOffset?: number;
  lipProtOffset?: number;
  pressure?: number;
  tension?: number;
  brightness?: number;
  breathiness?: number;
  roughness?: number;
  oqDelta?: number;
  chinkScale?: number;
  zipperWedgeMs?: number;
  returnFilletMs?: number;
  skew2?: number;
  mucosalLag?: number;
  sheenScale?: number;
  tailCreak?: number;
  mucosaR?: number;
  mucosaHz?: number;
  pharynxAreaScale?: number;
  oralAreaScale?: number;
  lipAreaScale?: number;
  dpCouple?: number;
  onsetCouple?: number;
  f0PerCm?: number;
  oralAreaTaper?: number;
  tbXOffset?: number;
  tbYOffset?: number;
  fossaScale?: number;
  fossaAreaScale?: number;
  jitterFloor?: number;
  shimmerFloor?: number;
  glottalNoiseScale?: number;
  posteriorGap?: number;
  sourceDrift?: number;
  effortSharp?: number;
  effortOq?: number;
  openAspiration?: number;
  sheenBandScale?: number;
  f0TiltCouple?: number;
  returnJitter?: number;
  tractCos1?: number;
  tractCos2?: number;
  tractCos3?: number;
  tractCos4?: number;
  tractCos5?: number;
  tractCos6?: number;
  tractCos7?: number;
  tractCos8?: number;
  lipBaffle?: number;
  thermalHz?: number;
  openAspLow?: number;
  tractCos9?: number;
  tractCos10?: number;
  tractCos11?: number;
  tractCos12?: number;
  tractCos13?: number;
  tractCos14?: number;
  tractCos15?: number;
  tractCos16?: number;
  oralMucosa?: number;
  teethNoiseScale?: number;
  constrictionNoiseScale?: number;
  fossaAsym?: number;
  tracheaAreaScale?: number;
  openSkew?: number;
  voicePoleHz?: number;
  phraseRough?: number;
  articZeta?: number;
  sibilantBandScale?: number;
  tailOq?: number;
  oqDyn?: number;
  foldLengthScale?: number;
  foldOpenPhaseBias?: number;
  glottalReturnAsym?: number;
  subglottalCouple?: number;
  chestTilt?: number;
  chestSubharm?: number;
  dynJawCos1?: number;
  dynJawCos2?: number;
  dynJawCos3?: number;
  dynTbxCos1?: number;
  dynTbxCos2?: number;
  dynOpenDamp?: number;
  aspirationHz?: number;
  voicedNoiseScale?: number;
  directivityDb?: number;
  chestFreqHz?: number;
  sonorantShadeScale?: number;
  glottalSlitScale?: number;
  phoneShift?: Record<string, Record<string, number>>;
  vowelTbXx?: number;
  vowelTbYy?: number;
  vowelTbXy?: number;
  vowelTbYx?: number;
  vowelTbXX?: number;
  vowelTbYY?: number;
  vowelTbXY?: number;
  vowelTbYX?: number;
  vowelTbXShift?: number;
  vowelTbYShift?: number;
  vowelJawScale?: number;
  vowelJawShift?: number;
  vowelLipRound?: number;
  vowelRootShift?: number;
  rhoticCurl?: number;
  f0Decl?: number;
  vowelDurScale?: number;
  stressedDurScale?: number;
  endBreath?: number;
  f0Gain?: number;
  articSpeed?: number;
  overlap?: number;
  velumCoart?: number;
  vowelSpace?: number;
  breathDyn?: number;
  breathSpan?: number;
}

/** Speaker-specific 2×2 articulatory vowel-space affine warp (`crates/chimera/src/phonetics/planner.rs`). */
export interface VowelAffine {
  tbXx: number;
  tbYy: number;
  tbXy: number;
  tbYx: number;
  tbXShift: number;
  tbYShift: number;
  jawScale: number;
  jawShift: number;
  lipRound: number;
  rootShift: number;
  rhoticCurl: number;
}

/** Ordered `engine_values` slot names matching `crates/chimera-wasm/src/lib.rs` `engine_set_voice_profile`. */
export const VOICE_PROFILE_KEYS: readonly string[] = [
  "pharynxScale", "oralScale", "tracheaScale", "nasalScale", "valleculaScale", "sphenoidScale", "nasalCoupling",
  "pharynxWallR", "oralWallR", "wallMassScale", "thermalLossScale", "lipRadiation", "tracheaRad",
  "larynxOffset", "epilarynx", "rootOffset", "velumBias", "jawOffset", "lipProtOffset",
  "pressure", "tension", "brightness", "breathiness", "roughness",
  "oqDelta", "chinkScale", "zipperWedgeMs", "returnFilletMs", "skew2", "mucosalLag", "sheenScale", "tailCreak",
  "mucosaR", "mucosaHz", "pharynxAreaScale", "oralAreaScale", "lipAreaScale",
  "dpCouple", "onsetCouple", "f0PerCm",
  "oralAreaTaper", "tbXOffset", "tbYOffset", "fossaScale", "fossaAreaScale",
  "jitterFloor", "shimmerFloor", "glottalNoiseScale", "posteriorGap", "sourceDrift", "effortSharp", "effortOq",
  "openAspiration", "sheenBandScale", "f0TiltCouple", "returnJitter",
  "tractCos1", "tractCos2", "tractCos3", "tractCos4", "tractCos5", "tractCos6", "tractCos7", "tractCos8",
  "lipBaffle", "thermalHz", "openAspLow",
  "tractCos9", "tractCos10", "tractCos11", "tractCos12", "tractCos13", "tractCos14", "tractCos15", "tractCos16",
  "oralMucosa", "teethNoiseScale", "constrictionNoiseScale",
  "fossaAsym", "tracheaAreaScale", "openSkew", "voicePoleHz", "phraseRough", "articZeta", "sibilantBandScale",
  "tailOq", "oqDyn",
  "foldLengthScale", "foldOpenPhaseBias", "glottalReturnAsym", "subglottalCouple", "chestTilt", "chestSubharm",
  "dynJawCos1", "dynJawCos2", "dynJawCos3", "dynTbxCos1", "dynTbxCos2", "dynOpenDamp",
  "aspirationHz", "voicedNoiseScale", "directivityDb", "chestFreqHz", "sonorantShadeScale", "glottalSlitScale",
];

export interface VoiceTelemetry {
  artic: Float32Array;
  phAreas: Float32Array;
  orAreas: Float32Array;
  phLen: number;
  orLen: number;
  pressureRms: Float32Array;
  flow: Float32Array;
  velumPort: number;
  glottalArea: Float32Array;
  glottalFlow: Float32Array;
  f0: number;
  voicing: number;
  pLung: number;
  outRms: number;
  noiseLevel: number;
  noiseNode: number;
  gate: number;
  /** voice clock (s) for score playheads */
  clock: number;
  /** labels of gestures active now (most recent first) */
  active: string[];
}

export interface Segment {
  ipa: string;
  dur?: number;
  stress?: number;
  f0?: number;
  wordEnd?: boolean;
  /** start of an internal component of a hyphenated English speech word */
  componentStart?: boolean;
  /** a voiceless stop or affricate's aspiration as its front end decides it */
  aspirated?: boolean;
  /** spoken-English pitch role: 0 ordinary, 1 explicit `*focus*`, 3 light verb/modifier */
  pitchRole?: number;
  /** how long an aspirated stop aspirates (s); unset: 50 ms */
  vot?: number;
  /** tighten the glottal closing ramp on an aspirated stop with a short `vot` (Finnish unaspirated /p t̪ k/) */
  shortRamp?: boolean;
  /** a vowel said with the velum lowered (IPA combining tilde) */
  nasalized?: boolean;
  /** a consonant with a secondary palatal gesture, the tongue body raised and fronted (IPA ʲ) */
  palatalized?: boolean;
  /** breathy voice: a voiced stop or affricate's release (IPA ʱ), or a vowel (combining diaeresis below) */
  breathy?: boolean;
  /** a vowel that is a glide off the vowel before it, reached over this long (s): one movement, not a second held vowel */
  glide?: number;
  /** a long sound: this many times the duration rules' length (Turkish's vowel before ğ) */
  length?: number;
}

/** What the engine will not say as written in a piece of IPA text (see `skippedIpa`). */
export interface SkippedIpa {
  /** symbols it does not know (a tone letter, a click, a capital, a typo) */
  unknown: string[];
  /** symbols it knows but has no sound for (a vowel letter without a calibrated vowel) */
  noSound: string[];
  /** letters written with a mark it does not model or cannot apply there: the letter is said, the mark is not */
  ignoredMarks: string[];
}

export interface PlannedSegment {
  ipa: string;
  t0: number;
  t1: number;
  stress?: number;
  kind: string;
}

export interface Plan {
  gestures: Gesture[];
  segments: PlannedSegment[];
  end: number;
  srcSpans?: number[][];
  cavitySpans?: number[][];
}

/** The language Latin-script words are read in: their script can't tell English, Turkish and
 *  Finnish apart, so the player chooses (Rust's `syllables::Lang`). Hangul and Cyrillic go to their own front ends. */
export type Lang = "en" | "tr" | "fi";

export type Intonation = "statement" | "question" | "alternative" | "flat" | "continuation" | "exclamation";

export interface Phrase {
  segments: Segment[];
  intonation: Intonation;
  /** pause after the phrase (s) */
  pause: number;
  words: string[];
}

export interface Syllable {
  text: string;
  onset: Segment[];
  nucleus: Segment;
  coda: Segment[];
  melisma?: boolean;
  wordEnd: boolean;
  phraseEnd: boolean;
  /** pitch bends inside the sung note, written by the syllable's front end (a tone, an accent) */
  pitch?: Bend[];
  /** nasalise this fraction of the vowel before a closing rhyme's nasal coda (see `closing`; unset: none) */
  nasalLead?: number;
  /** the rhyme's ending (an off-glide, a nasal coda) is one closing movement at the note's end, this long at most (s); unset: a held part */
  closing?: number;
  /** how long after the onset's last consonant the voice starts (s); a song starts the vowel that long before its beat. Unset: the vowel's segment starts on the beat */
  voiceLag?: number;
  /** in a song the consonants before this syllable's vowel take at most this share of the time since the vowel before, shortening in proportion. Unset: they keep their lengths */
  onsetShare?: number;
  /** share of a sung falling/opening diphthong's held vowel spent on the off-glide (unset: 0.2) */
  offglideShare?: number;
}

/** A bend of the pitch inside a sung note: `st` semitones, at its vowel's start or end, over `len` of the vowel (at most `max` s). */
export interface Bend {
  at: "start" | "middle" | "end";
  len: number;
  max: number;
  st: number;
}

export interface SungNote {
  midi: number;
  /** length in beats */
  beats: number;
  syl: Syllable;
}

export type BeatRole = "kick" | "snare" | "hat" | "perc" | "bass";
export type Airstream = "pulmonic" | "ejective" | "click" | "ingressive" | "voiced";

export interface BeatStep {
  id: string;
  note?: number;
  accent?: number;
}

/** A beatbox sound as the UI lists it (its gestures are built in the engine). */
export interface BeatSound {
  id: string;
  name: string;
  role: BeatRole;
  airstream: Airstream;
  hint: string;
  latency: number;
}

export interface BeatPreset {
  name: string;
  bpm: number;
  swing: number;
  text: string;
}

export interface DemoSong {
  name: string;
  bpm: number;
  lyrics: string;
  notes: [number, number][];
  octave: { male: number; female: number; child: number };
}

export interface VowelRef {
  ipa: string;
  /** example word / description */
  example: string;
  male: [number, number, number];
  female: [number, number, number];
  child: [number, number, number];
  round: boolean;
  /** 0 close … 1 open */
  height: number;
  /** 0 front … 1 back */
  back: number;
}

export type CreatureGroup = "human" | "bird" | "mammal" | "marine" | "reptile" | "amphibian" | "insect" | "crustacean" | "fantasy";

export interface ParamDef {
  key: string;
  label: string;
  min: number;
  max: number;
  default: number;
  unit?: string;
  log?: boolean;
  /** smoothing time constant (s) */
  smooth?: number;
  /** "pitch" params follow the keyboard */
  role?: "pitch";
  /** decimals for display */
  digits?: number;
}

export interface CallKey {
  t: number;
  v: Record<string, number>;
  curve?: "lin" | "exp" | "step";
}

export interface CallDef {
  id: string;
  name: string;
  hint: string;
  keys: CallKey[];
  pitchRef?: number;
}

/** A creature: the engine's definition joined with its drawing data (src/ui/creatureVisuals.ts). */
export interface CreatureDef {
  id: string;
  name: string;
  latin: string;
  group: CreatureGroup;
  blurb: string;
  role: string;
  oversample: number;
  gateTimes?: { attack: number; release: number };
  params: ParamDef[];
  calls: CallDef[];
  visual: import("../ui/creatureVisuals.ts").CreatureVisual;
}

export interface CreatureTelemetry {
  kind: "creature";
  id: string;
  params: Record<string, number>;
  gate: number;
  outRms: number;
  clock: number;
  /** per tube: areas (cm²) and acoustic pressure RMS (dyn/cm², static pressure removed) per node */
  tubes: Record<string, { areas: Float32Array | number[]; rms: Float32Array | number[] }>;
  source: Record<string, number>;
  call: string | null;
}
