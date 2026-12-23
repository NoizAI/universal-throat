/**
 * Optional pure-physical cloned speaker presets (Chassis v9-phys: 87-slot VoiceProfile aligned to the
 * 75d1088 physical baseline + continuous F0-coupled BodyMix + 16-mode Sobolev-smoothed cosine tract +
 * asymmetric piriform fossa + subglottal trachea + LF openSkew 1.50 + Holmberg modal OQ + CT high-F0 OQ,
 * initialized by zero-real-audio 3-Member Surrogate v9 + Encoder v9 and refined on 48 kHz TSP studio voices:
 * unified `cloned_bal` set across 36 unseen sentences under pure-Rust CHCF0002: UTMOS 3.918 (F 3.903 / M 3.933),
 * ECAPA2 0.2258 / 6-Spk ID 72.2%, WavLM-SV 0.7712 / ID 72.2%, DTW Mel 10.76 dB, Whisper WER 7.41%;
 * `cloned_max`: ECAPA2 0.2623 / ID 77.8%, WavLM-SV 0.7798 / ID 80.6%, Mel 10.65 dB, UTMOS 3.883)
 * while keeping default voices bit-identical.
 */
import type { BodyMix, VoiceProfile, VowelAffine } from "../wasm/types.ts";
import type { BodyName } from "../worklet/protocol.ts";
import { nearestBody, PRESETS, speakingF0 } from "./body.ts";

export interface CloneDiagnostics {
  sex?: "male" | "female";
  f0Hz?: number;
  f0MedHz?: number;
  f0IqrSt?: number;
  pharynxScale?: number;
  oralScale?: number;
  vtlScale?: number;
  f1Hz?: number;
  f2Hz?: number;
  f3Hz?: number;
  f4Hz?: number;
  f1ShiftPct?: number;
  f2ShiftPct?: number;
  f3ShiftPct?: number;
  f4ShiftPct?: number;
  oqDelta?: number;
  tension?: number;
  breathiness?: number;
  hnrDb?: number;
  h1h2Db?: number;
  pred_sv_cos?: number;
  pred_ec2_cos?: number;
  pred_utmos?: number;
  meas_sv_cos?: number;
  meas_ec2_cos?: number;
  meas_utmos?: number;
  method?: string;
  channelNote?: string;
  speakingRate?: number;
  sylRate?: number;
  clipCount?: number;
  vowelSpace?: number;
  vowelDurScale?: number;
  chcvV7?: boolean;
  chcvVersion?: string;
  chcvMode?: string;
  chcvAnchorSim?: number;
  chcvRefining?: boolean;
}

export interface VoiceTweaks {
  /** Multiplicative log vocal-tract length shift (-0.15 .. +0.15) */
  vtl: number;
  /** Spectral brightness / sheen / lip-baffle offset (-0.25 .. +0.25) */
  brightness: number;
  /** Glottal open-quotient / aspiration / tension offset (-0.25 .. +0.25) */
  breathiness: number;
}

export const DEFAULT_VOICE_TWEAKS: VoiceTweaks = { vtl: 0, brightness: 0, breathiness: 0 };

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const round5 = (v: number): number => Math.round(v * 1e5) / 1e5;

/** Apply real-time physical timbre tweaks (VTL, Brightness, Breathiness) on top of a cloned base VoiceProfile. */
export function applyVoiceTweaks(base: VoiceProfile, tweaks: VoiceTweaks): VoiceProfile {
  const vtl = clamp(tweaks.vtl, -0.18, 0.18);
  const bri = clamp(tweaks.brightness, -0.25, 0.25);
  const br = clamp(tweaks.breathiness, -0.25, 0.25);
  if (Math.abs(vtl) < 1e-4 && Math.abs(bri) < 1e-4 && Math.abs(br) < 1e-4) {
    return { ...base };
  }
  const out: VoiceProfile = { ...base };
  if (Math.abs(vtl) >= 1e-4) {
    const scale = Math.exp(vtl);
    out.pharynxScale = round5(clamp((base.pharynxScale ?? 1.0) * scale, 0.82, 1.20));
    out.oralScale = round5(clamp((base.oralScale ?? 1.0) * scale, 0.84, 1.18));
    out.larynxOffset = round5(clamp((base.larynxOffset ?? 0.0) + 0.38 * vtl, -0.30, 0.30));
  }
  if (Math.abs(bri) >= 1e-4) {
    out.brightness = round5(clamp((base.brightness ?? 0.25) + 0.34 * bri, 0.14, 0.50));
    out.sheenScale = round5(clamp((base.sheenScale ?? 0.40) * Math.exp(1.0 * bri), 0.12, 1.30));
    out.lipBaffle = round5(clamp((base.lipBaffle ?? 0.62) * Math.exp(0.55 * bri), 0.45, 1.15));
    out.openSkew = round5(clamp((base.openSkew ?? 1.50) * Math.exp(-0.35 * bri), 0.85, 1.85));
  }
  if (Math.abs(br) >= 1e-4) {
    out.oqDelta = round5(clamp((base.oqDelta ?? 0.0) + 0.18 * br, -0.14, 0.12));
    out.breathiness = round5(clamp((base.breathiness ?? 0.08) + 0.045 * br, 0.05, 0.12));
    const asp0 = base.openAspiration ?? 0.0;
    const aspNext = br >= 0 ? asp0 + 0.90 * br : asp0 + 0.55 * br;
    out.openAspiration = round5(clamp(aspNext, 0.0, 1.15));
    out.tension = round5(clamp((base.tension ?? 0.50) - 0.28 * br, 0.32, 0.74));
  }
  return out;
}

export interface VoicePresetItem {
  id: string;
  label: string;
  labelEn?: string;
  labelJa?: string;
  lang?: "en" | "zh" | "ja";
  body: BodyName;
  f0Hz: number;
  accent: number;
  rate?: number;
  profile: VoiceProfile;
  baseProfile?: VoiceProfile;
  tweaks?: VoiceTweaks;
  custom?: boolean;
  chcvVoiceId?: string;
  diag?: CloneDiagnostics;
}

/** Resolve the continuous BodyMix for a voice preset (honoring `profile.base` BodyMix when present). */
export function presetBodyMix(preset: Pick<VoicePresetItem, "body" | "profile">): BodyMix {
  const base = preset.profile?.base;
  if (base && typeof base === "object") {
    const f = typeof base.female === "number" && Number.isFinite(base.female) ? clamp(base.female, 0, 1) : 0;
    const c = typeof base.child === "number" && Number.isFinite(base.child) ? clamp(base.child, 0, 1) : 0;
    return { female: f, child: c };
  }
  if (base === "male" || base === "female" || base === "child") {
    return PRESETS[base];
  }
  return PRESETS[preset.body];
}

export interface ProfilePlanExtras {
  vowelAffine?: VowelAffine;
  phoneShift?: Record<string, Record<string, number>>;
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

const finite = (x: number | undefined, lo: number, hi: number): number | undefined =>
  typeof x === "number" && Number.isFinite(x) ? Math.min(hi, Math.max(lo, x)) : undefined;

/** Extract Chassis v8 planner & prosody fields from a VoiceProfile (mirrors Rust `VoiceProfile::vowel_affine`). */
export function profilePlanExtras(p: VoiceProfile): ProfilePlanExtras {
  const af: VowelAffine = {
    tbXx: finite(p.vowelTbXx ?? p.vowelTbXX, 0.6, 1.4) ?? 1.0,
    tbYy: finite(p.vowelTbYy ?? p.vowelTbYY, 0.6, 1.4) ?? 1.0,
    tbXy: finite(p.vowelTbXy ?? p.vowelTbXY, -0.45, 0.45) ?? 0.0,
    tbYx: finite(p.vowelTbYx ?? p.vowelTbYX, -0.45, 0.45) ?? 0.0,
    tbXShift: finite(p.vowelTbXShift, -0.5, 0.5) ?? 0.0,
    tbYShift: finite(p.vowelTbYShift, -0.45, 0.45) ?? 0.0,
    jawScale: finite(p.vowelJawScale, 0.6, 1.45) ?? 1.0,
    jawShift: finite(p.vowelJawShift, -0.3, 0.3) ?? 0.0,
    lipRound: finite(p.vowelLipRound, 0.5, 1.5) ?? 1.0,
    rootShift: finite(p.vowelRootShift, -0.5, 0.5) ?? 0.0,
    rhoticCurl: finite(p.rhoticCurl, 0.55, 1.45) ?? 1.0,
  };
  const hasAffine =
    af.tbXx !== 1 || af.tbYy !== 1 || af.tbXy !== 0 || af.tbYx !== 0 ||
    af.tbXShift !== 0 || af.tbYShift !== 0 || af.jawScale !== 1 ||
    af.jawShift !== 0 || af.lipRound !== 1 || af.rootShift !== 0 || af.rhoticCurl !== 1;
  const out: ProfilePlanExtras = {};
  if (hasAffine) out.vowelAffine = af;
  if (p.phoneShift && Object.keys(p.phoneShift).length > 0) out.phoneShift = p.phoneShift;
  const f0Decl = finite(p.f0Decl, 0.04, 0.36);
  const vowelDurScale = finite(p.vowelDurScale, 0.75, 1.35);
  const stressedDurScale = finite(p.stressedDurScale, 0.75, 1.35);
  const endBreath = finite(p.endBreath, 0.62, 1.05);
  const f0Gain = finite(p.f0Gain, 0.55, 2.2);
  const articSpeed = finite(p.articSpeed, 0.72, 1.42);
  const overlap = finite(p.overlap, 0.75, 1.3);
  const velumCoart = finite(p.velumCoart, 0.0, 2.2);
  const vowelSpace = finite(p.vowelSpace, 0.7, 1.45);
  const breathDyn = finite(p.breathDyn, 0.0, 0.3);
  const breathSpan = finite(p.breathSpan, 0.55, 2.2);
  if (f0Decl !== undefined) out.f0Decl = f0Decl;
  if (vowelDurScale !== undefined) out.vowelDurScale = vowelDurScale;
  if (stressedDurScale !== undefined) out.stressedDurScale = stressedDurScale;
  if (endBreath !== undefined) out.endBreath = endBreath;
  if (f0Gain !== undefined) out.f0Gain = f0Gain;
  if (articSpeed !== undefined) out.articSpeed = articSpeed;
  if (overlap !== undefined) out.overlap = overlap;
  if (velumCoart !== undefined) out.velumCoart = velumCoart;
  if (vowelSpace !== undefined) out.vowelSpace = vowelSpace;
  if (breathDyn !== undefined) out.breathDyn = breathDyn;
  if (breathSpan !== undefined) out.breathSpan = breathSpan;
  return out;
}

export const CLONED_VOICE_PRESETS: readonly VoicePresetItem[] = [
  {
    id: "ml",
    chcvVoiceId: "ml",
    label: "ML \u00b7 Deep Baritone ~86 Hz",
    body: "male",
    f0Hz: 86.0,
    accent: 0.22,
    profile: {
      base: "male", name: "ML_Deep Baritone (~86 Hz)", f0Hz: 86.0, accent: 0.22, pharynxScale: 1.1,
      oralScale: 1.05, tracheaScale: 1.0, nasalScale: 1.06, valleculaScale: 1.0,
      nasalCoupling: 1.0, pharynxWallR: 1.0, oralWallR: 1.0, wallMassScale: 1.0, thermalLossScale: 1.0,
      lipRadiation: 1.32, tracheaRad: 0.08, larynxOffset: 0.0, epilarynx: 0.79, rootOffset: 0.0, velumBias: 0.0,
      tension: 0.455, brightness: 0.225, breathiness: 0.068, roughness: 0.0, oqDelta: 0.0, chinkScale: 0.0,
      zipperWedgeMs: 0.275, returnFilletMs: 0.118, skew2: 0.65, sheenScale: 0.19, tailCreak: 0.018, mucosaR: 0.62,
      mucosaHz: 650.0, pharynxAreaScale: 0.81, oralAreaScale: 1.0, lipAreaScale: 1.0, dpCouple: 0.8,
      onsetCouple: 0.75, f0PerCm: 0.525, sphenoidScale: 1.0, jawOffset: 0.0, lipProtOffset: 0.0,
      mucosalLag: 0.02, oralAreaTaper: -0.18, tbXOffset: 0.0, tbYOffset: 0.0, fossaScale: 1.0,
      fossaAreaScale: 1.0, jitterFloor: 0.0006, shimmerFloor: 0.0, glottalNoiseScale: 0.58, posteriorGap: 0.0,
      sourceDrift: 0.035, effortSharp: 0.4, effortOq: -0.25, openAspiration: 0.018, sheenBandScale: 1.0,
      f0TiltCouple: 0.0, returnJitter: 0.05, tractCos1: 0.16, tractCos2: 0.2, tractCos3: 0.0,
      tractCos4: 0.0, tractCos5: 0.0, tractCos6: 0.0, tractCos7: 0.0, tractCos8: 0.0,
      lipBaffle: 0.52, thermalHz: 2800.0, openAspLow: 0.025, vowelTbXx: 1.0, vowelTbYy: 1.0,
      vowelTbXy: 0.0, vowelTbYx: 0.0, vowelTbXShift: 0.0, vowelTbYShift: 0.0, vowelJawScale: 1.0,
      vowelJawShift: 0.0, vowelLipRound: 1.0, vowelRootShift: 0.0, rhoticCurl: 1.0, f0Decl: 0.195,
      vowelDurScale: 1.0, f0Gain: 1.0, tractCos9: 0.0, tractCos10: 0.0,
      tractCos11: 0.0, tractCos12: 0.0, tractCos13: 0.0, tractCos14: 0.0, tractCos15: 0.0,
      tractCos16: 0.0, oralMucosa: 0.32, teethNoiseScale: 0.95, constrictionNoiseScale: 0.95,
      fossaAsym: 1.0, tracheaAreaScale: 1.0, openSkew: 1.52, voicePoleHz: 45.0, phraseRough: 0.018,
      articZeta: 1.1, sibilantBandScale: 1.0, articSpeed: 1.0, overlap: 0.75, velumCoart: 1.0, tailOq: 0.035,
      oqDyn: 1.42, vowelSpace: 1.0, breathDyn: 0.0, breathSpan: 1.0, chestTilt: -0.43, directivityDb: 0.6,
    },
  },
  {
    id: "mf",
    chcvVoiceId: "mf",
    label: "MF \u00b7 Warm Male ~104 Hz",
    body: "male",
    f0Hz: 104.0,
    accent: 0.22,
    profile: {
      base: "male", name: "MF_Warm Dark Male (~104 Hz)", f0Hz: 104.0, accent: 0.22,
      pharynxScale: 1.02, oralScale: 1.01, tracheaScale: 1.0, nasalScale: 1.0,
      valleculaScale: 1.0, nasalCoupling: 1.0, pharynxWallR: 1.0, oralWallR: 1.0, wallMassScale: 1.0,
      thermalLossScale: 1.0, lipRadiation: 1.3, tracheaRad: 0.08, larynxOffset: 0.0, epilarynx: 0.82,
      rootOffset: 0.0, velumBias: 0.0, tension: 0.452, brightness: 0.235, breathiness: 0.07, roughness: 0.0,
      oqDelta: 0.0, chinkScale: 0.0, zipperWedgeMs: 0.275, returnFilletMs: 0.118, skew2: 0.65, sheenScale: 0.2,
      tailCreak: 0.018, mucosaR: 0.62, mucosaHz: 650.0, pharynxAreaScale: 0.78, oralAreaScale: 1.0,
      lipAreaScale: 1.0, dpCouple: 0.8, onsetCouple: 0.75, f0PerCm: 0.525, sphenoidScale: 1.0,
      jawOffset: 0.0, lipProtOffset: 0.0, mucosalLag: 0.02, oralAreaTaper: -0.22, tbXOffset: 0.0,
      tbYOffset: 0.0, fossaScale: 1.0, fossaAreaScale: 1.0, jitterFloor: 0.0006, shimmerFloor: 0.0,
      glottalNoiseScale: 0.58, posteriorGap: 0.0, sourceDrift: 0.035, effortSharp: 0.4, effortOq: -0.25,
      openAspiration: 0.02, sheenBandScale: 1.0, f0TiltCouple: 0.0, returnJitter: 0.05, tractCos1: 0.16,
      tractCos2: 0.2, tractCos3: 0.0, tractCos4: 0.0, tractCos5: 0.0, tractCos6: 0.0,
      tractCos7: 0.0, tractCos8: 0.0, lipBaffle: 0.52, thermalHz: 2800.0, openAspLow: 0.03,
      vowelTbXx: 1.0, vowelTbYy: 1.0, vowelTbXy: 0.0, vowelTbYx: 0.0, vowelTbXShift: 0.0,
      vowelTbYShift: 0.0, vowelJawScale: 1.0, vowelJawShift: 0.0, vowelLipRound: 1.0, vowelRootShift: 0.0,
      rhoticCurl: 1.0, f0Decl: 0.195, vowelDurScale: 1.0, f0Gain: 1.0, tractCos9: 0.0,
      tractCos10: 0.0, tractCos11: 0.0, tractCos12: 0.0, tractCos13: 0.0, tractCos14: 0.0,
      tractCos15: 0.0, tractCos16: 0.0, oralMucosa: 0.32, teethNoiseScale: 0.95,
      constrictionNoiseScale: 0.95, fossaAsym: 1.0, tracheaAreaScale: 1.0, openSkew: 1.52,
      voicePoleHz: 45.0, phraseRough: 0.018, articZeta: 1.1, sibilantBandScale: 1.0, articSpeed: 1.0,
      overlap: 0.75, velumCoart: 1.0, tailOq: 0.035, oqDyn: 1.42, vowelSpace: 1.0, breathDyn: 0.0,
      breathSpan: 1.0, chestTilt: -0.34, directivityDb: 1.0,
    },
  },
  {
    id: "mh",
    chcvVoiceId: "mh",
    label: "MH \u00b7 Bright Tenor ~124 Hz",
    body: "male",
    f0Hz: 124.0,
    accent: 0.22,
    profile: {
      base: { female: 0.35, child: 0.0 }, name: "MH_Bright Tenor (~124 Hz)", f0Hz: 124.0, accent: 0.22,
      pharynxScale: 0.98, oralScale: 0.99, tracheaScale: 1.0, nasalScale: 0.96,
      valleculaScale: 1.0, nasalCoupling: 1.0, pharynxWallR: 1.0, oralWallR: 1.0,
      wallMassScale: 1.0, thermalLossScale: 1.0, lipRadiation: 1.26, tracheaRad: 0.08,
      larynxOffset: 0.0, epilarynx: 0.83, rootOffset: 0.0, velumBias: 0.0, tension: 0.452,
      brightness: 0.23, breathiness: 0.07, roughness: 0.0, oqDelta: 0.0, chinkScale: 0.0,
      zipperWedgeMs: 0.275, returnFilletMs: 0.118, skew2: 0.65, sheenScale: 0.2, tailCreak: 0.018,
      mucosaR: 0.62, mucosaHz: 650.0, pharynxAreaScale: 0.78, oralAreaScale: 1.0,
      lipAreaScale: 1.0, dpCouple: 0.8, onsetCouple: 0.75, f0PerCm: 0.525, sphenoidScale: 1.0,
      jawOffset: 0.0, lipProtOffset: 0.0, mucosalLag: 0.02, oralAreaTaper: -0.22, tbXOffset: 0.0,
      tbYOffset: 0.0, fossaScale: 1.0, fossaAreaScale: 1.0, jitterFloor: 0.0006, shimmerFloor: 0.0,
      glottalNoiseScale: 0.58, posteriorGap: 0.0, sourceDrift: 0.035, effortSharp: 0.4, effortOq: -0.25,
      openAspiration: 0.02, sheenBandScale: 1.0, f0TiltCouple: 0.0, returnJitter: 0.05,
      tractCos1: 0.16, tractCos2: 0.2, tractCos3: 0.0, tractCos4: 0.0, tractCos5: 0.0,
      tractCos6: 0.0, tractCos7: 0.0, tractCos8: 0.0, lipBaffle: 0.52, thermalHz: 2800.0,
      openAspLow: 0.03, vowelTbXx: 1.0, vowelTbYy: 1.0, vowelTbXy: 0.0, vowelTbYx: 0.0,
      vowelTbXShift: 0.0, vowelTbYShift: 0.0, vowelJawScale: 1.0, vowelJawShift: 0.0, vowelLipRound: 1.0,
      vowelRootShift: 0.0, rhoticCurl: 1.0, f0Decl: 0.195, vowelDurScale: 1.0,
      f0Gain: 1.0, tractCos9: 0.0, tractCos10: 0.0, tractCos11: 0.0, tractCos12: 0.0,
      tractCos13: 0.0, tractCos14: 0.0, tractCos15: 0.0, tractCos16: 0.0, oralMucosa: 0.32,
      teethNoiseScale: 0.95, constrictionNoiseScale: 0.95, fossaAsym: 1.0, tracheaAreaScale: 1.0,
      openSkew: 1.52, voicePoleHz: 45.0, phraseRough: 0.018, articZeta: 1.1, sibilantBandScale: 1.0,
      articSpeed: 1.0, overlap: 0.75, velumCoart: 1.0, tailOq: 0.035, oqDyn: 1.42, vowelSpace: 1.0,
      breathDyn: 0.0, breathSpan: 1.0, chestTilt: -0.3, directivityDb: 0.4,
    },
  },
  {
    id: "fi",
    chcvVoiceId: "fi",
    label: "FI \u00b7 Low Alto ~160 Hz",
    body: "female",
    f0Hz: 168.91,
    accent: 0.22,
    profile: {
      base: "female", name: "FI_Low Alto (~160 Hz)", f0Hz: 168.91, accent: 0.22, pharynxScale: 1.05611,
      oralScale: 1.07148, tracheaScale: 1.00282, nasalScale: 0.99492, valleculaScale: 0.76106,
      nasalCoupling: 0.95445, pharynxWallR: 1.00632, oralWallR: 1.00186, wallMassScale: 0.9713,
      thermalLossScale: 1.02037, lipRadiation: 1.33211, tracheaRad: 0.17304, larynxOffset: 0.00696,
      epilarynx: 0.60764, rootOffset: 0.00063, velumBias: 0.0, tension: 0.40766, brightness: 0.2478,
      breathiness: 0.08024, roughness: 0.0, oqDelta: -0.00545, chinkScale: 0.0, zipperWedgeMs: 0.22882,
      returnFilletMs: 0.089, skew2: 0.662, sheenScale: 0.18, tailCreak: 0.06, mucosaR: 0.62,
      mucosaHz: 622.1457, pharynxAreaScale: 0.97963, oralAreaScale: 0.95969, lipAreaScale: 0.90326,
      dpCouple: 0.69886, onsetCouple: 0.56249, f0PerCm: 0.43647, sphenoidScale: 1.34536, jawOffset: 0.0,
      lipProtOffset: 0.0, mucosalLag: 0.00996, oralAreaTaper: 0.0378, tbXOffset: 0.0, tbYOffset: 0.0,
      fossaScale: 1.2047, fossaAreaScale: 0.83108, jitterFloor: 0.0, shimmerFloor: 0.0,
      glottalNoiseScale: 0.97523, posteriorGap: 0.0, sourceDrift: 0.0, effortSharp: 0.40554, effortOq: -0.29616,
      openAspiration: 0.00524, sheenBandScale: 1.02071, f0TiltCouple: 0.02277, returnJitter: 0.0,
      tractCos1: -0.13104, tractCos2: 0.14874, tractCos3: -0.15398, tractCos4: -0.03056, tractCos5: -0.0155,
      tractCos6: 0.13467, tractCos7: 0.01288, tractCos8: -0.08234, lipBaffle: 0.74146, thermalHz: 2801.12588,
      openAspLow: 0.0, vowelTbXx: 1.04294, vowelTbYy: 0.94653, vowelTbXy: 0.0, vowelTbYx: 0.0,
      vowelTbXShift: 0.0, vowelTbYShift: 0.0, vowelJawScale: 0.99487, vowelJawShift: 0.0, vowelLipRound: 0.93168,
      vowelRootShift: 0.0, rhoticCurl: 1.02432, f0Decl: 0.19534, vowelDurScale: 1.0, endBreath: 0.84,
      f0Gain: 1.01843, tractCos9: -0.0632, tractCos10: -0.03698, tractCos11: 0.05467, tractCos12: 0.03569,
      tractCos13: -0.06914, tractCos14: 0.07159, tractCos15: 0.01808, tractCos16: -0.00556, oralMucosa: 0.32,
      teethNoiseScale: 0.95517, constrictionNoiseScale: 0.98259, fossaAsym: 1.072, tracheaAreaScale: 0.86639,
      openSkew: 1.48584, voicePoleHz: 45.80985, phraseRough: 0.05, articZeta: 1.15,
      sibilantBandScale: 0.99608, articSpeed: 1.0, overlap: 1.0, velumCoart: 1.36615, tailOq: -0.01486,
      oqDyn: 1.00865, vowelSpace: 1.00586, breathDyn: 0.0, breathSpan: 1.0,
    },
  },
  {
    id: "fa",
    chcvVoiceId: "fa",
    label: "FA \u00b7 Bright Female ~188 Hz",
    body: "female",
    f0Hz: 174.91,
    accent: 0.22,
    profile: {
      base: { female: 0.959, child: 0.041 }, name: "FA_Bright Crisp Female (~188 Hz)", f0Hz: 174.91,
      accent: 0.22, pharynxScale: 1.05543, oralScale: 1.05352, tracheaScale: 1.04447, nasalScale: 1.06406,
      valleculaScale: 1.01772, nasalCoupling: 1.33403, pharynxWallR: 1.0, oralWallR: 1.0, wallMassScale: 1.0,
      thermalLossScale: 1.0, lipRadiation: 1.35, tracheaRad: 0.18, larynxOffset: 0.0, epilarynx: 0.6,
      rootOffset: 0.0, velumBias: 0.0, tension: 0.40766, brightness: 0.25, breathiness: 0.08, roughness: 0.0,
      oqDelta: 0.0, chinkScale: 0.0, zipperWedgeMs: 0.24, returnFilletMs: 0.095, skew2: 0.66, sheenScale: 0.18,
      tailCreak: 0.06, mucosaR: 0.62, mucosaHz: 650.0, pharynxAreaScale: 1.03683, oralAreaScale: 1.06671,
      lipAreaScale: 1.0081, dpCouple: 0.65, onsetCouple: 0.6, f0PerCm: 0.45, sphenoidScale: 0.69805,
      jawOffset: 0.0, lipProtOffset: 0.0, mucosalLag: 0.01, oralAreaTaper: 0.02521, tbXOffset: 0.0,
      tbYOffset: 0.0, fossaScale: 1.11007, fossaAreaScale: 1.28499, jitterFloor: 0.0, shimmerFloor: 0.0,
      glottalNoiseScale: 1.0, posteriorGap: 0.0, sourceDrift: 0.0, effortSharp: 0.4, effortOq: -0.25,
      openAspiration: 0.0, sheenBandScale: 1.0, f0TiltCouple: 0.0, returnJitter: 0.0, tractCos1: 0.11751,
      tractCos2: 0.14948, tractCos3: -0.0173, tractCos4: -0.07346, tractCos5: -0.14184, tractCos6: 0.02627,
      tractCos7: -0.03368, tractCos8: -0.07458, lipBaffle: 0.56317, thermalHz: 2800.0, openAspLow: 0.0,
      vowelTbXx: 1.06622, vowelTbYy: 0.91258, vowelTbXy: 0.0, vowelTbYx: 0.0, vowelTbXShift: 0.0,
      vowelTbYShift: 0.0, vowelJawScale: 0.98655, vowelJawShift: 0.0, vowelLipRound: 1.12853,
      vowelRootShift: 0.0, rhoticCurl: 0.9238, f0Decl: 0.195, vowelDurScale: 1.0, endBreath: 0.84, f0Gain: 1.0,
      tractCos9: -0.0454, tractCos10: -0.05972, tractCos11: -0.03942, tractCos12: 0.05343, tractCos13: -0.04177,
      tractCos14: 0.01934, tractCos15: 0.00787, tractCos16: 0.04411, oralMucosa: 0.32, teethNoiseScale: 1.0,
      constrictionNoiseScale: 1.0, fossaAsym: 1.05979, tracheaAreaScale: 1.22808, openSkew: 1.5,
      voicePoleHz: 45.0, phraseRough: 0.05, articZeta: 1.15, sibilantBandScale: 1.0, articSpeed: 1.0,
      overlap: 1.0, velumCoart: 1.04146, tailOq: 0.0, oqDyn: 1.0, vowelSpace: 1.0, breathDyn: 0.0,
      breathSpan: 1.0,
    },
  },
  {
    id: "fc",
    chcvVoiceId: "fc",
    label: "FC \u00b7 Soft Soprano ~234 Hz",
    body: "female",
    f0Hz: 240.69,
    accent: 0.22,
    profile: {
      base: { female: 0.873, child: 0.127 }, name: "FC_Soft High Soprano (~234 Hz)", f0Hz: 240.69, accent: 0.22,
      pharynxScale: 0.95684, oralScale: 0.96655, tracheaScale: 1.16195, nasalScale: 0.9598,
      valleculaScale: 0.61892, nasalCoupling: 1.27925, pharynxWallR: 1.0, oralWallR: 1.0, wallMassScale: 1.0,
      thermalLossScale: 1.0, lipRadiation: 1.35, tracheaRad: 0.18, larynxOffset: 0.0, epilarynx: 0.6,
      rootOffset: 0.0, velumBias: 0.0, tension: 0.40766, brightness: 0.25, breathiness: 0.08, roughness: 0.0,
      oqDelta: 0.0, chinkScale: 0.0, zipperWedgeMs: 0.24, returnFilletMs: 0.095, skew2: 0.66, sheenScale: 0.18,
      tailCreak: 0.06, mucosaR: 0.62, mucosaHz: 650.0, pharynxAreaScale: 0.94635, oralAreaScale: 0.92458,
      lipAreaScale: 1.02353, dpCouple: 0.65, onsetCouple: 0.6, f0PerCm: 0.45, sphenoidScale: 0.53125,
      jawOffset: 0.0, lipProtOffset: 0.0, mucosalLag: 0.01, oralAreaTaper: -0.07904, tbXOffset: 0.0,
      tbYOffset: 0.0, fossaScale: 0.752, fossaAreaScale: 0.67583, jitterFloor: 0.0, shimmerFloor: 0.0,
      glottalNoiseScale: 1.0, posteriorGap: 0.0, sourceDrift: 0.0, effortSharp: 0.4, effortOq: -0.25,
      openAspiration: 0.0, sheenBandScale: 1.0, f0TiltCouple: 0.0, returnJitter: 0.0, tractCos1: -0.05882,
      tractCos2: 0.17813, tractCos3: -0.17043, tractCos4: 0.00834, tractCos5: 0.07923, tractCos6: 0.16913,
      tractCos7: -0.1462, tractCos8: -0.1155, lipBaffle: 0.9192, thermalHz: 2800.0, openAspLow: 0.0,
      vowelTbXx: 1.06037, vowelTbYy: 0.96776, vowelTbXy: 0.0, vowelTbYx: 0.0, vowelTbXShift: 0.0,
      vowelTbYShift: 0.0, vowelJawScale: 0.99771, vowelJawShift: 0.0, vowelLipRound: 0.86412,
      vowelRootShift: 0.0, rhoticCurl: 1.16244, f0Decl: 0.195, vowelDurScale: 1.0, endBreath: 0.84, f0Gain: 1.0,
      tractCos9: -0.04002, tractCos10: -0.05129, tractCos11: 0.13401, tractCos12: -0.11368, tractCos13: 0.09728,
      tractCos14: 0.03992, tractCos15: 0.11819, tractCos16: 0.01304, oralMucosa: 0.32, teethNoiseScale: 1.0,
      constrictionNoiseScale: 1.0, fossaAsym: 1.14943, tracheaAreaScale: 0.91268, openSkew: 1.5,
      voicePoleHz: 45.0, phraseRough: 0.05, articZeta: 1.15, sibilantBandScale: 1.0, articSpeed: 1.0,
      overlap: 1.0, velumCoart: 0.49651, tailOq: 0.0, oqDyn: 1.0, vowelSpace: 1.0, breathDyn: 0.0,
      breathSpan: 1.0,
    },
  },
];

/**
 * Curated Mandarin Chinese pure-physical voice presets (re-calibrated on Phase-4 physics + Prosody-ZH v3.5).
 * Automatically surfaced first and selected by default when the GUI language switches to `zh`.
 */
export const MANDARIN_VOICE_PRESETS: readonly VoicePresetItem[] = [
  {
    id: "zh_qinghe",
    label: "清禾 · 温润女声 ~199 Hz",
    labelEn: "Qinghe · Warm Female ~199 Hz",
    labelJa: "清禾 · 温かな女声 ~199 Hz",
    lang: "zh",
    body: "female",
    f0Hz: 199,
    accent: 1.0,
    profile: {
      base: { female: 1.0, child: 0.06 },
      f0Hz: 199.0,
      oralScale: 0.9676, pharynxScale: 0.9692, larynxOffset: -0.3408, epilarynx: 0.6613,
      oqDelta: -0.1852, sheenScale: 0.1, constrictionNoiseScale: 0.4604, brightness: 0.1468,
      wallMassScale: 0.713, tracheaAreaScale: 1.2929, sibilantBandScale: 1.1854, oralMucosa: 0.8101,
      pharynxWallR: 0.6452, lipRadiation: 1.5135, zipperWedgeMs: 0.2428, returnFilletMs: 0.0773,
      skew2: 0.5764, openSkew: 1.4451, tailOq: -0.1846, oqDyn: 1.6677,
      thermalLossScale: 1.0415, nasalCoupling: 1.0169,
      openAspLow: 0.02, openAspiration: 0.0436, posteriorGap: 0.029, directivityDb: 0.3544,
      chestTilt: -0.099, lipBaffle: 0.3654, subglottalCouple: 0.274, mucosaR: 0.8599,
      pharynxAreaScale: 0.7756, oralAreaTaper: 0.1486,
    },
  },
  {
    id: "zh_suyin",
    label: "素音 · 知性御姐 ~154 Hz",
    labelEn: "Suyin · Calm Alto ~154 Hz",
    labelJa: "素音 · 落ち着いたアルト ~154 Hz",
    lang: "zh",
    body: "female",
    f0Hz: 154,
    accent: 1.0,
    profile: {
      base: { female: 1.0, child: 0.0 },
      f0Hz: 154.0,
      oralScale: 0.98, pharynxScale: 0.995, larynxOffset: -0.39, epilarynx: 0.65,
      oqDelta: -0.155, sheenScale: 0.1, constrictionNoiseScale: 0.4604, brightness: 0.145,
      wallMassScale: 0.713, tracheaAreaScale: 1.2929, sibilantBandScale: 1.1854, oralMucosa: 0.8101,
      pharynxWallR: 0.6452, lipRadiation: 1.5135, zipperWedgeMs: 0.26, returnFilletMs: 0.088,
      skew2: 0.5764, openSkew: 1.4451, tailOq: -0.1846, oqDyn: 1.6677,
      thermalLossScale: 1.0415, nasalCoupling: 1.0169, tracheaRad: 0.20,
      openAspLow: 0.02, openAspiration: 0.0436, posteriorGap: 0.029, directivityDb: 0.3544,
      chestTilt: -0.099, lipBaffle: 0.3654, subglottalCouple: 0.274, mucosaR: 0.8599,
      pharynxAreaScale: 0.7756, oralAreaTaper: 0.1486,
    },
  },
  {
    id: "zh_xinglan",
    label: "星岚 · 清亮少女 ~184 Hz",
    labelEn: "Xinglan · Bright Youth ~184 Hz",
    labelJa: "星嵐 · 澄んだ少女声 ~184 Hz",
    lang: "zh",
    body: "female",
    f0Hz: 184,
    accent: 1.0,
    profile: {
      base: { female: 1.0, child: 0.12 },
      f0Hz: 184.0,
      oralScale: 0.94, pharynxScale: 0.935, larynxOffset: -0.20, epilarynx: 0.67,
      oqDelta: -0.175, sheenScale: 0.1, constrictionNoiseScale: 0.45, brightness: 0.175,
      wallMassScale: 0.713, tracheaAreaScale: 1.2929, sibilantBandScale: 1.1854, oralMucosa: 0.8101,
      pharynxWallR: 0.6452, lipRadiation: 1.5135, zipperWedgeMs: 0.2428, returnFilletMs: 0.0773,
      skew2: 0.5764, openSkew: 1.4451, tailOq: -0.1846, oqDyn: 1.6677,
      thermalLossScale: 0.98, nasalCoupling: 1.0169,
      openAspLow: 0.02, openAspiration: 0.0436, posteriorGap: 0.029, directivityDb: 0.3544,
      chestTilt: -0.099, lipBaffle: 0.3654, subglottalCouple: 0.274, mucosaR: 0.8599,
      pharynxAreaScale: 0.7756, oralAreaTaper: 0.1486,
    },
  },
  {
    id: "zh_chenye",
    label: "沉野 · 醇厚播音 ~105 Hz",
    labelEn: "Chenye · Broadcast Baritone ~105 Hz",
    labelJa: "沉野 · 深みバリトン ~105 Hz",
    lang: "zh",
    body: "male",
    f0Hz: 105,
    accent: 1.0,
    profile: {
      base: { female: 0.0, child: 0.0 },
      f0Hz: 105.0,
      oralScale: 1.001, pharynxScale: 1.0358, larynxOffset: -0.1494, epilarynx: 0.8227,
      oqDelta: -0.1307, sheenScale: 0.5556, constrictionNoiseScale: 0.5648, brightness: 0.2515,
      wallMassScale: 1.017, tracheaAreaScale: 1.3069, sibilantBandScale: 1.0814, oralMucosa: 0.4585,
      pharynxWallR: 0.6968, lipRadiation: 1.4468, zipperWedgeMs: 0.3321, returnFilletMs: 0.123,
      skew2: 0.6463, openSkew: 1.4549, tailOq: -0.0753, oqDyn: 1.4625,
      thermalLossScale: 0.7718, nasalCoupling: 0.9284,
      openAspLow: 0.1625, openAspiration: 0.1065, posteriorGap: 0.0248, directivityDb: 0.6839,
      chestTilt: -0.2219, lipBaffle: 0.6791, subglottalCouple: 0.6348, mucosaR: 0.7161,
      pharynxAreaScale: 0.7758, oralAreaTaper: 0.0351,
    },
  },
  {
    id: "zh_yunzhou",
    label: "云舟 · 朗润青年 ~108 Hz",
    labelEn: "Yunzhou · Clear Tenor ~108 Hz",
    labelJa: "雲舟 · 爽やかテノール ~108 Hz",
    lang: "zh",
    body: "male",
    f0Hz: 108,
    accent: 1.0,
    profile: {
      base: { female: 0.06, child: 0.0 },
      f0Hz: 108.0,
      oralScale: 0.955, pharynxScale: 0.975, larynxOffset: 0.04, epilarynx: 0.79,
      oqDelta: -0.12, sheenScale: 0.45, constrictionNoiseScale: 0.54, brightness: 0.27,
      wallMassScale: 1.017, tracheaAreaScale: 1.3069, sibilantBandScale: 1.0814, oralMucosa: 0.4585,
      pharynxWallR: 0.6968, lipRadiation: 1.4468, zipperWedgeMs: 0.30, returnFilletMs: 0.112,
      skew2: 0.6463, openSkew: 1.4549, tailOq: -0.0753, oqDyn: 1.4625,
      thermalLossScale: 0.7718, nasalCoupling: 0.9284,
      openAspLow: 0.1625, openAspiration: 0.1065, posteriorGap: 0.0248, directivityDb: 0.6839,
      chestTilt: -0.2219, lipBaffle: 0.6791, subglottalCouple: 0.6348, mucosaR: 0.7161,
      pharynxAreaScale: 0.7758, oralAreaTaper: 0.0351,
    },
  },
];

/**
 * Curated Japanese pure-physical voice presets (calibrated on Phase-4 physics + Prosody-JA v2).
 * Automatically surfaced first and selected by default when the GUI language switches to `ja`.
 */
export const JAPANESE_VOICE_PRESETS: readonly VoicePresetItem[] = [
  {
    id: "ja_haruka",
    label: "春香 · 温润女声 ~192 Hz",
    labelEn: "Haruka · Warm Female ~192 Hz",
    labelJa: "春香 · やさしい女声 ~192 Hz",
    lang: "ja",
    body: "female",
    f0Hz: 192,
    accent: 1.0,
    profile: {
      base: { female: 1.0, child: 0.04 },
      f0Hz: 192.0,
      oralScale: 0.9852, pharynxScale: 1.0403, larynxOffset: -0.3302, epilarynx: 0.5331,
      oqDelta: -0.166, sheenScale: 0.4843, constrictionNoiseScale: 0.7754, brightness: 0.3109,
      wallMassScale: 0.8109, tracheaAreaScale: 1.2546, sibilantBandScale: 1.2839, oralMucosa: 0.807,
      pharynxWallR: 0.64, lipRadiation: 1.4676, zipperWedgeMs: 0.2032, returnFilletMs: 0.0519,
      skew2: 0.5616, openSkew: 1.54, tailOq: -0.1699, oqDyn: 1.2924,
      thermalLossScale: 1.1463, nasalCoupling: 0.9455,
      openAspLow: 0.2611, openAspiration: 0.0999, posteriorGap: 0.0338, directivityDb: -0.0733,
      chestTilt: -0.0059, lipBaffle: 0.5911, subglottalCouple: 0.2196, mucosaR: 0.7695,
      pharynxAreaScale: 0.8656, oralAreaTaper: -0.1176,
    },
  },
  {
    id: "ja_aoi",
    label: "葵 · 清亮女声 ~205 Hz",
    labelEn: "Aoi · Clear Soprano ~205 Hz",
    labelJa: "葵 · 澄んだ女声 ~205 Hz",
    lang: "ja",
    body: "female",
    f0Hz: 205,
    accent: 1.0,
    profile: {
      base: { female: 0.96, child: 0.10 },
      f0Hz: 205.0,
      oralScale: 0.945, pharynxScale: 0.985, larynxOffset: -0.18, epilarynx: 0.56,
      oqDelta: -0.155, sheenScale: 0.4843, constrictionNoiseScale: 0.75, brightness: 0.325,
      wallMassScale: 0.8109, tracheaAreaScale: 1.2546, sibilantBandScale: 1.2839, oralMucosa: 0.807,
      pharynxWallR: 0.64, lipRadiation: 1.4676, zipperWedgeMs: 0.2032, returnFilletMs: 0.0519,
      skew2: 0.5616, openSkew: 1.54, tailOq: -0.1699, oqDyn: 1.2924,
      thermalLossScale: 1.08, nasalCoupling: 0.9455,
      openAspLow: 0.2611, openAspiration: 0.0999, posteriorGap: 0.0338, directivityDb: -0.0733,
      chestTilt: -0.0059, lipBaffle: 0.5911, subglottalCouple: 0.2196, mucosaR: 0.7695,
      pharynxAreaScale: 0.8656, oralAreaTaper: -0.1176,
    },
  },
  {
    id: "ja_kenji",
    label: "健司 · 沉稳男声 ~105 Hz",
    labelEn: "Kenji · Calm Baritone ~105 Hz",
    labelJa: "健司 · 落ち着いた男声 ~105 Hz",
    lang: "ja",
    body: "male",
    f0Hz: 105,
    accent: 1.0,
    profile: {
      base: { female: 0.0, child: 0.0 },
      f0Hz: 105.0,
      oralScale: 0.9633, pharynxScale: 1.021, larynxOffset: -0.3876, epilarynx: 0.7428,
      oqDelta: -0.0771, sheenScale: 1.0205, constrictionNoiseScale: 0.9473, brightness: 0.316,
      wallMassScale: 0.9966, tracheaAreaScale: 1.1874, sibilantBandScale: 1.0057, oralMucosa: 0.5337,
      pharynxWallR: 0.64, lipRadiation: 1.2327, zipperWedgeMs: 0.3232, returnFilletMs: 0.0724,
      skew2: 0.6664, openSkew: 1.4564, tailOq: -0.0989, oqDyn: 1.1728,
      thermalLossScale: 0.9102, nasalCoupling: 0.8456,
      openAspLow: 0.0961, openAspiration: 0.1603, posteriorGap: 0.026, directivityDb: 2.3606,
      chestTilt: -0.5288, lipBaffle: 0.5976, subglottalCouple: 0.3566, mucosaR: 0.6366,
      pharynxAreaScale: 0.7464, oralAreaTaper: -0.1326,
    },
  },
  {
    id: "ja_ren",
    label: "莲 · 清爽青年 ~120 Hz",
    labelEn: "Ren · Clear Tenor ~120 Hz",
    labelJa: "蓮 · 爽やかな男声 ~120 Hz",
    lang: "ja",
    body: "male",
    f0Hz: 120,
    accent: 1.0,
    profile: {
      base: { female: 0.14, child: 0.0 },
      f0Hz: 120.0,
      oralScale: 0.935, pharynxScale: 0.975, larynxOffset: -0.18, epilarynx: 0.73,
      oqDelta: -0.08, sheenScale: 0.95, constrictionNoiseScale: 0.90, brightness: 0.32,
      wallMassScale: 0.9966, tracheaAreaScale: 1.1874, sibilantBandScale: 1.0057, oralMucosa: 0.5337,
      pharynxWallR: 0.64, lipRadiation: 1.2327, zipperWedgeMs: 0.30, returnFilletMs: 0.0724,
      skew2: 0.6664, openSkew: 1.4564, tailOq: -0.0989, oqDyn: 1.1728,
      thermalLossScale: 0.9102, nasalCoupling: 0.8456,
      openAspLow: 0.0961, openAspiration: 0.1603, posteriorGap: 0.026, directivityDb: 2.3606,
      chestTilt: -0.5288, lipBaffle: 0.5976, subglottalCouple: 0.3566, mucosaR: 0.6366,
      pharynxAreaScale: 0.7464, oralAreaTaper: -0.1326,
    },
  },
];

export function isMandarinVoicePreset(id: string): boolean {
  return MANDARIN_VOICE_PRESETS.some((p) => p.id === id);
}

export function isJapaneseVoicePreset(id: string): boolean {
  return JAPANESE_VOICE_PRESETS.some((p) => p.id === id);
}

export function isEnglishClonePreset(id: string): boolean {
  return CLONED_VOICE_PRESETS.some((p) => p.id === id);
}

export function defaultMandarinPresetId(body: BodyMix): string {
  return body.female >= 0.5 ? "zh_qinghe" : "zh_chenye";
}

export function defaultJapanesePresetId(body: BodyMix): string {
  return body.female >= 0.5 ? "ja_haruka" : "ja_kenji";
}

export const DEFAULT_ENGLISH_PRESET_ID = "fa";

export function defaultEnglishPresetId(body: BodyMix): string {
  return body.female >= 0.5 ? "fa" : "mf";
}

/** Scale a preset's nominal pitch smoothly as the user moves its body across the M/F/Child triangle. */
export function morphedPresetF0(preset: VoicePresetItem, body: BodyMix): number {
  const baseF0 = speakingF0(presetBodyMix(preset));
  const ratio = baseF0 > 0 ? speakingF0(body) / baseF0 : 1;
  return Math.round(clamp(preset.f0Hz * ratio, 60, 340) * 10) / 10;
}

const CUSTOM_STORAGE_KEY = "chimera:custom-voices:v1";
const customListeners = new Set<() => void>();
let customCache: VoicePresetItem[] | null = null;
const builtinTweaksMap = new Map<string, VoiceTweaks>();

export function setBuiltinVoiceTweaks(id: string, tweaks: VoiceTweaks): void {
  const isZero = Math.abs(tweaks.vtl) < 1e-4 && Math.abs(tweaks.brightness) < 1e-4 && Math.abs(tweaks.breathiness) < 1e-4;
  if (isZero) builtinTweaksMap.delete(id);
  else builtinTweaksMap.set(id, { ...tweaks });
  for (const fn of customListeners) fn();
}

function readStorage(): VoicePresetItem[] {
  if (customCache) return customCache;
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(CUSTOM_STORAGE_KEY) : null;
    if (!raw) {
      customCache = [];
      return customCache;
    }
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      customCache = [];
      return customCache;
    }
    customCache = parsed
      .filter((x): x is VoicePresetItem => Boolean(x && typeof x.id === "string" && typeof x.label === "string" && x.profile && typeof x.profile === "object"))
      .map((x) => ({ ...x, custom: true }));
    return customCache;
  } catch {
    customCache = [];
    return customCache;
  }
}

function writeStorage(list: VoicePresetItem[]): void {
  customCache = list;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(CUSTOM_STORAGE_KEY, JSON.stringify(list));
    }
  } catch {
    // ignore quota / unavailable storage
  }
  for (const fn of customListeners) fn();
}

export function getCustomVoicePresets(): readonly VoicePresetItem[] {
  return readStorage();
}

export function addCustomVoicePreset(item: VoicePresetItem): VoicePresetItem {
  const clean: VoicePresetItem = {
    ...item,
    baseProfile: item.baseProfile ?? { ...item.profile },
    tweaks: item.tweaks ?? { ...DEFAULT_VOICE_TWEAKS },
    custom: true,
  };
  const next = [clean, ...readStorage().filter((p) => p.id !== clean.id)].slice(0, 24);
  writeStorage(next);
  return clean;
}

export function updateCustomVoicePreset(id: string, patch: Partial<VoicePresetItem>): VoicePresetItem | undefined {
  const cur = readStorage();
  const idx = cur.findIndex((p) => p.id === id);
  if (idx < 0) return undefined;
  const updated: VoicePresetItem = {
    ...cur[idx],
    ...patch,
    id: cur[idx].id,
    baseProfile: cur[idx].baseProfile ?? { ...cur[idx].profile },
    custom: true,
  };
  const next = cur.slice();
  next[idx] = updated;
  writeStorage(next);
  return updated;
}

export function removeCustomVoicePreset(id: string): void {
  const cur = readStorage();
  const next = cur.filter((p) => p.id !== id);
  if (next.length !== cur.length) writeStorage(next);
}

export function subscribeCustomVoices(fn: () => void): () => void {
  customListeners.add(fn);
  return () => customListeners.delete(fn);
}

export function voicePresetById(id: string): VoicePresetItem | undefined {
  const builtin =
    CLONED_VOICE_PRESETS.find((p) => p.id === id) ??
    MANDARIN_VOICE_PRESETS.find((p) => p.id === id) ??
    JAPANESE_VOICE_PRESETS.find((p) => p.id === id);
  if (builtin) {
    const tw = builtinTweaksMap.get(id);
    if (!tw) return builtin;
    return { ...builtin, baseProfile: builtin.profile, tweaks: tw, profile: applyVoiceTweaks(builtin.profile, tw) };
  }
  return readStorage().find((p) => p.id === id);
}

/** Parse a local `.voice.json` VoiceProfile file into a custom VoicePresetItem (works 100% offline). */
export function parseVoiceProfileJson(raw: string, fallbackName = "Imported"): VoicePresetItem {
  const obj = JSON.parse(raw) as Record<string, unknown>;
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
    throw new Error("Invalid VoiceProfile JSON");
  }
  let body: BodyName;
  if (obj.base && typeof obj.base === "object" && !Array.isArray(obj.base)) {
    const bm = obj.base as Record<string, unknown>;
    const f = typeof bm.female === "number" && Number.isFinite(bm.female) ? clamp(bm.female, 0, 1) : 0;
    const c = typeof bm.child === "number" && Number.isFinite(bm.child) ? clamp(bm.child, 0, 1) : 0;
    body = nearestBody({ female: f, child: c });
  } else {
    const baseRaw = String(obj.base ?? "female").toLowerCase();
    body = baseRaw === "male" ? "male" : baseRaw === "child" ? "child" : "female";
  }
  const f0Hz = typeof obj.f0Hz === "number" && Number.isFinite(obj.f0Hz) ? obj.f0Hz : body === "male" ? 118 : 195;
  const accent = typeof obj.accent === "number" && Number.isFinite(obj.accent) ? obj.accent : 0.22;
  const rawName = (typeof obj.name === "string" && obj.name.trim()) || fallbackName.replace(/\.voice\.json$|\.json$/i, "") || "Imported";
  const slug = rawName.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "voice";
  return {
    id: `custom_${slug}_${Date.now() % 100000}`,
    label: `${rawName} · ${body[0].toUpperCase()} ~${Math.round(f0Hz)} Hz`,
    body,
    f0Hz,
    accent,
    profile: obj as VoiceProfile,
    custom: true,
  };
}

export interface CloneAudioClip {
  blob: Blob;
  filename: string;
}

export interface CloneAudioOptions {
  filename?: string;
  mode?: "fast" | "refine";
  sex?: "auto" | "male" | "female";
  name?: string;
  asyncRefine?: boolean;
}

export interface CloneAudioResult {
  preset: VoicePresetItem;
  durationSec: number;
  elapsedSec: number;
  clipCount: number;
  mode: string;
  chcvRefining?: boolean;
  diag?: CloneDiagnostics;
}

/** Build a compact single-line physical acoustic & similarity summary for a cloned voice preset. */
export function formatCloneDiagnostics(
  preset: VoicePresetItem,
  meta?: { durationSec?: number; elapsedSec?: number },
): string {
  const d = preset.diag ?? {};
  const p = preset.profile;
  const sexTag = (d.sex ?? (preset.body === "female" ? "female" : "male")) === "female" ? "F" : "M";
  const f0Val = d.f0Hz ?? p.f0Hz ?? preset.f0Hz;
  const ph = d.pharynxScale ?? p.pharynxScale;
  const or = d.oralScale ?? p.oralScale;
  const vtl = d.vtlScale ?? (ph && or ? 0.5 * (ph + or) : ph ?? or);
  const parts: string[] = [`Sex ${sexTag}`, `F0 ${Math.round(f0Val)} Hz`];
  if (typeof vtl === "number" && Number.isFinite(vtl)) {
    const sub =
      typeof ph === "number" && typeof or === "number" ? ` (Ph ${ph.toFixed(2)} / Or ${or.toFixed(2)})` : "";
    parts.push(`VTL ${vtl.toFixed(2)}×${sub}`);
  }
  if (typeof d.f1ShiftPct === "number" && typeof d.f2ShiftPct === "number" && typeof d.f3ShiftPct === "number") {
    const fmtPct = (v: number) => `${v >= 0 ? "+" : ""}${Math.round(v)}%`;
    parts.push(`ΔF1-3 ${fmtPct(d.f1ShiftPct)}/${fmtPct(d.f2ShiftPct)}/${fmtPct(d.f3ShiftPct)}`);
  } else if (typeof d.f1Hz === "number" && typeof d.f2Hz === "number" && typeof d.f3Hz === "number") {
    parts.push(`F1-3 ${Math.round(d.f1Hz)}/${Math.round(d.f2Hz)}/${Math.round(d.f3Hz)} Hz`);
  }
  if (typeof p.base === "object" && p.base !== null) {
    const fw = typeof p.base.female === "number" ? p.base.female : 0;
    const cw = typeof p.base.child === "number" ? p.base.child : 0;
    const mParts = [`F=${fw.toFixed(2)}`];
    if (cw > 0.01) mParts.push(`C=${cw.toFixed(2)}`);
    parts.push(`Mix ${mParts.join("/")}`);
  }
  if (p.phoneShift && typeof p.phoneShift === "object") {
    const nPs = Object.keys(p.phoneShift).length;
    if (nPs > 0) parts.push(`PS ${nPs}`);
  }
  if (typeof p.oqDelta === "number" && Number.isFinite(p.oqDelta)) {
    parts.push(`OQ ${p.oqDelta >= 0 ? "+" : ""}${p.oqDelta.toFixed(2)}`);
  }
  if (typeof d.hnrDb === "number" && Number.isFinite(d.hnrDb)) {
    parts.push(`HNR ${d.hnrDb.toFixed(1)} dB`);
  }
  const ec2 = d.meas_ec2_cos ?? d.pred_ec2_cos;
  const sv = d.meas_sv_cos ?? d.pred_sv_cos;
  const utm = d.meas_utmos ?? d.pred_utmos;
  if (typeof ec2 === "number" && Number.isFinite(ec2) && ec2 !== 0) parts.push(`EC2 ${ec2.toFixed(3)}`);
  if (typeof sv === "number" && Number.isFinite(sv) && sv !== 0) parts.push(`SV ${sv.toFixed(3)}`);
  if (typeof utm === "number" && Number.isFinite(utm) && utm > 0) parts.push(`UTMOS ${utm.toFixed(2)}`);
  if (typeof d.speakingRate === "number" && Number.isFinite(d.speakingRate)) {
    parts.push(`Rate ${d.speakingRate.toFixed(2)}×`);
  }
  if (typeof d.clipCount === "number" && d.clipCount > 1) {
    parts.push(`${d.clipCount} clips`);
  }
  if (typeof meta?.elapsedSec === "number" && meta.elapsedSec > 0) parts.push(`${meta.elapsedSec.toFixed(1)}s`);
  if (d.method) parts.push(d.method);
  if (d.chcvV7 || d.chcvVersion === "chcv8") {
    const tag =
      d.chcvVersion === "chcv8"
        ? "CHCV8-Crown24k"
        : d.chcvVersion === "v9"
          ? "CHCV-v9"
          : d.chcvVersion === "v8"
            ? "CHCV-v8"
            : "CHCV-v7";
    parts.push(d.chcvRefining ? `${tag}(zs→tta…)` : `${tag}(${d.chcvMode ?? "zs"})`);
  }
  if (d.channelNote && d.channelNote !== "clean") parts.push(`ch:${d.channelNote}`);
  return parts.join(" · ");
}

function bytesToBase64(bytes: Uint8Array): string {
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

/** Invert 1–6 reference audio clips into a pure-physical VoiceProfile via `/api/voice-clone/clone`. */
export async function cloneVoiceFromClips(
  clips: readonly CloneAudioClip[],
  opts: CloneAudioOptions = {},
): Promise<CloneAudioResult> {
  if (!clips.length) throw new Error("No audio clips selected");
  const encoded = await Promise.all(
    clips.slice(0, 6).map(async (c) => ({
      audioBase64: bytesToBase64(new Uint8Array(await c.blob.arrayBuffer())),
      filename: c.filename || "voice.wav",
    })),
  );
  const bodyPayload =
    encoded.length === 1
      ? {
          audioBase64: encoded[0].audioBase64,
          filename: opts.filename ?? encoded[0].filename,
          mode: opts.mode ?? "refine",
          sex: opts.sex ?? "auto",
          name: opts.name ?? "",
          asyncRefine: Boolean(opts.asyncRefine),
        }
      : {
          clips: encoded,
          filename: opts.filename ?? encoded[0].filename,
          mode: opts.mode ?? "refine",
          sex: opts.sex ?? "auto",
          name: opts.name ?? "",
          asyncRefine: Boolean(opts.asyncRefine),
        };
  const res = await fetch("/api/voice-clone/clone", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(bodyPayload),
  });
  let data: Record<string, unknown> = {};
  try {
    data = (await res.json()) as Record<string, unknown>;
  } catch {
    // fall through to status error
  }
  if (!res.ok || !data.ok || !data.profile) {
    const msg = typeof data.error === "string" ? data.error : `Voice clone server unavailable (HTTP ${res.status})`;
    throw new Error(msg);
  }
  const bodyRaw = String(data.body ?? "female").toLowerCase();
  const body: BodyName = bodyRaw === "male" ? "male" : bodyRaw === "child" ? "child" : "female";
  const diag =
    data.diag && typeof data.diag === "object" && !Array.isArray(data.diag)
      ? (data.diag as CloneDiagnostics)
      : undefined;
  const speakingRateRaw = Number(data.speakingRate ?? diag?.speakingRate);
  const speakingRate = Number.isFinite(speakingRateRaw) && speakingRateRaw >= 0.65 && speakingRateRaw <= 1.35 ? speakingRateRaw : undefined;
  const prof = data.profile as VoiceProfile;
  const preset: VoicePresetItem = {
    id: String(data.id ?? `custom_${Date.now()}`),
    label: String(data.label ?? "Custom Voice"),
    body,
    f0Hz: Number(data.f0Hz ?? (body === "male" ? 118 : 195)),
    accent: Number(data.accent ?? 0.22),
    rate: speakingRate,
    profile: prof,
    baseProfile: { ...prof },
    tweaks: { ...DEFAULT_VOICE_TWEAKS },
    custom: true,
    chcvVoiceId: typeof data.chcvVoiceId === "string" && data.chcvVoiceId ? data.chcvVoiceId : undefined,
    diag,
  };
  return {
    preset,
    durationSec: Number(data.durationSec ?? 0),
    elapsedSec: Number(data.elapsedSec ?? 0),
    clipCount: Number(data.clipCount ?? encoded.length),
    mode: String(data.mode ?? opts.mode ?? "refine"),
    chcvRefining: Boolean(data.chcvRefining),
    diag,
  };
}

/** Invert a single reference audio clip into a pure-physical VoiceProfile via `/api/voice-clone/clone`. */
export async function cloneVoiceFromAudio(audio: Blob, opts: CloneAudioOptions = {}): Promise<CloneAudioResult> {
  return cloneVoiceFromClips([{ blob: audio, filename: opts.filename ?? "voice.wav" }], opts);
}

function base64ToArrayBuffer(b64: string): ArrayBuffer {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

export interface SpeakChcv8Result {
  wavBytes: ArrayBuffer;
  durationSec: number;
  mode: string;
  latencyMs: number;
}

/** Synthesize English speech using an enrolled CHCV8 cloned voice via `/api/voice-clone/speak-chcv8`. */
export async function speakChcv8Voice(
  params: {
    voiceId: string;
    text: string;
    f0Hz?: number;
    rate?: number;
    emotion?: string;
    emotionIntensity?: number;
  },
  signal?: AbortSignal,
): Promise<SpeakChcv8Result> {
  const res = await fetch("/api/voice-clone/speak-chcv8", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  let data: Record<string, unknown> = {};
  try {
    data = (await res.json()) as Record<string, unknown>;
  } catch {
    // ignore parse failure
  }
  if (!res.ok || !data.ok || typeof data.audioBase64 !== "string") {
    throw new Error(typeof data.error === "string" ? data.error : `CHCV8 speak failed (HTTP ${res.status})`);
  }
  return {
    wavBytes: base64ToArrayBuffer(data.audioBase64),
    durationSec: Number(data.durationSec ?? 0),
    mode: String(data.mode ?? "zs"),
    latencyMs: Number(data.latencyMs ?? 0),
  };
}

/** Poll async Dual-SV TTA refinement status for a CHCV8 cloned voice. */
export async function pollChcv8CloneStatus(voiceId: string): Promise<{
  ok: boolean;
  refining: boolean;
  diag?: CloneDiagnostics;
  error?: string;
}> {
  const res = await fetch(`/api/voice-clone/clone-status?voiceId=${encodeURIComponent(voiceId)}`, {
    cache: "no-store",
  });
  if (!res.ok) return { ok: false, refining: false };
  const data = (await res.json()) as Record<string, unknown>;
  return {
    ok: Boolean(data.ok),
    refining: Boolean(data.refining),
    diag: data.diag && typeof data.diag === "object" ? (data.diag as CloneDiagnostics) : undefined,
    error: typeof data.error === "string" ? data.error : undefined,
  };
}

/** Best-effort delete a CHCV8 speaker pack from the local voice-clone server. */
export async function deleteChcv8Voice(voiceId: string): Promise<void> {
  try {
    await fetch("/api/voice-clone/delete-voice", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ voiceId }),
    });
  } catch {
    // ignore offline backend
  }
}
