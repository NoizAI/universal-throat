/**
 * Optional pure-physical cloned speaker presets (Chassis v8: 87-slot VoiceProfile +
 * 16-mode epilarynx-unlocked cosine tract + asymmetric double piriform fossa + subglottal trachea area +
 * LF openSkew + voicePoleHz + phraseRough + oqDyn/tailOq phrase-tail glottal convergence +
 * vowelSpace & breathDyn/breathSpan dynamic pressure contour + 2x2 vowel-space affine, initialized by
 * zero-real-audio 3-Member Surrogate v8 + Encoder v8 and refined on 48 kHz TSP studio voices:
 * unified `cloned_bal` set across 36 unseen sentences: ECAPA2 0.3230 / 6-Spk ID 97.2% (35/36),
 * WavLM-SV 0.8103 / ID 80.6%, DTW Mel 10.67 dB, UTMOS 3.571, Whisper WER 9.76%)
 * while keeping default voices bit-identical.
 */
import type { VoiceProfile, VowelAffine } from "../wasm/types.ts";
import type { BodyName } from "../worklet/protocol.ts";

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
  body: BodyName;
  f0Hz: number;
  accent: number;
  rate?: number;
  profile: VoiceProfile;
  baseProfile?: VoiceProfile;
  tweaks?: VoiceTweaks;
  custom?: boolean;
  diag?: CloneDiagnostics;
}

export interface ProfilePlanExtras {
  vowelAffine?: VowelAffine;
  phoneShift?: Record<string, Record<string, number>>;
  f0Decl?: number;
  vowelDurScale?: number;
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
  const endBreath = finite(p.endBreath, 0.62, 1.05);
  const f0Gain = finite(p.f0Gain, 0.6, 1.75);
  const articSpeed = finite(p.articSpeed, 0.72, 1.42);
  const overlap = finite(p.overlap, 0.75, 1.3);
  const velumCoart = finite(p.velumCoart, 0.0, 2.2);
  const vowelSpace = finite(p.vowelSpace, 0.7, 1.45);
  const breathDyn = finite(p.breathDyn, 0.0, 0.3);
  const breathSpan = finite(p.breathSpan, 0.55, 2.2);
  if (f0Decl !== undefined) out.f0Decl = f0Decl;
  if (vowelDurScale !== undefined) out.vowelDurScale = vowelDurScale;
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
    label: "ML · Deep Baritone ~83 Hz",
    body: "male",
    f0Hz: 89.52,
    accent: 0.22,
    profile: {
      base: "male", name: "ML_Deep Baritone (~83 Hz)", f0Hz: 89.52, accent: 0.22, pharynxScale: 1.15,
      oralScale: 1.03155, tracheaScale: 1.08801, nasalScale: 1.09203, valleculaScale: 1.74657,
      nasalCoupling: 1.26389, pharynxWallR: 0.82212, oralWallR: 0.83781, wallMassScale: 1.22802,
      thermalLossScale: 1.08849, lipRadiation: 1.13157, tracheaRad: 0.20598, larynxOffset: 0.09067,
      epilarynx: 0.71081, rootOffset: -0.05841, velumBias: 0.0, tension: 0.64935, brightness: 0.23607,
      breathiness: 0.09792, roughness: 0.0, oqDelta: -0.04895, chinkScale: 0.17719, zipperWedgeMs: 0.14253,
      returnFilletMs: 0.07184, skew2: 0.74796, sheenScale: 0.90649, tailCreak: 0.16407, mucosaR: 1.09136,
      mucosaHz: 889.0075, pharynxAreaScale: 0.91208, oralAreaScale: 1.0849, lipAreaScale: 1.17594, dpCouple: 0.95661,
      onsetCouple: 0.60563, f0PerCm: 0.60308, sphenoidScale: 0.2351, jawOffset: 0.0, lipProtOffset: 0.0,
      mucosalLag: 0.0134, oralAreaTaper: 0.12752, tbXOffset: 0.0, tbYOffset: 0.0, fossaScale: 0.93281,
      fossaAreaScale: 1.86677, jitterFloor: 2e-05, shimmerFloor: 0.02162, glottalNoiseScale: 0.96135,
      posteriorGap: 0.04476, sourceDrift: 0.04587, effortSharp: 0.50116, effortOq: -0.13118, openAspiration: 1.42279,
      sheenBandScale: 0.93921, f0TiltCouple: 0.32288, returnJitter: 0.16169, tractCos1: 0.00822, tractCos2: 0.09045,
      tractCos3: -0.01664, tractCos4: 0.02092, tractCos5: -0.16441, tractCos6: 0.16857, tractCos7: 0.21667,
      tractCos8: -0.16905, lipBaffle: 0.99856, thermalHz: 2866.36604, openAspLow: 0.18748, vowelTbXx: 1.26362,
      vowelTbYy: 0.78729, vowelTbXy: -0.01453, vowelTbYx: -0.09935, vowelTbXShift: -0.05096, vowelTbYShift: -0.17152,
      vowelJawScale: 0.93943, vowelJawShift: 0.0, vowelLipRound: 0.98504, vowelRootShift: 0.0, rhoticCurl: 1.05181,
      f0Decl: 0.24678, vowelDurScale: 0.99429, endBreath: 0.9104, f0Gain: 1.49208, tractCos9: -0.01411,
      tractCos10: 0.03458, tractCos11: -0.0019, tractCos12: 0.03207, tractCos13: -0.03592, tractCos14: 0.06125,
      tractCos15: 0.11691, tractCos16: -0.10439, oralMucosa: 0.47178, teethNoiseScale: 1.01398,
      constrictionNoiseScale: 1.02734, fossaAsym: 0.94058, tracheaAreaScale: 0.65722, openSkew: 0.96606,
      voicePoleHz: 55.49048, phraseRough: 0.08763, articZeta: 1.28803, sibilantBandScale: 0.96145,
      articSpeed: 1.04855, overlap: 0.94476, velumCoart: 1.00365, tailOq: -0.17506, oqDyn: 1.25476,
      vowelSpace: 1.0655, breathDyn: 0.10384, breathSpan: 1.39808,
    },
  },
  {
    id: "mf",
    label: "MF · Warm Male ~114 Hz",
    body: "male",
    f0Hz: 126.44,
    accent: 0.22,
    profile: {
      base: "male", name: "MF_Warm Dark Male (~114 Hz)", f0Hz: 126.44, accent: 0.22, pharynxScale: 0.95453,
      oralScale: 1.03529, tracheaScale: 1.08121, nasalScale: 1.06926, valleculaScale: 0.6347, nasalCoupling: 1.31217,
      pharynxWallR: 1.20706, oralWallR: 1.50279, wallMassScale: 1.27628, thermalLossScale: 0.87876,
      lipRadiation: 1.60952, tracheaRad: 0.19514, larynxOffset: 0.06274, epilarynx: 0.80862, rootOffset: -0.02814,
      velumBias: 0.0, tension: 0.66916, brightness: 0.21733, breathiness: 0.09502, roughness: 0.0, oqDelta: -0.07787,
      chinkScale: 0.07397, zipperWedgeMs: 0.17329, returnFilletMs: 0.0847, skew2: 0.76082, sheenScale: 0.76803,
      tailCreak: 0.41468, mucosaR: 0.78819, mucosaHz: 637.5827, pharynxAreaScale: 0.92252, oralAreaScale: 0.97805,
      lipAreaScale: 0.92055, dpCouple: 0.6425, onsetCouple: 1.03256, f0PerCm: 0.54156, sphenoidScale: 1.73107,
      jawOffset: 0.0, lipProtOffset: 0.0, mucosalLag: -0.01273, oralAreaTaper: 0.15267, tbXOffset: 0.0,
      tbYOffset: 0.0, fossaScale: 1.21058, fossaAreaScale: 0.60909, jitterFloor: 0.00456, shimmerFloor: 0.0,
      glottalNoiseScale: 1.0705, posteriorGap: 0.0179, sourceDrift: 0.02938, effortSharp: 0.59619,
      effortOq: -0.14953, openAspiration: 1.6695, sheenBandScale: 1.10303, f0TiltCouple: -0.30195,
      returnJitter: 0.06514, tractCos1: 0.14171, tractCos2: 0.06478, tractCos3: 0.11699, tractCos4: 0.197,
      tractCos5: -0.14817, tractCos6: 0.11072, tractCos7: -0.18063, tractCos8: -0.15562, lipBaffle: 0.62919,
      thermalHz: 1398.28198, openAspLow: 0.06909, vowelTbXx: 0.79789, vowelTbYy: 0.8716, vowelTbXy: -0.17235,
      vowelTbYx: -0.10349, vowelTbXShift: -0.07626, vowelTbYShift: -0.16313, vowelJawScale: 0.96539,
      vowelJawShift: 0.0, vowelLipRound: 1.09704, vowelRootShift: 0.0, rhoticCurl: 0.87976, f0Decl: 0.28504,
      vowelDurScale: 0.98896, endBreath: 0.86945, f0Gain: 1.43041, tractCos9: 0.12617, tractCos10: -0.13214,
      tractCos11: 0.13134, tractCos12: -0.21865, tractCos13: -0.08675, tractCos14: -0.03463, tractCos15: 0.10184,
      tractCos16: -0.05659, oralMucosa: 0.02583, teethNoiseScale: 0.81981, constrictionNoiseScale: 1.1997,
      fossaAsym: 0.81875, tracheaAreaScale: 0.71941, openSkew: 0.75426, voicePoleHz: 33.54666, phraseRough: 0.18158,
      articZeta: 1.22681, sibilantBandScale: 0.9043, articSpeed: 0.90543, overlap: 0.90474, velumCoart: 0.66299,
      tailOq: -0.13814, oqDyn: 1.15676, vowelSpace: 1.14846, breathDyn: 0.07895, breathSpan: 1.39255,
    },
  },
  {
    id: "mh",
    label: "MH · Bright Tenor ~137 Hz",
    body: "male",
    f0Hz: 137.58,
    accent: 0.22,
    profile: {
      base: "male", name: "MH_Bright Tenor (~137 Hz)", f0Hz: 137.58, accent: 0.22, pharynxScale: 1.03827,
      oralScale: 0.94233, tracheaScale: 1.21033, nasalScale: 0.85072, valleculaScale: 1.42316,
      nasalCoupling: 1.31695, pharynxWallR: 0.67405, oralWallR: 0.92492, wallMassScale: 1.24046,
      thermalLossScale: 1.20583, lipRadiation: 1.44635, tracheaRad: 0.18012, larynxOffset: -0.05235,
      epilarynx: 0.77921, rootOffset: -0.12358, velumBias: 0.0, tension: 0.60947, brightness: 0.22058,
      breathiness: 0.09357, roughness: 0.0, oqDelta: 0.0475, chinkScale: 0.0, zipperWedgeMs: 0.22245,
      returnFilletMs: 0.07172, skew2: 0.69686, sheenScale: 0.96277, tailCreak: 0.31152, mucosaR: 1.22105,
      mucosaHz: 670.73801, pharynxAreaScale: 0.86914, oralAreaScale: 0.92047, lipAreaScale: 1.03512,
      dpCouple: 0.7558, onsetCouple: 0.94263, f0PerCm: 0.27925, sphenoidScale: 0.83855, jawOffset: 0.0,
      lipProtOffset: 0.0, mucosalLag: 0.01008, oralAreaTaper: 0.03805, tbXOffset: 0.0, tbYOffset: 0.0,
      fossaScale: 0.83701, fossaAreaScale: 1.50364, jitterFloor: 0.00243, shimmerFloor: 0.0137,
      glottalNoiseScale: 1.06907, posteriorGap: 0.00505, sourceDrift: 0.02528, effortSharp: 0.41238,
      effortOq: 0.03289, openAspiration: 1.3383, sheenBandScale: 1.22062, f0TiltCouple: 0.02591,
      returnJitter: 0.04825, tractCos1: -0.08457, tractCos2: -0.09826, tractCos3: -0.03606, tractCos4: 0.0271,
      tractCos5: -0.20327, tractCos6: 0.14312, tractCos7: -0.011, tractCos8: 0.00912, lipBaffle: 0.71451,
      thermalHz: 1656.20741, openAspLow: 0.31799, vowelTbXx: 0.93745, vowelTbYy: 0.90675, vowelTbXy: -0.00753,
      vowelTbYx: 0.10266, vowelTbXShift: -0.19583, vowelTbYShift: -0.16171, vowelJawScale: 1.17751,
      vowelJawShift: 0.0, vowelLipRound: 1.12583, vowelRootShift: 0.0, rhoticCurl: 0.69988, f0Decl: 0.26813,
      vowelDurScale: 0.90368, endBreath: 0.94405, f0Gain: 1.08133, tractCos9: 0.22807, tractCos10: -0.04077,
      tractCos11: 0.07518, tractCos12: -0.0543, tractCos13: -0.04835, tractCos14: 0.03324, tractCos15: -0.03532,
      tractCos16: -0.02996, oralMucosa: 0.39199, teethNoiseScale: 1.02672, constrictionNoiseScale: 1.13576,
      fossaAsym: 0.98158, tracheaAreaScale: 1.09291, openSkew: 1.22958, voicePoleHz: 43.22221, phraseRough: 0.21614,
      articZeta: 1.19903, sibilantBandScale: 1.16014, articSpeed: 0.91412, overlap: 0.94481, velumCoart: 1.38977,
      tailOq: -0.11551, oqDyn: 1.01706, vowelSpace: 0.9993, breathDyn: 0.02998, breathSpan: 1.36523,
    },
  },
  {
    id: "fi",
    label: "FI · Low Alto ~160 Hz",
    body: "female",
    f0Hz: 176.15,
    accent: 0.22,
    profile: {
      base: "female", name: "FI_Low Alto (~160 Hz)", f0Hz: 176.15, accent: 0.22, pharynxScale: 1.02328,
      oralScale: 1.12131, tracheaScale: 0.99953, nasalScale: 0.87486, valleculaScale: 0.54896,
      nasalCoupling: 1.30281, pharynxWallR: 0.76024, oralWallR: 1.52991, wallMassScale: 1.07827,
      thermalLossScale: 1.24189, lipRadiation: 1.32873, tracheaRad: 0.15614, larynxOffset: 0.0597, epilarynx: 0.8058,
      rootOffset: -0.07983, velumBias: 0.0, tension: 0.56093, brightness: 0.22527, breathiness: 0.07959,
      roughness: 0.0, oqDelta: -0.08805, chinkScale: 0.00955, zipperWedgeMs: 0.17808, returnFilletMs: 0.09516,
      skew2: 0.68531, sheenScale: 0.92851, tailCreak: 0.41336, mucosaR: 1.08542, mucosaHz: 573.2447,
      pharynxAreaScale: 0.89819, oralAreaScale: 1.07616, lipAreaScale: 1.01605, dpCouple: 1.11621,
      onsetCouple: 1.03978, f0PerCm: 0.61349, sphenoidScale: 0.849, jawOffset: 0.0, lipProtOffset: 0.0,
      mucosalLag: 0.00778, oralAreaTaper: 0.10704, tbXOffset: 0.0, tbYOffset: 0.0, fossaScale: 1.13011,
      fossaAreaScale: 0.50209, jitterFloor: 0.0, shimmerFloor: 0.02412, glottalNoiseScale: 0.7166,
      posteriorGap: 0.00386, sourceDrift: 0.00199, effortSharp: 0.73273, effortOq: -0.09728, openAspiration: 0.0,
      sheenBandScale: 0.79487, f0TiltCouple: 0.08987, returnJitter: 0.01273, tractCos1: 0.04501, tractCos2: 0.19862,
      tractCos3: -0.22757, tractCos4: 0.19378, tractCos5: 0.16432, tractCos6: 0.21012, tractCos7: 0.18715,
      tractCos8: -0.11341, lipBaffle: 0.74578, thermalHz: 2948.9343, openAspLow: 0.0, vowelTbXx: 0.94212,
      vowelTbYy: 0.83236, vowelTbXy: 0.18786, vowelTbYx: -0.20673, vowelTbXShift: -0.09342, vowelTbYShift: -0.12892,
      vowelJawScale: 0.91014, vowelJawShift: 0.0, vowelLipRound: 0.89102, vowelRootShift: 0.0, rhoticCurl: 0.82149,
      f0Decl: 0.27568, vowelDurScale: 0.93059, endBreath: 0.78874, f0Gain: 1.4556, tractCos9: -0.17681,
      tractCos10: -0.07444, tractCos11: 0.06193, tractCos12: -0.19442, tractCos13: -0.09913, tractCos14: 0.00529,
      tractCos15: -0.17613, tractCos16: 0.03603, oralMucosa: 0.0, teethNoiseScale: 0.71815,
      constrictionNoiseScale: 0.99283, fossaAsym: 0.94589, tracheaAreaScale: 0.73774, openSkew: 0.86428,
      voicePoleHz: 51.97878, phraseRough: 0.16939, articZeta: 1.17443, sibilantBandScale: 1.11648, articSpeed: 1.033,
      overlap: 0.93584, velumCoart: 1.68716, tailOq: -0.13022, oqDyn: 1.55074, vowelSpace: 0.97537,
      breathDyn: 0.02032, breathSpan: 1.34105,
    },
  },
  {
    id: "fa",
    label: "FA · Bright Female ~188 Hz",
    body: "female",
    f0Hz: 175.5,
    accent: 0.22,
    profile: {
      base: "female", name: "FA_Bright Crisp Female (~188 Hz)", f0Hz: 175.5, accent: 0.22, pharynxScale: 1.04132,
      oralScale: 0.98723, tracheaScale: 1.17405, nasalScale: 1.1334, valleculaScale: 1.53726, nasalCoupling: 0.77191,
      pharynxWallR: 0.74793, oralWallR: 0.88567, wallMassScale: 1.1648, thermalLossScale: 0.9476,
      lipRadiation: 1.57071, tracheaRad: 0.14301, larynxOffset: -0.00299, epilarynx: 0.88173, rootOffset: -0.01725,
      velumBias: 0.0, tension: 0.55471, brightness: 0.26914, breathiness: 0.09161, roughness: 0.0, oqDelta: -0.0022,
      chinkScale: 0.2049, zipperWedgeMs: 0.15883, returnFilletMs: 0.14961, skew2: 0.67068, sheenScale: 0.36304,
      tailCreak: 0.38284, mucosaR: 0.69025, mucosaHz: 518.00127, pharynxAreaScale: 0.80297, oralAreaScale: 0.9345,
      lipAreaScale: 1.17993, dpCouple: 0.08368, onsetCouple: 1.05492, f0PerCm: 0.45201, sphenoidScale: 0.25978,
      jawOffset: 0.0, lipProtOffset: 0.0, mucosalLag: -0.00245, oralAreaTaper: 0.04466, tbXOffset: 0.0,
      tbYOffset: 0.0, fossaScale: 0.82691, fossaAreaScale: 1.01282, jitterFloor: 0.00362, shimmerFloor: 0.00758,
      glottalNoiseScale: 0.95644, posteriorGap: 0.01514, sourceDrift: 0.00762, effortSharp: 0.50772,
      effortOq: -0.05408, openAspiration: 0.0, sheenBandScale: 0.8851, f0TiltCouple: -0.20834, returnJitter: 0.0,
      tractCos1: 0.20511, tractCos2: 0.19854, tractCos3: -0.00177, tractCos4: -0.0655, tractCos5: 0.12028,
      tractCos6: 0.22036, tractCos7: 0.2303, tractCos8: -0.13443, lipBaffle: 0.75003, thermalHz: 4245.8488,
      openAspLow: 0.26081, vowelTbXx: 1.04442, vowelTbYy: 0.76777, vowelTbXy: 0.13717, vowelTbYx: -0.04654,
      vowelTbXShift: -0.04502, vowelTbYShift: -0.02328, vowelJawScale: 0.92293, vowelJawShift: 0.0,
      vowelLipRound: 1.19333, vowelRootShift: 0.0, rhoticCurl: 0.95306, f0Decl: 0.13927, vowelDurScale: 1.0425,
      endBreath: 0.70718, f0Gain: 1.43355, tractCos9: 0.11655, tractCos10: -0.07848, tractCos11: 0.00176,
      tractCos12: -0.10133, tractCos13: -0.05124, tractCos14: -0.10063, tractCos15: -0.0594, tractCos16: 0.04945,
      oralMucosa: 0.2735, teethNoiseScale: 0.84981, constrictionNoiseScale: 1.25075, fossaAsym: 1.13334,
      tracheaAreaScale: 1.44834, openSkew: 1.17212, voicePoleHz: 37.85665, phraseRough: 0.1519, articZeta: 1.22406,
      sibilantBandScale: 1.11843, articSpeed: 1.10239, overlap: 0.87668, velumCoart: 1.79972, tailOq: 0.00704,
      oqDyn: 0.73976, vowelSpace: 0.97611, breathDyn: 0.06642, breathSpan: 1.40688,
    },
  },
  {
    id: "fc",
    label: "FC · Soft Soprano ~234 Hz",
    body: "female",
    f0Hz: 235.52,
    accent: 0.22,
    profile: {
      base: "female", name: "FC_Soft High Soprano (~234 Hz)", f0Hz: 235.52, accent: 0.22, pharynxScale: 1.02302,
      oralScale: 1.0307, tracheaScale: 1.13938, nasalScale: 0.96898, valleculaScale: 0.5075, nasalCoupling: 1.42735,
      pharynxWallR: 0.80071, oralWallR: 0.8753, wallMassScale: 1.26688, thermalLossScale: 1.46565,
      lipRadiation: 1.49313, tracheaRad: 0.22763, larynxOffset: 0.06491, epilarynx: 0.57489, rootOffset: 0.14848,
      velumBias: 0.0, tension: 0.60901, brightness: 0.2552, breathiness: 0.09826, roughness: 0.0, oqDelta: -0.01077,
      chinkScale: 0.01459, zipperWedgeMs: 0.15183, returnFilletMs: 0.08251, skew2: 0.60962, sheenScale: 0.93271,
      tailCreak: 0.42517, mucosaR: 1.20067, mucosaHz: 800.65602, pharynxAreaScale: 1.03013, oralAreaScale: 1.18859,
      lipAreaScale: 1.04043, dpCouple: 1.02186, onsetCouple: 0.56854, f0PerCm: 0.54106, sphenoidScale: 0.74955,
      jawOffset: 0.0, lipProtOffset: 0.0, mucosalLag: -0.00962, oralAreaTaper: 0.09089, tbXOffset: 0.0,
      tbYOffset: 0.0, fossaScale: 1.0967, fossaAreaScale: 0.97278, jitterFloor: 0.00155, shimmerFloor: 0.00681,
      glottalNoiseScale: 0.64351, posteriorGap: 0.0, sourceDrift: 0.0, effortSharp: 0.62964, effortOq: -0.30366,
      openAspiration: 0.0, sheenBandScale: 0.96719, f0TiltCouple: -0.14098, returnJitter: 0.03759,
      tractCos1: -0.22687, tractCos2: -0.10545, tractCos3: -0.2209, tractCos4: -0.1416, tractCos5: 0.04552,
      tractCos6: 0.18404, tractCos7: 0.13305, tractCos8: 0.13363, lipBaffle: 1.16651, thermalHz: 1970.39046,
      openAspLow: 0.0, vowelTbXx: 0.82459, vowelTbYy: 1.2385, vowelTbXy: 0.20277, vowelTbYx: -0.20512,
      vowelTbXShift: 0.02115, vowelTbYShift: -0.16141, vowelJawScale: 0.96125, vowelJawShift: 0.0,
      vowelLipRound: 0.81679, vowelRootShift: 0.0, rhoticCurl: 1.15872, f0Decl: 0.22957, vowelDurScale: 1.02264,
      endBreath: 0.71614, f0Gain: 0.83508, tractCos9: -0.10578, tractCos10: -0.17055, tractCos11: 0.19633,
      tractCos12: 0.00381, tractCos13: 0.0628, tractCos14: -0.13275, tractCos15: -0.03288, tractCos16: 0.10343,
      oralMucosa: 0.0, teethNoiseScale: 0.61349, constrictionNoiseScale: 1.11405, fossaAsym: 0.9047,
      tracheaAreaScale: 0.7948, openSkew: 1.19096, voicePoleHz: 36.81706, phraseRough: 0.10595, articZeta: 1.04882,
      sibilantBandScale: 0.86739, articSpeed: 0.90531, overlap: 1.10663, velumCoart: 0.97987, tailOq: -0.06334,
      oqDyn: 1.02176, vowelSpace: 1.05265, breathDyn: 0.0, breathSpan: 1.27466,
    },
  },
];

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
  const builtin = CLONED_VOICE_PRESETS.find((p) => p.id === id);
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
  const baseRaw = String(obj.base ?? "female").toLowerCase();
  const body: BodyName = baseRaw === "male" ? "male" : baseRaw === "child" ? "child" : "female";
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
}

export interface CloneAudioResult {
  preset: VoicePresetItem;
  durationSec: number;
  elapsedSec: number;
  clipCount: number;
  mode: string;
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
          mode: opts.mode ?? "fast",
          sex: opts.sex ?? "auto",
          name: opts.name ?? "",
        }
      : {
          clips: encoded,
          filename: opts.filename ?? encoded[0].filename,
          mode: opts.mode ?? "fast",
          sex: opts.sex ?? "auto",
          name: opts.name ?? "",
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
    diag,
  };
  return {
    preset,
    durationSec: Number(data.durationSec ?? 0),
    elapsedSec: Number(data.elapsedSec ?? 0),
    clipCount: Number(data.clipCount ?? encoded.length),
    mode: String(data.mode ?? opts.mode ?? "fast"),
    diag,
  };
}

/** Invert a single reference audio clip into a pure-physical VoiceProfile via `/api/voice-clone/clone`. */
export async function cloneVoiceFromAudio(audio: Blob, opts: CloneAudioOptions = {}): Promise<CloneAudioResult> {
  return cloneVoiceFromClips([{ blob: audio, filename: opts.filename ?? "voice.wav" }], opts);
}
