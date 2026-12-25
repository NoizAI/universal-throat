//! Real-time human voice: lungs → parametric glottis → articulated airway, rendered at an
//! oversampled internal rate and decimated. The same code renders in real time (the browser's
//! AudioWorklet, a DAW's audio thread) and offline, sample for sample.

use super::cavity::{CausalWolaCavity, CavityVoiceCond, CavityWeights};
use super::human_airway::{HumanAirway, constructor_noise_gain};
use super::profile::{ArticSettingBias, Emotion, VoiceProfile};
use std::sync::Arc;
use crate::airway::decimator::Decimator;
use crate::anatomy::geom::Vec2;
use crate::anatomy::human::{ArticKey, ArticPatch, BODY_MALE, HumanArtic, HumanBody, N_ARTIC};
use crate::control::articulators::{ArticulatorBank, artic_spec};
use crate::control::score::{Blended, ControlKey, Gesture, GestureScore, Label, N_CONTROL};
use crate::math::{PI, clamp, cos, exp, js_max, js_min, js_sign, js_trunc_i32, pow, sin, smoothstep, sqrt, tanh};
use crate::physics::{CM_H2O, WALL_CHEEK, WallParams};
use crate::sources::glottis::{DEFAULT_GLOTTIS, DEFAULT_VOICE_POLE_HZ};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceSource {
    /// target fundamental frequency (Hz)
    pub f0: f64,
    /// pitch glide time constant (s)
    pub glide: f64,
    /// lung pressure while breathing out (cmH2O); negative = ingressive
    pub pressure: f64,
    /// 0..1 breathy (abducted, chink)
    pub breathiness: f64,
    /// 0 lax … 1 pressed
    pub tension: f64,
    /// vocal fry 0..1
    pub fry: f64,
    /// jitter / shimmer / period doubling 0..1
    pub roughness: f64,
    pub vibrato_depth: f64,
    pub vibrato_rate: f64,
    /// random pitch drift (cents)
    pub drift: f64,
    /// false → whisper (no fold vibration)
    pub voiced: bool,
    /// 0 dark … 1 bright: how abruptly the folds close, at any tension. The default (0.25) leaves
    /// it to tension; it sits low because a spoken or sung voice already closes nearly as softly as
    /// the model can, so there is little room to darken and a lot to brighten.
    #[serde(default = "default_brightness")]
    pub brightness: f64,
}

fn default_brightness() -> f64 {
    DEFAULT_SOURCE.brightness
}

/// `pressure` 7.2 holds what the folds read in vowels, 7.1-7.2 cmH₂O, once the lungs' port stopped taking
/// its 0.8 (hill-climb log, experiment 30).
pub const DEFAULT_SOURCE: VoiceSource = VoiceSource { f0: 110.0, glide: 0.06, pressure: 7.2, breathiness: 0.15, tension: 0.5, fry: 0.0, roughness: 0.0, vibrato_depth: 0.0, vibrato_rate: 6.0, drift: 5.0, voiced: true, brightness: 0.25 };

/// Vocal effort from the lung pressure (cmH₂O). The folds read 0.8 less than the lungs while the
/// lungs' port took its share, so `(lungs − 3)/10` was this law on the same folds' pressure. The port's fix
/// moves neither the folds' pressure nor their effort (hill-climb log, experiment 32).
fn effort_at(pressure: f64) -> f64 {
    clamp((pressure.abs() - 2.2) / 10.0, 0.0, 1.0)
}

/// `effort_at` of the speaking pressure, 7.2 cmH₂O. Every effort law below is zero here, so speech
/// at that pressure is the voice it was.
const SPEAKING_EFFORT: f64 = 0.5;

/// Resting lung pressure the passive F0 coupling is relative to (cmH₂O). Gate 1 at the speaking
/// pressure is zero coupling, so a flat breath is the pitch it was.
const REST_PRESSURE_CM: f64 = 7.2;

/// `ParametricGlottis::next` already moves open quotient by this much per effort unit
/// (`oq - 0.18 * (effort - 0.5)`). A spoken-English slope is the *total*; the parameter offset
/// supplies only the difference, and singing never sets one.
const BUILTIN_OQ_PER_EFFORT: f64 = -0.18;

/// Phrase breath on 7.2 cmH₂O spans about −2.7 to +1.3 cmH₂O on a statement (experiment 233)
/// and about −1.3 to +0.9 on a question or continuation. A breath cutoff (gate → 0) is not that
/// prosodic range. Clamp the coupling so the last voiced cycles cannot be dragged by a full 7 cmH₂O.
const F0_COUPLING_CLAMP_CM: f64 = 2.4;

/// Spoken-English symmetric effort law and passive subglottal-pressure → F0 coupling (experiment 226).
const SPOKEN_EFFORT_SHAPE: (f64, f64) = (0.40, -0.25);
/// Male spoken English (`open_phase` near 0): gentle presence offset under the open-nose zipper
/// glottis (lowered from 0.15 so male 2–4 kHz stays balanced while keeping 1–2 kHz crisp).
const MALE_SHARP_ADD: f64 = 0.09;
/// Falling breath used to darken the male closure (`effort_sharp_slope` 0.40). Frozen at 0.
const MALE_DOWN_SLOPE: f64 = 0.0;
/// Phrase-final roughness added over the last quarter of the breath span. Below diplophonia (0.5)
/// and fry. The jitter/shimmer floors stay 0; this is the only perturbation.
const PHRASE_ROUGH: f64 = 0.15;
/// Closed-phase sheen amplitude. Female is higher: her open phase is longer, and 1.5–4.5 kHz
/// harmonicity sits further above the TSP women. Male stays quieter so the presence boost is not hiss.
const MALE_SHEEN: f64 = 20.0;
const FEMALE_SHEEN: f64 = 72.0;
/// Extra sheen over the last fifth. Kept modest: a stronger tail dropped UTMOS
/// (the phrase end went breathy) without a matching Praat HNR drop on the men.
const MALE_SHEEN_TAIL: f64 = 0.45;
const FEMALE_SHEEN_TAIL: f64 = 0.50;
/// Spoken level trim so the brighter closure and the sheen do not sit on the 0.75 limiter.
/// Idempotent: applied from [`HumanVoice::gain_base`], not stacked. Baseline male peak was 0.69.
const MALE_LEVEL: f64 = 0.62;
const FEMALE_LEVEL: f64 = 0.60;
/// Share of closure sharpness removed on a spoken nasal or approximant.
const SONORANT_SHARP_CUT: f64 = 0.42;
/// Share of the closed-phase sheen removed on a spoken nasal or approximant.
const SONORANT_SHEEN_CUT: f64 = 0.50;
/// Overall spoken sonorant shading weight (0.60 preserves close-vowel and nasal openness while
/// keeping approximant timbre warm under the zipper glottis).
const SONORANT_SHADE_SCALE: f64 = 0.60;
/// Lung-pressure fraction removed on a voiced nasal (0 keeps nasal murmur unchoked).
const NASAL_PRESSURE_CUT: f64 = 0.0;
/// Spoken-English closed-phase sheen scale (paired with the dynamic zipper glottis).
const SPOKEN_SHEEN_SCALE: f64 = 0.40;
/// Spoken-English acoustic pharynx length multiplier (0.99 = anatomical pharynx balanced with
/// heavy-mass walls and 3D finite-head lip radiation).
const SPOKEN_PHARYNX_SCALE: f64 = 0.99;
/// Physiological CT-muscle open-quotient slope above 180 Hz (Titze 1989).
const SPOKEN_HIGH_F0_OQ: f64 = 0.36;
/// Spoken-English constriction & teeth turbulence multipliers balanced for 3D finite-head lip baffle (0.62).
const SPOKEN_CONSTRICTION_GAIN: f64 = 2.44474;
const SPOKEN_TEETH_GAIN: f64 = 1.59133;

#[derive(Clone, Copy, Debug)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn bypass() -> Self {
        Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0, z1: 0.0, z2: 0.0 }
    }
    fn low_shelf(fs: f64, fc: f64, gain_db: f64, q: f64) -> Self {
        let fc = js_min(fc, 0.42 * fs);
        let a = pow(10.0, gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let c = cos(w0);
        let s = sin(w0);
        let al = s / (2.0 * q);
        let sq = 2.0 * sqrt(a) * al;
        let a0 = (a + 1.0) + (a - 1.0) * c + sq;
        Self {
            b0: (a * ((a + 1.0) - (a - 1.0) * c + sq)) / a0,
            b1: (2.0 * a * ((a - 1.0) - (a + 1.0) * c)) / a0,
            b2: (a * ((a + 1.0) - (a - 1.0) * c - sq)) / a0,
            a1: (-2.0 * ((a - 1.0) + (a + 1.0) * c)) / a0,
            a2: ((a + 1.0) + (a - 1.0) * c - sq) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }
    fn high_shelf(fs: f64, fc: f64, gain_db: f64, q: f64) -> Self {
        let fc = js_min(fc, 0.42 * fs);
        let a = pow(10.0, gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let c = cos(w0);
        let s = sin(w0);
        let al = s / (2.0 * q);
        let sq = 2.0 * sqrt(a) * al;
        let a0 = (a + 1.0) - (a - 1.0) * c + sq;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * c + sq)) / a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * c)) / a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * c - sq)) / a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * c)) / a0,
            a2: ((a + 1.0) - (a - 1.0) * c - sq) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }
    fn peaking(fs: f64, fc: f64, q: f64, gain_db: f64) -> Self {
        let fc = js_min(fc, 0.42 * fs);
        let a = pow(10.0, gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let c = cos(w0);
        let al = sin(w0) / (2.0 * q);
        let a0 = 1.0 + al / a;
        Self {
            b0: (1.0 + al * a) / a0,
            b1: (-2.0 * c) / a0,
            b2: (1.0 - al * a) / a0,
            a1: (-2.0 * c) / a0,
            a2: (1.0 - al / a) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }
    fn lowpass2(fs: f64, fc: f64) -> Self {
        let fc = js_min(fc, 0.42 * fs);
        let w0 = 2.0 * PI * fc / fs;
        let c = cos(w0);
        let al = sin(w0) / sqrt(2.0);
        let a0 = 1.0 + al;
        Self {
            b0: (0.5 * (1.0 - c)) / a0,
            b1: (1.0 - c) / a0,
            b2: (0.5 * (1.0 - c)) / a0,
            a1: (-2.0 * c) / a0,
            a2: (1.0 - al) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }
    fn highpass1(fs: f64, fc: f64) -> Self {
        if !(fc > 1.0) {
            return Self::bypass();
        }
        let fc = js_min(fc, 0.42 * fs);
        let a = exp((-2.0 * PI * fc) / fs);
        let g = 0.5 * (1.0 + a);
        Self { b0: g, b1: -g, b2: 0.0, a1: -a, a2: 0.0, z1: 0.0, z2: 0.0 }
    }
    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
    fn copy_coeffs(&mut self, c: Self) {
        self.b0 = c.b0;
        self.b1 = c.b1;
        self.b2 = c.b2;
        self.a1 = c.a1;
        self.a2 = c.a2;
    }
}

/// Pure-physical 3D mouth-to-listener propagation: torso/chest diffraction baffle, off-axis mouth
/// directivity, and image-source shoulder + treated vocal-booth early reflections (zero allocation).
#[derive(Clone, Debug)]
struct SpokenPropagation {
    fs_out: f64,
    hp: Biquad,
    torso: Biquad,
    mid: Biquad,
    directivity: Biquad,
    hf_air: Biquad,
    air_lp: Biquad,
    chest_tilt: f64,
    chest_freq_hz: f64,
    directivity_db: f64,
    hp_hz: f64,
    hf_air_hz: f64,
    mid_hz: f64,
    mid_db: f64,
    wet: f64,
    ring: Vec<f64>,
    pos: usize,
    taps: [(usize, f64); 12],
    velvet_base: [f64; 48],
    velvet_taps: [(usize, f64); 48],
    velvet_mix: f64,
    cavity: Option<CausalWolaCavity>,
    cavity_enabled: bool,
    /// Route A must also bypass weights attached before the tuning changed.
    physics_only: bool,
    voice_cond: CavityVoiceCond,
    emotion: Emotion,
    emotion_intensity: f32,
    cavity_lang: u8,
    cjk_lora: Option<Arc<super::cavity::ChclWeights>>,
    zh_cavity: Option<Arc<CavityWeights>>,
    ja_cavity: Option<Arc<CavityWeights>>,
    text_spans: Vec<[f64; 17]>,
}

fn emotion_id(emotion: Emotion) -> u8 {
    match emotion {
        Emotion::Neutral => 0,
        Emotion::Happy => 1,
        Emotion::Angry => 2,
        Emotion::Sad => 3,
        Emotion::Surprise => 4,
    }
}

impl SpokenPropagation {
    const RAW_TAPS: [(f64, f64); 12] = [
        (0.0014, -0.18),
        (0.0042, 0.28),
        (0.0059, -0.24),
        (0.0078, 0.21),
        (0.0095, -0.17),
        (0.0118, 0.15),
        (0.0145, -0.13),
        (0.0179, 0.11),
        (0.0220, -0.09),
        (0.0265, 0.07),
        (0.0320, -0.05),
        (0.0390, 0.04),
    ];

    fn new(fs_out: f64) -> Self {
        const WET: f64 = 0.17;
        let max_d = (0.042 * fs_out).ceil() as usize + 4;
        let ring_len = max_d.next_power_of_two().max(64);
        let mut taps = [(1usize, 0.0f64); 12];
        let mut raw_e = 0.0;
        for (i, &(ts, amp)) in Self::RAW_TAPS.iter().enumerate() {
            let d = (crate::math::js_round(ts * fs_out) as usize).clamp(1, ring_len - 1);
            taps[i] = (d, WET * amp);
            raw_e += amp * amp;
        }
        // Deterministic 48-tap Velvet-Noise diffuse vocal-booth IR (1.5..41.5 ms, fits inside existing ring_len)
        // RMS-matched to RAW_TAPS and DC-balanced so sparse comb-filter ringing dissolves cleanly.
        let mut velvet_taps = [(1usize, 0.0f64); 48];
        let mut seed: u32 = 0x517cc1b7;
        let t_lo = 0.0015;
        let t_hi = 0.0415;
        let cell = (t_hi - t_lo) / 48.0;
        let mut raw_v = [0.0f64; 48];
        let mut mean_v = 0.0;
        for i in 0..48 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let jit = (seed >> 8) as f64 / 16777216.0;
            let ts = t_lo + (i as f64 + 0.1 + 0.8 * jit) * cell;
            let d = (crate::math::js_round(ts * fs_out) as usize).clamp(1, ring_len - 1);
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let amp = sign * exp(-ts / 0.015);
            velvet_taps[i].0 = d;
            raw_v[i] = amp;
            mean_v += amp;
        }
        mean_v /= 48.0;
        let mut vel_e = 0.0;
        for a in &mut raw_v {
            *a -= mean_v;
            vel_e += *a * *a;
        }
        let vel_scale = if vel_e > 0.0 { sqrt(raw_e / vel_e) } else { 1.0 };
        let mut velvet_base = [0.0f64; 48];
        for i in 0..48 {
            velvet_base[i] = raw_v[i] * vel_scale;
            velvet_taps[i].1 = WET * velvet_base[i];
        }
        Self {
            fs_out,
            hp: Biquad::bypass(),
            torso: Biquad::low_shelf(fs_out, 200.0, 2.5, 0.707),
            mid: Biquad::peaking(fs_out, 950.0, 1.0, -2.5),
            directivity: Biquad::high_shelf(fs_out, 4800.0, -1.8, 0.707),
            hf_air: if fs_out > 29700.0 { Biquad::lowpass2(fs_out, 13500.0) } else { Biquad::bypass() },
            air_lp: if fs_out > 10500.0 { Biquad::lowpass2(fs_out, 4500.0) } else { Biquad::bypass() },
            chest_tilt: 0.0,
            chest_freq_hz: 200.0,
            directivity_db: 0.0,
            hp_hz: 0.0,
            hf_air_hz: 13500.0,
            mid_hz: 950.0,
            mid_db: -2.5,
            wet: WET,
            ring: vec![0.0; ring_len],
            pos: 0,
            taps,
            velvet_base,
            velvet_taps,
            velvet_mix: 0.0,
            cavity: None,
            cavity_enabled: true,
            physics_only: false,
            voice_cond: CavityVoiceCond::default(),
            emotion: Emotion::Neutral,
            emotion_intensity: 0.0,
            cavity_lang: 0,
            cjk_lora: None,
            zh_cavity: None,
            ja_cavity: None,
            text_spans: Vec::new(),
        }
    }
    fn voice_cond(&self) -> CavityVoiceCond {
        self.voice_cond
    }
    fn emotion_id_now(&self) -> u8 {
        emotion_id(self.emotion)
    }
    fn set_cavity_enabled(&mut self, on: bool) {
        self.cavity_enabled = on;
    }
    fn cavity_allowed(&self) -> bool {
        self.cavity_enabled && !self.physics_only
    }
    fn has_active_cavity_v5(&self) -> bool {
        self.cavity_allowed() && self.cavity.as_ref().is_some_and(|c| c.is_v5_active())
    }
    fn has_active_noncausal_cavity(&self) -> bool {
        self.cavity_allowed() && self.cavity.as_ref().is_some_and(|c| c.is_noncausal_active())
    }
    fn process_noncausal_phrase(&self, x48: &[f32], t0_sec: f64, seed: u32) -> Option<Vec<f32>> {
        if !self.cavity_allowed() {
            return None;
        }
        self.cavity.as_ref().and_then(|c| c.process_phrase_noncausal(x48, t0_sec, seed))
    }
    fn chcv8_gpu_stage1(&self, x48: &[f32], t0_sec: f64, seed: u32, skip_s1: bool) -> Option<super::cavity::Chcv8GpuSession> {
        if !self.cavity_allowed() {
            return None;
        }
        self.cavity.as_ref().and_then(|c| c.chcv8_gpu_stage1(x48, t0_sec, seed, skip_s1))
    }
    fn chcv8_gpu_stage2(&self, sess: &mut super::cavity::Chcv8GpuSession, draft_raw_head: &[f32]) -> Result<(), String> {
        self.cavity.as_ref().ok_or_else(|| "CHCV0008 inactive".to_string())?.chcv8_gpu_stage2(sess, draft_raw_head)
    }
    fn chcv8_gpu_stage3(&self, sess: &super::cavity::Chcv8GpuSession, final_raw_head: &[f32]) -> Result<Vec<f32>, String> {
        self.cavity.as_ref().ok_or_else(|| "CHCV0008 inactive".to_string())?.chcv8_gpu_stage3(sess, final_raw_head)
    }
    fn cavity_latency_samples(&self) -> usize {
        if !self.cavity_allowed() {
            return 0;
        }
        self.cavity.as_ref().map_or(0, |c| if c.is_noncausal_active() { 0 } else { c.latency_samples() })
    }
    fn set_cavity(&mut self, weights: Option<Arc<CavityWeights>>) {
        let cond = self.voice_cond;
        let emo = emotion_id(self.emotion);
        let emo_int = self.emotion_intensity;
        let lang = self.cavity_lang;
        let cjk = self.cjk_lora.clone();
        let zh = self.zh_cavity.clone();
        let ja = self.ja_cavity.clone();
        let fs_out = self.fs_out;
        let spans = if self.text_spans.is_empty() { None } else { Some(self.text_spans.clone()) };
        self.cavity = weights.map(|w| {
            let mut cav = CausalWolaCavity::new(fs_out, w, cond.is_female, cond.f0_hz);
            cav.set_voice_cond_full(cond);
            cav.set_emotion_id(emo);
            if emo != 0 {
                cav.set_emotion_intensity(emo_int);
            }
            cav.set_cavity_lang(lang);
            cav.set_cjk_lora_weights(cjk);
            cav.set_zh_cavity_weights(zh);
            cav.set_ja_cavity_weights(ja);
            if let Some(sp) = spans.as_deref() {
                cav.set_text_spans(sp);
            }
            cav
        });
    }
    fn cavity_lang(&self) -> u8 {
        self.cavity_lang
    }
    fn set_cavity_lang(&mut self, lang: u8) {
        self.cavity_lang = lang.min(2);
        if let Some(cav) = self.cavity.as_mut() {
            cav.set_cavity_lang(self.cavity_lang);
        }
    }
    fn set_cjk_lora_weights(&mut self, lora: Option<Arc<super::cavity::ChclWeights>>) {
        self.cjk_lora = lora.clone();
        if let Some(cav) = self.cavity.as_mut() {
            cav.set_cjk_lora_weights(lora);
        }
    }
    fn set_zh_cavity_weights(&mut self, zh: Option<Arc<CavityWeights>>) {
        self.zh_cavity = zh.clone();
        if let Some(cav) = self.cavity.as_mut() {
            cav.set_zh_cavity_weights(zh);
        }
    }
    fn set_ja_cavity_weights(&mut self, ja: Option<Arc<CavityWeights>>) {
        self.ja_cavity = ja.clone();
        if let Some(cav) = self.cavity.as_mut() {
            cav.set_ja_cavity_weights(ja);
        }
    }
    fn set_cavity_voice_cond_full(&mut self, cond: CavityVoiceCond) {
        self.voice_cond = cond;
        if let Some(cav) = self.cavity.as_mut() {
            cav.set_voice_cond_full(cond);
        }
    }
    fn set_cavity_emotion(&mut self, emotion: Emotion) {
        self.emotion = emotion;
        let id = emotion_id(emotion);
        self.emotion_intensity = if id == 0 { 0.0 } else { 1.0 };
        if let Some(cav) = self.cavity.as_mut() {
            cav.set_emotion_id(id);
        }
    }
    fn set_cavity_emotion_intensity(&mut self, intensity: f32) {
        let id = emotion_id(self.emotion);
        self.emotion_intensity = if id == 0 || !intensity.is_finite() { 0.0 } else { intensity.clamp(0.0, 1.5) };
        if let Some(cav) = self.cavity.as_mut() {
            cav.set_emotion_intensity(self.emotion_intensity);
        }
    }
    fn set_cavity_spans(&mut self, spans: &[[f64; 17]]) {
        self.text_spans.clear();
        self.text_spans.extend_from_slice(spans);
        if let Some(cav) = self.cavity.as_mut() {
            cav.set_text_spans(spans);
        }
    }
    fn clear_cavity_spans(&mut self) {
        self.text_spans.clear();
        if let Some(cav) = self.cavity.as_mut() {
            cav.clear_text_spans();
        }
    }
    #[inline]
    fn step(&mut self, x: f64, t_sec: f64) -> f64 {
        let mut y = self.hp.step(x);
        y = self.torso.step(y);
        y = self.mid.step(y);
        y = self.directivity.step(y);
        y = self.hf_air.step(y);
        let mask = self.ring.len() - 1;
        self.ring[self.pos] = y;
        let mut refl = 0.0;
        if self.velvet_mix == 0.0 {
            for &(d, g) in &self.taps {
                refl += g * self.ring[self.pos.wrapping_sub(d) & mask];
            }
        } else if self.velvet_mix >= 1.0 {
            for &(d, g) in &self.velvet_taps {
                refl += g * self.ring[self.pos.wrapping_sub(d) & mask];
            }
        } else {
            let mut r0 = 0.0;
            for &(d, g) in &self.taps {
                r0 += g * self.ring[self.pos.wrapping_sub(d) & mask];
            }
            let mut r1 = 0.0;
            for &(d, g) in &self.velvet_taps {
                r1 += g * self.ring[self.pos.wrapping_sub(d) & mask];
            }
            refl = r0 + self.velvet_mix * (r1 - r0);
        }
        self.pos = (self.pos + 1) & mask;
        let out = y + self.air_lp.step(refl);
        if self.cavity_allowed() {
            if let Some(cav) = self.cavity.as_mut() {
                if cav.is_noncausal_active() { out } else { cav.step_at(out, t_sec) }
            } else {
                out
            }
        } else {
            out
        }
    }
    fn reset(&mut self) {
        self.hp.reset();
        self.torso.reset();
        self.mid.reset();
        self.directivity.reset();
        self.hf_air.reset();
        self.air_lp.reset();
        self.ring.fill(0.0);
        self.pos = 0;
        if let Some(cav) = self.cavity.as_mut() {
            cav.reset();
        }
    }
    fn update_torso(&mut self) {
        if self.chest_tilt == 0.0 && self.chest_freq_hz == 200.0 {
            self.torso.copy_coeffs(Biquad::low_shelf(self.fs_out, 200.0, 2.5, 0.707));
            self.mid.copy_coeffs(Biquad::peaking(self.fs_out, self.mid_hz, 1.0, self.mid_db));
        } else {
            let t = clamp(self.chest_tilt, -0.60, 0.80);
            let fc = clamp(self.chest_freq_hz, 110.0, 340.0);
            self.torso.copy_coeffs(Biquad::low_shelf(self.fs_out, fc, 2.5 + 4.5 * t, 0.707));
            self.mid.copy_coeffs(Biquad::peaking(self.fs_out, self.mid_hz, 1.0, self.mid_db - 1.5 * t));
        }
    }
    fn set_v2_filters(&mut self, hp_hz: f64, mid_hz: f64, mid_db: f64, wet: f64) {
        self.hp_hz = hp_hz;
        self.hp.copy_coeffs(Biquad::highpass1(self.fs_out, hp_hz));
        self.mid_hz = clamp(mid_hz, 450.0, 2000.0);
        self.mid_db = clamp(mid_db, -6.0, 3.0);
        self.wet = clamp(wet, 0.0, 0.45);
        for (i, &(_, amp)) in Self::RAW_TAPS.iter().enumerate() {
            self.taps[i].1 = self.wet * amp;
        }
        for i in 0..48 {
            self.velvet_taps[i].1 = self.wet * self.velvet_base[i];
        }
        self.update_torso();
    }
    fn set_hf_air_hz(&mut self, hz: f64) {
        if hz <= 0.0 {
            self.hf_air.copy_coeffs(if self.fs_out > 29700.0 {
                Biquad::lowpass2(self.fs_out, 13500.0)
            } else {
                Biquad::bypass()
            });
            self.hf_air_hz = 13500.0;
        } else if hz >= 0.48 * self.fs_out {
            self.hf_air.copy_coeffs(Biquad::bypass());
            self.hf_air_hz = hz;
        } else {
            let fc = clamp(hz, 6000.0, 0.48 * self.fs_out);
            self.hf_air.copy_coeffs(Biquad::lowpass2(self.fs_out, fc));
            self.hf_air_hz = fc;
        }
    }
    fn set_velvet_mix(&mut self, mix: f64) {
        self.velvet_mix = clamp(mix, 0.0, 1.0);
    }
    fn set_chest_tilt(&mut self, tilt: f64) {
        self.chest_tilt = clamp(tilt, -0.60, 0.80);
        self.update_torso();
    }
    fn set_chest_freq_hz(&mut self, hz: f64) {
        self.chest_freq_hz = clamp(hz, 110.0, 340.0);
        self.update_torso();
    }
    fn set_directivity_db(&mut self, db: f64) {
        self.directivity_db = clamp(db, -6.0, 6.0);
        let gain_db = if self.directivity_db == 0.0 { -1.8 } else { clamp(-1.8 + self.directivity_db, -7.8, 4.2) };
        self.directivity.copy_coeffs(Biquad::high_shelf(self.fs_out, 4800.0, gain_db, 0.707));
    }
}
/// Adult male anatomy: pure male sits at `open_phase = 0`, female/child at `0.13`.
/// Using `< 0.065` (`female < 0.50`) keeps blended male presets (`p_mf 0.179`, `p_mh 0.428`) on the
/// male vocal-tract path instead of accidentally inheriting female tract damping & directivity.
fn male_anatomy(open_phase: f64) -> bool {
    open_phase < 0.065
}
const SPOKEN_F0_PER_CM: f64 = 0.52455;
/// Glide while a pitch gesture is active. Singing and other languages keep 30 ms.
const SCORED_F0_GLIDE: f64 = 0.03;
/// Spoken English (experiment 233). 30 ms was low-passing the accent and any consonant
/// F0 pulse shorter than itself. `source.glide` (60 ms) is not this path.
const SPOKEN_SCORED_F0_GLIDE: f64 = 0.008;
/// Birkholz–Titze raised-cosine + millisecond triangular zipper vocal-fold profile for spoken speech.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZipperConfig {
    pub enabled: bool,
    pub mucosal_lag: f64,
    pub zipper_wedge: f64,
    pub adduction_bias: f64,
    pub return_fillet_ms: f64,
    pub posterior_gap: f64,
    pub skew2: f64,
    pub source_drift: f64,
    pub dp_couple: f64,
    pub onset_couple: f64,
    pub tail_creak: f64,
    pub f0_tilt_couple: f64,
    pub return_jitter: f64,
    pub open_skew: f64,
    pub tail_oq: f64,
    pub oq_dyn: f64,
    pub glottal_return_asym: f64,
    pub subglottal_couple: f64,
    pub chest_subharm: f64,
    pub corr_perturb: f64,
}

impl ZipperConfig {
    /// Everyday conversational crisp-warm spoken English (`B1_dyn_wall_msharp`).
    pub fn conversational(male: bool) -> Self {
        Self {
            enabled: true,
            mucosal_lag: if male { 0.02 } else { 0.01 },
            zipper_wedge: if male { 0.265 } else { 0.278 },
            adduction_bias: if male { 0.035 } else { 0.015 },
            return_fillet_ms: 0.095,
            posterior_gap: 0.00,
            skew2: if male { 0.649 } else { 0.66 },
            source_drift: 0.0,
            dp_couple: 0.80,
            onset_couple: 0.75,
            tail_creak: 0.28,
            f0_tilt_couple: 0.0,
            return_jitter: 0.0,
            open_skew: 1.50,
            tail_oq: 0.0,
            oq_dyn: 1.42,
            glottal_return_asym: -0.07513,
            subglottal_couple: 0.0,
            chest_subharm: 0.0,
            corr_perturb: 0.0,
        }
    }

    /// High-clarity Lombard noise-stress spoken profile.
    pub fn lombard(male: bool) -> Self {
        Self {
            enabled: true,
            mucosal_lag: if male { 0.03 } else { 0.02 },
            zipper_wedge: if male { 0.16 } else { 0.18 },
            adduction_bias: if male { -0.01 } else { 0.00 },
            return_fillet_ms: if male { 0.06 } else { 0.07 },
            posterior_gap: 0.00,
            skew2: if male { 0.80 } else { 0.72 },
            source_drift: 0.0,
            dp_couple: 0.25,
            onset_couple: 0.30,
            tail_creak: 0.0,
            f0_tilt_couple: 0.0,
            return_jitter: 0.0,
            open_skew: 1.0,
            tail_oq: 0.0,
            oq_dyn: 1.0,
            glottal_return_asym: 0.0,
            subglottal_couple: 0.0,
            chest_subharm: 0.0,
            corr_perturb: 0.0,
        }
    }

    /// Disabled (legacy cosine-power glottis for singing, creatures, beatbox, and non-English).
    pub fn off() -> Self {
        Self {
            enabled: false,
            mucosal_lag: 0.02,
            zipper_wedge: 0.24,
            adduction_bias: 0.015,
            return_fillet_ms: 0.095,
            posterior_gap: 0.0,
            skew2: 0.66,
            source_drift: 0.0,
            dp_couple: 0.0,
            onset_couple: 0.0,
            tail_creak: 0.0,
            f0_tilt_couple: 0.0,
            return_jitter: 0.0,
            open_skew: 1.0,
            tail_oq: 0.0,
            oq_dyn: 1.0,
            glottal_return_asym: 0.0,
            subglottal_couple: 0.0,
            chest_subharm: 0.0,
            corr_perturb: 0.0,
        }
    }
}
/// Spoken-English pharynx wall: Ishizaka–Flanagan neck soft tissue backed by the rigid cervical
/// spine (`mass 3.20 g/cm², resistance 2200 dyn·s/cm³`), keeping low-frequency wall hum out of
/// 40–100 Hz while damping F1 cleanly. `set_spoken_english(false)` writes [`WALL_CHEEK`] back.
const SPOKEN_PHARYNX_WALL: WallParams = WallParams { mass: 3.20, resistance: 2200.0, stiffness: 3.0e5 };
/// Spoken-English oral wall: Ishizaka–Flanagan relaxed cheek mass (`2.10 g/cm²`) backed by the
/// rigid hard palate (`resistance 1300 dyn·s/cm³`).
const SPOKEN_ORAL_WALL: WallParams = WallParams { mass: 2.10, resistance: 1300.0, stiffness: 3.0e5 };

/// Spoken-English closure. Copies only, so it can run while the glottis parameters are borrowed.
fn shape_spoken_closure(source: VoiceSource, open_phase: f64, oq_offset: f64, slopes: (f64, f64), spoken: bool, male: bool, male_down_slope: f64, effort: f64) -> (f64, f64, f64) {
    let (sharp_slope, oq_slope) = slopes;
    let (sharp0, skew) = glottal_shape(source, SPEAKING_EFFORT);
    let delta = effort - SPEAKING_EFFORT;
    let slope = if spoken && male && delta < 0.0 { male_down_slope } else { sharp_slope };
    let add = if spoken && male { MALE_SHARP_ADD } else { 0.0 };
    let sharp = clamp(sharp0 + add + slope * delta, 0.0, 1.0);
    let modal = clamp(0.78 - 0.36 * source.tension + open_phase + oq_offset, 0.25, 0.95);
    let oq = clamp(modal + (oq_slope - BUILTIN_OQ_PER_EFFORT) * delta, 0.25, 0.95);
    (sharp, skew, oq)
}

/// Pure-physical spoken-English v2 micro-dynamics & acoustic tuning knobs (default = legacy).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SpokenV2Tuning {
    /// Protects voiced obstruents & CV onsets from OQ/zipper softening (`0.0..1.0`).
    pub obstruent_protect: f64,
    /// Unfreezes male downward closure-sharpness slope below speaking effort (`0.0..0.60`).
    pub male_down_slope: f64,
    /// Smooth asymptotic high-F0 (>180 Hz) OQ saturation & zipper scaling (`0.0..1.0`).
    pub high_f0_smooth: f64,
    /// Natural pitch-coupled larynx lift & subtle pharynx shortening above 195 Hz on female (`0.0..0.80`).
    pub high_f0_larynx: f64,
    /// Effort-coupled dynamic `glottal_return_asym` modulation on open vowels (`-0.5..+0.5`).
    pub syll_asym_dyn: f64,
    /// Optional subtle 1st-order HPF (Hz) in SpokenPropagation (`0.0` = bypass).
    pub prop_hp_hz: f64,
    /// SpokenPropagation mid scoop center Hz (`0.0` = default 950 Hz).
    pub prop_mid_hz: f64,
    /// SpokenPropagation mid scoop gain dB (default `-2.5`).
    pub prop_mid_db: Option<f64>,
    /// SpokenPropagation booth early-reflection wet mix (default `0.17`).
    pub prop_wet: Option<f64>,
    /// Blend `0.0` (legacy 12-tap comb) .. `1.0` (48-tap diffuse Velvet-Noise booth IR).
    pub prop_velvet: f64,
    /// Physical 1-pole HPF (Hz) on skin/wall radiation ONLY (`0.0` = bypass).
    pub wall_rad_hp_hz: f64,
    /// 2nd passive RC branch scaling (× `SPOKEN_THERMAL_G`) for sqrt(f) viscothermal wall loss (`0.0` = off).
    pub thermal_lo_scale: f64,
    /// Corner Hz for 2nd passive RC thermal branch (`0.0` = default 700 Hz).
    pub thermal_lo_hz: f64,
    /// Morgagni laryngeal ventricle port area (`cm² * k²`, `0.0` = dormant).
    pub ventricle_area: f64,
    /// Dynamic sublingual cavity port area (`cm² * k²`, `0.0` = dormant).
    pub sublingual_area: f64,
    /// Bilateral buccal cheek-pocket port area (`cm² * k²`, `0.0` = dormant).
    pub buccal_area: f64,
    /// Multiplier on spoken alveolar `/s/` boost (`0.0` = default `1.0×`).
    pub alv_boost_scale: f64,
    /// P0 fix blend: momentum-consistent lip radiation output (`0.0` = legacy `p/Lr`, `1.0` = fixed).
    pub lip_rad_fix: f64,
    /// P0 fix: step `src_drift` on exact `fs/32` clock instead of per-glottal-cycle (`0.0` = off, `>0.5` = on).
    pub src_drift_fix: f64,
    /// P1-A: Passive Foster RL series viscothermal damping scale (`× r`, `0.0` = off, bit-identical).
    pub visc_hi_scale: f64,
    /// P1-A: Corner Hz for series viscothermal RL branch (`0.0` = default 2400 Hz).
    pub visc_hi_hz: f64,
    /// P1-B: High-F0 glottal closure rebound & fillet sharpening (`0.0` = off, bit-identical).
    pub closure_rebound: f64,
    /// P1-C: Power-bounded `max(0, Δp·U)` unsteady jet/burst vortex state blend (`0.0` = off, bit-identical).
    pub jet_vortex: f64,
    /// V5: Independent scale for passive RLC B2 (1760 Hz) wall notch damper (`None` = default 1.0).
    pub mod0_b2_scale: Option<f64>,
    /// V5: Independent scale for passive RLC B3 (2950 Hz) wall notch damper (`None` = default 1.0).
    pub mod0_b3_scale: Option<f64>,
    /// V5: SpokenPropagation `hf_air` lowpass corner Hz (`None` = default 13500 Hz; >=0.48*fs = bypass).
    pub hf_air_hz: Option<f64>,
    /// V5: Scale on female-only `body.open_phase` zipper contact widening (`None` = default 1.0).
    pub female_contact_widen: Option<f64>,
    /// V5: Epilarynx neural residual fix (`0`=legacy NEUTRAL 0.0, `1`=speaker baseline, `2`=skip spline).
    pub epilarynx_fix: f64,
    /// V5: Exact `min(1, weight/2)` + `strength=6` aspiration VOT inversion (`>0.5` = on).
    pub vot_fix: f64,
    /// V5: Keep utterance-final stop burst breath window un-clipped past `breath_end` (`>0.5` = on).
    pub final_burst_fix: f64,
    /// V5: Bounded sub-stepping in `ArticulatorBank` for unstable fast flaps (`>0.5` = on).
    pub artic_stable: f64,
    /// V5: Gate independent ports when adjacent non-fixed node is closed (`>0.5` = on).
    pub closed_port_fix: f64,
    /// Enable the V6 physical glottis above 0.5. The four controls below are dormant otherwise.
    pub glottis_v6: f64,
    pub v6_perturb: f64,
    pub v6_slice_asym: f64,
    pub v6_oq_cap: f64,
    pub v6_asp_diss: f64,
    /// Independent V6 acoustic switches, each enabled strictly above 0.5.
    pub v6_dual_area: f64,
    pub v6_jet_continuous: f64,
    pub v6_rad_align: f64,
    /// Opt-in English short-line, phrase intonation and closure timing controls.
    pub v6_short_chcf: f64,
    pub v6_phrase_q: f64,
    pub v6_event_plan: f64,
}

impl SpokenV2Tuning {
    pub fn p2_enabled(&self) -> bool {
        self.v6_dual_area > 0.5 || self.v6_jet_continuous > 0.5 || self.v6_rad_align > 0.5
    }

    pub fn v6_enabled(&self) -> bool {
        self.glottis_v6 > 0.5 || self.p2_enabled()
            || self.v6_short_chcf > 0.5 || self.v6_phrase_q > 0.5 || self.v6_event_plan > 0.5
    }
}

impl Default for SpokenV2Tuning {
    fn default() -> Self {
        Self {
            obstruent_protect: 0.0,
            male_down_slope: 0.0,
            high_f0_smooth: 0.0,
            high_f0_larynx: 0.0,
            syll_asym_dyn: 0.0,
            prop_hp_hz: 0.0,
            prop_mid_hz: 0.0,
            prop_mid_db: None,
            prop_wet: None,
            prop_velvet: 0.0,
            wall_rad_hp_hz: 0.0,
            thermal_lo_scale: 0.0,
            thermal_lo_hz: 0.0,
            ventricle_area: 0.0,
            sublingual_area: 0.0,
            buccal_area: 0.0,
            alv_boost_scale: 0.0,
            lip_rad_fix: 0.0,
            src_drift_fix: 0.0,
            visc_hi_scale: 0.0,
            visc_hi_hz: 0.0,
            closure_rebound: 0.0,
            jet_vortex: 0.0,
            mod0_b2_scale: None,
            mod0_b3_scale: None,
            hf_air_hz: None,
            female_contact_widen: None,
            epilarynx_fix: 0.0,
            vot_fix: 0.0,
            final_burst_fix: 0.0,
            artic_stable: 0.0,
            closed_port_fix: 0.0,
            glottis_v6: 0.0,
            v6_perturb: DEFAULT_GLOTTIS.v6_perturb,
            v6_slice_asym: DEFAULT_GLOTTIS.v6_slice_asym,
            v6_oq_cap: DEFAULT_GLOTTIS.v6_oq_cap,
            v6_asp_diss: 1.0,
            v6_dual_area: 0.0,
            v6_jet_continuous: 0.0,
            v6_rad_align: 0.0,
            v6_short_chcf: 0.0,
            v6_phrase_q: 0.0,
            v6_event_plan: 0.0,
        }
    }
}

/// Closure and skew of the area pulse. The closure steepens only above the speaking effort:
/// Gauffin and Sundberg 1989, as cited by Sundberg (STL-QPSR 2–3/1994), have the source partials
/// near 3 kHz rising about half again as much as those near 500 Hz when the voice gets louder.
fn glottal_shape(s: VoiceSource, effort: f64) -> (f64, f64) {
    let bright = s.brightness - DEFAULT_SOURCE.brightness;
    let by_tension = 0.4 * s.tension + 1.375 * js_max(0.0, s.tension - 0.6);
    let over = js_max(0.0, effort - SPEAKING_EFFORT);
    let sharp = clamp(by_tension + 0.8 * bright + 0.30 * over, 0.0, 1.0);
    let skew = 0.56 + 0.16 * s.tension + 0.2 * bright;
    (sharp, skew)
}

/// Partial live tuning overrides for the spoken-English voice stack (Exps 200–239+).
/// Unset fields keep whatever `set_spoken_english` or the constructor set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SpeechTuningPatch {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chink_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oq_offset: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f0_per_cm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort_sharp: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheen_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phrase_rough: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artic_zeta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lip_rad: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wall_damping: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turb_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nasal_open: Option<f64>,
}

/// `Partial<VoiceSource>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SourcePatch {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f0: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub glide: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pressure: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub breathiness: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tension: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fry: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vibrato_depth: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vibrato_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voiced: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brightness: Option<f64>,
}

impl SourcePatch {
    pub fn f0(f0: f64) -> Self {
        SourcePatch { f0: Some(f0), ..Default::default() }
    }
    /// `Object.assign(source, patch)`
    pub fn apply(&self, s: &mut VoiceSource) {
        macro_rules! set {
            ($($f:ident),*) => { $( if let Some(x) = self.$f { s.$f = x; } )* };
        }
        set!(f0, glide, pressure, breathiness, tension, fry, roughness, vibrato_depth, vibrato_rate, drift, voiced, brightness);
    }
    pub fn merge(&mut self, o: &SourcePatch) {
        macro_rules! set {
            ($($f:ident),*) => { $( if o.$f.is_some() { self.$f = o.$f; } )* };
        }
        set!(f0, glide, pressure, breathiness, tension, fry, roughness, vibrato_depth, vibrato_rate, drift, voiced, brightness);
    }
    pub fn from_source(s: &VoiceSource) -> Self {
        SourcePatch {
            f0: Some(s.f0),
            glide: Some(s.glide),
            pressure: Some(s.pressure),
            breathiness: Some(s.breathiness),
            tension: Some(s.tension),
            fry: Some(s.fry),
            roughness: Some(s.roughness),
            vibrato_depth: Some(s.vibrato_depth),
            vibrato_rate: Some(s.vibrato_rate),
            drift: Some(s.drift),
            voiced: Some(s.voiced),
            brightness: Some(s.brightness),
        }
    }
}

pub const SCOPE_POINTS: usize = 256;
const SCOPE_LEN: usize = 4096;

/// Scalars at the head of the flat telemetry block, in order: phLen, orLen, velumPort, f0, voicing,
/// pLung, outRms, noiseLevel, noiseNode, gate, clock, then the array lengths nArtic, nPh, nOr,
/// nScope, nActive. The arrays follow: artic, phAreas, orAreas, pressureRms (nPh+nOr),
/// flow (nPh+nOr), glottalArea (nScope), glottalFlow (nScope).
pub const TELE_HEADER: usize = 16;
/// Size of the active-label area: up to 4 × (length byte, 24 bytes).
pub const TELE_LABELS: usize = 4 * 25;

/// Fixed-size telemetry snapshot (~60 Hz) for visuals. Buffers are reused between snapshots.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceTelemetry {
    pub artic: Vec<f32>,
    pub ph_areas: Vec<f32>,
    pub or_areas: Vec<f32>,
    pub ph_len: f64,
    pub or_len: f64,
    pub pressure_rms: Vec<f32>,
    pub flow: Vec<f32>,
    pub velum_port: f64,
    pub glottal_area: Vec<f32>,
    pub glottal_flow: Vec<f32>,
    pub f0: f64,
    pub voicing: f64,
    pub p_lung: f64,
    pub out_rms: f64,
    pub noise_level: f64,
    pub noise_node: i32,
    pub gate: f64,
    /// voice clock (s) for score playheads
    pub clock: f64,
    /// labels of gestures active now (at most 4)
    pub active: Vec<Label>,
}

impl VoiceTelemetry {
    /// The snapshot as one flat block (see [`TELE_HEADER`]) and its active labels. Allocates only
    /// if `block` lacks the capacity.
    pub fn write_flat(&self, block: &mut Vec<f64>, labels: &mut [u8]) {
        let t = self;
        block.clear();
        block.extend_from_slice(&[t.ph_len, t.or_len, t.velum_port, t.f0, t.voicing, t.p_lung, t.out_rms, t.noise_level, t.noise_node as f64, t.gate, t.clock]);
        block.extend_from_slice(&[t.artic.len() as f64, t.ph_areas.len() as f64, t.or_areas.len() as f64, t.glottal_area.len() as f64, t.active.len() as f64]);
        debug_assert_eq!(block.len(), TELE_HEADER);
        for arr in [&t.artic, &t.ph_areas, &t.or_areas, &t.pressure_rms, &t.flow, &t.glottal_area, &t.glottal_flow] {
            block.extend(arr.iter().map(|x| *x as f64));
        }
        for (i, l) in t.active.iter().enumerate() {
            let bytes = l.as_bytes();
            labels[i * 25] = bytes.len() as u8;
            labels[i * 25 + 1..i * 25 + 1 + bytes.len()].copy_from_slice(bytes);
        }
    }

    /// Room for every array at `n_tract` tube sections, so later snapshots of up to that size don't
    /// allocate. `block` is the flat block for [`VoiceTelemetry::write_flat`].
    pub fn reserve(&mut self, n_tract: usize, block: &mut Vec<f64>) {
        fn room<T>(v: &mut Vec<T>, n: usize) {
            v.reserve(n.saturating_sub(v.len()));
        }
        room(&mut self.artic, N_ARTIC);
        room(&mut self.ph_areas, n_tract);
        room(&mut self.or_areas, n_tract);
        room(&mut self.pressure_rms, n_tract);
        room(&mut self.flow, n_tract);
        room(&mut self.glottal_area, SCOPE_POINTS);
        room(&mut self.glottal_flow, SCOPE_POINTS);
        room(&mut self.active, 4);
        room(block, TELE_HEADER + N_ARTIC + 4 * n_tract + 2 * SCOPE_POINTS);
    }
}

#[derive(Clone, Debug)]
pub struct HumanVoice {
    pub fs_out: f64,
    pub m: usize,
    pub fs: f64,
    pub airway: HumanAirway,
    pub glottis: crate::sources::glottis::ParametricGlottis,
    pub two_mass: crate::sources::two_mass::TwoMassGlottis,
    two_mass_on: bool,
    two_mass_adduct_bias: f64,
    two_mass_post_gap_bias: f64,
    pub artic: ArticulatorBank,
    pub source: VoiceSource,
    dec: Decimator,
    /// internal samples per control step
    ctrl_every: usize,
    ctrl_counter: i64,
    /// breath gate 0..1 (note on/off)
    pub gate: f64,
    gate_target: f64,
    /// time left (s) during which a release of the gate follows the score's own breath ramp
    score_breath_hold: f64,
    p_lung: f64,
    /// lung pressure applied this sample, ramped toward `p_lung` across the control block
    p_lung_now: f64,
    p_lung_step: f64,
    /// the lung port's flow below its corner (cm³/s)
    lung_flow: f64,
    f0: f64,
    pub output_gain: f64,
    /// Constructor output gain, before the spoken-English male trim.
    gain_base: f64,
    dc_x: f64,
    dc_y: f64,
    dc_coef: f64,
    // telemetry accumulators
    telemetry: bool,
    rms_acc: Vec<f64>,
    rms_count: u32,
    flow_sm: Vec<f64>,
    scope_area: Vec<f32>,
    scope_flow: Vec<f32>,
    scope_pos: usize,
    cycle_starts: [usize; 8],
    cycle_idx: usize,
    last_phase: f64,
    out_acc: f64,
    out_count: u32,
    sub: u32,
    /// gestural score and voice clock (s)
    pub score: GestureScore,
    pub clock: f64,
    blend: [Blended; N_CONTROL],
    base_abduction: f64,
    base_closure: f64,
    score_f0: Option<f64>,
    lim_env: f64,
    lim_hold: i64,
    lim_hold_n: i64,
    lim_release: f64,
    /// tissue may compress this far (cm) before the palate stops the articulator
    pub max_penetration: f64,
    /// pitch bend (ratio), on top of whatever sets the pitch
    pub bend: f64,
    /// White jitter/shimmer floor. Experiment 153 left 0.0021 and 0.02; speech can zero both.
    jitter_floor: f64,
    shimmer_floor: f64,
    /// Scale on the posterior glottal chink (1 = default; 0 = sealed closed phase for spoken English, exp 223).
    chink_scale: f64,
    /// Offset on modal open quotient (0 = default; +0.08 pairs with sealed closed phase in spoken English, exp 223).
    open_quotient_offset: f64,
    /// Spoken-English symmetric effort law: `(sharpness slope, total open-quotient slope)` per
    /// effort unit about [`SPEAKING_EFFORT`]. `None` keeps the one-sided closure of [`glottal_shape`]
    /// (singing, and speech that did not ask). The glottis still applies [`BUILTIN_OQ_PER_EFFORT`].
    speech_effort: Option<(f64, f64)>,
    /// Passive dF0/dP_sub in semitones per cmH₂O relative to [`REST_PRESSURE_CM`]. 0 leaves pitch
    /// independent of breath (singing and default speech).
    f0_per_cm: f64,
    /// Time constant (s) while a scored F0 gesture is active. Spoken English sets a shorter one.
    scored_f0_glide: f64,
    /// Spoken-English profile is on. Singing and other languages leave this false and stay
    /// bit-identical: sheen gain 0, no phrase roughness, no male closure offset.
    spoken: bool,
    /// `open_phase` near 0 (adult male template). Female and child keep the softer source.
    male_presence: bool,
    /// Live multiplier on closed-phase sheen (1.0 = spoken-English baseline).
    sheen_scale: f64,
    /// Open-phase pitch-synchronous glottal jet aspiration scale (0.0 = off, bit-identical).
    open_aspiration: f64,
    /// Sub-2 kHz flow-modulated open-phase glottal jet aspiration scale (0.0 = off, bit-identical).
    open_asp_low: f64,
    /// Glottal turbulence bandpass frequency scale (1.0 = 1.5–4.5 kHz baseline).
    sheen_band_scale: f64,
    /// Live phrase-final roughness ramp over the last quarter of the phrase (`PHRASE_ROUGH` default).
    phrase_rough: f64,
    /// Breath-span of the scheduled spoken phrase (voice clock). Empty until a breath gesture arrives.
    phrase_t0: f64,
    phrase_t1: f64,
    /// Kinematic zipper glottis configuration (disabled by default; enabled in spoken English).
    zipper: ZipperConfig,
    /// Habitual speaker articulatory setting offsets (zero by default, bit-identical when zero).
    setting_bias: ArticSettingBias,
    /// Decoupled vocal-fold amplitude & glottic duct multiplier (1.0 = exact BodyMix baseline).
    fold_length_scale: f64,
    /// Decoupled vocal-fold modal open-phase bias (0.0 = exact BodyMix baseline).
    fold_open_phase_bias: f64,
    /// Speaker multiplier on spoken sonorant glottal shading (1.0 = exact SPOKEN default).
    sonorant_shade_scale: f64,
    /// Spoken-English v2 micro-dynamics & obstruent-protection tuning (zero = bit-identical legacy).
    v2_tuning: SpokenV2Tuning,
    /// Pure-physical 3D torso/booth propagation stage (bypassed when `!spoken`).
    propagation: SpokenPropagation,
    /// Speaker resting epilarynx setting (tracked for `CHCV0002` zero-overhead conditioning).
    epilarynx_rest: f64,
    /// Optional per-syllable glottal source dynamics spans `[t0, t1, d_oq, d_asym, d_asp]`.
    /// Empty by default (zero cost, bit-identical). Uploaded off the audio thread via `set_src_spans`.
    src_spans: Vec<[f64; 5]>,
    /// Physiological residuals on the voice clock, starting at t = 0.
    motor_track: Vec<[f64; 12]>,
    /// Pre-residual values, including parameters held across blocks without a zipper.
    motor_source_base: Option<[f64; 4]>,
}

/// White jitter/shimmer floor (experiment 153). Spoken English zeroes both.
const DEFAULT_JITTER_FLOOR: f64 = 0.0021;
const DEFAULT_SHIMMER_FLOOR: f64 = 0.02;

/// How many times the airway is oversampled at this output rate: the smallest factor that puts
/// the simulation above 60 kHz (2× at 44.1 and 48 kHz, 1× at 88.2 and 96 kHz). The tubes keep a
/// minimum section count, so a lower simulation rate makes the sections shorter than one step of
/// sound and the airway blows up: at 2× a 16 kHz output (a Bluetooth headset's) went NaN within a
/// second, and 24 kHz ran at the limiter ceiling (issue #33).
pub fn oversample_for(fs_out: f64) -> usize {
    js_max(1.0, (60000.0 / fs_out).floor() + 1.0) as usize
}

impl HumanVoice {
    /// A voice rendering at `fs_out`, simulating at `fs_out · oversample`.
    pub fn new(fs_out: f64, body: HumanBody, oversample: usize) -> Self {
        let m = oversample;
        let fs = fs_out * m as f64;
        let male_presence = male_anatomy(body.open_phase);
        let airway = HumanAirway::new(fs, body);
        let n_tract = airway.n_ph + airway.n_or;
        let mut v = HumanVoice {
            fs_out,
            m,
            fs,
            airway,
            glottis: crate::sources::glottis::ParametricGlottis::new(fs),
            two_mass: crate::sources::two_mass::TwoMassGlottis::new(fs, body.scale),
            two_mass_on: false,
            two_mass_adduct_bias: 0.0,
            two_mass_post_gap_bias: 0.0,
            artic: ArticulatorBank::new(),
            source: DEFAULT_SOURCE,
            dec: Decimator::new(m),
            ctrl_every: 64 * m,
            ctrl_counter: 0,
            gate: 0.0,
            gate_target: 0.0,
            score_breath_hold: 0.0,
            p_lung: 0.0,
            p_lung_now: 0.0,
            p_lung_step: 0.0,
            lung_flow: 0.0,
            f0: DEFAULT_SOURCE.f0,
            output_gain: 5.5e-7,
            gain_base: 5.5e-7,
            dc_x: 0.0,
            dc_y: 0.0,
            dc_coef: exp((-2.0 * PI * 25.0) / fs_out),
            telemetry: true,
            rms_acc: vec![0.0; n_tract],
            rms_count: 0,
            flow_sm: vec![0.0; n_tract],
            scope_area: vec![0.0; SCOPE_LEN],
            scope_flow: vec![0.0; SCOPE_LEN],
            scope_pos: 0,
            cycle_starts: [0; 8],
            cycle_idx: 0,
            last_phase: 0.0,
            out_acc: 0.0,
            out_count: 0,
            sub: 0,
            score: GestureScore::new(),
            clock: 0.0,
            blend: [Blended::default(); N_CONTROL],
            base_abduction: 0.0,
            base_closure: 0.0,
            score_f0: None,
            lim_env: 0.0,
            lim_hold: 0,
            lim_hold_n: crate::math::js_round(0.025 * fs_out) as i64,
            lim_release: exp(-1.0 / (0.2 * fs_out)),
            max_penetration: 0.1,
            bend: 1.0,
            jitter_floor: DEFAULT_JITTER_FLOOR,
            shimmer_floor: DEFAULT_SHIMMER_FLOOR,
            chink_scale: 1.0,
            open_quotient_offset: 0.0,
            speech_effort: None,
            f0_per_cm: 0.0,
            scored_f0_glide: SCORED_F0_GLIDE,
            spoken: false,
            male_presence,
            sheen_scale: 1.0,
            open_aspiration: 0.0,
            open_asp_low: 0.0,
            sheen_band_scale: 1.0,
            phrase_rough: PHRASE_ROUGH,
            phrase_t0: f64::MAX,
            phrase_t1: 0.0,
            zipper: ZipperConfig::off(),
            setting_bias: ArticSettingBias::default(),
            fold_length_scale: 1.0,
            fold_open_phase_bias: 0.0,
            sonorant_shade_scale: 1.0,
            v2_tuning: SpokenV2Tuning::default(),
            propagation: SpokenPropagation::new(fs_out),
            epilarynx_rest: if male_presence { 0.8397 } else { 0.59 },
            src_spans: Vec::new(),
            motor_track: Vec::new(),
            motor_source_base: None,
        };
        let x = v.artic.x;
        v.airway.apply(&x, 0.0);
        v.airway.net.snap_to_targets();
        // a level match: at their higher f0 smaller bodies radiate more for the same flow, since the
        // output is the flow's derivative (a ramp from the adult female's scale up to the adult
        // male's, so blended bodies have no step)
        let sc = v.airway.body.scale;
        v.output_gain *= if sc >= 1.0 {
            1.0
        } else if sc <= 0.9 {
            0.875
        } else {
            0.875 + 0.125 * (sc - 0.9) / 0.1
        };
        v.gain_base = v.output_gain;
        v.apply_source();
        v
    }

    /// The defaults the browser uses: male body, oversampled by [`oversample_for`].
    pub fn with_defaults(fs_out: f64) -> Self {
        Self::new(fs_out, BODY_MALE, oversample_for(fs_out))
    }

    pub fn set_articulation(&mut self, values: &ArticPatch, tip_free: Option<bool>) {
        if let Some(t) = tip_free {
            self.artic.tip_free = t;
        }
        if let Some(e) = values.get(ArticKey::Epilarynx) {
            self.epilarynx_rest = clamp(e, 0.0, 1.0);
        }
        self.artic.set_target(values);
        self.sync_cavity_voice_cond();
    }

    pub fn set_source(&mut self, values: &SourcePatch) {
        values.apply(&mut self.source);
        self.apply_source();
        self.sync_cavity_voice_cond();
    }

    /// Speaking can drop the white jitter/shimmer floor. Roughness still adds both.
    pub fn set_perturbation_floor(&mut self, jitter: f64, shimmer: f64) {
        self.jitter_floor = jitter;
        self.shimmer_floor = shimmer;
    }

    /// Scale the posterior glottal chink (1 = constructor default; 0 = sealed closed phase for
    /// spoken English, experiment 223). Re-applies the source so the glottis sees it immediately.
    pub fn set_chink_scale(&mut self, scale: f64) {
        self.chink_scale = js_max(0.0, scale);
        self.apply_source();
    }

    /// Offset the modal open quotient (0 = constructor default; +0.08 pairs with a sealed closed
    /// phase in spoken English, experiment 223). Re-applies the source immediately.
    pub fn set_open_quotient_offset(&mut self, offset: f64) {
        self.open_quotient_offset = offset;
        self.apply_source();
    }

    /// Posterior chink scale (1 = constructor; 0 = sealed closed phase).
    pub fn chink_scale(&self) -> f64 {
        self.chink_scale
    }

    /// Modal open-quotient offset (0 = constructor).
    pub fn open_quotient_offset(&self) -> f64 {
        self.open_quotient_offset
    }

    /// Spoken-English symmetric effort → glottal shape. `sharp_slope` is d(closure sharpness)/d(effort)
    /// about the speaking effort, replacing the one-sided `max(0, effort − 0.5)` term (legacy slope
    /// 0.30, loud-only). `oq_slope` is the *total* d(open quotient)/d(effort); the glottis already
    /// contributes −0.18, and only the difference is written onto the parameter. Singing never calls
    /// this. Neither slope is a tension jump: both track the breath that is already in the score.
    pub fn set_speech_effort_shape(&mut self, sharp_slope: f64, oq_slope: f64) {
        self.speech_effort = Some((sharp_slope, oq_slope));
    }

    /// Current spoken-English symmetric effort slopes, or `None` (legacy one-sided closure).
    pub fn speech_effort_shape(&self) -> Option<(f64, f64)> {
        self.speech_effort
    }

    /// Passive subglottal-pressure → F0 coupling, semitones per cmH₂O relative to 7.2 (Titze 1989,
    /// about 2–4 Hz/cmH₂O). 0 (the default) leaves pitch independent of breath. Applied in
    /// [`Self::control`] on top of the gliding target, and clamped to ±2.4 cmH₂O so a breath cutoff
    /// cannot dive the last voiced cycles. Singing leaves this at 0.
    pub fn set_pressure_f0_coupling(&mut self, semitones_per_cm: f64) {
        self.f0_per_cm = semitones_per_cm;
    }

    /// Current passive subglottal-pressure → F0 coupling (semitones per cmH₂O).
    pub fn pressure_f0_coupling(&self) -> f64 {
        self.f0_per_cm
    }

    /// Glide time constant (s) while a scored F0 gesture is active.
    pub fn scored_f0_glide(&self) -> f64 {
        self.scored_f0_glide
    }

    #[inline]
    fn effective_open_phase(&self) -> f64 {
        if self.fold_open_phase_bias == 0.0 {
            self.airway.body.open_phase
        } else {
            clamp(self.airway.body.open_phase + self.fold_open_phase_bias, -0.05, 0.25)
        }
    }

    /// Closure, skew and open quotient under the spoken-English effort law. Male anatomy adds
    /// [`MALE_SHARP_ADD`] and does not darken when effort falls below speaking pressure.
    /// A free function so `apply_source` can call it while `glottis.params` is borrowed.
    fn shaped_closure(&self, effort: f64) -> (f64, f64, f64) {
        let mds = if self.v2_tuning.male_down_slope > 0.0 { self.v2_tuning.male_down_slope } else { MALE_DOWN_SLOPE };
        shape_spoken_closure(self.source, self.effective_open_phase(), self.open_quotient_offset, self.speech_effort.unwrap_or((0.0, BUILTIN_OQ_PER_EFFORT)), self.spoken, self.male_presence, mds, effort)
    }

    /// Attach or clear optional `CHCV0002`..`CHCV0008` causal acoustic cavity weights (used only
    /// when `set_spoken_english(true)` and `cavity_enabled`). Allocates its FFT/ring buffers once; `render()` never allocates.
    pub fn set_cavity_weights(&mut self, weights: Option<Arc<CavityWeights>>) {
        self.sync_cavity_voice_cond();
        self.propagation.set_cavity(weights);
        if self.spoken {
            self.sync_spoken_cavity_voice();
        }
    }

    /// Enable or bypass the loaded acoustic cavity without dropping its weights or GPU state.
    pub fn set_cavity_enabled(&mut self, on: bool) {
        self.propagation.set_cavity_enabled(on);
        if self.spoken {
            self.sync_spoken_cavity_voice();
        }
    }

    /// Algorithmic streaming latency of the active acoustic cavity in output samples (0 when inactive or `CHCV0008`).
    pub fn cavity_latency_samples(&self) -> usize {
        if self.spoken { self.propagation.cavity_latency_samples() } else { 0 }
    }

    /// True when a `CHCV0008` whole-phrase non-causal acoustic cavity is loaded and active at 48 kHz.
    pub fn has_noncausal_cavity(&self) -> bool {
        self.spoken && self.propagation.has_active_noncausal_cavity()
    }

    /// Apply `CHCV0008` whole-phrase non-causal processing to raw 48 kHz FDTD audio (`sample-0` aligned).
    /// Returns `None` when `CHCV0008` is inactive (non-48 kHz, streaming V2..V7, or non-spoken mode).
    pub fn process_noncausal_phrase(&self, x48: &[f32], t0_sec: f64, seed: u32) -> Option<Vec<f32>> {
        if !self.spoken {
            return None;
        }
        self.propagation.process_noncausal_phrase(x48, t0_sec, seed)
    }

    /// Stage 1 of the hybrid WASM-DSP + WebGPU-Neural `CHCV0008` pipeline.
    pub fn chcv8_gpu_stage1(&self, x48: &[f32], t0_sec: f64, seed: u32, skip_s1: bool) -> Option<super::cavity::Chcv8GpuSession> {
        if !self.spoken {
            return None;
        }
        self.propagation.chcv8_gpu_stage1(x48, t0_sec, seed, skip_s1)
    }

    /// Stage 2 of the hybrid WASM-DSP + WebGPU-Neural `CHCV0008` pipeline.
    pub fn chcv8_gpu_stage2(&self, sess: &mut super::cavity::Chcv8GpuSession, draft_raw_head: &[f32]) -> Result<(), String> {
        if !self.spoken || self.propagation.physics_only {
            return Err("CHCV0008 inactive".to_string());
        }
        self.propagation.chcv8_gpu_stage2(sess, draft_raw_head)
    }

    /// Stage 3 of the hybrid WASM-DSP + WebGPU-Neural `CHCV0008` pipeline.
    pub fn chcv8_gpu_stage3(&self, sess: &super::cavity::Chcv8GpuSession, final_raw_head: &[f32]) -> Result<Vec<f32>, String> {
        if !self.spoken || self.propagation.physics_only {
            return Err("CHCV0008 inactive".to_string());
        }
        self.propagation.chcv8_gpu_stage3(sess, final_raw_head)
    }

    /// Match spoken glottal/propagation defaults to the active cavity stage:
    /// - Female: use the matched `p9` glottis when 48 kHz `CHCV0005..CHCV0008` is active,
    ///   otherwise keep Plan A Velvet Glottis (`CHCV0004` / non-48 kHz / raw FDTD).
    /// - Male: relax the 950 Hz scoop (`-2.5 -> -1.0 dB`) when 48 kHz `CHCV0008` is active
    ///   to lift 0.8-2 kHz mid-presence while preserving raw-FDTD nasal balance and chest warmth.
    fn sync_spoken_cavity_voice(&mut self) {
        // CJK (`cavity_lang > 0`) was trained on Plan A Velvet Glottis raw FDTD (`mid_db = -2.5` M,
        // `open_asp_low = 0.28` F); English (`cavity_lang == 0`) keeps its exact `CHCV0008` defaults.
        let en_cavity = self.propagation.cavity_lang() == 0;
        if self.male_presence {
            let mid_db = if en_cavity && self.propagation.has_active_noncausal_cavity() { -1.0 } else { -2.5 };
            self.propagation.set_v2_filters(0.0, 950.0, mid_db, 0.17);
            return;
        }
        let v5 = en_cavity && (self.propagation.has_active_cavity_v5() || self.propagation.has_active_noncausal_cavity());
        if v5 {
            self.open_asp_low = 0.08;
            self.open_aspiration = 0.06;
            self.propagation.set_chest_tilt(-0.48);
            self.propagation.set_directivity_db(-2.10);
            self.zipper.posterior_gap = 0.025;
            self.zipper.return_jitter = 0.25;
            self.zipper.zipper_wedge = 0.22;
            self.zipper.return_fillet_ms = 0.060;
            self.zipper.open_skew = 1.50;
        } else {
            self.open_asp_low = 0.28;
            self.open_aspiration = 0.16;
            self.propagation.set_chest_tilt(-0.56);
            self.propagation.set_directivity_db(-1.65);
            self.zipper.posterior_gap = 0.050;
            self.zipper.return_jitter = 0.12;
            self.zipper.zipper_wedge = 0.26;
            self.zipper.return_fillet_ms = 0.078;
            self.zipper.open_skew = 1.34;
        }
        let zip = self.zipper;
        self.set_zipper_config(zip);
        self.apply_source();
    }

    /// Upload text-conditioning spans `[t0, t1, f0..f14]` for `CHCV0002`. Does not reset the cavity clock.
    pub fn set_cavity_spans(&mut self, spans: &[[f64; 17]]) {
        self.propagation.set_cavity_spans(spans);
    }

    /// Spoken emotion one-hot for `CHCV0002`..`CHCV0008`. Remembered across a later [`Self::set_cavity_weights`].
    pub fn set_cavity_emotion(&mut self, emotion: Emotion) {
        self.propagation.set_cavity_emotion(emotion);
    }

    /// Continuous intensity (`0.0`..=`1.5`) for the active spoken cavity emotion.
    pub fn set_cavity_emotion_intensity(&mut self, intensity: f32) {
        self.propagation.set_cavity_emotion_intensity(intensity);
    }

    /// Voice summary last written into the cavity (profile scales, f0, epilarynx, breathiness).
    pub fn cavity_voice_cond(&self) -> CavityVoiceCond {
        self.propagation.voice_cond()
    }

    /// Emotion index last written into the cavity (`0` neutral … `4` surprise).
    pub fn cavity_emotion_id(&self) -> u8 {
        self.propagation.emotion_id_now()
    }

    /// Select active cavity language (`0` = English bit-identical, `1` = Mandarin, `2` = Japanese).
    pub fn set_cavity_lang(&mut self, lang: u8) {
        self.propagation.set_cavity_lang(lang);
        if self.spoken {
            self.sync_spoken_cavity_voice();
        }
    }

    pub fn cavity_lang(&self) -> u8 {
        self.propagation.cavity_lang()
    }

    /// Attach or clear optional `CHCL0003` CJK LoRA acoustic cavity adapter weights.
    pub fn set_cjk_lora_weights(&mut self, lora: Option<Arc<super::cavity::ChclWeights>>) {
        self.propagation.set_cjk_lora_weights(lora);
    }

    /// Attach or clear optional dedicated native Mandarin `CHCV0008` cavity weights (`cavity_lang == 1`).
    pub fn set_zh_cavity_weights(&mut self, zh: Option<Arc<CavityWeights>>) {
        self.propagation.set_zh_cavity_weights(zh);
    }

    /// Attach or clear optional dedicated native Japanese `CHCV0008` cavity weights (`cavity_lang == 2`).
    pub fn set_ja_cavity_weights(&mut self, ja: Option<Arc<CavityWeights>>) {
        self.propagation.set_ja_cavity_weights(ja);
    }

    fn cavity_f0_hz(&self) -> f64 {
        if (self.source.f0 - DEFAULT_SOURCE.f0).abs() > 1e-6 {
            self.source.f0
        } else if self.male_presence {
            84.5
        } else {
            168.0
        }
    }

    fn sync_cavity_voice_cond(&mut self) {
        let mut c = self.propagation.voice_cond();
        c.is_female = !self.male_presence;
        c.f0_hz = self.cavity_f0_hz();
        c.epilarynx = self.epilarynx_rest;
        c.breathiness = self.source.breathiness;
        self.propagation.set_cavity_voice_cond_full(c);
    }

    /// Toggle offline UI telemetry (glottal scope & pressure RMS stats); disable in headless render for speed.
    pub fn set_telemetry(&mut self, on: bool) {
        self.telemetry = on;
    }

    fn apply_v6_tuning(&mut self) {
        let t = &self.v2_tuning;
        let gp = &mut self.glottis.params;
        gp.glottis_v6 = t.glottis_v6 > 0.5;
        gp.v6_perturb = clamp(t.v6_perturb, 0.0, 2.0);
        gp.v6_slice_asym = clamp(t.v6_slice_asym, 0.0, 1.5);
        gp.v6_oq_cap = clamp(t.v6_oq_cap, 0.65, 0.88);
        self.airway.net.set_v6_asp_diss(if gp.glottis_v6 { t.v6_asp_diss } else { 0.0 });
        let init_dual = t.v6_dual_area > 0.5 && !self.airway.net.dual_area_enabled() && self.clock == 0.0;
        self.airway.net.set_dual_area(t.v6_dual_area > 0.5);
        self.airway.set_jet_continuous(t.v6_jet_continuous > 0.5);
        self.airway.net.set_rad_align(t.v6_rad_align > 0.5);
        self.propagation.physics_only = t.v6_enabled() || !self.motor_track.is_empty();
        if init_dual {
            // The rest pose was sampled before the job supplied its tuning.
            // Establish its arithmetic volumes without a startup −dV/dt pulse.
            self.airway.apply(&self.artic.x, 0.0);
            self.airway.net.snap_to_targets();
        }
    }

    /// Apply spoken-English v2 physics & micro-dynamics tuning overrides without allocating.
    pub fn set_v2_tuning(&mut self, t: SpokenV2Tuning) {
        self.v2_tuning = t;
        self.apply_v6_tuning();
        self.glottis.params.obstruent_protect = clamp(t.obstruent_protect, 0.0, 1.0);
        self.glottis.params.high_f0_smooth = clamp(t.high_f0_smooth, 0.0, 1.0);
        self.glottis.params.syll_asym_dyn = clamp(t.syll_asym_dyn, -0.5, 0.5);
        if t.prop_hp_hz > 0.0 || t.prop_mid_hz > 100.0 || t.prop_mid_db.is_some() || t.prop_wet.is_some() {
            let hp_hz = if t.prop_hp_hz > 0.0 { t.prop_hp_hz } else { self.propagation.hp_hz };
            let mid_hz = if t.prop_mid_hz > 100.0 { t.prop_mid_hz } else { self.propagation.mid_hz };
            let mid_db = t.prop_mid_db.unwrap_or(self.propagation.mid_db);
            let wet = t.prop_wet.unwrap_or(self.propagation.wet);
            self.propagation.set_v2_filters(hp_hz, mid_hz, mid_db, wet);
        }
        self.propagation.set_hf_air_hz(t.hf_air_hz.unwrap_or(0.0));
        self.propagation.set_velvet_mix(t.prop_velvet);
        self.airway.net.set_rlc_scale(0, t.mod0_b2_scale.unwrap_or(1.0));
        self.airway.net.set_rlc_scale(1, t.mod0_b3_scale.unwrap_or(1.0));
        self.artic.set_stable_substep(t.artic_stable > 0.5);
        self.airway.net.set_closed_port_fix(t.closed_port_fix > 0.5);
        self.airway.net.set_wall_rad_hp(t.wall_rad_hp_hz);
        if t.thermal_lo_scale > 0.0 {
            let lo_hz = if t.thermal_lo_hz > 0.0 { t.thermal_lo_hz } else { 700.0 };
            self.airway.net.set_thermal_loss_lo(t.thermal_lo_scale * 3.6e-5, lo_hz);
        } else {
            self.airway.net.set_thermal_loss_lo(0.0, 0.0);
        }
        self.airway.set_v2_organs(t.ventricle_area, t.sublingual_area, t.buccal_area);
        self.airway.set_alv_boost_scale(t.alv_boost_scale);
        self.airway.net.set_lip_rad_fix(t.lip_rad_fix);
        self.glottis.params.src_drift_fix = t.src_drift_fix > 0.5;
        if t.visc_hi_scale > 0.0 {
            let vhz = if t.visc_hi_hz > 0.0 { t.visc_hi_hz } else { 2400.0 };
            self.airway.net.set_visc_hi(t.visc_hi_scale, vhz);
        } else {
            self.airway.net.set_visc_hi(0.0, 0.0);
        }
        self.airway.net.set_jet_vortex(t.jet_vortex);
        self.glottis.params.closure_rebound = clamp(t.closure_rebound, 0.0, 1.0);
        self.apply_source();
    }

    /// 0 through the body of a spoken phrase, 1 across the last fifth. The rise is finished by
    /// 90% of the breath span, which is where Praat's phrase-tail harmonicity is measured.
    fn phrase_tail(&self, t: f64) -> f64 {
        let span = self.phrase_t1 - self.phrase_t0;
        if !(span > 0.05) {
            return 0.0;
        }
        smoothstep(0.72, 0.90, (t - self.phrase_t0) / span)
    }

    /// Configure the Birkholz–Titze kinematic zipper glottis directly.
    pub fn set_zipper_config(&mut self, cfg: ZipperConfig) {
        self.restore_motor_source();
        self.zipper = cfg;
        let gp = &mut self.glottis.params;
        gp.kinematic_zipper = cfg.enabled;
        gp.mucosal_lag = cfg.mucosal_lag;
        gp.zipper_wedge = cfg.zipper_wedge;
        gp.adduction_bias = cfg.adduction_bias;
        gp.return_fillet_ms = cfg.return_fillet_ms;
        gp.posterior_gap = cfg.posterior_gap;
        gp.skew2 = cfg.skew2;
        gp.source_drift = cfg.source_drift;
        gp.dp_couple = cfg.dp_couple;
        gp.onset_couple = cfg.onset_couple;
        gp.f0_tilt_couple = cfg.f0_tilt_couple;
        gp.return_jitter = cfg.return_jitter;
        gp.open_skew = cfg.open_skew;
        gp.oq_dyn = cfg.oq_dyn;
        gp.glottal_return_asym = cfg.glottal_return_asym;
        gp.subglottal_couple = cfg.subglottal_couple;
        gp.chest_subharm = cfg.chest_subharm;
    }

    #[inline]
    fn active_voicing(&self) -> f64 {
        if self.two_mass_on { self.two_mass.voicing } else { self.glottis.voicing }
    }

    /// Enable or disable the self-oscillating aero-elastic two-mass vocal fold model.
    pub fn set_two_mass(&mut self, on: bool) {
        self.two_mass_on = on;
        if on {
            self.two_mass.reset();
        }
    }

    /// Additional adduction & posterior-gap biases for calibrating the two-mass vocal folds.
    pub fn set_two_mass_biases(&mut self, adduct_bias: f64, post_gap_bias: f64) {
        self.two_mass_adduct_bias = adduct_bias;
        self.two_mass_post_gap_bias = post_gap_bias;
    }

    pub fn two_mass_enabled(&self) -> bool {
        self.two_mass_on
    }

    /// 0 on vowels and stops; ramps to 1 on voiced nasals and narrow oral approximants (/l, ɹ, w, j/).
    fn sonorant_shade(&self) -> f64 {
        let Some(frame) = self.airway.frame.as_ref() else { return 0.0 };
        let k2 = self.airway.body.scale * self.airway.body.scale;
        let nasal = smoothstep(0.04 * k2, 0.18 * k2, frame.velum_port);
        let mut oral_min = f64::INFINITY;
        for a in &self.airway.or_min {
            if *a < oral_min {
                oral_min = *a;
            }
        }
        let approx = smoothstep(0.04 * k2, 0.09 * k2, oral_min) * (1.0 - smoothstep(1.40 * k2, 2.10 * k2, oral_min));
        let voice = smoothstep(0.35, 0.70, self.active_voicing());
        voice * nasal.max(approx)
    }

    /// Spoken-English voice profile (experiments 220, 223, 225, 226 and 234), or the constructor defaults.
    ///
    /// On: jitter and shimmer floor 0 (roughness still adds both; a 0.5% jitter floor moved
    /// female HNR toward TSP but erased the male phrase-final HNR drop, experiment 233),
    /// voicing gate 45 Hz, seal rate 5 cm²/s (the constructor rate; 4 cm²/s let a coda /t/
    /// hiss through the approaching seal), chink scale 0 (a posterior gap of 0.002–0.017 cm²
    /// raised Praat harmonicity instead of lowering it), open-quotient offset +0.08 on a female
    /// or child body and 0 on the adult male (`open_phase` near 0), constriction, teeth, and
    /// glottal noise at 2.10×, 1.55×, and 1.40× the constructor gains (from `body.scale`, so a
    /// second call does not stack; 2× constriction with 1.1× teeth dropped that ratio by 5 dB
    /// and filled /ʃ z/ with low-band noise),
    /// breathiness 0.08, resting epilarynx 0.8, symmetric effort `(0.40, −0.25)` with the male
    /// downward slope frozen and a +0.15 closure offset, passive pressure→F0 coupling
    /// `0.45 st/cmH₂O`, and a 22 ms scored-F0 glide. A closed-phase sheen (not the chink) and a
    /// phrase-final roughness ramp run only while this is on. The performer's source glide is untouched.
    ///
    /// Off restores seal rate 5, chink scale 1, open-quotient offset 0, the jitter/shimmer floor,
    /// the constructor voicing-gate pole, breathiness 0.15, the 1/k³ noise gains, one-sided
    /// effort closure, zero pressure→F0 coupling, zero sheen, the 30 ms scored-F0 glide, and
    /// [`WALL_CHEEK`] on the pharynx and oral tubes. The piriform fossa is the cheek either way.
    /// Epilarynx belongs to the next articulation: turning the profile off leaves it.
    pub fn set_spoken_english(&mut self, on: bool) {
        self.spoken = on;
        self.sheen_scale = if on { SPOKEN_SHEEN_SCALE } else { 1.0 };
        self.open_aspiration = 0.0;
        self.open_asp_low = 0.0;
        self.sheen_band_scale = 1.0;
        self.airway.net.set_sheen_open_gain(0.0);
        self.airway.net.set_open_asp_low_gain(0.0);
        self.airway.net.set_sheen_band_scale(1.0);
        self.phrase_rough = PHRASE_ROUGH;
        self.output_gain = self.gain_base * if !on { 1.0 } else if self.male_presence { MALE_LEVEL } else { FEMALE_LEVEL };
        if !on {
            self.phrase_t0 = f64::MAX;
            self.phrase_t1 = 0.0;
            self.airway.net.set_sheen_gain(0.0);
            self.setting_bias = ArticSettingBias::default();
            self.fold_length_scale = 1.0;
            self.fold_open_phase_bias = 0.0;
            self.sonorant_shade_scale = 1.0;
            self.v2_tuning = SpokenV2Tuning::default();
            self.apply_v6_tuning();
            self.glottis.params.obstruent_protect = 0.0;
            self.glottis.params.high_f0_smooth = 0.0;
            self.glottis.params.syll_asym_dyn = 0.0;
            self.glottis.params.vowel_gate = 1.0;
            self.propagation.set_v2_filters(0.0, 950.0, -2.5, 0.17);
            self.propagation.set_hf_air_hz(0.0);
            self.propagation.set_velvet_mix(0.0);
            self.airway.net.set_rlc_scale(0, 1.0);
            self.airway.net.set_rlc_scale(1, 1.0);
            self.artic.set_stable_substep(false);
            self.airway.net.set_closed_port_fix(false);
            self.airway.net.set_wall_rad_hp(0.0);
            self.airway.net.set_thermal_loss_lo(0.0, 0.0);
            self.airway.set_v2_organs(0.0, 0.0, 0.0);
            self.airway.set_alv_boost_scale(1.0);
            self.airway.net.set_lip_rad_fix(0.0);
            self.glottis.params.src_drift_fix = false;
            self.airway.net.set_visc_hi(0.0, 0.0);
            self.airway.net.set_jet_vortex(0.0);
            self.glottis.params.closure_rebound = 0.0;
            self.propagation.set_chest_tilt(0.0);
            self.propagation.set_chest_freq_hz(200.0);
            self.propagation.set_directivity_db(0.0);
            self.airway.reset_profile_scales();
            self.airway.set_mod0_mode(0);
            let ph = self.airway.pharynx;
            let or = self.airway.oral;
            self.airway.net.set_tube_wall_radiation(ph, 0.55);
            self.airway.net.set_tube_wall_radiation(or, 0.55);
            self.glottis.params.abduct_scale = 1.0;
            self.glottis.threshold = 2.5 * CM_H2O;
        }
        if on {
            let k2 = self.airway.body.scale * self.airway.body.scale;
            self.glottis.params.abduct_scale = k2;
            // Titze (1992): thinner/shorter female vocal folds have a slightly higher phonation
            // threshold pressure than male folds, cutting voiced stop-closure bleed cleanly.
            self.glottis.threshold = (if self.male_presence { 3.0 } else { 3.4 }) * CM_H2O;
        }
        self.set_perturbation_floor(if on { 0.0018 } else { DEFAULT_JITTER_FLOOR }, if on { 0.0 } else { DEFAULT_SHIMMER_FLOOR });
        self.glottis.set_voice_pole_hz(if on { 45.0 } else { DEFAULT_VOICE_POLE_HZ });
        self.airway.seal_rate = if on { 10.0 } else { 5.0 };
        self.airway.lip_open_rate = if on { 14.0 } else { 7.0 };
        self.propagation.reset();
        let mut gain = constructor_noise_gain(self.airway.body.scale);
        if on {
            gain.constriction *= SPOKEN_CONSTRICTION_GAIN;
            gain.teeth *= SPOKEN_TEETH_GAIN;
            gain.glottis *= 1.40;
        }
        self.airway.noise_gain = gain;
        self.glottis.params.high_f0_oq = if on { SPOKEN_HIGH_F0_OQ } else { 0.0 };
        self.speech_effort = if on { Some(SPOKEN_EFFORT_SHAPE) } else { None };
        self.f0_per_cm = if on { SPOKEN_F0_PER_CM } else { 0.0 };
        // Scored pitch only. The performer's `source.glide` still applies when no F0 gesture
        // is active, and singing never takes this branch.
        self.scored_f0_glide = if on { SPOKEN_SCORED_F0_GLIDE } else { SCORED_F0_GLIDE };
        // Experiment 227: slightly overdamped articulators (ζ = 1.15) and 1.5× Flanagan lip
        // radiation aperture on the sealed-chink spoken English tract. Singing keeps ζ = 1.0
        // and geometric lip radiation (1.0). The labiodental tuck stays critical (ζ = 1):
        // at 1.15 the 10 Hz lip arrives late, so /f/ is still an open /h/ when the glottis
        // is already apart. The tongue tip stays at 1.15 with the other articulators;
        // critical damping there deleted running /ɹ/.
        self.artic.set_zeta_all(if on { 1.10 } else { 1.0 });
        if on {
            self.artic.set_zeta(ArticKey::Labiodental, 1.0);
        }
        let rl = self.airway.rad_lips;
        self.airway.net.set_lip_radiation(rl, if on { 1.35 } else { 1.0 });
        // Spoken damping only. Off, and any voice that never turns this on, keeps WALL_CHEEK,
        // which is what the tubes were built with, so singing and the default voice stay put.
        self.airway.set_pharynx_oral_walls(if on { SPOKEN_PHARYNX_WALL } else { WALL_CHEEK }, if on { SPOKEN_ORAL_WALL } else { WALL_CHEEK });
        self.airway.set_spoken_nasal(on);
        self.airway.set_spoken_noise(on);
        self.airway.set_spoken_pharynx_scale(if on { SPOKEN_PHARYNX_SCALE } else { 1.0 });
        self.airway.set_spoken_biomimetic(on);
        if on {
            let ph = self.airway.pharynx;
            let or = self.airway.oral;
            self.airway.net.set_tube_wall_radiation(ph, super::human_airway::SPOKEN_WALL_RADIATION);
            self.airway.net.set_tube_wall_radiation(or, super::human_airway::SPOKEN_WALL_RADIATION);
            if !self.male_presence {
                // Phase 4 spoken-female tract spectral balance:
                // Keep passive RLC B2/B3 wall damping (mod0_mode = 1) with anatomical 2800 Hz / 1.0x
                // viscothermal loss, balanced 0.72 Flanagan baffle, and -0.60 dB directivity so female
                // speech lifts the 8-12 kHz air band cleanly without +8 dB 1.5-7 kHz harshness on stops.
                self.propagation.set_v2_filters(0.0, 950.0, -2.5, 0.13);
                self.airway.set_mod0_mode(1);
                self.phrase_rough = 0.05;
                self.sheen_scale = SPOKEN_SHEEN_SCALE * 0.45;
                self.open_asp_low = 0.28;
                self.open_aspiration = 0.16;
                self.airway.set_profile_lip_baffle(Some(0.72));
                self.airway.set_profile_biomimetic_overrides(None, None, Some(1.0), None);
                self.airway.set_profile_thermal_hz(Some(2800.0));
                self.airway.set_profile_fossa(Some(0.94), Some(1.45), Some(1.12));
                self.airway.set_profile_tract_scales(Some(0.95), Some(1.06), None, None, None);
                self.setting_bias.tb_x = 0.07;
                self.setting_bias.jaw = -0.03;
                self.airway.set_profile_voiced_noise_scale(Some(1.40));
                self.sonorant_shade_scale = 1.35;
            } else {
                self.airway.set_mod0_mode(0);
                self.open_asp_low = 0.14;
                self.open_aspiration = 0.08;
                self.airway.set_profile_lip_baffle(Some(0.50));
                self.airway.set_profile_area_scales(Some(0.76), None, Some(-0.24), None);
                self.airway.set_profile_tract_cos([
                    Some(0.16),
                    Some(0.20),
                    None, None, None, None, None, None, None, None, None, None, None, None, None, None,
                ]);
            }
            self.propagation.set_chest_tilt(if self.male_presence { -0.34 } else { -0.56 });
            self.propagation.set_directivity_db(if self.male_presence { 2.15 } else { -0.60 });
            self.airway.set_profile_mucosa(Some(0.62), None, Some(0.32));
        }
        let mut zip = if on { ZipperConfig::conversational(self.male_presence) } else { ZipperConfig::off() };
        if on && !self.male_presence {
            // Phase 5+7+Plan A spoken female Velvet Glottis organic perturbation & dephonation:
            // physiological posterior chink (0.050), gentler zipper closure (wedge 0.26, fillet
            // 0.078 ms, open_skew 1.34), calmed return jitter (0.12), slow source drift, 48 ms
            // correlated micro-perturbation, and progressive tail OQ relaxation.
            zip.posterior_gap = 0.050;
            zip.return_jitter = 0.12;
            zip.source_drift = 0.080;
            zip.subglottal_couple = 0.55;
            zip.zipper_wedge = 0.26;
            zip.return_fillet_ms = 0.078;
            zip.open_skew = 1.34;
            zip.corr_perturb = 1.0;
            zip.tail_oq = 0.045;
            zip.tail_creak = 0.06;
        } else if on {
            zip.return_jitter = 0.14;
            zip.source_drift = 0.050;
            zip.subglottal_couple = 0.35;
            zip.corr_perturb = 0.80;
            zip.tail_oq = 0.040;
            zip.tail_creak = 0.06;
        }
        self.set_zipper_config(zip);
        if on && (self.propagation.has_active_cavity_v5() || self.propagation.has_active_noncausal_cavity()) {
            self.sync_spoken_cavity_voice();
        }
        self.fold_open_phase_bias = if on { 0.035 } else { 0.0 };
        self.set_chink_scale(if on { 0.0 } else { 1.0 });
        // Holmberg, Hillman & Perkell (1988) conversational modal open quotient with the zipper
        // glottis: Male ~0.58 (-0.10 offset), Female ~0.62 (-0.12 offset on top of BODY_FEMALE's
        // +0.13 open_phase), eliminating +3 dB excess H1 boom while keeping clear modal F2/F3.
        self.set_open_quotient_offset(if on { if self.male_presence { -0.10 } else { -0.12 } } else { 0.0 });
        self.set_source(&SourcePatch {
            breathiness: Some(if on { 0.08 } else { DEFAULT_SOURCE.breathiness }),
            tension: Some(if on { if self.male_presence { 0.45217 } else { 0.40766 } } else { DEFAULT_SOURCE.tension }),
            brightness: Some(if on { if self.male_presence { 0.25648 } else { 0.25561 } } else { DEFAULT_SOURCE.brightness }),
            ..Default::default()
        });
        if on {
            let mut rest = ArticPatch::default();
            // Phase 1 Step 4 spoken-female epilaryngeal speaker's warmth (`0.59`, filling the
            // 2.0-2.6 kHz hollow scoop alongside `-2.1 dB` 4.8 kHz directivity & `-0.48` chest tilt).
            rest.set(ArticKey::Epilarynx, if self.male_presence { 0.8397 } else { 0.59 });
            self.set_articulation(&rest, None);
            self.artic.snap(&rest);
            let x = self.artic.x;
            self.airway.apply(&x, 0.0);
            self.airway.net.snap_to_targets();
        } else if self.clock == 0.0 {
            let x = self.artic.x;
            self.airway.apply(&x, 0.0);
            self.airway.net.snap_to_targets();
        }
        // Cavity conditioning returns to the mode's rest: unit tract scales, the spoken epilarynx
        // (or the 0.76 center when spoken English is off), and the source breathiness just applied.
        self.propagation.set_cavity_voice_cond_full(CavityVoiceCond {
            is_female: !self.male_presence,
            f0_hz: self.cavity_f0_hz(),
            pharynx_scale: 1.0,
            oral_scale: 1.0,
            epilarynx: if on { self.epilarynx_rest } else { 0.76 },
            breathiness: self.source.breathiness,
        });
    }

    /// Apply live spoken-English tuning overrides without allocating.
    /// Leaves unspecified fields untouched so calling with defaults stays bit-identical.
    pub fn set_speech_tuning(&mut self, t: &SpeechTuningPatch) {
        if let Some(c) = t.chink_scale {
            self.chink_scale = clamp(c, 0.0, 2.0);
        }
        if let Some(oq) = t.oq_offset {
            self.open_quotient_offset = clamp(oq, -0.20, 0.25);
        }
        if let Some(f0c) = t.f0_per_cm {
            self.f0_per_cm = clamp(f0c, 0.0, 2.0);
        }
        if let Some(es) = t.effort_sharp {
            let es = clamp(es, 0.0, 1.0);
            if self.spoken || es > 0.0 {
                let oq_s = self.speech_effort.map(|x| x.1).unwrap_or(SPOKEN_EFFORT_SHAPE.1);
                self.speech_effort = Some((es, oq_s));
            }
        }
        if let Some(sh) = t.sheen_scale {
            self.sheen_scale = clamp(sh, 0.0, 3.0);
        }
        if let Some(pr) = t.phrase_rough {
            self.phrase_rough = clamp(pr, 0.0, 0.45);
        }
        if let Some(z) = t.artic_zeta {
            let z = clamp(z, 0.6, 2.0);
            self.artic.set_zeta_all(z);
            if self.spoken {
                self.artic.set_zeta(ArticKey::Labiodental, 1.0);
            }
        }
        if let Some(lr) = t.lip_rad {
            let rl = self.airway.rad_lips;
            self.airway.net.set_lip_radiation(rl, clamp(lr, 0.5, 2.5));
        }
        if let Some(wd) = t.wall_damping {
            let wd = clamp(wd, 0.3, 2.5);
            let mut ph = if self.spoken { SPOKEN_PHARYNX_WALL } else { WALL_CHEEK };
            let mut or = if self.spoken { SPOKEN_ORAL_WALL } else { WALL_CHEEK };
            ph.resistance *= wd;
            or.resistance *= wd;
            self.airway.set_pharynx_oral_walls(ph, or);
        }
        if let Some(ts) = t.turb_scale {
            let ts = clamp(ts, 0.2, 2.5);
            let mut gain = constructor_noise_gain(self.airway.body.scale);
            if self.spoken {
                gain.constriction *= SPOKEN_CONSTRICTION_GAIN * ts;
                gain.teeth *= SPOKEN_TEETH_GAIN * ts;
                gain.glottis *= 1.40 * ts;
            } else {
                gain.constriction *= ts;
                gain.teeth *= ts;
                gain.glottis *= ts;
            }
            self.airway.noise_gain = gain;
        }
        if let Some(no) = t.nasal_open {
            self.airway.set_nasal_enabled(no >= 0.5);
        }
        self.apply_source();
    }

    /// Apply a physical speaker identity [`VoiceProfile`] without allocating.
    ///
    /// Unset (`None`) fields leave the current voice state untouched, so an empty profile is a
    /// bit-identical no-op. Call after [`Self::set_spoken_english`] when sculpting a spoken voice.
    pub fn apply_voice_profile(&mut self, profile: &VoiceProfile) {
        if profile.is_empty() {
            return;
        }
        let p = profile.clamped();
        self.airway.set_profile_tract_scales(p.pharynx_scale, p.oral_scale, p.trachea_scale, p.nasal_scale, p.nasal_coupling);
        self.airway.set_profile_biomimetic_overrides(p.vallecula_scale, p.sphenoid_scale, p.thermal_loss_scale, p.trachea_rad);
        self.airway.set_profile_thermal_hz(p.thermal_hz);
        self.airway.set_profile_lip_baffle(p.lip_baffle);
        self.airway.set_profile_mucosa(p.mucosa_r, p.mucosa_hz, p.oral_mucosa);
        self.airway.set_profile_area_scales(p.pharynx_area_scale, p.oral_area_scale, p.oral_area_taper, p.lip_area_scale);
        self.airway.set_profile_tract_cos([
            p.tract_cos1,
            p.tract_cos2,
            p.tract_cos3,
            p.tract_cos4,
            p.tract_cos5,
            p.tract_cos6,
            p.tract_cos7,
            p.tract_cos8,
            p.tract_cos9,
            p.tract_cos10,
            p.tract_cos11,
            p.tract_cos12,
            p.tract_cos13,
            p.tract_cos14,
            p.tract_cos15,
            p.tract_cos16,
        ]);
        self.airway.set_profile_fossa(p.fossa_scale, p.fossa_area_scale, p.fossa_asym);
        self.airway.set_profile_trachea_area(p.trachea_area_scale);
        self.airway.set_profile_sibilant_band(p.sibilant_band_scale);
        if let Some(vp) = p.voice_pole_hz {
            self.glottis.set_voice_pole_hz(vp);
        }
        if let Some(pr) = p.phrase_rough {
            self.phrase_rough = pr;
        }
        if let Some(az) = p.artic_zeta {
            self.artic.set_zeta_all(az);
            if self.spoken {
                self.artic.set_zeta(ArticKey::Labiodental, 1.0);
            }
        }
        if p.pharynx_wall_r.is_some() || p.oral_wall_r.is_some() || p.wall_mass_scale.is_some() {
            let mut ph = if self.spoken { SPOKEN_PHARYNX_WALL } else { WALL_CHEEK };
            let mut or = if self.spoken { SPOKEN_ORAL_WALL } else { WALL_CHEEK };
            if let Some(r) = p.pharynx_wall_r {
                ph.resistance *= r;
            }
            if let Some(r) = p.oral_wall_r {
                or.resistance *= r;
            }
            if let Some(m) = p.wall_mass_scale {
                ph.mass *= m;
                or.mass *= m;
            }
            self.airway.set_pharynx_oral_walls(ph, or);
        }
        if let Some(lr) = p.lip_radiation {
            let rl = self.airway.rad_lips;
            self.airway.net.set_lip_radiation(rl, lr);
        }
        if let Some(v) = p.larynx_offset {
            self.setting_bias.larynx = v;
        }
        if let Some(v) = p.root_offset {
            self.setting_bias.root = v;
        }
        if let Some(v) = p.velum_bias {
            self.setting_bias.velum = v;
        }
        if let Some(v) = p.jaw_offset {
            self.setting_bias.jaw = v;
        }
        if let Some(v) = p.lip_prot_offset {
            self.setting_bias.lip_prot = v;
        }
        if let Some(v) = p.tb_x_offset {
            self.setting_bias.tb_x = v;
        }
        if let Some(v) = p.tb_y_offset {
            self.setting_bias.tb_y = v;
        }
        if let Some(e) = p.epilarynx {
            let mut rest = ArticPatch::default();
            rest.set(ArticKey::Epilarynx, e);
            self.set_articulation(&rest, None);
            if self.clock == 0.0 {
                self.artic.snap(&rest);
            }
        }
        if let Some(f0) = p.f0_hz {
            self.source.f0 = f0;
            if self.clock == 0.0 {
                self.f0 = f0;
            }
        }
        if let Some(v) = p.pressure {
            self.source.pressure = v;
        }
        if let Some(v) = p.tension {
            self.source.tension = v;
        }
        if let Some(v) = p.brightness {
            self.source.brightness = v;
        }
        if let Some(v) = p.breathiness {
            self.source.breathiness = v;
        }
        if let Some(v) = p.roughness {
            self.source.roughness = v;
        }
        if let Some(d) = p.oq_delta {
            let base_oq = if self.spoken { if self.male_presence { -0.10 } else { -0.12 } } else { 0.0 };
            self.open_quotient_offset = clamp(base_oq + d, -0.26, 0.26);
        }
        if let Some(c) = p.chink_scale {
            self.chink_scale = c;
        }
        if let Some(s) = p.sheen_scale {
            self.sheen_scale = s;
        }
        if let Some(oa) = p.open_aspiration {
            self.open_aspiration = oa;
        }
        if let Some(oal) = p.open_asp_low {
            self.open_asp_low = oal;
        }
        if let Some(sb) = p.sheen_band_scale {
            self.sheen_band_scale = sb;
            self.airway.net.set_sheen_band_scale(sb);
        }
        if let Some(f0c) = p.f0_per_cm {
            self.f0_per_cm = f0c;
        }
        if let Some(jf) = p.jitter_floor {
            self.jitter_floor = jf;
        }
        if let Some(sf) = p.shimmer_floor {
            self.shimmer_floor = sf;
        }
        if let Some(gn) = p.glottal_noise_scale {
            let base_g = constructor_noise_gain(self.airway.body.scale).glottis;
            self.airway.noise_gain.glottis = base_g * (if self.spoken { 1.40 } else { 1.0 }) * gn;
        }
        if let Some(tn) = p.teeth_noise_scale {
            let base_t = constructor_noise_gain(self.airway.body.scale).teeth;
            self.airway.noise_gain.teeth = base_t * (if self.spoken { SPOKEN_TEETH_GAIN } else { 1.0 }) * tn;
        }
        if let Some(cn) = p.constriction_noise_scale {
            let base_c = constructor_noise_gain(self.airway.body.scale).constriction;
            self.airway.noise_gain.constriction = base_c * (if self.spoken { SPOKEN_CONSTRICTION_GAIN } else { 1.0 }) * cn;
        }
        if p.effort_sharp.is_some() || p.effort_oq.is_some() {
            let (cur_s, cur_o) = self.speech_effort.unwrap_or(SPOKEN_EFFORT_SHAPE);
            self.speech_effort = Some((p.effort_sharp.unwrap_or(cur_s), p.effort_oq.unwrap_or(cur_o)));
        }
        if p.zipper_wedge_ms.is_some()
            || p.return_fillet_ms.is_some()
            || p.skew2.is_some()
            || p.mucosal_lag.is_some()
            || p.tail_creak.is_some()
            || p.dp_couple.is_some()
            || p.onset_couple.is_some()
            || p.posterior_gap.is_some()
            || p.source_drift.is_some()
            || p.f0_tilt_couple.is_some()
            || p.return_jitter.is_some()
            || p.open_skew.is_some()
            || p.tail_oq.is_some()
            || p.oq_dyn.is_some()
        {
            let mut z = self.zipper;
            if let Some(v) = p.zipper_wedge_ms {
                z.zipper_wedge = v;
            }
            if let Some(v) = p.return_fillet_ms {
                z.return_fillet_ms = v;
            }
            if let Some(v) = p.skew2 {
                z.skew2 = v;
            }
            if let Some(v) = p.mucosal_lag {
                z.mucosal_lag = v;
            }
            if let Some(v) = p.tail_creak {
                z.tail_creak = v;
            }
            if let Some(v) = p.dp_couple {
                z.dp_couple = v;
            }
            if let Some(v) = p.onset_couple {
                z.onset_couple = v;
            }
            if let Some(v) = p.posterior_gap {
                z.posterior_gap = v;
            }
            if let Some(v) = p.source_drift {
                z.source_drift = v;
            }
            if let Some(v) = p.f0_tilt_couple {
                z.f0_tilt_couple = v;
            }
            if let Some(v) = p.return_jitter {
                z.return_jitter = v;
            }
            if let Some(v) = p.open_skew {
                z.open_skew = v;
            }
            if let Some(v) = p.tail_oq {
                z.tail_oq = v;
            }
            if let Some(v) = p.oq_dyn {
                z.oq_dyn = v;
            }
            if let Some(v) = p.glottal_return_asym {
                z.glottal_return_asym = v;
            }
            if let Some(v) = p.subglottal_couple {
                z.subglottal_couple = v;
            }
            if let Some(v) = p.chest_subharm {
                z.chest_subharm = v;
            }
            self.set_zipper_config(z);
        } else if p.glottal_return_asym.is_some() || p.subglottal_couple.is_some() || p.chest_subharm.is_some() {
            let mut z = self.zipper;
            if let Some(v) = p.glottal_return_asym {
                z.glottal_return_asym = v;
            }
            if let Some(v) = p.subglottal_couple {
                z.subglottal_couple = v;
            }
            if let Some(v) = p.chest_subharm {
                z.chest_subharm = v;
            }
            self.set_zipper_config(z);
        }
        if let Some(v) = p.fold_length_scale {
            self.fold_length_scale = clamp(v, 0.50, 1.65);
            self.airway.set_profile_fold_scale(Some(self.fold_length_scale));
        }
        if let Some(v) = p.fold_open_phase_bias {
            self.fold_open_phase_bias = clamp(v, -0.18, 0.18);
        }
        if let Some(v) = p.chest_tilt {
            self.propagation.set_chest_tilt(v);
        }
        if let Some(v) = p.chest_freq_hz {
            self.propagation.set_chest_freq_hz(v);
        }
        if let Some(v) = p.directivity_db {
            self.propagation.set_directivity_db(v);
        }
        if let Some(v) = p.sonorant_shade_scale {
            self.sonorant_shade_scale = clamp(v, 0.0, 1.80);
        }
        self.airway.set_profile_glottal_slit_scale(p.glottal_slit_scale);
        self.airway.set_profile_aspiration_hz(p.aspiration_hz);
        self.airway.set_profile_voiced_noise_scale(p.voiced_noise_scale);
        self.airway.set_profile_dyn_tract(
            p.dyn_jaw_cos1,
            p.dyn_jaw_cos2,
            p.dyn_jaw_cos3,
            p.dyn_tbx_cos1,
            p.dyn_tbx_cos2,
            p.dyn_open_damp,
        );
        self.apply_source();
        self.glottis.params.f0_anchor = self.source.f0;
        let default_epi = self.epilarynx_rest;
        let cav_f0 = p.f0_hz.unwrap_or_else(|| self.cavity_f0_hz());
        self.propagation.set_cavity_voice_cond_full(CavityVoiceCond {
            is_female: !self.male_presence && cav_f0 >= 155.0,
            f0_hz: cav_f0,
            pharynx_scale: p.pharynx_scale.unwrap_or(1.0),
            oral_scale: p.oral_scale.unwrap_or(1.0),
            epilarynx: p.epilarynx.unwrap_or(default_epi),
            breathiness: p.breathiness.unwrap_or(self.source.breathiness),
        });
        if self.clock == 0.0 {
            let x = self.effective_artic();
            self.airway.apply(&x, 0.0);
            self.airway.net.snap_to_targets();
        }
    }

    /// Clear speaker-profile airway/setting offsets and restore the current mode's defaults.
    pub fn clear_voice_profile(&mut self) {
        self.setting_bias = ArticSettingBias::default();
        self.fold_length_scale = 1.0;
        self.fold_open_phase_bias = 0.0;
        self.sonorant_shade_scale = 1.0;
        self.propagation.set_chest_tilt(0.0);
        self.propagation.set_chest_freq_hz(200.0);
        self.propagation.set_directivity_db(0.0);
        self.airway.reset_profile_scales();
        let spoken = self.spoken;
        self.set_spoken_english(spoken);
    }

    /// Apply speaker-profile habitual setting bias to articulation `x` at the given `voicing` (0..1).
    /// Returns `x` untouched (bit-identical) when no setting bias is active.
    #[inline]
    pub fn apply_setting_bias(&self, mut x: HumanArtic, voicing: f64) -> HumanArtic {
        if !self.setting_bias.is_zero() {
            if self.setting_bias.larynx != 0.0 {
                x.larynx = clamp(x.larynx + self.setting_bias.larynx, -1.6, 1.8);
            }
            if self.setting_bias.root != 0.0 {
                x.root = clamp(x.root + self.setting_bias.root, -1.5, 1.5);
            }
            if self.setting_bias.velum > 0.0 {
                // Voicing-gated subtle nasalization so voiceless oral stop seals stay airtight.
                let v = smoothstep(0.25, 0.70, voicing);
                x.velum = clamp(x.velum + self.setting_bias.velum * v, 0.0, 1.2);
            }
            if self.setting_bias.jaw != 0.0
                || self.setting_bias.lip_prot != 0.0
                || self.setting_bias.tb_x != 0.0
                || self.setting_bias.tb_y != 0.0
            {
                // Apply jaw, lip-protrusion, and tongue-body posture biases only on voiced open vowels
                // so sibilants (/s z ʃ/), labiodentals (/f v/), stops (/p t k/), and liquids keep exact targets.
                let v = smoothstep(0.25, 0.70, voicing);
                let open_lip = smoothstep(0.24, 0.48, x.lip_ap)
                    * (1.0 - smoothstep(0.15, 0.55, x.labiodental));
                let open_tt = (1.0 - smoothstep(7.85, 8.35, x.tt_y))
                    * (1.0 - smoothstep(0.20, 0.60, x.lateral));
                let open_tb = 1.0 - smoothstep(7.85, 8.35, x.tb_y);
                let vowel_gate = v * open_lip * open_tt * open_tb;
                if vowel_gate > 0.0 {
                    if self.setting_bias.jaw != 0.0 {
                        x.jaw = clamp(x.jaw + self.setting_bias.jaw * vowel_gate, -0.2, 2.8);
                    }
                    if self.setting_bias.lip_prot != 0.0 {
                        x.lip_prot = clamp(x.lip_prot + self.setting_bias.lip_prot * vowel_gate, -0.2, 1.6);
                    }
                    if self.setting_bias.tb_x != 0.0 {
                        x.tb_x = clamp(x.tb_x + self.setting_bias.tb_x * vowel_gate, 1.2, 5.6);
                    }
                    if self.setting_bias.tb_y != 0.0 {
                        x.tb_y = clamp(x.tb_y + self.setting_bias.tb_y * vowel_gate, 4.6, 8.8);
                    }
                }
            }
        }
        x
    }

    /// Current articulation with any speaker-profile habitual setting bias applied.
    /// Returns `self.artic.x` untouched (bit-identical) when no setting bias is active.
    #[inline]
    fn effective_artic(&self) -> HumanArtic {
        self.apply_setting_bias(self.artic.x, self.active_voicing())
    }

    /// Current articulation with habitual setting bias and optional high-F0 larynx lift.
    #[inline]
    fn effective_artic_for_airway(&self, motor: Option<&[f64; 12]>) -> HumanArtic {
        let mut x = self.effective_artic();
        if self.spoken && !self.male_presence && self.v2_tuning.high_f0_larynx > 0.0 && self.f0 > 195.0 {
            let hi_oct = crate::math::log2(self.f0 / 195.0);
            let lift = clamp(self.v2_tuning.high_f0_larynx * hi_oct, 0.0, 0.45);
            x.larynx = clamp(x.larynx + lift, -1.6, 1.8);
        }
        if let Some(d) = motor {
            let bounded = |key, value| {
                let spec = artic_spec(key);
                clamp(value, spec.min, spec.max)
            };
            if d[6] != 0.0 {
                x.tb_x = bounded(ArticKey::TbX, x.tb_x + d[6].clamp(-0.60, 0.60));
            }
            if d[7] != 0.0 {
                x.tb_y = bounded(ArticKey::TbY, x.tb_y + d[7].clamp(-0.45, 0.45));
            }
            if d[8] != 0.0 {
                x.jaw = clamp(x.jaw + d[8].clamp(-0.35, 0.35), 0.0, artic_spec(ArticKey::Jaw).max);
            }
            // Preserve compressed bilabial seals (negative aperture).
            if d[9] != 0.0 {
                x.lip_ap = bounded(ArticKey::LipAp, x.lip_ap + d[9].clamp(-0.35, 0.35));
            }
            if d[10] != 0.0 {
                x.epilarynx = clamp(x.epilarynx + d[10].clamp(-0.25, 0.25), 0.15, 2.5);
            }
            if d[11] != 0.0 {
                x.velum = clamp(x.velum + d[11].clamp(-0.15, 0.15), 0.0, 1.2);
            }
        }
        x
    }

    /// Add gestures (times on the voice clock).
    pub fn schedule(&mut self, gestures: &[Gesture]) {
        if self.spoken {
            for g in gestures {
                if g.label_str() == "breath" {
                    let start = g.t0 - g.ramp_in;
                    if start < self.phrase_t0 {
                        self.phrase_t0 = start;
                    }
                    if g.t1 > self.phrase_t1 {
                        self.phrase_t1 = g.t1;
                    }
                }
            }
        }
        self.score.add_all(gestures);
    }

    /// End the open-ended gestures with this tag now (a sung note's key was released).
    pub fn release(&mut self, tag: f64) {
        self.score.release(tag, self.clock);
    }

    /// Upload per-syllable glottal source dynamics spans `[t0, t1, d_oq, d_asym, d_asp]` off the audio thread.
    pub fn set_src_spans(&mut self, spans: &[[f64; 5]]) {
        self.src_spans.clear();
        self.src_spans.extend_from_slice(spans);
    }

    /// Clear per-syllable glottal source dynamics spans.
    pub fn clear_src_spans(&mut self) {
        self.src_spans.clear();
    }

    /// Upload 100 Hz motor residuals off the audio thread. Channels are F0 (st), breath,
    /// OQ, sharpness, asymmetry, aspiration, TbX, TbY, jaw, lip aperture, epilarynx, velum.
    pub fn set_motor_track(&mut self, frames: &[[f64; 12]]) {
        self.clear_motor_track();
        self.motor_track.extend_from_slice(frames);
        self.propagation.physics_only |= !self.motor_track.is_empty();
    }

    pub fn clear_motor_track(&mut self) {
        self.restore_motor_source();
        self.motor_track.clear();
        self.propagation.physics_only = self.v2_tuning.v6_enabled();
    }

    #[inline]
    fn sample_motor(&self, t: f64) -> [f64; 12] {
        if self.motor_track.is_empty() {
            return [0.0; 12];
        }
        let last = self.motor_track.len() - 1;
        let pos = (t / 0.01).clamp(0.0, last as f64);
        let i = pos as usize;
        let u = pos - i as f64;
        let a = &self.motor_track[i];
        let b = &self.motor_track[(i + 1).min(last)];
        // A weighted sum avoids overflowing a difference between opposite extremes.
        std::array::from_fn(|k| (1.0 - u) * a[k] + u * b[k])
    }

    #[inline]
    fn restore_motor_source(&mut self) {
        if let Some([oq, sharp, asym, gap]) = self.motor_source_base.take() {
            let gp = &mut self.glottis.params;
            gp.open_quotient = oq;
            gp.closure_sharpness = sharp;
            gp.glottal_return_asym = asym;
            gp.posterior_gap = gap;
        }
    }

    /// Opt-in passive RLC frequency-selective wall admittance (`0=off, 1=B2/B3, 2=bronchial, 3=both`).
    pub fn set_mod0_mode(&mut self, mode: u8) {
        self.airway.set_mod0_mode(mode);
    }

    /// Cancel scheduled gestures (speech stops; the voice returns to the performer's posture).
    pub fn cancel_score(&mut self) {
        self.score.clear();
        self.src_spans.clear();
        self.clear_motor_track();
        self.propagation.clear_cavity_spans();
        self.phrase_t0 = f64::MAX;
        self.phrase_t1 = 0.0;
    }

    /// breath/voice on (1) or off (0); intermediate values scale the pressure
    pub fn set_gate(&mut self, level: f64) {
        self.gate_target = clamp(level, 0.0, 1.5);
    }

    fn apply_source(&mut self) {
        self.restore_motor_source();
        let s = self.source;
        let k2 = self.airway.body.scale * self.airway.body.scale;
        // the pulse's peak area is the vibrating fold's length by how far its edge swings
        let body = self.airway.body;
        let fl = if self.fold_length_scale == 1.0 { body.fold_length } else { body.fold_length * self.fold_length_scale };
        let op = self.effective_open_phase();
        let g = &mut self.glottis.params;
        g.amplitude = 0.17 * fl * body.scale * (if s.voiced { 1.0 } else { 0.0 });
        // A source change in the middle of a scored note keeps what the score has put on the
        // abduction, the vibrato and the effort (the control step sets them again): dropping them
        // until that step made a stream of changes (aftertouch) crackle.
        let scored = g.abduction - self.base_abduction;
        self.base_abduction = (if s.voiced { 0.1 * s.breathiness * s.breathiness } else { 0.2 + 0.1 * s.breathiness }) * k2;
        g.abduction = self.base_abduction + scored;
        self.base_closure = 0.0;
        // Most voices, women's and trained singers' included, leave a small posterior gap between
        // the arytenoids through the closed phase (Södersten & Lindestad 1990). It leaks a little
        // air and damps the tract, which lifts H1 and the band below 500 Hz. Spoken English
        // keeps the closed phase sealed (`chink_scale = 0`): opening it raised Praat harmonicity
        // (experiment 233). Open quotient offset stays +0.08 (Holmberg, Hillman & Perkell 1988).
        g.chink = self.chink_scale * (0.008 + 0.03 * s.breathiness) * k2;
        g.open_quotient = clamp(0.78 - 0.36 * s.tension + op + self.open_quotient_offset, 0.25, 0.95);
        // Zhang 2016 (JASA 139, 1493, table II): closed quotient −0.0247 per degree of resting angle, in a 3D
        // model whose 0-4° open 0-10.1 mm². It's secondary there to the folds' thickness (hill-climb log, experiment 32)
        g.open_with_abduction = 0.98;
        // The folds close along their length and depth over a return phase, not all at once, so
        // a sung or spoken voice closes softly (0.22 at tension 0.55): an abrupt closure put
        // 3-8 dB too much energy above 2 kHz. Pressing harder than that brings the abrupt closure
        // back, up to 0.95 at full tension, so a pressed voice still has its edge. Brightness moves
        // the closure from there, and shortens or lengthens the closing phase: 0 closes as softly as
        // the model allows, 1 about as abruptly as a pressed voice. Above the speaking effort the
        // closure steepens further (`glottal_shape`); `control` applies the same law to the effort
        // the breath actually has.
        let eff = if self.score.size() == 0 { effort_at(s.pressure) } else { g.effort };
        let mds = if self.v2_tuning.male_down_slope > 0.0 { self.v2_tuning.male_down_slope } else { MALE_DOWN_SLOPE };
        let (sharp, skew) = if let Some(slopes) = self.speech_effort {
            let (sharp, skew, oq) = shape_spoken_closure(s, op, self.open_quotient_offset, slopes, self.spoken, self.male_presence, mds, eff);
            g.open_quotient = oq;
            (sharp, skew)
        } else {
            glottal_shape(s, eff)
        };
        g.closure_sharpness = sharp;
        g.skew = skew;
        g.fry = s.fry;
        // Experiment 153's white floor is 0.21 % jitter and shimmer 0.02. Spoken English zeroes
        // both (`set_perturbation_floor`, experiment 220); singing keeps the floor. Roughness
        // still adds both.
        g.jitter = self.jitter_floor + 0.0245 * s.roughness;
        g.shimmer = self.shimmer_floor + 0.22 * s.roughness;
        g.diplophonia = if s.roughness > 0.5 { (s.roughness - 0.5) * 1.4 } else { 0.0 };
        g.vibrato_rate = s.vibrato_rate;
        g.drift = s.drift;
        g.f0_anchor = s.f0;
        // while a score runs, the control step sets these: the score's vibrato, and the effort from
        // the breath the gate lets through
        if self.score.size() == 0 {
            g.vibrato_depth = s.vibrato_depth;
            g.effort = effort_at(s.pressure);
        }
    }

    /// Render `out.len()` output samples.
    pub fn render(&mut self, out: &mut [f32]) {
        let m = self.m;
        let lungs = self.airway.lungs;
        let (lung_port, lung_excess, lung_coef) = (self.airway.lung_port, self.airway.lung_port_excess, self.airway.lung_port_coef);
        let sub_node = self.airway.trachea.last_node();
        let supra = self.airway.pharynx.first_node();
        let gp = self.airway.glottis_port;
        let n_ph = self.airway.n_ph;
        let n_or = self.airway.n_or;
        let ph_first = self.airway.pharynx.first_node();
        let or_first = self.airway.oral.first_node();
        for o in out.iter_mut() {
            for _ in 0..m {
                if self.ctrl_counter <= 0 {
                    self.control();
                }
                self.ctrl_counter -= 1;
                let net = &mut self.airway.net;
                self.p_lung_now += self.p_lung_step;
                // the port's resistance is for sound: below its corner the lungs give back what it
                // takes beyond the lower airways' own, a passive R_dc + R·s/(s + ωc)
                self.lung_flow += lung_coef * (net.u[lung_port] - self.lung_flow);
                net.set_fixed_pressure(lungs, self.p_lung_now + lung_excess * self.lung_flow);
                let a = if self.two_mass_on {
                    self.two_mass.next(net.p[sub_node] - net.p[supra])
                } else {
                    self.glottis.next(net.p[sub_node] - net.p[supra])
                };
                net.set_port_area(gp, a);
                let y = net.step();
                if self.dec.push(y) {
                    // output sample
                    let mut v = self.dec.value * self.output_gain;
                    // DC blocker
                    let hp = v - self.dc_x + self.dc_coef * self.dc_y;
                    self.dc_x = v;
                    self.dc_y = hp;
                    v = if self.spoken { self.propagation.step(hp, self.clock) } else { hp };
                    // output limiter: a peak envelope held for longer than a glottal period, so a loud
                    // sung vowel is turned down by a steady gain instead of being squared off; only a
                    // rising level touches the soft clip
                    let av = v.abs();
                    if av >= self.lim_env {
                        self.lim_env = av;
                        self.lim_hold = self.lim_hold_n;
                    } else if self.lim_hold > 0 {
                        self.lim_hold -= 1;
                    } else {
                        self.lim_env *= self.lim_release;
                    }
                    if self.lim_env > 0.75 {
                        v *= 0.75 / self.lim_env;
                    }
                    let al = v.abs();
                    if al > 0.85 {
                        v = js_sign(v) * (0.85 + 0.15 * tanh((al - 0.85) / 0.15));
                    }
                    *o = v as f32;
                    if self.telemetry {
                        self.out_acc += v * v;
                        self.out_count += 1;
                        // glottal scope at output rate
                        self.scope_area[self.scope_pos] = a as f32;
                        self.scope_flow[self.scope_pos] = net.u[gp] as f32;
                        let ph = if self.two_mass_on { self.two_mass.cycle_phase() } else { self.glottis.cycle_phase() };
                        if ph < self.last_phase {
                            self.cycle_starts[self.cycle_idx & 7] = self.scope_pos;
                            self.cycle_idx += 1;
                        }
                        self.last_phase = ph;
                        self.scope_pos = (self.scope_pos + 1) % SCOPE_LEN;
                    }
                }
                if self.telemetry {
                    // decimated RMS accumulation for the pressure visualisation
                    self.sub = self.sub.wrapping_add(1);
                    if self.sub & 3 == 0 {
                        let p = &self.airway.net.p;
                        for k in 0..n_ph {
                            let v = p[ph_first + k];
                            self.rms_acc[k] += v * v;
                        }
                        for k in 0..n_or {
                            let v = p[or_first + k];
                            self.rms_acc[n_ph + k] += v * v;
                        }
                        self.rms_count += 1;
                    }
                }
            }
        }
    }

    /// Control-rate update: articulator dynamics, geometry → areas, breath, pitch.
    fn control(&mut self) {
        let dt = self.ctrl_every as f64 / self.fs;
        let t = self.clock;
        let motor = if self.motor_track.is_empty() {
            None
        } else {
            self.restore_motor_source();
            Some(self.sample_motor(t))
        };
        let mut breath_act = 0.0;
        let mut breath_val = 0.0;
        let mut f0_target = self.source.f0;
        if self.score.size() > 0 {
            self.score.blend_all(t, &mut self.blend);
            let b = &self.blend;
            // performer's base posture keeps a small say on keys the score controls
            self.artic.step(dt, Some(&b[..]), 0.05);
            let gp = &mut self.glottis.params;
            let k2 = self.airway.body.scale * self.airway.body.scale;
            let ab = b[ControlKey::ABDUCTION.index()];
            let ab_act = if ab.weight > 0.0 { js_min(1.0, ab.weight / 2.0) } else { 0.0 };
            gp.abduction = self.base_abduction + ab.value * ab_act * k2;
            let cl = b[ControlKey::CLOSURE.index()];
            gp.closure = js_max(self.base_closure, if cl.weight > 0.0 { cl.value * js_min(1.0, cl.weight / 2.0) } else { 0.0 });
            let br = b[ControlKey::BREATH.index()];
            if br.weight > 0.0 {
                breath_act = js_min(1.0, br.weight);
                breath_val = br.value;
            }
            let vb = b[ControlKey::VIBRATO.index()];
            gp.vibrato_depth = if vb.weight > 0.0 { (self.source.vibrato_depth * 0.05 + vb.value * vb.weight) / (0.05 + vb.weight) } else { self.source.vibrato_depth };
            let pf = b[ControlKey::F0.index()];
            if pf.weight > 0.0 {
                f0_target = (self.source.f0 * 0.02 + pf.value * pf.weight) / (0.02 + pf.weight);
                self.score_f0 = Some(f0_target);
            } else {
                self.score_f0 = None;
            }
            if js_trunc_i32(self.clock * 10.0) != js_trunc_i32((self.clock - dt) * 10.0) {
                self.score.prune(t - 0.2);
            }
        } else {
            self.artic.step(dt, None, 1.0);
            self.glottis.params.abduction = self.base_abduction;
            self.glottis.params.closure = self.base_closure;
            self.score_f0 = None;
        }
        if let Some(d) = &motor {
            if d[0] != 0.0 {
                f0_target *= pow(2.0, d[0].clamp(-2.5, 2.5) / 12.0);
                if self.score_f0.is_some() {
                    self.score_f0 = Some(f0_target);
                }
            }
        }
        self.clock += dt;
        // contact constraint on the frame computed anyway; re-apply only if a correction was made
        if self.spoken {
            self.airway.set_glottal_drive(self.active_voicing(), self.glottis.params.abduction);
        }
        let x = self.effective_artic_for_airway(motor.as_ref());
        self.airway.apply(&x, dt);
        if self.enforce_contacts() {
            let x = self.effective_artic_for_airway(motor.as_ref());
            self.airway.reapply(&x);
        }
        self.airway.net.begin_block(self.ctrl_every);
        self.ctrl_counter = self.ctrl_every as i64;
        // breath: fast attack, slower release; a speaking score breathes on its own
        // a negative breath gesture (ingressive: inward K snares, gasps) overrides the performer's breath
        let score_breath = breath_val * breath_act;
        let gate_goal = if score_breath < 0.0 { score_breath } else { js_max(self.gate_target, score_breath) };
        // a score shapes its own breath ramps (beatbox hits end their breath abruptly, phrases end
        // into silence), including the moments just after its breath gesture has ended; the slow
        // release is for the performer's note-offs
        self.score_breath_hold = if breath_act > 0.0 { 0.15 } else { js_max(0.0, self.score_breath_hold - dt) };
        let tau = if gate_goal > self.gate {
            0.025
        } else if self.spoken && !self.male_presence && gate_goal < 0.05 && self.gate > 0.01 {
            // Smooth aerodynamic breath-out decay at female phrase ends without deflating the final vowel.
            0.032
        } else if self.score_breath_hold > 0.0 {
            0.02
        } else {
            0.07
        };
        self.gate += (gate_goal - self.gate) * (1.0 - exp(-dt / tau));
        // a breath let go decays toward zero for ever, and a denormal lung pressure makes denormals
        // of the whole airway (see `AirwayNetwork::flush_tiny`): nothing is nothing
        crate::airway::network::tiny(&mut self.gate);
        self.glottis.flush_tiny();
        if self.two_mass_on {
            self.two_mass.flush_tiny();
        }
        crate::airway::network::tiny(&mut self.dc_x);
        crate::airway::network::tiny(&mut self.dc_y);
        crate::airway::network::tiny(&mut self.lim_env);
        crate::airway::network::tiny(&mut self.lung_flow);
        self.p_lung = self.source.pressure * CM_H2O * self.gate;
        if self.p_lung == 0.0 {
            crate::airway::network::tiny(&mut self.p_lung_now);
        }
        self.p_lung_step = (self.p_lung - self.p_lung_now) / self.ctrl_every as f64;
        if self.spoken {
            // Aerodynamic phrase-final breath-out taper on spoken female: gently relaxes lung
            // pressure over the final 16% of the phrase so final words dissolve organically instead
            // of terminating abruptly at steady mid-phrase pressure.
            if !self.male_presence && self.v2_tuning.v6_event_plan <= 0.5 {
                let span = self.phrase_t1 - self.phrase_t0;
                if span > 0.20 {
                    let tail_end = smoothstep(0.84, 1.0, (t - self.phrase_t0) / span);
                    if tail_end > 0.0 {
                        self.p_lung *= 1.0 - 0.09 * tail_end;
                        self.p_lung_step = (self.p_lung - self.p_lung_now) / self.ctrl_every as f64;
                    }
                }
            }
            if let Some(frame) = self.airway.frame.as_ref() {
                let k2 = self.airway.body.scale * self.airway.body.scale;
                let nasal = smoothstep(0.06 * k2, 0.20 * k2, frame.velum_port);
                let voice = smoothstep(0.40, 0.75, self.active_voicing());
                let keep = 1.0 - NASAL_PRESSURE_CUT * nasal * voice;
                if keep < 1.0 {
                    self.p_lung *= keep;
                    self.p_lung_step = (self.p_lung - self.p_lung_now) / self.ctrl_every as f64;
                }
            }
        }
        if let Some(d) = &motor {
            if d[1] != 0.0 {
                self.p_lung *= 1.0 + d[1].clamp(-0.25, 0.25);
                self.p_lung_step = (self.p_lung - self.p_lung_now) / self.ctrl_every as f64;
            }
        }
        // Keep the effort law independent of the residual pressure channel.
        self.glottis.params.effort = effort_at(self.source.pressure * self.gate);
        let effort = self.glottis.params.effort;
        let (sharp, skew) = if self.speech_effort.is_some() {
            // Signed about the speaking effort, so a phrase that falls below 7.2 cmH₂O softens
            // and a stressed peak above it firms. `glottal_shape` at exactly the speaking effort
            // is the legacy closure with its one-sided term at zero. A male spoken voice freezes
            // the downward slope and adds a presence offset (experiment 234).
            let (sharp, skew, oq) = self.shaped_closure(effort);
            self.glottis.params.open_quotient = oq;
            (sharp, skew)
        } else {
            glottal_shape(self.source, effort)
        };
        self.glottis.params.closure_sharpness = sharp;
        self.glottis.params.skew = skew;
        let son = if self.spoken { SONORANT_SHADE_SCALE * self.sonorant_shade_scale * self.sonorant_shade() } else { 0.0 };
        if son > 0.0 {
            self.glottis.params.closure_sharpness *= 1.0 - SONORANT_SHARP_CUT * son;
        }
        let mut tail_now = 0.0;
        if self.spoken {
            let tail = self.phrase_tail(t);
            tail_now = tail;
            let rough = js_min(0.45, self.source.roughness + tail * self.phrase_rough);
            // Compute open-vowel gate (0 on voiced obstruents/CV onsets -> 1 on open voiced vowels)
            let vgate = if self.v2_tuning.obstruent_protect > 0.0 {
                let k2 = self.airway.body.scale * self.airway.body.scale;
                let mut oral_min = f64::INFINITY;
                for a in &self.airway.or_min {
                    if *a < oral_min {
                        oral_min = *a;
                    }
                }
                let open_oral = smoothstep(0.18 * k2, 0.52 * k2, oral_min);
                let steady_v = smoothstep(0.55, 0.90, self.active_voicing());
                open_oral * steady_v
            } else {
                1.0
            };
            let cur_voicing = self.active_voicing();
            let obs_p = clamp(self.v2_tuning.obstruent_protect, 0.0, 1.0);
            let gp = &mut self.glottis.params;
            gp.vowel_gate = vgate;
            gp.obstruent_protect = obs_p;
            gp.high_f0_smooth = clamp(self.v2_tuning.high_f0_smooth, 0.0, 1.0);
            gp.syll_asym_dyn = clamp(self.v2_tuning.syll_asym_dyn, -0.5, 0.5);
            if obs_p > 0.0 && self.fold_open_phase_bias > 0.0 {
                // Keep fold_open_phase_bias warm on open vowels while sealing closed phase on obstruents/CV onsets
                let cut = self.fold_open_phase_bias * obs_p * (1.0 - vgate);
                gp.open_quotient = clamp(gp.open_quotient - cut, 0.25, 0.95);
            }
            gp.jitter = self.jitter_floor + 0.0245 * rough;
            gp.shimmer = self.shimmer_floor + 0.22 * rough;
            let mut t_rel = 1.0;
            let mut dyn_src_asp = 0.0;
            if self.zipper.enabled {
                let t_delta = self.source.tension - 0.5;
                let b_delta = self.source.brightness - DEFAULT_SOURCE.brightness;
                let br_delta = self.source.breathiness - 0.08;
                gp.kinematic_zipper = true;
                if self.zipper.tail_oq == 0.0 {
                    gp.adduction_bias = clamp(self.zipper.adduction_bias - 0.16 * t_delta + 0.22 * br_delta + 0.04 * tail, -0.15, 0.18);
                    gp.mucosal_lag = clamp(self.zipper.mucosal_lag + 0.06 * b_delta, -0.08, 0.10);
                    gp.zipper_wedge = clamp(self.zipper.zipper_wedge * (1.0 - 0.35 * b_delta) * (1.0 + 0.35 * son + 0.22 * tail), 0.05, 0.55);
                    gp.return_fillet_ms = clamp(self.zipper.return_fillet_ms * (1.0 - 0.35 * b_delta) * (1.0 + 0.30 * son + 0.20 * tail), 0.02, 0.28);
                    gp.posterior_gap = clamp(self.zipper.posterior_gap + 0.12 * br_delta + 0.015 * tail, 0.0, 0.10);
                } else {
                    let toq = self.zipper.tail_oq;
                    t_rel = clamp(1.0 + toq * 4.5, 0.0, 1.8);
                    gp.adduction_bias = clamp(self.zipper.adduction_bias - 0.16 * t_delta + 0.22 * br_delta + (0.04 + toq) * tail, -0.34, 0.24);
                    gp.mucosal_lag = clamp(self.zipper.mucosal_lag + 0.06 * b_delta, -0.08, 0.10);
                    gp.zipper_wedge = clamp(self.zipper.zipper_wedge * (1.0 - 0.35 * b_delta) * (1.0 + 0.35 * son + 0.22 * t_rel * tail), 0.05, 0.55);
                    gp.return_fillet_ms = clamp(self.zipper.return_fillet_ms * (1.0 - 0.35 * b_delta) * (1.0 + 0.30 * son + 0.20 * t_rel * tail), 0.02, 0.28);
                    gp.posterior_gap = clamp(self.zipper.posterior_gap + 0.12 * br_delta + 0.015 * t_rel * tail, 0.0, 0.10);
                }
                gp.skew2 = clamp(self.zipper.skew2 + 0.25 * t_delta + 0.20 * b_delta - 0.18 * son, 0.30, 0.95);
                gp.source_drift = self.zipper.source_drift;
                gp.dp_couple = self.zipper.dp_couple;
                gp.onset_couple = self.zipper.onset_couple;
                gp.f0_tilt_couple = self.zipper.f0_tilt_couple;
                gp.return_jitter = self.zipper.return_jitter;
                gp.open_skew = self.zipper.open_skew;
                gp.oq_dyn = self.zipper.oq_dyn;
                gp.glottal_return_asym = self.zipper.glottal_return_asym;
                gp.subglottal_couple = self.zipper.subglottal_couple;
                gp.chest_subharm = self.zipper.chest_subharm;
                gp.corr_perturb = self.zipper.corr_perturb;
                if !self.src_spans.is_empty() {
                    // Zero-alloc, block-size-independent raised-cosine evaluation of per-syllable
                    // glottal source dynamics `[t0, t1, d_oq, d_asym, d_asp]`.
                    let mut past_vowel = false;
                    let mut future_vowel = false;
                    let mut w_sum = 0.0f64;
                    let mut acc_oq = 0.0f64;
                    let mut acc_asym = 0.0f64;
                    let mut acc_asp = 0.0f64;
                    for &[s0, s1, d_oq, d_asym, d_asp] in &self.src_spans {
                        let dur = s1 - s0;
                        if dur <= 0.006 {
                            continue;
                        }
                        past_vowel |= s1 <= t;
                        future_vowel |= t <= s0;
                        let r = clamp(0.32 * dur, 0.012, 0.036);
                        if t < s0 - r || t > s1 + r {
                            continue;
                        }
                        let w = if t < s0 {
                            let u = (t - (s0 - r)) / r;
                            0.5 - 0.5 * cos(PI * u)
                        } else if t > s1 {
                            let u = ((s1 + r) - t) / r;
                            0.5 - 0.5 * cos(PI * u)
                        } else {
                            1.0
                        };
                        w_sum += w;
                        acc_oq += w * d_oq;
                        acc_asym += w * d_asym;
                        acc_asp += w * d_asp;
                    }
                    // A voiced consonant can keep the folds vibrating across
                    // two vowel ramps. Carry contact timing through the uncovered
                    // part while pressure and adduction sustain voicing. Leave
                    // the outer ramps and all learned vowel deltas alone.
                    let mut contact = js_min(1.0, w_sum);
                    if past_vowel && future_vowel {
                        contact += (1.0 - contact) * cur_voicing;
                    }
                    if contact > 1e-6 {
                        // Thin folds contact progressively along their length on modal
                        // vowels (Orlikoff et al., 2012). Spend their extra open phase
                        // on contact spread rather than moving the entire pulse peak.
                        // At 0.35 closing share, 0.13 extra gives 1.37×, close to the
                        // modal/pressed closing-time ratio on /i/ (0.36/0.26,
                        // doi:10.1044/2026_JSLHR-25-00797). Count overlaps only once.
                        let closing = 1.0 - clamp(gp.skew + gp.mucosal_lag, 0.45, 0.80);
                        let widen = clamp(self.v2_tuning.female_contact_widen.unwrap_or(1.0), 0.0, 1.5);
                        let extra = self.airway.body.open_phase * contact * widen;
                        gp.zipper_wedge = js_min(0.55, gp.zipper_wedge * (1.0 + extra / closing));
                    }
                    if w_sum > 1e-6 {
                        let inv = 1.0 / js_max(1.0, w_sum);
                        let s_oq = clamp(acc_oq * inv, -0.24, 0.28);
                        let s_asym = clamp(acc_asym * inv, -0.48, 0.48);
                        let s_asp = clamp(acc_asp * inv, -0.02, 0.085);
                        gp.adduction_bias = clamp(gp.adduction_bias + s_oq, -0.38, 0.34);
                        gp.glottal_return_asym = clamp(gp.glottal_return_asym + s_asym, -0.64, 0.64);
                        if s_asp > 0.0 {
                            gp.posterior_gap = clamp(gp.posterior_gap + s_asp, 0.0, 0.14);
                            let asp_mul = if self.male_presence { 0.65 } else { 1.0 };
                            dyn_src_asp = s_asp * asp_mul;
                            gp.return_jitter = clamp(gp.return_jitter + 2.0 * dyn_src_asp, 0.0, 0.35);
                        }
                    }
                }
                if self.zipper.tail_creak > 0.0 {
                    let p_cm = self.source.pressure * self.gate;
                    let low_p = smoothstep(6.8, 4.4, p_cm);
                    let creak = self.zipper.tail_creak * tail * low_p;
                    let base_dip = if self.source.roughness > 0.5 { (self.source.roughness - 0.5) * 1.4 } else { 0.0 };
                    gp.diplophonia = js_max(base_dip, 0.28 * creak);
                    gp.fry = js_max(self.source.fry, 0.15 * creak);
                }
            }
            // Voicing is ~0 while the folds are abducted, so a fricative or a stop burst does not
            // take the sheen. The closed-phase gate inside the airway does the rest.
            let voice = js_min(1.0, js_max(0.0, self.active_voicing()));
            let (base, boost) = if self.male_presence { (MALE_SHEEN, MALE_SHEEN_TAIL) } else { (FEMALE_SHEEN, FEMALE_SHEEN_TAIL) };
            // The first 80 ms of pressure used to phonate a schwa Whisper heard as "a" / "to".
            let age = t - self.phrase_t0;
            let onset = smoothstep(0.045, 0.090, age);
            let boost_eff = if self.zipper.tail_oq < 0.0 { boost * t_rel } else { boost };
            let sheen = base * self.sheen_scale * (1.0 + boost_eff * tail) * voice * onset;
            self.airway.net.set_sheen_gain(if son > 0.0 { sheen * (1.0 - SONORANT_SHEEN_CUT * son) } else { sheen });
            // Aspiration noise is driven by the airway, with both gains gated at zero below.
            if let Some(d) = &motor {
                dyn_src_asp += 0.08 * d[5].clamp(-0.20, 0.20);
            }
            let open_asp_eff = self.open_aspiration + 16.0 * dyn_src_asp;
            if open_asp_eff > 0.0 {
                let open_asp = base * open_asp_eff * (1.0 + boost_eff * tail) * voice * onset;
                self.airway.net.set_sheen_open_gain(if son > 0.0 {
                    open_asp * (1.0 - SONORANT_SHEEN_CUT * son)
                } else {
                    open_asp
                });
            } else {
                self.airway.net.set_sheen_open_gain(0.0);
            }
            let open_asp_low_eff = self.open_asp_low + 22.0 * dyn_src_asp;
            if open_asp_low_eff > 0.0 {
                // Sub-2 kHz harmonics sit ~20-25 dB above 3 kHz sheen, so open-phase glottal jet
                // aspiration uses a sex-independent physical pressure scale (~900 dyn/cm², ~13% of
                // lung pressure, further gated by open * flow_w) to lower <1.6 kHz HNR smoothly.
                const ASP_LOW_BASE: f64 = 900.0;
                let asp_lo = ASP_LOW_BASE * open_asp_low_eff * (1.0 + boost * tail) * voice * onset;
                self.airway.net.set_open_asp_low_gain(if son > 0.0 {
                    asp_lo * (1.0 - SONORANT_SHEEN_CUT * son)
                } else {
                    asp_lo
                });
            } else {
                self.airway.net.set_open_asp_low_gain(0.0);
            }
        } else {
            if self.airway.net.sheen_gain() > 0.0 {
                self.airway.net.set_sheen_gain(0.0);
            }
            self.airway.net.set_sheen_open_gain(0.0);
            self.airway.net.set_open_asp_low_gain(0.0);
        }
        // pitch glide. A scored target uses `scored_f0_glide` (30 ms, or the spoken-English
        // shorter constant). With no score, the performer's glide stands.
        // Apply once to the final shaped source, before either glottis advances.
        if let Some(d) = &motor {
            let gp = &mut self.glottis.params;
            self.motor_source_base = Some([gp.open_quotient, gp.closure_sharpness, gp.glottal_return_asym, gp.posterior_gap]);
            if d[2] != 0.0 {
                gp.open_quotient = clamp(gp.open_quotient + d[2].clamp(-0.12, 0.12), 0.25, 0.95);
            }
            if d[3] != 0.0 {
                gp.closure_sharpness = clamp(gp.closure_sharpness + d[3].clamp(-0.25, 0.25), 0.05, 1.5);
            }
            if d[4] != 0.0 {
                gp.glottal_return_asym = clamp(gp.glottal_return_asym + d[4].clamp(-0.20, 0.20), -0.6, 0.8);
            }
            if d[5] != 0.0 {
                gp.posterior_gap = clamp(gp.posterior_gap + 0.08 * d[5].clamp(-0.20, 0.20), 0.0, 0.12);
            }
        }
        let g = js_max(0.002, if self.score_f0.is_some() { self.scored_f0_glide } else { self.source.glide });
        self.f0 *= pow(f0_target * self.bend / self.f0, 1.0 - exp(-dt / g));
        let mut f0_out = self.f0;
        if self.f0_per_cm != 0.0 {
            let p_cm = self.source.pressure * self.gate;
            let dp = clamp(p_cm - REST_PRESSURE_CM, -F0_COUPLING_CLAMP_CM, F0_COUPLING_CLAMP_CM);
            f0_out *= pow(2.0, self.f0_per_cm * dp / 12.0);
        }
        self.glottis.params.f0 = f0_out;
        if self.two_mass_on {
            let gp = &self.glottis.params;
            let tm = &mut self.two_mass.params;
            tm.f0 = f0_out;
            tm.abduction = gp.abduction;
            tm.closure = gp.closure;
            tm.adduction_bias = clamp(gp.adduction_bias + self.two_mass_adduct_bias, -0.25, 0.35);
            tm.posterior_gap = clamp(0.35 * gp.posterior_gap + self.two_mass_post_gap_bias, 0.0, 0.08);
            tm.tail_relax = tail_now;
        }
        // smoothed mean flow per tract node (for particle speeds)
        let a = 1.0 - exp(-dt / 0.03);
        let n_ph = self.airway.n_ph;
        for k in 0..n_ph + self.airway.n_or {
            let br = if k < n_ph { self.airway.branch_of(self.airway.pharynx, k as isize) } else { self.airway.branch_of(self.airway.oral, (k - n_ph) as isize) };
            self.flow_sm[k] += a * (self.airway.net.u[br] - self.flow_sm[k]);
            crate::airway::network::tiny(&mut self.flow_sm[k]);
        }
    }

    /// Contact constraint: articulators cannot travel into the palate. Beyond `max_penetration` of
    /// tissue compression, the tongue tip/body is projected back along the contact normal and its
    /// inward velocity removed (inelastic). Keeps held closures still (no air pumping), makes
    /// releases start at the surface, and keeps the drawn anatomy physical.
    fn enforce_contacts(&mut self) -> bool {
        let tract = &self.airway.tract;
        let k = tract.scale();
        let lim = -self.max_penetration * k;
        let mut changed = false;
        let mut fix = |artic: &mut ArticulatorBank, d: f64, n: Vec2, kx: ArticKey, ky: ArticKey| {
            if !(d < lim) {
                return;
            }
            changed = true;
            let depth = lim - d; // > 0, body cm
            // body → template displacement (oral x is compressed by 0.86 in the template map)
            let sx = (if artic.x.get(kx) > 0.5 { 1.0 / 0.86 } else { 1.0 }) / k;
            let sy = 1.0 / k;
            *artic.x.get_mut(kx) += n.x * depth * sx;
            *artic.x.get_mut(ky) += n.y * depth * sy;
            let (ix, iy) = (kx.index(), ky.index());
            let vn = artic.v[ix] * n.x / sx + artic.v[iy] * n.y / sy; // normal velocity (body units)
            if vn < 0.0 {
                artic.v[ix] -= vn * n.x * sx;
                artic.v[iy] -= vn * n.y * sy;
            }
        };
        let (ct, ctn, cb, cbn) = (tract.contact_tip, tract.contact_tip_n, tract.contact_body, tract.contact_body_n);
        fix(&mut self.artic, ct, ctn, ArticKey::TtX, ArticKey::TtY);
        fix(&mut self.artic, cb, cbn, ArticKey::TbX, ArticKey::TbY);
        changed
    }

    /// How many of the voice's decaying states are denormal numbers (for tests: none should be;
    /// see `AirwayNetwork::flush_tiny`).
    pub fn denormal_states(&self) -> usize {
        use crate::airway::network::is_denormal;
        let own = [self.gate, self.dc_x, self.dc_y, self.lim_env, self.p_lung_now, self.lung_flow];
        let artic = ArticKey::ALL.iter().filter(|k| is_denormal(self.artic.x.get(**k))).count() + self.artic.v.iter().filter(|v| is_denormal(**v)).count();
        self.airway.net.denormal_states()
            + self.glottis.denormal_states()
            + if self.two_mass_on { self.two_mass.denormal_states() } else { 0 }
            + own.iter().filter(|x| is_denormal(**x)).count()
            + self.flow_sm.iter().filter(|x| is_denormal(**x)).count()
            + artic
    }

    /// Fill a telemetry snapshot and reset the accumulators.
    pub fn telemetry(&mut self, out: &mut VoiceTelemetry) {
        let n_t = self.airway.n_ph + self.airway.n_or;
        out.artic.clear();
        out.artic.extend(ArticKey::ALL.iter().map(|k| self.artic.x.get(*k) as f32));
        debug_assert_eq!(out.artic.len(), N_ARTIC);
        let c = js_max(1.0, self.rms_count as f64);
        out.pressure_rms.clear();
        out.pressure_rms.extend((0..n_t).map(|k| sqrt(self.rms_acc[k] / c) as f32));
        self.rms_acc.fill(0.0);
        self.rms_count = 0;
        // phase-locked glottal scope: two most recent complete cycles
        let mut start = (self.scope_pos + SCOPE_LEN - 1024) % SCOPE_LEN;
        let mut len = 1024usize;
        if self.cycle_idx >= 3 && self.active_voicing() > 0.2 {
            let c2 = self.cycle_starts[(self.cycle_idx - 3) & 7];
            let c0 = self.cycle_starts[(self.cycle_idx - 1) & 7];
            let span = (c0 + SCOPE_LEN - c2) % SCOPE_LEN;
            if span > 8 && span < SCOPE_LEN / 2 {
                start = c2;
                len = span;
            }
        }
        out.glottal_area.clear();
        out.glottal_flow.clear();
        for i in 0..SCOPE_POINTS {
            let idx = (start + (i * len) / SCOPE_POINTS) % SCOPE_LEN;
            out.glottal_area.push(self.scope_area[idx]);
            out.glottal_flow.push(self.scope_flow[idx]);
        }
        let mut noise_level = 0.0;
        let mut noise_node = -1i32;
        for s in self.airway.net.noise_sources() {
            if s.level > noise_level {
                noise_level = s.level;
                noise_node = s.src as i32;
            }
        }
        let out_rms = sqrt(self.out_acc / js_max(1.0, self.out_count as f64));
        self.out_acc = 0.0;
        self.out_count = 0;
        out.ph_areas.clear();
        out.ph_areas.extend(self.airway.ph_areas.iter().map(|x| *x as f32));
        out.or_areas.clear();
        out.or_areas.extend(self.airway.or_areas.iter().map(|x| *x as f32));
        out.ph_len = self.airway.ph_len;
        out.or_len = self.airway.or_len;
        out.flow.clear();
        out.flow.extend(self.flow_sm.iter().map(|x| *x as f32));
        out.velum_port = if self.airway.nasal_enabled() {
            self.airway.frame.as_ref().map_or(0.0, |f| f.velum_port)
        } else {
            0.0
        };
        out.f0 = if self.two_mass_on { self.two_mass.params.f0 } else { self.glottis.f0_now };
        out.voicing = self.active_voicing();
        out.p_lung = self.p_lung_now / CM_H2O; // the pressure applied, not the ramp's target
        out.out_rms = out_rms;
        out.noise_level = noise_level;
        out.noise_node = noise_node;
        out.gate = self.gate;
        out.clock = self.clock;
        out.active.clear();
        // room for every label it can hold, so the first labelled gesture does not allocate
        out.active.reserve(4);
        for g in self.score.active_at(self.clock) {
            if out.active.len() == 4 {
                break;
            }
            if let Some(l) = g.label
                && !l.is_empty()
                && l.as_str() != "breath"
                && l.as_str() != "pitch"
            {
                out.active.push(l);
            }
        }
        let _ = n_t;
    }
}

#[cfg(test)]
mod v5_tests {
    use super::*;

    #[test]
    fn velvet_taps_survive_zero_wet() {
        let mut p = SpokenPropagation::new(48_000.0);
        p.set_v2_filters(0.0, 950.0, -2.5, 0.0);
        assert!(p.velvet_taps.iter().all(|&(_, g)| g == 0.0));
        p.set_v2_filters(0.0, 950.0, -2.5, 0.2);
        let max_g = p.velvet_taps.iter().map(|&(_, g)| g.abs()).fold(0.0f64, f64::max);
        assert!(max_g > 1e-4, "velvet_taps stayed zero after wet 0->0.2: {max_g}");
    }
}

#[cfg(test)]
mod motor_tests {
    use super::*;
    use crate::anatomy::human::BODY_FEMALE;
    use crate::control::score::Targets;

    fn render_track(track: Option<&[[f64; 12]]>) -> Vec<f32> {
        let mut voice = HumanVoice::new(48_000.0, BODY_MALE, 2);
        voice.set_spoken_english(true);
        let targets = Targets::default().with(ControlKey::BREATH, 1.0).with(ControlKey::F0, 115.0);
        voice.schedule(&[Gesture::new(0.0, 0.2, 0.01, 0.02, 2.0, targets).label("breath")]);
        if let Some(frames) = track {
            voice.set_motor_track(frames);
            assert_eq!(voice.propagation.cavity_allowed(), frames.is_empty());
        }
        let mut out = vec![0.0; 4800];
        voice.render(&mut out);
        assert!(out.iter().all(|x| x.is_finite()));
        voice.cancel_score();
        assert!(voice.motor_track.is_empty());
        assert_eq!(voice.sample_motor(0.0), [0.0; 12]);
        out
    }

    #[test]
    fn empty_motor_track_is_bit_identical_and_extremes_are_bounded() {
        let baseline = render_track(None);
        let empty = render_track(Some(&[]));
        assert!(baseline.iter().zip(&empty).all(|(a, b)| a.to_bits() == b.to_bits()));
        let driven = render_track(Some(&[[-1e6; 12], [1e6; 12]]));
        assert!(driven.iter().zip(&baseline).any(|(a, b)| a != b));
    }

    #[test]
    fn motor_interpolates_and_does_not_accumulate_on_a_held_source() {
        let mut voice = HumanVoice::new(48_000.0, BODY_MALE, 2);
        voice.set_motor_track(&[[0.0; 12], [1.0; 12]]);
        assert_eq!(voice.sample_motor(-0.1), [0.0; 12]);
        assert_eq!(voice.sample_motor(0.005), [0.5; 12]);
        assert_eq!(voice.sample_motor(0.5), [1.0; 12]);
        let oq = voice.glottis.params.open_quotient;
        voice.clock = 0.1;
        voice.control();
        voice.control();
        assert_eq!(voice.glottis.params.open_quotient, oq + 0.12);
        voice.clear_motor_track();
        assert_eq!(voice.glottis.params.open_quotient, oq);
        assert!(voice.propagation.cavity_allowed());
    }

    #[test]
    fn event_plan_removes_duplicate_female_tail_decay() {
        let pressure = |v6_event_plan| {
            let mut voice = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
            voice.set_spoken_english(true);
            voice.set_v2_tuning(SpokenV2Tuning { v6_event_plan, ..Default::default() });
            voice.phrase_t0 = 0.0;
            voice.phrase_t1 = 1.0;
            voice.clock = 1.0;
            voice.set_gate(1.0);
            voice.control();
            voice.p_lung
        };
        let full = pressure(1.0);
        assert!(full > 0.0);
        assert!((pressure(0.0) / full - 0.91).abs() < 1e-12);
    }
}
