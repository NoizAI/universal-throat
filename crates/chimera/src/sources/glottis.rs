//! Parametric vocal-fold source: generates the glottal *area* waveform, which drives the
//! interactive glottal port of the airway network. Flow is computed by the network
//! (Bernoulli + inertance), so pulse skewing, F1 ripple and devoicing under oral closure
//! emerge from the physics.
//!
//! Voicing is gated physiologically:
//!  - transglottal pressure must exceed the phonation threshold (≈2–3 cmH₂O),
//!  - wide abduction (voiceless consonants, /h/) stops vibration.

use crate::math::{Drift, PI, Rng, TAU, clamp, cos, exp, js_max, js_min, log2, pow, sin, smoothstep, sqrt};
use crate::physics::CM_H2O;

/// 4-point Gauss-Legendre quadrature nodes and weights on [0, 1] along the membranous fold
/// length (y = 0 anterior commissure -> y = 1 posterior vocal process).
const GL_Y: [f64; 4] = [0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970263];
const GL_W: [f64; 4] = [0.17392742256872692, 0.3260725774312731, 0.3260725774312731, 0.17392742256872692];
/// Precomputed longitudinal bowing amplitude sin(pi * (0.08 + 0.84 * y_i)).
const GL_BOW: [f64; 4] = [0.42048828412516396, 0.9467164552087643, 0.9467164552087643, 0.42048828412516396];

#[derive(Clone, Copy, Debug)]
pub struct GlottisParams {
    /// fundamental frequency (Hz)
    pub f0: f64,
    /// peak vibratory area (cm²) at full effort
    pub amplitude: f64,
    /// abduction: static opening between the vocal processes (cm²)
    pub abduction: f64,
    /// posterior chink leakage (cm²), always open
    pub chink: f64,
    /// open quotient 0..1
    pub open_quotient: f64,
    /// how much of the cycle folds held apart lose of their closed phase, per cm² of abduction
    pub open_with_abduction: f64,
    /// fraction of the open phase spent opening (0.5 symmetric, larger = faster closing)
    pub skew: f64,
    /// 0 = smooth (raised-cosine) closure, 1 = abrupt slope at closure
    pub closure_sharpness: f64,
    /// vocal effort 0..1 (scales amplitude; pressed voice lowers OQ)
    pub effort: f64,
    /// cycle-to-cycle period perturbation (fraction, e.g. 0.006)
    pub jitter: f64,
    /// cycle-to-cycle amplitude perturbation (fraction, e.g. 0.04)
    pub shimmer: f64,
    /// vibrato depth (cents) and rate (Hz)
    pub vibrato_depth: f64,
    pub vibrato_rate: f64,
    /// slow random pitch drift (cents)
    pub drift: f64,
    /// vocal fry 0..1: low-frequency double-pulsing with short open phase
    pub fry: f64,
    /// diplophonia / period doubling 0..1 (alternating amplitude & period)
    pub diplophonia: f64,
    /// extra glottal closure force 0..1 (glottal stop / ejective: holds the folds shut)
    pub closure: f64,
    /// bifurcation 0..1: a logistic map drives per-cycle period and amplitude. Rising values walk
    /// through period doubling (subharmonics, ~0.3), period four (~0.55) into deterministic chaos (>0.62).
    pub chaos: f64,
    /// Enable Titze-Birkholz raised-cosine + millisecond triangular zipper closure glottis.
    /// Default `false` keeps singing, creatures, beatbox, and non-English bit-identical.
    pub kinematic_zipper: bool,
    /// Open-phase skewness bias added to `skew` (~-0.06..+0.08).
    pub mucosal_lag: f64,
    /// Physical anterior-to-posterior triangular zipper closure duration in milliseconds (~0.10..0.38 ms).
    /// Sets a natural spectral knee f_c ~ 0.44 / zip_ms (1.4–3.5 kHz): crisp 1–2 kHz, smooth 3–6 kHz rolloff.
    pub zipper_wedge: f64,
    /// Open-quotient bias added to modal OQ (-0.12 pressed .. +0.14 warm conversational).
    pub adduction_bias: f64,
    /// Physical tissue contact compression fillet in milliseconds (~0.04..0.16 ms, F0-invariant).
    pub return_fillet_ms: f64,
    /// Posterior triangular cartilaginous gap weight near vocal process (0.0..0.10).
    pub posterior_gap: f64,
    /// Closing-edge mucosal steepness floor (0.35..0.95) before zipper rounding.
    pub skew2: f64,
    /// Slow 0.5 Hz physiological drift depth modulating OQ and zipper spread (0.0..0.12).
    /// Never couples into cycle period so micro-F0 stays clean.
    pub source_drift: f64,
    /// Voicing-gated headroom-scaled transglottal pressure ΔP coupling (0.0..1.5).
    pub dp_couple: f64,
    /// Headroom-scaled voicing onset/offset adduction breathing (0.0..1.5).
    pub onset_couple: f64,
    /// F0-driven dynamic spectral tilt & OQ coupling (`-0.60..1.20`; 0 = bit-identical default).
    pub f0_tilt_couple: f64,
    /// Speaker habitual median F0 (Hz) used as the zero-crossing reference for `f0_tilt_couple`.
    pub f0_anchor: f64,
    /// Cycle-to-cycle return-phase mucosal slope micro-jitter (`0.0..0.35`; 0 = bit-identical default).
    pub return_jitter: f64,
    /// Opening-phase raised-cosine curvature exponent (`0.55..1.85`; 1.0 = bit-identical default).
    /// Sculpting `<1.0` broadens opening (`+H1`), `>1.0` sharpens opening (`+H2/H3`) in `0–1.5 kHz`.
    pub open_skew: f64,
    /// Dynamic OQ/sharpness excursion multiplier & downward closing headroom unlock (`0.40..2.40`; 1.0 = bit-identical).
    pub oq_dyn: f64,
    /// Physiological CT-muscle vocal-fold thinning above 180 Hz: d(OQ)/d(log2(f0/180)) (`0.0` = bit-identical off).
    pub high_f0_oq: f64,
    /// Mucosal-wave closing-edge acceleration asymmetry relative to baseline 0.58 (`-0.58..0.40`; 0 = bit-identical).
    pub glottal_return_asym: f64,
    /// Instantaneous transglottal pressure fold-edge compliance coupling (`-0.40..1.00`; 0 = bit-identical).
    pub subglottal_couple: f64,
    /// Low-F0 alternating mucosal period-2 / return-phase chest texture (`0.0..0.45`; 0 = bit-identical).
    pub chest_subharm: f64,
    /// Open-vowel gate (`0.0` during tight obstruents/CV onsets .. `1.0` during open voiced vowels).
    /// Default `1.0` keeps legacy behavior bit-identical.
    pub vowel_gate: f64,
    /// Obstruent & CV-onset glottal closure protection (`0.0..1.0`; 0 = bit-identical).
    pub obstruent_protect: f64,
    /// Asymptotic high-F0 (>180 Hz) OQ ceiling & zipper scaling (`0.0` = legacy linear clamp, `1.0` = smooth cap).
    pub high_f0_smooth: f64,
    /// Effort-coupled dynamic `glottal_return_asym` modulation (`-0.5..+0.5`; 0 = bit-identical).
    pub syll_asym_dyn: f64,
    /// Physiologically time-correlated (48 ms AR(1)) cycle-to-cycle micro-perturbation depth
    /// coupling period, amplitude, OQ, closure edge, and intermittent posterior leak (`0.0..1.5`; 0 = bit-identical off).
    pub corr_perturb: f64,
    /// Body-area scale for `adduct_gate` thresholds (`0.08..0.22 * abduct_scale` cm²; `1.0` = bit-identical legacy male cm²).
    pub abduct_scale: f64,
    /// Step `src_drift` on the exact `fs / 32` clock instead of once per glottal cycle.
    pub src_drift_fix: bool,
    /// P1-B: High-F0 glottal closure rebound & fillet sharpening (`0.0` = off, bit-identical).
    pub closure_rebound: f64,
}

pub const DEFAULT_GLOTTIS: GlottisParams = GlottisParams {
    f0: 110.0,
    amplitude: 0.16,
    abduction: 0.0,
    chink: 0.006,
    open_quotient: 0.62,
    open_with_abduction: 0.0,
    skew: 0.62,
    closure_sharpness: 0.6,
    effort: 0.7,
    jitter: 0.004,
    shimmer: 0.03,
    vibrato_depth: 0.0,
    vibrato_rate: 6.0,
    drift: 6.0,
    fry: 0.0,
    diplophonia: 0.0,
    closure: 0.0,
    chaos: 0.0,
    kinematic_zipper: false,
    mucosal_lag: 0.02,
    zipper_wedge: 0.22,
    adduction_bias: 0.04,
    return_fillet_ms: 0.08,
    posterior_gap: 0.0,
    skew2: 0.78,
    source_drift: 0.04,
    dp_couple: 0.0,
    onset_couple: 0.0,
    f0_tilt_couple: 0.0,
    f0_anchor: 110.0,
    return_jitter: 0.0,
    open_skew: 1.0,
    oq_dyn: 1.0,
    high_f0_oq: 0.0,
    glottal_return_asym: 0.0,
    subglottal_couple: 0.0,
    chest_subharm: 0.0,
    vowel_gate: 1.0,
    obstruent_protect: 0.0,
    high_f0_smooth: 0.0,
    syll_asym_dyn: 0.0,
    corr_perturb: 0.0,
    abduct_scale: 1.0,
    src_drift_fix: false,
    closure_rebound: 0.0,
};

#[derive(Clone, Debug)]
pub struct ParametricGlottis {
    pub fs: f64,
    pub params: GlottisParams,
    phase: f64,
    cycle_amp: f64,
    cycle_period_scale: f64,
    cycle_index: u64,
    chaos_x: f64,
    vib_phase: f64,
    rng: Rng,
    drift: Drift,
    drift_value: f64,
    drift_counter: i32,
    pitch_factor: f64,
    /// smoothed voicing gate 0..1 (telemetry)
    pub voicing: f64,
    voicing_sm: f64,
    /// smoothed transglottal pressure (dyn/cm²)
    dp_sm: f64,
    dp_coef: f64,
    voice_coef: f64,
    /// last area (telemetry)
    pub area: f64,
    /// instantaneous f0 actually used (telemetry)
    pub f0_now: f64,
    /// phonation threshold pressure (dyn/cm²)
    pub threshold: f64,
    // per-sample smoothing of control-rate parameters (steps in the glottal area at high airflow
    // radiate as clicks, because the output is the derivative of flow)
    static_sm: f64,
    closure_sm: f64,
    amp_sm: f64,
    sm_coef: f64,
    // Kinematic zipper slice constants, refreshed at the start of each cycle.
    src_drift: Drift,
    src_drift_value: f64,
    ret_rng: Rng,
    zip_tp: [f64; 4],
    zip_inv_tp: [f64; 4],
    zip_inv_tc: [f64; 4],
    zip_eps_a2: [f64; 4],
    zip_fl_end: [f64; 4],
    zip_inv_excursion: [f64; 4],
    zip_u_end: [f64; 4],
    zip_sharp: f64,
    zip_slope_end: f64,
    zip_post: f64,
    zip_open_skew: f64,
    zip_close_a1: f64,
    zip_close_a2: f64,
    zip_alt_oq: f64,
    zip_alt_fil: f64,
    zip_rebound: f64,
    dp_acc: f64,
    dp_cnt: u32,
    dp_cycle: f64,
    zip_ready: bool,
    // 48 ms AR(1) colored physiological perturbation states (inactive when corr_perturb == 0).
    corr_p: f64,
    corr_a: f64,
    corr_q: f64,
    corr_mod: f64,
}

/// Constructor voicing-gate pole (Hz). Spoken English raises it to 45.
pub const DEFAULT_VOICE_POLE_HZ: f64 = 25.0;

impl ParametricGlottis {
    pub fn new(fs: f64) -> Self {
        ParametricGlottis {
            fs,
            params: DEFAULT_GLOTTIS,
            phase: 0.0,
            cycle_amp: 1.0,
            cycle_period_scale: 1.0,
            cycle_index: 0,
            chaos_x: 0.37,
            vib_phase: 0.0,
            rng: Rng::new(777),
            drift: Drift::new(fs / 32.0, 0.3, 4242),
            drift_value: 0.0,
            drift_counter: 0,
            pitch_factor: 1.0,
            voicing: 0.0,
            voicing_sm: 0.0,
            dp_sm: 0.0,
            dp_coef: 1.0 - exp(-TAU * 30.0 / fs),
            voice_coef: 1.0 - exp(-TAU * DEFAULT_VOICE_POLE_HZ / fs),
            area: 0.0,
            f0_now: 110.0,
            threshold: 2.5 * CM_H2O,
            static_sm: 0.0,
            closure_sm: 0.0,
            amp_sm: 0.0,
            sm_coef: 1.0 - exp(-1.0 / (0.004 * fs)),
            src_drift: Drift::new(fs / 32.0, 0.5, 9187),
            src_drift_value: 0.0,
            ret_rng: Rng::new(0x51a7_3c11),
            zip_tp: [0.4; 4],
            zip_inv_tp: [2.5; 4],
            zip_inv_tc: [5.0; 4],
            zip_eps_a2: [0.002; 4],
            zip_fl_end: [0.001; 4],
            zip_inv_excursion: [1.0; 4],
            zip_u_end: [2.0; 4],
            zip_sharp: 0.78,
            zip_slope_end: 0.5 * PI * 0.78,
            zip_post: 0.0,
            zip_open_skew: 1.0,
            zip_close_a1: 0.42,
            zip_close_a2: 0.58,
            zip_alt_oq: 0.0,
            zip_alt_fil: 1.0,
            zip_rebound: 0.0,
            dp_acc: 0.0,
            dp_cnt: 0,
            dp_cycle: 6.4 * CM_H2O,
            zip_ready: false,
            corr_p: 0.0,
            corr_a: 0.0,
            corr_q: 0.0,
            corr_mod: 1.0,
        }
    }

    /// Reset phase etc.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.voicing_sm = 0.0;
        self.dp_sm = 0.0;
        self.dp_acc = 0.0;
        self.dp_cnt = 0;
        self.dp_cycle = 6.4 * CM_H2O;
        self.src_drift_value = 0.0;
        self.zip_ready = false;
        self.zip_alt_oq = 0.0;
        self.zip_alt_fil = 1.0;
        self.zip_rebound = 0.0;
        self.corr_p = 0.0;
        self.corr_a = 0.0;
        self.corr_q = 0.0;
        self.corr_mod = 1.0;
    }

    /// One-pole rate of the voicing gate (Hz). The constructor uses [`DEFAULT_VOICE_POLE_HZ`].
    pub fn set_voice_pole_hz(&mut self, hz: f64) {
        self.voice_coef = 1.0 - exp(-TAU * hz / self.fs);
    }

    /// Advance one sample. `dp` is the instantaneous transglottal pressure (p_sub − p_supra).
    /// Returns the glottal area (cm²).
    #[inline]
    pub fn next(&mut self, dp: f64) -> f64 {
        let p = self.params;
        self.dp_sm += self.dp_coef * (dp - self.dp_sm);
        if p.kinematic_zipper && self.voicing_sm > 0.45 {
            self.dp_acc += dp;
            self.dp_cnt += 1;
        }

        // drift and vibrato evaluated at a decimated rate (pitch modulation is slow)
        self.drift_counter -= 1;
        if self.drift_counter <= 0 {
            self.drift_counter = 32;
            self.drift_value = self.drift.step();
            if p.src_drift_fix {
                self.src_drift_value = self.src_drift.step();
            }
            self.vib_phase += ((p.vibrato_rate * 32.0) / self.fs) * (1.0 + 0.04 * self.drift_value);
            if self.vib_phase > 1.0 {
                self.vib_phase -= 1.0;
            }
            let cents = p.vibrato_depth * sin(TAU * self.vib_phase) + p.drift * self.drift_value;
            self.pitch_factor = pow(2.0, cents / 1200.0);
        }
        let mut f0 = p.f0 * self.pitch_factor;
        // fry pulls the rate down toward ~45 Hz
        if p.fry > 0.0 {
            f0 = f0 * (1.0 - p.fry) + js_min(f0, 48.0) * p.fry;
        }
        self.f0_now = f0;

        // voicing gate: pressure above threshold, adduction sufficient, not forcibly closed
        let pressure_gate = smoothstep(self.threshold * 0.8, self.threshold * 1.6, self.dp_sm);
        let ab_sc = p.abduct_scale;
        let adduct_gate = 1.0 - smoothstep(0.08 * ab_sc, 0.22 * ab_sc, self.static_sm - p.chink);
        let target = pressure_gate * adduct_gate * (1.0 - self.closure_sm);
        self.voicing_sm += self.voice_coef * (target - self.voicing_sm);
        self.voicing = self.voicing_sm;

        // phase advance with per-cycle perturbations
        self.phase += (f0 / self.fs) / self.cycle_period_scale;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            self.cycle_index += 1;
            let alt = if self.cycle_index & 1 == 1 { 1.0 } else { -1.0 };
            let chest_sub = if p.chest_subharm > 0.0 {
                p.chest_subharm * smoothstep(210.0, 105.0, self.f0_now)
            } else {
                0.0
            };
            let mut chaos_p = 0.0;
            let mut chaos_a = 0.0;
            if p.chaos > 0.0 {
                let r = 2.9 + 1.1 * js_min(1.0, p.chaos);
                self.chaos_x = r * self.chaos_x * (1.0 - self.chaos_x);
                if !(self.chaos_x > 0.0 && self.chaos_x < 1.0) {
                    self.chaos_x = 0.37;
                }
                let dev = self.chaos_x - 0.5;
                chaos_p = 0.45 * p.chaos * dev;
                chaos_a = 1.1 * p.chaos * dev;
            }
            let mut corr_per = 0.0;
            let mut corr_amp = 0.0;
            if p.corr_perturb > 0.0 {
                let cp = clamp(p.corr_perturb, 0.0, 1.5);
                let dt = 1.0 / clamp(self.f0_now, 55.0, 420.0);
                let rho = exp(-dt / 0.048);
                let s_in = sqrt(js_max(0.0, 1.0 - rho * rho));
                let g1 = clamp(self.ret_rng.gauss(), -2.6, 2.6);
                let g2 = clamp(self.ret_rng.gauss(), -2.6, 2.6);
                let g3 = clamp(self.ret_rng.gauss(), -2.6, 2.6);
                self.corr_p = clamp(rho * self.corr_p + s_in * g1, -2.5, 2.5);
                self.corr_a = clamp(rho * self.corr_a + s_in * (0.55 * g1 + 0.835 * g2), -2.5, 2.5);
                self.corr_q = clamp(rho * self.corr_q + s_in * (0.45 * g2 + 0.893 * g3), -2.5, 2.5);
                let dp_n = clamp(self.dp_sm / (6.4 * CM_H2O), 0.30, 1.40);
                let dp_dr = js_max(0.0, 1.0 - dp_n);
                let v_sf = 1.0 - smoothstep(0.15, 0.90, self.voicing_sm);
                let dm = 1.0 + 0.70 * dp_dr + 0.55 * v_sf;
                self.corr_mod = dm;
                corr_per = cp * 0.0040 * dm * (0.65 * self.corr_p + 0.35 * g1);
                corr_amp = cp * 0.014 * dm * (0.70 * self.corr_a + 0.30 * g2);
            }
            self.cycle_period_scale = 1.0 + p.jitter * self.rng.gauss() + corr_per + (p.diplophonia * 0.08 + chest_sub * 0.028) * alt + chaos_p;
            self.cycle_period_scale = clamp(self.cycle_period_scale, 0.55, 1.8);
            self.cycle_amp = js_max(0.12, 1.0 + p.shimmer * self.rng.gauss() + corr_amp - (p.diplophonia * 0.35 + chest_sub * 0.18) * (if alt > 0.0 { 1.0 } else { 0.0 }) + chaos_a);
            if p.chest_subharm > 0.0 {
                self.zip_alt_oq = -0.045 * chest_sub * alt;
                self.zip_alt_fil = 1.0 + 0.25 * chest_sub * alt;
            } else {
                self.zip_alt_oq = 0.0;
                self.zip_alt_fil = 1.0;
            }
            if p.kinematic_zipper {
                if self.dp_cnt > 16 {
                    self.dp_cycle = self.dp_acc / self.dp_cnt as f64;
                } else {
                    // During unvoiced stops/pauses, relax toward modal ΔP so the first voiced
                    // cycle after a stop never inherits zero closure pressure.
                    self.dp_cycle = 6.4 * CM_H2O;
                }
                self.dp_acc = 0.0;
                self.dp_cnt = 0;
                self.update_zipper_cache(p);
                self.zip_ready = true;
            }
        } else if p.kinematic_zipper && !self.zip_ready {
            self.update_zipper_cache(p);
            self.zip_ready = true;
        }

        let mut pulse = if p.kinematic_zipper {
            let mut pz = self.zipper_pulse(self.phase);
            if p.fry > 0.3 {
                let ph2 = self.phase - 0.38;
                if ph2 > 0.0 {
                    // Taper the secondary double-pulse smoothly to 0 before cycle wrap so high-OQ
                    // voices never jump discontinuously at phase = 1.0 and stay bounded in [0, 1].
                    let wrap_taper = 1.0 - smoothstep(0.92, 1.0, self.phase);
                    pz = js_min(1.0, pz + 0.55 * smoothstep(0.3, 0.8, p.fry) * wrap_taper * self.zipper_pulse(ph2));
                }
            }
            pz
        } else {
            // pulse shape within the cycle
            let mut oq = clamp(p.open_quotient - 0.18 * (p.effort - 0.5), 0.25, 0.98);
            // the chink is left out: it's a gap behind folds that still meet
            oq = js_min(0.98, oq + p.open_with_abduction * js_max(0.0, self.static_sm - p.chink));
            if p.fry > 0.0 {
                oq = oq * (1.0 - p.fry) + 0.28 * p.fry;
            }
            let mut pl = shape(self.phase, oq, p.skew, p.closure_sharpness);
            if p.fry > 0.3 {
                // second, weaker pulse shortly after the first (double pulsing typical of fry)
                let ph2 = self.phase - 0.38;
                if ph2 > 0.0 {
                    pl += 0.55 * smoothstep(0.3, 0.8, p.fry) * shape(ph2, oq * 0.8, p.skew, p.closure_sharpness);
                }
            }
            pl
        };
        if p.subglottal_couple != 0.0 && pulse > 0.0 {
            let dp_ac = clamp((dp - self.dp_sm) * (1.0 / (6.4 * CM_H2O)), -1.2, 1.2);
            pulse = clamp(pulse * (1.0 + p.subglottal_couple * 0.25 * dp_ac), 0.0, 1.35);
        }
        let effort_scale = 0.45 + 0.75 * p.effort;
        let sc = self.sm_coef;
        self.amp_sm += sc * (p.amplitude * effort_scale - self.amp_sm);
        self.closure_sm += sc * (p.closure - self.closure_sm);
        self.static_sm += sc * (p.abduction + p.chink - self.static_sm);
        let vib = self.amp_sm * self.cycle_amp * self.voicing_sm * pulse;
        let statics = self.static_sm * (1.0 - 0.92 * self.closure_sm);
        let a = js_max(0.0, vib + statics);
        self.area = a;
        a
    }

    /// Update cached 4-slice physical zipper constants pitch-synchronously at glottal closure.
    #[inline]
    fn update_zipper_cache(&mut self, p: GlottisParams) {
        let sd = if p.src_drift_fix {
            self.src_drift_value * p.source_drift
        } else {
            self.src_drift.step() * p.source_drift
        };
        let eff_delta = p.effort - 0.5;
        let corr_oq = if p.corr_perturb > 0.0 {
            clamp(p.corr_perturb, 0.0, 1.5) * 0.022 * self.corr_mod * self.corr_q
        } else {
            0.0
        };
        let oq_base = clamp(p.open_quotient - 0.18 * eff_delta + p.adduction_bias + sd + corr_oq, 0.28, 0.93);
        // Scale dynamic OQ expansion by remaining closed-phase headroom so male (OQ ~0.63)
        // gets natural H1-H2 breathing without pushing female (OQ ~0.82) into whisper.
        let headroom = clamp((0.91 - oq_base) / 0.30, 0.22, 1.0);
        let dp_norm = clamp(self.dp_cycle / (6.4 * CM_H2O), 0.30, 1.40);
        let dp_drop = js_max(0.0, 1.0 - dp_norm);
        let dp_lift = js_max(0.0, dp_norm - 1.0);
        let v_soft = 1.0 - smoothstep(0.15, 0.90, self.voicing_sm);
        let f0_ref = clamp(self.f0_now, 55.0, 420.0);
        let tc = if p.f0_tilt_couple != 0.0 {
            let f0_rel = clamp(log2(f0_ref / js_max(40.0, p.f0_anchor)), -0.60, 0.60);
            p.f0_tilt_couple * f0_rel
        } else {
            0.0
        };

        let obs_scale = if p.obstruent_protect > 0.0 {
            1.0 - clamp(p.obstruent_protect, 0.0, 1.0) * (1.0 - clamp(p.vowel_gate, 0.0, 1.0))
        } else {
            1.0
        };
        let eff_dp_drop = dp_drop * obs_scale;
        let eff_v_soft = v_soft * obs_scale;
        let (mut oq_mean, sharp_dyn, dyn_zip, dyn_fil) = if p.oq_dyn == 1.0 {
            let oqm = clamp(
                oq_base
                    + headroom * p.dp_couple * (0.24 * eff_dp_drop - 0.06 * dp_lift)
                    + headroom * p.onset_couple * (0.18 * eff_v_soft)
                    - (if tc != 0.0 {
                        // Use downward adduction headroom when pitch-accenting upward so high-OQ
                        // female voices retain full H1-H2 dynamic swing without clipping to whisper.
                        let hr_tc = if tc > 0.0 { clamp((oq_base - 0.38) / 0.30, 0.25, 1.0) } else { headroom };
                        hr_tc * 0.20 * tc
                    } else {
                        0.0
                    }),
                0.25,
                0.93,
            );
            let sdyn = 0.12 * eff_delta
                - p.dp_couple * (0.26 * eff_dp_drop - 0.08 * dp_lift)
                - p.onset_couple * (0.22 * eff_v_soft);
            let dz = 1.0 + p.dp_couple * (0.65 * eff_dp_drop - 0.15 * dp_lift) + p.onset_couple * (0.55 * eff_v_soft);
            let df = 1.0 + p.dp_couple * (0.50 * eff_dp_drop - 0.12 * dp_lift) + p.onset_couple * (0.45 * eff_v_soft);
            (oqm, sdyn, dz, df)
        } else {
            let d = clamp(p.oq_dyn, 0.40, 2.40);
            let hr_dn = clamp((oq_base - 0.32) / 0.30, 0.25, 1.0);
            let dp_term = p.dp_couple * (0.24 * eff_dp_drop - 0.14 * dp_lift);
            let hr_dp = if dp_term < 0.0 { hr_dn } else { headroom };
            let on_term = p.onset_couple * (0.18 * eff_v_soft);
            let hr_on = if on_term < 0.0 { hr_dn } else { headroom };
            let tc_term = if tc != 0.0 {
                let hr_tc = if tc > 0.0 { clamp((oq_base - 0.34) / 0.30, 0.25, 1.0) } else { headroom };
                hr_tc * 0.20 * tc
            } else {
                0.0
            };
            let oqm = clamp(oq_base + d * (hr_dp * dp_term + hr_on * on_term - tc_term), 0.22, 0.93);
            let sdyn = d
                * (0.12 * eff_delta
                    - p.dp_couple * (0.26 * eff_dp_drop - 0.14 * dp_lift)
                    - p.onset_couple * (0.22 * eff_v_soft));
            let dz = 1.0 + d * (p.dp_couple * (0.65 * eff_dp_drop - 0.28 * dp_lift) + p.onset_couple * (0.55 * eff_v_soft));
            let df = 1.0 + d * (p.dp_couple * (0.50 * eff_dp_drop - 0.24 * dp_lift) + p.onset_couple * (0.45 * eff_v_soft));
            (oqm, sdyn, dz, df)
        };
        oq_mean = js_min(0.94, oq_mean + p.open_with_abduction * js_max(0.0, self.static_sm - p.chink));
        if self.zip_alt_oq != 0.0 {
            oq_mean = clamp(oq_mean + self.zip_alt_oq, 0.22, 0.94);
        }
        if p.high_f0_oq > 0.0 && f0_ref > 180.0 {
            let hi_oct = log2(f0_ref / 180.0);
            if p.high_f0_smooth > 0.0 {
                // Smooth asymptotic ceiling (~0.855) prevents high-F0 sopranos (>215 Hz) and
                // Happy/Surprise emotions from slamming into zero closed phase (0.93).
                let s = clamp(p.high_f0_smooth, 0.0, 1.0);
                let lin = clamp(oq_mean + p.high_f0_oq * hi_oct, 0.22, 0.93);
                let room = js_max(0.0, 0.855 - oq_mean);
                let cap_hi = js_max(0.875, oq_mean);
                let sm_oq = clamp(oq_mean + room * (1.0 - exp(-2.0 * p.high_f0_oq * hi_oct)), 0.22, cap_hi);
                oq_mean = lin + (sm_oq - lin) * s;
            } else {
                oq_mean = clamp(oq_mean + p.high_f0_oq * hi_oct, 0.22, 0.93);
            }
        }
        if p.fry > 0.0 {
            // High-speed glottography (#190): physiological creak sits near OQ 0.14–0.18, not 0.28.
            oq_mean = oq_mean * (1.0 - p.fry) + 0.16 * p.fry;
        }
        let skew = clamp(p.skew + p.mucosal_lag - 0.08 * sd - p.dp_couple * 0.05 * dp_drop, 0.45, 0.80);
        // Steep mucosal closing edge before physical zipper spread (effort & ΔP firm closure cleanly)
        let mut sharp = clamp(
            p.skew2
                + 0.35 * (p.closure_sharpness - 0.35)
                + sharp_dyn
                - 0.25 * sd,
            0.24,
            0.96,
        );
        if tc != 0.0 {
            sharp = clamp(sharp + 0.24 * tc, 0.24, 0.96);
        }
        // Accelerating mucosal-wave closing edge (Titze 1988 / LF model): area stays fuller
        // early in closing (preserving warm H1-H2) then accelerates 1.58x into vocal-fold collision
        // for a crisp physiological GCI excitation impulse.
        const CLOSE_ACCEL: f64 = 0.58;
        let dyn_asym = if p.syll_asym_dyn != 0.0 {
            p.syll_asym_dyn * clamp(eff_delta * 2.2 - 0.5 * eff_dp_drop, -0.8, 0.8) * obs_scale
        } else {
            0.0
        };
        let eff_asym = p.glottal_return_asym + dyn_asym;
        let reb = clamp(p.closure_rebound, 0.0, 1.0);
        self.zip_rebound = reb;
        let slope_end = if eff_asym == 0.0 && reb == 0.0 {
            self.zip_close_a1 = 0.42;
            self.zip_close_a2 = 0.58;
            0.5 * PI * sharp * (1.0 + CLOSE_ACCEL)
        } else {
            let accel = clamp(CLOSE_ACCEL + eff_asym + 0.20 * reb, 0.0, 0.98);
            self.zip_close_a1 = 1.0 - accel;
            self.zip_close_a2 = accel;
            0.5 * PI * sharp * (1.0 + accel)
        };

        // Convert physical zipper closure duration (ms) & contact fillet (ms) into phase units via f0
        // so the spectral rolloff knee f_c ≈ 0.44 / zip_ms stays invariant across Male 85–130 Hz & Female 165–220 Hz!
        let hi_zip = if p.high_f0_smooth > 0.0 && f0_ref > 195.0 {
            1.0 / (1.0 + 0.35 * clamp(p.high_f0_smooth, 0.0, 1.0) * log2(f0_ref / 195.0))
        } else {
            1.0
        };
        let mut zip_ms = clamp(p.zipper_wedge * hi_zip * (1.0 - 0.30 * eff_delta + 0.8 * sd) * js_max(0.50, dyn_zip), 0.04, 1.30);
        let mut fil_ms = clamp(p.return_fillet_ms * hi_zip * (1.0 - 0.25 * eff_delta) * js_max(0.50, dyn_fil), 0.02, 0.85);
        if reb > 0.0 && f0_ref > 170.0 {
            fil_ms = clamp(fil_ms / (1.0 + 0.28 * reb * log2(f0_ref / 170.0)), 0.02, 0.85);
        }
        if self.zip_alt_fil != 1.0 {
            fil_ms = clamp(fil_ms * self.zip_alt_fil, 0.02, 0.85);
        }
        if tc != 0.0 {
            zip_ms = clamp(zip_ms * clamp(1.0 - 0.40 * tc, 0.50, 1.75), 0.04, 1.30);
            fil_ms = clamp(fil_ms * clamp(1.0 - 0.50 * tc, 0.45, 1.85), 0.02, 0.85);
        }
        if p.return_jitter > 0.0 {
            let rj = clamp(self.ret_rng.gauss() * p.return_jitter, -0.45, 0.55);
            zip_ms = clamp(zip_ms * (1.0 + 0.70 * rj), 0.04, 1.30);
            fil_ms = clamp(fil_ms * (1.0 + 1.00 * rj), 0.02, 0.85);
        }
        let mut post_leak = p.posterior_gap;
        if p.corr_perturb > 0.0 {
            let cp = clamp(p.corr_perturb, 0.0, 1.5) * self.corr_mod;
            zip_ms = clamp(zip_ms * (1.0 + 0.14 * cp * self.corr_p), 0.04, 1.30);
            fil_ms = clamp(fil_ms * (1.0 + 0.18 * cp * self.corr_p), 0.02, 0.85);
            post_leak += 0.014 * cp * js_max(0.0, self.corr_q);
        }
        let zip_ph = clamp(f0_ref * zip_ms * 1e-3, 0.004, 0.28);
        let eps_ph = clamp(f0_ref * fil_ms * 1e-3, 0.002, 0.24);

        self.zip_sharp = sharp;
        self.zip_slope_end = slope_end;
        self.zip_post = clamp(post_leak, 0.0, 0.14);
        self.zip_open_skew = clamp(p.open_skew, 0.55, 1.85);

        // At high F0 the same contact delay in ms takes more of the cycle.
        // Leave the last slice its closed phase by advancing the whole
        // contact sequence. Clipping slices separately can make the two
        // posterior slices close simultaneously, losing the pressure-
        // dependent delay between them.
        let latest = 0.95 - zip_ph * (GL_Y[3] - 0.5);
        let centre = js_min(oq_mean, latest);
        for i in 0..4 {
            let oq_i = clamp(centre + zip_ph * (GL_Y[i] - 0.5), 0.25, 0.95);
            let tp = oq_i * skew;
            let tc = js_max(0.04, oq_i - tp);
            let eps_a = js_max(0.008, slope_end * (eps_ph / tc));
            let eps_a2 = eps_a * eps_a;
            let u_end = (1.0 - tp) / tc;
            let rc_end = js_max(-2.0, -slope_end * js_max(0.0, u_end - 1.0));
            let fl_end = 0.5 * (rc_end + sqrt(rc_end * rc_end + eps_a2));

            self.zip_tp[i] = tp;
            self.zip_inv_tp[i] = 1.0 / tp;
            self.zip_inv_tc[i] = 1.0 / tc;
            self.zip_eps_a2[i] = eps_a2;
            self.zip_fl_end[i] = fl_end;
            self.zip_u_end[i] = u_end;
            // Rounding contact also lifts raw = 1 at peak opening. Restore
            // both endpoints so each slice meets the opening branch at 1
            // without a step in area (and hence a pressure impulse).
            let fl_peak = 0.5 * (1.0 + sqrt(1.0 + eps_a2));
            self.zip_inv_excursion[i] = 1.0 / (fl_peak - fl_end);
        }
    }

    /// Birkholz-Titze raised-cosine opening + millisecond triangular zipper closure pulse (0..1).
    /// Broad raised-cosine opening preserves warm 80–300 Hz H1; steep mucosal closing preserves
    /// 1–2.5 kHz clarity; progressive anterior-to-posterior zipper (zip_ms) + C^inf contact fillet
    /// rolls off harsh 3.5–6 kHz buzz cleanly without muffling vowels.
    #[inline]
    fn zipper_pulse(&self, ph: f64) -> f64 {
        const W_BOW: [f64; 4] = [
            GL_W[0] * GL_BOW[0],
            GL_W[1] * GL_BOW[1],
            GL_W[2] * GL_BOW[2],
            GL_W[3] * GL_BOW[3],
        ];
        const INV_W_SUM: f64 = 1.0 / (W_BOW[0] + W_BOW[1] + W_BOW[2] + W_BOW[3]);
        let sharp = self.zip_sharp;
        let one_m_sharp = 1.0 - sharp;
        let slope_end = self.zip_slope_end;
        let post = self.zip_post;

        let mut area = 0.0;
        let open_skew = self.zip_open_skew;
        for i in 0..4 {
            let tp = self.zip_tp[i];
            let p_i = if ph < tp {
                let b = 0.5 - 0.5 * cos(PI * ph * self.zip_inv_tp[i]);
                if open_skew == 1.0 { b } else { pow(js_max(0.0, b), open_skew) }
            } else {
                let u = (ph - tp) * self.zip_inv_tc[i];
                let raw = if u <= 1.0 {
                    let ua = u * (self.zip_close_a1 + self.zip_close_a2 * u);
                    one_m_sharp * (0.5 + 0.5 * cos(PI * ua)) + sharp * cos(0.5 * PI * ua)
                } else {
                    js_max(-2.0, -slope_end * (u - 1.0))
                };
                let sm = 0.5 * (raw + sqrt(raw * raw + self.zip_eps_a2[i]));
                let mut val = js_max(0.0, sm - self.zip_fl_end[i]) * self.zip_inv_excursion[i];
                if self.zip_rebound > 0.0 {
                    let u_hi = js_min(1.38, self.zip_u_end[i]);
                    if u > 0.78 && u < u_hi && u_hi > 0.84 {
                        let r_t = (u - 0.78) / (u_hi - 0.78);
                        let lobe = sin(PI * r_t);
                        let arrest = 0.055 * self.zip_rebound * lobe * lobe * exp(-1.8 * r_t);
                        val = js_min(1.0, val + arrest * (1.0 - val));
                    }
                }
                val
            };
            let y = GL_Y[i];
            area += W_BOW[i] * (p_i + post * y * y * (1.0 - p_i));
        }
        area * INV_W_SUM
    }

    pub fn cycle_phase(&self) -> f64 {
        self.phase
    }

    /// How many of the smoothed values are denormal (for tests: none should be).
    pub fn denormal_states(&self) -> usize {
        [self.dp_sm, self.voicing_sm, self.amp_sm, self.closure_sm, self.static_sm].iter().filter(|x| crate::airway::network::is_denormal(**x)).count()
    }

    /// Zero the smoothed values that have decayed to nothing (see `AirwayNetwork::flush_tiny`):
    /// with the breath off or the folds apart each of them heads for zero and would otherwise
    /// stall among the denormals. Called at control rate.
    pub fn flush_tiny(&mut self) {
        use crate::airway::network::tiny;
        tiny(&mut self.dp_sm);
        tiny(&mut self.voicing_sm);
        tiny(&mut self.amp_sm);
        tiny(&mut self.closure_sm);
        tiny(&mut self.static_sm);
    }
}

/// Normalised area pulse (0..1) at cycle phase ph.
#[inline]
fn shape(ph: f64, oq: f64, skew: f64, sharp: f64) -> f64 {
    if ph >= oq {
        return 0.0;
    }
    let t = ph / oq;
    let s = clamp(skew, 0.3, 0.9);
    if t < s {
        return 0.5 - 0.5 * cos((PI * t) / s);
    }
    let u = (t - s) / (1.0 - s);
    let soft = 0.5 + 0.5 * cos(PI * u);
    let hard = cos(0.5 * PI * u);
    soft + (hard - soft) * sharp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_pitch_preserves_the_delay_between_posterior_contacts() {
        let mut g = ParametricGlottis::new(96_000.0);
        for f0 in [110.0, 280.0] {
            g.f0_now = f0;
            let p = GlottisParams {
                kinematic_zipper: true,
                open_quotient: 0.75,
                adduction_bias: 0.0,
                high_f0_oq: 0.36,
                effort: 0.5,
                source_drift: 0.0,
                zipper_wedge: 0.50,
                ..DEFAULT_GLOTTIS
            };
            g.update_zipper_cache(p);
            let contact = g.zip_tp.map(|tp| tp / (p.skew + p.mucosal_lag));
            let spread = f0 * p.zipper_wedge * 1e-3;
            for i in 1..4 {
                let delay = spread * (GL_Y[i] - GL_Y[i - 1]);
                assert!((contact[i] - contact[i - 1] - delay).abs() < 1e-12, "{f0} Hz: {contact:?}");
            }
            if f0 == 110.0 {
                assert!((0.5 * (contact[0] + contact[3]) - p.open_quotient).abs() < 1e-12);
            } else {
                assert!((contact[3] - 0.95).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn zipper_area_is_continuous_at_each_slice_peak() {
        let mut g = ParametricGlottis::new(96_000.0);
        for (f0, oq, fillet) in [(110.0, 0.62, 0.060), (185.0, 0.74, 0.095), (265.0, 0.88, 0.120)] {
            g.f0_now = f0;
            g.update_zipper_cache(GlottisParams {
                open_quotient: oq,
                return_fillet_ms: fillet,
                kinematic_zipper: true,
                open_skew: 1.5,
                posterior_gap: 0.02,
                ..DEFAULT_GLOTTIS
            });
            // Each of the four slices reverses at a different phase. The
            // other three are still moving, so compare one-sided limits.
            for tp in g.zip_tp {
                let step = g.zipper_pulse(tp + 1e-10) - g.zipper_pulse(tp - 1e-10);
                assert!(step.abs() < 1e-8, "{f0} Hz at phase {tp}: area jumped by {step}");
            }
        }
    }

    #[test]
    fn correlated_perturbation_is_deterministic_and_zero_is_bit_identical() {
        let mut g_off_a = ParametricGlottis::new(48_000.0);
        let mut g_off_b = ParametricGlottis::new(48_000.0);
        let mut g_on_a = ParametricGlottis::new(48_000.0);
        let mut g_on_b = ParametricGlottis::new(48_000.0);
        let p_off = GlottisParams {
            kinematic_zipper: true,
            f0: 195.0,
            effort: 0.62,
            corr_perturb: 0.0,
            ..DEFAULT_GLOTTIS
        };
        let p_on = GlottisParams { corr_perturb: 1.0, ..p_off };
        g_off_a.params = p_off;
        g_off_b.params = p_off;
        g_on_a.params = p_on;
        g_on_b.params = p_on;
        let mut diff_on_off = 0.0f64;
        for _ in 0..4800 {
            let oa = g_off_a.next(8.0 * CM_H2O);
            let ob = g_off_b.next(8.0 * CM_H2O);
            assert_eq!(oa.to_bits(), ob.to_bits(), "corr_perturb=0 must be bit-identical");
            let na = g_on_a.next(8.0 * CM_H2O);
            let nb = g_on_b.next(8.0 * CM_H2O);
            assert!(na.is_finite());
            assert_eq!(na.to_bits(), nb.to_bits(), "corr_perturb=1 must be deterministic");
            diff_on_off = diff_on_off.max((na - oa).abs());
        }
        assert!(diff_on_off > 1e-6, "corr_perturb=1 should modulate cycle-to-cycle glottal flow");
    }

    #[test]
    fn closure_rebound_cycle_continuity_high_oq() {
        let mut g = ParametricGlottis::new(48_000.0);
        let p = GlottisParams {
            kinematic_zipper: true,
            f0: 220.0,
            open_quotient: 0.93,
            zipper_wedge: 0.25,
            return_fillet_ms: 0.08,
            closure_rebound: 1.0,
            posterior_gap: 0.0,
            ..DEFAULT_GLOTTIS
        };
        g.f0_now = 220.0;
        g.params = p;
        g.update_zipper_cache(p);
        let end_val = g.zipper_pulse(0.999999);
        assert!(end_val.abs() < 1e-4, "rebound leaked at cycle end: {end_val}");
        // Verify C1 slope matching at u = 1.0 for each slice without post-hoc kink.
        let sharp = g.zip_sharp;
        let a1 = g.zip_close_a1;
        let a2 = g.zip_close_a2;
        let eps = 1e-6;
        let ua_lo = (1.0 - eps) * (a1 + a2 * (1.0 - eps));
        let raw_lo = (1.0 - sharp) * (0.5 + 0.5 * cos(PI * ua_lo)) + sharp * cos(0.5 * PI * ua_lo);
        let raw_hi = -g.zip_slope_end * eps;
        let dr_lo = (0.0 - raw_lo) / eps;
        let dr_hi = (raw_hi - 0.0) / eps;
        assert!((dr_lo - dr_hi).abs() < 1e-3, "slope kink at u=1: left={dr_lo} right={dr_hi}");
    }

    #[test]
    fn high_f0_smooth_continuous_at_180hz() {
        let eval_oq = |f0: f64| -> f64 {
            let mut g = ParametricGlottis::new(48_000.0);
            let p = GlottisParams {
                kinematic_zipper: true,
                f0,
                open_quotient: 0.90,
                high_f0_oq: 0.25,
                high_f0_smooth: 1.0,
                zipper_wedge: 0.04,
                ..DEFAULT_GLOTTIS
            };
            g.f0_now = f0;
            g.params = p;
            g.update_zipper_cache(p);
            g.zip_tp[0] / clamp(p.skew + p.mucosal_lag, 0.45, 0.80)
        };
        let lo = eval_oq(179.99);
        let hi = eval_oq(180.01);
        assert!((hi - lo).abs() < 1e-3, "OQ step at 180 Hz: lo={lo} hi={hi}");
    }
}
