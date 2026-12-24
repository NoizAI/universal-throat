//! Asymmetric four-mass (left/right lower+upper) self-oscillating vocal fold model
//! (Steinecke & Herzel 1995) in dimensionless phase-space coordinates for wide-range
//! bioacoustic creature synthesis (10 Hz infrasonic rumbles up to 1.8 kHz feline cries).
//!
//! Key physical properties:
//! - True bilateral fold collision & Bernoulli aerodynamic energy transfer coupled directly
//!   to the FDTD transglottal pressure `dp = P_sub - P_supra`.
//! - Left–right stiffness/mass detuning `Q(asymmetry)` produces genuine deterministic Hopf
//!   onset, period-doubling subharmonics (`f0/2`), biphonation, and low-dimensional chaotic
//!   roaring — replacing synthetic logistic-map jitter.
//! - Zero heap allocations after construction (`[f64; 64]` fixed zipper ring buffer),
//!   transcendental math strictly through [`crate::math`], unconditionally stable at 16–192 kHz.

use crate::airway::network::tiny;
use crate::math::{PI, Rng, clamp, exp, js_max, js_min, smoothstep, sqrt};
use crate::physics::CM_H2O;

const RING_LEN: usize = 64;
const RING_MASK: usize = RING_LEN - 1;

const GL4_U: [f64; 4] = [0.0694318442, 0.3300094782, 0.6699905218, 0.9305681558];
const GL4_W: [f64; 4] = [0.1739274226, 0.3260725774, 0.3260725774, 0.1739274226];

/// Nominal angular oscillation frequency of the normalized `(m1=1, k1=1, m2=0.2, k2=0.1, kc=0.3125)`
/// limit cycle under `dp_norm ≈ 1.0`, used to map dimensionless time `τ` cleanly to `f0`.
const OMEGA_LC_NOM: f64 = 1.48;

#[derive(Clone, Copy, Debug)]
pub struct AsymGlottisParams {
    /// Target fundamental frequency (Hz, 8..2000).
    pub f0: f64,
    /// Peak vibrating glottal area scale (cm²).
    pub area_scale: f64,
    /// Static abduction area (cm²); > 0 separates folds for breath / hiss.
    pub abduction: f64,
    /// Posterior cartilaginous chink (cm²) during voicing.
    pub chink: f64,
    /// Nominal operating transglottal pressure (cmH₂O) where `dp_norm = 1.0`.
    pub p_ref_cmh2o: f64,
    /// Left–right fold asymmetry / chaos drive (`0.0` symmetric modal .. `1.0` chaotic roar).
    pub asymmetry: f64,
    /// Tissue damping multiplier (`0.55..2.2`, higher = softer / breathier / faster decay).
    pub damp: f64,
    /// Pre-phonatory convergence `a02 / a01` (`0.52..0.95`, `< 1` convergent).
    pub conv_ratio: f64,
    /// Normalized rest lower opening `a01` (`0.22..0.70`, higher = breathier/softer open quotient).
    pub a0_rest: f64,
    /// Longitudinal anterior–posterior zipper spread as fraction of cycle (`0.0..0.30`).
    pub zipper_frac: f64,
    /// Corner viscoelastic return time as fraction of cycle (`0.0..0.25`, higher = softer spectral tilt).
    pub return_frac: f64,
    /// Soft contact fillet (`0.005..0.12` in normalized opening units).
    pub fillet: f64,
    /// Physiological motor-unit / mucosal flutter depth (`0.0..0.25`).
    pub flutter: f64,
    /// Slow pitch/tension drift depth (`0.0..0.06`, fractional f0 wander).
    pub drift_depth: f64,
    /// Aerodynamic jet micro-perturbation depth (`0.0..0.15`).
    pub turb_jitter: f64,
    /// Optional slow ventricular / false-fold pressure-coupled throat modulation (`0.0..1.0`).
    pub ventricular: f64,
    /// Light PLL gain when symmetric (`0.0..0.30`); automatically fades to 0 as `asymmetry` grows.
    pub pll_gain: f64,
    /// Pressure-to-pitch coupling (natural pitch rise/fall with subglottal pressure, `0.0..0.25`).
    pub dp_pitch_couple: f64,
}

impl Default for AsymGlottisParams {
    fn default() -> Self {
        Self {
            f0: 100.0,
            area_scale: 0.4,
            abduction: 0.0,
            chink: 0.008,
            p_ref_cmh2o: 10.0,
            asymmetry: 0.0,
            damp: 1.0,
            conv_ratio: 0.68,
            a0_rest: 0.34,
            zipper_frac: 0.08,
            return_frac: 0.06,
            fillet: 0.025,
            flutter: 0.05,
            drift_depth: 0.012,
            turb_jitter: 0.025,
            ventricular: 0.0,
            pll_gain: 0.18,
            dp_pitch_couple: 0.08,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AsymTwoMassGlottis {
    pub params: AsymGlottisParams,
    fs: f64,
    // Left & right two-mass states (dimensionless)
    x1l: f64,
    v1l: f64,
    x2l: f64,
    v2l: f64,
    x1r: f64,
    v1r: f64,
    x2r: f64,
    v2r: f64,
    // Slow ventricular / false-fold resonator state (subharmonic throat rattle)
    xv: f64,
    vv: f64,
    // Smoothed controls & tracking
    abduct_sm: f64,
    dp_norm_sm: f64,
    f0_sm: f64,
    f0_inited: bool,
    q_trim: f64,
    env_x: f64,
    pub voicing: f64,
    pub area: f64,
    // Period tracker for light symmetric PLL
    prev_x: f64,
    since_zc: f64,
    pub last_period: f64,
    // Longitudinal zipper ring buffer
    ring: [f64; RING_LEN],
    ring_pos: usize,
    a_ret_state: f64,
    // Physiological flutter & slow drift
    rng: Rng,
    flutter_sm: f64,
    drift_sm: f64,
}

impl AsymTwoMassGlottis {
    pub fn new(fs: f64, seed: u32) -> Self {
        Self {
            params: AsymGlottisParams::default(),
            fs,
            x1l: 0.02,
            v1l: 0.0,
            x2l: 0.0,
            v2l: 0.0,
            x1r: 0.015,
            v1r: 0.0,
            x2r: 0.0,
            v2r: 0.0,
            xv: 0.0,
            vv: 0.0,
            abduct_sm: 0.0,
            dp_norm_sm: 0.0,
            f0_sm: 100.0,
            f0_inited: false,
            q_trim: 1.0,
            env_x: 0.0,
            voicing: 0.0,
            area: 0.0,
            prev_x: 0.0,
            since_zc: 0.0,
            last_period: 0.01,
            ring: [0.0; RING_LEN],
            ring_pos: 0.0 as usize,
            a_ret_state: 0.0,
            rng: Rng::new(seed.max(1)),
            flutter_sm: 0.0,
            drift_sm: 0.0,
        }
    }

    pub fn flush_tiny(&mut self) {
        tiny(&mut self.x1l);
        tiny(&mut self.v1l);
        tiny(&mut self.x2l);
        tiny(&mut self.v2l);
        tiny(&mut self.x1r);
        tiny(&mut self.v1r);
        tiny(&mut self.x2r);
        tiny(&mut self.v2r);
        tiny(&mut self.xv);
        tiny(&mut self.vv);
        tiny(&mut self.abduct_sm);
        tiny(&mut self.dp_norm_sm);
        tiny(&mut self.env_x);
        tiny(&mut self.voicing);
        tiny(&mut self.a_ret_state);
        tiny(&mut self.flutter_sm);
        tiny(&mut self.drift_sm);
    }

    #[inline]
    pub fn next(&mut self, dp_raw: f64) -> f64 {
        let dt_fs = 1.0 / self.fs;
        let p = self.params;
        let p_ref = js_max(1.5, p.p_ref_cmh2o) * CM_H2O;

        // Smooth abduction & slow pressure tracker
        let a_ctrl = 1.0 - exp(-dt_fs / 0.004);
        self.abduct_sm += a_ctrl * (js_max(0.0, p.abduction) - self.abduct_sm);

        let dp = clamp(dp_raw, 0.0, 5.0 * p_ref);
        let dp_norm = dp / p_ref;
        let a_dp = 1.0 - exp(-dt_fs / 0.018);
        self.dp_norm_sm += a_dp * (dp_norm - self.dp_norm_sm);

        // Physiological slow drift (~3.5 Hz) and motor-unit / mucosal flutter (~32 Hz)
        let a_dr = 1.0 - exp(-dt_fs * 22.0);
        let dr_gain = sqrt(js_max(1.0 / js_max(a_dr, 1e-4), 1.0));
        self.drift_sm += a_dr * (self.rng.bipolar() * dr_gain - self.drift_sm);

        let a_fl = 1.0 - exp(-dt_fs * 200.0);
        let fl_gain = sqrt(js_max(1.0 / js_max(a_fl, 1e-4), 1.0));
        self.flutter_sm += a_fl * (self.rng.bipolar() * fl_gain - self.flutter_sm);

        // Natural pressure-pitch coupling & slow biological drift (supports 8 Hz elephant up to 6.5 kHz seal)
        let f0_base = clamp(p.f0, 8.0, 6500.0);
        if !self.f0_inited || self.env_x < 0.004 {
            self.f0_sm = f0_base;
            self.f0_inited = true;
        } else {
            let a_f0 = 1.0 - exp(-dt_fs / 0.0025);
            self.f0_sm += a_f0 * (f0_base - self.f0_sm);
        }
        let dp_pitch = 1.0 + p.dp_pitch_couple * clamp(self.dp_norm_sm - 0.85, -0.5, 0.8);
        let drift_mul = 1.0 + p.drift_depth * clamp(self.drift_sm, -2.2, 2.2);
        let f0_eff = clamp(self.f0_sm * dp_pitch * drift_mul, 7.0, 7000.0);

        // Asymmetry parameter Q (Steinecke–Herzel 1995 Sec. II.B):
        // k_r = Q * k_l, m_r = m_l / Q => eigenfrequency ratio ω_r / ω_l = Q.
        // Crossing Q ≈ 0.62..0.44 triggers genuine period-doubling, biphonation, and chaos.
        let asym = clamp(p.asymmetry, 0.0, 1.0);
        let q_asym = 1.0 - 0.56 * asym;
        let k1_l = 1.0;
        let k2_l = 0.10;
        let kc_l = 0.3125;
        let m1_l = 1.0;
        let m2_l = 0.20;

        let k1_r = q_asym * k1_l;
        let k2_r = q_asym * k2_l;
        let kc_r = q_asym * kc_l;
        let m1_r = m1_l / q_asym;
        let m2_r = m2_l / q_asym;

        let c1_l = 3.0 * k1_l;
        let c2_l = 3.0 * k2_l;
        let c1_r = 3.0 * k1_r;
        let c2_r = 3.0 * k2_r;
        let eta = 0.32;

        // Pre-phonatory normalized gap (abduction opens the glottis and suppresses self-oscillation)
        let abd_norm = if p.area_scale > 1e-4 {
            clamp(self.abduct_sm / p.area_scale, 0.0, 4.0)
        } else {
            4.0
        };
        let a01 = clamp(p.a0_rest, 0.18, 0.78) + 1.15 * abd_norm;
        let a02 = clamp(p.a0_rest * clamp(p.conv_ratio, 0.50, 0.98), 0.10, 0.75) + 1.15 * abd_norm;

        // Gentle onset assist only when waking from rest under above-threshold pressure
        let wants_voice = abd_norm < 0.45 && dp_norm > 0.22 && p.area_scale > 1e-4;
        let onset_w = if wants_voice && self.env_x < 0.16 {
            (0.16 - self.env_x) / 0.16
        } else {
            0.0
        };

        let damp = clamp(p.damp * (1.0 - 0.30 * onset_w) * (1.0 - 0.32 * asym), 0.32, 2.6);
        let r1_l = 2.0 * (0.075 * damp) * sqrt(m1_l * k1_l);
        let r2_l = 2.0 * (0.34 * damp) * sqrt(m2_l * k2_l);
        let r1_r = 2.0 * (0.075 * damp) * sqrt(m1_r * k1_r);
        let r2_r = 2.0 * (0.34 * damp) * sqrt(m2_r * k2_r);
        // Elastic Hertzian collision with moderate damping (overdamping kills period-doubling)
        let z_col = 0.45 - 0.32 * asym;
        let r1_col_l = 2.0 * z_col * sqrt(m1_l * (k1_l + c1_l));
        let r2_col_l = 2.0 * (z_col + 0.15) * sqrt(m2_l * (k2_l + c2_l));
        let r1_col_r = 2.0 * z_col * sqrt(m1_r * (k1_r + c1_r));
        let r2_col_r = 2.0 * (z_col + 0.15) * sqrt(m2_r * (k2_r + c2_r));

        // Dimensionless time step with adaptive sub-stepping for unconditional stability (16..192 kHz, 8..6500 Hz)
        let d_tau = (2.0 * PI * f0_eff * self.q_trim / OMEGA_LC_NOM) * dt_fs;
        let n_sub = ((d_tau / 0.10).ceil() as usize).clamp(2, 24);
        let h = d_tau / n_sub as f64;

        let turb = clamp(
            p.turb_jitter * sqrt(js_max(dp_norm, 0.0)) * self.rng.bipolar()
                + p.flutter * clamp(self.flutter_sm, -2.5, 2.5),
            -0.45,
            0.45,
        );

        // Slow ventricular / false-fold resonator (~0.31× f0) for thick reptilian/carnivore rattle
        let vent_mix = clamp(p.ventricular, 0.0, 1.0);
        if vent_mix > 0.01 && dp_norm > 0.25 && abd_norm < 0.5 {
            let wv = 2.0 * PI * (0.31 * f0_eff);
            let f_v = 0.55 * dp_norm * (1.0 + 0.6 * turb) * (0.3 + 0.7 * self.voicing);
            let acc_v = f_v - 2.0 * 0.18 * wv * self.vv - wv * wv * self.xv * (1.0 + 1.8 * self.xv * self.xv);
            self.vv += acc_v * dt_fs;
            self.xv += self.vv * dt_fs;
            self.xv = clamp(self.xv, -0.9, 0.9);
            self.vv = clamp(self.vv, -20.0 * wv, 20.0 * wv);
        } else {
            let dec = exp(-dt_fs / 0.025);
            self.xv *= dec;
            self.vv *= dec;
        }
        let vent_mod = 1.0 + 0.42 * vent_mix * self.xv;

        // Aerodynamic drive gain calibrated so PTP ≈ 0.25..0.35 dp_norm and amplitude stays ~0.6..1.1
        let drive_scale = 2.35 * vent_mod * (1.0 + 0.22 * asym);

        let (mut x1l, mut v1l, mut x2l, mut v2l) = (self.x1l, self.v1l, self.x2l, self.v2l);
        let (mut x1r, mut v1r, mut x2r, mut v2r) = (self.x1r, self.v1r, self.x2r, self.v2r);
        let mut a_min_last = 0.0;

        for _ in 0..n_sub {
            let a1_raw = a01 + 0.5 * (x1l + x1r);
            let a2_raw = a02 + 0.5 * (x2l + x2r);
            let a1 = js_max(0.0, a1_raw);
            let a2 = js_max(0.0, a2_raw);
            let a_min = js_min(a1, a2);
            a_min_last = a_min;

            // Bernoulli intraglottal pressure (positive when convergent a1 > a2)
            let p1 = if a1 > 1e-4 && a2 > 1e-4 && dp_norm > 0.0 {
                let r = js_min(1.0, a_min / a1);
                drive_scale * dp_norm * (1.0 - r * r) * (1.0 + turb)
            } else {
                0.0
            };

            let kick = if onset_w > 0.0 {
                let dir = if v1l.abs() > 1e-3 { if v1l > 0.0 { 1.0 } else { -1.0 } } else { 1.0 };
                onset_w * dir * 0.48 * js_max(dp_norm, 0.45)
            } else {
                0.0
            };

            // Bilateral midline collision force when a1_raw < 0 or a2_raw < 0
            let (pen1, rcol1_w) = if a1_raw < 0.0 {
                let pen = -a1_raw;
                let s = smoothstep(0.0, 0.06, pen);
                (pen * (1.0 + 1.4 * pen * pen) * (0.65 + 0.35 * s), s)
            } else {
                (0.0, 0.0)
            };
            let (pen2, rcol2_w) = if a2_raw < 0.0 {
                let pen = -a2_raw;
                let s = smoothstep(0.0, 0.06, pen);
                (pen * (1.0 + 1.4 * pen * pen) * (0.65 + 0.35 * s), s)
            } else {
                (0.0, 0.0)
            };

            // Left fold
            let fs1l = k1_l * x1l * (1.0 + eta * x1l * x1l) - c1_l * pen1;
            let fs2l = k2_l * x2l * (1.0 + eta * x2l * x2l) - c2_l * pen2;
            let r1l = r1_l + (r1_col_l - r1_l) * rcol1_w;
            let r2l = r2_l + (r2_col_l - r2_l) * rcol2_w;
            let fcl = kc_l * (x1l - x2l);
            let acc1l = (p1 + kick - r1l * v1l - fs1l - fcl) / m1_l;
            let acc2l = (-r2l * v2l - fs2l + fcl) / m2_l;

            // Right fold (detuned by Q_asym)
            let fs1r = k1_r * x1r * (1.0 + eta * x1r * x1r) - c1_r * pen1;
            let fs2r = k2_r * x2r * (1.0 + eta * x2r * x2r) - c2_r * pen2;
            let r1r = r1_r + (r1_col_r - r1_r) * rcol1_w;
            let r2r = r2_r + (r2_col_r - r2_r) * rcol2_w;
            let fcr = kc_r * (x1r - x2r);
            let acc1r = (p1 + kick * 0.85 - r1r * v1r - fs1r - fcr) / m1_r;
            let acc2r = (-r2r * v2r - fs2r + fcr) / m2_r;

            // Symplectic Euler
            v1l += acc1l * h;
            x1l += v1l * h;
            v2l += acc2l * h;
            x2l += v2l * h;

            v1r += acc1r * h;
            x1r += v1r * h;
            v2r += acc2r * h;
            x2r += v2r * h;

            // Stability guardrails
            let lim = 3.2;
            if x1l > lim { x1l = lim; v1l *= 0.5; } else if x1l < -lim { x1l = -lim; v1l *= 0.5; }
            if x2l > lim { x2l = lim; v2l *= 0.5; } else if x2l < -lim { x2l = -lim; v2l *= 0.5; }
            if x1r > lim { x1r = lim; v1r *= 0.5; } else if x1r < -lim { x1r = -lim; v1r *= 0.5; }
            if x2r > lim { x2r = lim; v2r *= 0.5; } else if x2r < -lim { x2r = -lim; v2r *= 0.5; }
        }

        self.x1l = x1l;
        self.v1l = v1l;
        self.x2l = x2l;
        self.v2l = v2l;
        self.x1r = x1r;
        self.v1r = v1r;
        self.x2r = x2r;
        self.v2r = v2r;

        let x_avg = 0.5 * (x1l + x1r);
        let a_env = 1.0 - exp(-dt_fs / 0.010);
        self.env_x += a_env * (x_avg.abs() - self.env_x);
        let v_inst = clamp((self.env_x - 0.04) / 0.25, 0.0, 1.0) * (1.0 - smoothstep(0.35, 0.90, abd_norm));
        self.voicing += a_env * (v_inst - self.voicing);

        // Light symmetric PLL (fades out completely as asymmetry/chaos rises so bifurcations are free)
        let pll_w = p.pll_gain * (1.0 - smoothstep(0.15, 0.45, asym));
        self.since_zc += dt_fs;
        let min_per = 1.0 / (f0_eff * 2.2);
        let max_per = 1.0 / js_max(4.0, f0_eff * 0.45);
        if self.prev_x <= 0.0 && x_avg > 0.0 && self.since_zc > min_per {
            let frac = x_avg / js_max(x_avg - self.prev_x, 1e-12);
            let period = self.since_zc - frac * dt_fs;
            self.since_zc = frac * dt_fs;
            if period > min_per && period < max_per {
                self.last_period = period;
                if pll_w > 0.001 && self.env_x > 0.10 {
                    let f_meas = 1.0 / period;
                    let ratio = clamp(f0_eff / f_meas, 0.80, 1.25);
                    self.q_trim = clamp(self.q_trim * (1.0 + pll_w * (ratio - 1.0)), 0.72, 1.38);
                }
            }
        } else if self.env_x < 0.04 || asym > 0.45 {
            self.q_trim += a_dp * (1.0 - self.q_trim);
        }
        self.prev_x = x_avg;

        // Oscillating component separated from static abduction
        let osc_norm = js_max(0.0, a_min_last - 1.15 * abd_norm);
        self.ring[self.ring_pos] = osc_norm;

        // 3D longitudinal zipper closure
        let z_samp = clamp((p.zipper_frac / js_max(f0_eff, 10.0)) * self.fs, 0.0, (RING_LEN - 2) as f64);
        let mut a_zip = if z_samp > 0.25 {
            let mut acc = 0.0;
            for i in 0..4 {
                let d = GL4_U[i] * z_samp;
                let di = d as usize;
                let frac = d - di as f64;
                let i0 = self.ring_pos.wrapping_sub(di) & RING_MASK;
                let i1 = self.ring_pos.wrapping_sub(di + 1) & RING_MASK;
                acc += GL4_W[i] * (self.ring[i0] + frac * (self.ring[i1] - self.ring[i0]));
            }
            acc
        } else {
            osc_norm
        };
        self.ring_pos = (self.ring_pos + 1) & RING_MASK;

        // Asymmetric viscoelastic return phase (shapes spectral tilt smoothly)
        let ret_s = p.return_frac / js_max(f0_eff, 10.0);
        if ret_s > 1e-5 {
            if a_zip < self.a_ret_state {
                let alpha = 1.0 - exp(-dt_fs / ret_s);
                self.a_ret_state += alpha * (a_zip - self.a_ret_state);
            } else {
                let alpha_op = 1.0 - exp(-dt_fs / js_max(0.18 * ret_s, 1e-6));
                self.a_ret_state += alpha_op * (a_zip - self.a_ret_state);
            }
            a_zip = self.a_ret_state;
        } else {
            self.a_ret_state = a_zip;
        }

        // Soft mucosal contact rounding fillet
        let eps = clamp(p.fillet, 0.002, 0.25);
        if a_zip > 0.0 {
            a_zip = 0.5 * (a_zip + sqrt(a_zip * a_zip + eps * eps)) - 0.5 * eps;
        }

        // Map normalized opening (~0..1.4) to physical cm² + static abduction & chink
        let a_out = js_max(0.0, p.area_scale * (a_zip / 1.15) + self.abduct_sm + p.chink * self.voicing);
        self.area = a_out;
        a_out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_oscillates_across_creature_pitch_and_rate_ranges() {
        for &fs in &[16_000.0, 48_000.0, 96_000.0] {
            for &f0 in &[28.0, 95.0, 620.0] {
                let mut g = AsymTwoMassGlottis::new(fs, 42);
                g.params.f0 = f0;
                g.params.area_scale = 0.5;
                g.params.p_ref_cmh2o = 12.0;
                g.params.flutter = 0.0;
                g.params.drift_depth = 0.0;
                g.params.turb_jitter = 0.0;
                let n = (0.45 * fs) as usize;
                let mut max_a = 0.0f64;
                for _ in 0..n {
                    let a = g.next(14.0 * CM_H2O);
                    assert!(a.is_finite() && a >= 0.0, "non-finite at fs={fs} f0={f0}");
                    max_a = max_a.max(a);
                }
                assert!(max_a > 0.15, "weak oscillation at fs={fs} f0={f0}: max_a={max_a}");
                let meas = 1.0 / g.last_period;
                let err = ((meas - f0) / f0).abs();
                assert!(err < 0.08, "fs={fs} target={f0} meas={meas:.1} (err={:.1}%)", err * 100.0);
            }
        }
    }

    #[test]
    fn asymmetry_produces_real_aperiodic_bifurcation() {
        let fs = 96_000.0;
        let run_cv = |asym: f64| -> f64 {
            let mut g = AsymTwoMassGlottis::new(fs, 7);
            g.params.f0 = 60.0;
            g.params.area_scale = 0.8;
            g.params.p_ref_cmh2o = 12.0;
            g.params.asymmetry = asym;
            g.params.flutter = 0.0;
            g.params.drift_depth = 0.0;
            g.params.turb_jitter = 0.0;
            let mut peaks = Vec::new();
            let mut prev2 = 0.0;
            let mut prev1 = 0.0;
            for i in 0..(1.0 * fs) as usize {
                let a = g.next(18.0 * CM_H2O);
                if i > (0.25 * fs) as usize && prev1 > prev2 && prev1 >= a && prev1 > 0.1 {
                    peaks.push(prev1);
                }
                prev2 = prev1;
                prev1 = a;
            }
            assert!(peaks.len() >= 15, "too few cycles for asym={asym}: {}", peaks.len());
            let mean = peaks.iter().sum::<f64>() / peaks.len() as f64;
            let var = peaks.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / peaks.len() as f64;
            var.sqrt() / mean.max(1e-6)
        };
        let cv_clean = run_cv(0.0);
        let cv_chaos = run_cv(0.85);
        assert!(cv_clean < 0.05, "symmetric fold should be clean periodic: cv={cv_clean:.4}");
        assert!(cv_chaos > cv_clean * 2.5 && cv_chaos > 0.04, "asymmetric fold should bifurcate: clean={cv_clean:.4} chaos={cv_chaos:.4}");
    }
}
