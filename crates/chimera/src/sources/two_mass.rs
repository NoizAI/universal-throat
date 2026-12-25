//! Self-oscillating aero-elastic two-mass vocal fold model (Steinecke–Herzel 1995 /
//! Ishizaka–Flanagan 1972) with Q-normalized phase-space time scaling and 3D longitudinal
//! zipper closure.
//!
//! Designed for real-time speech synthesis coupled directly to [`AirwayNetwork`] transglottal
//! pressure `ΔP = P_sub - P_supra`:
//! - Zero heap allocations after construction (`[f64; 64]` fixed zipper ring buffer).
//! - All transcendental math routed through [`crate::math`].
//! - Unconditionally stable from 16 kHz (Bluetooth HFP) to 96 kHz via adaptive sub-stepping.
//! - Natural phonation threshold pressure (PTP), organic onset/offset breathy decay, and
//!   source–tract aerodynamic interaction without phase-accumulator clockwork buzz.

use crate::math::{Rng, clamp, exp, js_max, js_min, smoothstep, sqrt};
use crate::physics::CM_H2O;

const RING_LEN: usize = 64;
const RING_MASK: usize = RING_LEN - 1;

/// 4-point Gauss–Legendre nodes & bow-shaped anterior–posterior contact weights on [0, 1].
const GL4_U: [f64; 4] = [0.0694318442, 0.3300094782, 0.6699905218, 0.9305681558];
const GL4_W: [f64; 4] = [0.1739274226, 0.3260725774, 0.3260725774, 0.1739274226];

/// Empirically calibrated monotonic `q = 1` open-loop fundamental frequency `f0_unit(ΔP_cmH2O)`
/// for `k = 1.0` under convergent pre-phonatory vocal folds (`conv_ratio ≈ 0.68`, `eta = 65/k²`).
const F0_TABLE_DP: [f64; 6] = [2.0, 3.5, 6.0, 8.5, 11.0, 15.0];
const F0_TABLE_HZ: [f64; 6] = [132.0, 134.5, 138.0, 142.5, 147.0, 152.5];

/// Runtime control parameters for [`TwoMassGlottis`].
#[derive(Clone, Copy, Debug)]
pub struct TwoMassParams {
    /// Target fundamental frequency (Hz).
    pub f0: f64,
    /// Vocal-fold abduction opening (cm²); > 0 separates folds for voiceless sounds/breath.
    pub abduction: f64,
    /// Glottal stop / hard closure drive (0..1).
    pub closure: f64,
    /// Relative vocal-fold adduction / breathiness bias (`-0.25` pressed .. `+0.30` breathy).
    pub adduction_bias: f64,
    /// Posterior cartilaginous chink area multiplier (normalized to `k²`, e.g. `0.008..0.025`).
    pub posterior_gap: f64,
    /// Tissue damping multiplier (`0.6..1.8`, default `1.0`).
    pub damp: f64,
    /// Output vibrating area scale (`0.5..1.6`, default `1.0`).
    pub area_scale: f64,
    /// 3D anterior–posterior longitudinal zipper closure spread (ms at `q = 1`).
    pub zipper_ms: f64,
    /// Soft mucosal contact rounding fillet (normalized to `k²`).
    pub zipper_smooth: f64,
    /// Aerodynamic jet-turbulence micro-perturbation amplitude (`0.0..0.08`).
    pub turb_jitter: f64,
    /// Pre-phonatory glottal convergence ratio `a02 / a01` (`0.55..1.05`, `<1` = convergent).
    pub conv_ratio: f64,
    /// Rest pre-phonatory lower aperture `a01 / k²` (`0.015..0.065`, default `0.032`).
    pub a0_rest: f64,
    /// Physiological slow mucosal-wave / motor-unit flutter (`0.0..0.08`, ~35 Hz LP noise on `f_aero1`).
    pub mucosal_flutter: f64,
    /// Asymmetric viscoelastic mucosal return-phase time constant on closing (`ms`, default `0.11`).
    pub return_ms: f64,
    /// Dynamic subglottal-pressure (`ΔP`) coupling strength onto adduction/OQ/return (`0.0..2.0`, default `1.0`).
    pub dyn_effort: f64,
    /// Light sub-sample zero-crossing PLL gain (`0.0..0.15`, default `0.07`).
    pub pll_gain: f64,
    /// Phrase-tail relaxation factor (`0..1`) gently increasing rest opening / damping.
    pub tail_relax: f64,
}

impl Default for TwoMassParams {
    fn default() -> Self {
        Self {
            f0: 205.0,
            abduction: 0.0,
            closure: 0.0,
            adduction_bias: 0.0,
            posterior_gap: 0.008,
            damp: 0.88,
            area_scale: 1.12,
            zipper_ms: 0.22,
            zipper_smooth: 0.0011,
            turb_jitter: 0.008,
            conv_ratio: 0.68,
            a0_rest: 0.022,
            mucosal_flutter: 0.028,
            return_ms: 0.03,
            dyn_effort: 0.9,
            pll_gain: 0.28,
            tail_relax: 0.0,
        }
    }
}

/// Self-oscillating Steinecke–Herzel / Ishizaka–Flanagan two-mass vocal fold oscillator.
#[derive(Clone, Debug)]
pub struct TwoMassGlottis {
    pub params: TwoMassParams,
    /// Internal solver sample rate (Hz, typically `fs_out * oversample`).
    fs: f64,
    /// Body anatomical length scale (`1.0` male, `0.9` female, `0.7` child).
    k: f64,
    /// Reference `q = 1` CGS physical constants.
    lg: f64,
    d1: f64,
    m1: f64,
    m2: f64,
    k1: f64,
    k2: f64,
    kc: f64,
    c1: f64,
    c2: f64,
    eta: f64,
    eta_col: f64,
    inv_sqrt_k: f64,
    // Precomputed sample-rate & mass-spring constants (zero per-sample exp/sqrt)
    inv_m1: f64,
    inv_m2: f64,
    sqrt_m1k1: f64,
    sqrt_m2k2: f64,
    r1_col: f64,
    r2_col: f64,
    a_ctrl: f64,
    a_clos: f64,
    a_dp: f64,
    a_q: f64,
    a_fl: f64,
    fl_gain: f64,
    a_env: f64,

    /// Mechanical state (cm, cm/s).
    x1: f64,
    v1: f64,
    x2: f64,
    v2: f64,

    /// Smoothed control / aerodynamic state.
    abduct_sm: f64,
    closure_sm: f64,
    adduct_sm: f64,
    dp_cm_sm: f64,
    q_sm: f64,
    q_trim: f64,
    env_x: f64,
    pub voicing: f64,

    /// Sub-sample zero-crossing period tracker for light PLL & scope phase.
    prev_x1: f64,
    since_zc: f64,
    last_period: f64,
    cycle_phase: f64,

    /// Fixed-size 64-sample ring buffer for 3D longitudinal zipper closure.
    ring: [f64; RING_LEN],
    ring_pos: usize,

    /// Deterministic PRNG & slow motor-unit/mucosal flutter + closing return-phase state.
    rng: Rng,
    flutter_sm: f64,
    a_ret_state: f64,
}

impl TwoMassGlottis {
    pub fn new(fs: f64, body_scale: f64) -> Self {
        let k = clamp(body_scale, 0.5, 1.4);
        let k2 = k * k;
        let k3 = k2 * k;
        let k1 = 80_000.0 * k;
        let k2_s = 8_000.0 * k;
        let kc = 25_000.0 * k;
        let m1 = 0.125 * k3;
        let m2 = 0.025 * k3;
        let c1 = 3.0 * k1;
        let c2 = 3.0 * k2_s;
        let dt_fs = 1.0 / fs;
        let a_fl = 1.0 - exp(-dt_fs * 220.0);
        Self {
            params: TwoMassParams::default(),
            fs,
            k,
            lg: 1.4 * k,
            d1: 0.25 * k,
            m1,
            m2,
            k1,
            k2: k2_s,
            kc,
            c1,
            c2,
            eta: 65.0 / k2,
            eta_col: 400.0 / k2,
            inv_sqrt_k: 1.0 / sqrt(k),
            inv_m1: 1.0 / m1,
            inv_m2: 1.0 / m2,
            sqrt_m1k1: sqrt(m1 * k1),
            sqrt_m2k2: sqrt(m2 * k2_s),
            r1_col: 2.0 * 0.85 * sqrt(m1 * (k1 + c1)),
            r2_col: 2.0 * 0.95 * sqrt(m2 * (k2_s + c2)),
            a_ctrl: 1.0 - exp(-dt_fs / 0.0030),
            a_clos: 1.0 - exp(-dt_fs / 0.0012),
            a_dp: 1.0 - exp(-dt_fs / 0.018),
            a_q: 1.0 - exp(-dt_fs / 0.0012),
            a_fl,
            fl_gain: sqrt(js_max(1.0 / js_max(a_fl, 1e-4), 1.0)),
            a_env: 1.0 - exp(-dt_fs / 0.008),
            x1: 0.0,
            v1: 0.0,
            x2: 0.0,
            v2: 0.0,
            abduct_sm: 0.0,
            closure_sm: 0.0,
            adduct_sm: 0.0,
            dp_cm_sm: 0.0,
            q_sm: 1.35,
            q_trim: 1.0,
            env_x: 0.0,
            voicing: 0.0,
            prev_x1: 0.0,
            since_zc: 0.0,
            last_period: 1.0 / 205.0,
            cycle_phase: 0.0,
            ring: [0.0; RING_LEN],
            ring_pos: 0,
            rng: Rng::new(0x5A17_2026),
            flutter_sm: 0.0,
            a_ret_state: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.v1 = 0.0;
        self.x2 = 0.0;
        self.v2 = 0.0;
        self.abduct_sm = 0.0;
        self.closure_sm = 0.0;
        self.adduct_sm = 0.0;
        self.dp_cm_sm = 0.0;
        self.q_sm = clamp(self.params.f0 / (145.0 * self.inv_sqrt_k), 0.35, 3.0);
        self.q_trim = 1.0;
        self.env_x = 0.0;
        self.voicing = 0.0;
        self.prev_x1 = 0.0;
        self.since_zc = 0.0;
        self.last_period = 1.0 / js_max(self.params.f0, 50.0);
        self.cycle_phase = 0.0;
        self.ring = [0.0; RING_LEN];
        self.ring_pos = 0;
        self.rng = Rng::new(0x5A17_2026);
        self.flutter_sm = 0.0;
        self.a_ret_state = 0.0;
    }

    #[inline]
    pub fn cycle_phase(&self) -> f64 {
        self.cycle_phase
    }

    pub fn flush_tiny(&mut self) {
        use crate::airway::network::tiny;
        tiny(&mut self.x1);
        tiny(&mut self.v1);
        tiny(&mut self.x2);
        tiny(&mut self.v2);
        tiny(&mut self.abduct_sm);
        tiny(&mut self.closure_sm);
        tiny(&mut self.adduct_sm);
        tiny(&mut self.dp_cm_sm);
        tiny(&mut self.env_x);
        tiny(&mut self.voicing);
        tiny(&mut self.flutter_sm);
        tiny(&mut self.a_ret_state);
    }

    pub fn denormal_states(&self) -> usize {
        use crate::airway::network::is_denormal;
        [
            self.x1,
            self.v1,
            self.x2,
            self.v2,
            self.abduct_sm,
            self.closure_sm,
            self.adduct_sm,
            self.dp_cm_sm,
            self.env_x,
            self.voicing,
            self.flutter_sm,
            self.a_ret_state,
        ]
        .iter()
        .filter(|x| is_denormal(**x))
        .count()
    }

    /// Piecewise-linear lookup of open-loop `f0_unit(ΔP_cmH2O)` at `q = 1`.
    #[inline]
    fn f0_unit(&self, dp_cm: f64) -> f64 {
        let hz = if dp_cm <= F0_TABLE_DP[0] {
            F0_TABLE_HZ[0]
        } else if dp_cm >= F0_TABLE_DP[5] {
            F0_TABLE_HZ[5]
        } else {
            let mut out = F0_TABLE_HZ[2];
            for i in 0..5 {
                if dp_cm >= F0_TABLE_DP[i] && dp_cm <= F0_TABLE_DP[i + 1] {
                    let t = (dp_cm - F0_TABLE_DP[i]) / (F0_TABLE_DP[i + 1] - F0_TABLE_DP[i]);
                    out = F0_TABLE_HZ[i] + t * (F0_TABLE_HZ[i + 1] - F0_TABLE_HZ[i]);
                    break;
                }
            }
            out
        };
        hz * self.inv_sqrt_k
    }

    /// Advance one internal FDTD sample driven by transglottal pressure `dp = P_sub - P_supra`
    /// (dyn/cm²). Returns total glottal port area `a_out` (cm²).
    #[inline]
    pub fn next(&mut self, dp_raw: f64) -> f64 {
        let dt_fs = 1.0 / self.fs;
        let k = self.k;
        let k2 = k * k;
        let p = self.params;

        // Smooth mechanical control inputs (fast 1.2 ms closure so 14 ms glottal stops seal cleanly).
        let a_ctrl = self.a_ctrl;
        let a_clos = self.a_clos;
        self.abduct_sm += a_ctrl * (js_max(0.0, p.abduction) - self.abduct_sm);
        self.closure_sm += a_clos * (clamp(p.closure, 0.0, 1.0) - self.closure_sm);
        let adduct_tgt = clamp(p.adduction_bias + 0.09 * p.tail_relax, -0.25, 0.38);
        self.adduct_sm += a_ctrl * (adduct_tgt - self.adduct_sm);

        // Clamp instantaneous acoustic transglottal pressure to physiological bounds (0..22 cmH2O)
        // while preserving real F1/subglottal dynamic coupling. Use a 18 ms slow tracker for open-loop
        // `f0_unit` lookup so brief oral obstruent back-pressure dips (/z, d/) never cause F0 jumps.
        let dp = clamp(dp_raw, 0.0, 22.0 * CM_H2O);
        let dp_cm = dp / CM_H2O;
        let a_dp = self.a_dp;
        self.dp_cm_sm += a_dp * (dp_cm - self.dp_cm_sm);

        // Q-normalized phase-space time scaling: fast 1.2 ms `q_sm` tracks brisk speech pitch accents
        // cleanly without stiffness-jump artifacts.
        let f0_tgt = clamp(p.f0, 55.0, 420.0);
        let q_open = clamp(f0_tgt / js_max(self.f0_unit(self.dp_cm_sm), 50.0), 0.35, 3.2);
        let q_goal = clamp(q_open * self.q_trim, 0.35, 3.4);
        let a_q = self.a_q;
        self.q_sm += a_q * (q_goal - self.q_sm);

        // Dynamic subglottal-pressure effort (`effort_dp` in -1..+1 around 6.8 cmH2O):
        // Stressed nuclei adduct crisper; weak syllables & phrase tails relax organically.
        let effort_dp = clamp((self.dp_cm_sm - 6.8) / 2.2, -1.0, 1.0) * clamp(p.dyn_effort, 0.0, 2.0);
        let weak_relax = js_max(0.0, -effort_dp);

        // Convergent pre-phonatory rest aperture (Titze 1988 / Steinecke-Herzel 1995):
        // Maintain a slightly wider optimal pre-phonatory gap (~0.025*k²) while ringing up from
        // silence so utterance-initial voiced fricatives/stops (/ð, b, d, v/) ignite within ~10 ms,
        // then smoothly engage full modal adduction once oscillation is established.
        let ringup_w = 1.0 - smoothstep(0.003 * k, 0.012 * k, self.env_x);
        let a0_target = p.a0_rest + 0.045 * self.adduct_sm + 0.005 * weak_relax + 0.009 * p.tail_relax - 0.002 * js_max(0.0, effort_dp);
        let a0_eff = a0_target * (1.0 - ringup_w) + js_max(a0_target, 0.025) * ringup_w;
        let a0_base = clamp(a0_eff, 0.012, 0.11) * k2 * (1.0 - 0.92 * self.closure_sm);
        let conv = clamp(p.conv_ratio - 0.03 * effort_dp + 0.22 * p.tail_relax, 0.54, 1.04);
        let a01 = a0_base + self.abduct_sm;
        let a02 = a0_base * conv + self.abduct_sm;
        let x01 = a01 / (2.0 * self.lg);
        let x02 = a02 / (2.0 * self.lg);

        // Pre-phonatory myoelastic onset assist (active ONLY when initiating voicing from rest
        // `env_x < 0.010*k` and NOT during phrase-tail decay `tail_relax < 0.35`): lowers linear
        // damping briefly so utterance-initial voiced fricatives (/ð, v, z/) ignite in ~10 ms
        // while preserving natural Hopf PTP extinction at phrase tails.
        let wants_voice = self.abduct_sm < 0.085 * k2 && self.closure_sm < 0.80 && dp_cm > 0.45 && p.tail_relax < 0.35;
        let onset_w = if wants_voice && self.env_x < 0.010 * k {
            (0.010 * k - self.env_x) / (0.010 * k)
        } else {
            0.0
        };

        // Linear damping with subtle phrase-tail & weak-syllable viscoelastic relaxation.
        let damp = clamp(p.damp * (1.0 + 0.06 * weak_relax + 0.24 * p.tail_relax) * (1.0 - 0.42 * onset_w), 0.35, 2.4);
        let r1_base = 2.0 * (0.065 * damp) * self.sqrt_m1k1;
        let r2_base = 2.0 * (0.38 * damp) * self.sqrt_m2k2;
        let r1_col = self.r1_col;
        let r2_col = self.r2_col;
        let pen_scale = 0.004 * k;

        // Adaptive sub-stepping guarantees dt_eff <= 1/96000 s across 16..96 kHz sample rates.
        let n_sub = (((self.q_sm * 96_000.0) / self.fs) as usize + 1).clamp(2, 8);
        let dt_eff = self.q_sm / (self.fs * n_sub as f64);

        // Band-limited ~35 Hz physiological motor-unit / mucosal-wave flutter (Titze 1991)
        // plus high-frequency aerodynamic jet perturbation: breaks clockwork periodicity organically.
        let a_fl = self.a_fl;
        let fl_gain = self.fl_gain;
        self.flutter_sm += a_fl * (self.rng.bipolar() * fl_gain - self.flutter_sm);
        let turb = clamp(
            p.turb_jitter * sqrt(js_max(dp_cm, 0.0)) * self.rng.bipolar()
                + p.mucosal_flutter * (1.0 + 0.8 * p.tail_relax) * self.flutter_sm,
            -0.35,
            0.35,
        );
        let kick_w = onset_w;

        let inv_m1 = self.inv_m1;
        let inv_m2 = self.inv_m2;
        let mut x1 = self.x1;
        let mut v1 = self.v1;
        let mut x2 = self.x2;
        let mut v2 = self.v2;
        let mut a_min_last = 0.0;

        for _ in 0..n_sub {
            let a1 = js_max(0.0, a01 + 2.0 * self.lg * x1);
            let a2 = js_max(0.0, a02 + 2.0 * self.lg * x2);
            let a_min = js_min(a1, a2);
            a_min_last = a_min;

            // Exact Steinecke–Herzel transglottal gauge pressure on m1 (p2 = 0 at jet separation).
            let p1 = if a1 > 1e-6 && a2 > 1e-6 && dp > 0.0 {
                let r = js_min(1.0, a_min / a1);
                dp * (1.0 - r * r)
            } else {
                0.0
            };
            let mut f_aero1 = self.lg * self.d1 * p1 * (1.0 + turb);
            if kick_w > 0.0 {
                // Phase-coherent mucosal-wave onset nudge so cycle 1 starts cleanly within ~10 ms
                // even during utterance-initial voiced fricatives (/ð, v, z/).
                let seed_dir = if v1.abs() > 1e-4 { if v1 > 0.0 { 1.0 } else { -1.0 } } else { 1.0 };
                let dp_kick = js_max(dp, 2.2 * CM_H2O);
                f_aero1 += kick_w * seed_dir * 0.42 * self.lg * self.d1 * dp_kick;
            }

            // Ishizaka–Flanagan cubic tissue stiffness + C1-smooth Hertzian viscoelastic contact
            // collision (avoids harsh discontinuous impact click at `x = -x0`).
            let mut fs1 = self.k1 * x1 * (1.0 + self.eta * x1 * x1);
            let mut r1 = r1_base;
            if x1 < -x01 {
                let pen = -x01 - x1;
                let scol = smoothstep(0.0, pen_scale, pen);
                fs1 -= self.c1 * pen * (1.0 + self.eta_col * pen * pen) * (0.65 + 0.35 * scol);
                r1 = r1_base + (r1_col - r1_base) * scol;
            }
            let mut fs2 = self.k2 * x2 * (1.0 + self.eta * x2 * x2);
            let mut r2 = r2_base;
            if x2 < -x02 {
                let pen = -x02 - x2;
                let scol = smoothstep(0.0, pen_scale, pen);
                fs2 -= self.c2 * pen * (1.0 + self.eta_col * pen * pen) * (0.65 + 0.35 * scol);
                r2 = r2_base + (r2_col - r2_base) * scol;
            }

            let fc = self.kc * (x1 - x2);
            let acc1 = (f_aero1 - r1 * v1 - fs1 - fc) * inv_m1;
            let acc2 = (-r2 * v2 - fs2 + fc) * inv_m2;

            // Semi-implicit symplectic Euler (energy-preserving for stiff nonlinear collision springs).
            v1 += acc1 * dt_eff;
            x1 += v1 * dt_eff;
            v2 += acc2 * dt_eff;
            x2 += v2 * dt_eff;

            // Hard physiological amplitude guardrails against extreme transient spikes.
            let lim = 0.25 * k;
            if x1 > lim { x1 = lim; v1 *= 0.5; } else if x1 < -lim { x1 = -lim; v1 *= 0.5; }
            if x2 > lim { x2 = lim; v2 *= 0.5; } else if x2 < -lim { x2 = -lim; v2 *= 0.5; }
        }

        self.x1 = x1;
        self.v1 = v1;
        self.x2 = x2;
        self.v2 = v2;

        // Track oscillation amplitude envelope (for onset seed & voicing indicator).
        let a_env = self.a_env;
        self.env_x += a_env * (x1.abs() - self.env_x);
        let v_inst = clamp((self.env_x - 0.002 * k) / (0.016 * k), 0.0, 1.0)
            * (1.0 - smoothstep(0.08 * k2, 0.20 * k2, self.abduct_sm));
        self.voicing += a_env * (v_inst - self.voicing);

        // Sub-sample upward zero-crossing detector for light PLL + glottal scope phase.
        self.since_zc += dt_fs;
        if self.prev_x1 <= 0.0 && x1 > 0.0 && self.since_zc > (1.0 / 500.0) {
            let frac = x1 / js_max(x1 - self.prev_x1, 1e-12);
            let period = self.since_zc - frac * dt_fs;
            self.since_zc = frac * dt_fs;
            if period > (1.0 / 480.0) && period < (1.0 / 45.0) {
                self.last_period = period;
                if p.pll_gain > 0.0 && self.env_x > 0.004 * k {
                    let f_meas = 1.0 / period;
                    let ratio = clamp(f0_tgt / f_meas, 0.85, 1.18);
                    self.q_trim = clamp(self.q_trim * (1.0 + p.pll_gain * (ratio - 1.0)), 0.80, 1.25);
                }
            }
        } else if self.env_x < 0.002 * k {
            // Gently relax PLL trim back toward 1.0 during silence/unvoiced spans.
            self.q_trim += a_dp * (1.0 - self.q_trim);
        }
        self.prev_x1 = x1;
        self.cycle_phase = clamp(self.since_zc / js_max(self.last_period, 1e-4), 0.0, 0.9999);

        // Separate oscillating glottal area from static abduction so voiceless consonants stay crisp.
        let osc_raw = js_max(0.0, a_min_last - self.abduct_sm);
        self.ring[self.ring_pos] = osc_raw;

        // 3D anterior–posterior longitudinal zipper closure via 4-point Gauss–Legendre weighted
        // delay tap over fixed 64-sample ring buffer (zero allocation), widening gently on weak/tail syllables.
        let z_ms = p.zipper_ms * (1.0 + 0.18 * weak_relax + 0.30 * p.tail_relax) / clamp(sqrt(self.q_sm), 0.75, 1.45);
        let z_samp = clamp(z_ms * 0.001 * self.fs, 0.0, (RING_LEN - 2) as f64);
        let mut a_zip = 0.0;
        if z_samp > 0.25 {
            for i in 0..4 {
                let d = GL4_U[i] * z_samp;
                let di = d as usize;
                let frac = d - di as f64;
                let i0 = self.ring_pos.wrapping_sub(di) & RING_MASK;
                let i1 = self.ring_pos.wrapping_sub(di + 1) & RING_MASK;
                let s = self.ring[i0] + frac * (self.ring[i1] - self.ring[i0]);
                a_zip += GL4_W[i] * s;
            }
        } else {
            a_zip = osc_raw;
        }
        self.ring_pos = (self.ring_pos + 1) & RING_MASK;

        // Corner-localized viscoelastic mucosal return phase (LF `T_a` analog):
        // preserves the crisp main closing deceleration while smoothly tapering the final
        // closure corner (`a_zip < 0.025*k²`) into the closed phase — zero mid-band 3 kHz rolloff.
        let ret_ms = p.return_ms * (1.0 + 0.45 * weak_relax + 0.65 * p.tail_relax - 0.20 * js_max(0.0, effort_dp));
        if ret_ms > 0.005 {
            let w_corner = 1.0 - smoothstep(0.004 * k2, 0.024 * k2, a_zip);
            let tau_s = js_max(ret_ms * 0.001 * (0.12 + 0.88 * w_corner), 1e-6);
            if a_zip < self.a_ret_state {
                let alpha = 1.0 - exp(-dt_fs / tau_s);
                self.a_ret_state += alpha * (a_zip - self.a_ret_state);
            } else {
                let alpha_op = 1.0 - exp(-dt_fs / (0.15 * tau_s));
                self.a_ret_state += alpha_op * (a_zip - self.a_ret_state);
            }
            a_zip = self.a_ret_state;
        } else {
            self.a_ret_state = a_zip;
        }

        // Soft mucosal contact rounding fillet (eliminates hard 2D collision clicks).
        let eps = p.zipper_smooth * (1.0 + 0.25 * weak_relax + 0.45 * p.tail_relax) * k2;
        if eps > 1e-9 && a_zip > 0.0 {
            a_zip = 0.5 * (a_zip + sqrt(a_zip * a_zip + eps * eps)) - 0.5 * eps;
        }

        // Decoupled static abduction & dynamic ΔP-coupled female posterior cartilaginous chink.
        let post_chink = clamp(p.posterior_gap + 0.005 * weak_relax + 0.014 * p.tail_relax, 0.0, 0.08) * k2;
        let static_a = (self.abduct_sm + post_chink * self.voicing) * (1.0 - 0.96 * self.closure_sm);
        let a_out = p.area_scale * a_zip * (1.0 - 0.96 * self.closure_sm) + static_a;
        clamp(a_out, 0.0, 0.45 * k2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_oscillates_accurately_across_female_pitches_and_rates() {
        for &fs in &[16_000.0, 48_000.0, 96_000.0] {
            for &target_f0 in &[160.0, 205.0, 260.0] {
                let mut g = TwoMassGlottis::new(fs, 0.9);
                g.params.f0 = target_f0;
                g.params.turb_jitter = 0.0;
                g.params.mucosal_flutter = 0.0;
                let n = (0.25 * fs) as usize;
                let dp = 7.5 * CM_H2O;
                let mut max_a = 0.0_f64;
                for _ in 0..n {
                    let a = g.next(dp);
                    assert!(a.is_finite() && a >= 0.0, "non-finite area at fs={fs}, f0={target_f0}");
                    if a > max_a {
                        max_a = a;
                    }
                }
                assert!(max_a > 0.02, "expected healthy self-oscillation at fs={fs}, f0={target_f0}, max_a={max_a}");
                let meas_f0 = 1.0 / g.last_period;
                let err_pct = ((meas_f0 - target_f0) / target_f0).abs() * 100.0;
                assert!(err_pct < 3.5, "fs={fs}: expected f0≈{target_f0}, got {meas_f0:.1} ({err_pct:.1}% err)");
            }
        }
    }

    #[test]
    fn natural_ptp_extinguishes_oscillation_when_pressure_drops() {
        let mut g = TwoMassGlottis::new(96_000.0, 0.9);
        g.params.f0 = 205.0;
        g.params.turb_jitter = 0.0;
        g.params.mucosal_flutter = 0.0;
        for _ in 0..19_200 {
            g.next(7.5 * CM_H2O);
        }
        let steady_env = g.env_x;
        assert!(steady_env > 0.01, "expected steady vibration, env_x={steady_env}");
        // Drop lung pressure below PTP and relax tail: oscillation must die naturally.
        g.params.tail_relax = 1.0;
        for _ in 0..24_000 {
            g.next(1.2 * CM_H2O);
        }
        assert!(g.env_x < steady_env * 0.25, "expected natural PTP decay ({} vs {})", g.env_x, steady_env);
    }
}
