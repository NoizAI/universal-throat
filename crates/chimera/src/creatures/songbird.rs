//! Two-voice songbird (thrush-sized). Each side of the syrinx runs a closed-loop acoustic-coupled
//! Gardner–Mindlin labial oscillator driven by real trans-syringeal bronchial/tracheal pressure
//! (with Hopf/SNILC threshold ignition, pressure-pitch coupling, subtle physiological micro-drift,
//! syringeal jet turbulence puffs, and dynamic beak/OEC tracking).

use super::build::{TubeArea, TubeOpts, fill_areas, tube};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, NoiseSpec, PortSpec, Tube, tiny};
use crate::math::{Rng, cbrt, clamp, exp, js_max, js_min, pow, sin, smoothstep, sqrt};
use crate::physics::{WALL_TRACHEA, WallParams};

/// Mucosal oropharynx/beak-cavity lining: damps the rigid-pipe 13.5 kHz beak whistle mode
/// while keeping liquid 2–6.5 kHz songbird flute & chirp resonances crisp.
const WALL_BEAK: WallParams = WallParams {
    mass: 0.45,
    resistance: 1500.0,
    stiffness: 8.5e5,
};
use crate::sources::syrinx::{ALPHA_RANGE, BETA_RANGE, SyrinxTable, table};

const OEC_NECK: f64 = 0.03; // cm² (larynx)
const OEC_LEN: f64 = 0.35; // cm, with end corrections
const AMAX: f64 = 0.032;

// parameter indices (order of `def().params`)
const PITCH: usize = 0;
const INTERVAL: usize = 1;
const VOICES: usize = 2;
const DRIVE: usize = 3;
const TENSION: usize = 4;
const PRESSURE: usize = 5;
const PURITY: usize = 6;
const OEC: usize = 7;
const GAPE: usize = 8;

fn bilinear(tb: &SyrinxTable, grid: &[Vec<f64>], a: f64, b: f64) -> f64 {
    let as_ = &tb.alphas;
    let bs = &tb.betas;
    let fa = js_max(0.0, js_min(as_.len() as f64 - 1.0001, ((a - as_[0]) / (as_[as_.len() - 1] - as_[0])) * (as_.len() - 1) as f64));
    let fb = js_max(0.0, js_min(bs.len() as f64 - 1.0001, ((b - bs[0]) / (bs[bs.len() - 1] - bs[0])) * (bs.len() - 1) as f64));
    let ia = fa.floor();
    let ib = fb.floor();
    let u = fa - ia;
    let w = fb - ib;
    let (ia, ib) = (ia as usize, ib as usize);
    let g = |i: usize, j: usize| grid[j][i];
    (1.0 - w) * ((1.0 - u) * g(ia, ib) + u * g(ia + 1, ib)) + w * ((1.0 - u) * g(ia, ib + 1) + u * g(ia + 1, ib + 1))
}

#[derive(Clone, Debug)]
struct CoupledLabia {
    x: f64,
    y: f64,
    pub drive: f64,
    pub tension: f64,
    pub f0: f64,
    pub gate: f64,
    fs: f64,
    pub opening: f64,
    gate_sm: f64,
    dp_sm: f64,
    osc_env: f64,
    drift_sm: f64,
    flutter_sm: f64,
    rng: Rng,
    table: &'static SyrinxTable,
}

impl CoupledLabia {
    fn new(fs: f64, seed: u32) -> Self {
        Self {
            x: 0.2 + 0.04 * (seed as f64 % 5.0),
            y: 0.0,
            drive: 0.35,
            tension: 0.4,
            f0: 2600.0,
            gate: 1.0,
            fs,
            opening: 0.0,
            gate_sm: 0.0,
            dp_sm: 0.0,
            osc_env: 0.0,
            drift_sm: 0.0,
            flutter_sm: 0.0,
            rng: Rng::new(seed.max(1)),
            table: table(),
        }
    }

    #[inline(always)]
    fn rhs(x: f64, y: f64, a: f64, b: f64, fb: f64) -> (f64, f64) {
        (y, -a - b * x - x * x * x - x * x * y + x * x - x * y + fb)
    }

    fn flush_tiny(&mut self) {
        if self.gate == 0.0 {
            tiny(&mut self.gate_sm);
        }
        tiny(&mut self.dp_sm);
        tiny(&mut self.osc_env);
        tiny(&mut self.drift_sm);
        tiny(&mut self.flutter_sm);
    }

    #[inline]
    fn next(&mut self, dp: f64, p_ac_trachea: f64, x_other: f64) -> f64 {
        let dt = 1.0 / self.fs;
        let a_dp = 1.0 - exp(-dt / 0.0028);
        self.dp_sm += a_dp * (js_max(0.0, dp) - self.dp_sm);
        let p_norm = clamp(self.dp_sm / 8500.0, 0.0, 2.5);

        // Physiological micro-drift (~9 Hz) & syringeal muscle flutter (~42 Hz)
        let a_dr = 1.0 - exp(-dt * 55.0);
        let dr_g = sqrt(js_max(1.0 / js_max(a_dr, 1e-4), 1.0));
        self.drift_sm += a_dr * (self.rng.bipolar() * dr_g - self.drift_sm);

        let a_fl = 1.0 - exp(-dt * 260.0);
        let fl_g = sqrt(js_max(1.0 / js_max(a_fl, 1e-4), 1.0));
        self.flutter_sm += a_fl * (self.rng.bipolar() * fl_g - self.flutter_sm);

        // Smooth syringeal muscle gate + true aerodynamic phonation threshold
        let a_g = 1.0 - exp(-dt / 0.0022);
        self.gate_sm += a_g * (self.gate - self.gate_sm);
        let p_thresh = smoothstep(0.08, 0.36, p_norm);
        let active = self.gate_sm * p_thresh;
        let a_env = 1.0 - exp(-dt / if active > self.osc_env { 0.0042 } else { 0.0072 });
        self.osc_env += a_env * (active - self.osc_env);

        // Pressure-coupled drive & organic frequency inflection
        let drive_eff = clamp(self.drive * (0.45 + 0.65 * js_min(1.4, p_norm)) + 0.032 * self.flutter_sm, 0.02, 1.0);
        let tens_eff = clamp(self.tension + 0.022 * self.drift_sm, 0.0, 1.0);
        let tb = self.table;
        let a = ALPHA_RANGE[0] + (ALPHA_RANGE[1] - ALPHA_RANGE[0]) * drive_eff;
        let b = BETA_RANGE[0] + (BETA_RANGE[1] - BETA_RANGE[0]) * tens_eff;

        // Scale micro-instability with labial drive: liquid & silky on flute notes (low drive),
        // organically gritty on raspy finch buzzes (high drive).
        let rough_w = 0.45 + 0.85 * drive_eff;
        let p_pull = 1.0 + 0.030 * clamp(p_norm - 0.75, -0.75, 0.65);
        let f_micro = 1.0 + (0.0044 * rough_w) * clamp(self.drift_sm, -2.5, 2.5) + (0.0019 * rough_w) * clamp(self.flutter_sm, -2.5, 2.5);
        let f_eff = clamp(self.f0 * p_pull * f_micro, 250.0, 10500.0);

        // Acoustic back-pressure feedback + nonlinear cross-bronchus coupling
        let fb = clamp(0.058 * (p_ac_trachea / 4200.0) + 0.024 * x_other + (0.015 * rough_w) * self.flutter_sm, -0.24, 0.24);

        let t = bilinear(tb, &tb.t, a, b);
        let dtau = (t * f_eff) / self.fs;
        let n = js_max(1.0, (dtau / 0.06).ceil());
        let h = dtau / n;
        let mut x = self.x;
        let mut y = self.y;
        let mut i = 0.0;
        while i < n {
            let (k1x, k1y) = Self::rhs(x, y, a, b, fb);
            let (k2x, k2y) = Self::rhs(x + 0.5 * h * k1x, y + 0.5 * h * k1y, a, b, fb);
            let (k3x, k3y) = Self::rhs(x + 0.5 * h * k2x, y + 0.5 * h * k2y, a, b, fb);
            let (k4x, k4y) = Self::rhs(x + h * k3x, y + h * k3y, a, b, fb);
            x += (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
            y += (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
            i += 1.0;
        }
        if !x.is_finite() || x.abs() > 10.0 {
            x = 0.2;
            y = 0.0;
        }
        self.x = x;
        self.y = y;

        let lo = bilinear(tb, &tb.lo, a, b);
        let hi = bilinear(tb, &tb.hi, a, b);
        let u = clamp((x - lo) / js_max(1e-3, hi - lo), 0.0, 1.0);
        // Softer opening curve (1.45) softens harsh glassy overtones while pre-phonatory leak adds breathy onset
        let breath_leak = 0.11 * self.gate_sm * (1.0 - self.osc_env) * smoothstep(0.04, 0.45, p_norm);
        let amp_micro = 1.0 + (0.032 * rough_w) * clamp(self.flutter_sm, -2.5, 2.5);
        let open = clamp(pow(u, 1.50) * self.osc_env * amp_micro + breath_leak, 0.0, 1.25);
        self.opening = open;
        open
    }
}

pub struct Songbird {
    net: AirwayNetwork,
    tubes: Vec<(&'static str, Tube)>,
    bron_l: Tube,
    bron_r: Tube,
    trachea: Tube,
    beak: Tube,
    sac: usize,
    v_l: usize,
    v_r: usize,
    oec: usize,
    oec_len: f64,
    lab_l: CoupledLabia,
    lab_r: CoupledLabia,
    beak_areas: Vec<f64>,
    p_trach_dc: f64,
    prev_gate: f64,
    onset_puff: f64,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut net = AirwayNetwork::new(fs);
    let bron_l = tube(&mut net, "bronchusL", fs, 0.8, TubeArea::Uniform(0.02), TubeOpts::default());
    let bron_r = tube(&mut net, "bronchusR", fs, 0.8, TubeArea::Uniform(0.02), TubeOpts::default());
    let trachea = tube(&mut net, "trachea", fs, 3.6, TubeArea::Uniform(0.045), TubeOpts { wall: Some(WALL_TRACHEA), ..Default::default() });
    let sac = net.add_pressure_node("air sac");
    net.add_port(sac, bron_l.first_node(), PortSpec::new(0.05, 0.4));
    net.add_port(sac, bron_r.first_node(), PortSpec::new(0.05, 0.4));
    let v_l = net.add_port(bron_l.last_node(), trachea.first_node(), PortSpec::new(0.0, 0.08).kinetic(0.5, 1.0));
    let v_r = net.add_port(bron_r.last_node(), trachea.first_node(), PortSpec::new(0.0, 0.08).kinetic(0.5, 1.0));
    let oec = net.add_cavity("oec", 0.4, None);
    net.add_port(trachea.last_node(), oec, PortSpec::new(OEC_NECK, 0.25).kinetic(0.3, 0.8));
    let beak = tube(&mut net, "beak", fs, 1.3, TubeArea::Uniform(0.08), TubeOpts { wall: Some(WALL_BEAK), viscous_factor: Some(1.6), ..Default::default() });
    net.connect(oec, beak.first_node());
    let beak_rad = net.add_radiation(beak.last_node());
    net.set_flanagan_rad_out(true);
    net.set_lip_radiation(beak_rad, 1.05);
    net.set_lip_radiation_baffle(1.05);
    net.finalize();
    Box::new(Songbird {
        net,
        tubes: vec![("trachea", trachea), ("beak", beak), ("bronchusL", bron_l), ("bronchusR", bron_r)],
        bron_l,
        bron_r,
        trachea,
        beak,
        sac,
        v_l,
        v_r,
        oec,
        oec_len: cbrt(0.4),
        lab_l: CoupledLabia::new(fs, 0xB18D_0001),
        lab_r: CoupledLabia::new(fs, 0xB18D_0002),
        beak_areas: vec![0.0; beak.n],
        p_trach_dc: 0.0,
        prev_gate: 0.0,
        onset_puff: 0.0,
    })
}

impl CreatureSim for Songbird {
    fn net(&self) -> Option<&AirwayNetwork> {
        Some(&self.net)
    }
    fn net_mut(&mut self) -> Option<&mut AirwayNetwork> {
        Some(&mut self.net)
    }
    fn tubes(&self) -> &[(&'static str, Tube)] {
        &self.tubes
    }
    fn gain(&self) -> f64 {
        4.9e-7
    }
    fn control(&mut self, p: &[f64], gate: f64, dt: f64) {
        let (lab_l, lab_r) = (&mut self.lab_l, &mut self.lab_r);
        self.net.set_fixed_pressure(self.sac, p[PRESSURE] * 1000.0 * gate * 10.0); // kPa → dyn/cm²
        lab_l.f0 = p[PITCH];
        lab_r.f0 = p[PITCH] * pow(2.0, p[INTERVAL] / 12.0);
        lab_l.drive = p[DRIVE];
        lab_r.drive = p[DRIVE];
        lab_l.tension = p[TENSION];
        lab_r.tension = p[TENSION];
        // voices: 0 = left only, 0.5 = both, 1 = right only
        lab_l.gate = if p[VOICES] <= 0.5 { 1.0 } else { js_max(0.0, 2.0 - 2.0 * p[VOICES]) };
        lab_r.gate = if p[VOICES] >= 0.5 { 1.0 } else { js_max(0.0, 2.0 * p[VOICES]) };

        // Detect rapid note onsets to inject a brief natural syringeal air-puff transient
        let dg = js_max(0.0, gate - self.prev_gate);
        self.prev_gate = gate;
        self.onset_puff = js_min(1.0, self.onset_puff * exp(-dt / 0.016) + dg * 3.8);

        let f_t = if p[VOICES] > 0.75 {
            lab_r.f0
        } else if p[VOICES] < 0.25 {
            lab_l.f0
        } else {
            js_min(lab_l.f0, lab_r.f0)
        };
        let v_track = OEC_NECK / (OEC_LEN * pow(f_t / 5570.0, 2.0));
        let vol = js_min(2.5, js_max(0.04, p[PURITY] * v_track + (1.0 - p[PURITY]) * p[OEC]));
        self.net.set_node_area_target(self.oec, vol / self.oec_len);

        // Gently restrained high-f0 beak flare softens harsh >8 kHz metallic edge
        let f_gape = clamp((f_t - 1800.0) / 5600.0, 0.0, 1.0);
        let gape = clamp(p[GAPE] * (0.78 + 0.24 * f_gape), 0.02, 1.0);
        let areas = fill_areas(self.beak, |u| 0.010 + gape * (0.040 + 0.20 * u), &mut self.beak_areas);
        self.net.set_tube_targets(self.beak, areas, None, None);

        // Syringeal air-jet turbulence: gentle onset puff + breathy buzz, kept below 5.5 kHz so it never excites the 13 kHz beak pipe
        let n_gain = 1.8e-7 * (0.45 + 1.4 * p[DRIVE] + 1.6 * self.onset_puff);
        let list = [
            NoiseSpec::new(self.v_l, self.trachea.branch(1.min(self.trachea.n - 2)), self.bron_l.branch(self.bron_l.n - 2), n_gain).band(5200.0, 1500.0),
            NoiseSpec::new(self.v_r, self.trachea.branch(1.min(self.trachea.n - 2)), self.bron_r.branch(self.bron_r.n - 2), n_gain).band(5200.0, 1500.0),
        ];
        self.net.set_noise_sources(&list);
    }
    #[inline]
    fn sample(&mut self) -> f64 {
        let p_trach = self.net.p[self.trachea.first_node()];
        self.p_trach_dc += 0.002 * (p_trach - self.p_trach_dc);
        let p_ac = p_trach - self.p_trach_dc;
        let dp_l = self.net.p[self.bron_l.last_node()] - p_trach;
        let dp_r = self.net.p[self.bron_r.last_node()] - p_trach;
        let xl = self.lab_l.x;
        let xr = self.lab_r.x;
        let a_l = AMAX * self.lab_l.next(dp_l, p_ac, xr * self.lab_r.osc_env);
        self.net.set_port_area(self.v_l, a_l);
        let a_r = AMAX * self.lab_r.next(dp_r, p_ac, xl * self.lab_l.osc_env);
        self.net.set_port_area(self.v_r, a_r);
        self.net.step()
    }
    fn flush_tiny(&mut self) {
        self.lab_l.flush_tiny();
        self.lab_r.flush_tiny();
        tiny(&mut self.p_trach_dc);
        tiny(&mut self.onset_puff);
    }
    fn source_state(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        out.push(("left", self.lab_l.opening));
        out.push(("right", self.lab_r.opening));
    }
}

// --- calls --------------------------------------------------------------------------------------
fn organic_trill() -> Vec<CallKey> {
    // Canary / warbler trill with natural tempo arc, syllable-to-syllable variation in sweep depth,
    // attack breathiness, and a brief 2-phrase micro-pause so it never sounds like an LFO loop.
    let mut keys = vec![CallKey::new(0.0, &[("voices", 0.08), ("drive", 0.22), ("tension", 0.50), ("purity", 0.92), ("gape", 0.50)])];
    let n = 14usize;
    let mut t = 0.0;
    for i in 0..n {
        let u = i as f64 / (n - 1) as f64;
        let arch = 4.0 * u * (1.0 - u);
        let per = 0.086 - 0.026 * arch + sin(i as f64 * 2.3) * 0.004;
        let f_lo = 2500.0 + 420.0 * arch + sin(i as f64 * 1.9) * 110.0;
        let sweep = 1.32 + 0.16 * arch + sin(i as f64 * 3.1) * 0.06;
        let f_hi = f_lo * sweep;
        let amp = 0.48 + 0.52 * arch + sin(i as f64 * 2.7) * 0.07;
        let pres = 0.62 + 0.44 * arch;
        keys.push(CallKey::new(t, &[("gate", 0.0), ("pitch", f_lo), ("pressure", pres), ("gape", 0.36 + 0.28 * arch)]).curve(Curve::Step));
        keys.push(CallKey::new(t + per * 0.13, &[("gate", clamp(amp, 0.35, 1.0)), ("pitch", f_lo * 1.07)]).curve(Curve::Exp));
        keys.push(CallKey::new(t + per * 0.56, &[("gate", clamp(amp * 0.88, 0.30, 1.0)), ("pitch", f_hi), ("gape", 0.52 + 0.28 * arch)]).curve(Curve::Exp));
        keys.push(CallKey::new(t + per * 0.72, &[("gate", 0.0), ("pitch", f_hi * 0.91)]).curve(Curve::Exp));
        t += per + if i == 5 { 0.045 } else { 0.0 }; // tiny natural mini-breath catch mid-trill
    }
    keys
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    let trill_keys = organic_trill();

    // Lively sparrow / warbler chirp cascade: brisk accelerating downward FM chirps with organic
    // pitch hooks, varied syllable energy, and crisp beak articulation (no rubber-toy monotony).
    let mut chirp_keys = vec![k(0.0, &[("voices", 0.14), ("drive", 0.36), ("tension", 0.44), ("purity", 0.86)])];
    let mut t_c = 0.0;
    let specs: [(f64, f64, f64, f64, f64); 8] = [
        (5850.0, 2550.0, 0.056, 0.142, 0.88),
        (5600.0, 2380.0, 0.052, 0.124, 0.98),
        (6100.0, 2650.0, 0.058, 0.118, 1.00),
        (5400.0, 2300.0, 0.048, 0.098, 0.94),
        (5750.0, 2420.0, 0.050, 0.090, 0.96),
        (5150.0, 2240.0, 0.046, 0.084, 0.88),
        (4900.0, 2180.0, 0.044, 0.082, 0.82),
        (4550.0, 2080.0, 0.062, 0.105, 0.72),
    ];
    for (i, &(f_s, f_e, dur, step, amp)) in specs.iter().enumerate() {
        let f_peak = f_s * if i % 3 == 0 { 1.07 } else { 1.03 };
        let dr = 0.30 + 0.14 * ((i % 3) as f64 / 2.0);
        chirp_keys.push(k(t_c, &[("gate", 0.0), ("pitch", f_s), ("drive", dr), ("pressure", 1.15 + 0.42 * amp), ("gape", 0.84)]).curve(Curve::Step));
        chirp_keys.push(k(t_c + 0.009, &[("gate", amp), ("pitch", f_peak)]).curve(Curve::Exp));
        chirp_keys.push(k(t_c + dur * 0.80, &[("gate", amp * 0.62), ("pitch", f_e), ("gape", 0.38)]).curve(Curve::Exp));
        chirp_keys.push(k(t_c + dur, &[("gate", 0.0)]));
        t_c += step;
    }

    // Authentic zebra-finch / blackbird raspy buzz: continuous gritty biphonic harmonic-stack
    // buzz (close dissonant left+right interval ~0.55–0.95 st creating fierce 45–80 Hz beating!)
    // pulsed rapidly by ragged mini-breaths, with natural pressure swell and ragged downward drop.
    let mut buzz_keys = vec![k(0.0, &[
        ("voices", 0.50),
        ("drive", 0.96),
        ("tension", 0.08),
        ("interval", 0.65),
        ("pitch", 1480.0),
        ("purity", 0.04),
        ("oec", 0.72),
        ("gape", 0.88),
        ("pressure", 1.35),
        ("gate", 0.0),
    ])];
    // Rapid gritty buzz-pulse train (irregular mini-breath modulations, continuous buzzy texture)
    let mut tb = 0.02;
    let pulse_durs = [0.078, 0.064, 0.072, 0.058, 0.068, 0.062, 0.082, 0.095, 0.140];
    let pulse_pitches = [1440.0, 1540.0, 1590.0, 1620.0, 1560.0, 1510.0, 1460.0, 1380.0, 1260.0];
    let pulse_ivals = [0.55, 0.72, 0.85, 0.60, 0.92, 0.68, 0.78, 0.52, 0.42];
    for i in 0..pulse_durs.len() {
        let d = pulse_durs[i];
        let fp = pulse_pitches[i];
        let iv = pulse_ivals[i];
        let pres = if i < 6 { 1.48 + 0.14 * sin(i as f64 * 1.4) } else { 1.38 - 0.18 * (i - 5) as f64 };
        buzz_keys.push(k(tb, &[("gate", 0.95), ("pitch", fp), ("interval", iv), ("pressure", pres)]).curve(Curve::Exp));
        buzz_keys.push(k(tb + d * 0.58, &[("gate", 0.36), ("pitch", fp * 0.96), ("interval", iv * 1.15)]).curve(Curve::Exp));
        tb += d;
    }
    buzz_keys.push(k(tb + 0.04, &[("gate", 0.0), ("pitch", 1120.0), ("pressure", 0.75)]).curve(Curve::Exp));

    CreatureDef {
        id: "songbird",
        name: "Songbird",
        latin: "Hylocichla mustelina & kin",
        group: CreatureGroup::Bird,
        blurb: "Two closed-loop labial pairs in the syrinx, one per bronchus, each with its own pitch; a throat cavity tracks the note.",
        role: "Shimmering two-note leads, arpeggio trills, organic chirps",
        oversample: 4,
        gate_times: Some(GateTimes { attack: 0.005, release: 0.017 }),
        params: vec![
            ParamDef::new("pitch", "Pitch, left voice", 400.0, 9000.0, 2600.0).unit("Hz").log().smooth(0.008).pitch(),
            ParamDef::new("interval", "Right voice interval", -12.0, 12.0, 7.0).unit("st").smooth(0.02).digits(1),
            ParamDef::new("voices", "Left ↔ both ↔ right", 0.0, 1.0, 0.5).smooth(0.02),
            ParamDef::new("drive", "Drive (pure → raspy)", 0.0, 1.0, 0.35).smooth(0.02),
            ParamDef::new("tension", "Labial tension", 0.0, 1.0, 0.4).smooth(0.02),
            ParamDef::new("pressure", "Air-sac pressure", 0.1, 2.0, 0.9).unit("kPa").smooth(0.01).digits(2),
            ParamDef::new("purity", "Throat tracks note", 0.0, 1.0, 0.8).smooth(0.02),
            ParamDef::new("oec", "Throat cavity size", 0.05, 2.0, 0.4).unit("cm³").log().smooth(0.03).digits(2),
            ParamDef::new("gape", "Beak gape", 0.0, 1.0, 0.55).smooth(0.02),
        ],
        calls: vec![
            CallDef::new(
                "flute",
                "Flute phrase",
                "Wood-thrush 'ee-oh-lay' liquid flute notes into a two-voice biphonic shimmer trill",
                Some(2600.0),
                vec![
                    // Brief soft introductory grace note
                    k(0.0, &[("gate", 0.0), ("pitch", 1820.0), ("voices", 0.05), ("drive", 0.18), ("tension", 0.52), ("purity", 0.95), ("pressure", 0.58), ("gape", 0.38), ("interval", 7.0)]),
                    k(0.016, &[("gate", 0.52), ("pitch", 2040.0)]).curve(Curve::Exp),
                    k(0.065, &[("gate", 0.0)]),
                    // "ee-" warm liquid rising flute note
                    k(0.115, &[("gate", 0.0), ("pitch", 2120.0), ("pressure", 0.88), ("gape", 0.50)]).curve(Curve::Step),
                    k(0.145, &[("gate", 0.90), ("pitch", 2380.0)]).curve(Curve::Exp),
                    k(0.285, &[("gate", 0.82), ("pitch", 2620.0), ("pressure", 0.80)]).curve(Curve::Exp),
                    k(0.325, &[("gate", 0.0), ("pitch", 2460.0)]).curve(Curve::Exp),
                    // "-oh-" bell-like liquid arch
                    k(0.39, &[("gate", 0.0), ("pitch", 3020.0), ("pressure", 0.96), ("gape", 0.64)]).curve(Curve::Step),
                    k(0.42, &[("gate", 0.96), ("pitch", 3280.0)]).curve(Curve::Exp),
                    k(0.57, &[("gate", 0.82), ("pitch", 2820.0), ("pressure", 0.78)]).curve(Curve::Exp),
                    k(0.62, &[("gate", 0.0), ("pitch", 2620.0)]).curve(Curve::Exp),
                    // "-lay" ethereal two-voice shimmering trill
                    k(0.69, &[("gate", 0.0), ("pitch", 2720.0), ("voices", 0.50), ("drive", 0.24), ("interval", 5.2), ("purity", 0.88), ("pressure", 0.92), ("gape", 0.66)]).curve(Curve::Step),
                    k(0.72, &[("gate", 0.92), ("pitch", 2950.0), ("interval", 7.3)]).curve(Curve::Exp),
                    k(0.85, &[("gate", 0.72), ("pitch", 2800.0), ("interval", 4.7)]).curve(Curve::Exp),
                    k(0.97, &[("gate", 0.95), ("pitch", 3080.0), ("interval", 8.1)]).curve(Curve::Exp),
                    k(1.09, &[("gate", 0.74), ("pitch", 2840.0), ("interval", 5.1)]).curve(Curve::Exp),
                    k(1.21, &[("gate", 0.84), ("pitch", 2980.0), ("interval", 6.7), ("pressure", 0.72)]).curve(Curve::Exp),
                    k(1.36, &[("gate", 0.0), ("pitch", 2680.0), ("pressure", 0.42)]).curve(Curve::Exp),
                ],
            ),
            CallDef::new("trill", "Canary trill", "Organic accelerating-decelerating upsweep trill", Some(3000.0), trill_keys),
            CallDef::new("chirps", "Chirp cascade", "Snappy falling chirps with natural phrasing", Some(4500.0), chirp_keys),
            CallDef::new("buzz", "Finch buzz", "Zebra-finch style raspy biphonic buzz pulsed by mini-breaths", Some(1480.0), buzz_keys),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
