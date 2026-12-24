//! Weddell seal: male trills sweep down over seconds from several kHz to below 100 Hz while their
//! pulse rate decelerates organically — driven by a wide-range self-oscillating bilateral larynx,
//! jittered skewed acoustic pulse bursts (replacing metronomic sine gating), and heavy pinniped
//! blubber/neck wall radiation.

use super::asym_glottis::AsymTwoMassGlottis;
use super::build::{CMH2O, fill_areas};
use super::mammal::{MammalAirway, MammalSpec, mammal_airway};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, NoiseSpec, Tube, tiny};
use crate::math::{PI, Rng, clamp, exp, js_max, js_min, pow, sin, sqrt};
use crate::physics::WallParams;

const PITCH: usize = 0;
const PULSE_RATE: usize = 1;
const PULSE: usize = 2;
const DUTY: usize = 3;
const BRIGHT: usize = 4;
const ROUGH: usize = 5;
const PRESSURE: usize = 6;
const MOUTH: usize = 7;

/// Heavy blubber/neck tissue walls for resonant pinniped body radiation.
const WALL_PINNIPED: WallParams = WallParams {
    mass: 2.6,
    resistance: 1850.0,
    stiffness: 2.2e5,
};

pub struct Seal {
    a: MammalAirway,
    folds: AsymTwoMassGlottis,
    tubes: Vec<(&'static str, Tube)>,
    nasal_rad: usize,
    pulse_phase: f64,
    pulse_gate: f64,
    pulse_cyc_rate: f64,
    pulse_cyc_amp: f64,
    rng: Rng,
    breath_sm: f64,
    low_boost: f64,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut a = mammal_airway(
        fs,
        MammalSpec {
            trachea: (24.0, 4.0),
            pharynx: (11.0, 3.2),
            oral: (12.0, 3.6),
            nasal: Some((12.0, 1.5)),
            wall: Some(WALL_PINNIPED),
            wall_radiation: Some(0.75),
            coarse: None,
            nasal_radiates: None,
        },
        |_, _| {},
    );
    let nasal_rad = a.nasal_rad.expect("seal has nasal radiation");
    a.net.set_flanagan_rad_out(true);
    a.net.set_lip_radiation(a.oral_rad, 1.15);
    a.net.set_lip_radiation_baffle(1.35);
    a.net.set_nose_radiation(nasal_rad, 1.0, 2600.0);

    let mut folds = AsymTwoMassGlottis::new(fs, 0x5EA1_2026);
    folds.params.p_ref_cmh2o = 10.0;
    folds.params.conv_ratio = 0.70;
    folds.params.a0_rest = 0.36;
    folds.params.zipper_frac = 0.12;
    folds.params.return_frac = 0.12;
    folds.params.fillet = 0.045;
    folds.params.dp_pitch_couple = 0.15;

    let tubes = vec![("trachea", a.trachea), ("pharynx", a.pharynx), ("oral", a.oral)];
    Box::new(Seal {
        a,
        folds,
        tubes,
        nasal_rad,
        pulse_phase: 0.0,
        pulse_gate: 1.0,
        pulse_cyc_rate: 1.0,
        pulse_cyc_amp: 1.0,
        rng: Rng::new(0x5EA1_7711),
        breath_sm: 0.0,
        low_boost: 0.0,
    })
}

impl CreatureSim for Seal {
    fn net(&self) -> Option<&AirwayNetwork> {
        Some(&self.a.net)
    }
    fn net_mut(&mut self) -> Option<&mut AirwayNetwork> {
        Some(&mut self.a.net)
    }
    fn tubes(&self) -> &[(&'static str, Tube)] {
        &self.tubes
    }
    fn gain(&self) -> f64 {
        5.8e-8
    }
    fn dc_block_hz(&self) -> f64 {
        8.0
    }
    fn control(&mut self, p: &[f64], gate: f64, dt: f64) {
        let a = &mut self.a;
        let pulse_depth = clamp(p[PULSE], 0.0, 1.0);
        let duty = clamp(p[DUTY], 0.15, 1.0);
        let bright = clamp(p[BRIGHT], 0.0, 1.0);
        let rough = clamp(p[ROUGH], 0.0, 1.0);
        let mouth = clamp(p[MOUTH], 0.0, 1.0);

        // Slow respiratory swell (~4.5 Hz)
        let a_br = 1.0 - exp(-dt * 28.0);
        let g_br = sqrt(js_max(1.0 / js_max(a_br, 1e-4), 1.0));
        self.breath_sm += a_br * (self.rng.bipolar() * g_br - self.breath_sm);

        // Jittered skewed pulse-train envelope (fast organic attack, resonant exponential decay -> not an LFO sine!)
        self.pulse_phase += (p[PULSE_RATE] * self.pulse_cyc_rate) * dt;
        if self.pulse_phase >= 1.0 {
            self.pulse_phase -= self.pulse_phase.floor();
            self.pulse_cyc_rate = clamp(1.0 + 0.075 * self.rng.bipolar(), 0.85, 1.16);
            self.pulse_cyc_amp = clamp(1.0 + 0.16 * self.rng.bipolar(), 0.72, 1.28);
        }
        let ph_env = if self.pulse_phase < duty {
            let u = self.pulse_phase / duty;
            // Fast rise (u^0.45) + resonant tail ((1-u)^1.35)
            let shape = pow(sin(0.5 * PI * js_min(1.0, u * 2.8)), 0.8) * pow(1.0 - u, 1.15) * 1.45;
            js_min(1.15, shape * self.pulse_cyc_amp)
        } else {
            0.04
        };
        self.pulse_gate = (1.0 - pulse_depth) + pulse_depth * ph_env;

        // Low-f0 calls (chug, tail of trill) need stronger driving pressure & body output to match high whistles
        let low_boost = clamp((260.0 - p[PITCH]) / 180.0, 0.0, 1.0);
        self.low_boost = low_boost;
        let p_wob = 1.0 + 0.07 * clamp(self.breath_sm, -1.8, 1.8);
        a.net.set_fixed_pressure(a.lungs, p[PRESSURE] * (1.0 + 0.75 * low_boost) * CMH2O * gate * self.pulse_gate * clamp(p_wob, 0.70, 1.35));

        let f = &mut self.folds.params;
        // Coupled subtle micro-pitch sweep inside each trill pulse (authentic Weddell seal bioacoustics!)
        let pulse_fm = 1.0 + 0.035 * pulse_depth * (self.pulse_gate - 0.5);
        f.f0 = clamp(p[PITCH] * pulse_fm * (1.0 + 0.012 * clamp(self.breath_sm, -1.8, 1.8)), 35.0, 6200.0);
        f.area_scale = 0.28 + 0.34 * low_boost;
        f.abduction = 0.010;
        f.chink = 0.012;
        f.asymmetry = clamp(0.08 + 0.80 * rough + 0.18 * low_boost, 0.0, 0.92);
        f.ventricular = 0.45 * rough * low_boost;
        f.damp = 1.05 - 0.30 * bright;
        f.a0_rest = 0.40 - 0.12 * bright;
        f.conv_ratio = 0.70 - 0.06 * bright;
        f.zipper_frac = 0.14 - 0.07 * bright;
        f.return_frac = 0.16 - 0.10 * bright;
        f.fillet = 0.055 - 0.030 * bright;
        f.flutter = 0.06 + 0.09 * rough;
        f.drift_depth = 0.016 + 0.014 * rough;
        f.turb_jitter = 0.025 + 0.06 * rough;

        let ph_areas = fill_areas(a.pharynx, |u| 2.9 + 0.7 * sin(PI * u), &mut a.phar_area);
        a.net.set_tube_targets(a.pharynx, ph_areas, None, None);
        let or_areas = fill_areas(a.oral, |u| if u > 0.80 { 0.28 + 4.2 * mouth } else { 3.6 }, &mut a.oral_area);
        a.net.set_tube_targets(a.oral, or_areas, None, None);
        a.net.set_nose_radiation(self.nasal_rad, 1.0, 2200.0 + 1400.0 * bright);

        let list = [NoiseSpec::new(
            a.glottis,
            a.pharynx.branch(1.min(a.pharynx.n - 2)),
            a.trachea.branch(a.trachea.n - 2),
            1.8e-6 + 3.2e-6 * rough,
        )
        .band(3600.0, 260.0)];
        a.net.set_noise_sources(&list);
    }
    #[inline]
    fn sample(&mut self) -> f64 {
        let dp = self.a.net.p[self.a.trachea.last_node()] - self.a.net.p[self.a.pharynx.first_node()];
        let area = self.folds.next(dp);
        self.a.net.set_port_area(self.a.glottis, area);
        let y = self.a.net.step();
        y * (1.0 + 2.4 * self.low_boost)
    }
    fn flush_tiny(&mut self) {
        self.folds.flush_tiny();
        tiny(&mut self.breath_sm);
    }
    fn source_state(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        out.push(("glottis", js_min(1.0, self.folds.area / 0.35)));
    }
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    CreatureDef {
        id: "seal",
        name: "Weddell seal",
        latin: "Leptonychotes weddellii",
        group: CreatureGroup::Marine,
        blurb: "Laryngeal calls with an extreme range: trills glide down over seconds as skewed pulses decelerate into deep body chugs.",
        role: "Downlifters, laser zaps, acid-style sweeping leads",
        oversample: 2,
        gate_times: Some(GateTimes { attack: 0.010, release: 0.045 }),
        params: vec![
            ParamDef::new("pitch", "Pitch", 40.0, 6000.0, 900.0).unit("Hz").log().smooth(0.01).pitch(),
            ParamDef::new("pulseRate", "Pulse rate", 2.0, 60.0, 18.0).unit("Hz").log().smooth(0.02),
            ParamDef::new("pulse", "Pulsing depth", 0.0, 1.0, 0.6).smooth(0.02),
            ParamDef::new("duty", "Pulse duty", 0.15, 1.0, 0.55).smooth(0.02),
            ParamDef::new("bright", "Brightness", 0.0, 1.0, 0.6).smooth(0.02),
            ParamDef::new("rough", "Roughness", 0.0, 0.8, 0.05).smooth(0.05),
            ParamDef::new("pressure", "Breath pressure", 2.0, 25.0, 10.0).unit("cmH₂O").smooth(0.01),
            ParamDef::new("mouth", "Mouth opening", 0.0, 1.0, 0.35).smooth(0.03),
        ],
        calls: vec![
            CallDef::new(
                "trill",
                "Descending trill",
                "Multi-stage Weddell seal underwater trill: high tonal intro breaking into decelerating pulses down to deep sub-bass throbs",
                Some(3200.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 3350.0), ("pulseRate", 38.0), ("pulse", 0.35), ("duty", 0.65), ("bright", 0.72), ("rough", 0.04), ("pressure", 11.0), ("mouth", 0.30)]),
                    k(0.22, &[("gate", 0.92), ("pitch", 3100.0), ("pulseRate", 36.0), ("pulse", 0.78), ("duty", 0.55), ("pressure", 12.5)]).curve(Curve::Exp),
                    k(1.15, &[("gate", 1.0), ("pitch", 1450.0), ("pulseRate", 22.0), ("pulse", 0.92), ("duty", 0.50), ("bright", 0.58), ("pressure", 13.0)]).curve(Curve::Exp),
                    k(2.45, &[("gate", 0.96), ("pitch", 380.0), ("pulseRate", 11.0), ("pulse", 0.95), ("duty", 0.45), ("bright", 0.44), ("rough", 0.14), ("pressure", 13.5)]).curve(Curve::Exp),
                    k(3.55, &[("gate", 0.75), ("pitch", 115.0), ("pulseRate", 5.5), ("pulse", 0.96), ("duty", 0.40), ("bright", 0.34), ("rough", 0.24), ("pressure", 11.0)]).curve(Curve::Exp),
                    k(3.95, &[("gate", 0.0), ("pitch", 85.0), ("pressure", 6.0)]).curve(Curve::Exp),
                ],
            ),
            CallDef::new(
                "zap",
                "Laser chirp",
                "Quick curved downward chirp",
                Some(4600.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 4800.0), ("pulse", 0.0), ("bright", 0.70), ("rough", 0.04), ("pressure", 11.5)]),
                    k(0.018, &[("gate", 0.95), ("pitch", 4950.0)]).curve(Curve::Exp),
                    k(0.15, &[("gate", 0.80), ("pitch", 1050.0), ("bright", 0.48)]).curve(Curve::Exp),
                    k(0.20, &[("gate", 0.0), ("pitch", 820.0)]).curve(Curve::Exp),
                ],
            ),
            CallDef::new(
                "whistle",
                "U whistle",
                "Organic dipping and rising marine whistle",
                Some(1650.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 1620.0), ("pulse", 0.08), ("bright", 0.55), ("rough", 0.04), ("pressure", 9.5)]),
                    k(0.08, &[("gate", 0.92), ("pitch", 1720.0), ("pressure", 11.5)]).curve(Curve::Exp),
                    k(0.48, &[("gate", 1.0), ("pitch", 610.0), ("bright", 0.42), ("pressure", 12.0)]).curve(Curve::Exp),
                    k(0.92, &[("gate", 0.82), ("pitch", 1480.0), ("bright", 0.58), ("pressure", 10.0)]).curve(Curve::Exp),
                    k(1.06, &[("gate", 0.0), ("pitch", 1320.0), ("pressure", 5.5)]).curve(Curve::Exp),
                ],
            ),
            CallDef::new(
                "chug",
                "Chug",
                "Deep resonant pulsed marine grunt",
                Some(95.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 108.0), ("pulseRate", 10.5), ("pulse", 0.95), ("duty", 0.42), ("bright", 0.45), ("rough", 0.42), ("pressure", 16.0), ("mouth", 0.20)]),
                    k(0.08, &[("gate", 1.0), ("pitch", 102.0), ("pressure", 19.0)]),
                    k(0.75, &[("gate", 0.95), ("pitch", 86.0), ("pulseRate", 8.2), ("rough", 0.50), ("pressure", 17.0)]).curve(Curve::Exp),
                    k(0.98, &[("gate", 0.0), ("pitch", 76.0), ("pressure", 9.0)]).curve(Curve::Exp),
                ],
            ),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
