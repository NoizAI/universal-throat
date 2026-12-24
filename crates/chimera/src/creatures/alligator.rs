//! American alligator: bellows are deep, gravelly, chaotic roars with heavy low-frequency chest
//! and scaly-body radiation; the body vibrates the water into a "dance" before the audible roar.
//! Driven by an asymmetric four-mass Steinecke–Herzel larynx with ventricular-fold rattle,
//! slow thoracic pressure instability, heavy reptilian airway walls, 4-pole Kolmogorov turbulence,
//! and low-passed nostril/body radiation.

use super::asym_glottis::AsymTwoMassGlottis;
use super::build::{CMH2O, fill_areas};
use super::mammal::{MammalAirway, MammalSpec, mammal_airway};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, NoiseSpec, Tube, tiny};
use crate::math::{PI, Rng, clamp, exp, js_max, js_min, sin, smoothstep, sqrt};
use crate::physics::WallParams;

const PITCH: usize = 0;
const CHAOS: usize = 1;
const PRESSURE: usize = 2;
const MOUTH: usize = 3;
const NOSTRILS: usize = 4;
const HISS: usize = 5;

/// Heavy crocodilian neck/flank tissue walls: radiate deep sub-250 Hz body vibration while
/// keeping pharyngeal roar formants (250–1200 Hz) present and non-metallic.
const WALL_REPTILE: WallParams = WallParams {
    mass: 2.35,
    resistance: 1750.0,
    stiffness: 2.4e5,
};

pub struct Alligator {
    a: MammalAirway,
    folds: AsymTwoMassGlottis,
    tubes: Vec<(&'static str, Tube)>,
    velum: usize,
    nasal_rad: usize,
    rng: Rng,
    /// Slow irregular thoracic/pulmonary pressure wobble (~5–9 Hz) breaking motor-like regularity
    thorax_sm: f64,
    /// Faster palatal/throat flutter (~18–26 Hz) adding organic roughness to hiss & roar
    throat_fl_sm: f64,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut a = mammal_airway(
        fs,
        MammalSpec {
            trachea: (32.0, 6.5),
            pharynx: (20.0, 7.6),
            oral: (26.0, 6.6),
            nasal: Some((28.0, 2.0)),
            wall: Some(WALL_REPTILE),
            wall_radiation: Some(1.0),
            coarse: Some(1.3),
            nasal_radiates: None,
        },
        |_, _| {},
    );
    let nasal = a.nasal.expect("alligator has a nasal tube");
    let velum = a.velum.expect("alligator has a velum");
    let nasal_rad = a.nasal_rad.expect("alligator has nasal radiation");
    a.net.set_flanagan_rad_out(true);
    a.net.set_lip_radiation(a.oral_rad, 1.35);
    a.net.set_lip_radiation_baffle(1.85);
    a.net.set_nose_radiation(nasal_rad, 1.15, 1600.0);

    let mut folds = AsymTwoMassGlottis::new(fs, 0xA111_6A70);
    folds.params.p_ref_cmh2o = 11.5;
    folds.params.conv_ratio = 0.64;
    folds.params.a0_rest = 0.34;
    folds.params.zipper_frac = 0.08;
    folds.params.return_frac = 0.06;
    folds.params.fillet = 0.024;
    folds.params.dp_pitch_couple = 0.16;

    let tubes = vec![("trachea", a.trachea), ("pharynx", a.pharynx), ("oral", a.oral), ("nasal", nasal)];
    Box::new(Alligator {
        a,
        folds,
        tubes,
        velum,
        nasal_rad,
        rng: Rng::new(0x6A70_9001),
        thorax_sm: 0.0,
        throat_fl_sm: 0.0,
    })
}

impl CreatureSim for Alligator {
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
        4.2e-7
    }
    fn dc_block_hz(&self) -> f64 {
        4.5
    }
    fn control(&mut self, p: &[f64], gate: f64, dt: f64) {
        let a = &mut self.a;
        let hiss = clamp(p[HISS], 0.0, 1.0);
        let chaos = clamp(p[CHAOS], 0.0, 1.0);
        let mouth = clamp(p[MOUTH], 0.0, 1.0);
        let voice_w = 1.0 - smoothstep(0.20, 0.60, hiss);

        // Organic low-frequency pulmonary pressure wobble (~6 Hz) & throat flutter (~22 Hz)
        let a_th = 1.0 - exp(-dt * 38.0);
        let g_th = sqrt(js_max(1.0 / js_max(a_th, 1e-4), 1.0));
        self.thorax_sm += a_th * (self.rng.bipolar() * g_th - self.thorax_sm);

        let a_fl = 1.0 - exp(-dt * 140.0);
        let g_fl = sqrt(js_max(1.0 / js_max(a_fl, 1e-4), 1.0));
        self.throat_fl_sm += a_fl * (self.rng.bipolar() * g_fl - self.throat_fl_sm);

        let p_wobble = 1.0 + (0.11 + 0.10 * chaos + 0.08 * hiss) * clamp(self.thorax_sm, -2.0, 2.0)
            + 0.045 * (hiss + 0.4 * chaos) * clamp(self.throat_fl_sm, -2.0, 2.0);
        a.net.set_fixed_pressure(a.lungs, p[PRESSURE] * CMH2O * gate * clamp(p_wobble, 0.52, 1.46));

        let f = &mut self.folds.params;
        // Organic slow pitch wander + intermittent fold instability so bellow/dance never sound like an engine
        f.f0 = p[PITCH] * (1.0 + 0.025 * clamp(self.thorax_sm, -1.8, 1.8));
        f.area_scale = 1.15 * voice_w;
        f.abduction = 0.02 + 2.6 * hiss;
        f.chink = 0.028 * voice_w;
        let asym_eff = clamp(chaos + 0.12 * clamp(self.thorax_sm, -1.6, 1.6), 0.0, 1.0);
        f.asymmetry = asym_eff;
        f.ventricular = (0.22 + 0.72 * chaos) * voice_w;
        f.damp = 0.72 + 0.42 * (1.0 - chaos);
        f.a0_rest = 0.28 + 0.14 * (1.0 - chaos);
        f.conv_ratio = 0.62 + 0.08 * (1.0 - chaos);
        f.zipper_frac = 0.055 + 0.08 * (1.0 - chaos);
        f.return_frac = 0.035 + 0.10 * (1.0 - chaos);
        f.fillet = 0.016 + 0.042 * (1.0 - chaos);
        f.flutter = 0.12 + 0.14 * chaos;
        f.drift_depth = 0.034 + 0.026 * chaos;
        f.turb_jitter = 0.05 + 0.10 * chaos;

        // Pharyngeal expansion with effort + subtle respiratory modulation
        let ph_swell = 7.4 + 1.8 * gate * (0.4 + 0.6 * chaos) + 0.4 * self.thorax_sm;
        let ph_areas = fill_areas(a.pharynx, |u| ph_swell * (0.88 + 0.22 * sin(PI * u)), &mut a.phar_area);
        a.net.set_tube_targets(a.pharynx, ph_areas, None, None);

        // Oral cavity: tightly sealed during closed-mouth dance (no lip-slit whistle!);
        // smoothly blend palatal-velar constriction with hiss so FDTD tube areas never jump!
        let hw = smoothstep(0.05, 0.85, hiss);
        let constr_u = 0.34 + 0.06 * (1.0 - gate) + 0.025 * clamp(self.throat_fl_sm, -1.5, 1.5);
        let constr_a = 0.95 + 0.28 * (1.0 - gate) + 0.12 * clamp(self.throat_fl_sm, -1.5, 1.5);
        let or_areas = fill_areas(
            a.oral,
            |u| {
                if u > 0.84 {
                    if mouth < 0.015 {
                        0.002 // completely sealed jaws: zero lip-crack whistle
                    } else {
                        0.04 + 14.0 * mouth
                    }
                } else {
                    let voice_a = 6.2 + 1.8 * mouth * sin(PI * u);
                    let d = u - constr_u;
                    let hiss_a = js_max(0.45, constr_a) + 6.8 * d * d;
                    voice_a * (1.0 - hw) + hiss_a * hw
                }
            },
            &mut a.oral_area,
        );
        a.net.set_tube_targets(a.oral, or_areas, None, None);

        let nose_lp = 750.0 + 1850.0 * chaos + 1800.0 * hiss;
        a.net.set_nose_radiation(self.nasal_rad, 1.15, nose_lp);
        a.net.set_port_target(self.velum, (0.35 + 2.0 * p[NOSTRILS]) * (1.0 - 0.72 * hiss));

        // 4-pole Kolmogorov turbulence: gravelly laryngeal air during bellow/growl,
        // deep cavernous 400 Hz–4.2 kHz rushing hiss during defensive blast, silent during pure dance.
        let glot_gain = (0.08e-6 + 5.2e-6 * chaos) * voice_w + 5.5e-6 * hiss;
        let mut list = [NoiseSpec::new(
            a.glottis,
            a.pharynx.branch(1.min(a.pharynx.n - 2)),
            a.trachea.branch(a.trachea.n - 2),
            glot_gain,
        )
        .band(2100.0 + 1800.0 * hiss, 160.0 + 180.0 * hiss); 2];
        let mut len = 1;
        let oral_gain = 8.5e-6 * hiss + 2.4e-6 * chaos * mouth;
        if oral_gain > 1e-8 {
            let mut mi = 0usize;
            let mut mv = f64::INFINITY;
            for i in 0..a.oral.n - 1 {
                let v = a.oral_area[i];
                if v > 0.0 && v < mv {
                    mv = v;
                    mi = i;
                }
            }
            if mv < 3.5 {
                list[1] = NoiseSpec::new(
                    a.oral.branch(mi),
                    a.oral.branch((a.oral.n - 2).min(mi + 1)),
                    a.oral.branch(mi.saturating_sub(1)),
                    oral_gain,
                )
                .band(3800.0 + 800.0 * gate, 360.0);
                len = 2;
            }
        }
        a.net.set_noise_sources(&list[..len]);
    }
    #[inline]
    fn sample(&mut self) -> f64 {
        let dp = self.a.net.p[self.a.trachea.last_node()] - self.a.net.p[self.a.pharynx.first_node()];
        let area = self.folds.next(dp);
        self.a.net.set_port_area(self.a.glottis, area);
        self.a.net.step()
    }
    fn flush_tiny(&mut self) {
        self.folds.flush_tiny();
        tiny(&mut self.thorax_sm);
        tiny(&mut self.throat_fl_sm);
    }
    fn source_state(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        out.push(("glottis", js_min(1.0, self.folds.area / 1.2)));
    }
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    CreatureDef {
        id: "alligator",
        name: "American alligator",
        latin: "Alligator mississippiensis",
        group: CreatureGroup::Reptile,
        blurb: "A chaotic, very low laryngeal roar through a long, closed-mouthed tract; the whole body radiates.",
        role: "Distorted sub drones, noise bass, impacts",
        oversample: 2,
        gate_times: Some(GateTimes { attack: 0.032, release: 0.065 }),
        params: vec![
            ParamDef::new("pitch", "Pitch", 12.0, 120.0, 28.0).unit("Hz").log().smooth(0.05).pitch(),
            ParamDef::new("chaos", "Bifurcation (period doubling → chaos)", 0.0, 1.0, 0.75).smooth(0.05),
            ParamDef::new("pressure", "Breath pressure", 3.0, 40.0, 18.0).unit("cmH₂O").smooth(0.03),
            ParamDef::new("mouth", "Mouth opening", 0.0, 1.0, 0.02).smooth(0.05),
            ParamDef::new("nostrils", "Nasal passage", 0.0, 1.0, 0.8).smooth(0.05),
            ParamDef::new("hiss", "Hiss (open glottis)", 0.0, 1.0, 0.0).smooth(0.025),
        ],
        calls: vec![
            CallDef::new(
                "bellow",
                "Bellow",
                "Two seconds of deep chest-shaking roar swelling into chaotic rattle and breathy exhalation",
                Some(28.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("chaos", 0.42), ("pitch", 27.0), ("hiss", 0.0), ("mouth", 0.02), ("nostrils", 0.78), ("pressure", 12.0)]),
                    k(0.32, &[("gate", 0.86), ("chaos", 0.76), ("pitch", 36.0), ("mouth", 0.10), ("pressure", 24.0)]).curve(Curve::Exp),
                    k(0.80, &[("gate", 1.0), ("chaos", 0.94), ("pitch", 33.0), ("mouth", 0.22), ("pressure", 28.0)]).curve(Curve::Exp),
                    k(1.48, &[("gate", 0.90), ("chaos", 0.98), ("pitch", 26.0), ("mouth", 0.14), ("pressure", 21.0)]).curve(Curve::Exp),
                    k(1.96, &[("gate", 0.35), ("chaos", 0.60), ("pitch", 19.0), ("mouth", 0.04), ("pressure", 9.0)]).curve(Curve::Exp),
                    k(2.15, &[("gate", 0.0), ("mouth", 0.02)]),
                ],
            ),
            CallDef::new(
                "growl",
                "Growl",
                "Short, gravelly territorial throat warning",
                Some(42.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("chaos", 0.78), ("pitch", 44.0), ("hiss", 0.0), ("mouth", 0.08), ("nostrils", 0.70), ("pressure", 13.0)]),
                    k(0.11, &[("gate", 1.0), ("chaos", 0.92), ("pitch", 41.0), ("mouth", 0.24), ("pressure", 23.0)]),
                    k(0.56, &[("gate", 0.85), ("chaos", 0.96), ("pitch", 31.0), ("mouth", 0.16), ("pressure", 16.0)]).curve(Curve::Exp),
                    k(0.76, &[("gate", 0.0), ("mouth", 0.04), ("pressure", 7.0)]),
                    k(0.92, &[("gate", 0.0)]),
                ],
            ),
            CallDef::new(
                "hiss",
                "Hiss",
                "Forceful open-mouth cavernous lung blast",
                None,
                vec![
                    // Pre-abduct glottis & open mouth gently while gate=0 (zero start click!),
                    // and hold hiss=1.0 for 250 ms after gate=0 so end_call never triggers a tail pop!
                    k(0.0, &[("gate", 0.0), ("hiss", 1.0), ("mouth", 0.04), ("nostrils", 0.15), ("pressure", 10.0)]),
                    k(0.11, &[("gate", 0.0), ("hiss", 1.0), ("mouth", 0.85), ("pressure", 26.0)]),
                    k(0.19, &[("gate", 1.0), ("hiss", 1.0), ("mouth", 0.92), ("pressure", 32.0)]),
                    k(0.55, &[("gate", 0.90), ("hiss", 1.0), ("mouth", 0.82), ("pressure", 24.0)]),
                    k(1.05, &[("gate", 0.42), ("hiss", 1.0), ("mouth", 0.65), ("pressure", 13.0)]),
                    k(1.22, &[("gate", 0.0), ("hiss", 1.0), ("mouth", 0.55), ("pressure", 6.0)]),
                    k(1.48, &[("gate", 0.0), ("hiss", 1.0), ("mouth", 0.55), ("pressure", 6.0)]),
                ],
            ),
            CallDef::new(
                "dance",
                "Water dance",
                "Steady infrasonic body throb that shakes the water",
                Some(19.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("chaos", 0.22), ("pitch", 22.0), ("hiss", 0.0), ("mouth", 0.0), ("nostrils", 0.55), ("pressure", 13.0)]),
                    k(0.32, &[("gate", 1.0), ("chaos", 0.26), ("pitch", 20.5), ("pressure", 29.0)]).curve(Curve::Exp),
                    k(0.95, &[("gate", 0.92), ("chaos", 0.20), ("pitch", 19.0), ("pressure", 25.0)]).curve(Curve::Exp),
                    k(1.42, &[("gate", 1.0), ("chaos", 0.28), ("pitch", 18.2), ("pressure", 28.0)]).curve(Curve::Exp),
                    k(1.82, &[("gate", 0.30), ("chaos", 0.18), ("pitch", 16.5), ("pressure", 11.0)]).curve(Curve::Exp),
                    k(2.02, &[("gate", 0.0)]),
                ],
            ),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
