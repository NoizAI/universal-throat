//! Domestic cat: a compact feline airway that glides across vowels for meows and chirps,
//! pulses the larynx rhythmically at ~26 Hz for warm purrs, and abducts the folds through a
//! narrow oral constriction for defensive hisses.

use super::build::{CMH2O, fill_areas};
use super::mammal::{MammalAirway, MammalSpec, mammal_airway, mammal_noise, step_glottis};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, Tube};
use crate::math::{PI, js_min, sin};

const PITCH: usize = 0;
const VOWEL: usize = 1;
const MOUTH: usize = 2;
const PURR: usize = 3;
const PURR_RATE: usize = 4;
const HISS: usize = 5;
const NASAL: usize = 6;
const PRESSURE: usize = 7;

pub struct Cat {
    a: MammalAirway,
    tubes: Vec<(&'static str, Tube)>,
    velum: usize,
    purr_phase: f64,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut a = mammal_airway(
        fs,
        MammalSpec {
            trachea: (9.5, 0.85),
            pharynx: (3.6, 0.9),
            oral: (4.5, 1.1),
            nasal: Some((4.2, 0.45)),
            wall: None,
            wall_radiation: Some(0.45),
            coarse: None,
            nasal_radiates: None,
        },
        |_, _| {},
    );
    a.glottis_src.threshold = 0.8 * CMH2O;
    let nasal = a.nasal.expect("cat has a nasal tube");
    let velum = a.velum.expect("cat has a velum");
    let tubes = vec![("trachea", a.trachea), ("pharynx", a.pharynx), ("oral", a.oral), ("nasal", nasal)];
    Box::new(Cat { a, tubes, velum, purr_phase: 0.0 })
}

impl CreatureSim for Cat {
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
        2.6e-7
    }
    fn control(&mut self, p: &[f64], gate: f64, dt: f64) {
        let a = &mut self.a;
        self.purr_phase += p[PURR_RATE] * dt;
        self.purr_phase -= self.purr_phase.floor();
        let purr = p[PURR];
        let hiss = p[HISS];
        // Smooth rhythmic purr pulse (amplitude + laryngeal drive modulation around 26 Hz)
        let pulse = 0.25 + 0.75 * sin(PI * self.purr_phase);
        let p_mod = (1.0 - purr) + purr * pulse;
        a.net.set_fixed_pressure(a.lungs, p[PRESSURE] * CMH2O * gate * p_mod);

        let g = &mut a.glottis_src.params;
        // Pure purr drops the fundamental down to the ~26 Hz purr rate; meow uses pitched folds
        let purr_f0 = p[PURR_RATE] * 2.0;
        g.f0 = p[PITCH] * (1.0 - 0.85 * purr) + purr_f0 * (0.85 * purr);
        g.amplitude = 0.13 * (1.0 - hiss) * (1.0 - 0.35 * purr);
        g.abduction = 0.008 + 0.32 * hiss + 0.03 * purr;
        g.open_quotient = 0.56 + 0.16 * purr;
        g.closure_sharpness = 0.65 - 0.35 * purr;
        g.effort = 0.8 - 0.35 * purr;
        g.chink = 0.008 + 0.015 * purr;
        g.chaos = 0.05 + 0.25 * purr;
        g.jitter = 0.004 + 0.015 * purr;
        g.shimmer = 0.02 + 0.08 * purr;
        g.drift = 3.0;

        let vowel = p[VOWEL]; // 0 = high front "ee", 0.5 = open "aa", 1 = rounded "oo"
        let mouth = p[MOUTH];
        let ph_areas = fill_areas(a.pharynx, |u| 0.65 + 0.55 * (1.0 - vowel * 0.5) * sin(PI * u), &mut a.phar_area);
        a.net.set_tube_targets(a.pharynx, ph_areas, None, None);

        let or_areas = fill_areas(
            a.oral,
            |u| {
                if u > 0.78 {
                    let lip_round = 1.0 - 0.65 * vowel * vowel;
                    0.06 + 1.8 * mouth * lip_round
                } else if hiss > 0.3 {
                    // Narrow palato-alveolar constriction for sharp feline hiss turbulence
                    let d = u - 0.55;
                    0.18 + 1.4 * d * d
                } else {
                    // Vowel shaping: narrow front for "ee" (vowel≈0), wide open for "aa" (0.5), back constriction for "oo" (1.0)
                    let front_pinch = (1.0 - vowel) * (1.0 - vowel) * sin(PI * u);
                    0.55 + 0.95 * vowel - 0.35 * front_pinch
                }
            },
            &mut a.oral_area,
        );
        a.net.set_tube_targets(a.oral, or_areas, None, None);
        a.net.set_port_target(self.velum, 0.02 + 0.55 * p[NASAL]);
        mammal_noise(a, 1.5e-6 + 5e-6 * hiss + 2e-6 * purr, Some(1.2e-5 * hiss));
    }
    #[inline]
    fn sample(&mut self) -> f64 {
        step_glottis(&mut self.a);
        self.a.net.step()
    }
    fn flush_tiny(&mut self) {
        self.a.glottis_src.flush_tiny();
    }
    fn source_state(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        out.push(("glottis", js_min(1.0, self.a.glottis_src.area / 0.16)));
    }
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    CreatureDef {
        id: "cat",
        name: "Domestic cat",
        latin: "Felis catus",
        group: CreatureGroup::Mammal,
        blurb: "A compact feline tract that glides through vowels for meows, pulses at 26 Hz to purr, and constricts to hiss.",
        role: "Expressive high leads, purring sub-textures, sharp hiss risers",
        oversample: 2,
        gate_times: Some(GateTimes { attack: 0.01, release: 0.035 }),
        params: vec![
            ParamDef::new("pitch", "Pitch", 180.0, 1600.0, 620.0).unit("Hz").log().smooth(0.015).pitch(),
            ParamDef::new("vowel", "Vowel (ee → aa → oo)", 0.0, 1.0, 0.45).smooth(0.02),
            ParamDef::new("mouth", "Mouth opening", 0.0, 1.0, 0.5).smooth(0.02),
            ParamDef::new("purr", "Purr blend", 0.0, 1.0, 0.0).smooth(0.03),
            ParamDef::new("purrRate", "Purr rate", 18.0, 36.0, 26.0).unit("Hz").smooth(0.04),
            ParamDef::new("hiss", "Hiss (open glottis)", 0.0, 1.0, 0.0).smooth(0.02),
            ParamDef::new("nasal", "Nasal coupling", 0.0, 1.0, 0.2).smooth(0.02),
            ParamDef::new("pressure", "Breath pressure", 2.0, 22.0, 9.5).unit("cmH₂O").smooth(0.015),
        ],
        calls: vec![
            CallDef::new(
                "meow",
                "Meow",
                "Rising then falling vowel glide from nasal 'm' through 'ee-aa-oo'",
                Some(680.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 480.0), ("vowel", 0.05), ("mouth", 0.08), ("nasal", 0.8), ("purr", 0.0), ("hiss", 0.0), ("pressure", 9.0)]),
                    k(0.12, &[("gate", 1.0), ("pitch", 760.0), ("vowel", 0.45), ("mouth", 0.78), ("nasal", 0.15)]).curve(Curve::Exp),
                    k(0.45, &[("pitch", 690.0), ("vowel", 0.7), ("mouth", 0.65)]).curve(Curve::Exp),
                    k(0.75, &[("gate", 0.7), ("pitch", 430.0), ("vowel", 0.95), ("mouth", 0.18)]).curve(Curve::Exp),
                    k(0.88, &[("gate", 0.0), ("nasal", 0.2)]),
                ],
            ),
            CallDef::new(
                "purr",
                "Purr",
                "Steady 26 Hz rhythmic feline purr through closed mouth",
                None,
                vec![
                    k(0.0, &[("gate", 0.0), ("purr", 1.0), ("purrRate", 26.0), ("mouth", 0.05), ("nasal", 0.7), ("hiss", 0.0), ("pressure", 7.0)]),
                    k(0.18, &[("gate", 1.0)]),
                    k(1.9, &[("gate", 1.0), ("purrRate", 25.0)]),
                    k(2.2, &[("gate", 0.0), ("purr", 0.0), ("mouth", 0.5), ("nasal", 0.2)]),
                ],
            ),
            CallDef::new(
                "chirp",
                "Trill-chirp",
                "Quick upward greeting chirp with a rolled trill",
                Some(880.0),
                vec![
                    k(0.0, &[("gate", 1.0), ("pitch", 520.0), ("purr", 0.45), ("purrRate", 32.0), ("mouth", 0.2), ("vowel", 0.2), ("nasal", 0.5), ("hiss", 0.0)]),
                    k(0.24, &[("pitch", 1020.0), ("purr", 0.0), ("mouth", 0.65), ("vowel", 0.35)]).curve(Curve::Exp),
                    k(0.32, &[("gate", 0.0), ("purrRate", 26.0)]),
                ],
            ),
            CallDef::new(
                "hiss",
                "Hiss",
                "Sharp defensive open-mouth hiss",
                None,
                vec![
                    k(0.0, &[("gate", 0.0), ("hiss", 1.0), ("purr", 0.0), ("mouth", 0.9), ("nasal", 0.0), ("pressure", 19.0)]),
                    k(0.06, &[("gate", 1.0)]),
                    k(0.65, &[("gate", 1.0)]),
                    k(0.78, &[("gate", 0.0), ("hiss", 0.0), ("mouth", 0.5), ("pressure", 9.5)]),
                ],
            ),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
