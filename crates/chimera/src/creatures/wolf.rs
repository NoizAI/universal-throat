//! Grey wolf: long canine airway with flexible lip rounding and vocal-fold roughness. Rounding
//! the lips lowers formants into a mournful, flute-like howl; opening the jaw with glottal chaos
//! and oral turbulence yields barks and guttural growls; opening the velum produces high whines.

use super::build::{CMH2O, fill_areas};
use super::mammal::{MammalAirway, MammalSpec, mammal_airway, mammal_noise, step_glottis};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, Tube};
use crate::math::{PI, js_min, sin};

const PITCH: usize = 0;
const MOUTH: usize = 1;
const TONGUE: usize = 2;
const ROUGH: usize = 3;
const NASAL: usize = 4;
const PRESSURE: usize = 5;

pub struct Wolf {
    a: MammalAirway,
    tubes: Vec<(&'static str, Tube)>,
    velum: usize,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut a = mammal_airway(
        fs,
        MammalSpec {
            trachea: (20.0, 3.2),
            pharynx: (11.0, 3.0),
            oral: (15.0, 3.5),
            nasal: Some((14.0, 1.4)),
            wall: None,
            wall_radiation: Some(0.35),
            coarse: None,
            nasal_radiates: None,
        },
        |_, _| {},
    );
    a.glottis_src.threshold = 1.2 * CMH2O;
    let nasal = a.nasal.expect("wolf has a nasal tube");
    let velum = a.velum.expect("wolf has a velum");
    let tubes = vec![("trachea", a.trachea), ("pharynx", a.pharynx), ("oral", a.oral), ("nasal", nasal)];
    Box::new(Wolf { a, tubes, velum })
}

impl CreatureSim for Wolf {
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
        7.5e-8
    }
    fn control(&mut self, p: &[f64], gate: f64, _dt: f64) {
        let a = &mut self.a;
        a.net.set_fixed_pressure(a.lungs, p[PRESSURE] * CMH2O * gate);
        let rough = p[ROUGH];
        let g = &mut a.glottis_src.params;
        g.f0 = p[PITCH];
        g.amplitude = 0.36;
        g.abduction = 0.015;
        g.open_quotient = 0.54 - 0.14 * rough;
        g.closure_sharpness = 0.55 + 0.35 * rough;
        g.effort = 0.75 + 0.25 * rough;
        g.chink = 0.012;
        g.chaos = rough;
        g.jitter = 0.004 + 0.025 * rough;
        g.shimmer = 0.015 + 0.12 * rough;
        g.drift = 3.5;

        let mouth = p[MOUTH];
        let tongue = p[TONGUE]; // 0 = back/rounded "oo", 1 = open/front "aa"
        let ph_areas = fill_areas(a.pharynx, |u| 2.4 + (1.2 - 0.8 * tongue) * sin(PI * u), &mut a.phar_area);
        a.net.set_tube_targets(a.pharynx, ph_areas, None, None);

        // Long canine muzzle: tongue shapes mid-oral cavity; mouth rounds/flares the lips
        let or_areas = fill_areas(
            a.oral,
            |u| {
                if u > 0.82 {
                    0.35 + 5.8 * mouth
                } else {
                    let hump = sin(PI * u);
                    2.0 + 2.2 * tongue * hump + (1.0 - tongue) * (1.2 - 0.7 * hump)
                }
            },
            &mut a.oral_area,
        );
        a.net.set_tube_targets(a.oral, or_areas, None, None);
        a.net.set_port_target(self.velum, 0.04 + 1.4 * p[NASAL]);
        mammal_noise(a, 3e-6 + 5e-6 * rough, Some(2e-6 * rough));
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
        out.push(("glottis", js_min(1.0, self.a.glottis_src.area / 0.45)));
    }
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    CreatureDef {
        id: "wolf",
        name: "Grey wolf",
        latin: "Canis lupus",
        group: CreatureGroup::Mammal,
        blurb: "A long canine muzzle with rounded lips for sweeping howls, wide jaw barks, and rough subharmonic growls.",
        role: "Haunting pads, expressive leads, percussive barks & snarls",
        oversample: 2,
        gate_times: Some(GateTimes { attack: 0.014, release: 0.05 }),
        params: vec![
            ParamDef::new("pitch", "Pitch", 65.0, 1200.0, 380.0).unit("Hz").log().smooth(0.025).pitch(),
            ParamDef::new("mouth", "Lip opening", 0.0, 1.0, 0.22).smooth(0.03),
            ParamDef::new("tongue", "Vowel shape (oo ↔ aa)", 0.0, 1.0, 0.2).smooth(0.03),
            ParamDef::new("rough", "Growl chaos", 0.0, 1.0, 0.08).smooth(0.03),
            ParamDef::new("nasal", "Nasal coupling", 0.0, 1.0, 0.15).smooth(0.03),
            ParamDef::new("pressure", "Breath pressure", 2.0, 28.0, 13.0).unit("cmH₂O").smooth(0.02),
        ],
        calls: vec![
            CallDef::new(
                "howl",
                "Howl",
                "Long rising and falling mournful howl through rounded lips",
                Some(480.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 210.0), ("mouth", 0.16), ("tongue", 0.12), ("rough", 0.04), ("nasal", 0.12), ("pressure", 14.0)]),
                    k(0.25, &[("gate", 1.0), ("pitch", 480.0)]).curve(Curve::Exp),
                    k(0.65, &[("pitch", 520.0), ("mouth", 0.22)]).curve(Curve::Exp),
                    k(1.75, &[("pitch", 455.0), ("mouth", 0.16)]).curve(Curve::Exp),
                    k(2.45, &[("gate", 0.7), ("pitch", 270.0), ("mouth", 0.1)]).curve(Curve::Exp),
                    k(2.65, &[("gate", 0.0)]),
                ],
            ),
            CallDef::new(
                "bark",
                "Bark",
                "Sharp warning bark with open jaw and sudden breath burst",
                Some(260.0),
                vec![
                    k(0.0, &[("gate", 1.0), ("pitch", 280.0), ("mouth", 0.85), ("tongue", 0.8), ("rough", 0.42), ("pressure", 24.0)]),
                    k(0.11, &[("pitch", 185.0), ("mouth", 0.6)]).curve(Curve::Exp),
                    k(0.16, &[("gate", 0.0), ("rough", 0.08), ("pressure", 13.0)]),
                ],
            ),
            CallDef::new(
                "growl",
                "Growl",
                "Low chaotic territorial snarl",
                Some(95.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 105.0), ("mouth", 0.55), ("tongue", 0.65), ("rough", 0.88), ("pressure", 17.0)]),
                    k(0.15, &[("gate", 1.0)]),
                    k(1.35, &[("gate", 1.0), ("pitch", 82.0), ("rough", 0.95)]),
                    k(1.6, &[("gate", 0.0), ("rough", 0.08)]),
                ],
            ),
            CallDef::new(
                "whine",
                "Whine",
                "High plaintive nasal whimper",
                Some(820.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 680.0), ("mouth", 0.08), ("tongue", 0.3), ("rough", 0.0), ("nasal", 0.85), ("pressure", 9.0)]),
                    k(0.1, &[("gate", 1.0), ("pitch", 920.0)]).curve(Curve::Exp),
                    k(0.55, &[("pitch", 640.0)]).curve(Curve::Exp),
                    k(0.7, &[("gate", 0.0), ("nasal", 0.15)]),
                ],
            ),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
